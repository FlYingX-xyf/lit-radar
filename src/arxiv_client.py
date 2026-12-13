"""arXiv 查询客户端：全局限速 + 跨进程锁 + 原始响应缓存 + 查询构造 + 分页。

§2 Stage 1 的 arXiv 使用条款（写进代码，不靠注释自觉）：
- 每 3 秒最多 1 次请求：全局单例限速器，最小间隔 3.1 秒；
- 同时只允许单连接：全局文件锁 cache/arxiv_gate.lock，跨进程生效；
- 不提供任何并发参数；
- 单次查询上限 30,000 条：超过则报错，不静默截断；
- 单次 slice 上限 2,000 条：固定 max_results=100，用 start 分页；
- 必须使用 https：基础 URL 硬编码 https://；
- 原始响应按 URL hash 缓存到 cache/arxiv/，TTL 24 小时。

§20.10：所有对外 HTTP 请求必须经过本模块，禁止绕过。
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import urlencode

import requests

from . import config as cfg
from .arxiv_parser import PaperRecord, ParseError, parse_atom
from .config import QueryGroup

logger = logging.getLogger(__name__)

REQUEST_TIMEOUT_SECONDS = 60
NETWORK_RETRY_DELAYS = (2, 4, 8)  # §12：指数退避重试 3 次


class ArxivError(Exception):
    """arXiv 请求失败（该查询标记 FAILED，不推进检查点）。"""


class CooldownError(ArxivError):
    """处于 429/503 冷却期内，所有 arXiv 请求直接失败，不重试。"""


class TooManyResultsError(ArxivError):
    """单查询超过 30,000 条（§12：报错，提示缩小时间窗或拆分查询）。"""


# ---------------------------------------------------------------- 跨进程文件锁


class _FileLock:
    """跨进程互斥锁。Windows 用 msvcrt.locking，POSIX 用 fcntl.flock。"""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._fh = None

    def __enter__(self) -> "_FileLock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.path, "a+b")
        if os.name == "nt":
            import msvcrt

            self._fh.seek(0, os.SEEK_END)
            if self._fh.tell() == 0:
                self._fh.write(b"\0")
                self._fh.flush()
            self._fh.seek(0)
            deadline = time.time() + 120
            while True:
                try:
                    msvcrt.locking(self._fh.fileno(), msvcrt.LK_LOCK, 1)
                    break
                except OSError as exc:
                    if time.time() > deadline:
                        self._fh.close()
                        self._fh = None
                        raise ArxivError(f"无法获取 arXiv 全局锁：{self.path} ({exc})") from exc
                    time.sleep(1.0)
        else:
            import fcntl

            fcntl.flock(self._fh.fileno(), fcntl.LOCK_EX)
        return self

    def __exit__(self, *exc_info: object) -> None:
        if self._fh is None:
            return
        try:
            if os.name == "nt":
                import msvcrt

                self._fh.seek(0)
                with contextlib.suppress(OSError):
                    msvcrt.locking(self._fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(self._fh.fileno(), fcntl.LOCK_UN)
        finally:
            self._fh.close()
            self._fh = None


# ---------------------------------------------------------------- 全局限速闸门


class ArxivGate:
    """全局限速 + 冷却期。锁在"等待间隔 + 发请求"期间持有，保证跨进程最小间隔。"""

    def __init__(
        self,
        lock_path: Path | None = None,
        state_path: Path | None = None,
        min_interval: float = cfg.ARXIV_MIN_INTERVAL_SECONDS,
    ) -> None:
        self.lock_path = lock_path or cfg.ARXIV_GATE_LOCK
        self.state_path = state_path or cfg.ARXIV_GATE_STATE
        self.min_interval = min_interval

    def _read_state(self) -> dict[str, Any]:
        if not self.state_path.is_file():
            return {}
        try:
            return json.loads(self.state_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return {}

    def _write_state(self, state: dict[str, Any]) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.state_path)

    def cooldown_remaining(self) -> float:
        state = self._read_state()
        until = float(state.get("cooldown_until", 0) or 0)
        return max(0.0, until - time.time())

    def set_cooldown(self, seconds: float) -> None:
        state = self._read_state()
        state["cooldown_until"] = time.time() + max(0.0, seconds)
        self._write_state(state)
        logger.warning("arXiv 冷却期已设置：%.0f 秒内所有请求直接失败", seconds)

    @contextlib.contextmanager
    def request_slot(self, min_interval: float | None = None) -> Iterator[None]:
        """获取一次请求配额：检查冷却期 → 等待最小间隔 → 发请求 → 记录时间戳。

        min_interval 允许按用途覆盖默认值：API 查询用 3.1 秒（§2），
        PDF 下载用 1.0 秒（§9.1）。两者共用同一把锁与同一份状态，
        因此"同时只允许单连接"对 API 和 PDF 都成立。
        """
        interval = self.min_interval if min_interval is None else min_interval
        with _FileLock(self.lock_path):
            state = self._read_state()
            until = float(state.get("cooldown_until", 0) or 0)
            now = time.time()
            if until > now:
                raise CooldownError(f"arXiv 冷却期内，剩余 {until - now:.0f} 秒，本次请求直接失败")

            last = float(state.get("last_request_at", 0) or 0)
            wait = last + interval - now
            if wait > 0:
                logger.debug("arXiv 限速等待 %.2f 秒", wait)
                time.sleep(wait)

            yield

            state = self._read_state()
            state["last_request_at"] = time.time()
            self._write_state(state)


# ---------------------------------------------------------------- 查询构造


def format_arxiv_datetime(dt: datetime) -> str:
    """arXiv submittedDate 过滤格式：YYYYMMDDTTTT（24 小时制，精确到分钟，GMT）。"""
    return dt.astimezone(timezone.utc).strftime("%Y%m%d%H%M")


def build_search_query(group: QueryGroup, window_from: datetime, window_to: datetime) -> str:
    """按子方向分组把关键词用 OR 合并成一个查询（§2 Stage 1：每轮 5～8 个查询）。"""
    cats = " OR ".join(f"cat:{c}" for c in group.categories)
    if len(group.categories) > 1:
        cats = f"({cats})"

    kws = " OR ".join(f'{group.field}:"{kw}"' for kw in group.keywords)
    if len(group.keywords) > 1:
        kws = f"({kws})"

    date_range = (
        f"submittedDate:[{format_arxiv_datetime(window_from)} "
        f"TO {format_arxiv_datetime(window_to)}]"
    )
    return f"{cats} AND {kws} AND {date_range}"


def build_url(search_query: str, start: int) -> str:
    params = {
        "search_query": search_query,
        "start": start,
        "max_results": cfg.ARXIV_MAX_RESULTS_PER_PAGE,
        "sortBy": "submittedDate",  # §2 Stage 1：排序固定
        "sortOrder": "descending",
    }
    return f"{cfg.ARXIV_BASE_URL}?{urlencode(params)}"


# ---------------------------------------------------------------- 抓取


@dataclass
class FetchResult:
    query_id: str
    search_query: str
    records: list[PaperRecord] = field(default_factory=list)
    total_results: int = 0
    pages_fetched: int = 0
    requests_made: int = 0
    cache_hits: int = 0
    truncated: bool = False
    dropped_out_of_window: int = 0


class ArxivClient:
    def __init__(
        self,
        user_agent: str,
        cache_dir: Path | None = None,
        gate: ArxivGate | None = None,
        session: requests.Session | None = None,
        cache_ttl_seconds: int = cfg.ARXIV_CACHE_TTL_SECONDS,
    ) -> None:
        self.user_agent = user_agent
        self.cache_dir = cache_dir or cfg.ARXIV_CACHE_DIR
        self.gate = gate or ArxivGate()
        self.cache_ttl_seconds = cache_ttl_seconds
        self.session = session or requests.Session()
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------- 缓存

    def _cache_paths(self, url: str) -> tuple[Path, Path]:
        digest = hashlib.sha1(url.encode("utf-8")).hexdigest()
        return self.cache_dir / f"{digest}.xml", self.cache_dir / f"{digest}.meta.json"

    def _read_cache(self, url: str) -> str | None:
        xml_path, meta_path = self._cache_paths(url)
        if not xml_path.is_file():
            return None
        if meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                fetched_at = float(meta.get("fetched_at", 0) or 0)
            except (json.JSONDecodeError, OSError, ValueError):
                fetched_at = 0.0
        else:
            fetched_at = xml_path.stat().st_mtime

        if time.time() - fetched_at > self.cache_ttl_seconds:
            return None
        try:
            return xml_path.read_text(encoding="utf-8")
        except OSError:
            return None

    def _write_cache(self, url: str, xml_text: str) -> None:
        xml_path, meta_path = self._cache_paths(url)
        xml_path.write_text(xml_text, encoding="utf-8")
        meta_path.write_text(
            json.dumps(
                {"url": url, "fetched_at": time.time(), "fetched_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")},
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    # -------------------------------------------------------- 请求

    def _http_get(self, url: str) -> str:
        headers = {"User-Agent": self.user_agent}
        last_exc: Exception | None = None
        for attempt, delay in enumerate((0, *NETWORK_RETRY_DELAYS), start=1):
            if delay:
                logger.warning("arXiv 请求失败，%d 秒后重试（第 %d 次）", delay, attempt)
                time.sleep(delay)
            try:
                with self.gate.request_slot():
                    response = self.session.get(url, headers=headers, timeout=REQUEST_TIMEOUT_SECONDS)
                    if response.status_code in (429, 503):
                        retry_after = _parse_retry_after(response.headers.get("Retry-After"))
                        cooldown = (
                            retry_after
                            if retry_after is not None
                            else cfg.ARXIV_COOLDOWN_DEFAULT_SECONDS
                        )
                        self.gate.set_cooldown(cooldown)
                        raise CooldownError(
                            f"arXiv 返回 {response.status_code}，已进入 {cooldown:.0f} 秒冷却期"
                        )
                    response.raise_for_status()
                    return response.text
            except CooldownError:
                raise
            except requests.RequestException as exc:
                last_exc = exc
        raise ArxivError(f"arXiv 请求失败（已重试 {len(NETWORK_RETRY_DELAYS)} 次）：{last_exc}")

    def fetch_url(self, url: str) -> tuple[str, bool]:
        """返回 (xml, from_cache)。命中缓存则不发请求（§18.2 验收 2）。"""
        cached = self._read_cache(url)
        if cached is not None:
            logger.debug("缓存命中：%s", url)
            return cached, True
        xml_text = self._http_get(url)
        # 先落盘再解析：解析出 bug 时不必重新请求 arXiv（保护配额）
        self._write_cache(url, xml_text)
        return xml_text, False

    # -------------------------------------------------------- 分页抓取

    def fetch_group(
        self,
        group: QueryGroup,
        window_from: datetime,
        window_to: datetime,
    ) -> FetchResult:
        search_query = build_search_query(group, window_from, window_to)
        result = FetchResult(query_id=group.id, search_query=search_query)

        start = 0
        page_size = cfg.ARXIV_MAX_RESULTS_PER_PAGE
        for page in range(cfg.ARXIV_MAX_PAGES):
            url = build_url(search_query, start)
            xml_text, from_cache = self.fetch_url(url)
            if from_cache:
                result.cache_hits += 1
            else:
                result.requests_made += 1

            try:
                feed = parse_atom(xml_text)
            except ParseError as exc:
                raise ArxivError(f"arXiv 返回格式异常（查询 {group.id}）：{exc}") from exc

            if page == 0:
                result.total_results = feed.total_results
                if feed.total_results > cfg.ARXIV_MAX_TOTAL_RESULTS:
                    raise TooManyResultsError(
                        f"查询 {group.id} 命中 {feed.total_results} 条，超过单查询上限 "
                        f"{cfg.ARXIV_MAX_TOTAL_RESULTS}。请缩小时间窗或拆分查询。"
                    )

            result.pages_fetched += 1
            for record in feed.entries:
                # §2 Stage 1：日期范围写进 search_query 时命中结果会整体后移，
                # 必须在客户端按 published 再次过滤，不能信任返回顺序。
                if _in_window(record.submitted_date, window_from, window_to):
                    result.records.append(record)
                else:
                    result.dropped_out_of_window += 1

            if len(feed.entries) < page_size:
                break
            start += page_size
            if result.total_results and start >= result.total_results:
                break
        else:
            result.truncated = True
            logger.warning(
                "查询 %s 命中 %d 条，已达 max_pages=%d（%d 条）上限，未取全。"
                "请缩小时间窗或拆分关键词分组。",
                group.id,
                result.total_results,
                cfg.ARXIV_MAX_PAGES,
                cfg.ARXIV_MAX_PAGES * page_size,
            )

        return result


def _in_window(submitted_utc: str, window_from: datetime, window_to: datetime) -> bool:
    if not submitted_utc:
        return False
    try:
        dt = datetime.strptime(submitted_utc, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    except ValueError:
        return False
    return window_from <= dt <= window_to


# ---------------------------------------------------------------- PDF 下载


class PdfFetchError(ArxivError):
    """PDF 下载失败（网络、状态码或响应头不符合预期）。"""


class PdfFetcher:
    """PDF 下载（§9.1）。

    走与 API 查询相同的全局锁与冷却期（保证"同时只允许单连接"），
    但最小间隔按 §9.1 用 1 秒，而不是 API 的 3.1 秒。
    """

    def __init__(
        self,
        user_agent: str,
        gate: ArxivGate | None = None,
        session: requests.Session | None = None,
    ) -> None:
        self.user_agent = user_agent
        self.gate = gate or ArxivGate()
        self.session = session or requests.Session()

    def fetch(self, url: str) -> tuple[bytes, str]:
        """返回 (PDF 字节, Content-Type)。失败抛 PdfFetchError。"""
        headers = {"User-Agent": self.user_agent}
        try:
            with self.gate.request_slot(min_interval=cfg.DOWNLOAD_INTERVAL_SECONDS):
                response = self.session.get(
                    url, headers=headers, timeout=REQUEST_TIMEOUT_SECONDS, stream=False
                )
                status = getattr(response, "status_code", 200)
                if status in (429, 503):
                    retry_after = _parse_retry_after(
                        (getattr(response, "headers", {}) or {}).get("Retry-After")
                    )
                    cooldown = (
                        retry_after
                        if retry_after is not None
                        else cfg.ARXIV_COOLDOWN_DEFAULT_SECONDS
                    )
                    self.gate.set_cooldown(cooldown)
                    raise PdfFetchError(f"HTTP {status}，已进入 {cooldown:.0f} 秒冷却期")
                if status != 200:
                    raise PdfFetchError(f"HTTP {status}")
                content_type = (getattr(response, "headers", {}) or {}).get("Content-Type", "")
                return response.content, content_type
        except CooldownError as exc:
            raise PdfFetchError(str(exc)) from exc
        except requests.RequestException as exc:
            raise PdfFetchError(f"网络错误：{exc}") from exc


def _parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    text = value.strip()
    if text.isdigit():
        return float(text)
    try:
        dt = parsedate_to_datetime(text)
    except (TypeError, ValueError):
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return max(0.0, (dt - datetime.now(timezone.utc)).total_seconds())
