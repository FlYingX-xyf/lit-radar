"""配置载入与校验 + 路径/限速等常量。

§15.1 配置瘦身原则：路径、arXiv 基础 URL 与限速值、LLM 的 temperature/timeout/
max_retries/min_interval、下载间隔、磁盘余量阈值全部写在本文件常量里；
YAML 只保留"我可能会想调"的项。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

# ---------------------------------------------------------------- 路径常量

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = PROJECT_ROOT / "config"
DATA_DIR = PROJECT_ROOT / "data"
DIR_INBOX = DATA_DIR / "01_Inbox"
DIR_LOGS = DATA_DIR / "02_Logs"
DIR_READING = DATA_DIR / "03_Reading"
DIR_ARCHIVE = DATA_DIR / "04_Archive"
DIR_QUARANTINE = DATA_DIR / "05_Quarantine"
DIR_TRASH = DATA_DIR / "06_Trash"
DB_DIR = PROJECT_ROOT / "db"
DB_PATH = DB_DIR / "literature.db"
CACHE_DIR = PROJECT_ROOT / "cache"
ARXIV_CACHE_DIR = CACHE_DIR / "arxiv"
ARXIV_GATE_LOCK = CACHE_DIR / "arxiv_gate.lock"
ARXIV_GATE_STATE = CACHE_DIR / "arxiv_gate.json"  # §12：429/503 冷却期状态
EXPORTS_DIR = PROJECT_ROOT / "exports"
REPORTS_DIR = PROJECT_ROOT / "reports"
LOG_DIR = PROJECT_ROOT / "logs"
RUN_LOG_DIR = LOG_DIR / "runs"

ALL_DIRS = (
    DIR_INBOX,
    DIR_LOGS,
    DIR_READING,
    DIR_ARCHIVE,
    DIR_QUARANTINE,
    DIR_TRASH,
    DB_DIR,
    ARXIV_CACHE_DIR,
    EXPORTS_DIR,
    REPORTS_DIR,
    RUN_LOG_DIR,
)

# ---------------------------------------------------------------- arXiv 常量（§2 Stage 1）

# 基础 URL 硬编码 https，禁止 http（会 301）
ARXIV_BASE_URL = "https://export.arxiv.org/api/query"
ARXIV_MIN_INTERVAL_SECONDS = 3.1  # 每 3 秒最多 1 次请求
ARXIV_MAX_RESULTS_PER_PAGE = 100  # 固定 max_results=100，用 start 分页
ARXIV_MAX_PAGES = 20  # 单查询最多 2,000 条
ARXIV_MAX_TOTAL_RESULTS = 30_000  # 单次查询上限，超出则报错不静默截断
ARXIV_CACHE_TTL_SECONDS = 24 * 3600  # 原始响应缓存 TTL
ARXIV_COOLDOWN_DEFAULT_SECONDS = 600  # 429/503 冷却期默认值
ARXIV_USER_AGENT_TEMPLATE = (
    "lowview-sod-discovery/2.0 (local research tool; mailto:{email})"
)
ARXIV_CONTACT_PLACEHOLDER = "unconfigured@example.invalid"
# arXiv 联系邮箱的环境变量名。邮箱是私人信息，与 API key 一样只从环境变量读取，
# 不写进 config/settings.yaml（该文件会提交到版本库）。
ARXIV_CONTACT_EMAIL_ENV = "ARXIV_CONTACT_EMAIL"

# ---------------------------------------------------------------- 下载常量（§9）

DOWNLOAD_INTERVAL_SECONDS = 1.0
MIN_PDF_BYTES = 10 * 1024
MIN_FREE_DISK_MB = 500

# ---------------------------------------------------------------- LLM 常量（§7.6）

LLM_TEMPERATURE = 0.0
LLM_TIMEOUT_SECONDS = 60
LLM_MAX_RETRIES = 2
LLM_JSON_RETRIES = 2
LLM_MIN_INTERVAL_SECONDS = 1.0

# ---------------------------------------------------------------- 枚举（§1.4 / §5.1）

SOURCE_ARXIV = "arxiv"

# 子方向枚举（低视角小目标检测方向）
SUBDIRECTIONS = (
    "SOD",       # Small Object Detection          小目标检测
    "TINY",      # Tiny Object Detection           微小目标检测
    "IRSTD",     # Infrared Small Target Detection 红外小目标检测
    "UAV",       # UAV / Aerial Imagery            无人机与航拍
    "LOWVIEW",   # Low-Viewpoint Perception        低视角 / 近地面感知
    "EGO",       # Egocentric Robot Perception     机器人第一人称感知
    "DET",       # General Object Detection        通用目标检测
    "OTHER",     # 其他相关方向
)

STATUSES = (
    "DISCOVERED",
    "PENDING_SCORE",
    "SCORED",
    "QUEUED",
    "DOWNLOADED",
    "DOWNLOAD_FAILED",
    "QUARANTINED",
    "READING",
    "ARCHIVED",
)

# §5.1 允许的状态转移（ARCHIVED 之后没有 status 转移：TRASHED 用 trashed_at 表示）
ALLOWED_TRANSITIONS: dict[str, frozenset[str]] = {
    "DISCOVERED": frozenset({"PENDING_SCORE", "SCORED"}),
    "PENDING_SCORE": frozenset({"SCORED"}),
    "SCORED": frozenset({"QUEUED", "QUARANTINED"}),
    "QUEUED": frozenset({"DOWNLOADED", "DOWNLOAD_FAILED"}),
    "DOWNLOADED": frozenset({"READING", "QUARANTINED"}),
    "DOWNLOAD_FAILED": frozenset({"QUEUED"}),
    "QUARANTINED": frozenset({"QUEUED"}),
    "READING": frozenset({"ARCHIVED"}),
    "ARCHIVED": frozenset(),
}

HUMAN_DECISIONS = ("KEEP", "REJECT", "RESTORE")
HUMAN_PRIORITIES = ("HIGH", "NORMAL", "LOW")
SCORING_METHODS = ("LLM", "RULE_BASED")
CONFIDENCE_LEVELS = ("HIGH", "MEDIUM", "LOW")
DOWNLOAD_MODES = ("threshold", "all")

SCHEMA_VERSION = 2


class ConfigError(Exception):
    """配置校验失败（§12：启动即退出，不发任何网络请求）。"""


# ---------------------------------------------------------------- 数据结构


@dataclass(frozen=True)
class QueryGroup:
    id: str
    categories: tuple[str, ...]
    field: str
    keywords: tuple[str, ...]
    subdirection_hint: str


@dataclass(frozen=True)
class Band:
    name: str
    min: float
    max: float
    download: bool
    reading_mode: str | None


@dataclass(frozen=True)
class Dimension:
    name: str
    weight: float
    min: float
    max: float


@dataclass(frozen=True)
class RuleScoring:
    title_hit_weight: float
    abstract_hit_weight: float
    cat_bonus_task: dict[str, float]
    cat_bonus_cv: dict[str, float]
    exclude_penalty: float


@dataclass(frozen=True)
class ReviewRule:
    border_margin: float
    min_abstract_length: int


@dataclass(frozen=True)
class VisualGate:
    """视觉门控：cv_score 过低时把总分压到下载门槛以下（不静默淘汰）。"""

    enabled: bool = True
    max_cv_score: float = 2.0
    cap_final_score: float = 4.9


@dataclass(frozen=True)
class ScoringConfig:
    version: int
    dimensions: dict[str, Dimension]
    bands: tuple[Band, ...]
    rule_scoring: RuleScoring
    review: ReviewRule
    visual_gate: VisualGate = VisualGate()

    def band_for(self, score: float) -> Band:
        """按分数分档。§7.3：调用方必须先四舍五入到一位小数再分档。"""
        for band in self.bands:
            if band.min <= score <= band.max:
                return band
        raise ConfigError(f"分数 {score} 不落在任何档位区间内，请检查 scoring.yaml 的 bands")


@dataclass(frozen=True)
class WindowConfig:
    first_run_days: int
    lookback_days: int


@dataclass(frozen=True)
class DownloadConfig:
    mode: str
    threshold: float


@dataclass(frozen=True)
class LLMConfig:
    enabled: bool
    provider: str
    base_url_env: str
    api_key_env: str
    model_env: str
    max_calls_per_run: int
    prompt_version: str


@dataclass(frozen=True)
class Config:
    contact_email: str
    window: WindowConfig
    download: DownloadConfig
    llm: LLMConfig
    prune_default_days: int
    groups: tuple[QueryGroup, ...]
    rule_keywords: dict[str, tuple[str, ...]]
    exclude: tuple[str, ...]
    scoring: ScoringConfig = field(repr=False)

    @property
    def user_agent(self) -> str:
        email = self.contact_email.strip() or ARXIV_CONTACT_PLACEHOLDER
        return ARXIV_USER_AGENT_TEMPLATE.format(email=email)

    @property
    def contact_email_missing(self) -> bool:
        return not self.contact_email.strip()


# ---------------------------------------------------------------- 载入与校验


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ConfigError(f"配置文件不存在：{path}")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"配置文件 YAML 解析失败：{path} ({exc})") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"配置文件顶层必须是映射：{path}")
    return data


def _require(cond: bool, message: str) -> None:
    if not cond:
        raise ConfigError(message)


def ensure_dirs() -> None:
    """确保项目目录存在（data/ db/ cache/ 在 .gitignore 中，克隆后需要重建）。"""
    for path in ALL_DIRS:
        path.mkdir(parents=True, exist_ok=True)


def _check_paths_writable() -> None:
    for path in ALL_DIRS:
        _require(path.is_dir(), f"目录不存在：{path}")
        _require(
            os.access(path, os.W_OK),
            f"目录不可写：{path}",
        )


def _load_settings() -> dict[str, Any]:
    raw = _read_yaml(CONFIG_DIR / "settings.yaml")
    project = raw.get("project") or {}
    window = raw.get("window") or {}
    download = raw.get("download") or {}
    llm = raw.get("llm") or {}
    prune = raw.get("prune") or {}

    # 邮箱是私人信息：优先从环境变量读（.env，已被 .gitignore 覆盖）。
    # settings.yaml 里的 contact_email 仅作旧配置的回退，提交版本库时应留空。
    env_name = str(project.get("contact_email_env", ARXIV_CONTACT_EMAIL_ENV) or ARXIV_CONTACT_EMAIL_ENV)
    contact_email = os.environ.get(env_name, "").strip()
    if not contact_email:
        contact_email = str(project.get("contact_email", "") or "").strip()

    first_run_days = int(window.get("first_run_days", 7))
    lookback_days = int(window.get("lookback_days", 3))
    _require(first_run_days >= 1, "settings.yaml: window.first_run_days 必须 >= 1")
    _require(lookback_days >= 0, "settings.yaml: window.lookback_days 必须 >= 0")

    mode = str(download.get("mode", "threshold"))
    _require(
        mode in DOWNLOAD_MODES,
        f"settings.yaml: download.mode 必须是 {DOWNLOAD_MODES} 之一，实际为 {mode!r}",
    )
    threshold = float(download.get("threshold", 5.0))
    _require(0.0 <= threshold <= 10.0, "settings.yaml: download.threshold 必须在 [0, 10] 内")

    max_calls = int(llm.get("max_calls_per_run", 200))
    _require(max_calls >= 1, "settings.yaml: llm.max_calls_per_run 必须 >= 1")
    prompt_version = str(llm.get("prompt_version", "v1"))
    _require(bool(prompt_version), "settings.yaml: llm.prompt_version 不能为空")
    prompt_file = CONFIG_DIR / "prompts" / f"scoring_{prompt_version}.md"
    _require(
        prompt_file.is_file(),
        f"settings.yaml: llm.prompt_version={prompt_version!r} 对应的提示词文件不存在：{prompt_file}",
    )

    return {
        "contact_email": contact_email,
        "window": WindowConfig(first_run_days=first_run_days, lookback_days=lookback_days),
        "download": DownloadConfig(mode=mode, threshold=threshold),
        "llm": LLMConfig(
            enabled=bool(llm.get("enabled", True)),
            provider=str(llm.get("provider", "openai_compatible")),
            base_url_env=str(llm.get("base_url_env", "LLM_BASE_URL")),
            api_key_env=str(llm.get("api_key_env", "LLM_API_KEY")),
            model_env=str(llm.get("model_env", "LLM_MODEL")),
            max_calls_per_run=max_calls,
            prompt_version=prompt_version,
        ),
        "prune_default_days": int(prune.get("default_days", 90)),
    }


def _load_keywords() -> tuple[tuple[QueryGroup, ...], dict[str, tuple[str, ...]], tuple[str, ...]]:
    raw = _read_yaml(CONFIG_DIR / "keywords.yaml")
    groups_raw = raw.get("groups") or []
    _require(bool(groups_raw), "keywords.yaml: groups 不能为空")

    groups: list[QueryGroup] = []
    seen_ids: set[str] = set()
    for item in groups_raw:
        _require(isinstance(item, dict), "keywords.yaml: groups 的每一项必须是映射")
        gid = str(item.get("id", "") or "").strip()
        _require(bool(gid), "keywords.yaml: 存在缺少 id 的查询分组")
        _require(gid not in seen_ids, f"keywords.yaml: 查询分组 id 重复：{gid}")
        seen_ids.add(gid)

        keywords = tuple(str(k).strip() for k in (item.get("keywords") or []) if str(k).strip())
        _require(bool(keywords), f"keywords.yaml: 分组 {gid} 的 keywords 不能为空")
        categories = tuple(str(c).strip() for c in (item.get("categories") or []) if str(c).strip())
        _require(bool(categories), f"keywords.yaml: 分组 {gid} 的 categories 不能为空")
        field_name = str(item.get("field", "abs")).strip()
        _require(
            field_name in ("abs", "ti", "all"),
            f"keywords.yaml: 分组 {gid} 的 field 必须是 abs/ti/all 之一，实际为 {field_name!r}",
        )
        hint = str(item.get("subdirection_hint", "OTHER")).strip()
        _require(
            hint in SUBDIRECTIONS,
            f"keywords.yaml: 分组 {gid} 的 subdirection_hint={hint!r} 不在固定枚举内",
        )
        groups.append(
            QueryGroup(
                id=gid,
                categories=categories,
                field=field_name,
                keywords=keywords,
                subdirection_hint=hint,
            )
        )

    rule_raw = raw.get("rule_keywords") or {}
    rule_keywords: dict[str, tuple[str, ...]] = {}
    for key in ("task", "cv"):
        words = tuple(str(w).strip() for w in (rule_raw.get(key) or []) if str(w).strip())
        _require(bool(words), f"keywords.yaml: rule_keywords.{key} 不能为空")
        rule_keywords[key] = words

    exclude = tuple(str(w).strip() for w in (raw.get("exclude") or []) if str(w).strip())
    return tuple(groups), rule_keywords, exclude


def _load_scoring() -> ScoringConfig:
    raw = _read_yaml(CONFIG_DIR / "scoring.yaml")
    version = int(raw.get("version", 1))

    dims_raw = raw.get("dimensions") or {}
    _require(bool(dims_raw), "scoring.yaml: dimensions 不能为空")
    dimensions: dict[str, Dimension] = {}
    for name, spec in dims_raw.items():
        _require(isinstance(spec, dict), f"scoring.yaml: dimensions.{name} 必须是映射")
        dimensions[name] = Dimension(
            name=name,
            weight=float(spec.get("weight", 0.0)),
            min=float(spec.get("min", 0)),
            max=float(spec.get("max", 10)),
        )
    total_weight = sum(d.weight for d in dimensions.values())
    _require(
        abs(total_weight - 1.0) < 1e-9,
        f"scoring.yaml: 维度权重和必须为 1.0，实际为 {total_weight}",
    )
    for dim in dimensions.values():
        _require(
            dim.min == 0 and dim.max == 10,
            f"scoring.yaml: 维度 {dim.name} 的取值范围必须是 0～10",
        )

    bands_raw = raw.get("bands") or []
    _require(bool(bands_raw), "scoring.yaml: bands 不能为空")
    bands = tuple(
        Band(
            name=str(b["name"]),
            min=float(b["min"]),
            max=float(b["max"]),
            download=bool(b.get("download", False)),
            reading_mode=(str(b["reading_mode"]) if b.get("reading_mode") else None),
        )
        for b in bands_raw
    )
    # §15.1：阈值单调。档位必须按 min 升序、首尾相接、覆盖 0～10
    ordered = sorted(bands, key=lambda b: b.min)
    _require(ordered[0].min == 0.0, "scoring.yaml: bands 必须覆盖 0.0")
    _require(ordered[-1].max == 10.0, "scoring.yaml: bands 必须覆盖 10.0")
    for prev, curr in zip(ordered, ordered[1:]):
        _require(
            prev.max < curr.min,
            f"scoring.yaml: bands 区间必须单调且不重叠，{prev.name}[{prev.min},{prev.max}] "
            f"与 {curr.name}[{curr.min},{curr.max}] 冲突",
        )
        _require(
            abs(curr.min - round(prev.max + 0.1, 1)) < 1e-9,
            f"scoring.yaml: bands 区间必须首尾相接（一位小数），{prev.name} 结束于 "
            f"{prev.max}，{curr.name} 起始于 {curr.min}",
        )

    rule_raw = raw.get("rule_scoring") or {}
    cat_task = rule_raw.get("cat_bonus_task") or {}
    cat_cv = rule_raw.get("cat_bonus_cv") or {}
    rule_scoring = RuleScoring(
        title_hit_weight=float(rule_raw.get("title_hit_weight", 2.0)),
        abstract_hit_weight=float(rule_raw.get("abstract_hit_weight", 1.0)),
        cat_bonus_task={str(k): float(v) for k, v in cat_task.items()},
        cat_bonus_cv={str(k): float(v) for k, v in cat_cv.items()},
        exclude_penalty=float(rule_raw.get("exclude_penalty", 0.5)),
    )
    _require(
        rule_scoring.title_hit_weight >= rule_scoring.abstract_hit_weight >= 0,
        "scoring.yaml: rule_scoring 命中权重必须满足 title >= abstract >= 0",
    )

    review_raw = raw.get("review") or {}
    review = ReviewRule(
        border_margin=float(review_raw.get("border_margin", 0.3)),
        min_abstract_length=int(review_raw.get("min_abstract_length", 100)),
    )
    _require(review.border_margin >= 0, "scoring.yaml: review.border_margin 必须 >= 0")

    gate_raw = raw.get("visual_gate") or {}
    visual_gate = VisualGate(
        enabled=bool(gate_raw.get("enabled", True)),
        max_cv_score=float(gate_raw.get("max_cv_score", 2.0)),
        cap_final_score=float(gate_raw.get("cap_final_score", 4.9)),
    )
    _require(
        0.0 <= visual_gate.max_cv_score <= 10.0,
        "scoring.yaml: visual_gate.max_cv_score 必须在 [0, 10] 内",
    )
    _require(
        0.0 <= visual_gate.cap_final_score <= 10.0,
        "scoring.yaml: visual_gate.cap_final_score 必须在 [0, 10] 内",
    )

    return ScoringConfig(
        version=version,
        dimensions=dimensions,
        bands=bands,
        rule_scoring=rule_scoring,
        review=review,
        visual_gate=visual_gate,
    )


def load_config() -> Config:
    """载入 config/ 下所有配置并校验。校验失败抛 ConfigError（不发任何网络请求）。"""
    settings = _load_settings()
    groups, rule_keywords, exclude = _load_keywords()
    scoring = _load_scoring()
    _check_paths_writable()

    return Config(
        contact_email=settings["contact_email"],
        window=settings["window"],
        download=settings["download"],
        llm=settings["llm"],
        prune_default_days=settings["prune_default_days"],
        groups=groups,
        rule_keywords=rule_keywords,
        exclude=exclude,
        scoring=scoring,
    )
