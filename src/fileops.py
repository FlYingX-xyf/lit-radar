"""文件操作（§9.4 / §13）。

**本模块只做移动，不做删除。** 全项目唯一允许删除的两处是：
1. `downloader.py` 删除**本次 run 自己生成的** `.part` 临时文件（§9.3）；
2. P5 的 `purge-trash`（只作用于 `data/06_Trash/`，需手动输入 DELETE）。

因此这里所有函数都遵循：目标已存在时**不覆盖、不删除源文件**，只报告。
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path

from . import config as cfg

logger = logging.getLogger(__name__)


class FileOpError(Exception):
    """文件操作被拒绝（越界、类型不符等）。"""


@dataclass
class MoveResult:
    moved: bool
    new_path: Path | None = None
    reason: str = ""


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_within_project(path: Path) -> Path:
    """确保路径在项目目录内（§13.3：文件操作默认限制在项目目录内）。"""
    resolved = path.resolve()
    root = cfg.PROJECT_ROOT.resolve()
    if resolved != root and root not in resolved.parents:
        raise FileOpError(f"拒绝操作项目目录之外的路径：{path}")
    return resolved


def move_into(src: Path, dst_dir: Path) -> MoveResult:
    """把文件移动到目标目录。

    - 源文件不存在 → 不动，返回原因（幂等：重复导入时源文件已被移走）
    - 目标已存在 → **不覆盖、不删除源文件**，返回原因（§13.2 流水线不删除用户数据）
    - 目标目录不在项目内 → 抛 FileOpError
    """
    if not src.exists():
        return MoveResult(moved=False, reason="源文件不存在（可能已被移动过）")
    if not src.is_file():
        raise FileOpError(f"源路径不是文件：{src}")

    ensure_within_project(src)
    ensure_within_project(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    dst = dst_dir / src.name
    if dst.exists():
        same = dst.stat().st_size == src.stat().st_size and sha256_of(dst) == sha256_of(src)
        reason = (
            "目标已存在且内容相同，未移动（保留源文件，不删除）"
            if same
            else "目标已存在且内容不同，未移动（不覆盖、不删除）"
        )
        logger.warning("%s：%s -> %s", reason, src, dst)
        return MoveResult(moved=False, reason=reason)

    src.rename(dst)
    logger.info("文件已移动：%s -> %s", src.name, dst)
    return MoveResult(moved=True, new_path=dst)


def relative_to_project(path: Path) -> str:
    """登记到数据库用的相对路径（§8.3：file_path 为相对项目根的路径）。"""
    try:
        return str(path.resolve().relative_to(cfg.PROJECT_ROOT.resolve())).replace("\\", "/")
    except ValueError:
        return str(path).replace("\\", "/")


def resolve_project_path(relative: str) -> Path:
    """把数据库里的相对路径还原成绝对路径。"""
    return cfg.PROJECT_ROOT / relative
