"""统一日志格式与打点工具。"""
import logging
import os
import time
from contextlib import contextmanager

FORMAT = "%(asctime)s [%(module)s] [%(levelname)s] %(message)s"
DATE_FMT = "%Y-%m-%d %H:%M:%S"


def setup_logging(level: str | None = None) -> None:
    """配置根日志器，输出到 stdout。"""
    lvl = level or os.environ.get("LOG_LEVEL", "INFO")
    logging.basicConfig(
        level=getattr(logging, lvl.upper(), logging.INFO),
        format=FORMAT,
        datefmt=DATE_FMT,
        force=True,
    )


def get_logger(name: str) -> logging.Logger:
    """获取模块级日志器。"""
    return logging.getLogger(name)


@contextmanager
def elapsed(logger: logging.Logger, label: str):
    """上下文管理器，自动记录耗时。"""
    t0 = time.perf_counter()
    try:
        yield
    finally:
        dt = time.perf_counter() - t0
        logger.info("%s: elapsed=%.1fs", label, dt)
