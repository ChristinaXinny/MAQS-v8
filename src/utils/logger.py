"""Logger Utility Module"""
import sys
from loguru import logger
from pathlib import Path


def setup_logger(
    log_file: str = "logs/app.log",
    level: str = "INFO",
    rotation: str = "500 MB",
    retention: str = "10 days"
):
    """
    Configure logging system

    Args:
        log_file: log file path
        level: log level
        rotation: log rotation size
        retention: log retention period
    """
    # remove default handler
    logger.remove()

    # add console output
    logger.add(
        sys.stderr,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
        level=level
    )

    # add file output
    log_path = Path(log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    logger.add(
        log_file,
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
        level=level,
        rotation=rotation,
        retention=retention,
        encoding="utf-8"
    )

    return logger


# default logger instance
log = setup_logger()
