"""
Logging configuration — uses loguru + rich for beautiful console output.
Import this module at the top of any script.
"""

import sys
import os
from loguru import logger
from dotenv import load_dotenv

load_dotenv()

LOG_DIR = "logs"
os.makedirs(LOG_DIR, exist_ok=True)

# Remove default loguru handler
logger.remove()

# ── Console handler (rich colours) ────────────────────────────────────────────
logger.add(
    sys.stdout,
    colorize=True,
    format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{line}</cyan> — <level>{message}</level>",
    level="DEBUG",
)

# ── File handler (rotating, keeps last 7 days) ────────────────────────────────
logger.add(
    os.path.join(LOG_DIR, "app_{time:YYYY-MM-DD}.log"),
    rotation="00:00",       # new file each midnight
    retention="7 days",
    compression="zip",
    level="INFO",
    encoding="utf-8",
)

__all__ = ["logger"]
