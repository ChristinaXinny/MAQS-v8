"""Common Helper Functions"""
import os
from pathlib import Path
from typing import Any, Dict
from dotenv import load_dotenv


def load_env():
    """Load environment variables"""
    load_dotenv()


def get_env(key: str, default: Any = None) -> Any:
    """
    Get environment variable

    Args:
        key: environment variable key
        default: default value

    Returns:
        environment variable value
    """
    # auto-load .env file
    load_dotenv()
    return os.getenv(key, default)


def ensure_dir(path: str) -> Path:
    """
    Ensure directory exists, create if not

    Args:
        path: directory path

    Returns:
        Path object
    """
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def flatten_dict(d: Dict, parent_key: str = '', sep: str = '.') -> Dict:
    """
    Flatten nested dictionary

    Args:
        d: nested dictionary
        parent_key: parent key
        sep: separator

    Returns:
        flattened dictionary
    """
    items = []
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k
        if isinstance(v, dict):
            items.extend(flatten_dict(v, new_key, sep=sep).items())
        else:
            items.append((new_key, v))
    return dict(items)
