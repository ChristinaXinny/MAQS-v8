"""Configuration Loader Module"""
import yaml
from pathlib import Path
from typing import Dict, Any


class ConfigLoader:
    """Configuration file loader"""

    def __init__(self, config_path: str = "config/config.yaml"):
        """
        Initialize config loader

        Args:
            config_path: configuration file path
        """
        self.config_path = Path(config_path)
        self.config = self._load_config()

    def _load_config(self) -> Dict[str, Any]:
        """Load YAML configuration file"""
        if not self.config_path.exists():
            raise FileNotFoundError(f"Config file not found: {self.config_path}")

        with open(self.config_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)

    def get(self, key: str, default: Any = None) -> Any:
        """
        Get configuration item

        Args:
            key: config key, supports dot-separated nested keys (e.g., 'model.lstm.hidden_dim')
            default: default value

        Returns:
            config value
        """
        keys = key.split('.')
        value = self.config

        for k in keys:
            if isinstance(value, dict):
                value = value.get(k)
                if value is None:
                    return default
            else:
                return default

        return value if value is not None else default

    def get_stocks(self) -> list:
        """Get stock list"""
        return self.get('stocks.tickers', [])

    def get_paths(self) -> Dict[str, str]:
        """Get all path configurations"""
        return self.get('paths', {})

    def get_model_config(self) -> Dict[str, Any]:
        """Get model configuration"""
        return self.get('model', {})

    def get_llm_config(self) -> Dict[str, Any]:
        """Get LLM configuration"""
        return self.get('llm', {})
