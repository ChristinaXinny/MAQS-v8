"""Base Agent Module"""
from abc import ABC, abstractmethod
from typing import Any, Dict
from loguru import logger


class BaseAgent(ABC):
    """Base Agent class"""

    def __init__(self, name: str, config: Dict[str, Any] = None):
        """
        Initialize agent

        Args:
            name: agent name
            config: config dict
        """
        self.name = name
        self.config = config or {}
        logger.info(f"Initializing agent: {self.name}")

    def log_start(self):
        """Log task start"""
        logger.info(f"[{self.name}] Task started")

    def log_complete(self, result: Any = None):
        """Log task completion"""
        logger.info(f"[{self.name}] Task completed")
        if result:
            logger.debug(f"[{self.name}] Result: {result}")

    def log_error(self, error: Exception):
        """Log error"""
        logger.error(f"[{self.name}] Error: {str(error)}")


class ExecutableAgent(BaseAgent):
    """Executable agent base class - needs to implement execute method"""

    @abstractmethod
    def execute(self, *args, **kwargs) -> Any:
        """
        Execute agent task

        Subclasses must implement this method
        """
        pass
