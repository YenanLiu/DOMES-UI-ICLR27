"""DOMES-UI planner."""

from .structured_memory_agent import StructuredMemoryAgent

MULTI_AGENTS_CONFIGS = {
    "structured_memory_agent": {
        "class": StructuredMemoryAgent,
        "needs_api_key": True,
    },
}
