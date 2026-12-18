"""Grounding executors used by DOMES-UI."""

AGENT_CONFIGS = {
    "grounding": {
        "class": None,
        "needs_api_key": False,
        "_lazy_import": "grounding.GroundingAgent",
    },
}


def _get_agent_class(agent_type: str):
    """Return the executor class, importing it on first use."""
    config = AGENT_CONFIGS.get(agent_type)
    if not config:
        return None
    agent_class = config.get("class")
    if agent_class is None and "_lazy_import" in config:
        module_name, class_name = config["_lazy_import"].rsplit(".", 1)
        module = __import__(f"agents.{module_name}", fromlist=[class_name])
        agent_class = getattr(module, class_name)
        config["class"] = agent_class
    return agent_class
