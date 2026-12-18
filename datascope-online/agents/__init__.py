from agents.doubao_uitars_agent import DoubaoUITARSAgent
from agents.grounding_agent import GroundingAgent
from agents.qwen25vl_agent import Qwen25VLAgent
from agents.qwen25vl_agent_custom import Qwen25VLAgentCustom
from agents.uitars_agent import UITARSAgent
from agents.uivenus_agent import VenusNaviAgent

AGENT_CONFIGS = {
    "uivenus": {
        "class": VenusNaviAgent,
        "needs_api_key": False,
    },
    "uitars15": {
        "class": UITARSAgent,
        "needs_api_key": False,
    },
    "uitars15_doubao": {
        "class": DoubaoUITARSAgent,
        "needs_api_key": True,
    },
    "qwen25vl": {
        "class": Qwen25VLAgent,
        "needs_api_key": False,
    },
    "qwen25vl_custom": {
        "class": Qwen25VLAgentCustom,
        "needs_api_key": False,
    },
    "grounding": {
        "class": GroundingAgent,
        "needs_api_key": False,
    },
}
