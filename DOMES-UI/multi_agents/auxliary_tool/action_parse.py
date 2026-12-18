
import json


ACTION_ALIASES = {
    "click": ["tap", "press", "touch"],
    "long_press": ["long tap", "long press", "hold"],
    "input_text": ["type", "enter_text", "write", "enter"],
    "scroll": ["swipe", "fling"],
    "drag": ["drag", "drag_swipe", "swipe_drag"],
}
NORMALIZED_ACTION_MAP = {}
for standard_action, aliases in ACTION_ALIASES.items():
    NORMALIZED_ACTION_MAP[standard_action] = standard_action
    for alias in aliases:
        NORMALIZED_ACTION_MAP[alias.replace(" ", "_")] = standard_action
        NORMALIZED_ACTION_MAP[alias] = standard_action

def normalize_action_type(action_type: str) -> str:
    if not action_type:
        return None
    processed_type = action_type.lower().strip().replace(" ", "_")
    return NORMALIZED_ACTION_MAP.get(processed_type, action_type)


import re

def strip_code_fences(text: str) -> str:
    """Remove a surrounding markdown code fence."""
    text = text.strip()
    if not text.startswith("```"):
        return text

    lines = text.splitlines()
    # remove first line ``` or ```json
    if lines and lines[0].lstrip().startswith("```"):
        lines = lines[1:]
    # remove last line ``` if present
    if lines and lines[-1].strip().startswith("```"):
        lines = lines[:-1]

    return "\n".join(lines).strip()

def parse_action(plan_output: str) -> tuple[str, str, str, str]:
    """
    Parse the Thought, Action, Memory_Block, and Memory_Actions from planner agent output.
    """
    text = strip_code_fences(plan_output)

    matches = list(HEADER_RE.finditer(text))
    if not matches:
        raise ValueError(
            "Could not find any of Thought/Action/Memory_Block/Memory_Actions headers "
            f"in model output: {repr(plan_output[:300])}..."
        )

    blocks: dict[str, str] = {}

    for idx, m in enumerate(matches):
        key_raw = m.group(1)  # Thought / Action / Memory_Block / Memory / Memory_Actions
        inline_rest = (m.group(2) or "").lstrip()
        key = key_raw.lower()

        start_block = m.end()
        end_block = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        block_follow = text[start_block:end_block].strip()

        if inline_rest and block_follow:
            content = (inline_rest + "\n" + block_follow).strip()
        elif block_follow:
            content = block_follow
        else:
            content = inline_rest

        content = strip_code_fences(content).strip()
        
        if key == "memory_block" and key in blocks:
            if key_raw.lower() == "memory_block":
                blocks[key] = content  
            
        else:
            blocks[key] = content

    thought = blocks.get("thought", "").strip()
    action = blocks.get("action", "").strip()
    memory = blocks.get("memory_block", "").strip()
    memory_actions = blocks.get("memory_actions", "").strip()

    if not action:
        raise ValueError(
            "No valid Action: field found or it is empty in planner output. "
            f"Raw output head: {repr(plan_output[:300])}..."
        )

    if not memory:
        memory = "{}"
    if not memory_actions:
        memory_actions = "[]"

    return thought, action, memory, memory_actions


HEADER_RE = re.compile(
    r'^[ \t]*(Thought|Action|Memory_Block|Memory|Memory_Actions)\s*:(.*)$',
    re.IGNORECASE | re.MULTILINE
)

def parsing_response_to_android_world_env_action(plan_action: str):
    """
    Parse the JSON action from JT planner, normalize it, and convert to Android World format.
    """
    try:
        action_data = json.loads(plan_action)
        original_action_type = action_data.get("action_type")
        action_type = normalize_action_type(original_action_type)

        if not action_type:
            raise ValueError("Action type is missing or empty in the plan.")

        action_data["action_type"] = action_type

        if action_type in [
            "open_app", "click", "long_press", "answer", "navigate_home",
            "navigate_back", "scroll", "wait", "drag"
        ]:
            return action_data

        if action_type == "input_text":
            return {"action_type": "input_text", "text": action_data.get("text", "")}

        if action_type == "status":
            goal_status = action_data.get("goal_status")
            return {
                "action_type": "answer",
                "text": "task finished" if goal_status == "complete" else "task failed"
            }

        raise ValueError(f"Unsupported action_type: {action_type} (original: {original_action_type})")

    except json.JSONDecodeError as e:
        print(f"Error parsing JSON action: {e}")
        print(f"Raw plan_action: {repr(plan_action)}")
        raise ValueError(f"Invalid JSON format in plan_action: {plan_action}") from e
    except ValueError:
        raise
    except Exception as e:
        print(f"Error parsing plan action: {e}")
        print(f"Raw plan_action: {repr(plan_action)}")
        raise ValueError(f"Error parsing plan action: {plan_action}") from e

