import json
import re
from io import BytesIO
from typing import Any, Dict, List

import backoff
import openai
from google.api_core.exceptions import (
    BadRequest,
    InternalServerError,
    InvalidArgument,
    ResourceExhausted,
)
from openai import OpenAI
from PIL import Image
from requests.exceptions import SSLError

from agents.action_mapping import QWEN25VL_ACTION_MAP
from agents.utils import (
    ENV_FAIL_WORD,
    IMAGE_FACTOR,
    judge_scroll_direction,
    pil_to_base64,
    smart_resize,
)

MOBILE_QWEN25VL_PROMPT = """
You are a helpful assistant.

# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"name_for_human": "mobile_use", "name": "mobile_use", "description": "Use a touchscreen to interact with a mobile device, and take screenshots.* This is an interface to a mobile device with touchscreen. You can perform actions like clicking, typing, swiping, etc.* * The screen's resolution is 1092x2408.\n* Make sure to click any buttons, links, icons, etc with the cursor tip in the center of the element. Don't click boxes on their edges unless asked.", "parameters": {"properties": {"action": {"description": "The action to perform. The available actions are:\n* `click`: Click the point on the screen with coordinate (x, y).\n* `long_press`: Press the point on the screen with coordinate (x, y) for specified seconds.\n* `swipe`: Swipe from the starting point with coordinate (x, y) to the end point with coordinates2 (x2, y2).\n* `type`: Input the specified text into the activated input box.\n* `system_button`: Press the system button.\n* `open`: Open an app on the device.\n* `terminate`: Terminate the current task and report its completion status.", "enum": ["click", "long_press", "swipe", "type", "system_button", "open", "terminate"], "type": "string"}, "coordinate": {"description": "(x, y): The x (pixels from the left edge) and y (pixels from the top edge) coordinates to move the mouse to. Required only by `action=click`, `action=long_press`, and `action=swipe`.", "type": "array"}, "coordinate2": {"description": "(x, y): The x (pixels from the left edge) and y (pixels from the top edge) coordinates to move the mouse to. Required only by `action=swipe`.", "type": "array"}, "text": {"description": "Required only by `action=type`, and `action=open`.", "type": "string"}, "button": {"description": "Back means returning to the previous interface, Home means returning to the desktop. Required only by `action=system_button`", "enum": ["Back", "Home"], "type": "string"}, "status": {"description": "The status of the task. Required only by `action=terminate`.", "type": "string", "enum": ["success", "failure"]}}, "required": ["action"], "type": "object"}, "args_format": "Format the arguments as a JSON object."}}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>
"""

MOBILE_QWEN25VL_USER_TEMPLATE = """
The user query: {instruction}
Task progress (You have done the following operation on the current device): {steps}
Before answering, explain your reasoning step-by-step in <thinking></thinking> tags, and insert them before the <tool_call></tool_call> XML tags.
After answering, summarize your action in <conclusion></conclusion> tags, and insert them after the <tool_call></tool_call> XML tags."
"""


def parse_tagged_text(text: str) -> Dict[str, Any]:
    """Read the model response and decode the tool call."""

    pattern = r"<thinking>(.*?)</thinking>.*?<tool_call>(.*?)</tool_call>.*?<conclusion>(.*?)</conclusion>"
    tool_call_patch_pattern1 = (
        r"<thinking>(.*?)</thinking>.*?<tool_call>(.*?)📐.*?<conclusion>(.*?)</conclusion>"
    )
    tool_call_patch_pattern2 = (
        r"<thinking>(.*?)</thinking>.*?<tool_call>(.*?)⚗.*?<conclusion>(.*?)</conclusion>"
    )

    match = re.search(pattern, text, re.DOTALL)

    result = {"thinking": None, "tool_call": None, "conclusion": None}

    for pattern in [pattern, tool_call_patch_pattern1, tool_call_patch_pattern2]:
        match = re.search(pattern, text, re.DOTALL)
        if match:
            result = {
                "thinking": match.group(1).strip().strip('"'),
                "tool_call": match.group(2).strip().strip('"'),
                "conclusion": match.group(3).strip().strip('"'),
            }
            break

    try:
        if result["tool_call"]:
            result["tool_call"] = json.loads(result["tool_call"])
    except json.JSONDecodeError:
        raise ValueError("Invalid JSON")

    return result


def parse_action_to_structure_output(
    text,
    origin_resized_height,
    origin_resized_width,
    max_pixels=16384 * 28 * 28,
    min_pixels=100 * 28 * 28,
):
    text = text.strip()

    smart_resize_height, smart_resize_width = smart_resize(
        origin_resized_height,
        origin_resized_width,
        factor=IMAGE_FACTOR,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
    )

    results = parse_tagged_text(text)
    thinking = results["thinking"]
    tool_call = results["tool_call"]
    conclusion = results["conclusion"]
    action = tool_call["arguments"]

    if "coordinate" in action:
        coordinates = action["coordinate"]
        if len(coordinates) == 2:
            point_x, point_y = coordinates
        elif len(coordinates) == 4:
            x1, y1, x2, y2 = coordinates
            point_x = (x1 + x2) / 2
            point_y = (y1 + y2) / 2
        else:
            raise ValueError("Wrong output format")
        point_x = point_x / smart_resize_width
        point_y = point_y / smart_resize_height
        action["coordinate"] = [point_x, point_y]

    if "coordinate2" in action:
        coordinates = action["coordinate2"]
        if len(coordinates) == 2:
            point_x, point_y = coordinates
        elif len(coordinates) == 4:
            x1, y1, x2, y2 = coordinates
            point_x = (x1 + x2) / 2
            point_y = (y1 + y2) / 2
        else:
            raise ValueError("Wrong output format")
        point_x = point_x / smart_resize_width
        point_y = point_y / smart_resize_height
        action["coordinate2"] = [point_x, point_y]

    return {"thinking": thinking, "action_json": action, "conclusion": conclusion}


def parsing_response_to_device_action(response, image_height: int, image_width: int) -> List[Dict]:
    response.get("conclusion")
    action_json = response.get("action_json")
    action_type = action_json.get("action")

    result = {}

    if action_type == "type":
        result = {
            "action_type": QWEN25VL_ACTION_MAP["type"],
            "text": action_json.get("text", ""),
        }

    elif action_type in ["swipe"]:
        start_box = action_json.get("coordinate")
        end_box = action_json.get("coordinate2")
        if start_box and end_box:
            (
                x1,
                y1,
            ) = start_box
            (
                x2,
                y2,
            ) = end_box

            direction = judge_scroll_direction(x1, y1, x2, y2)
            result = {
                "action_type": QWEN25VL_ACTION_MAP["scroll"],
                "direction": direction,
            }
        else:
            raise ValueError("Invalid scroll box format")

    elif action_type in ["click", "long_press"]:
        start_box = action_json.get("coordinate")
        if start_box:
            try:
                if len(start_box) == 4:
                    x1, y1, x2, y2 = start_box
                elif len(start_box) == 2:
                    x1, y1 = start_box
                    x2, y2 = x1, y1
                else:
                    raise ValueError(f"Invalid box format: {start_box}")

                x = round(float((x1 + x2) / 2) * image_width, 3)
                y = round(float((y1 + y2) / 2) * image_height, 3)
                result = {"action_type": QWEN25VL_ACTION_MAP[action_type], "x": x, "y": y}
            except (TypeError, ValueError, IndexError) as exc:
                raise ValueError("Invalid tap coordinates") from exc
        else:
            raise ValueError(f"Invalid action_type: {action_type}")
    elif action_type in ["system_button"]:
        button = action_json.get("button")
        if button == "Home":
            result = {"action_type": QWEN25VL_ACTION_MAP["system_button_home"]}
        elif button == "Back":
            result = {"action_type": QWEN25VL_ACTION_MAP["system_button_back"]}
        elif button == "Enter":
            result = {"action_type": QWEN25VL_ACTION_MAP["system_button_enter"]}
        else:
            raise ValueError(f"Unsupported button: {button}")

    elif action_type == "open":
        result = {"action_type": "open_app", "app_name": action_json.get("text", "")}

    elif action_type == "terminate":
        status = action_json.get("status", "")
        result = {"action_type": QWEN25VL_ACTION_MAP["answer"], "text": status}
    elif action_type == "answer":
        answer_text = action_json.get("text", "")
        result = {"action_type": QWEN25VL_ACTION_MAP["answer"], "text": answer_text}
    elif action_type == "wait":
        result = {
            "action_type": QWEN25VL_ACTION_MAP["wait"],
        }

    return result


class Qwen25VLAgent:
    def __init__(
        self,
        llm_base_url: str,
        model_name: str,
        observation_type="screenshot",
        a11y_tree_max_tokens=10000,
        runtime_conf: dict = {
            "max_pixels": 16384 * 28 * 28,
            "min_pixels": 100 * 28 * 28,
            "temperature": 0.0,
            "top_k": -1,
            "top_p": 0.9,
            "max_tokens": 2048,
        },
        api_key: str | None = None,
    ):
        self.llm_base_url = llm_base_url
        self.model_name = model_name
        self.runtime_conf = runtime_conf
        self.vlm = OpenAI(
            base_url=self.llm_base_url,
            api_key=api_key or "empty",
        )
        self.temperature = self.runtime_conf["temperature"]
        self.top_k = self.runtime_conf["top_k"]
        self.top_p = self.runtime_conf["top_p"]
        self.max_tokens = self.runtime_conf["max_tokens"]
        self.max_pixels = self.runtime_conf["max_pixels"]
        self.min_pixels = self.runtime_conf["min_pixels"]

        self.thoughts = []
        self.actions = []
        self.conclusions = []
        self.observations = []
        self.history_images = []
        self.history_responses = []

    def predict(self, instruction: str, obs: Dict) -> Dict:
        """
        Predict the next action(s) based on the current observation.
        """

        # Append trajectory
        assert len(self.observations) == len(self.actions) and len(self.actions) == len(
            self.thoughts
        ) == len(self.conclusions), "The number of observations and actions should be the same."

        self.history_images.append(obs["screenshot"])

        screenshot_bytes = obs["screenshot"]
        self.observations.append({"screenshot": screenshot_bytes, "accessibility_tree": None})

        cur_image = Image.open(BytesIO(screenshot_bytes))
        if cur_image.mode != "RGB":
            cur_image = cur_image.convert("RGB")
        encoded_string = pil_to_base64(cur_image)

        steps = ""
        for idx, conclusion in enumerate(self.conclusions):
            steps += f"Step {idx}: {conclusion};"

        messages = [
            {"role": "system", "content": [{"type": "text", "text": MOBILE_QWEN25VL_PROMPT}]},
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": MOBILE_QWEN25VL_USER_TEMPLATE.format(
                            instruction=instruction, steps=steps
                        ),
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{encoded_string}"},
                    },
                ],
            },
        ]

        try_times = 3
        origin_h, origin_w = cur_image.height, cur_image.width
        resized_h, resized_w = smart_resize(
            cur_image.height,
            cur_image.width,
            factor=IMAGE_FACTOR,
            min_pixels=self.min_pixels,
            max_pixels=self.max_pixels,
        )

        while True:
            if try_times <= 0:
                return "llm client error", {"action_type": ENV_FAIL_WORD}
            try:
                response = self.vlm.chat.completions.create(
                    model=self.model_name,
                    messages=messages,
                    frequency_penalty=1,
                    max_tokens=self.max_tokens,
                    temperature=self.temperature,
                    top_p=self.top_p,
                )
                prediction = response.choices[0].message.content.strip()
            except Exception:
                prediction = None
                try_times -= 1

            try:
                parsed_response = parse_action_to_structure_output(
                    prediction, resized_h, resized_w, self.max_pixels, self.min_pixels
                )
                break
            except Exception:
                # If fail to parse the model response, we use sampling parameters to avoid it
                prediction = None
                try_times -= 1

        if prediction is None:
            return "llm client error", {"action_type": ENV_FAIL_WORD}

        self.history_responses.append(prediction)
        self.thoughts.append(parsed_response["thinking"])
        self.conclusions.append(parsed_response["conclusion"])

        json_action_dict = parsing_response_to_device_action(
            parsed_response,
            origin_h,
            origin_w,
        )

        self.actions.append(json_action_dict)

        return prediction, json_action_dict

    @backoff.on_exception(
        backoff.constant,
        # here you should add more model exceptions as you want,
        # but you are forbidden to add "Exception", that is, a common type of exception
        # because we want to catch this kind of Exception in the outside to ensure each example won't exceed the time limit
        (
            # General exceptions
            SSLError,
            # OpenAI exceptions
            openai.RateLimitError,
            openai.BadRequestError,
            openai.InternalServerError,
            # Google exceptions
            InvalidArgument,
            ResourceExhausted,
            InternalServerError,
            BadRequest,
            # Groq exceptions
            # todo: check
        ),
        interval=30,
        max_tries=10,
    )
    def reset(self):
        self.thoughts = []
        self.actions = []
        self.observations = []
        self.history_images = []
        self.history_responses = []
        self.conclusions = []
