import json
import re
from io import BytesIO
from typing import Any, Dict, List

import backoff
import numpy as np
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
from agents.utils import ENV_FAIL_WORD, IMAGE_FACTOR, pil_to_base64, smart_resize

NEW_SYS_PROMPT = """You are a GUI agent. You are given a task and your action history, with screenshots. You need to perform the next action to complete the task. 

## Output Format
For each function call, return the thinking process in <thinking> </thinking> tags, and a json object with function name and arguments within <tool_call></tool_call> XML tags:
```
<thinking>
...
</thinking>
<tool_call>
{"name": "mobile_use", "arguments": <args-json-object>}
</tool_call>
```

## Action Space

{"action": "click", "coordinate": [x, y]}
{"action": "long_press", "coordinate": [x, y]}
{"action": "type", "text": ""}
{"action": "swipe", "direction": "up or down or left or right", "coordinate": [x, y]} # “coordinate” is optional. Use the “coordinate” if you want to swipe a specific UI element.
{"action": "open", "text": "app_name"}
{"action": "drag", "start_coordinate": [x1, y1], "end_coordinate": [x2, y2]}
{"action": "system_button", "button": "button_name"} # Options: back, home, menu, enter 
{"action": "wait"}
{"action": "terminate", "status": "success or fail"} 
{"action": "answer", "text": "xxx"} # Use escape characters \\', \\", and \\n in text part to ensure we can parse the text in normal python string format.


## Note
- Write a small plan and finally summarize your next action (with its target element) in one sentence in <thinking></thinking> part.
- Available Apps: `["Camera","Chrome","Clock","Contacts","Dialer","Files","Settings","Markor","Tasks","Simple Draw Pro","Simple Gallery Pro","Simple SMS Messenger","Audio Recorder","Pro Expense","Broccoli APP","OSMand","VLC","Joplin","Retro Music","OpenTracks","Simple Calendar Pro"]`.
You should use the `open` action to open the app as possible as you can, because it is the fast way to open the app.
- You must follow the Action Space strictly, and return the correct json object within <thinking> </thinking> and <tool_call></tool_call> XML tags.
"""

NEW_SYS_PROMPT_NO_THINKING = """
You are a GUI agent. You are given a task and your action history, with screenshots. You need to perform the next action to complete the task. 

## Output Format
For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
```
<tool_call>
{"name": "mobile_use", "arguments": <args-json-object>}
</tool_call>
```

## Action Space

{"action": "click", "coordinate": [x, y]}
{"action": "long_press", "coordinate": [x, y]}
{"action": "type", "text": ""}
{"action": "swipe", "direction": "up or down or left or right", "coordinate": [x, y]} # “coordinate” is optional. Use the “coordinate” if you want to swipe a specific UI element.
{"action": "open", "text": "app_name"}
{"action": "drag", "start_coordinate": [x1, y1], "end_coordinate": [x2, y2]}
{"action": "system_button", "button": "button_name"} # Options: back, home, menu, enter 
{"action": "wait"}
{"action": "terminate", "status": "success or fail"} 
{"action": "answer", "text": "xxx"} # Use escape characters \\', \\", and \\n in text part to ensure we can parse the text in normal python string format.


## Note
- Available Apps: `["Camera","Chrome","Clock","Contacts","Dialer","Files","Settings","Markor","Tasks","Simple Draw Pro","Simple Gallery Pro","Simple SMS Messenger","Audio Recorder","Pro Expense","Broccoli APP","OSMand","VLC","Joplin","Retro Music","OpenTracks","Simple Calendar Pro"]`.
You should use the `open` action to open the app as possible as you can, because it is the fast way to open the app.
- You must follow the Action Space strictly, and return the correct json object within <thinking> </thinking> and <tool_call></tool_call> XML tags.
"""


def reverse_swipe_direction(direction: str) -> str:
    if direction == "up":
        return "down"
    elif direction == "down":
        return "up"
    else:
        if direction == "left" or direction == "right":
            return direction
        else:
            raise ValueError(f"Invalid direction: {direction}")


def parse_tagged_text(text: str) -> Dict[str, Any]:
    """Read the model response and decode the tool call."""

    pattern = r"<thinking>(.*?)</thinking>.*?<tool_call>(.*?)</tool_call>"

    match = re.search(pattern, text, re.DOTALL)

    result = {
        "thinking": None,
        "tool_call": None,
    }

    match = re.search(pattern, text, re.DOTALL)
    if match:
        result = {
            "thinking": match.group(1).strip().strip('"'),
            "tool_call": match.group(2).strip().strip('"'),
        }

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

    return {
        "thinking": thinking,
        "action_json": action,
    }


def parsing_response_to_device_action(response, image_height: int, image_width: int) -> List[Dict]:
    action_json = response.get("action_json")
    action_type = action_json.get("action")

    result = {}

    if action_type == "type":
        result = {
            "action_type": QWEN25VL_ACTION_MAP["type"],
            "text": action_json.get("text", ""),
        }

    elif action_type in ["swipe"]:
        action_json.get("coordinate", None)
        direction = action_json.get("direction")
        result = {
            "action_type": QWEN25VL_ACTION_MAP["scroll"],
            "direction": reverse_swipe_direction(direction),
        }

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
        if button == "home":
            result = {"action_type": QWEN25VL_ACTION_MAP["system_button_home"]}
        elif button == "back":
            result = {"action_type": QWEN25VL_ACTION_MAP["system_button_back"]}
        elif button == "enter":
            result = {"action_type": QWEN25VL_ACTION_MAP["system_button_enter"]}
        else:
            raise ValueError(f"Unsupported button: {button}")

    elif action_type == "open":
        result = {"action_type": "open_app", "app_name": action_json.get("text", "")}

    # unify the answer action and terminate action as the terminate signal
    elif action_type == "answer":
        result = {"action_type": QWEN25VL_ACTION_MAP["answer"], "text": action_json.get("text", "")}
    elif action_type == "terminate":
        status = action_json.get("status", "")
        result = {"action_type": QWEN25VL_ACTION_MAP["answer"], "text": status}

    return result


class Qwen25VLAgentCustom:
    def __init__(
        self,
        llm_base_url: str,
        model_name: str,
        observation_type="screenshot",
        runtime_conf: dict = {
            "history_n": 3,
            "max_pixels": 16384 * 28 * 28,
            "min_pixels": 100 * 28 * 28,
            "temperature": 0.01,
            "top_k": -1,
            "top_p": 0.9,
            "max_tokens": 2048,
        },
        api_key: str | None = None,
    ):
        self.llm_base_url = llm_base_url
        self.model_name = model_name
        self.observation_type = observation_type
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
        self.observations = []
        self.history_images = []
        self.history_responses = []

        if "history_n" in self.runtime_conf:
            self.history_n = self.runtime_conf["history_n"]
        else:
            self.history_n = 1  # use current screenshot for default

    def predict(
        self,
        instruction: str,
        obs: Dict,
        use_thinking: bool = True,
    ) -> Dict:
        """
        Predict the next action(s) based on the current observation.
        """

        # Append trajectory
        assert len(self.observations) == len(self.actions) and len(self.actions) == len(
            self.thoughts
        ), "The number of observations and actions should be the same."

        self.history_images.append(obs["screenshot"])

        base64_image = obs["screenshot"]
        self.observations.append({"screenshot": base64_image, "accessibility_tree": None})

        if len(self.history_images) > self.history_n:
            self.history_images = self.history_images[-self.history_n :]

        messages, images = [], []
        if isinstance(self.history_images, bytes):
            self.history_images = [self.history_images]
        elif isinstance(self.history_images, np.ndarray):
            self.history_images = list(self.history_images)
        elif isinstance(self.history_images, list):
            pass
        else:
            raise TypeError(f"Unidentified images type: {type(self.history_images)}")

        for turn, image in enumerate(self.history_images):
            if len(images) >= self.history_n:
                break
            try:
                image = Image.open(BytesIO(image))
            except Exception as e:
                raise RuntimeError(f"Error opening image: {e}")

            height, width = smart_resize(image.height, image.width)
            image = image.resize((width, height))

            if image.mode != "RGB":
                image = image.convert("RGB")

            images.append(image)

        messages = [
            {"role": "system", "content": [{"type": "text", "text": NEW_SYS_PROMPT}]},
            # {
            #     "role": "system",
            #     "content": [{"type": "text", "text": GUIDLINES}]
            # },
            # {
            #     "role": "system",
            #     "content": [{"type": "text", "text": DETAILED_TIPS}]
            # },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": instruction,
                    },
                ],
            },
        ]

        image_num = 0
        if len(self.history_responses) > 0:
            for history_idx, history_response in enumerate(self.history_responses):
                # send at most history_n images to the model
                if history_idx + self.history_n > len(self.history_responses):
                    cur_image = images[image_num]
                    encoded_string = pil_to_base64(cur_image)
                    messages.append(
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "image_url",
                                    "image_url": {"url": f"data:image/png;base64,{encoded_string}"},
                                }
                            ],
                        }
                    )
                    image_num += 1

                messages.append(
                    {
                        "role": "assistant",
                        # "content": [add_box_token(history_response)]
                        "content": [{"type": "text", "text": history_response}],
                    }
                )

            cur_image = images[image_num]
            encoded_string = pil_to_base64(cur_image)
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{encoded_string}"},
                        }
                    ],
                }
            )
            image_num += 1

        else:
            cur_image = images[image_num]
            encoded_string = pil_to_base64(cur_image)
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{encoded_string}"},
                        }
                    ],
                }
            )
            image_num += 1

        try_times = 3
        origin_resized_height = images[-1].height
        origin_resized_width = images[-1].width
        temperature = self.temperature
        while True:
            if try_times <= 0:
                return "llm client error", {"action_type": ENV_FAIL_WORD}
            try:
                response = self.vlm.chat.completions.create(
                    model=self.model_name,
                    messages=messages,
                    frequency_penalty=1,
                    max_tokens=self.max_tokens,
                    temperature=temperature,
                    top_p=self.top_p,
                )
                prediction = response.choices[0].message.content.strip()
            except Exception:
                prediction = None
                try_times -= 1

            try:
                parsed_response = parse_action_to_structure_output(
                    prediction,
                    origin_resized_height,
                    origin_resized_width,
                    self.max_pixels,
                    self.min_pixels,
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

        last_image = Image.open(BytesIO(self.history_images[-1]))
        obs_image_height = last_image.height
        obs_image_width = last_image.width

        json_action_dict = parsing_response_to_device_action(
            parsed_response,
            obs_image_height,
            obs_image_width,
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
    def reset(self, runtime_logger):
        self.thoughts = []
        self.actions = []
        self.observations = []
        self.history_images = []
        self.history_responses = []
