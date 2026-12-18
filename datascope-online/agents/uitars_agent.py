import ast
import re
from io import BytesIO
from typing import Dict, List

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

MOBILE_UI_TARS_PROMPT = """
You are a Android GUI agent. You are given a task and your action history, with screenshots. You need to perform the next action to complete the task. 

## Output Format
```\nThought: ...
Action: ...\n```

## Action Space
click(start_box='<|box_start|>(x1,y1)<|box_end|>')
long_press(start_box='<|box_start|>(x1,y1)<|box_end|>', time='')
type(content='')
scroll(start_box='<|box_start|>(x1,y1)<|box_end|>', end_box='<|box_start|>(x2,y2)<|box_end|>')
press_home()
press_back()
finished(content='') # Submit the task regardless of whether it succeeds or fails.

## Note
- Use English in `Thought` part.
- Write a small plan and finally summarize your next action (with its target element) in one sentence in `Thought` part.
- DON'T use any action beyond the above action space.

## User Instruction
{instruction}
"""


from agents.action_mapping import UITARS_ACTION_MAP
from agents.utils import (
    ENV_FAIL_WORD,
    WAIT_WORD,
    judge_scroll_direction,
    pil_to_base64,
    smart_resize,
)

IMAGE_FACTOR = 28
MIN_PIXELS = 100 * 28 * 28
MAX_PIXELS = 16384 * 28 * 28
MAX_RATIO = 200


def parse_action(action_str):
    try:
        node = ast.parse(action_str, mode="eval")

        if not isinstance(node, ast.Expression):
            raise ValueError("Not an expression")

        call = node.body

        if not isinstance(call, ast.Call):
            raise ValueError("Not a function call")

        if isinstance(call.func, ast.Name):
            func_name = call.func.id
        elif isinstance(call.func, ast.Attribute):
            func_name = call.func.attr
        else:
            func_name = None

        kwargs = {}
        for kw in call.keywords:
            key = kw.arg

            if isinstance(kw.value, ast.Constant):
                value = kw.value.value
            elif isinstance(kw.value, ast.Str):
                value = kw.value.s
            else:
                value = None
            kwargs[key] = value

        return {"function": func_name, "args": kwargs}

    except Exception:
        return None


def escape_single_quotes(text):

    pattern = r"(?<!\\)'"
    return re.sub(pattern, r"\\'", text)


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

    if text.startswith("Thought:"):
        thought_pattern = r"Thought: (.+?)(?=\s*Action:|$)"
    elif text.startswith("Reflection:"):
        thought_pattern = r"Reflection: (.+?)Action_Summary: (.+?)(?=\s*Action:|$)"
    elif text.startswith("Action_Summary:"):
        thought_pattern = r"Action_Summary: (.+?)(?=\s*Action:|$)"
    else:
        thought_pattern = r"Thought: (.+?)(?=\s*Action:|$)"
    reflection, thought = None, None
    thought_match = re.search(thought_pattern, text, re.DOTALL)
    if thought_match:
        if len(thought_match.groups()) == 1:
            thought = thought_match.group(1).strip()
        elif len(thought_match.groups()) == 2:
            thought = thought_match.group(2).strip()
            reflection = thought_match.group(1).strip()
    assert "Action:" in text
    action_str = text.split("Action:")[-1]

    tmp_all_action = action_str.split("\n\n")
    all_action = []
    for action_str in tmp_all_action:
        if "type(content" in action_str:

            def escape_quotes(match):
                content = match.group(1)
                return content

            pattern = r"type\(content='(.*?)'\)"
            content = re.sub(pattern, escape_quotes, action_str)

            action_str = escape_single_quotes(content)
            action_str = "type(content='" + action_str + "')"
        all_action.append(action_str)

    parsed_actions = [parse_action(action.replace("\n", "\\n").lstrip()) for action in all_action]
    actions = []
    for action_instance, raw_str in zip(parsed_actions, all_action):
        if action_instance == None:
            raise ValueError(f"Action can't parse: {raw_str}")
        action_type = action_instance["function"]
        params = action_instance["args"]

        # import pdb; pdb.set_trace()
        action_inputs = {}
        for param_name, param in params.items():
            if param == "":
                continue
            param = param.lstrip()

            action_inputs[param_name.strip()] = param

            if "start_box" in param_name or "end_box" in param_name:
                ori_box = param
                # Remove parentheses and split the string by commas
                numbers = ori_box.replace("(", "").replace(")", "").split(",")

                # Convert to float and scale by 1000
                # Qwen2.5vl output absolute coordinates, qwen2vl output relative coordinates
                float_numbers = []
                for num_idx, num in enumerate(numbers):
                    num = float(num)
                    if (num_idx + 1) % 2 == 0:
                        float_numbers.append(float(num / smart_resize_height))
                    else:
                        float_numbers.append(float(num / smart_resize_width))

                if len(float_numbers) == 2:
                    float_numbers = [
                        float_numbers[0],
                        float_numbers[1],
                        float_numbers[0],
                        float_numbers[1],
                    ]
                action_inputs[param_name.strip()] = str(float_numbers)

        # import pdb; pdb.set_trace()
        actions.append(
            {
                "reflection": reflection,
                "thought": thought,
                "action_type": action_type,
                "action_inputs": action_inputs,
                "text": text,
            }
        )
    return actions[0]


def add_box_token(input_string):
    # Step 1: Split the string into individual actions
    if "Action: " in input_string and "start_box=" in input_string:
        suffix = input_string.split("Action: ")[0] + "Action: "
        actions = input_string.split("Action: ")[1:]
        processed_actions = []
        for action in actions:
            action = action.strip()
            # Step 2: Extract coordinates (start_box or end_box) using regex
            coordinates = re.findall(r"(start_box|end_box)='\((\d+),\s*(\d+)\)'", action)

            updated_action = action  # Start with the original action
            for coord_type, x, y in coordinates:
                # Convert x and y to integers
                updated_action = updated_action.replace(
                    f"{coord_type}='({x},{y})'", f"{coord_type}='<|box_start|>({x},{y})<|box_end|>'"
                )
            processed_actions.append(updated_action)

        # Step 5: Reconstruct the final string
        final_string = suffix + "\n\n".join(processed_actions)
    else:
        final_string = input_string
    return final_string


def parsing_response_to_device_action(
    response: dict, image_height: int, image_width: int
) -> List[Dict]:
    action_type = response.get("action_type")
    action_inputs = response.get("action_inputs", {})

    if action_type == "type":
        result = {
            "action_type": UITARS_ACTION_MAP["type"],
            "text": action_inputs.get("content", ""),
        }

        return result

    elif action_type in ["scroll", "drag", "swipe"]:
        start_box = action_inputs.get("start_box")
        end_box = action_inputs.get("end_box")
        if start_box and end_box:
            x1, y1, _, _ = ast.literal_eval(start_box)
            x2, y2, _, _ = ast.literal_eval(end_box)

            direction = judge_scroll_direction(x1, y1, x2, y2)
            result = {
                "action_type": UITARS_ACTION_MAP["scroll"],
                "direction": direction,
            }
            return result
        else:
            raise ValueError("Invalid scroll box format")

    elif action_type in ["click", "long_press"]:
        start_box = action_inputs.get("start_box")
        if start_box:
            try:
                start_box = ast.literal_eval(start_box)
                if len(start_box) == 4:
                    x1, y1, x2, y2 = start_box
                elif len(start_box) == 2:
                    x1, y1 = start_box
                    x2, y2 = x1, y1
                else:
                    raise ValueError(f"Invalid box format: {start_box}")

                x = round(float((x1 + x2) / 2) * image_width, 3)
                y = round(float((y1 + y2) / 2) * image_height, 3)
                result = {"action_type": UITARS_ACTION_MAP[action_type], "x": x, "y": y}
                return result
            except (TypeError, ValueError, IndexError) as exc:
                raise ValueError("Invalid tap coordinates") from exc
    elif action_type in ["press_home", "press_back"]:
        result = {"action_type": UITARS_ACTION_MAP[action_type]}
        return result
    elif action_type == "finished":
        answer = action_inputs.get("content", "")
        result = {"action_type": UITARS_ACTION_MAP["answer"], "text": answer}
        return result
    else:
        raise ValueError(f"Invalid action type: {action_type}")


class UITARSAgent:
    def __init__(
        self,
        model_name: str,
        llm_base_url: str,
        api_key: str = "empty",
        observation_type="screenshot",
        runtime_conf: dict = {
            "history_n": 5,
            "max_pixels": 16384 * 28 * 28,
            "min_pixels": 100 * 28 * 28,
            "temperature": 0.0,
            "top_k": -1,
            "top_p": 0.9,
            "max_tokens": 2048,
        },
    ):
        self.model_name = model_name
        self.llm_base_url = llm_base_url
        self.observation_type = observation_type
        self.runtime_conf = runtime_conf

        self.vlm = OpenAI(
            base_url=self.llm_base_url,
            api_key=api_key,
        )  # should replace with your UI-TARS server api
        self.temperature = self.runtime_conf["temperature"]
        self.top_k = self.runtime_conf["top_k"]
        self.top_p = self.runtime_conf["top_p"]
        self.max_tokens = self.runtime_conf["max_tokens"]
        self.max_pixels = self.runtime_conf["max_pixels"]
        self.min_pixels = self.runtime_conf["min_pixels"]

        self.thoughts = []
        self.actions = []
        self.history_images = []
        self.history_responses = []

        if "history_n" in self.runtime_conf:
            self.history_n = self.runtime_conf["history_n"]
        else:
            self.history_n = 5

    def predict(self, instruction: str, obs: Dict, last_action_after_obs: Dict = None) -> List:
        """
        Predict the next action(s) based on the current observation.
        """

        # Append trajectory
        assert len(self.actions) == len(self.thoughts), (
            "The number of observations and actions should be the same."
        )

        self.history_images.append(obs["screenshot"])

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
            {
                "role": "system",
                "content": [
                    {"type": "text", "text": MOBILE_UI_TARS_PROMPT.format(instruction=instruction)}
                ],
            }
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
                        "content": [{"type": "text", "text": add_box_token(history_response)}],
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
                    # frequency_penalty=1,
                    max_tokens=self.max_tokens,
                    temperature=temperature,
                    top_p=self.top_p,
                )
                prediction = response.choices[0].message.content.strip()
            except Exception:
                prediction = None
                try_times -= 1

            try:
                parsed_responses = parse_action_to_structure_output(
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
        self.thoughts.append(prediction)

        last_image = Image.open(BytesIO(self.history_images[-1]))
        obs_image_height = last_image.height
        obs_image_width = last_image.width

        if "action_type" in parsed_responses:
            if parsed_responses["action_type"] == WAIT_WORD:
                return prediction, {"action_type": WAIT_WORD}

            elif parsed_responses["action_type"] == ENV_FAIL_WORD:
                return prediction, {"action_type": ENV_FAIL_WORD}

        json_action_dict = parsing_response_to_device_action(
            parsed_responses,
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
    def reset(self):
        self.thoughts = []
        self.actions = []
        self.observations = []
        self.history_images = []
        self.history_responses = []
