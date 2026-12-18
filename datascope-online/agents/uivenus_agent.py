import re
from dataclasses import asdict, dataclass
from io import BytesIO
from typing import Any, Dict, List, Optional, Tuple

from openai import OpenAI
from PIL import Image

from agents.action_mapping import UIVENUS_ACTION_MAP
from agents.utils import ENV_FAIL_WORD, pil_to_base64, smart_resize

USER_PROMPT = """
**You are a GUI Agent.**  
Your task is to analyze a given user task, review current screenshot and previous actions, and determine the next action to complete the task.

### User Task
{user_task}

### Previous Actions
{previous_actions}

### Available Actions
You may execute one of the following functions:
Click(box=(x1, y1))
Drag(start=(x1, y1), end=(x2, y2))
Scroll(start=(x1, y1), end=(x2, y2), direction='down/up/right/left')
Type(content='')
Launch(app='')
Wait()
Finished(content='')
CallUser(content='')
LongPress(box=(x1, y1))
PressBack()
PressHome()
PressEnter()
PressRecent()

### Instruction
- Make sure you understand the task goal to avoid wrong actions.
- Make sure you carefully examine the the current screenshot. Sometimes the summarized history might not be reliable, over-claiming some effects.
- For requests that are questions (or chat messages), remember to use the `CallUser` action to reply to user explicitly before finishing! Then, after you have replied, use the Finished action if the goal is achieved.
- Consider exploring the screen by using the `scroll` action with different directions to reveal additional content.
- To copy some text: first select the exact text you want to copy, which usually also brings up the text selection bar, then click the `copy` button in bar.
- To paste text into a text box, first long press the text box, then usually the text selection bar will appear with a `paste` button in it.
- You first thinks about the reasoning process in the mind, then provide the action. The reasoning and action are enclosed in <think></think> and <action></action> tags respectively. After providing action, summarize your action in <conclusion></conclusion> tags
"""


def parse_coordinates(coord_str: str) -> Optional[Tuple[float, float]]:
    if not coord_str:
        return None, None

    coord_str_clean = coord_str.replace(" ", "")
    match = re.match(r"\(([\d.]+),([\d.]+)\)", coord_str_clean)
    if match:
        return float(match.group(1)), float(match.group(2))

    match = re.match(r"\(\s*([\d.]+)\s*,\s*([\d.]+)\s*\)", coord_str)
    if match:
        return float(match.group(1)), float(match.group(2))

    return None, None


def _split_parameters(params_str: str) -> list:
    param_parts = []
    current_part = ""

    in_quotes = False
    quote_char = None
    bracket_level = 0

    for char in params_str:
        if char in ['"', "'"] and not in_quotes:
            in_quotes = True
            quote_char = char
        elif char == quote_char and in_quotes:
            in_quotes = False
            quote_char = None

        elif not in_quotes:
            if char == "(":
                bracket_level += 1
            elif char == ")":
                bracket_level -= 1
            elif char == "," and bracket_level == 0:
                param_parts.append(current_part.strip())
                current_part = ""
                continue

        current_part += char

    if current_part.strip():
        param_parts.append(current_part.strip())

    return param_parts


def parse_answer(action_str: str):
    pattern = r"^(\w+)\((.*)\)$"
    match = re.match(pattern, action_str.strip(), re.DOTALL)
    if not match:
        raise ValueError(f"Invalid action_str format: {action_str}")

    action_type = match.group(1)
    params_str = match.group(2).strip()
    params = {}

    if params_str:
        try:
            param_pairs = _split_parameters(params_str)

            for pair in param_pairs:
                if "=" in pair:
                    key, value = pair.split("=", 1)
                    value = value.strip("'").strip()
                    params[key.strip()] = value
                else:
                    params[pair.strip()] = None
        except Exception:
            pass

    if action_type == "Click":
        p_x, p_y = parse_coordinates(params.get("box", ""))
        if p_x is not None and p_y is not None:
            return "Click", {"box": (p_x, p_y)}
        else:
            raise ValueError(f"action {action_type} Unknown click params: {repr(params)}")
    elif action_type == "LongPress":
        p_x, p_y = parse_coordinates(params.get("box", ""))
        if p_x is not None and p_y is not None:
            return "LongPress", {"box": (p_x, p_y)}
        else:
            raise ValueError(f"action {action_type} Unknown long press params: {repr(params)}")
    elif action_type == "Drag":
        p_x, p_y = parse_coordinates(params.get("start", ""))
        e_x, e_y = parse_coordinates(params.get("end", ""))
        if p_x is not None and p_y is not None and e_x is not None and e_y is not None:
            return "Drag", {"start": (p_x, p_y), "end": (e_x, e_y)}
        else:
            raise ValueError(f"action {action_type} Unknown drag params: {repr(params)}")
    elif action_type == "Scroll":
        p_x, p_y = parse_coordinates(params.get("start", ""))
        e_x, e_y = parse_coordinates(params.get("end", ""))
        direction = params.get("direction", "")
        if p_x is not None and p_y is not None and e_x is not None and e_y is not None:
            return "Scroll", {"start": (p_x, p_y), "end": (e_x, e_y), "direction": direction}
        elif "direction" in params:
            direction = params.get("direction")
            return "Scroll", {"start": (), "end": (), "direction": direction}
        else:
            raise ValueError(f"action {action_type} Unknown scroll params: {repr(params)}")
    elif action_type == "Type":
        key = "content"
        type_text = params.get(key)
        if type_text is not None:
            return "Type", {"content": type_text}
        else:
            raise ValueError(f"action {action_type} Unknown type params: {repr(params)}")
    elif action_type == "CallUser":
        key = "content"
        call_text = params.get(key)
        if call_text is not None:
            return "CallUser", {"content": call_text}
        else:
            raise ValueError(f"action {action_type} Unknown call user params: {repr(params)}")
    elif action_type == "Launch":
        app = params.get("app", "")
        url = params.get("url", "")
        if app is not None:
            return "Launch", {"app": app, "url": url}
        else:
            raise ValueError(f"action {action_type} Unknown launch params: {repr(params)}")
    elif action_type == "Finished":
        key = "content"
        finished_text = params.get(key, "")
        return "Finished", {"content": finished_text}
    elif action_type in ["Wait", "PressBack", "PressHome", "PressEnter", "PressRecent"]:
        return action_type, {}
    else:
        raise ValueError(f"action {action_type} Unknown action: {repr(params)}")


def parsing_response_to_device_action(action_json: dict) -> List[Dict]:
    action_type = action_json["action"]
    action_params = action_json["params"]

    if action_type == "Click":
        return {
            "action_type": UIVENUS_ACTION_MAP["click"],
            "x": action_params.get("box", [])[0],
            "y": action_params.get("box", [])[1],
        }
    elif action_type == "LongPress":
        return {
            "action_type": UIVENUS_ACTION_MAP["longpress"],
            "x": action_params.get("box", [])[0],
            "y": action_params.get("box", [])[1],
        }
    elif action_type == "Scroll":
        return {
            "action_type": UIVENUS_ACTION_MAP["scroll"],
            "direction": action_params.get("direction", ""),
        }
    elif action_type == "Type":
        return {
            "action_type": UIVENUS_ACTION_MAP["type"],
            "text": action_params.get("content", ""),
        }
    elif action_type == "Launch":
        return {
            "action_type": UIVENUS_ACTION_MAP["launch"],
            "app_name": action_params.get("app", ""),
        }
    elif action_type == "Wait":
        return {
            "action_type": UIVENUS_ACTION_MAP["wait"],
        }
    elif action_type == "Finished":
        content = action_params.get("content", "")
        return {
            "action_type": UIVENUS_ACTION_MAP["answer"],
            "text": content,
        }
    elif action_type == "PressBack":
        return {
            "action_type": UIVENUS_ACTION_MAP["pressback"],
        }
    elif action_type == "PressHome":
        return {
            "action_type": UIVENUS_ACTION_MAP["presshome"],
        }
    elif action_type == "PressEnter":
        return {
            "action_type": UIVENUS_ACTION_MAP["pressenter"],
        }
    elif action_type == "CallUser":
        return {
            "action_type": UIVENUS_ACTION_MAP["answer"],
            "text": action_params.get("content", ""),
        }
    else:
        raise ValueError(f"Unknown action type: {action_type}")


@dataclass
class StepData:
    raw_screenshot: Image.Image
    query: str
    generated_text: str
    think: str
    action: str
    _conclusion: str
    action_output_json: Optional[Dict[str, Any]] = None
    status: str = "success"

    def to_dict(self, include_screenshot: bool = False) -> dict:
        """
        Convert this step to a JSON-serializable dict.

        Args:
            include_screenshot (bool): Whether to include base64-encoded image.

        Returns:
            dict: Serializable step data.
        """
        data = asdict(self)
        data["raw_screenshot"] = None

        if include_screenshot and self.raw_screenshot is not None:
            import base64
            from io import BytesIO

            buffer = BytesIO()
            self.raw_screenshot.save(buffer, format="PNG")
            data["raw_screenshot_base64"] = base64.b64encode(buffer.getvalue()).decode("utf-8")

        return data


class VenusNaviAgent:
    def __init__(
        self,
        llm_base_url: str,
        model_name: str,
        model_config: dict = {
            "min_pixels": 830000,
            "max_pixels": 937664,
            "max_tokens": 4096,
            "temperature": 0.01,
            "top_p": 1.0,
        },
        history_length: int = 0,
        api_key: str | None = None,
    ) -> None:
        self.llm_base_url = llm_base_url
        self.model_name = model_name
        self.min_pixels = model_config["min_pixels"]
        self.max_pixels = model_config["max_pixels"]
        self.max_tokens = model_config["max_tokens"]
        self.temperature = model_config["temperature"]
        self.top_p = model_config["top_p"]
        self.history: List[StepData] = []
        self.history_length = max(0, history_length)

        self.vlm = OpenAI(
            base_url=self.llm_base_url,
            api_key=api_key or "empty",
        )

    def reset(self):

        self.history = []

    def _build_query(self, goal: str) -> str:
        if len(self.history) == 0:
            history_str = ""
        else:
            recent_history = self.history[-self.history_length :]
            history_entries = [
                f"Step {i}: <think>{step.think}</think><action>{step.action}</action>"
                for i, step in enumerate(recent_history)
            ]
            history_str = "\n".join(history_entries)

        return USER_PROMPT.format(user_task=goal, previous_actions=history_str)

    def _rescale_coordinate(
        self, x: float, y: float, orig_size: Tuple[int, int], resized_size: Tuple[int, int]
    ) -> Tuple[int, int]:
        o_w, o_h = orig_size
        r_w, r_h = resized_size
        x_scaled = int(x * o_w / r_w)
        y_scaled = int(y * o_h / r_h)
        return (max(0, min(x_scaled, o_w)), max(0, min(y_scaled, o_h)))

    def _convert_coordinate(self, action_json: dict, size_params: dict):
        orig_size = (size_params["original_width"], size_params["original_height"])
        resized_size = (size_params["resized_width"], size_params["resized_height"])
        action_type = action_json["action"].lower()
        try:
            if action_type == "click" or action_type == "longpress":
                x, y = action_json["params"]["box"]
                action_json["params"]["box"] = self._rescale_coordinate(
                    x, y, orig_size, resized_size
                )
            elif action_type == "drag":
                x1, y1 = action_json["params"]["start"]
                x2, y2 = action_json["params"]["end"]
                action_json["params"]["start"] = self._rescale_coordinate(
                    x1, y1, orig_size, resized_size
                )
                action_json["params"]["end"] = self._rescale_coordinate(
                    x2, y2, orig_size, resized_size
                )
            elif action_type == "scroll":
                if "start" in action_json["params"] and len(action_json["params"]["start"]) > 0:
                    x, y = action_json["params"]["start"]
                    action_json["params"]["start"] = self._rescale_coordinate(
                        x, y, orig_size, resized_size
                    )
                if "end" in action_json["params"] and len(action_json["params"]["end"]) > 0:
                    x, y = action_json["params"]["end"]
                    action_json["params"]["end"] = self._rescale_coordinate(
                        x, y, orig_size, resized_size
                    )
        except (KeyError, ValueError, TypeError) as e:
            raise ValueError("Invalid coordinates") from e

        return action_json

    def predict(self, goal: str, obs: Dict):
        raw_screenshot = Image.open(BytesIO(obs["screenshot"]))
        screenshot = raw_screenshot.convert("RGB")
        original_width, original_height = screenshot.size

        resized_height, resized_width = smart_resize(
            original_height, original_width, min_pixels=self.min_pixels, max_pixels=self.max_pixels
        )

        resized_screenshot = screenshot.resize(
            (resized_width, resized_height), Image.Resampling.LANCZOS
        )

        size_params = {
            "original_width": original_width,
            "original_height": original_height,
            "resized_width": resized_width,
            "resized_height": resized_height,
        }

        user_query = self._build_query(goal)
        encoded_string = pil_to_base64(resized_screenshot)

        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_query},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{encoded_string}"},
                        "min_pixels": self.min_pixels,
                        "max_pixels": self.max_pixels,
                    },
                ],
            },
        ]

        try_times = 3
        while True:
            if try_times <= 0:
                return "llm client error", {"action_type": ENV_FAIL_WORD}
            try:
                response = self.vlm.chat.completions.create(
                    model=self.model_name,
                    messages=messages,
                    max_tokens=self.max_tokens,
                    temperature=self.temperature,
                    top_p=self.top_p,
                )
                generated_text = response.choices[0].message.content.strip()
            except Exception:
                generated_text = None
                try_times -= 1

            if not generated_text:
                if generated_text == "":
                    try_times -= 1
                continue
            try:
                think_text = generated_text.split("<think>")[1].split("</think>")[0].strip()
                answer_text = generated_text.split("<action>")[1].split("</action>")[0].strip()
                conclusion_text = (
                    generated_text.split("<conclusion>")[1].split("</conclusion>")[0].strip()
                )
                action_name, action_params = parse_answer(answer_text)
                action_json = self._convert_coordinate(
                    {"action": action_name, "params": action_params}, size_params
                )
                break
            except (IndexError, ValueError, TypeError, KeyError):
                try_times -= 1
                continue

        step_data = StepData(
            raw_screenshot=raw_screenshot,
            query=user_query,
            generated_text=generated_text,
            think=think_text,
            action=answer_text,
            _conclusion=conclusion_text,
            status="success",
        )

        self.history.append(step_data)

        action = parsing_response_to_device_action(action_json)

        return generated_text, action
