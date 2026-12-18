import base64
import re
from io import BytesIO
from typing import Dict

from openai import OpenAI
from PIL import Image

from agents.utils import IMAGE_FACTOR, smart_resize


def parsing_response_to_device_action(response, instruction, origin_h, origin_w):
    cor_x, cor_y = response[0], response[1]
    if "click" in instruction:
        action_type = "click"
    elif "press" in instruction:
        action_type = "long_press"
    else:
        raise ValueError(f"Invalid action_type in instruction: {instruction}")

    result = {"action_type": action_type, "x": cor_x * origin_w, "y": cor_y * origin_h}
    return result


def pil_to_base64(image):
    buffered = BytesIO()
    image.save(buffered, format="PNG")
    return base64.b64encode(buffered.getvalue()).decode("utf-8")


def build_system_prompt(height: int, width: int) -> str:
    sys_prompt = (
        f"You are an expert UI element locator. Given a GUI image and a user's element description, "
        f"provide the coordinates of the specified element as a single (x,y) point. "
        f"The image resolution is height {height} and width {width}. "
        f"For elements with area, return the center point."
    )

    output_format = "Output the coordinate pair exactly:\n(x,y)"
    full_text_prompt = f"{sys_prompt}\n\n{output_format}"

    return full_text_prompt


def parse_coordinates_from_response(raw_string, resized_h, resized_w):
    try:
        matches = re.findall(r"\((-?\d*\.?\d+),\s*(-?\d*\.?\d+)\)", raw_string)
        x, y = [tuple(map(int, match)) for match in matches][0]
        x, y = x / resized_w, y / resized_h
        return [x, y]
    except:
        return [0, 0]


class GroundingAgent:
    def __init__(
        self,
        llm_base_url: str,
        model_name: str,
        observation_type: str = "screenshot",
        runtime_conf: dict = {
            "temperature": 0.0,
            "max_tokens": 50,
            "max_pixels": 16384 * 28 * 28,
            "min_pixels": 100 * 28 * 28,
            "top_k": -1,
            "top_p": 0.9,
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
        self.max_tokens = self.runtime_conf["max_tokens"]
        self.max_pixels = self.runtime_conf["max_pixels"]
        self.min_pixels = self.runtime_conf["min_pixels"]

    def predict(self, instruction: str, obs: Dict) -> Dict:
        screenshot_bytes = obs["screenshot"]

        image = Image.open(BytesIO(screenshot_bytes))
        if image.mode != "RGB":
            image = image.convert("RGB")

        origin_h, origin_w = image.height, image.width
        resized_h, resized_w = smart_resize(
            origin_h,
            origin_w,
            factor=IMAGE_FACTOR,
            min_pixels=self.min_pixels,
            max_pixels=self.max_pixels,
        )
        image = image.resize((resized_w, resized_h), Image.Resampling.LANCZOS)

        system_prompt = build_system_prompt(resized_h, resized_w)
        encoded_string = pil_to_base64(image)

        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": instruction,
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{encoded_string}"},
                    },
                ],
            },
        ]

        try:
            response = self.vlm.chat.completions.create(
                model=self.model_name,
                messages=messages,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
            )
            prediction = response.choices[0].message.content.strip()

            response = parse_coordinates_from_response(prediction, resized_h, resized_w)

            json_action_dict = parsing_response_to_device_action(
                response, instruction, origin_h, origin_w
            )

            return prediction, json_action_dict

        except Exception:
            return None, None
