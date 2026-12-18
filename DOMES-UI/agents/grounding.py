import os



import base64
import contextlib
import fcntl
import re
import time
import requests

from typing import Dict 
from PIL import Image
from openai import OpenAI
from agents.utils import  smart_resize, IMAGE_FACTOR
from agents.action_mapping import GROUNDING_ACTION_MAP
from scripts.client import to_pil_image, pil_to_bytes
from scripts.traj_log import append_model_raw_log



def _grounding_lock_enabled() -> bool:
    return os.environ.get("GROUNDING_LOCK", "1").lower() not in ("0", "false", "no", "")


def _grounding_lock_paths(key: str = "") -> list:
    base = os.environ.get("GROUNDING_LOCK_FILE", "/tmp/domes_grounding.lock")
    try:
        n = max(1, int(os.environ.get("GROUNDING_MAX_INFLIGHT", "1")))
    except ValueError:
        n = 1
    safe = re.sub(r"[^0-9A-Za-z]+", "_", key or "default")
    return [f"{base}.{safe}.{i}" for i in range(n)]


@contextlib.contextmanager
def grounding_slot(key: str = "", timeout: float = 300.0):
    """Acquire one grounding concurrency slot for endpoint ``key`` (blocking,
    cross-process).

    Falls back to a no-op if disabled or if locking is unavailable, so this can
    never hard-fail a run.
    """
    if not _grounding_lock_enabled():
        yield
        return

    paths = _grounding_lock_paths(key)
    fds = []
    try:
        for p in paths:
            try:
                fds.append(open(p, "w"))
            except OSError:
                pass
        deadline = time.time() + timeout
        held = None
        while held is None:
            for fd in fds:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    held = fd
                    break
                except OSError:
                    continue
            if held is None:
                if time.time() > deadline:
                    break
                time.sleep(0.05)
        try:
            yield
        finally:
            if held is not None:
                try:
                    fcntl.flock(held, fcntl.LOCK_UN)
                except OSError:
                    pass
    finally:
        for fd in fds:
            try:
                fd.close()
            except OSError:
                pass

def parsing_response_to_andoid_world_env_action(response, instruction):
    cor_x, cor_y = response[0], response[1]
    cor_x = int(cor_x)
    cor_y = int(cor_y)
    
    if "click" in instruction:
        action_type = GROUNDING_ACTION_MAP["click"]
    elif "press" in instruction:
        action_type = GROUNDING_ACTION_MAP["long_press"]
    elif "drag" in instruction:
        action_type = GROUNDING_ACTION_MAP["drag"]
    else:
        raise ValueError(f"Invalid action_type in instruction: {instruction}")
    
    result = {
        "action_type": action_type,
        "x": cor_x,
        "y": cor_y
    }
    
    if "direction" in instruction:
        direction = instruction.split(" direction: ")[1].strip().lower()
        result["direction"] = direction
        
    return result

def parse_coordinates_from_response(raw_string):
    if '<tool_call>' in raw_string and '</tool_call>' in raw_string:
        try:
            import json
            tool_call_match = re.search(r'<tool_call>(.*?)</tool_call>', raw_string, re.DOTALL)
            if tool_call_match:
                tool_call_content = tool_call_match.group(1).strip()
                tool_data = json.loads(tool_call_content)
                if 'arguments' in tool_data and 'coordinate' in tool_data['arguments']:
                    coord = tool_data['arguments']['coordinate']
                    if isinstance(coord, list) and len(coord) == 2:
                        return tuple(map(int, coord))
        except (json.JSONDecodeError, KeyError, ValueError, AttributeError):
            pass
    
    matches = re.findall(r'\[\s*(\d+)\s*,\s*(\d+)\s*\]', raw_string)
    if len(matches) == 0:
        return -1, -1
    else:
        return tuple(map(int, matches[0]))

class GroundingAgent:
    def __init__(
        self,
        llm_base_url: str,
        model_name: str,
        runtime_conf: dict = {
            "temperature": 0.0,
            "max_tokens": 512, 
            "min_pixels": 3136,
            "max_pixels": 4096 * 2160,
        }
    ):
        self.llm_base_url = llm_base_url
        self.model_name = model_name
        self.runtime_conf = runtime_conf
        self.vlm = OpenAI(
            base_url=self.llm_base_url,
            api_key=os.environ.get("EXECUTOR_API_KEY", "empty"),
            timeout=float(os.environ.get("GROUNDING_TIMEOUT", "300")),
            max_retries=0, 
        )
        self.temperature = self.runtime_conf["temperature"]
        self.max_tokens = self.runtime_conf["max_tokens"]
        self.max_pixels = self.runtime_conf["max_pixels"]
        self.min_pixels = self.runtime_conf["min_pixels"]

    def check_connection(self) -> bool:
        """Return True when the grounding server accepts a connection."""
        try:
            response = requests.get(self.llm_base_url, timeout=10)
            return response.status_code in [200, 404, 405]
        except:
            return False

    def predict(self, instruction: str, obs: Dict) -> Dict:
        if not self.check_connection():
            error = "Model service is not available. Please check if the service is running."
            print(f"❌ {error}")
            return error, None
        
        drag_flag = False
        direction = None
        if "drag" in instruction:
            direction = instruction.split(" direction: ")[1]
            instruction = "long_press and scroll " + instruction
            drag_flag = True
            
        screenshot_bytes = obs["screenshot"]
        image = to_pil_image(screenshot_bytes)

        origin_h, origin_w = image.height, image.width
        resized_h, resized_w = smart_resize(origin_h, origin_w, factor=IMAGE_FACTOR, min_pixels=self.min_pixels, max_pixels=self.max_pixels)
        image = image.resize((resized_w, resized_h), Image.Resampling.LANCZOS)

        print(f"resized_h: {resized_h}, resized_w: {resized_w}")

        image_bytes = pil_to_bytes(image)
        encoded_string = base64.b64encode(image_bytes).decode("utf-8")

        messages = [
            {
                "role": "system",
                "content": [
                    {
                    "type": "text",
                    "text": "You are a helpful assistant."
                },
                {
                    "type": "text",
                    "text": """You are a GUI agent. You are given a task and your action history, with screenshots. You need to perform the next action to complete the task. \n\n## Output Format\nReturn a json object with function name and arguments within <tool_call></tool_call> XML tags:\n```\n<tool_call>\n{\"name\": \"grounding\", \"arguments\": <args-json-object>}\n</tool_call>\n```\n\n<args-json-object> represents the following item of the action space:\n\n## Action Space\n{\"action\": \"click\", \"coordinate\": [x, y]}"""
                }
                ]
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url", 
                        "image_url": {"url": f"data:image/png;base64,{encoded_string}"}
                    },
                    {
                        "type": "text", 
                        "text": instruction,
                        
                    }
                ]
            }
        ]

        print("--- Sending to Grounding Agent ---")
        print(f"Description: '{instruction}'")
        
        max_retries = 5
        
        for attempt in range(max_retries):
            try:
                print(f"--- grounding request {attempt + 1} ---")
                
                
                if attempt > 0:
                    print(f"waiting {2 ** attempt}s before retry...")
                    time.sleep(2 ** attempt)  
                
                with grounding_slot(self.llm_base_url):
                    response = self.vlm.chat.completions.create(
                        model=self.model_name,
                        messages=messages,
                        max_tokens=self.max_tokens,
                        temperature=self.temperature,
                    )
                _raw_exec = getattr(response.choices[0].message, "content", None)
                append_model_raw_log(
                    getattr(self, "raw_llm_log_path", None),
                    "executor_grounding",
                    _raw_exec,
                    step=getattr(self, "step_index", None),
                    model=self.model_name,
                )
                prediction = (response.choices[0].message.content or "").strip()
                print("prediction:", prediction)
                print(f"Raw response from model: '{prediction}'")

                coordinates = parse_coordinates_from_response(prediction)
            
                if coordinates == (-1, -1):
                    error = f"Failed to parse coordinates from: '{prediction}'"
                    print(error)
                    if attempt < max_retries - 1:
                        print(f"failed to parse coordinates, retrying ({attempt + 1}/{max_retries})")
                        continue
                    else:
                        return error, None

                if drag_flag:
                    instruction = instruction.replace("long_press and scroll", "drag")
                    instruction = instruction + " direction: " + direction
                json_action_dict = parsing_response_to_andoid_world_env_action(coordinates, instruction)
                return prediction, json_action_dict

            except Exception as e:
                error_type = type(e).__name__
                print(f"--- Attempt {attempt + 1} failed for grounding agent ---")
                print(f"Error type: {error_type}")

                
                
                if attempt < max_retries - 1:
                    if "Connection" in error_type or "ReadError" in error_type or "APIConnectionError" in error_type:
                        print(f"connection error, waiting {2 ** attempt}s before retry...")
                        time.sleep(2 ** attempt)
                    else:
                        print("retrying in 2s...")
                        time.sleep(2)
                else:
                    error = f"--- All retries failed for grounding agent --- Error: {error_type}"
                    print(error)

                    print("grounding failed; falling back to a center click")
                    try:
                        screenshot_data = obs["screenshot"]
                        image = to_pil_image(screenshot_data)
                        
                        center_x = image.width // 2
                        center_y = image.height // 2
                        
                        fallback_action = {
                            "action_type": "click",
                            "x": center_x,
                            "y": center_y
                        }
                        print(f"fallback click at screen center ({center_x}, {center_y})")
                        return f"Fallback action used due to grounding failure: {error}", fallback_action
                    except Exception as fallback_error:
                        print(f"fallback click failed: {fallback_error}")
                        return error, None
