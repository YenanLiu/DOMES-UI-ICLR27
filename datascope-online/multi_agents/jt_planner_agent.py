import json
import os
from io import BytesIO
from typing import Dict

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

from agents import AGENT_CONFIGS
from agents.utils import pil_to_base64

JT_PLAN_PROMPT_TEMPLATE = """# Role: Android Phone Operator AI
You are an AI that controls an Android phone to complete user requests. Your responsibilities:
- Answer questions by retrieving information from the phone.
- Perform tasks by executing precise actions.

# Action Framework
Respond with EXACT JSON format for one of these actions:
| Action          | Description                              | JSON Format Example                                                         |
|-----------------|----------------------------------------- |-----------------------------------------------------------------------------|
| `open_app`      | Open app from <Available Apps>           | `{{"action_type":"open_app", "app_name": "Chrome"}}`                        |
| `click`         | Tap visible element (describe clearly)   | `{{"action_type": "click", "target": "blue circle button at top-right"}}`   |
| `long_press`    | Long-press visible element               | `{{"action_type": "long_press", "target": "message from John"}}`            |
| `input_text`    | Type into field (This action includes clicking the text field, typing, and pressing enter—no need to click the target field first.) | `{{"action_type":"input_text", "text":"Hello", "target":"message input box"}}`|
| `answer`        | Respond to user                          | `{{"action_type":"answer", "text":"It's 25 degrees today."}}`               |
| `navigate_home` | Return to home screen                    | `{{"action_type": "navigate_home"}}`                                        |
| `navigate_back` | Navigate back                            | `{{"action_type": "navigate_back"}}`                                        |
| `scroll`        | Scroll direction (up/down/left/right)    | `{{"action_type":"scroll", "direction":"down"}}`                            |
| `status`        | Mark task as `complete` or `infeasible`  | `{{"action_type":"status", "goal_status":"complete"}}`                      |

# Execution Principles
1.Communication Rule:
   - ALWAYS use 'answer' action to reply to users - never assume on-screen text is sufficient
   - Please follow the user instruction strictly to answer the question, e.g., only return a single number, only return True/False, only return items separated by comma.

2.Efficiency First:
   - Choose simplest path to complete tasks
   - If action fails twice, try alternatives (e.g., long_press instead of click)

3. Smart Navigation:
   - Use `open_app` with provided available app list instead of manual navigation
   - Gather information when needed (e.g., open Calendar to check schedule)
   - For scrolling:
     * Scroll direction is INVERSE to swipe (scroll down to see lower content)
     * If scroll fails, try opposite direction

4. Text Operations:
   - You MUST first click the input box to activate it before typing the text.
   - Prefer `input_text` over manual typing
   - For text manipulation:
     1. Long-press to select
     2. Use selection bar options (Copy/Paste/Select All)
     3. Delete by selecting then cutting


# Current Context
- User Goal: `{goal}`
- Previous Actions: `{history}`
- Available Apps: `["Camera","Chrome","Clock","Contacts","Dialer","Files","Settings","Markor","Tasks","Simple Draw Pro","Simple Gallery Pro","Simple SMS Messenger","Audio Recorder","Pro Expense","Broccoli APP","OSMand","VLC","Joplin","Retro Music","OpenTracks","Simple Calendar Pro"]`


# Decision Process
1. Analyze goal, history, and current screen
2. Determine if task is already complete (use `status` if true)
3. If not, choose the most appropriate action to complete the task.
4. Output in exact format below, and ensure the Action is a valid JSON string:

Thought: [Analysis including reference to key steps/points when applicable]
Action: [Single JSON action]

# Output Format Example:
Thought: I need to open the chrome app to search for the information...
Action: {{"action_type": "open_app", "app_name": "Chrome"}}
"""


def parse_action(plan_output: str) -> tuple[str, str]:
    """
    Parse the Thought and Action from JT planner agent output.

    Expected format:
    Thought: [analysis]
    Action: [json_action]

    Args:
        plan_output: Raw output from JT planner agent

    Returns:
        Tuple of (thought, action)
    """
    try:
        # Split by 'Action:' to separate thought and action
        parts = plan_output.split("Action:")
        if len(parts) != 2:
            raise ValueError("Expected exactly one 'Action:' in the output")

        # Extract thought (remove 'Thought:' prefix and strip whitespace)
        thought_part = parts[0].strip()
        if thought_part.startswith("Thought:"):
            plan_thought = thought_part[8:].strip()  # Remove 'Thought:' prefix
        else:
            plan_thought = thought_part

        # Extract action (strip whitespace)
        plan_action = parts[1].strip()

        return plan_thought, plan_action

    except Exception:
        try:
            plan_action = json.loads(
                plan_output
            )  # for o4-mini or gpt-5-0807, the output is in json format directly, not following the standard format
            return "", json.dumps(plan_action)
        except Exception as e:
            raise ValueError(f"Error parsing plan output into json directly: {e}")


def parsing_jt_response_to_device_action(plan_action: str) -> Dict:
    """
    Parse the JSON action from JT planner agent output and convert to device environment action format.

    Args:
        plan_action: JSON string containing the action from JT planner

    Returns:
        Dict containing the parsed action in device format
    """
    try:
        # Parse the JSON action
        action_data = json.loads(plan_action)
        action_type = action_data.get("action_type")

        result = {}

        if action_type == "open_app":
            result = {"action_type": "open_app", "app_name": action_data.get("app_name", "")}

        elif action_type == "click":
            result = {"action_type": "click", "target": action_data.get("target", "")}

        elif action_type == "long_press":
            result = {"action_type": "long_press", "target": action_data.get("target", "")}

        elif action_type == "input_text":
            result = {
                "action_type": "input_text",
                "text": action_data.get("text", ""),
            }

        elif action_type == "answer":
            result = {"action_type": "answer", "text": action_data.get("text", "")}

        elif action_type == "navigate_home":
            result = {"action_type": "navigate_home"}

        elif action_type == "navigate_back":
            result = {"action_type": "navigate_back"}

        elif action_type == "scroll":
            result = {"action_type": "scroll", "direction": action_data.get("direction", "")}

        elif action_type == "status":
            result = {
                "action_type": "answer",
                "text": "task finished"
                if action_data.get("goal_status", "") == "complete"
                else "task failed",
            }

        else:
            raise ValueError(f"Unsupported action_type: {action_type}")

        return result

    except json.JSONDecodeError:
        raise ValueError(f"Invalid JSON format in plan_action: {plan_action}")
    except Exception:
        raise ValueError(f"Error parsing plan action: {plan_action}")


class JTPlannerExecutorAgent:
    def __init__(
        self,
        planner_llm_base_url: str,
        planner_model_name: str,
        executor_llm_base_url: str,
        executor_model_name: str,
        executor_agent_class: str,
        api_key: str = None,
        observation_type="screenshot",
        planner_runtime_conf: dict = {
            "history_n": 5,
            "temperature": 0.01,
            "max_tokens": 32 * 1024,
            "top_p": 0.9,
            "top_k": -1,
            "max_pixels": 16384 * 28 * 28,
            "min_pixels": 100 * 28 * 28,
        },
        # executor_runtime_conf: dict = {
        #     "history_n": 1,
        #     "temperature": 0.01,
        #     "max_tokens": 32 * 1024,
        #     "top_p": 0.9,
        #     "top_k": -1,
        #     "max_pixels": 16384 * 28 * 28,
        #     "min_pixels": 100 * 28 * 28,
        # }
    ):
        self.planner_llm_base_url = planner_llm_base_url
        self.executor_llm_base_url = executor_llm_base_url
        self.planner_model_name = planner_model_name
        self.executor_model_name = executor_model_name
        self.observation_type = observation_type
        self.planner_runtime_conf = planner_runtime_conf
        # self.executor_runtime_conf = executor_runtime_conf

        self.planner_vlm = OpenAI(
            base_url=self.planner_llm_base_url,
            api_key=api_key,
        )

        self.executor = AGENT_CONFIGS[executor_agent_class]["class"](
            llm_base_url=self.executor_llm_base_url,
            model_name=self.executor_model_name,
            api_key=os.getenv("EXECUTOR_API_KEY") or "empty",
            # runtime_conf=self.executor_runtime_conf
        )

        self.temperature = self.planner_runtime_conf["temperature"]
        self.max_tokens = self.planner_runtime_conf["max_tokens"]
        self.max_pixels = self.planner_runtime_conf["max_pixels"]
        self.min_pixels = self.planner_runtime_conf["min_pixels"]
        self.top_p = self.planner_runtime_conf["top_p"]
        self.top_k = self.planner_runtime_conf["top_k"]

        self.history_images = []
        self.history_responses = []
        self.conversation_history = []
        self.instructions = []
        self.plans = []
        self.actions = []

        if "history_n" in self.planner_runtime_conf:
            self.history_n = self.planner_runtime_conf["history_n"]
        else:
            self.history_n = 5

    def predict(
        self,
        instruction: str,
        obs: Dict,
    ) -> str:
        """
        Generate natural language UI interaction instructions based on the current observation.

        Args:
            instruction: User's instruction
            obs: Observation containing screenshot
            conversation_history: Previous conversation history

        Returns:
            Natural language UI interaction instructions
        """

        self.instructions.append(instruction)

        obs_image = obs["screenshot"]
        self.history_images.append(obs_image)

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

            if image.mode != "RGB":
                image = image.convert("RGB")

            images.append(image)

        action_history = "\n".join(
            [f"{idx + 1}. {action}" for idx, action in enumerate(self.actions)]
        )
        messages = [
            {
                "role": "system",
                "content": JT_PLAN_PROMPT_TEMPLATE.format(goal=instruction, history=action_history),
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
                    {"role": "assistant", "content": [{"type": "text", "text": history_response}]}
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
        temperature = self.temperature
        while True:
            if try_times <= 0:
                return "LLM client error"

            try:
                response = self.planner_vlm.chat.completions.create(
                    model=self.planner_model_name,
                    messages=messages,
                    max_tokens=self.max_tokens,
                    temperature=temperature,
                )
                plan = response.choices[0].message.content.strip()

                plan_thought, action = parse_action(plan)
                json_action_dict = parsing_jt_response_to_device_action(action)

                break

            except Exception:
                plan = None
                try_times -= 1

        if plan is None:
            raise RuntimeError("Failed to fetch response from client")

        if json_action_dict["action_type"] in ["click", "long_press"]:
            exec_instruction = f"{json_action_dict['action_type']} {json_action_dict['target']}"
            response, exec_action = self.executor.predict(exec_instruction, obs)
            json_action_dict = exec_action

        self.history_responses.append(plan)
        self.plans.append(plan)

        self.actions.append(json_action_dict)

        return plan, json_action_dict

    @backoff.on_exception(
        backoff.constant,
        (
            SSLError,
            openai.RateLimitError,
            openai.BadRequestError,
            openai.InternalServerError,
            InvalidArgument,
            ResourceExhausted,
            InternalServerError,
            BadRequest,
        ),
        interval=30,
        max_tries=10,
    )
    def reset(self, runtime_logger=None):
        """Reset agent state."""
        self.instructions = []
        self.plans = []
        self.history_images = []
        self.history_responses = []
        self.actions = []
