import json
import os
from typing import Any, Dict, Optional

import PIL
from PIL import Image, ImageDraw


def save_screenshot(screenshot, path) -> None:
    screenshot.save(path)


def extract_click_coordinates(action):
    x = action.get("x")
    y = action.get("y")
    action_corr = (x, y)
    return action_corr


# Function to draw points on an image
def draw_clicks_on_image(image_path, output_path, click_coords):
    image = Image.open(image_path)
    draw = ImageDraw.Draw(image)

    # Draw each click coordinate as a red circle
    (x, y) = click_coords
    radius = 20
    if x is not None and y is not None:
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill="red", outline="red")

    # Save the modified image
    save_screenshot(image, output_path)


class TrajLogger:
    def __init__(self, log_file_root: str, task_name: str):
        self.log_file_dir = os.path.join(log_file_root, task_name)
        self.log_file_name = "traj.json"
        self.screenshots_dir = "screenshots"
        self.marked_screenshots_dir = "marked_screenshots"
        if os.path.exists(self.log_file_dir):
            raise Exception(
                f"log_file_dir {self.log_file_dir} already exists, please specify a new one"
            )

        os.makedirs(self.log_file_dir, exist_ok=True)
        os.makedirs(os.path.join(self.log_file_dir, self.screenshots_dir), exist_ok=True)
        os.makedirs(os.path.join(self.log_file_dir, self.marked_screenshots_dir), exist_ok=True)

        with open(os.path.join(self.log_file_dir, self.log_file_name), "w") as f:
            json.dump({}, f)

    def log_traj(
        self,
        task_name: str,
        task_id: str | int,
        task_goal: str,
        step: int,
        prediction: str,
        action: Dict,
        screenshot: PIL.Image,
        memory: Any = None,
    ) -> None:
        if not isinstance(task_id, str):
            task_id = str(task_id)

        # dump traj to json file
        with open(os.path.join(self.log_file_dir, self.log_file_name), "r") as f:
            log_data = json.load(f)

        # Initialize the task_id entry if it doesn't exist
        if task_id not in log_data:
            log_data[task_id] = {}

        # Initialize the "traj" list if it doesn't exist
        if "traj" not in log_data[task_id]:
            log_data[task_id]["traj"] = []

        step_entry: Dict[str, Any] = {
            "task_goal": task_goal,
            "step": step,
            "prediction": prediction,
            "action": action,
        }
        if memory is not None:
            step_entry["memory"] = memory
        log_data[task_id]["traj"].append(step_entry)

        with open(os.path.join(self.log_file_dir, self.log_file_name), "w") as f:
            json.dump(log_data, f, ensure_ascii=False, indent=4)

        # save screenshot
        original_screenshot_path = os.path.join(
            self.log_file_dir, self.screenshots_dir, f"{task_name}-{task_id}-{step}.png"
        )
        save_screenshot(screenshot, original_screenshot_path)

        # save marked screenshot
        action_type = action.get("action_type")
        if action_type in ["click"]:
            click_coordinates = extract_click_coordinates(action)
            marked_screenshot_path = os.path.join(
                self.log_file_dir,
                self.marked_screenshots_dir,
                f"marked-{task_name}-{task_id}-{step}.png",
            )
            draw_clicks_on_image(
                original_screenshot_path, marked_screenshot_path, click_coordinates
            )

    def log_score(
        self,
        task_id: str | int,
        score: float,
        *,
        error_reason: Optional[str] = None,
        all_scores: Optional[Dict[str, float]] = None,
    ) -> None:
        if not isinstance(task_id, str):
            task_id = str(task_id)

        with open(os.path.join(self.log_file_dir, self.log_file_name), "r") as f:
            log_data = json.load(f)
        sub_log_data = log_data.get(task_id, [])
        if len(sub_log_data) == 0:
            raise ValueError(f"task_id {task_id} not found any traj in log file")
        log_data[task_id]["score"] = score
        if all_scores is not None:
            log_data[task_id]["all_scores"] = all_scores
        if error_reason is not None:
            log_data[task_id]["error_reason"] = error_reason
        with open(os.path.join(self.log_file_dir, self.log_file_name), "w") as f:
            json.dump(log_data, f, ensure_ascii=False)
