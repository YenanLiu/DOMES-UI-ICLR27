import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from typing import Any, Dict, Union, Optional
import PIL
from PIL import Image, ImageDraw
import json
from datetime import datetime
import fcntl
import time

def save_screenshot(screenshot, path) -> None:
  screenshot.save(path)
  print(f"Screenshot saved in {path}")

def extract_action_coordinates(action):
    """ click, long_press, drag"""
    action_type = action.get('action_type', '')
    x = action.get('x')
    y = action.get('y')
    
    if action_type == 'drag':
        
        end_x = action.get('end_x')
        end_y = action.get('end_y')
        direction = action.get('direction')
        return {
            'action_type': 'drag',
            'start': (x, y),
            'end': (end_x, end_y) if end_x is not None and end_y is not None else None,
            'direction': direction
        }
    else:
        
        return {
            'action_type': action_type,
            'point': (x, y)
        }

def draw_action_coordinates_on_image(image_path, output_path, action_coords, action_type):
    """ click, long_press, drag"""
    max_retries = 5
    retry_delay = 0.1
    
    for attempt in range(max_retries):
        try:
            if not os.path.exists(image_path):
                if attempt < max_retries - 1:
                    time.sleep(retry_delay)
                    continue
                else:
                    raise FileNotFoundError(f"Screenshot file not found: {image_path}")
            
            image = Image.open(image_path)
            image = image.copy()
            draw = ImageDraw.Draw(image)

            if action_type == 'drag' and isinstance(action_coords, dict):
                
                start = action_coords.get('start')
                end = action_coords.get('end')
                direction = action_coords.get('direction')
                
                if start and start[0] is not None and start[1] is not None:
                    x, y = start[0], start[1]
                    radius = 20
                    
                    draw.ellipse((x - radius, y - radius, x + radius, y + radius), 
                                fill='green', outline='red', width=3)
                    
                    crosshair_size = 10
                    draw.line([(x - crosshair_size, y), (x + crosshair_size, y)], fill='red', width=2)
                    draw.line([(x, y - crosshair_size), (x, y + crosshair_size)], fill='red', width=2)
                    
                    
                    if end and end[0] is not None and end[1] is not None:
                        end_x, end_y = end[0], end[1]
                        
                        draw.ellipse((end_x - radius, end_y - radius, end_x + radius, end_y + radius), 
                                    fill='blue', outline='red', width=3)
                        
                        draw.line([(end_x - crosshair_size, end_y), (end_x + crosshair_size, end_y)], fill='red', width=2)
                        draw.line([(end_x, end_y - crosshair_size), (end_x, end_y + crosshair_size)], fill='red', width=2)
                        
                        draw.line([(x, y), (end_x, end_y)], fill='orange', width=3)
                    
                    elif direction:
                        
                        img_width, img_height = image.size
                        offset_ratio = 0.3
                        if direction == 'up':
                            end_x, end_y = x, max(0, y - int(img_height * offset_ratio))
                        elif direction == 'down':
                            end_x, end_y = x, min(img_height - 1, y + int(img_height * offset_ratio))
                        elif direction == 'left':
                            end_x, end_y = max(0, x - int(img_width * offset_ratio)), y
                        elif direction == 'right':
                            end_x, end_y = min(img_width - 1, x + int(img_width * offset_ratio)), y
                        else:
                            end_x, end_y = x, y
                        
                        
                        draw.line([(x, y), (end_x, end_y)], fill='orange', width=3)
                        
                        arrow_size = 15
                        if direction == 'up':
                            draw.polygon([(end_x, end_y), (end_x - arrow_size, end_y + arrow_size), 
                                        (end_x + arrow_size, end_y + arrow_size)], fill='orange', outline='orange')
                        elif direction == 'down':
                            draw.polygon([(end_x, end_y), (end_x - arrow_size, end_y - arrow_size), 
                                        (end_x + arrow_size, end_y - arrow_size)], fill='orange', outline='orange')
                        elif direction == 'left':
                            draw.polygon([(end_x, end_y), (end_x + arrow_size, end_y - arrow_size), 
                                        (end_x + arrow_size, end_y + arrow_size)], fill='orange', outline='orange')
                        elif direction == 'right':
                            draw.polygon([(end_x, end_y), (end_x - arrow_size, end_y - arrow_size), 
                                        (end_x - arrow_size, end_y + arrow_size)], fill='orange', outline='orange')
            
            elif action_type in ['click', 'long_press'] and isinstance(action_coords, dict):
                
                point = action_coords.get('point')
                if point and point[0] is not None and point[1] is not None:
                    x, y = point[0], point[1]
                    radius = 20
                    
                    fill_color = 'green' if action_type == 'click' else 'yellow'
                    draw.ellipse((x - radius, y - radius, x + radius, y + radius), 
                                fill=fill_color, outline='red', width=3)
                    
                    crosshair_size = 10
                    draw.line([(x - crosshair_size, y), (x + crosshair_size, y)], fill='red', width=2)
                    draw.line([(x, y - crosshair_size), (x, y + crosshair_size)], fill='red', width=2)
            
            elif isinstance(action_coords, tuple):
                
                (x, y) = action_coords
                radius = 20
                if x and y:
                    draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill='green', outline='red')

            save_screenshot(image, output_path)
            break
        except (Image.UnidentifiedImageError, OSError) as e:
            if attempt < max_retries - 1:
                time.sleep(retry_delay)
                continue
            else:
                print(f"Warning: Failed to open image file {image_path} after {max_retries} attempts: {e}")
                try:
                    import shutil
                    shutil.copy2(image_path, output_path)
                    print(f"Copied original screenshot to {output_path} without markings")
                except Exception as copy_error:
                    print(f"Error copying screenshot: {copy_error}")
                break


def extract_click_coordinates(action):
    """ click """
    coords = extract_action_coordinates(action)
    if isinstance(coords, dict) and 'point' in coords:
        return coords['point']
    return None

def draw_clicks_on_image(image_path, output_path, click_coords):
    """ click """
    if isinstance(click_coords, tuple):
        
        action_coords = {'action_type': 'click', 'point': click_coords}
        draw_action_coordinates_on_image(image_path, output_path, action_coords, 'click')
    else:
        
        draw_action_coordinates_on_image(image_path, output_path, click_coords, 'click')


def screenshot_display_width_px(image_path: str, divisor: int = 6, default: int = 180) -> int:
    """Display width = natural width // divisor (e.g. 1080px -> 180px for divisor=6)."""
    try:
        with Image.open(image_path) as im:
            w = im.size[0]
            return max(1, w // divisor)
    except Exception:
        return default


def append_model_raw_log(
    log_path: Optional[str],
    role: str,
    raw_content: Optional[str],
    *,
    step: Optional[int] = None,
    model: Optional[str] = None,
) -> None:
    """Append one LLM raw completion to a plain-text log file (not traj.json / traj.md)."""
    if not log_path:
        return
    if raw_content is None:
        body = "(null)"
    elif isinstance(raw_content, str):
        body = raw_content
    else:
        body = str(raw_content)

    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    header_parts = [f"{'=' * 20}", ts, role]
    if step is not None:
        header_parts.append(f"step={step}")
    if model:
        header_parts.append(f"model={model}")
    header = " | ".join(header_parts) + f" {'=' * 20}\n"

    parent = os.path.dirname(os.path.abspath(log_path))
    if parent:
        os.makedirs(parent, exist_ok=True)

    try:
        with open(log_path, "a", encoding="utf-8") as f:
            try:
                fcntl.flock(f.fileno(), fcntl.LOCK_EX)
                f.write(header)
                f.write(body)
                if not body.endswith("\n"):
                    f.write("\n")
                f.flush()
                os.fsync(f.fileno())
            finally:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)
    except OSError as e:
        print(f"Warning: append_model_raw_log failed ({log_path}): {e}")


class TrajLogger():
    def __init__(self, log_file_root: str, task_name: str, resume: bool = False, use_markdown: bool = True, planner_prompt: Optional[str] = None):
        self.log_file_dir = os.path.join(log_file_root, task_name)
        self.log_file_name = "traj.json"
        self.log_file_name_md = "traj.md"
        self.screenshots_dir = "screenshots"
        self.marked_screenshots_dir = "marked_screenshots"
        self.use_markdown = use_markdown
        
        if not resume and os.path.exists(self.log_file_dir):
            import shutil
            shutil.rmtree(self.log_file_dir)

        os.makedirs(self.log_file_dir, exist_ok=True)
        os.makedirs(os.path.join(self.log_file_dir, self.screenshots_dir), exist_ok=True)
        os.makedirs(os.path.join(self.log_file_dir, self.marked_screenshots_dir), exist_ok=True)

        traj_file_path = os.path.join(self.log_file_dir, self.log_file_name)
        if not resume or not os.path.exists(traj_file_path):
            with open(traj_file_path, "w") as f:
                json.dump({}, f, ensure_ascii=False, indent=4)
        
        if self.use_markdown:
            md_file_path = os.path.join(self.log_file_dir, self.log_file_name_md)
            if not resume or not os.path.exists(md_file_path):
                with open(md_file_path, "w", encoding="utf-8") as f:
                    f.write(f"# Task Trajectory Log: {task_name}\n\n")
                    f.write(f"**Created at**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
                    f.write("---\n\n")
        
        if planner_prompt is not None:
            prompt_file_path = os.path.join(self.log_file_dir, "prompt.py")
            if not resume or not os.path.exists(prompt_file_path):
                with open(prompt_file_path, "w", encoding="utf-8") as f:
                    f.write(f'"""Planner prompt used for this trajectory.\n')
                    f.write(f'Generated at: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}\n"""\n\n')
                    f.write('PLANNER_PROMPT = """')
                    f.write(planner_prompt)
                    f.write('"""\n')  
  
    def log_traj(self, task_name: str, task_id: Union[str, int], task_goal: str, step: int, prediction: str, action: Optional[Dict], screenshot: PIL.Image, memory: Optional[str] = None, memory_actions: Optional[Union[str, list]] = None) -> None:
        if not isinstance(task_id, str):
            task_id = str(task_id)
        
        if isinstance(task_goal, dict):
            task_goal = task_goal.get("goal") or task_goal.get("text") or str(task_goal)
        elif not isinstance(task_goal, str):
            task_goal = str(task_goal)
        
        if isinstance(prediction, dict):
            prediction = json.dumps(prediction, indent=2, ensure_ascii=False)
        elif not isinstance(prediction, str):
            prediction = str(prediction)
        
        if memory is not None:
            if isinstance(memory, dict):
                memory = json.dumps(memory, indent=2, ensure_ascii=False)
            elif not isinstance(memory, str):
                memory = str(memory)

        traj_file_path = os.path.join(self.log_file_dir, self.log_file_name)
        
        max_retries = 5
        retry_delay = 0.1
        log_data = None
        
        
        for attempt in range(max_retries):
            try:
                f = open(traj_file_path, "r+")
                
                fcntl.flock(f.fileno(), fcntl.LOCK_EX)
                f.seek(0)
                log_data = json.load(f)
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)
                f.close()
                break
            except (IOError, OSError, json.JSONDecodeError) as e:
                try:
                    f.close()
                except:
                    pass
                if attempt < max_retries - 1:
                    time.sleep(retry_delay)
                    continue
                else:
                    
                    try:
                        with open(traj_file_path, "r") as f_read:
                            log_data = json.load(f_read)
                    except:
                        log_data = None
                    break
        
        if log_data is None:
            log_data = {}

        if task_id not in log_data:
            log_data[task_id] = {"task_goal": task_goal, "traj": []}
        elif "traj" not in log_data[task_id]:
            log_data[task_id]["traj"] = []

        
        existing_steps = {entry.get("step") for entry in log_data[task_id]["traj"] if isinstance(entry, dict)}
        if step in existing_steps:
            # print(f"Step {step} already exists for task_id {task_id}, skipping duplicate log")
            return

        traj_entry = {
            "task_goal": task_goal,
            "step": step,
            "prediction": prediction,
            "action": action,
        }
        
        if memory:
            traj_entry["memory"] = memory
        
        if memory_actions:
            if isinstance(memory_actions, str):
                try:
                    memory_actions = json.loads(memory_actions)
                except json.JSONDecodeError:
                    pass
            traj_entry["memory_actions"] = memory_actions
        
        log_data[task_id]["traj"].append(traj_entry)

        
        for attempt in range(max_retries):
            try:
                f = open(traj_file_path, "w")
                fcntl.flock(f.fileno(), fcntl.LOCK_EX)  
                json.dump(log_data, f, ensure_ascii=False, indent=4)
                f.flush()
                os.fsync(f.fileno())  
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)
                f.close()
                break
            except (IOError, OSError) as e:
                try:
                    fcntl.flock(f.fileno(), fcntl.LOCK_UN)
                    f.close()
                except:
                    pass
                if attempt < max_retries - 1:
                    time.sleep(retry_delay)
                    continue
                else:
                    
                    try:
                        with open(traj_file_path, "w") as f_write:
                            json.dump(log_data, f_write, ensure_ascii=False, indent=4)
                    except Exception as final_e:
                        print(f"ERROR: Failed to write trajectory after {max_retries} attempts: {final_e}")
                    break

        screenshot_copy = screenshot.copy()
        original_screenshot_path = os.path.join(self.log_file_dir, self.screenshots_dir, f"{task_name}-{task_id}-{step}.png")
        save_screenshot(screenshot_copy, original_screenshot_path)

        if action is not None:
            action_type = action.get("action_type")
            if action_type in ["click", "long_press", "drag"]:
                action_coordinates = extract_action_coordinates(action)
                marked_screenshot_path = os.path.join(self.log_file_dir, self.marked_screenshots_dir, f"marked-{task_name}-{task_id}-{step}.png")
                draw_action_coordinates_on_image(original_screenshot_path, marked_screenshot_path, action_coordinates, action_type)
        
        if self.use_markdown:
            self._write_markdown_log(task_name, task_id, task_goal, step, prediction, action, memory, memory_actions)
    
    def _format_memory_for_markdown(self, memory: str) -> str:
        """memoryMarkdown"""
        if not memory:
            return "*No memory recorded*"
        
        if isinstance(memory, dict):
            memory = json.dumps(memory, indent=2, ensure_ascii=False)
        elif not isinstance(memory, str):
            memory = str(memory)
        
        formatted_lines = []
        for line in memory.split('\n'):
            line = line.strip()
            if not line:
                formatted_lines.append("")
            elif line.startswith('<<<') and line.endswith('>>>'):
                formatted_lines.append(f"**{line}**")
            elif ':' in line and not line.startswith(' '):
                formatted_lines.append(f"- {line}")
            else:
                formatted_lines.append(line)
        
        return '\n'.join(formatted_lines)
    
    def _extract_memory_from_prediction(self, prediction: str) -> tuple:
        """predictionmemory"""
        if not prediction:
            return prediction, None
        
        if isinstance(prediction, dict):
            prediction = json.dumps(prediction, indent=2, ensure_ascii=False)
        elif not isinstance(prediction, str):
            prediction = str(prediction)
        
        lines = prediction.split('\n')
        pure_thought_lines = []
        memory_lines = []
        in_memory_block = False
        
        for line in lines:
            stripped = line.strip()
            if stripped.startswith('<<<') and 'START>>>' in stripped:
                in_memory_block = True
                memory_lines.append(line)
            elif stripped.startswith('<<<') and 'END>>>' in stripped:
                memory_lines.append(line)
                in_memory_block = False
            elif in_memory_block:
                memory_lines.append(line)
            else:
                pure_thought_lines.append(line)
        
        pure_thought = '\n'.join(pure_thought_lines).strip()
        extracted_memory = '\n'.join(memory_lines).strip() if memory_lines else None
        
        return pure_thought, extracted_memory

    def _write_traj_screenshot_blocks(
        self,
        f,
        action_type: Optional[str],
        screenshot_filename: str,
        marked_screenshot_filename: str,
    ) -> None:
        """GFM table + Markdown images (![]()) — Cursor/VS Code preview often blocks local HTML <img>."""
        orig_rel = f"./{self.screenshots_dir}/{screenshot_filename}"
        marked_rel = f"./{self.marked_screenshots_dir}/{marked_screenshot_filename}"
        orig_abs = os.path.join(self.log_file_dir, self.screenshots_dir, screenshot_filename)
        marked_abs = os.path.join(self.log_file_dir, self.marked_screenshots_dir, marked_screenshot_filename)
        has_marked = os.path.isfile(marked_abs)
        f.write("#### 📸 Screenshots\n\n")
        if has_marked:
            action_label = {
                "click": "click point",
                "long_press": "long press point",
                "drag": "drag coordinates",
            }.get(action_type or "", "overlay")
            f.write(f"| Original | Marked ({action_label}) |\n")
            f.write("| :---: | :---: |\n")
            f.write(f"| ![Original]({orig_rel}) | ![Marked]({marked_rel}) |\n\n")
        else:
            f.write("**Original Screenshot:**\n\n")
            f.write(f"![Original]({orig_rel})\n\n")
    
    def _write_markdown_content(self, md_file_path: str, task_id: str, task_goal: str, step: int,
                                prediction: str, action: Optional[Dict], memory: Optional[str],
                                memory_actions: Optional[Union[str, list]], original_coord: Optional[tuple],
                                task_name: str, task_id_exists: bool) -> None:
        """Markdown"""
        pure_thought, extracted_memory = self._extract_memory_from_prediction(prediction)
        display_memory = extracted_memory if extracted_memory else memory
        
        with open(md_file_path, "a", encoding="utf-8") as f:
            if step > 1:
                f.write("\n---\n\n")
            
            if step == 1 and not task_id_exists:
                f.write(f"## Task ID: {task_id}\n\n")
                f.write(f"**Task Goal**: {task_goal}\n\n")
            
            f.write(f"### Step {step}\n\n")
            f.write(f"**Timestamp**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            if display_memory:
                f.write("#### 🧠 Memory State\n\n")
                f.write("```\n")
                f.write(self._format_memory_for_markdown(display_memory))
                f.write("\n```\n\n")
            
            if memory_actions:
                f.write("#### 🔄 Memory Actions\n\n")
                if isinstance(memory_actions, str):
                    try:
                        memory_actions = json.loads(memory_actions)
                    except json.JSONDecodeError:
                        pass
                if isinstance(memory_actions, list) and len(memory_actions) > 0:
                    f.write("```json\n")
                    f.write(json.dumps(memory_actions, indent=2, ensure_ascii=False))
                    f.write("\n```\n\n")
                elif memory_actions:
                    f.write(f"`{memory_actions}`\n\n")
            
            f.write("#### 💭 Thought & Reasoning\n\n")
            if pure_thought.startswith("Thought:"):
                pure_thought = pure_thought.replace("Thought:", "").strip()
            if "Action:" in pure_thought:
                pure_thought = pure_thought.split("Action:", 1)[0].strip()
            
            f.write("```\n")
            f.write(pure_thought if pure_thought else "No additional reasoning provided.")
            f.write("\n```\n\n")
            
            f.write("#### 🎯 Action\n\n")
            if action is not None:
                f.write(f"**Type**: `{action.get('action_type', 'unknown')}`\n\n")
                action_type = action.get('action_type')
                if action_type == 'click':
                    if original_coord:
                        f.write(f"- **Model Original Coordinates** (normalized 0-1000): {original_coord}\n")
                        f.write(f"- **Converted Coordinates** (absolute pixels): ({action.get('x', 'N/A')}, {action.get('y', 'N/A')})\n")
                    else:
                        f.write(f"- **Coordinates**: ({action.get('x', 'N/A')}, {action.get('y', 'N/A')})\n")
                elif action_type == 'long_press':
                    f.write(f"- **Coordinates**: ({action.get('x', 'N/A')}, {action.get('y', 'N/A')})\n")
                elif action_type == 'drag':
                    f.write(f"- **Start Coordinates**: ({action.get('x', 'N/A')}, {action.get('y', 'N/A')})\n")
                    if action.get('end_x') is not None and action.get('end_y') is not None:
                        f.write(f"- **End Coordinates**: ({action.get('end_x', 'N/A')}, {action.get('end_y', 'N/A')})\n")
                    if action.get('direction'):
                        f.write(f"- **Direction**: {action.get('direction', 'N/A')}\n")
                elif action_type == 'input_text':
                    f.write(f"- **Text**: {action.get('text', 'N/A')}\n")
                elif action_type == 'scroll':
                    f.write(f"- **Direction**: {action.get('direction', 'N/A')}\n")
                elif action_type == 'open_app':
                    f.write(f"- **App Name**: {action.get('app_name', 'N/A')}\n")
                elif action_type == 'answer':
                    f.write(f"- **Answer**: {action.get('text', 'N/A')}\n")
                else:
                    for key, value in action.items():
                        if key != 'action_type':
                            f.write(f"- **{key}**: {value}\n")
            else:
                f.write("**Type**: `None` (Error occurred during agent prediction)\n\n")
                action_type = None
            
            f.write("\n")
            
            screenshot_filename = f"{task_name}-{task_id}-{step}.png"
            marked_screenshot_filename = f"marked-{task_name}-{task_id}-{step}.png"
            self._write_traj_screenshot_blocks(
                f, action_type, screenshot_filename, marked_screenshot_filename
            )
    
    def _write_markdown_log(self, task_name: str, task_id: str, task_goal: str, step: int, 
                           prediction: str, action: Optional[Dict], memory: Optional[str] = None, memory_actions: Optional[Union[str, list]] = None) -> None:
        """Markdown"""
        original_coord = None
        try:
            import re
            tool_call_match = re.search(r'<tool_call>\s*(\{.*?\})\s*</tool_call>', prediction, re.DOTALL)
            if tool_call_match:
                tool_call_data = json.loads(tool_call_match.group(1))
                if 'arguments' in tool_call_data and 'coordinate' in tool_call_data['arguments']:
                    original_coord = tool_call_data['arguments']['coordinate']
        except Exception:
            pass
        
        md_file_path = os.path.join(self.log_file_dir, self.log_file_name_md)
        
        max_retries = 5
        retry_delay = 0.1
        for attempt in range(max_retries):
            try:
                f = open(md_file_path, "r+", encoding="utf-8")
                try:
                    fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    
                    f.seek(0)
                    existing_content = f.read()
                    
                    task_id_already_exists = False
                    task_id_marker = f"## Task ID: {task_id}\n"
                    if task_id_marker in existing_content:
                        task_id_already_exists = True
                        task_id_pos = existing_content.find(task_id_marker)
                        if task_id_pos != -1:
                            next_task_id_pos = existing_content.find("\n## Task ID:", task_id_pos + len(task_id_marker))
                            task_section = existing_content[task_id_pos:] if next_task_id_pos == -1 else existing_content[task_id_pos:next_task_id_pos]
                            
                            task_goal_marker = f"**Task Goal**: {task_goal}\n"
                            if task_goal_marker not in task_section:
                                print(f"⚠️ [TrajLogger] Task ID {task_id} exists but Task Goal mismatch. Expected: {task_goal}, Found in file: {task_section[:200]}")
                                fcntl.flock(f.fileno(), fcntl.LOCK_UN)
                                f.close()
                                return
                            
                            step_marker = f"### Step {step}\n"
                            if step_marker in task_section:
                                prediction_preview = prediction[:100] if prediction else ""
                                if prediction_preview in task_section:
                                    fcntl.flock(f.fileno(), fcntl.LOCK_UN)
                                    f.close()
                                    return
                    else:
                        if existing_content.strip() and "## Task ID:" in existing_content:
                            import re
                            task_id_pattern = r"## Task ID: (\S+)\n"
                            other_task_ids = [m.group(1) for m in re.finditer(task_id_pattern, existing_content) if m.group(1) != str(task_id)]
                            
                            if other_task_ids:
                                for other_task_id in other_task_ids:
                                    other_task_id_marker = f"## Task ID: {other_task_id}\n"
                                    other_task_id_pos = existing_content.find(other_task_id_marker)
                                    if other_task_id_pos != -1:
                                        next_task_id_pos = existing_content.find("\n## Task ID:", other_task_id_pos + len(other_task_id_marker))
                                        other_task_section = existing_content[other_task_id_pos:] if next_task_id_pos == -1 else existing_content[other_task_id_pos:next_task_id_pos]
                                        
                                        task_goal_match = re.search(r"\*\*Task Goal\*\*: (.+?)\n", other_task_section)
                                        if task_goal_match and task_goal_match.group(1) != task_goal:
                                            print(f"⚠️ [TrajLogger] Found different Task Goal in file. Current: {task_goal}, Existing: {task_goal_match.group(1)}. Skipping write to prevent task mixing.")
                                            fcntl.flock(f.fileno(), fcntl.LOCK_UN)
                                            f.close()
                                            return
                        
                        step_marker = f"### Step {step}\n"
                        if step_marker in existing_content:
                            prediction_preview = prediction[:100] if prediction else ""
                            if prediction_preview in existing_content:
                                fcntl.flock(f.fileno(), fcntl.LOCK_UN)
                                f.close()
                                return
                    
                    f.seek(0, 2)
                    
                    if step > 1:
                        f.write("\n---\n\n")
                    
                    if step == 1 and not task_id_already_exists:
                        f.write(f"## Task ID: {task_id}\n\n")
                        f.write(f"**Task Goal**: {task_goal}\n\n")
                    
                    f.write(f"### Step {step}\n\n")
                    f.write(f"**Timestamp**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
                    
                    pure_thought, extracted_memory = self._extract_memory_from_prediction(prediction)
                    display_memory = extracted_memory if extracted_memory else memory
                    
                    if display_memory:
                        f.write("#### 🧠 Memory State\n\n")
                        f.write("```\n")
                        f.write(self._format_memory_for_markdown(display_memory))
                        f.write("\n```\n\n")
                    
                    if memory_actions:
                        f.write("#### 🔄 Memory Actions\n\n")
                        if isinstance(memory_actions, str):
                            try:
                                memory_actions = json.loads(memory_actions)
                            except json.JSONDecodeError:
                                pass
                        if isinstance(memory_actions, list) and len(memory_actions) > 0:
                            f.write("```json\n")
                            f.write(json.dumps(memory_actions, indent=2, ensure_ascii=False))
                            f.write("\n```\n\n")
                        elif memory_actions:
                            f.write(f"`{memory_actions}`\n\n")
                    
                    f.write("#### 💭 Thought & Reasoning\n\n")
                    if pure_thought.startswith("Thought:"):
                        pure_thought = pure_thought.replace("Thought:", "").strip()
                    if "Action:" in pure_thought:
                        pure_thought = pure_thought.split("Action:", 1)[0].strip()
                    
                    f.write("```\n")
                    f.write(pure_thought if pure_thought else "No additional reasoning provided.")
                    f.write("\n```\n\n")
                    
                    f.write("#### 🎯 Action\n\n")
                    if action is not None:
                        f.write(f"**Type**: `{action.get('action_type', 'unknown')}`\n\n")
                        action_type = action.get('action_type')
                        if action_type == 'click':
                            if original_coord:
                                f.write(f"- **Model Original Coordinates** (normalized 0-1000): {original_coord}\n")
                                f.write(f"- **Converted Coordinates** (absolute pixels): ({action.get('x', 'N/A')}, {action.get('y', 'N/A')})\n")
                            else:
                                f.write(f"- **Coordinates**: ({action.get('x', 'N/A')}, {action.get('y', 'N/A')})\n")
                        elif action_type == 'long_press':
                            f.write(f"- **Coordinates**: ({action.get('x', 'N/A')}, {action.get('y', 'N/A')})\n")
                        elif action_type == 'drag':
                            f.write(f"- **Start Coordinates**: ({action.get('x', 'N/A')}, {action.get('y', 'N/A')})\n")
                            if action.get('end_x') is not None and action.get('end_y') is not None:
                                f.write(f"- **End Coordinates**: ({action.get('end_x', 'N/A')}, {action.get('end_y', 'N/A')})\n")
                            if action.get('direction'):
                                f.write(f"- **Direction**: {action.get('direction', 'N/A')}\n")
                        elif action_type == 'input_text':
                            f.write(f"- **Text**: {action.get('text', 'N/A')}\n")
                        elif action_type == 'scroll':
                            f.write(f"- **Direction**: {action.get('direction', 'N/A')}\n")
                        elif action_type == 'open_app':
                            f.write(f"- **App Name**: {action.get('app_name', 'N/A')}\n")
                        elif action_type == 'answer':
                            f.write(f"- **Answer**: {action.get('text', 'N/A')}\n")
                        else:
                            for key, value in action.items():
                                if key != 'action_type':
                                    f.write(f"- **{key}**: {value}\n")
                    else:
                        f.write("**Type**: `None` (Error occurred during agent prediction)\n\n")
                        action_type = None
                    
                    f.write("\n")
                    
                    screenshot_filename = f"{task_name}-{task_id}-{step}.png"
                    marked_screenshot_filename = f"marked-{task_name}-{task_id}-{step}.png"
                    self._write_traj_screenshot_blocks(
                        f, action_type, screenshot_filename, marked_screenshot_filename
                    )
                    
                    f.flush()
                    fcntl.flock(f.fileno(), fcntl.LOCK_UN)
                    f.close()
                    break
                except (IOError, OSError) as e:
                    f.close()
                    if attempt < max_retries - 1:
                        time.sleep(retry_delay)
                        continue
                    else:
                        fallback_task_id_exists = False
                        try:
                            if os.path.exists(md_file_path):
                                with open(md_file_path, "r", encoding="utf-8") as f_check:
                                    existing_content_check = f_check.read()
                                    task_id_marker_check = f"## Task ID: {task_id}\n"
                                    if task_id_marker_check in existing_content_check:
                                        fallback_task_id_exists = True
                                        task_id_pos_check = existing_content_check.find(task_id_marker_check)
                                        if task_id_pos_check != -1:
                                            next_task_id_pos_check = existing_content_check.find("\n## Task ID:", task_id_pos_check + len(task_id_marker_check))
                                            task_section_check = existing_content_check[task_id_pos_check:] if next_task_id_pos_check == -1 else existing_content_check[task_id_pos_check:next_task_id_pos_check]
                                            
                                            task_goal_marker_check = f"**Task Goal**: {task_goal}\n"
                                            if task_goal_marker_check not in task_section_check:
                                                print(f"⚠️ [TrajLogger] Task ID {task_id} exists but Task Goal mismatch. Expected: {task_goal}, Found in file: {task_section_check[:200]}")
                                                return
                                            
                                            step_marker_check = f"### Step {step}\n"
                                            if step_marker_check in task_section_check:
                                                prediction_preview_check = prediction[:100] if prediction else ""
                                                if prediction_preview_check in task_section_check:
                                                    return
                                    else:
                                        if existing_content_check.strip() and "## Task ID:" in existing_content_check:
                                            import re
                                            task_id_pattern = r"## Task ID: (\S+)\n"
                                            other_task_ids = [m.group(1) for m in re.finditer(task_id_pattern, existing_content_check) if m.group(1) != str(task_id)]
                                            
                                            if other_task_ids:
                                                for other_task_id in other_task_ids:
                                                    other_task_id_marker = f"## Task ID: {other_task_id}\n"
                                                    other_task_id_pos = existing_content_check.find(other_task_id_marker)
                                                    if other_task_id_pos != -1:
                                                        next_task_id_pos = existing_content_check.find("\n## Task ID:", other_task_id_pos + len(other_task_id_marker))
                                                        other_task_section = existing_content_check[other_task_id_pos:] if next_task_id_pos == -1 else existing_content_check[other_task_id_pos:next_task_id_pos]
                                                        
                                                        task_goal_match = re.search(r"\*\*Task Goal\*\*: (.+?)\n", other_task_section)
                                                        if task_goal_match and task_goal_match.group(1) != task_goal:
                                                            print(f"⚠️ [TrajLogger] Found different Task Goal in file. Current: {task_goal}, Existing: {task_goal_match.group(1)}. Skipping write to prevent task mixing.")
                                                            return
                        except Exception:
                            pass
                        
                        self._write_markdown_content(md_file_path, task_id, task_goal, step, prediction, action, memory, memory_actions, original_coord, task_name, fallback_task_id_exists)
                        break
            except (IOError, OSError) as e:
                if attempt < max_retries - 1:
                    time.sleep(retry_delay)
                    continue
                else:
                    final_fallback_task_id_exists = False
                    try:
                        if os.path.exists(md_file_path):
                            with open(md_file_path, "r", encoding="utf-8") as f_check:
                                existing_content_final = f_check.read()
                                task_id_marker_final = f"## Task ID: {task_id}\n"
                                if task_id_marker_final in existing_content_final:
                                    final_fallback_task_id_exists = True
                                    task_id_pos_final = existing_content_final.find(task_id_marker_final)
                                    if task_id_pos_final != -1:
                                        next_task_id_pos_final = existing_content_final.find("\n## Task ID:", task_id_pos_final + len(task_id_marker_final))
                                        task_section_final = existing_content_final[task_id_pos_final:] if next_task_id_pos_final == -1 else existing_content_final[task_id_pos_final:next_task_id_pos_final]
                                        
                                        task_goal_marker_final = f"**Task Goal**: {task_goal}\n"
                                        if task_goal_marker_final not in task_section_final:
                                            print(f"⚠️ [TrajLogger] Task ID {task_id} exists but Task Goal mismatch in final fallback. Expected: {task_goal}")
                                            return
                                else:
                                    if existing_content_final.strip() and "## Task ID:" in existing_content_final:
                                        import re
                                        task_id_pattern = r"## Task ID: (\S+)\n"
                                        other_task_ids_final = [m.group(1) for m in re.finditer(task_id_pattern, existing_content_final) if m.group(1) != str(task_id)]
                                        
                                        if other_task_ids_final:
                                            for other_task_id in other_task_ids_final:
                                                other_task_id_marker = f"## Task ID: {other_task_id}\n"
                                                other_task_id_pos = existing_content_final.find(other_task_id_marker)
                                                if other_task_id_pos != -1:
                                                    next_task_id_pos = existing_content_final.find("\n## Task ID:", other_task_id_pos + len(other_task_id_marker))
                                                    other_task_section = existing_content_final[other_task_id_pos:] if next_task_id_pos == -1 else existing_content_final[other_task_id_pos:next_task_id_pos]
                                                    
                                                    task_goal_match = re.search(r"\*\*Task Goal\*\*: (.+?)\n", other_task_section)
                                                    if task_goal_match and task_goal_match.group(1) != task_goal:
                                                        print(f"⚠️ [TrajLogger] Found different Task Goal in final fallback. Current: {task_goal}, Existing: {task_goal_match.group(1)}. Skipping write.")
                                                        return
                    except Exception:
                        pass
                    
                    self._write_markdown_content(md_file_path, task_id, task_goal, step, prediction, action, memory, memory_actions, original_coord, task_name, final_fallback_task_id_exists)
                    break

    def log_score(
        self,
        task_id: Union[str, int],
        score: float,
        error_reason: Optional[str] = None,
        all_scores: Optional[Dict[str, Any]] = None,
        scope: Optional[Dict[str, Any]] = None,
    ):
        if not isinstance(task_id, str):
            task_id = str(task_id)
        
        traj_file_path = os.path.join(self.log_file_dir, self.log_file_name)
        max_retries = 5
        retry_delay = 0.1
        
        log_data = None
        for attempt in range(max_retries):
            try:
                f = open(traj_file_path, "r+")
                try:
                    fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    f.seek(0)
                    log_data = json.load(f)
                    fcntl.flock(f.fileno(), fcntl.LOCK_UN)
                    f.close()
                    break
                except (IOError, OSError) as e:
                    f.close()
                    if attempt < max_retries - 1:
                        time.sleep(retry_delay)
                        continue
                    else:
                        with open(traj_file_path, "r") as f_read:
                            log_data = json.load(f_read)
                        break
            except (IOError, OSError) as e:
                if attempt < max_retries - 1:
                    time.sleep(retry_delay)
                    continue
                else:
                    with open(traj_file_path, "r") as f:
                        log_data = json.load(f)
                    break
        
        if log_data is None:
            raise ValueError(f"Failed to read log file: {traj_file_path}")
        
        if task_id not in log_data:
            # No traj entry yet (e.g., agent failed before the first step was logged).
            # Create a minimal placeholder so the score can still be recorded.
            print(f"WARNING: task_id {task_id} not found in log file; creating minimal entry to record score.")
            log_data[task_id] = {"task_goal": "", "traj": []}
        
        task_data = log_data[task_id]
        if not isinstance(task_data, dict):
            raise ValueError(f"task_id {task_id} data is not a dict in log file")
        if "traj" not in task_data:
            task_data["traj"] = []
        if len(task_data.get("traj", [])) == 0:
            # Empty traj is allowed — just issue a warning rather than raising.
            print(f"WARNING: task_id {task_id} has an empty traj; logging score={score} anyway.")
        
        log_data[task_id]["score"] = score
        if error_reason is not None:
            log_data[task_id]["validation_error_reason"] = error_reason
        if all_scores is not None:
            log_data[task_id]["all_scores"] = dict(all_scores)
        if scope:
            for key in ("scope_precision", "scope_recall", "scope_units"):
                if key in scope:
                    log_data[task_id][key] = scope[key]

        for attempt in range(max_retries):
            try:
                f = open(traj_file_path, "w")
                try:
                    fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    json.dump(log_data, f, ensure_ascii=False, indent=4)
                    f.flush()
                    fcntl.flock(f.fileno(), fcntl.LOCK_UN)
                    f.close()
                    break
                except (IOError, OSError) as e:
                    f.close()
                    if attempt < max_retries - 1:
                        time.sleep(retry_delay)
                        continue
                    else:
                        with open(traj_file_path, "w") as f_write:
                            json.dump(log_data, f_write, ensure_ascii=False, indent=4)
                        break
            except (IOError, OSError) as e:
                if attempt < max_retries - 1:
                    time.sleep(retry_delay)
                    continue
                else:
                    with open(traj_file_path, "w") as f:
                        json.dump(log_data, f, ensure_ascii=False, indent=4)
                    break
        
        if self.use_markdown:
            self._write_score_to_markdown(task_id, score, error_reason, all_scores, scope)

    def _write_score_to_markdown(
        self,
        task_id: str,
        score: float,
        error_reason: Optional[str] = None,
        all_scores: Optional[Dict[str, Any]] = None,
        scope: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Markdown"""
        md_file_path = os.path.join(self.log_file_dir, self.log_file_name_md)
        
        status = "✅ **SUCCESS**" if score >= 0.9 else ("⚠️ **PARTIAL SUCCESS**" if score >= 0.5 else "❌ **FAILED**")
        score_content = f"\n---\n\n### 📊 Final Score for Task {task_id}\n\n**Score**: {score:.2f}\n\n**Status**: {status}\n\n"
        if all_scores:
            score_content += "**All scores (LH modes)**:\n\n```json\n"
            score_content += json.dumps(all_scores, ensure_ascii=False, indent=2)
            score_content += "\n```\n\n"
        if scope:
            score_content += "**Scope**:\n\n```json\n"
            score_content += json.dumps(scope, ensure_ascii=False, indent=2)
            score_content += "\n```\n\n"
        if error_reason is not None and score < 0.9:
            score_content += f"#### ❌ Validation Error Details\n\n```\n{error_reason}\n```\n\n"
        score_content += f"**Logged at**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
        
        max_retries = 5
        retry_delay = 0.1
        for attempt in range(max_retries):
            try:
                f = open(md_file_path, "a", encoding="utf-8")
                try:
                    fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    f.write(score_content)
                    f.flush()
                    fcntl.flock(f.fileno(), fcntl.LOCK_UN)
                    f.close()
                    break
                except (IOError, OSError) as e:
                    f.close()
                    if attempt < max_retries - 1:
                        time.sleep(retry_delay)
                        continue
                    else:
                        with open(md_file_path, "a", encoding="utf-8") as f_write:
                            f_write.write(score_content)
                        break
            except (IOError, OSError) as e:
                if attempt < max_retries - 1:
                    time.sleep(retry_delay)
                    continue
                else:
                    with open(md_file_path, "a", encoding="utf-8") as f:
                        f.write(score_content)
                    break
