# Copyright 2025 The android_world Authors.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Utilies for actuation."""

import copy
import logging
import time
from typing import Any
from android_env import env_interface
from aw_imit.aw_task_imit.env import adb_utils
from aw_imit.aw_task_imit.env import android_world_controller
from aw_imit.aw_task_imit.env import json_action
from android_world.env import representation_utils

# ---------- helpers ----------
def _clamp(v: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, v))

def _get_region_from_index(screen_elements, idx, screen_width, screen_height):
    """Return (x_min,y_min,x_max,y_max) in pixel coords, clamped to screen."""
    elem = screen_elements[idx]
    if getattr(elem, "bbox_pixels", None) is None:
        raise ValueError("Bbox is not present on element.")
    x_min = _clamp(int(elem.bbox_pixels.x_min), 0, screen_width - 1)
    y_min = _clamp(int(elem.bbox_pixels.y_min), 0, screen_height - 1)
    x_max = _clamp(int(elem.bbox_pixels.x_max), 1, screen_width)
    y_max = _clamp(int(elem.bbox_pixels.y_max), 1, screen_height)
    
    if x_max <= x_min:
        x_max = min(screen_width, x_min + 1)
    if y_max <= y_min:
        y_max = min(screen_height, y_min + 1)
    return x_min, y_min, x_max, y_max

def _compute_end_by_reveal_direction(
    start_x: int, start_y: int,
    x_min: int, y_min: int, x_max: int, y_max: int,
    direction: str,
    dx: int, dy: int
):
    """
    direction is REVEAL direction:
      down  -> reveal below   -> finger moves UP    (end_y = y_min)
      up    -> reveal above   -> finger moves DOWN  (end_y = y_max)
      right -> reveal right   -> finger moves LEFT  (end_x = x_min)
      left  -> reveal left    -> finger moves RIGHT (end_x = x_max)
    dx/dy controls the travel distance, but we clamp within region bounds.
    """
    direction = (direction or "").lower()
    if direction not in ("left", "right", "up", "down"):
        raise ValueError(f"Invalid direction: {direction}")

    end_x, end_y = start_x, start_y

    if direction == "down":
        # center -> top edge (finger up)
        end_y = start_y - dy
    elif direction == "up":
        # center -> bottom edge (finger down)
        end_y = start_y + dy
    elif direction == "right":
        # center -> left edge (finger left)
        end_x = start_x - dx
    elif direction == "left":
        # center -> right edge (finger right)
        end_x = start_x + dx

    # clamp end inside region box
    end_x = _clamp(int(end_x), x_min, x_max)
    end_y = _clamp(int(end_y), y_min, y_max)
    return end_x, end_y

def execute_adb_action(
    action: json_action.JSONAction,
    screen_elements: list[Any],  # list[UIElement]
    screen_size: tuple[int, int],
    env: env_interface.AndroidEnvInterface,
) -> None:
  """Execute an action based on a JSONAction object.

  Args:
      action: JSONAction object containing the action to be executed.
      screen_elements: List of UI elements on the screen.
      screen_size: The (width, height) of the screen.
      env: The environment to execute the action in.
  """
  if action.action_type in ['click', 'double_tap', 'long_press']:
    idx = action.index
    x = action.x
    y = action.y
    if idx is not None:
      if idx < 0 or idx >= len(screen_elements):
        raise ValueError(
            f'Invalid element index: {idx}, must be between 0 and'
            f' {len(screen_elements)-1}.'
        )
      element = screen_elements[idx]
      if element.bbox_pixels is None:
        raise ValueError('Bbox is not present on element.')
      x, y = element.bbox_pixels.center
      x, y = int(x), int(y)
      if action.action_type == 'click':
        adb_utils.tap_screen(x, y, env)
      elif action.action_type == 'double_tap':
        adb_utils.double_tap(x, y, env)
      else:
        adb_utils.long_press(x, y, env)
    elif x is not None and y is not None:
      x, y = int(x), int(y)
      if action.action_type == 'click':
        adb_utils.tap_screen(x, y, env)
      elif action.action_type == 'double_tap':
        adb_utils.double_tap(x, y, env)
      else:
        adb_utils.long_press(x, y, env)
    else:
      raise ValueError(f'Invalid click action: {action}')

  elif action.action_type == 'input_text':
    text = action.text
    if text:
      if action.index is not None or (
          action.x is not None and action.y is not None
      ):
        # First focus on enter text UI element.
        click_action = copy.deepcopy(action)
        click_action.action_type = 'click'
        execute_adb_action(click_action, screen_elements, screen_size, env)
        time.sleep(1.0)

      if action.clear_text:
        # Select all existing text and delete it.
        adb_utils.issue_generic_request(
            [
                'shell',
                'input',
                'keycombination',
                '113',
                '29',
                '&&',
                'input',
                'keyevent',
                '67',
            ],
            env,
        )
        time.sleep(1.0)

      adb_utils.type_text(text, env, timeout_sec=10)
      adb_utils.press_enter_button(env)
    else:
      logging.warning(
          'Input_text action indicated, but no text provided. No '
          'action will be executed.'
      )

  elif action.action_type == 'keyboard_enter':
    adb_utils.press_enter_button(env)

  elif action.action_type == 'navigate_home':
    adb_utils.press_home_button(env)

  elif action.action_type == 'navigate_back':
    adb_utils.press_back_button(env)

  elif action.action_type == 'press_keyboard':
    adb_utils.press_keyboard_generic(action.keycode, env)
  elif action.action_type == 'drag_and_drop':
    # Every agent that talks to AW (gui_owl, UI-Venus, mai_ui_1, gelab,
    # seed_agent, qwen25vl, str_agent4mw, ...) emits `drag_and_drop` to
    # express a TWO-POINT SWIPE (open app drawer, scroll a list, page-flip,
    # etc.) — they pick this action_type only because it is the single AW
    # action that preserves both endpoints exactly.
    
    # The previous implementation used `input draganddrop` with a 4000 ms
    # duration. That command first synthesises a long-press (system waits
    # for LONG_PRESS_TIMEOUT before the move), which puts Android into
    # drag-and-drop mode and PREVENTS fling/scroll detection. Net effect
    # observed in real runs: the screen never changes, the agent loops
    # "swipe up to open app drawer" indefinitely, and the whole episode
    # eventually times out.
    
    # Real fling/scroll requires `input swipe` (a continuous touch motion
    # without an initial long-press). Use it here. Tasks that genuinely
    # need long-press-then-drag (e.g. reordering home-screen icons) should
    # emit a `LONG_PRESS` first and then a regular drag — they are very
    # rare in this codebase and never used the 4 s draganddrop path
    # successfully anyway.
    if action.touch_xy is not None and action.lift_xy is not None:
      command = adb_utils.generate_swipe_command(
          int(action.touch_xy[0]),
          int(action.touch_xy[1]),
          int(action.lift_xy[0]),
          int(action.lift_xy[1]),
          600,
      )
      adb_utils.issue_generic_request(command, env)
    else:
      logging.warning(
          'Drag and drop action indicated, but no coordinates provided. No '
          'action will be executed.'
      )
  # elif action.action_type == 'scroll':

  #   screen_width, screen_height = screen_size
  #   if action.index:
  #     x_min, y_min, x_max, y_max = (
  #         max(screen_elements[action.index].bbox_pixels.x_min, 0),
  #         max(screen_elements[action.index].bbox_pixels.y_min, 0),
  #         min(screen_elements[action.index].bbox_pixels.x_max, screen_width),
  #         min(screen_elements[action.index].bbox_pixels.y_max, screen_height),
  #     )
  #   else:
  #     x_min, y_min, x_max, y_max = (0, 0, screen_width, screen_height)

  #   start_x, start_y = (x_min + x_max) // 2, (y_min + y_max) // 2
  #   direction = action.direction
  #   if direction == 'down':
  #     end_x, end_y = (x_min + x_max) // 2, y_min
  #   elif direction == 'up':
  #     end_x, end_y = (x_min + x_max) // 2, y_max
  #   elif direction == 'right':
  #     end_x, end_y = x_min, (y_min + y_max) // 2
  #   elif direction == 'left':
  #     end_x, end_y = x_max, (y_min + y_max) // 2
  #   else:
  #     print('Invalid direction')
  #     return
  #   command = adb_utils.generate_swipe_command(
  #       int(start_x), int(start_y), int(end_x), int(end_y)
  #   )
  #   adb_utils.issue_generic_request(command, env)

  elif action.action_type == 'scroll':
    screen_width, screen_height = screen_size

    if action.index is not None:
      
      if not (0 <= action.index < len(screen_elements)):
        raise ValueError(f"Invalid index: {action.index}")
      x_min, y_min, x_max, y_max = _get_region_from_index(
          screen_elements, action.index, screen_width, screen_height
      )
      
      scroll_ratio = float(getattr(action, "scroll_ratio", 0.25) or 0.25)
      scroll_ratio = max(0.05, min(0.95, scroll_ratio))
      region_w = max(1, x_max - x_min)
      region_h = max(1, y_max - y_min)
      dx = int(region_w * scroll_ratio)
      dy = int(region_h * scroll_ratio)
      
      start_x = (x_min + x_max) // 2
      start_y = (y_min + y_max) // 2
      end_x, end_y = _compute_end_by_reveal_direction(
          start_x, start_y, x_min, y_min, x_max, y_max,
          action.direction, dx, dy
      )
    else:
      
      direction = (action.direction or "").lower()
      
      
      margin_ratio = 0.3  
      swipe_ratio = 0.7   
      
      if direction == "down":
        
        start_x = screen_width // 2
        start_y = int(screen_height * 2 / 3)
        end_x = screen_width // 2
        end_y = int(screen_height * 1 / 3)
      elif direction == "up":
        
        start_x = screen_width // 2
        start_y = int(screen_height * 1 / 3)
        end_x = screen_width // 2
        end_y = int(screen_height * 2 / 3)
      elif direction == "right":
        
        start_x = int((margin_ratio + swipe_ratio) * screen_width)
        start_y = screen_height // 2
        end_x = int(margin_ratio * screen_width)
        end_y = screen_height // 2
      elif direction == "left":
        
        start_x = int(margin_ratio * screen_width)
        start_y = screen_height // 2
        end_x = int((margin_ratio + swipe_ratio) * screen_width)
        end_y = screen_height // 2
      else:
        
        x_min, y_min, x_max, y_max = 0, 0, screen_width - 1, screen_height - 1
        swipe_ratio = float(getattr(action, "scroll_ratio", 0.60) or 0.60)
        swipe_ratio = max(0.05, min(0.95, swipe_ratio))
        start_x = (x_min + x_max) // 2
        start_y = (y_min + y_max) // 2
        dx = int(screen_width * swipe_ratio)
        dy = int(screen_height * swipe_ratio)
        end_x, end_y = _compute_end_by_reveal_direction(
            start_x, start_y, x_min, y_min, x_max, y_max,
            action.direction, dx, dy
        )

    duration_ms = int(getattr(action, "duration_ms", 500) or 500)
    command = adb_utils.generate_swipe_command(
        int(start_x), int(start_y), int(end_x), int(end_y), duration_ms=duration_ms
    )
    adb_utils.issue_generic_request(command, env)


  elif action.action_type == 'drag':
    screen_width, screen_height = screen_size
    if not screen_width or not screen_height:
      raise ValueError('drag requires valid screen size (width, height)')
    
    
    if action.x is not None and action.y is not None:
      start_x, start_y = int(action.x), int(action.y)
    elif action.index is not None and 0 <= action.index < len(screen_elements):
      element = screen_elements[action.index]
      if element.bbox_pixels is None:
        raise ValueError('Bbox is not present on element.')
      
      cx, cy = element.bbox_pixels.center
      start_x, start_y = int(cx), int(cy)
    else:
      start_x, start_y = screen_width // 2, screen_height // 2
 
    start_x = max(0, min(screen_width, start_x))
    start_y = max(0, min(screen_height, start_y))
    
    direction = (action.direction or "").lower()
    if direction not in ('left', 'right', 'up', 'down'):
      raise ValueError(f'Invalid direction: {direction}')
    
    
    # margin_x = max(10, int(0.05 * screen_width))
    # margin_y = max(10, int(0.05 * screen_height))
    margin_x = 0
    margin_y = 0
    if direction == 'left':
      end_x, end_y = screen_width -1 - margin_x, start_y
    elif direction == 'right':
      end_x, end_y = margin_x, start_y
    elif direction == 'up':
      end_x, end_y = start_x, screen_height -1 - margin_y
    elif direction == 'down':
      end_x, end_y = start_x, margin_y
    else:
      raise ValueError(f'Invalid direction: {direction}')
    
    hold_ms = int(getattr(action, 'hold_ms', 200) or 200)   
    move_ms = int(getattr(action, 'move_ms', 400) or 400)
    if hold_ms > 0:
      hold_cmd = adb_utils.generate_hold_command(
          start_x, start_y, hold_ms
      )
      adb_utils.issue_generic_request(hold_cmd, env)
    drag_cmd = adb_utils.generate_swipe_command(
      int(start_x), int(start_y), int(end_x), int(end_y), move_ms
    )
    adb_utils.issue_generic_request(drag_cmd, env)

  elif action.action_type == 'swipe':  # Inverse of scroll.
    screen_width, screen_height = screen_size
    mid_x, mid_y = 0.5 * screen_width, 0.5 * screen_height
    direction = action.direction
    if direction == 'down':
      start_x, start_y = mid_x, 0
      end_x, end_y = mid_x, screen_height
    elif direction == 'up':
      start_x, start_y = mid_x, screen_height
      end_x, end_y = mid_x, 0
    elif direction == 'left':
      start_x, start_y = 0, mid_y
      end_x, end_y = screen_width, mid_y
    elif direction == 'right':
      start_x, start_y = screen_width, mid_y
      end_x, end_y = 0, mid_y
    else:
      print('Invalid direction')
      return
    command = adb_utils.generate_swipe_command(
        int(start_x), int(start_y), int(end_x), int(end_y), 500
    )
    adb_utils.issue_generic_request(command, env)

  elif action.action_type == 'open_app':
    app_name = action.app_name
    if app_name:
      adb_utils.launch_app(app_name, env)
    else:
      raise ValueError('No app name provided')

  elif action.action_type == 'wait':
    time.sleep(1.0)

  elif action.action_type == 'launch_adb_activity':
    if action.activity_nickname == 'app_drawer':
      adb_utils.press_home_button(env)
      time.sleep(1.0)
      start_x, start_y = int(screen_size[0] / 2), int(screen_size[1] * 0.9)
      end_x = start_x
      end_y = int(0.3 * screen_size[1])
      request = adb_utils.generate_swipe_command(start_x, start_y, end_x, end_y)
      adb_utils.issue_generic_request(request, env)
    elif action.activity_nickname == 'quick_settings':
      start_x, start_y = int(screen_size[0] / 2), 30
      end_x = start_x
      end_y = int(0.3 * screen_size[1])
      request = adb_utils.generate_swipe_command(
          start_x, start_y, end_x, end_y, duration_ms=10
      )
      adb_utils.issue_generic_request(request, env)
  elif action.action_type == 'change_orientation':
    adb_utils.change_orientation(action.orientation, env)
  elif action.action_type == json_action.UNKNOWN:
    print('Unknown action type; no action will be executed. Try again...')
  else:
    print('Invalid action type')


def find_and_click_element(
    element_text: str,
    env: android_world_controller.AndroidWorldController,
    case_sensitive: bool = False,
):
  """Identifies element with element_text and clicks it.

  Args:
    element_text: Text of the UI element to click on.
    env: The Android env instance.
    case_sensitive: Whether to use case sensitivity when determining which UI
      element to tap.
  """
  # Find text.
  action = _wait_and_find_click_element(element_text, env, case_sensitive)

  ui_elements = env.get_ui_elements()
  screen_size = (0, 0)  # Unused, but required.
  execute_adb_action(action, ui_elements, screen_size, env)


def _wait_and_find_click_element(
    target_text: str,
    env: android_world_controller.AndroidWorldController,
    case_sensitive: bool,
    dist_threshold: int = 1,  # Allow one character difference.
) -> json_action.JSONAction:
  """Wait for the screen to update until "element_text" appears."""
  ui_elements = env.get_ui_elements()
  element, distance = _find_target_element(
      ui_elements, target_text, case_sensitive
  )
  start = time.time()
  current = time.time()
  while current - start < 10:
    if distance <= dist_threshold:
      return json_action.JSONAction(action_type='click', index=element)
    ui_elements = env.get_ui_elements()
    element, distance = _find_target_element(
        ui_elements, target_text, case_sensitive
    )
    current = time.time()
  raise ValueError(f'Target text "{target_text}" not found.')


def _find_target_element(
    ui_elements: list[representation_utils.UIElement],
    target_text: str,
    case_sensitive: bool,
) -> tuple[int, int]:
  """Determine the UI element with the closest match to target_text, by looking at the `text` and `content_description` of each UI element."""
  best_match_index = -1
  lowest_distance = int(1e9)

  for i, element in enumerate(ui_elements):
    for attr in [element.text, element.content_description]:
      if attr is not None:
        if case_sensitive:
          distance = _levenshtein_distance(target_text, attr)
        else:
          distance = _levenshtein_distance(target_text.lower(), attr.lower())
        if distance < lowest_distance:
          lowest_distance = distance
          best_match_index = i

  return (best_match_index, lowest_distance)


def _levenshtein_distance(s1: str, s2: str) -> int:
  """Compute the Levenshtein distance between two strings."""
  if len(s1) < len(s2):
    s1, s2 = s2, s1

  if not s2:
    return len(s1)

  previous_row = range(len(s2) + 1)
  for i, c1 in enumerate(s1):
    current_row = [i + 1]
    for j, c2 in enumerate(s2):
      insertions = previous_row[j + 1] + 1
      deletions = current_row[j] + 1
      substitutions = previous_row[j] + (c1 != c2)
      current_row.append(min(insertions, deletions, substitutions))
    previous_row = current_row

  return previous_row[-1]
