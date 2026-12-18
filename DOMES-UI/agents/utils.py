import base64
import math
from PIL import Image
from io import BytesIO

FINISH_WORD = "finished"
WAIT_WORD = "wait"
ENV_FAIL_WORD = "error_env"
ANSWER_WORD = "answer"

# ── Keyevent / system button name → AW action mapping ──────────────────────────
# Maps a free-form key/button name (as emitted by various agent prompts) to
# either an AW native action_type, or a generic key_event with a KEYCODE_*.

_KEY_TEXT_TO_AW_ACTION = {
    "back": "navigate_back",
    "navigate_back": "navigate_back",
    "press_back": "navigate_back",
    "go_back": "navigate_back",
    "home": "navigate_home",
    "navigate_home": "navigate_home",
    "press_home": "navigate_home",
    "go_home": "navigate_home",
    "enter": "keyboard_enter",
    "keyboard_enter": "keyboard_enter",
    "press_enter": "keyboard_enter",
    "return": "keyboard_enter",
}

_KEY_TEXT_TO_KEYCODE = {
    # Recent apps switcher
    "menu": "KEYCODE_MENU",
    "recent": "KEYCODE_APP_SWITCH",
    "recents": "KEYCODE_APP_SWITCH",
    "recent_app": "KEYCODE_APP_SWITCH",
    "recent_apps": "KEYCODE_APP_SWITCH",
    "press_recent": "KEYCODE_APP_SWITCH",
    "app_switch": "KEYCODE_APP_SWITCH",
    "appswitch": "KEYCODE_APP_SWITCH",
    "switch": "KEYCODE_APP_SWITCH",
    # Hardware buttons
    "volume_up": "KEYCODE_VOLUME_UP",
    "volume_down": "KEYCODE_VOLUME_DOWN",
    "volume_mute": "KEYCODE_VOLUME_MUTE",
    "mute": "KEYCODE_VOLUME_MUTE",
    "power": "KEYCODE_POWER",
    "camera": "KEYCODE_CAMERA",
    "search": "KEYCODE_SEARCH",
    # Editing keys
    "clear": "KEYCODE_CLEAR",
    "delete": "KEYCODE_DEL",
    "del": "KEYCODE_DEL",
    "backspace": "KEYCODE_DEL",
    "tab": "KEYCODE_TAB",
    "space": "KEYCODE_SPACE",
    "page_up": "KEYCODE_PAGE_UP",
    "page_down": "KEYCODE_PAGE_DOWN",
    # Media keys
    "play": "KEYCODE_MEDIA_PLAY_PAUSE",
    "pause": "KEYCODE_MEDIA_PLAY_PAUSE",
    "play_pause": "KEYCODE_MEDIA_PLAY_PAUSE",
    "next": "KEYCODE_MEDIA_NEXT",
    "previous": "KEYCODE_MEDIA_PREVIOUS",
    "stop": "KEYCODE_MEDIA_STOP",
}


def map_key_event_to_action(text: str | None) -> dict:
    """Convert a 'key' / system-button text into an AW action dict.

    Returned dict is ready to be passed straight into JSONAction(**dict).

    Resolution order:
      1. AW native action (navigate_back / navigate_home / keyboard_enter)
      2. KEYCODE_* via the generic key_event handler in actuation.py
      3. Anything starting with 'KEYCODE_' is passed through verbatim
      4. Otherwise fall back to {action_type: 'wait'} so a malformed/unknown
         key never blows up the episode.
    """
    if not text:
        return {"action_type": "wait"}
    key = str(text).strip().lower()
    if key in _KEY_TEXT_TO_AW_ACTION:
        return {"action_type": _KEY_TEXT_TO_AW_ACTION[key]}
    if key in _KEY_TEXT_TO_KEYCODE:
        return {"action_type": "key_event", "keycode": _KEY_TEXT_TO_KEYCODE[key]}
    upper = str(text).strip().upper()
    if upper.startswith("KEYCODE_"):
        return {"action_type": "key_event", "keycode": upper}
    print(f"[map_key_event_to_action] unknown key text {text!r}, falling back to wait")
    return {"action_type": "wait"}


# ── goal_status normalization ──────────────────────────────────────────────────
# Different prompts use different vocabularies for terminate(status=...).
# AW's runner only treats goal_status == "complete" as a clean termination,
# everything else becomes "infeasible".

_GOAL_STATUS_NORMALIZE = {
    "success": "complete",
    "succeeded": "complete",
    "complete": "complete",
    "completed": "complete",
    "done": "complete",
    "finished": "complete",
    "ok": "complete",
    "true": "complete",
    "failure": "infeasible",
    "fail": "infeasible",
    "failed": "infeasible",
    "error": "infeasible",
    "infeasible": "infeasible",
    "abort": "infeasible",
    "cancelled": "infeasible",
    "false": "infeasible",
}


def normalize_goal_status(status: str | None, default: str = "complete") -> str:
    """Normalize a free-form status string to AW's 'complete' / 'infeasible'."""
    if status is None:
        return default
    return _GOAL_STATUS_NORMALIZE.get(str(status).strip().lower(), default)

IMAGE_FACTOR = 28
MIN_PIXELS = 100 * 28 * 28
MAX_PIXELS = 16384 * 28 * 28
MAX_RATIO = 200

def safe_pil_to_bytes(image):
    if isinstance(image, Image.Image):
        img_byte_arr = BytesIO()
        image.save(img_byte_arr, format='PNG')
        image_bytes = img_byte_arr.getvalue()
    elif isinstance(image, bytes):
        # Fallback: if already bytes, use directly
        image_bytes = image
    else:
        raise TypeError(f"Expected PIL Image or bytes, got {type(image)}")
    return image_bytes

def pil_to_base64(image):
    buffer = BytesIO()
    image.save(buffer, format="PNG") 
    return base64.b64encode(buffer.getvalue()).decode("utf-8")

def direction_from_vector(dx: int | float, dy: int | float) -> str:
    """Return swipe/scroll direction from a displacement vector (dx, dy).

    Uses finger-movement convention:
      dy < 0  → finger moved up   → "up"
      dy > 0  → finger moved down → "down"
      dx < 0  → finger moved left → "left"
      dx > 0  → finger moved right→ "right"
    """
    if abs(dy) >= abs(dx):
        return "up" if dy < 0 else "down"
    return "left" if dx < 0 else "right"


def judge_scroll_direction(start_x, start_y, end_x, end_y):
    return direction_from_vector(end_x - start_x, end_y - start_y)


def judge_swipe_direction(start_x, start_y, end_x, end_y):
    return direction_from_vector(end_x - start_x, end_y - start_y)


def reveal_direction_from_vector(dx: int | float, dy: int | float) -> str:
    """Return android_world `scroll` direction (REVEAL convention) from a finger-movement vector.

    AW `scroll` direction = direction of content the user wants to reveal,
    which is the OPPOSITE of finger movement. So we just invert finger direction.
    """
    finger = direction_from_vector(dx, dy)
    return {"up": "down", "down": "up", "left": "right", "right": "left"}[finger]


def reverse_direction(direction: str) -> str:
    """Invert a 4-way direction string. Useful for finger <-> reveal conversion."""
    return {"up": "down", "down": "up", "left": "right", "right": "left"}.get(
        (direction or "").lower(), direction
    )


def two_point_to_drag_and_drop_dict(
    start_x: float, start_y: float,
    end_x: float, end_y: float,
    image_width: int | None = None,
    image_height: int | None = None,
) -> dict:
    """Build an android_world `drag_and_drop` action dict from two endpoints.

    Coordinates can be absolute pixels (image_width/image_height omitted) OR
    normalized [0,1] (image_width/image_height provided -> scale to pixels).

    Returns a dict ready for ``json_action.JSONAction(**dict)``:
        {"action_type": "drag_and_drop",
         "touch_xy": (sx, sy),
         "lift_xy": (ex, ey)}

    Use this whenever the agent has both endpoints — it preserves exact
    coordinates and avoids any direction-polarity mistakes.
    """
    if image_width is not None and image_height is not None:
        sx = int(round(float(start_x) * image_width))
        sy = int(round(float(start_y) * image_height))
        ex = int(round(float(end_x) * image_width))
        ey = int(round(float(end_y) * image_height))
    else:
        sx, sy = int(round(start_x)), int(round(start_y))
        ex, ey = int(round(end_x)), int(round(end_y))
    return {
        "action_type": "drag_and_drop",
        "touch_xy": (sx, sy),
        "lift_xy": (ex, ey),
    }

def round_by_factor(number: int, factor: int) -> int:
    """Returns the closest integer to 'number' that is divisible by 'factor'."""
    return round(number / factor) * factor


def ceil_by_factor(number: int, factor: int) -> int:
    """Returns the smallest integer greater than or equal to 'number' that is divisible by 'factor'."""
    return math.ceil(number / factor) * factor


def floor_by_factor(number: int, factor: int) -> int:
    """Returns the largest integer less than or equal to 'number' that is divisible by 'factor'."""
    return math.floor(number / factor) * factor

def linear_resize(
    height: int, width: int, factor: int = IMAGE_FACTOR, min_pixels: int = MIN_PIXELS, max_pixels: int = MAX_PIXELS
) -> tuple[int, int]:
    if width * height > max_pixels:
        """Scale the image into [min_pixels, max_pixels] while preserving aspect ratio."""
        resize_factor = math.sqrt(max_pixels / (width * height))
        width, height = int(width * resize_factor), int(height * resize_factor)
    if width * height < min_pixels:
        resize_factor = math.sqrt(min_pixels / (width * height))
        width, height = math.ceil(width * resize_factor), math.ceil(height * resize_factor)

    return height, width   

def smart_resize(
    height: int, width: int, factor: int = IMAGE_FACTOR, min_pixels: int = MIN_PIXELS, max_pixels: int = MAX_PIXELS
) -> tuple[int, int]:
    """
    Rescales the image so that the following conditions are met:

    1. Both dimensions (height and width) are divisible by 'factor'.

    2. The total number of pixels is within the range ['min_pixels', 'max_pixels'].

    3. The aspect ratio of the image is maintained as closely as possible.
    """
    if max(height, width) / min(height, width) > MAX_RATIO:
        raise ValueError(
            f"absolute aspect ratio must be smaller than {MAX_RATIO}, got {max(height, width) / min(height, width)}"
        )
    h_bar = max(factor, round_by_factor(height, factor))
    w_bar = max(factor, round_by_factor(width, factor))
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = floor_by_factor(height / beta, factor)
        w_bar = floor_by_factor(width / beta, factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = ceil_by_factor(height * beta, factor)
        w_bar = ceil_by_factor(width * beta, factor)
    return h_bar, w_bar


if __name__ == "__main__":
    h, w = smart_resize(1080, 2400)
    print(h, w)