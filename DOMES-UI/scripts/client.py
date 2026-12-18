
import os
import json
import logging
from typing import Any, Optional, Tuple
from io import BytesIO
import base64

from android_world.env import json_action
import numpy as np
import pydantic
import requests
from PIL import Image

from agents.utils import (
    ENV_FAIL_WORD,
)

logger = logging.getLogger()
logger.setLevel(logging.INFO)

Params = dict[str, int | str]

# Top-level fields on GET /task/score, beside ``all_scores``.
SCOPE_SCORE_KEYS = ("scope_precision", "scope_recall", "scope_units")


def scope_fields_from_score_payload(data: Any) -> Optional[dict[str, Any]]:
  """Pull scope metrics off a ``/task/score`` body. Missing keys are omitted."""
  if not isinstance(data, dict):
    return None
  scope = {key: data[key] for key in SCOPE_SCORE_KEYS if key in data}
  return scope or None

class Response(pydantic.BaseModel):
  status: str
  message: str


class InitializeWithParamsResponse(pydantic.BaseModel):
  """Response from POST /task/initialize_with_params (rollout / LH_v1 templates)."""

  status: str
  message: str
  goal: str | None = None
  params: dict[str, Any] | None = None
  task_type: str | None = None
  task_idx: int | None = None

TASK_META_DATA_PATH = "./android_world/task_metadata.json"
DEFAULT_MAX_STEP = 15


class AndroidEnvClient:
  """Client for interacting with the Android environment server."""

  def __init__(self, url: str = "http://localhost:6000"):
    logger.info(
        "Setting up Android environment using Docker - Initial setup may take"
        " 5-10 minutes. Please wait..."
    )
    self.base_url = url

  def reset(self, go_home: bool) -> Response:
    """Resets the environment."""
    response = requests.post(
        f"{self.base_url}/reset", params={"go_home": go_home}
    )
    response.raise_for_status()
    return Response(**response.json())

  def get_screenshot(
      self, wait_to_stabilize: bool = False
  ) -> np.ndarray[Any, Any]:
    """Gets the current screenshot of the environment."""
    response = requests.get(
        f"{self.base_url}/screenshot",
        params={"wait_to_stabilize": wait_to_stabilize},
    )
    response.raise_for_status()
    image = response.json()
    image_base64 = image["pixels"]
    image_array = base64_to_np_array(image_base64)
    return image_array

  def execute_action(
      self,
      action: json_action.JSONAction,
      timeout: float | None = None,
  ) -> Response:
    """Executes an action in the environment."""
    print(f"Executing action: {action.json_str()}")
    response = requests.post(
        f"{self.base_url}/execute_action",
        json=json.loads(action.json_str()),
        timeout=timeout,
    )
    response.raise_for_status()
    return Response(**response.json())

  def get_suite_task_list(self, max_index: int) -> list[str]:
    """Gets the list of tasks in the suite."""
    response = requests.get(
        f"{self.base_url}/suite/task_list", params={"max_index": max_index}
    )
    response.raise_for_status()
    return response.json()["task_list"]

  def get_suite_task_length(self, task_type: str) -> int:
    """Gets the length of the suite of tasks."""
    response = requests.get(
        f"{self.base_url}/suite/task_length", params={"task_type": task_type}
    )
    response.raise_for_status()
    return response.json()["length"]

  def reinitialize_suite(
      self,
      n_task_combinations: int = 1,  # Default from initial server setup.
      seed: int = 42,  # Default from initial server setup.
      task_family: str = "android_world",  # Default from initial server setup.
  ) -> Response:
    """Reinitializes the suite of tasks."""
    response = requests.get(
        f"{self.base_url}/suite/reinitialize",
        params={
            "n_task_combinations": n_task_combinations,
            "seed": seed,
            "task_family": task_family,
        },
    )
    response.raise_for_status()
    return Response(**response.json())

  def initialize_task(self, task_type: str, task_idx: int) -> Response:
    """Initializes the task in the environment."""
    params: Params = {"task_type": task_type, "task_idx": task_idx}
    response = requests.post(f"{self.base_url}/task/initialize", params=params)
    response.raise_for_status()
    return Response(**response.json())

  def initialize_task_with_params(
      self,
      task_type: str,
      custom_params: dict[str, Any],
      task_idx: int = 0,
      task_family: str = "android_world",
      *,
      lh_root: str | None = None,
      variant_id: int | None = None,
  ) -> InitializeWithParamsResponse:
    """Initializes a task with explicit params (LH_v1 rollout templates, etc.).

    For LH batches pass ``lh_root`` (e.g. ``task_imitation/LH_v0``) and
    ``variant_id`` so the server grades against the same version that was seeded.
    """
    payload: dict[str, Any] = {
        "task_type": task_type,
        "custom_params": custom_params,
        "task_family": task_family,
        "task_idx": task_idx,
    }
    if lh_root:
      payload["lh_root"] = lh_root
    if variant_id is not None:
      payload["variant_id"] = int(variant_id)
    response = requests.post(
        f"{self.base_url}/task/initialize_with_params",
        json=payload,
        headers={"Content-Type": "application/json"},
    )
    if not response.ok:
      # Surface the FastAPI / Pydantic detail body — without this the
      # caller only sees "400 Client Error: Bad Request for url: ..."
      # and has no way to know *why* the server rejected the payload
      # (e.g. unknown custom_params field, malformed schema, missing
      # task type in the LH_v1 registry on the deployed image, etc.).
      body_preview = (response.text or "").strip()
      if len(body_preview) > 800:
        body_preview = body_preview[:800] + "...[truncated]"
      raise requests.HTTPError(
          f"{response.status_code} {response.reason} for url: {response.url} "
          f"| server_detail={body_preview!r} | "
          f"sent_keys={sorted(custom_params.keys()) if isinstance(custom_params, dict) else type(custom_params).__name__}",
          response=response,
      )
    return InitializeWithParamsResponse(**response.json())

  def tear_down_task(self, task_type: str, task_idx: int) -> Response:
    """Tears down the task in the environment."""
    params: Params = {"task_type": task_type, "task_idx": task_idx}
    response = requests.post(f"{self.base_url}/task/tear_down", params=params)
    response.raise_for_status()
    return Response(**response.json())

  def get_task_score(
      self, task_type: str, task_idx: int
  ) -> Tuple[float, Optional[str], Optional[dict[str, Any]], Optional[dict[str, Any]]]:
    """Gets the score of the current task.

    Returns:
      ``(primary_score, error_reason, all_scores, scope)``. ``all_scores`` is the
      LH triple (task_binary / app_binary / app_jaccard) when the env sends it.
      ``scope`` holds whichever of ``scope_precision``, ``scope_recall``, and
      ``scope_units`` were present at the top level of the response; otherwise None.
    """
    params: Params = {"task_type": task_type, "task_idx": task_idx}
    response = requests.get(f"{self.base_url}/task/score", params=params)
    response.raise_for_status()
    data = response.json()
    return (
        float(data["score"]),
        data.get("error_reason"),
        data.get("all_scores"),
        scope_fields_from_score_payload(data),
    )

  def get_task_goal(self, task_type: str, task_idx: int) -> str:
    """Gets the goal of the current task."""
    params: Params = {"task_type": task_type, "task_idx": task_idx}
    response = requests.get(f"{self.base_url}/task/goal", params=params)
    response.raise_for_status()
    return response.json()["goal"]

  def get_task_template(self, task_type: str, task_idx: int) -> str:
    """Gets the template of the current task."""
    params: Params = {"task_type": task_type, "task_idx": task_idx}
    response = requests.get(f"{self.base_url}/task/template", params=params)
    response.raise_for_status()
    return response.json()["template"]

  def close(self) -> None:
    """Closes the environment."""
    response = requests.post(f"{self.base_url}/close")
    response.raise_for_status()

  def health(self) -> bool:
    """Checks the health of the environment."""
    try:
      response = requests.get(f"{self.base_url}/health")
      response.raise_for_status()
    except Exception as e:  # pylint: disable=broad-exception-caught
      print(f"Environment is not healthy: {e}")
      return False
    return True

  def get_task_info(self, task_type: str, task_idx: int) -> dict[str, Any]:
    """Gets the information of the current task."""
    params: Params = {"task_type": task_type, "task_idx": task_idx}
    response = requests.get(f"{self.base_url}/task/info", params=params)
    response.raise_for_status()
    return response.json()

  def get_task_complexity(self, task_type: str, task_idx: int) -> float:
    """Gets the complexity of the current task."""
    params: Params = {"task_type": task_type, "task_idx": task_idx}
    response = requests.get(f"{self.base_url}/task/complexity", params=params)
    response.raise_for_status()
    return response.json()["complexity"]

def base64_to_np_array(base64_str):
    
    if ',' in base64_str:
        base64_str = base64_str.split(',')[-1]
    
    image_data = base64.b64decode(base64_str)
    image = Image.open(BytesIO(image_data))
    img_np = np.array(image)
    
    return img_np

def numpy_to_pil(array, format="PNG"):
    
    if array.dtype != np.uint8:
        array = array.astype(np.uint8)
    image = Image.fromarray(array)

    return image


def to_pil_image(data):
    """Convert screenshot payload to PIL Image (bytes, ndarray, or already PIL)."""
    if isinstance(data, Image.Image):
        return data
    if isinstance(data, np.ndarray):
        return numpy_to_pil(data)
    return Image.open(BytesIO(data))


def pil_to_bytes(image):
    img_byte_arr = BytesIO()
    image.save(img_byte_arr, format='PNG')
    image_data = img_byte_arr.getvalue()
    
    return image_data

def _traj_has_env_error(traj_file: str) -> bool:
  """True if any step in traj.json used error_env (failed run, should retry)."""
  try:
    with open(traj_file, "r", encoding="utf-8") as f:
      data = json.load(f)
  except (OSError, json.JSONDecodeError):
    return False
  for task_data in data.values():
    if not isinstance(task_data, dict):
      continue
    for step in task_data.get("traj", []):
      if (step.get("action") or {}).get("action_type") == ENV_FAIL_WORD:
        return True
  return False


def scan_finished_tasks(log_file_root: str):
  """Task dirs with a scored traj and no error_env (safe to skip on resume)."""
  if not os.path.exists(log_file_root):
    return []

  finished = []
  for name in os.listdir(log_file_root):
    task_dir = os.path.join(log_file_root, name)
    traj_file = os.path.join(task_dir, "traj.json")
    if not os.path.isdir(task_dir) or not os.path.isfile(traj_file):
      continue
    if _traj_has_env_error(traj_file):
      continue
    try:
      with open(traj_file, "r", encoding="utf-8") as f:
        data = json.load(f)
      if any(isinstance(v, dict) and "score" in v for v in data.values()):
        finished.append(name)
    except (OSError, json.JSONDecodeError):
      continue
  return finished

def get_task_metadata(metadata_path: str):
  with open(metadata_path, "r") as f:
    task_metadata = json.load(f)
  
  processed_task_metadata = {}
  for task_info in task_metadata:
    task_name = task_info["task_name"]
    processed_task_metadata[task_name] = task_info
  
  return processed_task_metadata
