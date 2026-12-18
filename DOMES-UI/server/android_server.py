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

"""FastAPI server for managing and interacting with an Android environment.

This server exposes endpoints to control an Android emulator, execute tasks,
and manage task execution on AndroidWorld tasks.

Long-horizon (LH_v1) on the standard server (``ROLLOUT_MODE`` unset / 0):

By default ``/task/initialize`` and ``/task/initialize_with_params`` can resolve
``aw_imit`` LH_v1 task classes by name. Initial ``create_suite`` is unchanged (LH
is not pre-instantiated in the default suite).

To disable LH registration: ``ANDROID_STANDARD_SERVER_DISABLE_LH_V1=1`` or
``ANDROID_STANDARD_SERVER_ENABLE_LH_V1=0``.
"""

import contextlib
import logging
import random
import typing
from typing import Any
import base64
from io import BytesIO
from PIL import Image
import numpy as np

from android_world import registry as aw_registry_module
from android_world import suite_utils
from android_world.env import env_launcher
from android_world.env import interface
from android_world.env import json_action
import fastapi
import pydantic
import uvicorn

from aw_imit.task_init_utils import strip_task_folder_variant_suffix
from server import standard_server_lh_v1

logger = logging.getLogger(__name__)


class StateResponse(pydantic.BaseModel):
  """Pydantic model for state responses, including pixels and UI elements."""

  pixels: list[int]
  ui_elements: list[Any]


class InitializeTaskWithParamsRequest(pydantic.BaseModel):
  """Request body for ``/task/initialize_with_params`` (optional LH_v1 hook)."""

  task_type: str
  custom_params: dict[str, Any]
  task_family: str = "android_world"
  task_idx: int | None = None
  variant_id: int = 1
  lh_root: str | None = None


@contextlib.asynccontextmanager
async def lifespan(fast_api_app: fastapi.FastAPI):
  """Manages the lifecycle of the Android environment and task suite."""
  fast_api_app.state.app_android_env = env_launcher.load_and_setup_env(
      console_port=5554,
      emulator_setup=True,
      freeze_datetime=True,
      adb_path="/opt/android/platform-tools/adb",
  )
  task_registry = aw_registry_module.TaskRegistry()
  aw_registry = task_registry.get_registry(task_registry.ANDROID_WORLD_FAMILY)
  initial_suite = suite_utils.create_suite(
      task_registry=aw_registry,
      n_task_combinations=2,
      seed=42,  # Optional: for reproducibility
  )

  fast_api_app.state.suite = initial_suite
  fast_api_app.state.task_registry = task_registry
  lh_registry = (
      standard_server_lh_v1.lh_v1_registry_dict()
      if standard_server_lh_v1.standard_server_lh_v1_enabled()
      else {}
  )
  fast_api_app.state.lh_v1_registry = lh_registry
  if lh_registry:
    logger.info(
        "Standard server LH_v1: %d long-horizon task types (suite unchanged).",
        len(lh_registry),
    )
  elif not standard_server_lh_v1.standard_server_lh_v1_enabled():
    logger.info("Standard server LH_v1: disabled via environment.")
  yield
  # Shutdown
  if fast_api_app.state.app_android_env is not None:
    fast_api_app.state.app_android_env.close()


app = fastapi.FastAPI(lifespan=lifespan)
suite_router = fastapi.APIRouter(prefix="/suite", tags=["suite"])
task_router = fastapi.APIRouter(prefix="/task", tags=["task"])


def get_app_android_env(request: fastapi.Request) -> interface.AsyncEnv:
  """Dependency to get the application's Android environment instance."""
  return request.app.state.app_android_env


def get_app_suite(request: fastapi.Request) -> suite_utils.Suite:
  """Dependency to get the application's task suite instance."""
  return request.app.state.suite


AndroidEnv = typing.Annotated[
    interface.AsyncEnv, fastapi.Depends(get_app_android_env)
]
AndroidSuite = typing.Annotated[
    suite_utils.Suite, fastapi.Depends(get_app_suite)
]


def _lookup_task_class(
    request: fastapi.Request, task_family: str, task_type: str
) -> type[Any] | None:
  task_registry = request.app.state.task_registry
  try:
    reg = task_registry.get_registry(task_family)
  except ValueError:
    return None
  lh = getattr(request.app.state, "lh_v1_registry", {})
  t = task_type.strip()
  candidates = [t]
  stripped = strip_task_folder_variant_suffix(t)
  if stripped != t:
    candidates.append(stripped)
  for c in candidates:
    if c in reg:
      return reg[c]
  for c in candidates:
    if c in lh:
      return lh[c]
  return None


def _standard_suite_storage_key(
    request: fastapi.Request,
    app_suite: suite_utils.Suite,
    task_family: str,
    task_type: str,
) -> str:
  """Resolve client ``task_type`` (e.g. ``Foo_1``) to ``app_suite`` key (class name ``Foo``)."""
  t = task_type.strip()
  if t in app_suite:
    return t
  tc = _lookup_task_class(request, task_family, t)
  if tc is not None:
    return tc.__name__
  return t


@app.post("/reset")
async def reset(go_home: bool, app_android_env: AndroidEnv):
  """Resets the Android environment, optionally returning to the home screen."""
  app_android_env.reset(go_home=go_home)
  return {
      "status": "success",
      "message": f"Environment reset with go_home={go_home}.",
  }


@app.get("/screenshot")
async def get_screenshot(wait_to_stabilize: bool, app_android_env: AndroidEnv):
    """Captures and returns the current screenshot of the Android environment as a base64 encoded string."""
    state = app_android_env.get_state(wait_to_stabilize=wait_to_stabilize)
    
    # Convert the numpy array to an image
    image = Image.fromarray(state.pixels)
    
    # Save the image in memory as bytes
    buffered = BytesIO()
    image.save(buffered, format="PNG")  
    
    # Encode the bytes to base64
    img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
    
    return {"pixels": img_str}


@app.post("/execute_action")
async def execute_action(
    action_dict: dict[str, typing.Any], app_android_env: AndroidEnv
):
  """Executes a given JSON-formatted action in the Android environment."""
  action = json_action.JSONAction(**action_dict)
  app_android_env.execute_action(action)
  return {"status": "success", "message": f"Action {action} executed."}


@suite_router.get("/task_list")
async def suite_task_list(max_index: int, app_suite: AndroidSuite):
  """Returns a list of task keys from the current suite, up to max_index."""
  if max_index > len(app_suite) or max_index < 0:
    return {"task_list": list(app_suite.keys())}
  return {"task_list": list(app_suite.keys())[:max_index]}


@suite_router.get("/task_length")
async def suite_task_length(
    request: fastapi.Request,
    task_type: str,
    app_suite: AndroidSuite,
    task_family: str = "android_world",
):
  """Returns the number of tasks for a given task type in the suite."""
  key = _standard_suite_storage_key(request, app_suite, task_family, task_type)
  return {"length": len(app_suite[key])}


@suite_router.get("/reinitialize")
def reinitialize_suite(
    request: fastapi.Request,
    n_task_combinations: int = 2,  # Default from initial lifespan setup
    seed: int = 42,  # Default from initial lifespan setup
    task_family: str = "android_world",
):
  """Re-initializes the task suite with new parameters."""
  task_registry = request.app.state.task_registry
  try:
    current_aw_registry = task_registry.get_registry(task_family)
  except ValueError as exc:
    raise fastapi.HTTPException(
        status_code=400, detail=f"Invalid task family: {task_family}"
    ) from exc
  new_suite = suite_utils.create_suite(
      task_registry=current_aw_registry,
      n_task_combinations=n_task_combinations,
      seed=seed,
  )
  request.app.state.suite = new_suite
  return {
      "status": "success",
      "message": (
          "Task suite re-initialized with"
          f" n_task_combinations={n_task_combinations}, seed={seed}."
      ),
  }


@task_router.post("/initialize")
async def initialize_task(
    request: fastapi.Request,
    task_type: str,
    task_idx: int,
    app_android_env: AndroidEnv,
    app_suite: AndroidSuite,
):
  """Initializes a specific task in the Android environment.

  Default behavior matches the historical server: the task must exist in the
  pre-built suite. When ``ANDROID_STANDARD_SERVER_ENABLE_LH_V1=1``, LH_v1 task
  types may be created on demand (same pattern as ``android_server_rollout``).
  """
  lh_registry = getattr(request.app.state, "lh_v1_registry", {})
  suite_key = _standard_suite_storage_key(
      request, app_suite, "android_world", task_type
  )

  in_suite = (
      suite_key in app_suite
      and task_idx < len(app_suite[suite_key])
      and app_suite[suite_key][task_idx] is not None
  )
  if in_suite:
    app_suite[suite_key][task_idx].initialize_task(app_android_env)
    return {
        "status": "success",
        "message": f"Task {suite_key} {task_idx} initialized.",
    }

  if not lh_registry or suite_key not in lh_registry:
    # Historical behavior: KeyError / IndexError if missing from suite.
    app_suite[suite_key][task_idx].initialize_task(app_android_env)
    return {
        "status": "success",
        "message": f"Task {suite_key} {task_idx} initialized.",
    }

  task_class = lh_registry[suite_key]
  custom_params: dict[str, Any] = {"seed": random.randint(0, 2**32 - 1)}
  task_class.set_device_time(app_android_env)
  task = task_class(custom_params)
  if suite_key not in app_suite:
    app_suite[suite_key] = []
  while len(app_suite[suite_key]) <= task_idx:
    app_suite[suite_key].append(None)
  existing_task = app_suite[suite_key][task_idx]
  if existing_task is not None and getattr(existing_task, "initialized", False):
    existing_task.tear_down(app_android_env)
  app_suite[suite_key][task_idx] = task

  task.initialize_task(app_android_env)
  return {
      "status": "success",
      "message": f"Task {suite_key} {task_idx} initialized.",
  }


@task_router.post("/initialize_with_params")
async def initialize_task_with_params(
    request: fastapi.Request,
    body: InitializeTaskWithParamsRequest,
    app_android_env: AndroidEnv,
    app_suite: AndroidSuite,
):
  """Creates and initializes a task with explicit params (LH_v1 templates, etc.)."""
  task_type = body.task_type
  custom_params = dict(body.custom_params)
  task_family = body.task_family
  task_idx = body.task_idx

  task_class = _lookup_task_class(request, task_family, task_type)
  if task_class is None:
    raise fastapi.HTTPException(
        status_code=400,
        detail=(
            f"Task type '{task_type}' not found for family {task_family!r} "
            "(not in suite registry or LH_v1 registry; check "
            "ANDROID_STANDARD_SERVER_DISABLE_LH_V1 / mounted code)."
        ),
    )

  from aw_imit.long_eval.validation.template_params import (
      is_lh_v1_task_class,
      prepare_lh_custom_params,
  )

  if is_lh_v1_task_class(task_class):
    try:
      custom_params = prepare_lh_custom_params(
          task_class.__name__,
          custom_params,
          lh_root=body.lh_root,
          variant_id=body.variant_id,
      )
    except (FileNotFoundError, ValueError) as exc:
      raise fastapi.HTTPException(
          status_code=500,
          detail=(
              f"LH template params unavailable for {task_class.__name__!r}: {exc}"
          ),
      ) from exc
  elif not custom_params:
    seed = random.randint(0, 2**32 - 1)
    random.seed(seed)
    if hasattr(task_class, "generate_random_params") and callable(
        getattr(task_class, "generate_random_params", None)
    ):
      try:
        custom_params = task_class.generate_random_params()
        custom_params["seed"] = seed
      except Exception:
        logger.warning("generate_random_params failed for %s", task_type)
        custom_params = {"seed": seed}
    else:
      custom_params = {"seed": seed}
  elif "seed" not in custom_params:
    custom_params["seed"] = random.randint(0, 2**32 - 1)

  try:
    task_class.set_device_time(app_android_env)
  except Exception as exc:
    raise fastapi.HTTPException(
        status_code=500,
        detail=f"Failed to set device time for task {task_type}: {exc}",
    ) from exc

  try:
    task = task_class(custom_params)
  except Exception as exc:
    raise fastapi.HTTPException(
        status_code=500,
        detail=f"Failed to create task instance {task_type}: {exc}",
    ) from exc

  suite_key = task_class.__name__
  if task_idx is not None:
    if suite_key not in app_suite:
      app_suite[suite_key] = []
    while len(app_suite[suite_key]) <= task_idx:
      app_suite[suite_key].append(None)
    existing_task = app_suite[suite_key][task_idx]
    if existing_task is not None and getattr(existing_task, "initialized", False):
      try:
        existing_task.tear_down(app_android_env)
      except Exception as exc:
        raise fastapi.HTTPException(
            status_code=500,
            detail=f"Failed to tear down existing task {suite_key}[{task_idx}]: {exc}",
        ) from exc
    app_suite[suite_key][task_idx] = task

  try:
    task.initialize_task(app_android_env)
  except Exception as exc:
    raise fastapi.HTTPException(
        status_code=500,
        detail=f"Failed to initialize task {suite_key}: {exc}",
    ) from exc

  return {
      "status": "success",
      "message": f"Task {suite_key} initialized with custom parameters.",
      "goal": task.goal,
      "params": custom_params,
      "task_type": suite_key,
      "task_idx": task_idx,
  }


@task_router.post("/tear_down")
async def tear_down_task(
    request: fastapi.Request,
    task_type: str,
    task_idx: int,
    app_android_env: AndroidEnv,
    app_suite: AndroidSuite,
):
  """Tears down a specific task in the Android environment."""
  key = _standard_suite_storage_key(
      request, app_suite, "android_world", task_type
  )
  app_suite[key][task_idx].tear_down(app_android_env)
  return {
      "status": "success",
      "message": f"Task {key} {task_idx} torn down.",
  }


@task_router.get("/score")
async def get_task_score(
    request: fastapi.Request,
    task_type: str,
    task_idx: int,
    app_android_env: AndroidEnv,
    app_suite: AndroidSuite,
):
  """Gets the success status (score) of a specific task."""
  key = _standard_suite_storage_key(
      request, app_suite, "android_world", task_type
  )
  task = app_suite[key][task_idx]
  score = task.is_successful(app_android_env)
  out: dict[str, object] = {"score": score}
  all_scores = getattr(task, "_lh_last_all_scores", None)
  if all_scores is not None:
    out["all_scores"] = all_scores
  error_reason = getattr(task, "validation_error_reason", None)
  if error_reason is not None:
    out["error_reason"] = error_reason
  return out


@task_router.get("/goal")
async def get_task_goal(
    request: fastapi.Request,
    task_type: str,
    task_idx: int,
    app_suite: AndroidSuite,
):
  """Gets the goal description of a specific task."""
  key = _standard_suite_storage_key(
      request, app_suite, "android_world", task_type
  )
  return {"goal": app_suite[key][task_idx].goal}


@task_router.get("/template")
async def get_task_template(
    request: fastapi.Request,
    task_type: str,
    task_idx: int,
    app_suite: AndroidSuite,
):
  """Gets the template or configuration details of a specific task."""
  key = _standard_suite_storage_key(
      request, app_suite, "android_world", task_type
  )
  return {"template": app_suite[key][task_idx].template}


@task_router.get("/complexity")
async def get_task_complexity(
    request: fastapi.Request,
    task_type: str,
    task_idx: int,
    app_suite: AndroidSuite,
):
  """Gets the complexity score of a specific task."""
  key = _standard_suite_storage_key(
      request, app_suite, "android_world", task_type
  )
  return {"complexity": app_suite[key][task_idx].complexity}


@task_router.get("/info")
async def get_task_info(
    request: fastapi.Request,
    task_type: str,
    task_idx: int,
    app_suite: AndroidSuite,
):
  """Gets comprehensive information about a specific task."""
  key = _standard_suite_storage_key(
      request, app_suite, "android_world", task_type
  )
  task = app_suite[key][task_idx]
  return {
      "goal": task.goal,
      "template": task.template,
      "complexity": task.complexity,
      "app_names": task.app_names,
      "schema": task.schema
  }


@app.post("/close")
async def close(app_android_env: AndroidEnv):
  """Closes the Android environment."""
  app_android_env.close()
  return {"status": "success"}


@app.get("/health")
async def health(app_android_env: AndroidEnv):
  """Checks the health of the Android environment server."""
  if isinstance(app_android_env, interface.AsyncEnv):
    return {"status": "success"}
  raise fastapi.HTTPException(
      status_code=500, detail="Environment not initialized"
  )


app.include_router(suite_router)
app.include_router(task_router)

if __name__ == "__main__":
  uvicorn.run(app, host="0.0.0.0", port=5000)
