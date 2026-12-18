"""Single-device DataScope environment. Run one process per private emulator."""

import base64
import os
import time
from threading import Lock
from typing import Literal

from fastapi import FastAPI, HTTPException

from datascope.templates import DEFAULT_VERSION, VERSIONS, parameters
from server import scoring
from server.device import Device
from server.tasks import TASK_CLASSES

REGISTRY = {cls.__name__: cls for cls in TASK_CLASSES}


def create_app(device=None):
    if device is None:
        device = Device(os.getenv("DATASCOPE_SERIAL", ""), os.getenv("DATASCOPE_SNAPSHOT", ""))
    app = FastAPI(title="DataScope Online Benchmark")
    lock = Lock()
    active = None

    def current(task_type, task_idx):
        if task_idx != 0 or active is None or type(active).__name__ != task_type:
            raise HTTPException(409, "No active episode for this task")
        return active

    @app.get("/health")
    def health():
        with lock:
            device.check()
            return {"status": "success"}

    @app.post("/reset")
    def reset(go_home: bool = True):
        nonlocal active
        with lock:
            active = None
            app.state.ready = False
            device.restore()
            app.state.ready = True
            return {"status": "success"}

    @app.post("/task/initialize")
    def initialize(
        task_type: str,
        task_idx: int = 0,
        dc_root: str = DEFAULT_VERSION,
        variant_id: int = 1,
        goal_language: Literal["en", "zh"] = "en",
    ):
        nonlocal active
        version = dc_root.removeprefix("task_imitation/")
        if task_type not in REGISTRY or version not in VERSIONS or task_idx != 0 or variant_id != 1:
            raise HTTPException(422, "Unknown task, version or instance")
        with lock:
            if active is not None:
                raise HTTPException(409, "Finish the current episode first")
            if not app.state.ready:
                raise HTTPException(409, "Reset the environment first")
            app.state.ready = False
            task = REGISTRY[task_type](parameters(task_type, version, goal_language))
            try:
                task.initialize_task(device)
                device.execute_action({"action_type": "navigate_home"})
            except Exception:
                device.restore()
                raise
            active = task
            return {"status": "success", "version": version, "goal": task.goal}

    @app.get("/task/goal")
    def get_goal(task_type: str, task_idx: int = 0):
        with lock:
            return {"goal": current(task_type, task_idx).goal}

    @app.get("/task/complexity")
    def complexity(task_type: str, task_idx: int = 0):
        with lock:
            return {"complexity": current(task_type, task_idx).complexity}

    @app.get("/screenshot")
    def screenshot(wait_to_stabilize: bool = True):
        with lock:
            if active is None:
                raise HTTPException(409, "Initialize a task first")
            if wait_to_stabilize:
                time.sleep(0.5)
            return {"pixels": base64.b64encode(device.screenshot()).decode("ascii")}

    @app.post("/execute_action")
    def execute_action(action: dict):
        with lock:
            if active is None:
                raise HTTPException(409, "Initialize a task first")
            try:
                device.execute_action(action)
            except (KeyError, TypeError, ValueError, AttributeError):
                raise HTTPException(422, "Unsupported action or invalid arguments") from None
            return {"status": "success"}

    @app.get("/task/score")
    def score(task_type: str, task_idx: int = 0):
        with lock:
            task = current(task_type, task_idx)
            result = scoring.diagnose_dc(device, task.params)
            if result.get("error") or not result.get("all_scores"):
                raise HTTPException(500, "Could not grade this episode")
            return {"score": result["score"], "all_scores": result["all_scores"]}

    @app.post("/task/tear_down")
    def tear_down(task_type: str, task_idx: int = 0):
        nonlocal active
        with lock:
            current(task_type, task_idx)
            active = None
            app.state.ready = False
            device.restore()
            return {"status": "success"}

    app.state.ready = False
    return app
