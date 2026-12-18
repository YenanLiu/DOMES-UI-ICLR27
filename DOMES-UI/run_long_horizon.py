"""Run DOMES-UI against an AndroidWorld HTTP server.

Eval mode runs each task once. With --rollout_mode and --task_folder_root,
each long-horizon variant is seeded from task_template.json and scored on device."""

import random
import numpy as np

random.seed(42)
np.random.seed(42)

import argparse
import sys
import json
import re
import time
import traceback
import os
import hashlib
import shutil
from pathlib import Path
from typing import List, Dict, Optional, Any

from agents import AGENT_CONFIGS, _get_agent_class
from multi_agents import MULTI_AGENTS_CONFIGS
from android_world.env import json_action

from scripts.traj_log import TrajLogger
from scripts.aw_utils import reset_environment
from scripts.client import AndroidEnvClient, numpy_to_pil, scan_finished_tasks

from scripts import metrics as lh_v1_rules
from aw_imit.task_init_utils import (
    convert_to_custom_params,
    get_task_type_from_template,
    initialize_task_from_folder,
    load_init_data_from_template,
)

# Constants

DEFAULT_TASK_IDX = 0  
FINISHED = "finished"
WAIT = "wait"
ENV_FAIL = "error_env"
ANSWER = "answer"


# Infra failure detection

# When the SSH tunnel between this worker and the remote Android container
# dies, every subsequent client.* call raises a urllib3 ConnectionError ->
# requests.exceptions.ConnectionError. Without explicit handling, the task
# loop kept "starting" hundreds of subsequent variants, each of which would
# fail at /task/initialize_with_params, producing one [ROLLOUT] Error log
# line and an empty traj.json (score 0.0 with a connection-error
# validation_error_reason). That made the run look like the agent failed
# every task when the real cause was infrastructure.

# These helpers + the wrapper in run_agent() detect that situation, give the
# environment service up to LH_INFRA_RECOVER_BUDGET_S to
# bring the host back, and otherwise terminate the worker cleanly with an
# explicit INFRA_FAILED message so the run-summary helper can flag it.

# Override-able via env so users running over flaky networks can give the
# watchdog more time before declaring infra failure.
LH_INFRA_RECOVER_BUDGET_S = int(os.environ.get("LH_INFRA_RECOVER_BUDGET_S", "120"))
LH_INFRA_PROBE_INTERVAL_S = float(os.environ.get("LH_INFRA_PROBE_INTERVAL_S", "5"))


def _is_connection_failure(exc: BaseException) -> bool:
    """Return True if exc looks like the remote env became unreachable.

    We deliberately match on string content too because requests/urllib3
    wrap socket errors several layers deep and `isinstance` alone misses
    cases like `http.client.RemoteDisconnected` or chained
    `MaxRetryError(... NewConnectionError(... [Errno 111] Connection refused))`.
    """
    msg = str(exc)
    needles = (
        "Connection refused",
        "Failed to establish a new connection",
        "RemoteDisconnected",
        "Connection aborted",
        "Max retries exceeded",
        "NewConnectionError",
        "ConnectionResetError",
        "[Errno 111]",
        "[Errno 104]",
    )
    if any(n in msg for n in needles):
        return True
    try:
        import requests as _rq  # local import keeps top-level deps untouched
        if isinstance(exc, (_rq.exceptions.ConnectionError, _rq.exceptions.ChunkedEncodingError)):
            return True
    except Exception:  # pragma: no cover
        pass
    if isinstance(exc, (ConnectionError, OSError)):
        return True
    return False


def _wait_for_host_recovery(client, label: str, budget_s: int = None, interval_s: float = None) -> bool:
    """Poll client.health() until it returns True or budget_s elapses.

    The tunnel watchdog (_lh_ssh_tunnel.sh) re-spawns dead ssh forwarders
    every ~30s, so a brief wait is usually enough to let the connection
    recover without throwing away in-flight progress on the rest of the
    task list.
    """
    budget_s = LH_INFRA_RECOVER_BUDGET_S if budget_s is None else budget_s
    interval_s = LH_INFRA_PROBE_INTERVAL_S if interval_s is None else interval_s
    log_error(
        f"[INFRA] {label}: remote env appears unreachable; waiting up to {budget_s}s for tunnel/host to recover..."
    )
    deadline = time.time() + budget_s
    attempt = 0
    while time.time() < deadline:
        attempt += 1
        try:
            ok = client.health()
        except Exception as e:  # health() should swallow, but belt-and-suspenders
            log_error(f"[INFRA] {label}: health() probe #{attempt} raised: {e}")
            ok = False
        if ok:
            log_info(f"[INFRA] {label}: remote env recovered after probe #{attempt} ({int(time.time() - (deadline - budget_s))}s).")
            return True
        time.sleep(interval_s)
    log_error(f"[INFRA] {label}: INFRA_FAILED — host did not recover within {budget_s}s. Aborting worker to avoid spurious 0.0 scores on remaining tasks.")
    return False


# Logging

def log_separator(char="=", width=80):
    print(char * width, flush=True)

def log_section(title: str, char="=", width=80):
    print("", flush=True)
    print(char * width, flush=True)
    print(f"  {title}", flush=True)
    print(char * width, flush=True)

def log_info(msg: str, prefix="[INFO]"):
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"{prefix} [{timestamp}] {msg}", flush=True)

def log_debug(msg: str, prefix="[DEBUG]"):
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"{prefix} [{timestamp}] {msg}", flush=True)

def log_error(msg: str, prefix="[ERROR]"):
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"{prefix} [{timestamp}] {msg}", flush=True)

def log_task_start(task_name: str, task_id: int, task_goal: str):
    log_separator("=")
    log_info(f"Starting Task: {task_name} (task_id={task_id})")
    log_info(f"Task Goal: {task_goal}")
    log_separator("-")

def log_task_end(task_name: str, task_id: int, score: Optional[float] = None):
    log_separator("-")
    if score is not None:
        log_info(f"Task Completed: {task_name} (task_id={task_id}) | Score: {score:.4f}")
    else:
        log_info(f"Task Completed: {task_name} (task_id={task_id})")
    log_separator("=")
    print("", flush=True)


# Prompt saving

def get_planner_prompt(agent_type: str):
    if agent_type == "structured_memory_agent":
        from multi_agents.structured_memory_agent import PLAN_PROMPT_TEMPLATE
        return PLAN_PROMPT_TEMPLATE
    return None


def is_screenshot_stable(
    client: AndroidEnvClient,
    max_wait_time: float = 5.0,
    check_interval: float = 0.5,
    stability_threshold: int = 3,
) -> bool:
    start_time = time.time()
    last_hash = None
    stable_count = 0

    while time.time() - start_time < max_wait_time:
        try:
            screenshot = client.get_screenshot(wait_to_stabilize=False)
            current_hash = hashlib.md5(screenshot.tobytes()).hexdigest()
            if current_hash == last_hash:
                stable_count += 1
                if stable_count >= stability_threshold:
                    return True
            else:
                stable_count = 0
            last_hash = current_hash
        except Exception as e:
            log_debug(f"stability check screenshot error: {e}")
            stable_count = 0
        time.sleep(check_interval)

    return False


# Traj completion checks

def _traj_has_score(traj_file: str, task_key: str = "0") -> bool:
    if not os.path.exists(traj_file):
        return False
    try:
        with open(traj_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        return task_key in data and isinstance(data[task_key], dict) and ("score" in data[task_key])
    except Exception:
        return False

def _eval_task_completed(log_file_root: str, task_name: str) -> bool:
    traj_file = os.path.join(log_file_root, task_name, "traj.json")
    return _traj_has_score(traj_file, task_key="0")

def _rollout_variant_completed(log_file_root: str, variant_folder: str) -> bool:
    traj_file = os.path.join(log_file_root, variant_folder, "traj.json")
    return _traj_has_score(traj_file, task_key="0")

def _setup_eval_traj_logger(log_file_root: str, task_name: str, force_restart: bool) -> Optional[TrajLogger]:
    log_dir = os.path.join(log_file_root, task_name)
    if force_restart:
        if os.path.exists(log_dir):
            shutil.rmtree(log_dir)
        return TrajLogger(log_file_root, task_name)

    if _eval_task_completed(log_file_root, task_name):
        log_info(f"[EVAL] Skip completed: {task_name}")
        return None

    
    if os.path.exists(log_dir):
        shutil.rmtree(log_dir)
    return TrajLogger(log_file_root, task_name)

def _setup_rollout_traj_logger(log_file_root: str, variant_folder: str, force_restart: bool) -> Optional[TrajLogger]:
    variant_log_dir = os.path.join(log_file_root, variant_folder)

    if force_restart:
        if os.path.exists(variant_log_dir):
            shutil.rmtree(variant_log_dir)
        return TrajLogger(log_file_root, variant_folder)

    if _rollout_variant_completed(log_file_root, variant_folder):
        log_info(f"[ROLLOUT] Skip completed: {variant_folder}")
        return None

    if os.path.exists(variant_log_dir):
        shutil.rmtree(variant_log_dir)
    return TrajLogger(log_file_root, variant_folder)


# Agent factory

def create_agent(
    agent_type: str,
    model_name: str,
    llm_base_url: str,
    api_key: Optional[str] = None,
    planner_runtime_conf: Optional[dict] = None,
    executor_runtime_conf: Optional[dict] = None,
    executor_llm_base_url: Optional[str] = None,
    executor_model_name: Optional[str] = None,
    executor_agent_class: Optional[str] = None,
    raw_llm_log_path: Optional[str] = None,
    **kwargs,
):
    config = AGENT_CONFIGS.get(agent_type) or MULTI_AGENTS_CONFIGS.get(agent_type)
    if not config:
        raise ValueError(f"Unsupported agent type: {agent_type}")

    agent_class = config.get("class")
    if agent_class is None:
        agent_class = _get_agent_class(agent_type)
    if agent_class is None:
        raise ValueError(f"Unsupported agent type (no class): {agent_type}")

    
    
    if agent_type == "structured_memory_agent":
        if planner_runtime_conf is None or executor_runtime_conf is None:
            raise ValueError("Both planner and executor settings are required")
        return agent_class(
            planner_llm_base_url=llm_base_url,
            planner_model_name=model_name,
            executor_llm_base_url=executor_llm_base_url,
            executor_model_name=executor_model_name,
            executor_agent_class=executor_agent_class,
            api_key=api_key,
            planner_runtime_conf=planner_runtime_conf,
            executor_runtime_conf=executor_runtime_conf,
            raw_llm_log_path=raw_llm_log_path,
        )

    return agent_class(
        llm_base_url=llm_base_url,
        model_name=model_name,
        runtime_conf=executor_runtime_conf,
    )


def _load_variants_from_template(task_folder: str) -> List[Dict[str, Any]]:
    """
    Return list of variants: [{"variant_id": int, "task_goal": str}, ...]
    """
    template_file = os.path.join(task_folder, "task_template.json")
    if not os.path.exists(template_file):
        raise FileNotFoundError(f"Missing task_template.json in {task_folder}")

    with open(template_file, "r", encoding="utf-8") as f:
        template_data = json.load(f)

    variants = template_data.get("variants", [])
    out = []
    for v in variants:
        vid = v.get("variant_id")
        goal = v.get("task_goal")
        if vid is None or goal is None:
            continue
        out.append({"variant_id": int(vid), "task_goal": str(goal)})
    if not out:
        
        out = [{"variant_id": 1, "task_goal": ""}]
    return out

def prepare_task_params(task_folder: str, task_type: str, variant_id: int) -> Optional[dict]:
    """Return custom_params, or None when the template has no init data."""
    import re
    from datetime import datetime

    init_data = load_init_data_from_template(task_folder, variant_id)
    if init_data is None:
        return None

    custom_params = convert_to_custom_params(init_data)
    if custom_params is None or not custom_params:
        return None

    if task_type.startswith("SportsTracker") and "database" in custom_params:
        
        task_goal = _get_task_goal_from_template(task_folder, variant_id)
        if task_goal:
            
            date_match = re.search(r'(October \d+ \d{4}|November \d+ \d{4}|December \d+ \d{4}|January \d+ \d{4}|February \d+ \d{4}|March \d+ \d{4}|April \d+ \d{4}|May \d+ \d{4}|June \d+ \d{4}|July \d+ \d{4}|August \d+ \d{4}|September \d+ \d{4})', task_goal)
            if date_match and "date" not in custom_params:
                custom_params["date"] = date_match.group(1)
        
        if "date" not in custom_params and isinstance(custom_params.get("database"), list) and len(custom_params["database"]) > 0:
            first_activity = custom_params["database"][0]
            starttime_ms = first_activity.get("starttime", 0)
            if starttime_ms:
                try:
                    dt = datetime.fromtimestamp(starttime_ms / 1000)
                    custom_params["date"] = dt.strftime("%B %d %Y")
                except (ValueError, OSError):
                    pass

    if task_type in ("BrowserDraw", "BrowserMaze", "BrowserMultiply"):
        if "browser_task_seed" not in custom_params:
            if "content" in custom_params and isinstance(custom_params["content"], str):
                m = re.search(r"SeededRNG\((\d+)\)", custom_params["content"])
                custom_params["browser_task_seed"] = int(m.group(1)) if m else 1272722570
            else:
                custom_params["browser_task_seed"] = random.randint(0, 2**32 - 1)

    # Keep ``rule_validation`` on the wire. The remote server prefers a
    # client-sent grader when ``rules`` is non-empty; if it is missing it
    # injects from ``lh_root`` (must be the same LH_v* as this folder).
    # Do not strip this key: stripping it made v0/v2/v3 get scored as LH_v1.
    return custom_params

def _get_task_goal_from_template(task_folder: str, variant_id: int) -> Optional[str]:
    """Read task_goal from task_template.json."""
    from pathlib import Path
    import json
    
    task_folder = Path(task_folder)
    template_file = task_folder / "task_template.json"
    
    if not template_file.exists():
        return None
    
    try:
        with open(template_file, 'r', encoding='utf-8') as f:
            template_data = json.load(f)
        
        variants = template_data.get("variants", [])
        for v in variants:
            if v.get("variant_id") == variant_id:
                return v.get("task_goal")
        
        
        if variants:
            return variants[0].get("task_goal")
        
        return None
    except (json.JSONDecodeError, IOError):
        return None

def initialize_task_variant_from_folder(
    client: AndroidEnvClient,
    task_name: str,
    task_folder: str,
    variant_id: int,
) -> None:
    """Initialize the device from template init data, or the default initializer."""
    # Folder name (e.g. LH_v1/SmsDavidBugfixToCalendar_1) often differs from suite task_type
    # (e.g. SmsDavidBugfixToCalendar in task_template.json); server APIs need the latter.
    suite_task_type = get_task_type_from_template(task_folder) or task_name
    custom_params = prepare_task_params(task_folder, suite_task_type, variant_id)
    if custom_params is None:
        init_result = initialize_task_from_folder(client, task_folder, variant_id, DEFAULT_TASK_IDX)
        if init_result.get("status") != "success":
            raise RuntimeError(f"initialize_task_from_folder failed: {init_result}")
        log_info(f"[INIT] default init success (variant_id={variant_id})")
        return

    if "seed" not in custom_params:
        custom_params["seed"] = random.randint(0, 2**32 - 1)
    # The remote grader loads task_goal from lh_root when it is absent. New
    # template dirs are not mounted in the containers, so send the goal with
    # the seed. rule_validation is already on the wire.
    if not custom_params.get("task_goal"):
        goal = _get_task_goal_from_template(task_folder, variant_id)
        if goal:
            custom_params["task_goal"] = goal
    rv = custom_params.get("rule_validation")
    rules = rv.get("rules") if isinstance(rv, dict) else None
    if not rules:
        # Derive the grader locally. The remote container does not have this
        # template directory, and it only skips that lookup when rules are sent.
        from aw_imit.gt_data_checking import enrich_lh_task_template
        template_file = Path(task_folder) / "task_template.json"
        with open(template_file, encoding="utf-8") as f:
            template_data = json.load(f)
        enrich_lh_task_template(template_data)
        for v in template_data.get("variants") or []:
            if v.get("variant_id") != variant_id:
                continue
            derived = (
                (v.get("init_data") or {}).get("custom_params") or {}
            ).get("rule_validation")
            if isinstance(derived, dict) and derived.get("rules"):
                custom_params["rule_validation"] = derived
            break

    lh_root = str(Path(task_folder).resolve().parent)
    _ = client.initialize_task_with_params(
        suite_task_type,
        custom_params,
        DEFAULT_TASK_IDX,
        lh_root=lh_root,
        variant_id=variant_id,
    )
    log_info(
        f"[INIT] custom init success (variant_id={variant_id} lh_root={lh_root})"
    )


# Force-score helper

# Whenever a task body short-circuits before _execute_task_with_agent's tail
# scoring (e.g. initialize_task_with_params raised, the outer try/except took
# over, or _execute_task_with_agent itself bubbled an exception out), this
# helper is the single chokepoint that still asks the remote env for a score
# and writes a row into traj.json. The contract is: call returns True iff a
# score row was written (best-effort env score, falling back to 0.0 with a
# diagnostic error_reason). Idempotent: multiple calls just overwrite the
# score row, which is fine — the run-summary helper only reads the final one.
def _force_log_score(
    client: AndroidEnvClient,
    traj_logger: TrajLogger,
    task_id: int,
    score_task_type: str,
    outer_exc: Optional[BaseException] = None,
    extra_reason: Optional[str] = None,
) -> bool:
    """Always write a score row to traj.json, even after upstream failure.

    Tries ``client.get_task_score(...)`` first so the env's scoring rules run
    over whatever device state exists. If that also fails (e.g. because
    ``initialize_task_with_params`` never succeeded so the suite has no task
    instance to score), we fall back to ``score=0.0`` and surface the
    underlying exception in ``error_reason`` so the cause is recoverable from
    the log.
    """
    task_score: float = 0.0
    error_reason: Optional[str] = None
    all_scores: Optional[Dict[str, Any]] = None
    scope: Optional[Dict[str, Any]] = None

    try:
        try:
            task_score_v, error_reason_v, all_scores_v, scope_v = client.get_task_score(
                task_type=score_task_type, task_idx=DEFAULT_TASK_IDX
            )
            task_score = float(task_score_v) if task_score_v is not None else 0.0
            error_reason = error_reason_v
            all_scores = all_scores_v
            scope = scope_v
            log_info(
                f"[FORCE_SCORE] env score obtained for {score_task_type}: "
                f"score={task_score} all_scores={all_scores} scope={scope}"
            )
        except Exception as score_exc:
            log_error(f"[FORCE_SCORE] get_task_score failed for {score_task_type}: {score_exc}")
            task_score = 0.0
            error_reason = f"force_score_get_task_score_error: {type(score_exc).__name__}: {score_exc}"
            all_scores = None
    except Exception:
        # Belt and suspenders — never let scoring code itself crash the worker.
        traceback.print_exc()

    if outer_exc is not None:
        outer_msg = f"outer_exception: {type(outer_exc).__name__}: {outer_exc}"
        error_reason = f"{outer_msg} | {error_reason}" if error_reason else outer_msg
    if extra_reason:
        error_reason = f"{extra_reason} | {error_reason}" if error_reason else extra_reason

    if all_scores is None:
        all_scores = {
            lh_v1_rules.SCORING_TASK_BINARY: 0.0,
            lh_v1_rules.SCORING_APP_BINARY: 0.0,
            lh_v1_rules.SCORING_APP_JACCARD: 0.0,
            lh_v1_rules.SCOPE_PRECISION: 0.0,
            lh_v1_rules.SCOPE_RECALL: 0.0,
        }

    try:
        traj_logger.log_score(
            task_id=task_id,
            score=task_score,
            error_reason=error_reason,
            all_scores=all_scores,
            scope=scope,
        )
        log_info(
            f"[FORCE_SCORE] traj_logger.log_score OK: task_id={task_id} "
            f"score={task_score} reason={error_reason!r}"
        )
        return True
    except Exception as log_exc:
        log_error(f"[FORCE_SCORE] traj_logger.log_score raised: {log_exc}")
        traceback.print_exc()
        return False



# Core execution loop

def _execute_task_with_agent(
    client: AndroidEnvClient,
    agent,
    task_name: str,
    task_id: int,            # eval: always 0; rollout: always 0 as well (each variant logs its own traj.json)
    task_goal: str,
    max_step: int,
    traj_logger: TrajLogger,
    write_score: bool = True,
    score_task_type: Optional[str] = None,  # task type for get_task_score; defaults to task_name
                                             # In rollout mode, pass the original task_name (not variant_folder)
) -> Optional[float]:
    """Return the episode score. Rollout callers may ignore it."""
    step = 0
    consecutive_waits = 0
    # If the agent emits N consecutive `wait` actions (incl. parser-degraded
    # waits for unmappable model outputs), assume it's stuck and abort.
    MAX_CONSECUTIVE_WAITS = 6

    prev_action_sig = None
    consecutive_repeats = 1
    # If the SAME canonical action repeats N times in a row (e.g. amnesic
    # model clicking the same dead pixel), abort. Healthy agents top out at
    # ~4-9 legitimate repeats; 7 catches pathological loops without
    # cutting off normal paging behaviour.
    MAX_CONSECUTIVE_REPEATS = 7

    # Coordinate-bucket size in pixels for fuzzy dedup. Real Venus traces
    # show jitter of 1-3 px on the same intended target (e.g. x=57, 59, 60),
    # which would otherwise bypass an exact-match guard. 32px also collapses
    # cases where the model nudges by half a UI element.
    _COORD_BUCKET = 32

    def _bucket(v):
        if v is None:
            return None
        try:
            return int(v) // _COORD_BUCKET
        except (TypeError, ValueError):
            return v

    def _bucket_pair(pt):
        if pt is None:
            return None
        try:
            return (_bucket(pt[0]), _bucket(pt[1]))
        except (TypeError, IndexError):
            return pt

    def _action_signature(a):
        """Canonical signature for consecutive-repeat detection.

        Uses fuzzy coordinate matching so e.g. Click(58,1042) and
        Click(60,1042) register as the same action — agents (especially
        Venus) routinely emit sub-pixel jitter for the same intended
        target, which would otherwise bypass an exact-match guard and let
        the agent loop forever.
        """
        if not isinstance(a, dict):
            return repr(a)
        import json as _json
        sig = {}
        for k in ("action_type", "text", "direction", "app_name",
                  "goal_status", "keycode", "button"):
            v = a.get(k)
            if v is not None:
                sig[k] = v
        if a.get("x") is not None or a.get("y") is not None:
            sig["xy"] = (_bucket(a.get("x")), _bucket(a.get("y")))
        if a.get("touch_xy") is not None:
            sig["touch"] = _bucket_pair(a.get("touch_xy"))
        if a.get("lift_xy") is not None:
            sig["lift"] = _bucket_pair(a.get("lift_xy"))
        return _json.dumps(sig, sort_keys=True, default=str)

    while step < max_step:
        step += 1
        log_info(f"🔄 [STEP {step}/{max_step}] Starting step execution")

        log_info(f"📸 [STEP {step}] Getting screenshot (wait_to_stabilize=True)...")
        try:
            screenshot = client.get_screenshot(wait_to_stabilize=True)
            log_info(f"✅ [STEP {step}] Screenshot obtained successfully")
        except Exception as e:
            log_error(f"❌ [STEP {step}] Failed to get screenshot: {e}")
            traceback.print_exc()
            break
        
        pil_image = numpy_to_pil(screenshot)
        obs = {"screenshot": pil_image, "accessibility_tree": None}

        log_info(f"🤖 [STEP {step}] Calling agent.predict()...")
        try:
            result = agent.predict(task_goal, obs)
            log_info(f"✅ [STEP {step}] Agent prediction completed")
        except Exception as e:
            log_error(f"❌ [STEP {step}] Agent prediction failed: {e}")
            traceback.print_exc()
            traj_logger.log_traj(task_name, task_id, task_goal, step, f"agent_predict_error: {e}",
                               None, pil_image, memory=None, memory_actions=None)
            break

        if isinstance(result, tuple):
            prediction = result[0]
            action = result[1] if len(result) > 1 else None
            memory = result[2] if len(result) > 2 else None
            memory_actions = result[3] if len(result) > 3 else None
        else:
            prediction, action, memory, memory_actions = result, None, None, None

        last_prediction, last_action, last_memory, last_mem_actions = prediction, action, memory, memory_actions

        if prediction is None:
            log_error(f"Agent prediction is None at step {step}")
            traj_logger.log_traj(task_name, task_id, task_goal, step, "prediction_failed",
                                 action, pil_image, memory=memory, memory_actions=memory_actions)
            break

        action_type = action.get("action_type") if isinstance(action, dict) else None
        log_info(f"Step {step}/{max_step} action_type={action_type}")

        
        traj_logger.log_traj(task_name, task_id, task_goal, step, prediction,
                            action, pil_image, memory=memory, memory_actions=memory_actions)

        # Consecutive-repeat guard: same canonical action twice in a row
        # bumps the counter; otherwise reset.
        cur_sig = _action_signature(action)
        if cur_sig == prev_action_sig:
            consecutive_repeats += 1
        else:
            consecutive_repeats = 1
        prev_action_sig = cur_sig

        if (
            consecutive_repeats >= MAX_CONSECUTIVE_REPEATS
            and action_type not in (ENV_FAIL, ANSWER, FINISHED, "status")
        ):
            log_info(
                f"!! {consecutive_repeats} consecutive identical actions "
                f"(action={cur_sig}) — aborting episode (agent likely stuck)"
            )
            break

        
        if action_type in (ENV_FAIL,):
            log_info("ENV_FAIL: stop episode")
            break
        if action_type in (FINISHED,):
            log_info("FINISHED: stop episode")
            break
        if action_type == "status" and action.get("goal_status") in ("complete", "infeasible"):
            log_info(
                f"Status {action.get('goal_status')} triggered in step {step}, "
                "terminating task"
            )
            break
        if action_type in (ANSWER,):
            
            try:
                client.execute_action(json_action.JSONAction(**action))
            except Exception as e:
                log_error(f"Execute ANSWER failed: {e}")
            break

        # Consecutive-wait guard: count both explicit wait actions and the
        # parser-degraded waits we emit for unmappable model outputs. If the
        # agent gets stuck looping on no-ops we abort instead of burning the
        # whole step budget.
        if action_type == WAIT:
            consecutive_waits += 1
            log_info(
                f"wait action ({consecutive_waits}/{MAX_CONSECUTIVE_WAITS} consecutive)"
            )
            if consecutive_waits >= MAX_CONSECUTIVE_WAITS:
                log_info(
                    f"!! {MAX_CONSECUTIVE_WAITS} consecutive wait actions in a row — "
                    "aborting episode (agent likely stuck)"
                )
                break
        else:
            consecutive_waits = 0

        
        if isinstance(action, dict):
            exec_action = dict(action)
            try:
                if "x" in exec_action and exec_action["x"] is not None:
                    exec_action["x"] = int(exec_action["x"])
                if "y" in exec_action and exec_action["y"] is not None:
                    exec_action["y"] = int(exec_action["y"])
                if "direction" in exec_action and exec_action["direction"] is not None:
                    exec_action["direction"] = str(exec_action["direction"]).lower()

                log_info(f"⚙️ [STEP {step}] Executing action: {action_type}")
                try:
                    client.execute_action(json_action.JSONAction(**exec_action))
                    log_info(f"✅ [STEP {step}] Action executed successfully")
                except Exception as e:
                    log_error(f"❌ [STEP {step}] Action execution failed: {e}")
                    traceback.print_exc()
                    
                
                log_info(f"⏳ [STEP {step}] Waiting for screenshot to stabilize...")
                try:
                    is_stable = is_screenshot_stable(client)
                    log_info(f"✅ [STEP {step}] Screenshot stability check completed (stable={is_stable})")
                except Exception as e:
                    log_error(f"⚠️ [STEP {step}] Screenshot stability check failed: {e}")
                    
            except Exception as e:
                log_error(f"Execute action error: {e}")
                traceback.print_exc()

    log_info(f"📊 Task execution loop completed. Total steps: {step}/{max_step}")
    
    if not write_score:
        log_info("⏭️ Skipping score writing (write_score=False)")
        return None

    log_info("📈 Getting task score...")
    # Use score_task_type if provided (rollout mode passes original task_name, not variant_folder)
    _score_task_type = score_task_type if score_task_type is not None else task_name
    try:
        task_score, error_reason, all_scores, scope = client.get_task_score(
            task_type=_score_task_type, task_idx=DEFAULT_TASK_IDX
        )
        log_info(f"✅ Task score obtained: {task_score}, error_reason: {error_reason}")
    except Exception as e:
        log_error(f"❌ get_task_score failed: {e}")
        traceback.print_exc()
        task_score, error_reason, all_scores, scope = 0.0, f"get_task_score_error: {e}", None, None

    log_info(f"💾 Logging score to traj_logger...")
    traj_logger.log_score(
        task_id=task_id,
        score=task_score,
        error_reason=error_reason,
        all_scores=all_scores,
        scope=scope,
    )
    log_info(f"task_score (primary / template mode): {task_score}")
    if all_scores:
        log_info(
            "all_scores: "
            f"{lh_v1_rules.SCORING_TASK_BINARY}={all_scores.get(lh_v1_rules.SCORING_TASK_BINARY)}, "
            f"{lh_v1_rules.SCORING_APP_BINARY}={all_scores.get(lh_v1_rules.SCORING_APP_BINARY)}, "
            f"{lh_v1_rules.SCORING_APP_JACCARD}={all_scores.get(lh_v1_rules.SCORING_APP_JACCARD)}, "
            f"{lh_v1_rules.SCOPE_PRECISION}={(scope or {}).get(lh_v1_rules.SCOPE_PRECISION, all_scores.get(lh_v1_rules.SCOPE_PRECISION))}, "
            f"{lh_v1_rules.SCOPE_RECALL}={(scope or {}).get(lh_v1_rules.SCOPE_RECALL, all_scores.get(lh_v1_rules.SCOPE_RECALL))}"
        )
    log_info(f"✅ Score logged successfully. Returning score: {task_score}")
    return float(task_score)


# Mode detection

def _has_rollout_folder(task_folder_root: Optional[str]) -> bool:
    return bool(task_folder_root and os.path.exists(task_folder_root) and os.path.isdir(task_folder_root))


def _rollout_task_stem(name: str) -> str:
    """Strip trailing _<digits> so Task_1 / Task_2 share the same stem for matching."""
    return re.sub(r'_\d+$', '', name)


def _discover_rollout_task_dirs(task_folder_root: str) -> List[str]:
    """Directory names under root that contain task_template.json."""
    names: List[str] = []
    for item in os.listdir(task_folder_root):
        task_folder = os.path.join(task_folder_root, item)
        if os.path.isdir(task_folder) and os.path.exists(os.path.join(task_folder, "task_template.json")):
            names.append(item)
    names.sort()
    return names


def _list_tasks_from_folder(task_folder_root: str, tasks_filter: list[str] | None) -> List[str]:
    """Rollout task dirs: no filter → all valid folders; with filter → stem prefix / stem equality (ignores _1/_2)."""
    all_dirs = _discover_rollout_task_dirs(task_folder_root)
    filters = [t.strip() for t in (tasks_filter or []) if t is not None and str(t).strip()]
    if not filters:
        log_info(f"[ROLLOUT] no task filter → using all {len(all_dirs)} task folder(s) with task_template.json")
        return all_dirs

    def _folder_matches_filter(d: str, f: str) -> bool:
        if d == f:
            return True
        stem_d = _rollout_task_stem(d)
        stem_f = _rollout_task_stem(f)
        if not stem_f:
            return False
        return stem_d == stem_f or stem_d.startswith(stem_f)

    matched: List[str] = []
    seen: set[str] = set()
    for d in all_dirs:
        for f in filters:
            if _folder_matches_filter(d, f):
                if d not in seen:
                    matched.append(d)
                    seen.add(d)
                    log_info(f"[ROLLOUT] matched task folder: {d} (filter: {f!r})")
                break

    for f in filters:
        if not any(_folder_matches_filter(d, f) for d in all_dirs):
            log_info(f"[ROLLOUT] filter matched no task folder: {f!r}")

    matched.sort()
    return matched


# Runner

def run_agent(
    agent_type: str,
    model_name: str,
    llm_base_url: str,
    log_file_root: str,
    tasks: list[str] | None,
    uni_max_step: int = 100,
    url: str = "http://localhost:6000",
    api_key: Optional[str] = None,
    rollout_mode: bool = False,
    rollout_task2goal: Optional[Dict[str, List[str]]] = None,
    planner_runtime_conf: Optional[dict] = None,
    executor_runtime_conf: Optional[dict] = None,
    force_restart: bool = False,
    task_folder_root: Optional[str] = None,
    variant_ids: Optional[List[int]] = None,
    executor_llm_base_url: Optional[str] = None,
    executor_model_name: Optional[str] = None,
    executor_agent_class: Optional[str] = None,
    raw_llm_log_path: Optional[str] = None,
    **kwargs,
):
    """Eval runs each task once. Rollout writes one log directory per variant."""
    if agent_type not in MULTI_AGENTS_CONFIGS and agent_type not in AGENT_CONFIGS:
        raise ValueError(f"Unsupported agent type: {agent_type}")

    os.makedirs(log_file_root, exist_ok=True)

    # decide mode
    has_folder = _has_rollout_folder(task_folder_root)
    is_rollout = bool(rollout_mode or has_folder)
    
    log_section("Mode Detection")
    log_info(f"rollout_mode flag: {rollout_mode}")
    log_info(f"has_folder (task_folder_root exists): {has_folder}")
    log_info(f"task_folder_root: {task_folder_root}")
    log_info(f"is_rollout (final decision): {is_rollout}")
    if is_rollout:
        log_info("✅ BRANCH: ROLLOUT MODE")
    else:
        log_info("✅ BRANCH: EVAL MODE")

    log_section("Initializing Android World")
    client = AndroidEnvClient(url)

    log_info("Checking environment health...")
    while not client.health():
        time.sleep(1)
    log_info("Environment is healthy ✓")

    log_info("Resetting environment...")
    reset_environment(client)

    # Save prompt once
    planner_prompt = get_planner_prompt(agent_type)
    if planner_prompt is not None:
        prompt_file_path = os.path.join(log_file_root, "prompt.py")
        if not os.path.exists(prompt_file_path):
            from datetime import datetime
            with open(prompt_file_path, "w", encoding="utf-8") as f:
                f.write('"""Planner prompt used for this trajectory.\n')
                f.write(f"Generated at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"Agent type: {agent_type}\n")
                f.write('"""\n\n')
                f.write('PLANNER_PROMPT = """')
                f.write(planner_prompt)
                f.write('"""\n')
            log_info(f"Saved planner prompt to {prompt_file_path}")

    # task list
    log_section("Loading Task List")
    log_info(f"BRANCH CHECK: is_rollout={is_rollout}, has_folder={has_folder}, rollout_task2goal={bool(rollout_task2goal)}")
    
    if is_rollout and has_folder:
        log_info("✅ BRANCH: ROLLOUT - Loading tasks from folder")
        task_list = _list_tasks_from_folder(task_folder_root, tasks)
        log_info(f"[ROLLOUT] tasks from folder: {len(task_list)}")
    elif is_rollout and rollout_task2goal:
        log_info("✅ BRANCH: ROLLOUT - Loading tasks from rollout_task2goal (legacy)")
        
        task_list = tasks if tasks is not None else sorted(list(rollout_task2goal.keys()))
        log_info(f"[ROLLOUT] tasks from rollout_data: {len(task_list)}")
    else:
        log_info("✅ BRANCH: EVAL - Loading tasks from suite")
        # Eval: from suite
        
        task_list = tasks if tasks is not None else client.get_suite_task_list(max_index=-1)
        log_info(f"[EVAL] tasks from suite: {len(task_list)}")
        log_info("Reinitializing suite...")
        _ = client.reinitialize_suite(n_task_combinations=1)

    if not task_list:
        log_error("No tasks found to execute!")
        return

    finished_task_list = []
    if (not is_rollout) and (not force_restart):
        log_info("✅ BRANCH: EVAL - Scanning finished tasks")
        
        finished_task_list = scan_finished_tasks(log_file_root)
        log_info(f"[EVAL] completed tasks: {len(finished_task_list)}")
    else:
        if is_rollout:
            log_info("✅ BRANCH: ROLLOUT - Skipping finished task scan (uses variant folder scores)")
        if force_restart:
            log_info("✅ BRANCH: force_restart=True - Skipping finished task scan")

    log_section("Starting Execution")

    for task_name in task_list:
        log_separator("-")
        log_info(f"Processing task: {task_name}")
        log_info(f"BRANCH CHECK: is_rollout={is_rollout}")
        
        
        # EVAL MODE
        
        if not is_rollout:
            log_info("✅ BRANCH: Entering EVAL MODE")
            if (not force_restart) and (task_name in finished_task_list or _eval_task_completed(log_file_root, task_name)):
                log_info(f"✅ BRANCH: [EVAL] Skip completed: {task_name}")
                continue
            else:
                log_info(f"✅ BRANCH: [EVAL] Task not completed, proceeding")

            traj_logger = _setup_eval_traj_logger(log_file_root, task_name, force_restart)
            if traj_logger is None:
                log_info(f"✅ BRANCH: [EVAL] traj_logger is None, skipping")
                continue
            log_info(f"✅ BRANCH: [EVAL] traj_logger created successfully")

            log_info(f"🤖 [EVAL] Creating agent...")
            _raw_llm_log = raw_llm_log_path or os.path.join(traj_logger.log_file_dir, "model_raw.log")
            agent = create_agent(
                agent_type=agent_type,
                model_name=model_name,
                llm_base_url=llm_base_url,
                api_key=api_key,
                planner_runtime_conf=planner_runtime_conf,
                executor_runtime_conf=executor_runtime_conf,
                executor_llm_base_url=executor_llm_base_url,
                executor_model_name=executor_model_name,
                executor_agent_class=executor_agent_class,
                raw_llm_log_path=_raw_llm_log,
                **kwargs,
            )
            log_info(f"✅ [EVAL] Agent created successfully")

            
            task_id = 0
            # Tracks whether _execute_task_with_agent ran to completion (and
            # therefore already wrote a score via traj_logger.log_score).
            # Anything that escapes the try below before this flips to True
            # means we must run a fallback scoring pass so traj.json never
            # ends up without a `score` field. Required by the contract:
            # "no matter how the episode ends, the env's scoring path must
            # be triggered exactly once."
            inner_score_logged = False
            try:
                log_info(f"📋 [EVAL] Getting task goal...")
                task_goal = client.get_task_goal(task_type=task_name, task_idx=DEFAULT_TASK_IDX)
                log_info(f"✅ [EVAL] Task goal obtained: {task_goal[:100]}..." if len(task_goal) > 100 else f"✅ [EVAL] Task goal obtained: {task_goal}")
                log_task_start(task_name, task_id, task_goal)

                log_info(f"🔧 [EVAL] Initializing task...")
                client.initialize_task(task_type=task_name, task_idx=DEFAULT_TASK_IDX)
                log_info(f"✅ [EVAL] Task initialized successfully")

                
                if uni_max_step is not None and uni_max_step > 0:
                    max_step = int(uni_max_step)
                    log_info(f"[EVAL] Using uni_max_step={max_step} (skipping server task_complexity)")
                else:
                    log_info(f"📊 [EVAL] Getting task complexity...")
                    try:
                        task_complexity = float(
                            client.get_task_complexity(task_type=task_name, task_idx=DEFAULT_TASK_IDX)
                        )
                    except Exception as e:
                        log_error(f"[EVAL] get_task_complexity failed: {e}; using fallback complexity=5.0")
                        task_complexity = 5.0
                    max_step = int(task_complexity * 10)
                    log_info(f"[EVAL] max_step={max_step} (from task_complexity={task_complexity} * 10)")
                log_info(f"🚀 [EVAL] Starting task execution with agent...")

                score = _execute_task_with_agent(
                    client=client,
                    agent=agent,
                    task_name=task_name,
                    task_id=task_id,
                    task_goal=task_goal,
                    max_step=max_step,
                    traj_logger=traj_logger,
                    write_score=True,
                )
                # _execute_task_with_agent always reaches its own log_score
                # before returning when write_score=True, so we are safe to
                # consider scoring already done from here on.
                inner_score_logged = True
                log_task_end(task_name, task_id, score)

            except Exception as e:
                log_error(f"[EVAL] Error in task {task_name}: {e}")
                traceback.print_exc()
                if not inner_score_logged:
                    _force_log_score(
                        client=client,
                        traj_logger=traj_logger,
                        task_id=task_id,
                        score_task_type=task_name,
                        outer_exc=e,
                        extra_reason="eval_outer_exception_before_inner_score",
                    )
                if _is_connection_failure(e):
                    if not _wait_for_host_recovery(client, label=f"[EVAL] {task_name}"):
                        log_error(
                            f"[EVAL] Aborting worker after infra failure on {task_name}. "
                            f"Remaining tasks will NOT be attempted to avoid spurious 0.0 scores."
                        )
                        return
            finally:
                # Best-effort cleanup; if the host is already down these no-op.
                try:
                    client.tear_down_task(task_type=task_name, task_idx=DEFAULT_TASK_IDX)
                except Exception:
                    pass
                try:
                    client.reset(go_home=True)
                except Exception:
                    pass
                if hasattr(agent, "reset"):
                    try:
                        agent.reset()
                    except Exception:
                        pass

            log_info("✅ BRANCH: [EVAL] Task execution completed, continuing to next task")
            continue

        
        # ROLLOUT MODE
        
        log_info("✅ BRANCH: Entering ROLLOUT MODE")
        # Build variants list from either folder or legacy rollout_task2goal
        variants: List[Dict[str, Any]] = []
        task_folder = os.path.join(task_folder_root, task_name) if (has_folder and task_folder_root) else None
        
        log_info(f"BRANCH CHECK: has_folder={has_folder}, task_folder={task_folder}, isdir={os.path.isdir(task_folder) if task_folder else False}")

        if has_folder and task_folder and os.path.isdir(task_folder):
            log_info("✅ BRANCH: [ROLLOUT] Loading variants from folder template")
            try:
                variants = _load_variants_from_template(task_folder)
                log_info(f"✅ BRANCH: [ROLLOUT] Loaded {len(variants)} variants from template")
            except Exception as e:
                log_error(f"[ROLLOUT] Failed reading template variants for {task_name}: {e}")
                continue

            if variant_ids:
                log_info(f"✅ BRANCH: [ROLLOUT] Filtering variants by variant_ids={variant_ids}")
                allowed = set(int(x) for x in variant_ids)
                variants = [v for v in variants if int(v["variant_id"]) in allowed]
                if not variants:
                    log_info(f"✅ BRANCH: [ROLLOUT] {task_name}: no variants after filtering; skip")
                    continue
                log_info(f"✅ BRANCH: [ROLLOUT] After filtering: {len(variants)} variants")
            else:
                log_info(f"✅ BRANCH: [ROLLOUT] No variant_ids filter, using all {len(variants)} variants")

        else:
            log_info("✅ BRANCH: [ROLLOUT] Using legacy rollout_task2goal")
            # legacy rollout: rollout_task2goal required
            if not rollout_task2goal or task_name not in rollout_task2goal:
                log_info(f"✅ BRANCH: [ROLLOUT] Skip {task_name}: not found in rollout_task2goal and no folder")
                continue
            goals = rollout_task2goal[task_name]
            
            variants = [{"variant_id": i + 1, "task_goal": g} for i, g in enumerate(goals)]
            log_info(f"✅ BRANCH: [ROLLOUT] Created {len(variants)} variants from rollout_task2goal")
            if variant_ids:
                log_info(f"✅ BRANCH: [ROLLOUT] Filtering variants by variant_ids={variant_ids}")
                allowed = set(int(x) for x in variant_ids)
                variants = [v for v in variants if int(v["variant_id"]) in allowed]
                if not variants:
                    log_info(f"✅ BRANCH: [ROLLOUT] {task_name}: no variants after filtering; skip")
                    continue
                log_info(f"✅ BRANCH: [ROLLOUT] After filtering: {len(variants)} variants")

        log_section(f"[ROLLOUT] Task: {task_name} | Variants: {len(variants)}")

        suite_task_type = task_name
        if has_folder and task_folder and os.path.isdir(task_folder):
            st = get_task_type_from_template(task_folder)
            if st:
                suite_task_type = st
                log_info(f"[ROLLOUT] suite_task_type from template: {suite_task_type!r} (folder={task_name!r})")

        agent = create_agent(
            agent_type=agent_type,
            model_name=model_name,
            llm_base_url=llm_base_url,
            api_key=api_key,
            planner_runtime_conf=planner_runtime_conf,
            executor_runtime_conf=executor_runtime_conf,
            executor_llm_base_url=executor_llm_base_url,
            executor_model_name=executor_model_name,
            executor_agent_class=executor_agent_class,
            raw_llm_log_path=raw_llm_log_path,
            **kwargs,
        )

        
        if uni_max_step is not None and uni_max_step > 0:
            base_max_step = int(uni_max_step)
            log_info(f"[ROLLOUT] Using uni_max_step={base_max_step} (skipping server task_complexity)")
        else:
            try:
                task_complexity = float(
                    client.get_task_complexity(
                        task_type=suite_task_type, task_idx=DEFAULT_TASK_IDX
                    )
                )
            except Exception as e:
                log_error(
                    f"[ROLLOUT] get_task_complexity failed for {suite_task_type!r}: {e}; using fallback 5.0"
                )
                task_complexity = 5.0
            base_max_step = int(task_complexity * 10)
            log_info(f"[ROLLOUT] base_max_step={base_max_step} (from task_complexity={task_complexity} * 10)")

        for v in variants:
            vid = int(v["variant_id"])
            task_goal = str(v.get("task_goal") or "")

            variant_folder = f"{task_name}_v{vid}"
            traj_logger = _setup_rollout_traj_logger(log_file_root, variant_folder, force_restart)
            if traj_logger is None:
                continue

            _raw_llm_log = raw_llm_log_path or os.path.join(traj_logger.log_file_dir, "model_raw.log")
            if hasattr(agent, "set_raw_llm_log_path"):
                agent.set_raw_llm_log_path(_raw_llm_log)

            
            task_id = 0

            
            if hasattr(agent, "reset"):
                try:
                    log_info(f"🔄 [ROLLOUT] Resetting agent state before variant {vid}")
                    agent.reset()
                except Exception as e:
                    log_error(f"⚠️ [ROLLOUT] Failed to reset agent before variant {vid}: {e}")

            # Tracks whether _execute_task_with_agent ran to completion (and
            # therefore already wrote a score). If anything before/inside the
            # call raises, the except branch will run _force_log_score so the
            # variant's traj.json is guaranteed to carry a `score` field
            # (env-computed when possible, falling back to 0.0 with a
            # diagnostic error_reason).
            inner_score_logged = False
            try:
                log_task_start(task_name, task_id, task_goal if task_goal else "(empty goal from template; may rely on env goal)")

                
                if has_folder and task_folder and os.path.isdir(task_folder):
                    log_info(f"✅ BRANCH: [ROLLOUT] Initializing variant {vid} from folder")
                    initialize_task_variant_from_folder(client, task_name, task_folder, vid)
                    
                    if not task_goal:
                        log_info(f"✅ BRANCH: [ROLLOUT] task_goal is empty, fetching from env")
                        try:
                            task_goal = client.get_task_goal(
                                task_type=suite_task_type, task_idx=DEFAULT_TASK_IDX
                            )
                        except Exception:
                            pass
                else:
                    log_info(f"✅ BRANCH: [ROLLOUT] Initializing variant {vid} with default suite init (legacy)")
                    # legacy
                    client.initialize_task(task_type=task_name, task_idx=DEFAULT_TASK_IDX)

                _ = _execute_task_with_agent(
                    client=client,
                    agent=agent,
                    task_name=variant_folder,  
                    task_id=task_id,
                    task_goal=task_goal,
                    max_step=base_max_step,
                    traj_logger=traj_logger,
                    write_score=True,   
                    score_task_type=suite_task_type,  
                )
                inner_score_logged = True
                log_task_end(task_name, task_id, score=None)

            except Exception as e:
                log_error(f"[ROLLOUT] Error in {task_name} vid={vid}: {e}")
                traceback.print_exc()
                if not inner_score_logged:
                    _force_log_score(
                        client=client,
                        traj_logger=traj_logger,
                        task_id=task_id,
                        score_task_type=suite_task_type,
                        outer_exc=e,
                        extra_reason=f"rollout_outer_exception_before_inner_score(vid={vid})",
                    )
                if _is_connection_failure(e):
                    if not _wait_for_host_recovery(
                        client, label=f"[ROLLOUT] {task_name}_v{vid}"
                    ):
                        log_error(
                            f"[ROLLOUT] Aborting worker after infra failure on {task_name}_v{vid}. "
                            f"Skipping the remaining {len(variants) - (variants.index(v) + 1)} variant(s) "
                            f"of this task and all downstream tasks to avoid spurious 0.0 scores."
                        )
                        return
                    # Recovered; continue with the next variant. The current
                    # variant's traj.json is already finalized with whatever
                    # state _execute_task_with_agent flushed, but at least
                    # subsequent variants/tasks will be attempted on a live env.
                    log_info(
                        f"[ROLLOUT] {task_name}_v{vid}: env recovered; continuing with next variant."
                    )
            finally:
                # Best-effort cleanup; if the host is already down these no-op.
                try:
                    client.tear_down_task(task_type=suite_task_type, task_idx=DEFAULT_TASK_IDX)
                except Exception:
                    pass
                try:
                    client.reset(go_home=True)
                except Exception:
                    pass
                if hasattr(agent, "reset"):
                    try:
                        agent.reset()
                    except Exception:
                        pass


# CLI

def parse_args():
    parser = argparse.ArgumentParser(description="Android World unified runner (eval + rollout)")

    # Agent
    parser.add_argument("--agent_type", choices=("structured_memory_agent", "grounding"), default="structured_memory_agent")
    parser.add_argument("--model_name", type=str, default="gpt-5.2-2025-12-11")
    parser.add_argument("--llm_base_url", type=str, required=True)
    parser.set_defaults(api_key=os.environ.get("API_KEY") or "empty")

    # Executor (for memory agents)
    parser.add_argument("--executor_llm_base_url", type=str, default=None)
    parser.add_argument("--executor_model_name", type=str, default=None)
    parser.add_argument("--executor_agent_class", type=str, default="grounding")

    # Task selection
    parser.add_argument("--tasks", nargs="+", default=None, help="Task names. Omit to run the full suite.")
    parser.add_argument("--max_round", type=int, default=100)

    # Env
    parser.add_argument("--aw_host", type=str, default="http://localhost:6000")
    parser.add_argument("--log_file_root", type=str, default="./traj_logs")
    parser.add_argument(
        "--raw_llm_log",
        type=str,
        default=None,
        help="Append planner/executor raw completions here (plain text). If unset, eval/rollout use each traj dir's model_raw.log.",
    )
    parser.add_argument("--force_restart", action="store_true")

    # Rollout configs
    parser.add_argument("--rollout_mode", action="store_true", help="legacy rollout_mode (use rollout_data_path)")
    parser.add_argument("--rollout_data_path", type=str, default=None, help="jsonl path for legacy rollout")
    parser.add_argument("--task_folder_root", type=str, default=None, help="if provided and exists, use folder-based rollout")
    parser.add_argument("--variant_ids", type=int, nargs="+", default=None, help="run only these variant_ids in rollout")

    # Planner runtime params
    parser.add_argument("--planner_temperature", type=float, default=0.0)
    parser.add_argument("--planner_max_tokens", type=int, default=2048)
    parser.add_argument("--planner_history_n_images", type=int, default=3)
    parser.add_argument("--planner_history_n_thinkings", type=int, default=-1)
    parser.add_argument("--planner_top_p", type=float, default=0.9)
    parser.add_argument("--planner_top_k", type=int, default=-1)
    parser.add_argument("--planner_max_pixels", type=int, default=16384 * 28 * 28)
    parser.add_argument("--planner_min_pixels", type=int, default=100 * 28 * 28)

    # Executor runtime params
    parser.add_argument("--executor_temperature", type=float, default=0.0)
    parser.add_argument("--executor_max_tokens", type=int, default=512)
    parser.add_argument("--executor_min_pixels", type=int, default=3136)
    parser.add_argument("--executor_max_pixels", type=int, default=4096 * 2160)

    if any(arg.split("=")[0] in {"--api_key", "--api-key"} for arg in sys.argv[1:]):
        parser.error("Supply the planner credential through the API_KEY environment variable")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    log_section("Android World Agent Execution")
    log_info(f"Agent Type: {args.agent_type}")
    log_info(f"Model Name: {args.model_name}")
    log_info(f"LLM Base URL: {args.llm_base_url}")
    log_info(f"Trajectory Log Root: {args.log_file_root}")
    log_info(f"Tasks: {args.tasks if args.tasks else 'All'}")
    log_info(f"Max steps cap (max_round): {args.max_round}")
    log_info(f"Android World Host: {args.aw_host}")
    log_info(f"Force Restart: {args.force_restart}")
    log_info(f"rollout_mode (legacy): {args.rollout_mode}")
    log_info(f"task_folder_root: {args.task_folder_root}")
    log_info(f"variant_ids: {args.variant_ids}")
    log_info(f"raw_llm_log: {args.raw_llm_log or '(default: per-traj model_raw.log)'}")
    log_separator()

    # legacy rollout data
    task2goal: Dict[str, List[str]] = {}
    if args.rollout_mode and args.rollout_data_path:
        log_info(f"Loading rollout data from: {args.rollout_data_path}")
        with open(args.rollout_data_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                task_data = json.loads(line)
                name = task_data["task_template_name"]
                goals = task_data["imitating_tasks"]
                task2goal[name] = goals
        log_info(f"Loaded legacy rollout tasks: {len(task2goal)}")

    planner_runtime_conf = {
        "history_n_images": args.planner_history_n_images,
        "history_n": args.planner_history_n_images,
        "history_length": args.planner_history_n_images,
        "history_n_thinkings": args.planner_history_n_thinkings,
        "temperature": args.planner_temperature,
        "max_tokens": args.planner_max_tokens,
        "top_p": args.planner_top_p,
        "top_k": args.planner_top_k,
        "max_pixels": args.planner_max_pixels,
        "min_pixels": args.planner_min_pixels,
    }

    executor_runtime_conf = {
        "temperature": args.executor_temperature,
        "max_tokens": args.executor_max_tokens,
        "min_pixels": args.executor_min_pixels,
        "max_pixels": args.executor_max_pixels,
    }

    run_agent(
        agent_type=args.agent_type,
        model_name=args.model_name,
        llm_base_url=args.llm_base_url,
        log_file_root=args.log_file_root,
        tasks=args.tasks,
        uni_max_step=args.max_round,
        url=args.aw_host,
        api_key=args.api_key,
        rollout_mode=args.rollout_mode,
        rollout_task2goal=task2goal if task2goal else None,
        planner_runtime_conf=planner_runtime_conf,
        executor_runtime_conf=executor_runtime_conf,
        force_restart=args.force_restart,
        task_folder_root=args.task_folder_root,
        variant_ids=args.variant_ids,
        executor_llm_base_url=args.executor_llm_base_url,
        executor_model_name=args.executor_model_name,
        executor_agent_class=args.executor_agent_class,
        raw_llm_log_path=args.raw_llm_log,
    )


if __name__ == "__main__":
    main()
