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

"""Run a DOMES-UI agent against an AndroidWorld Docker environment.

Start the environment server first, then point --aw_host at it.
Read the planner credential from the API_KEY environment variable."""

import random
import numpy as np


random.seed(42)
np.random.seed(42)

import argparse
import sys
import json
import time
import traceback
import os
import hashlib
import shutil
import requests
from agents import AGENT_CONFIGS, _get_agent_class
from multi_agents import MULTI_AGENTS_CONFIGS
from android_world.env import json_action
from typing import List, Dict

DEFAULT_TASK_IDX = 0
FINISHED = "finished"
WAIT = "wait"
ENV_FAIL = "error_env"
ANSWER= "answer"

from scripts.traj_log import TrajLogger
from scripts.aw_utils import reset_environment, wait_for_health

from scripts.client import (
    AndroidEnvClient,
    numpy_to_pil,
    scan_finished_tasks,
)

# Logging utilities
def log_separator(char="=", width=80):
    print(char * width, flush=True)

def log_section(title: str, char="=", width=80):
    print("", flush=True)
    log_separator(char, width)
    print(f"  {title}", flush=True)
    log_separator(char, width)

def _log_with_timestamp(msg: str, prefix: str):
    """Helper to print message with timestamp."""
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"{prefix} [{timestamp}] {msg}", flush=True)

def log_info(msg: str):
    _log_with_timestamp(msg, "[INFO]")

def log_debug(msg: str):
    _log_with_timestamp(msg, "[DEBUG]")

def log_error(msg: str):
    _log_with_timestamp(msg, "[ERROR]")

def log_task_start(task_name: str, task_idx: int, task_goal: str):
    log_separator("=")
    log_info(f"Starting Task: {task_name} (Index: {task_idx})")
    log_info(f"Goal: {task_goal}")
    log_separator("-")

def log_task_end(task_name: str, task_idx: int, score: float = None):
    log_separator("-")
    score_str = f" | Score: {score:.2f}" if score is not None else ""
    log_info(f"Task Completed: {task_name} (Index: {task_idx}){score_str}")
    log_separator("=")
    print("", flush=True)

def get_planner_prompt(agent_type: str):
    if agent_type == "structured_memory_agent":
        from multi_agents.structured_memory_agent import PLAN_PROMPT_TEMPLATE
        return PLAN_PROMPT_TEMPLATE
    return None


def check_resume_info(log_file_root: str, task_name: str, num_tasks: int) -> dict:
    """Check if task should resume from checkpoint."""
    task_log_dir = os.path.join(log_file_root, task_name)
    traj_file = os.path.join(task_log_dir, "traj.json")
    
    if not os.path.exists(traj_file):
        return {'should_resume': False, 'start_idx': 0}
    
    try:
        with open(traj_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        completed_count = 0
        for task_id in sorted(data.keys(), key=int):
            if 'score' in data[task_id]:
                completed_count += 1
        
        if completed_count < num_tasks:
            return {'should_resume': True, 'start_idx': completed_count}
        else:
            return {'should_resume': False, 'start_idx': 0}
    except Exception as e:
        log_error(f"Error checking resume info: {e}")
        return {'should_resume': False, 'start_idx': 0}

def is_screenshot_stable(
    client: AndroidEnvClient,
    max_wait_time: float = 5.0,
    check_interval: float = 0.5,
    stability_threshold: int = 3,
) -> bool:
    """Check if screenshot is stable by comparing consecutive screenshots."""
    start_time = time.time()
    last_screenshot_hash = None
    stable_count = 0

    while time.time() - start_time < max_wait_time:
        try:
            screenshot = client.get_screenshot(wait_to_stabilize=False)
            screenshot_bytes = screenshot.tobytes()
            current_hash = hashlib.md5(screenshot_bytes).hexdigest()

            if current_hash == last_screenshot_hash:
                stable_count += 1
                if stable_count >= stability_threshold:
                    log_debug(f"UI stabilized after {stable_count} checks")
                    return True
            else:
                stable_count = 0
                if last_screenshot_hash is not None:
                    log_debug(f"UI changed (hash: ...{current_hash[-6:]}). Resetting stable count.")

            last_screenshot_hash = current_hash
        except Exception as e:
            log_debug(f"Warning: Failed to get screenshot during stability check: {e}")
            stable_count = 0
        time.sleep(check_interval)

    return False

def create_agent(agent_type: str, 
                 model_name: str, 
                 llm_base_url: str, 
                 api_key: str = None,
                 **kwargs):
    config = AGENT_CONFIGS.get(agent_type) or MULTI_AGENTS_CONFIGS.get(agent_type)
    if not config:
        raise ValueError(f"unsupported agent type: {agent_type}")

    agent_class = config["class"] or _get_agent_class(agent_type)

    if agent_type == "structured_memory_agent":
        log_debug(f"Planner runtime config: {kwargs['planner_runtime_conf']}")
        log_debug(f"Executor runtime config: {kwargs['executor_runtime_conf']}")

        return agent_class(
            planner_llm_base_url=llm_base_url,
            planner_model_name=model_name,
            executor_llm_base_url=kwargs["executor_llm_base_url"],
            executor_model_name=kwargs["executor_model_name"],
            executor_agent_class=kwargs["executor_agent_class"],
            api_key=api_key,
            planner_runtime_conf=kwargs["planner_runtime_conf"],
            executor_runtime_conf=kwargs["executor_runtime_conf"],
        )

    runtime_conf = kwargs.get("runtime_conf", {
        "history_n_images": 3,
        "history_n_thinkings": -1,
        "max_pixels": 16384*28*28,
        "min_pixels": 100*28*28,
        "temperature": 0.0,
        "top_k": -1,
        "top_p": 0.9,
        "max_tokens": 2048,
    })
    
    return agent_class(
        llm_base_url=llm_base_url,
        model_name=model_name,
        runtime_conf=runtime_conf,
    )

def run_agent(agent_type: str, 
         model_name: str, 
         llm_base_url: str, 
         log_file_root: str, 
         tasks: list[str] | None, 
         uni_max_step: int = -1, 
         url: str = "http://localhost:6000", 
         api_key: str = None, 
         rollout_mode: bool = False,
         rollout_task2goal: Dict[str, str] = None,
         planner_runtime_conf: dict = None,
         executor_runtime_conf: dict = None,
         force_restart: bool = False,
         **kwargs):     
    """main function, running the specified agent"""

    if agent_type not in MULTI_AGENTS_CONFIGS and agent_type not in AGENT_CONFIGS:
        raise ValueError(f"Unsupported agent types: {agent_type}")

    log_section("Initializing Android World Environment")
    
    client = AndroidEnvClient(url)

    log_info("Checking environment health...")
    
    if not wait_for_health(client, timeout_minutes=10):
        log_error("environment health check timed out; the container or port forward may be down")
        raise RuntimeError("Environment health check timeout. Container may not be running or SSH tunnel may be broken.")
    log_info("Environment is healthy ✓")

    log_info("Resetting environment...")
    reset_environment(client)

    log_section("Loading Task List")
    
    task_list = tasks if tasks is not None else client.get_suite_task_list(max_index=-1)
    log_info(f"Total tasks: {len(task_list)}")

    if force_restart:
        log_info("Force restart: ignoring completed tasks")
        finished_task_list = []
    else:
        finished_task_list = scan_finished_tasks(log_file_root)
        log_info(f"Completed: {len(finished_task_list)}/{len(task_list)} tasks")

    log_info("Reinitializing suite...")
    client.reinitialize_suite(n_task_combinations=1)

    # Save planner prompt if available
    planner_prompt = get_planner_prompt(agent_type)
    if planner_prompt is not None:
        os.makedirs(log_file_root, exist_ok=True)
        prompt_file_path = os.path.join(log_file_root, "prompt.py")
        if not os.path.exists(prompt_file_path):
            from datetime import datetime
            with open(prompt_file_path, "w", encoding="utf-8") as f:
                f.write(f'"""Planner prompt\nGenerated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}\n')
                f.write(f'Agent: {agent_type}\n"""\n\nPLANNER_PROMPT = """{planner_prompt}"""\n')
            log_info(f"Saved prompt to {prompt_file_path}")

    log_section("Starting Task Execution")
    
    for task_idx_outer, task_name in enumerate(task_list):
        log_info(f"[Progress] Starting task {task_idx_outer + 1}/{len(task_list)}: {task_name}")
        if rollout_mode:
            if task_name not in rollout_task2goal:
                log_info(f"Skipping {task_name}: not in rollout_task2goal")
                continue
            num_tasks = len(rollout_task2goal[task_name])
        else:
            num_tasks = 1

        if not force_restart and task_name in finished_task_list:
            log_info(f"Skipping completed task: {task_name}")
            continue

        log_section(f"Processing Task: {task_name}")

        # Handle checkpoint/resume logic
        log_dir = os.path.join(log_file_root, task_name)
        if force_restart:
            if os.path.exists(log_dir):
                log_info(f"Force restart: cleaning {log_dir}")
                shutil.rmtree(log_dir)
            traj_logger = TrajLogger(log_file_root, task_name)
            start_idx = 0
        else:
            resume_info = check_resume_info(log_file_root, task_name, num_tasks)
            if resume_info['should_resume']:
                log_info(f"Resuming from instance {resume_info['start_idx']}")
                traj_logger = TrajLogger(log_file_root, task_name, resume=True)
                start_idx = resume_info['start_idx']
            else:
                if os.path.exists(log_dir):
                    shutil.rmtree(log_dir)
                traj_logger = TrajLogger(log_file_root, task_name)
                start_idx = 0
        
        # Create agent once per task_name, reuse across all tasks of this type
        agent = create_agent(agent_type, model_name, llm_base_url, api_key, 
                            planner_runtime_conf=planner_runtime_conf,
                            executor_runtime_conf=executor_runtime_conf,
                            **kwargs)

        for cur_idx in range(start_idx, num_tasks):
            task_idx = cur_idx if rollout_mode else DEFAULT_TASK_IDX
            
            if hasattr(agent, 'set_message_logger'):
                agent.set_message_logger(log_file_root, task_name, task_idx)
            
            task_complexity = client.get_task_complexity(task_type=task_name, task_idx=task_idx)
            max_step = max(uni_max_step, int(task_complexity * 10)) if uni_max_step != -1 else int(task_complexity * 10)
            log_info(f"Max steps: {max_step} (complexity: {task_complexity})")

            task_goal = rollout_task2goal[task_name][cur_idx] if rollout_mode else client.get_task_goal(task_type=task_name, task_idx=task_idx)
            
            log_task_start(task_name, cur_idx, task_goal)

            # Reset agent state
            if hasattr(agent, 'reset'):
                try:
                    agent.reset()
                    log_debug("Agent reset")
                except Exception as e:
                    log_error(f"Agent reset failed: {e}")

            try:
                log_info("Initializing task...")
                client.initialize_task(task_type=task_name, task_idx=task_idx)
                
                step = 0
                while True:
                    step += 1
                    log_info(f"Step {step}/{max_step}")
                    
                    screenshot = client.get_screenshot(wait_to_stabilize=True)
                    pil_image = numpy_to_pil(screenshot)
                    obs = {"screenshot": pil_image, "accessibility_tree": None}

                    result = agent.predict(task_goal, obs)
                    
                    # Parse agent result
                    if isinstance(result, tuple):
                        prediction, action = result[0], result[1] if len(result) > 1 else None
                        memory = result[2] if len(result) > 2 else None
                        memory_actions = result[3] if len(result) > 3 else None
                    else:
                        prediction, action, memory, memory_actions = result, None, None, None

                    # Get screenshot for logging (prefer agent's internal screenshot)
                    screenshot_for_logging = (agent.get_current_screenshot() 
                                            if hasattr(agent, 'get_current_screenshot') 
                                            else None) or pil_image

                    if prediction is None:
                        log_error(f"Prediction failed at step {step}")
                        traj_logger.log_traj(task_name, cur_idx, task_goal, step, "prediction_failed", action, screenshot_for_logging, memory=memory, memory_actions=memory_actions)
                        break
                    
                    action_type = action.get("action_type")
                    log_info(f"Action: {action_type}")
                    
                    log_params = (task_name, cur_idx, task_goal, step, prediction, action, screenshot_for_logging, memory, memory_actions)
                    
                    # Terminal actions
                    if action_type in [ENV_FAIL, FINISHED] or (action_type == "status" and action.get("goal_status") == "complete"):
                        traj_logger.log_traj(*log_params)
                        break
                    elif action_type == ANSWER:
                        client.execute_action(json_action.JSONAction(**action))
                        traj_logger.log_traj(*log_params)
                        break
                    
                    # Regular action execution
                    try:
                        # Normalize action parameters
                        if "x" in action and action["x"] is not None:
                            action["x"] = int(action["x"])
                        if "y" in action and action["y"] is not None:
                            action["y"] = int(action["y"])
                        if "direction" in action and action["direction"] is not None:
                            action["direction"] = str(action["direction"]).lower()
                        
                        client.execute_action(json_action.JSONAction(**action), timeout=20.0)
                        is_screenshot_stable(client)
                    except requests.exceptions.Timeout as e:
                        log_error(f"Action timeout: {action_type}")
                        traceback.print_exc()
                    except Exception as e:
                        log_error(f"Action error: {e}")
                        traceback.print_exc()
                    
                    traj_logger.log_traj(*log_params)
                    
                    if step >= max_step:
                        log_info(f"Reached max step limit ({max_step}), terminating task")
                        break

                # Score and log
                if rollout_mode:
                    task_score, error_reason, all_scores, scope = -1.0, None, None, None
                else:
                    task_score, error_reason, all_scores, scope = client.get_task_score(
                        task_type=task_name, task_idx=task_idx
                    )
                
                traj_logger.log_score(
                    task_id=task_idx,
                    score=task_score,
                    error_reason=error_reason,
                    all_scores=all_scores,
                    scope=scope,
                )
                log_task_end(task_name, cur_idx, task_score if not rollout_mode else None)

            except Exception as e: 
                log_error(f"Task error: {e}")
                traceback.print_exc()
            finally:
                # Cleanup: teardown, reset environment, reset agent
                try:
                    client.tear_down_task(task_type=task_name, task_idx=task_idx)
                    client.reset(go_home=True)
                except Exception as e:
                    log_debug(f"Cleanup error: {e}")
                
                if hasattr(agent, 'reset'):
                    try:
                        agent.reset()
                    except Exception as e:
                        log_error(f"Agent reset error: {e}")

    # client.close()

def parse_args():
    parser = argparse.ArgumentParser(description="Run DOMES-UI against an AndroidWorld Docker environment.") 
    
    parser.add_argument("--agent_type", choices=("structured_memory_agent", "grounding"), default="structured_memory_agent", help="the agent type")
    parser.add_argument("--model_name", type=str, default="gpt-5.2-2025-12-11", help="Planner model name")
    parser.add_argument("--llm_base_url", type=str)
    parser.set_defaults(api_key=os.environ.get("API_KEY") or "empty")
    parser.add_argument("--log_file_root", type=str, default="./traj_logs")
    parser.add_argument("--tasks", nargs="+", default=None, help="Task names. Omit to run the full suite.")
    parser.add_argument("--max_round", type=int, default=-1, help="max steps; -1 uses the task default")
    parser.add_argument("--force_restart", action="store_true", help="whether to force restart, ignore the trajectory checkpoint, the old trajectory will be deleted")
    parser.add_argument("--aw_host", type=str, default="http://localhost:6000", help="Android World Docker host")
    parser.add_argument("--executor_llm_base_url", type=str, default=None, help="Executor LLM URL")
    parser.add_argument("--executor_model_name", type=str, default=None, help="Executor model name")
    parser.add_argument("--executor_agent_class", type=str, default="grounding", help="Grounding executor class (grounding).")
    parser.add_argument("--rollout_mode", action="store_true", help="whether to use rollout mode")
    parser.add_argument("--rollout_data_path", type=str, default=None, help="jsonl path mapping tasks to goals in rollout mode")
    
    # Runtime params settings - Planner
    parser.add_argument("--planner_temperature", type=float, default=0.0, help="Planner temperature parameter")
    parser.add_argument("--planner_max_tokens", type=int, default=2048, help="Planner maximum number of tokens")
    parser.add_argument("--planner_history_n_images", type=int, default=3, help="Planner history number of images")
    parser.add_argument("--planner_history_n_thinkings", type=int, default=-1, help="Planner thinking history number")
    parser.add_argument("--planner_top_p", type=float, default=0.9, help="Planner top_p parameter")
    parser.add_argument("--planner_top_k", type=int, default=-1, help="Planner top_k parameter")
    parser.add_argument("--planner_max_pixels", type=int, default=16384 * 28 * 28, help="Planner maximum number of pixels")
    parser.add_argument("--planner_min_pixels", type=int, default=100 * 28 * 28, help="Planner minimal number of pixels")
    
    # Runtime params settings - Executor
    parser.add_argument("--executor_temperature", type=float, default=0.0, help="Executor temperature parameter")
    parser.add_argument("--executor_max_tokens", type=int, default=512, help="Executor maximum number of tokens")
    parser.add_argument("--executor_min_pixels", type=int, default=3136, help="Executor minimal number of pixels")
    parser.add_argument("--executor_max_pixels", type=int, default=4096 * 2160, help="Executor maximum number of pixels")

    if any(arg.split("=")[0] in {"--api_key", "--api-key"} for arg in sys.argv[1:]):
        parser.error("Supply the planner credential through the API_KEY environment variable")
    args = parser.parse_args()
    return args

if __name__ == "__main__":
    args = parse_args()
    
    log_section("Android World Agent Execution")
    # Display key parameters in a compact format
    tasks_str = ', '.join(args.tasks) if args.tasks else 'All tasks'
    log_info(f"Agent: {args.agent_type} | Model: {args.model_name} | Tasks: {tasks_str} | Max Rounds: {args.max_round} | Log Root: {args.log_file_root}")
    if args.executor_model_name:
        log_info(f"Executor: {args.executor_model_name} ({args.executor_agent_class})")
    if args.rollout_mode:
        log_info(f"Rollout Mode: ON | Data Path: {args.rollout_data_path}")
    log_separator()
    
    # Load rollout data if needed
    task2goal = {}
    if args.rollout_mode:
        with open(args.rollout_data_path, "r") as f:
            for line in f:
                task_data = json.loads(line)
                task2goal[task_data["task_template_name"]] = task_data["imitating_tasks"]

    # Build runtime config dictionaries
    planner_runtime_conf = {
        "history_n_images": args.planner_history_n_images,
        "history_n_thinkings": args.planner_history_n_thinkings,
        "temperature": args.planner_temperature,
        "max_tokens": args.planner_max_tokens,
        "max_pixels": args.planner_max_pixels,
        "min_pixels": args.planner_min_pixels,
    }
    
    executor_runtime_conf = {
        "temperature": args.executor_temperature,
        "max_tokens": args.executor_max_tokens,
        "min_pixels": args.executor_min_pixels,
        "max_pixels": args.executor_max_pixels,
    }
    
    run_kwargs = {
        "executor_llm_base_url": args.executor_llm_base_url,
        "executor_model_name": args.executor_model_name,
        "executor_agent_class": args.executor_agent_class,
        "rollout_mode": args.rollout_mode,
        "rollout_task2goal": task2goal,
        "planner_runtime_conf": planner_runtime_conf,
        "executor_runtime_conf": executor_runtime_conf,
        "force_restart": args.force_restart,
    }

    run_agent(args.agent_type, args.model_name, args.llm_base_url, args.log_file_root, 
         args.tasks, args.max_round, args.aw_host, args.api_key, **run_kwargs)
