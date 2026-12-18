"""Evaluate a vision agent on the DataScope online benchmark."""

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from io import BytesIO
from pathlib import Path

from datascope.client import Environment, validate_url
from datascope.templates import DEFAULT_VERSION, TASKS, VERSIONS, canonical
from scripts.summarize import summarize


def make_agent(args):
    from agents import AGENT_CONFIGS
    from multi_agents import MULTI_AGENTS_CONFIGS

    configs = {**AGENT_CONFIGS, **MULTI_AGENTS_CONFIGS}
    config = configs[args.agent]
    key = os.getenv("DATASCOPE_MODEL_API_KEY")
    if config["needs_api_key"] and not key:
        raise ValueError("Set DATASCOPE_MODEL_API_KEY for this adapter")
    if args.agent == "jt_planner_executor":
        if not (args.executor_agent and args.executor_model and args.executor_url):
            raise ValueError("Provide --executor-agent, --executor-model and --executor-url")
        if AGENT_CONFIGS[args.executor_agent]["needs_api_key"] and not os.getenv(
            "EXECUTOR_API_KEY"
        ):
            raise ValueError("Set EXECUTOR_API_KEY for the executor")
        return config["class"](
            planner_llm_base_url=args.base_url,
            planner_model_name=args.model,
            api_key=key,
            executor_llm_base_url=validate_url(args.executor_url),
            executor_model_name=args.executor_model,
            executor_agent_class=args.executor_agent,
        )
    return config["class"](
        model_name=args.model, llm_base_url=args.base_url, api_key=key or "empty"
    )


def run_tasks(host, tasks, args):
    from PIL import Image

    from scripts.traj_log import TrajLogger

    env = Environment(host)
    for name in tasks:
        agent = make_agent(args)
        log = TrajLogger(str(args.output), name)
        with env.episode(name, args.version, args.language) as instruction:
            budget = args.max_steps or env.budget()
            print(f"Running {name} ({budget} steps maximum)", flush=True)
            for step in range(1, budget + 1):
                pixels = env.screenshot()
                prediction, action = agent.predict(
                    instruction, {"screenshot": pixels, "accessibility_tree": None}
                )
                if (
                    not prediction
                    or not isinstance(action, dict)
                    or action.get("action_type") in (None, "error_env")
                ):
                    raise RuntimeError(f"Agent prediction failed for {name} at step {step}")
                with Image.open(BytesIO(pixels)) as screenshot:
                    log.log_traj(name, 0, instruction, step, prediction, action, screenshot)
                env.execute(action)
                if action["action_type"] == "answer":
                    break
            scores = env.score()
            log.log_score(0, scores["app_jaccard"], all_scores=scores)
            print(f"{name}  {scores['app_jaccard']:.4f}", flush=True)


def main():
    single = ("qwen25vl", "qwen25vl_custom", "uitars15", "uitars15_doubao", "uivenus")
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--list", action="store_true", help="List all task names and exit")
    parser.add_argument(
        "--tasks", nargs="+", help="Task names separated by spaces or commas (default: all 32)"
    )
    parser.add_argument(
        "--version",
        choices=VERSIONS,
        default=DEFAULT_VERSION,
        help="Template version (default: %(default)s)",
    )
    parser.add_argument(
        "--language", choices=("en", "zh"), default="en", help="Goal language (default: en)"
    )
    parser.add_argument(
        "--host",
        action="append",
        help="Environment URL, repeat for separate devices (default: DATASCOPE_HOST)",
    )
    parser.add_argument("--agent", choices=(*single, "jt_planner_executor"), default="qwen25vl")
    parser.add_argument(
        "--model", default=os.getenv("MODEL_NAME"), help="Model ID (default: MODEL_NAME)"
    )
    parser.add_argument(
        "--base-url", default=os.getenv("LLM_BASE_URL"), help="Model API (default: LLM_BASE_URL)"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("logs") / datetime.now().strftime("%Y%m%d-%H%M%S-%f"),
        help="New run directory",
    )
    parser.add_argument("--max-steps", type=int, help="Override the per-task step limit")
    parser.add_argument("--executor-agent", choices=(*single, "grounding"))
    parser.add_argument("--executor-model")
    parser.add_argument("--executor-url")
    if any(
        "api-key" in flag.replace("_", "-").lower() for flag in sys.argv[1:] if flag.startswith("-")
    ):
        parser.error("Use environment variables for credentials")
    args = parser.parse_args()
    if args.list:
        print("\n".join(TASKS))
        return
    hosts = args.host or [os.getenv("DATASCOPE_HOST")]
    if not all(hosts) or not args.model or not args.base_url:
        parser.error(
            "Set DATASCOPE_HOST, MODEL_NAME and LLM_BASE_URL or pass the corresponding flags"
        )
    hosts = [validate_url(host) for host in hosts]
    args.base_url = validate_url(args.base_url)
    if len(set(hosts)) != len(hosts):
        parser.error("Each host must point to a separate device")
    if args.max_steps is not None and args.max_steps < 1:
        parser.error("--max-steps must be positive")
    tasks = (
        [canonical(name.strip()) for item in args.tasks for name in item.split(",")]
        if args.tasks
        else list(TASKS)
    )
    if len(set(tasks)) != len(tasks):
        parser.error("Duplicate task names")
    manifest = dict(
        tasks=tasks,
        version=args.version,
        language=args.language,
        agent=args.agent,
        model=args.model,
        max_steps=args.max_steps,
        devices=min(len(tasks), len(hosts)),
    )
    if args.agent == "jt_planner_executor":
        manifest.update(executor_agent=args.executor_agent, executor_model=args.executor_model)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "run.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Run directory  {args.output}", flush=True)
    with ThreadPoolExecutor(max_workers=manifest["devices"]) as pool:
        jobs = [
            pool.submit(run_tasks, host, tasks[i :: len(hosts)], args)
            for i, host in enumerate(hosts[: len(tasks)])
        ]
        for job in jobs:
            job.result()
    summarize(args.output)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, FileExistsError, OSError) as error:
        raise SystemExit(str(error)) from None
