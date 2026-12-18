"""Check all bundled templates, optionally followed by a live, model-free episode."""

import argparse

from datascope.client import Environment
from datascope.rules.dispatch import cascade_validate_dc_task_template
from datascope.templates import (
    DEFAULT_VERSION,
    TASKS,
    VERSIONS,
    goal,
    parameters,
    read_template,
)


def check_templates():
    if len(TASKS) != 32:
        raise ValueError("Expected 32 task types")
    for version in VERSIONS:
        for task in TASKS:
            results = cascade_validate_dc_task_template(read_template(task, version))
            if set(results) != {1} or results[1]:
                raise ValueError(f"{version}/{task} failed validation. {results}")
            parameters(task, version)
            goal(task, version, "zh")
        print(f"{version}  {len(TASKS)} templates passed")
    return set(TASKS)


def smoke_test(host):
    env = Environment(host)
    with env.episode("SmsWorkPlanToMarkorTodo", DEFAULT_VERSION, "en"):
        env.screenshot()
        env.execute({"action_type": "wait"})
        scores = env.score()
        print(
            f"English goal, screenshot, wait action and scoring passed. Score {scores['app_jaccard']}"
        )
    print("Test episode closed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--host", help=f"Reset an isolated environment and run a live {DEFAULT_VERSION} check"
    )
    args = parser.parse_args()
    check_templates()
    if args.host:
        smoke_test(args.host)
