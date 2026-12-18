"""Versioned public task catalog and server-side evaluation parameters."""

import json
from pathlib import Path

from .rules.dispatch import enrich_dc_task_template, list_registered_task_types

VERSIONS = ("DC_v0", "DC_v1", "DC_v2", "DC_v3")
DEFAULT_VERSION = "DC_v3"
ROOT = Path(__file__).resolve().parent.parent / "task_imitation"
TASKS = tuple(list_registered_task_types())


def canonical(name):
    name = name.removesuffix("_1")
    if name not in TASKS:
        raise ValueError(f"Unknown task {name!r}. Use --list to see the available names.")
    return name


def folders(version):
    if version not in VERSIONS:
        raise ValueError(f"Unknown version {version!r}")
    paths = (ROOT / version).glob("*/task_template.json")
    result = {}
    for path in sorted(paths):
        name = canonical(path.parent.name)
        if name in result:
            raise ValueError(f"Duplicate task {name} in {version}")
        result[name] = path
    if set(result) != set(TASKS):
        raise ValueError(
            f"Incomplete catalog in {version}. Missing {sorted(set(TASKS) - set(result))}"
        )
    return result


def read_template(name, version=DEFAULT_VERSION):
    name = canonical(name)
    path = folders(version)[name]
    data = json.loads(path.read_text(encoding="utf-8"))
    if canonical(data["task_type"]) != name or [v["variant_id"] for v in data["variants"]] != [1]:
        raise ValueError(f"Invalid task name or variant in {path}")
    return data


def goal(name, version=DEFAULT_VERSION, language="en"):
    field = {"en": "task_goal", "zh": "cn_task_goal"}[language]
    value = read_template(name, version)["variants"][0][field].strip()
    if not value:
        raise ValueError(f"Missing {language} goal for {name}")
    return value


def parameters(name, version=DEFAULT_VERSION, language="en"):
    """Build the initialization data and rubric from the same trusted template."""
    data = read_template(name, version)
    # Some templates supply an explicit rubric. Generate only missing rubrics.
    initial = data["variants"][0]["init_data"]
    if "rule_validation" not in initial.get("custom_params", initial):
        enrich_dc_task_template(data)
    variant = data["variants"][0]
    init = variant["init_data"]
    params = dict(init.get("custom_params", init))
    params["task_goal"] = goal(name, version, language)
    validation = params.get("rule_validation", {})
    if not validation.get("rules") or validation.get("scoring_mode") != "app_jaccard":
        raise ValueError(f"Missing or invalid grading rules for {version}/{name}")
    return params
