"""Coverage of the two published runners, independent of any device or API."""

import json
import os
import secrets
import subprocess
import sys
from collections import Counter
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from aw_imit.long_eval.validation.template_params import load_eval_params_from_task_template
from run_long_horizon import initialize_task_variant_from_folder

ROOT = Path(__file__).resolve().parents[1]


def test_template_coverage():
    counts = Counter()
    for path in (ROOT / "task_imitation").glob("**/task_template.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        (variant,) = data["variants"]
        vid = variant["variant_id"]
        client = MagicMock()
        initialize_task_variant_from_folder(client, path.parent.name, str(path.parent), vid)
        call = client.initialize_task_with_params.call_args
        task_type, params, _ = call.args
        assert task_type == data["task_type"]
        assert params["task_goal"].strip() == variant["task_goal"].strip()
        rules = params["rule_validation"]
        assert rules["rules"], path
        original = variant["init_data"]["custom_params"].get("rule_validation")
        if original is not None:
            assert original == rules, path
        server_params = load_eval_params_from_task_template(path.parent, vid)
        assert server_params["rule_validation"] == rules
        counts[path.relative_to(ROOT / "task_imitation").parts[0]] += 1
    assert counts == {"LH_v0": 32, "LH_v1": 32, "LH_v2": 32, "LH_v3": 32, "LH_datascope": 50}


def test_registries():
    from server import android_server as server

    registry = server.aw_registry_module.TaskRegistry()
    assert len(registry.get_registry(registry.ANDROID_WORLD_FAMILY)) == 116
    names = {
        json.loads(p.read_text())["task_type"]
        for p in (ROOT / "task_imitation").glob("**/task_template.json")
    }
    assert len(names) == 32
    assert names == set(server.standard_server_lh_v1.lh_v1_registry_dict())


@pytest.mark.parametrize("runner", ["run_android_world.py", "run_long_horizon.py"])
def test_no_key_in_diagnostics(runner):
    value = secrets.token_hex(18)
    proc = subprocess.run(
        [sys.executable, runner, "--api_key", value],
        cwd=ROOT,
        env=dict(os.environ, API_KEY=value),
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert proc.returncode != 0
    assert value not in proc.stdout + proc.stderr
    assert "API_KEY" in proc.stderr


@pytest.mark.parametrize("bench", ["aw", "lh"])
@pytest.mark.parametrize("tasks", ["", "Alpha,Beta"])
def test_launcher_task_selection(tmp_path, monkeypatch, bench, tasks):
    # Inspect the arguments without starting a model, emulator or server.
    python = tmp_path / "python3"
    python.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
    python.chmod(0o755)
    env = dict(
        os.environ,
        PATH=str(tmp_path) + os.pathsep + os.environ["PATH"],
        LOG_ROOT=str(tmp_path),
        LLM_BASE_URL="http://localhost:8000/v1",
        EXECUTOR_LLM_BASE_URL="http://localhost:8001/v1",
        MODEL_NAME="planner",
        EXECUTOR_MODEL_NAME="grounding",
        BENCH=bench,
        TASKS=tasks,
    )
    args = subprocess.check_output(
        ["bash", "scripts/run_eval.sh"], cwd=ROOT, env=env, text=True, timeout=10
    ).splitlines()
    assert args[0] == {"aw": "run_android_world.py", "lh": "run_long_horizon.py"}[bench]
    import run_android_world
    import run_long_horizon

    monkeypatch.setattr(sys, "argv", args)
    runner = run_android_world if bench == "aw" else run_long_horizon
    selected = runner.parse_args().tasks
    if tasks:
        assert selected == ["Alpha", "Beta"]
    else:
        assert selected is None
        if bench == "lh":
            root = ROOT / "task_imitation" / "LH_v1"
            assert len(runner._list_tasks_from_folder(str(root), selected)) == 32
