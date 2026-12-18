"""Test the real client, HTTP routes and grader using a local model and a simulated device."""

import io
import json
import os
import secrets
import socket
import subprocess
import sys
import threading
import time
from unittest.mock import MagicMock

import fastapi
import pytest
import requests
import uvicorn
from PIL import Image

from datascope.templates import DEFAULT_VERSION, VERSIONS, goal, parameters
from scripts.check_benchmark import check_templates, smoke_test
from scripts.summarize import summarize
from server import scoring
from server.app import REGISTRY, create_app
from server.device import Device

TASK = "SmsWorkPlanToMarkorTodo"


def test_catalog():
    assert check_templates() == set(REGISTRY)


def test_version_difficulty_and_task_assignments():
    from datascope.templates import ROOT, TASKS, read_template

    expected = {"DC_v0": "easy_3", "DC_v1": "easy_1", "DC_v2": "medium", "DC_v3": "hard"}
    assert VERSIONS == tuple(expected)
    assert DEFAULT_VERSION == "DC_v3"
    for version, difficulty in expected.items():
        actual = {name: read_template(name, version)["variants"][0]["difficulty"] for name in TASKS}
        assert set(actual.values()) == {difficulty}
        if version in ("DC_v0", "DC_v1"):
            meta = json.loads((ROOT / version / "difficulty_assignment.json").read_text())
            assert meta["version"] == version
            assert meta["assignment"] == actual
            assert meta["counts"] == {difficulty: len(TASKS)}


def test_preserve_explicit_rules():
    p = parameters("SmsColleagueTripReimburseToExpense")
    expense = p["rule_validation"]["rules"][0]
    assert expense["categories_must_include"] == [7, 4, 3]
    assert expense["ignore_symbols_in_substring_match"]


@pytest.fixture
def local_http(monkeypatch):
    device = MagicMock(spec=Device)
    device.controller = device
    pixels = io.BytesIO()
    Image.new("RGB", (360, 640)).save(pixels, "PNG")
    device.screenshot.return_value = pixels.getvalue()

    def record_inputs(task, env):
        env.initial_inputs = task.params

    monkeypatch.setattr(REGISTRY[TASK], "initialize_task", record_inputs)
    monkeypatch.setattr(scoring, "list_markor_basenames_on_device", lambda env: [])
    monkeypatch.setattr(scoring.device, "check_file_exists", lambda path, env: False)
    app = create_app(device)
    auth = []

    @app.post("/v1/chat/completions")
    async def respond(request: fastapi.Request):
        auth.append(request.headers.get("authorization"))
        payload = await request.json()
        assert payload["messages"][-1]["content"][1]["image_url"]["url"].startswith("data:image/")
        text = (
            '<thinking></thinking><tool_call>{"name":"mobile_use",'
            '"arguments":{"action":"terminate","status":"failure"}}</tool_call>'
            "<conclusion>stop</conclusion>"
        )
        return {
            "id": "local",
            "created": 0,
            "model": "mock",
            "object": "chat.completion",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
            ],
        }

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        api = uvicorn.Server(uvicorn.Config(app, log_level="error"))
        thread = threading.Thread(target=api.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            for _ in range(200):
                if api.started or not thread.is_alive():
                    break
                time.sleep(0.05)
            assert api.started
            yield f"http://127.0.0.1:{port}", auth, device
        finally:
            api.should_exit = True
            thread.join(timeout=5)


def test_http_smoke(local_http):
    host, auth, device = local_http
    smoke_test(host)
    assert not auth
    assert device.execute_action.call_args.args[0]["action_type"] == "wait"
    assert device.restore.call_count == 2
    for bad in [
        dict(task_type=TASK, variant_id=2),
        dict(task_type="Unknown"),
        dict(task_type=TASK, dc_root="../DC_v3"),
    ]:
        assert requests.post(host + "/task/initialize", params=bad, timeout=5).status_code == 422


@pytest.mark.parametrize(
    "version,language", [("DC_v3", "en"), ("DC_v0", "zh"), ("DC_v1", "en"), ("DC_v2", "en")]
)
def test_online_client(local_http, tmp_path, version, language):
    host, auth, device = local_http
    test_value = secrets.token_hex(16)
    out = tmp_path / "logs"
    env = dict(
        os.environ,
        DATASCOPE_MODEL_API_KEY=test_value,
        MODEL_NAME="mock",
        LLM_BASE_URL=host + "/v1",
        DATASCOPE_HOST=host,
    )
    cmd = [sys.executable, "run.py", "--tasks", TASK, "--output", str(out)]
    if language != "en":
        cmd += ["--language", language]
    if version != DEFAULT_VERSION:
        cmd += ["--version", version]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, (proc.stdout + proc.stderr).replace(test_value, "[redacted]")
    assert device.initial_inputs == parameters(TASK, version, language)
    assert json.loads((out / "run.json").read_text())["version"] == version
    assert auth == [f"Bearer {test_value}"]
    assert test_value not in proc.stdout + proc.stderr
    for log in out.rglob("*.json"):
        assert test_value not in log.read_text()
    episode = json.loads((out / TASK / "traj.json").read_text())["0"]
    assert episode["traj"][0]["task_goal"] == goal(TASK, version, language)
    assert episode["traj"][0]["action"]["action_type"] == "answer"
    assert episode["all_scores"]["app_jaccard"] == episode["score"] == 0
    assert len(list((out / TASK / "screenshots").glob("*.png"))) == 1
    assert device.restore.call_count == 2
    assert "Scored 1/1" in proc.stdout
    summarize(out)


def test_missing_scores_are_not_silently_skipped(tmp_path):
    (tmp_path / "run.json").write_text(json.dumps({"tasks": [TASK]}))
    with pytest.raises(ValueError, match=TASK):
        summarize(tmp_path)


def test_secret_flag_never_echoes_input():
    value = secrets.token_hex(16)
    proc = subprocess.run(
        [sys.executable, "run.py", "--api-key", value], capture_output=True, text=True, timeout=20
    )
    assert proc.returncode != 0
    assert "environment variables" in proc.stderr
    assert value not in proc.stdout + proc.stderr


def test_reject_phone():
    with pytest.raises(ValueError):
        Device("physical", "clean")


def test_sms_checks_and_total_match_the_expense_template():
    from datascope.rules.dispatch import cascade_validate_dc_task_template
    from datascope.templates import read_template

    template = read_template("SmsColleagueTripReimburseToExpense")
    assert cascade_validate_dc_task_template(template) == {1: []}
    variant = template["variants"][0]
    variant["expected_output"]["expenses_added"][0]["amount"] += 1
    variant["expected_output"]["sms_sent"].pop()
    errors = cascade_validate_dc_task_template(template)[1]
    assert any("total" in message for message in errors)
    assert any("declared SMS checks" in message for message in errors)
