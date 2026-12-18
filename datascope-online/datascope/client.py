"""HTTP transport shared by the model runner and the model-free check."""

import base64
import json
from contextlib import contextmanager
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen

from .templates import goal


def validate_url(value):
    endpoint = urlsplit(value)
    if (
        endpoint.scheme not in ("http", "https")
        or not endpoint.hostname
        or endpoint.username is not None
        or endpoint.query
        or endpoint.fragment
    ):
        raise ValueError("Use an HTTP(S) endpoint without credentials, query or fragment")
    return value.rstrip("/")


class Environment:
    def __init__(self, host):
        self.host = validate_url(host)
        self.task = {}

    def call(self, path, *, method="GET", body=None, **params):
        url = self.host + path
        if params:
            url += "?" + urlencode(params)
        request = Request(url, method=method)
        if body is not None:
            request.add_header("Content-Type", "application/json")
            request.data = json.dumps(body).encode()
        with urlopen(request, timeout=300) as response:
            return json.load(response)

    @contextmanager
    def episode(self, name, version, language):
        expected = goal(name, version, language)
        self.task = dict(task_type=name, task_idx=0)
        if self.call("/health").get("status") != "success":
            raise ValueError("Environment is not ready")
        self.call("/reset", method="POST", go_home="true")
        initialized = self.call(
            "/task/initialize",
            method="POST",
            **self.task,
            dc_root="task_imitation/" + version,
            variant_id=1,
            goal_language=language,
        )
        try:
            # Different versions can share a goal while using different data and grading rules.
            if initialized.get("version", version) != version:
                raise ValueError("The environment initialized a different template version")
            instruction = self.call("/task/goal", **self.task)["goal"].strip()
            if instruction != expected:
                raise ValueError("The remote goal differs from the selected local template")
            yield instruction
        finally:
            self.call("/task/tear_down", method="POST", **self.task)

    def budget(self):
        return int(self.call("/task/complexity", **self.task)["complexity"] * 10)

    def screenshot(self):
        result = self.call("/screenshot", wait_to_stabilize="true")
        data = base64.b64decode(result["pixels"], validate=True)
        if not data.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError("Expected a PNG screenshot")
        return data

    def execute(self, action):
        self.call("/execute_action", method="POST", body=action)

    def score(self):
        result = self.call("/task/score", **self.task)
        scores = result["all_scores"]
        if not all(0 <= scores[k] <= 1 for k in ("task_binary", "app_binary", "app_jaccard")):
            raise ValueError("Scores must be between 0 and 1")
        if result["score"] != scores["app_jaccard"]:
            raise ValueError("The primary score must match app_jaccard")
        return scores
