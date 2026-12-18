"""Exercise template seeding and grading without a running emulator."""

import shlex
import sqlite3
from contextlib import contextmanager
from unittest.mock import MagicMock

import pytest

from datascope.templates import VERSIONS, parameters
from server import device, models, scoring, seed, storage
from server.app import REGISTRY

TASK = "SmsWorkPlanToMarkorTodo"


@pytest.mark.parametrize("version", VERSIONS)
def test_inbox_and_completed_checklist(version, tmp_path):
    env = MagicMock()
    env.controller = env
    data = parameters(TASK, version)
    with sqlite3.connect(":memory:") as conn:
        conn.executescript("""
        CREATE TABLE sms (address,date,date_sent,read,type,body,thread_id,seen,status,protocol);
        CREATE TABLE threads (_id INTEGER PRIMARY KEY,date,message_count,recipient_ids,snippet,read);
        CREATE TABLE canonical_addresses (_id INTEGER PRIMARY KEY,address);
        """)

        def shell(*args):
            if args[0] == "sqlite3":
                assert args[1] == seed._MMSSMS_DB
                conn.executescript(args[2])
            return b""

        env.shell.side_effect = shell
        REGISTRY[TASK](data).initialize_task(env)
        messages = conn.execute("SELECT body FROM sms").fetchall()
        expected = seed._sms_seed_rows(data["sms_messages"])
        assert sorted(row[0] for row in messages) == sorted(row["message"] for row in expected)

    rule = data["rule_validation"]["rules"][0]
    path = tmp_path / rule["file_name"]
    env.adb.side_effect = lambda *args, **kwargs: path.name.encode() if "ls" in args else b"yes"

    @contextmanager
    def pull(remote):
        assert remote == device.MARKOR_DATA + "/" + path.name
        yield str(tmp_path)

    env.pull_file.side_effect = pull
    items = rule["must_contain_substrings"]
    path.write_text("\n".join(items), encoding="utf-8")
    scores = scoring.diagnose_dc(env, data)["all_scores"]
    assert scores == dict(app_jaccard=1, app_binary=1, task_binary=1)
    path.write_text("\n".join(items[:-1]), encoding="utf-8")
    scores = scoring.diagnose_dc(env, data)["all_scores"]
    assert 0 < scores["app_jaccard"] < 1
    assert scores["app_binary"] == scores["task_binary"] == 0


def test_database_round_trip(tmp_path):
    path = tmp_path / "database"
    with sqlite3.connect(path) as conn:
        conn.execute(
            'CREATE TABLE tasks (_id INTEGER PRIMARY KEY, title TEXT, "order" INTEGER, extra TEXT)'
        )
    env = MagicMock()
    env.controller = env
    env.pull_file.return_value.__enter__.return_value = str(tmp_path)
    item = models.Task(title="Sam's grocery list", order=2)
    storage.insert_rows_to_remote_db([item], "_id", "tasks", str(path), "tasks", env)
    (row,) = storage.get_rows_from_remote_device("tasks", str(path), models.Task, env)
    assert (row.title, row.order, row._id) == (item.title, 2, 1)


def test_text_is_one_quoted_argument(monkeypatch):
    monkeypatch.delenv("DATASCOPE_ADB_KEYBOARD", raising=False)
    env = device.Device("emulator-5554", "clean")
    env.adb = MagicMock()
    text = "Mike's list & eggs (2)"
    env.execute_action({"action_type": "input_text", "text": text})
    kind, cmd = env.adb.call_args.args
    assert kind == "shell" and shlex.split(cmd) == ["input", "text", text.replace(" ", "%s")]
