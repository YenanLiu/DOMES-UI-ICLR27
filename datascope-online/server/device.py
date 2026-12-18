"""ADB transport for a dedicated, snapshot-backed test emulator."""

import base64
import os
import posixpath
import re
import shlex
import struct
import subprocess
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

DT = datetime(2023, 10, 15, 15, 34, tzinfo=timezone.utc)
DOWNLOAD_DATA = "/storage/emulated/0/Download"
MARKOR_DATA = "/storage/emulated/0/Documents/Markor"
MUSIC_DATA = "/sdcard/Music"
GALLERY_DATA = "/sdcard/DCIM"
VIDEOS = "/storage/emulated/0/VLCVideos"
PACKAGES = {
    "chrome": "com.android.chrome",
    "simple calendar pro": "com.simplemobiletools.calendar.pro",
    "simple sms messenger": "com.simplemobiletools.smsmessenger",
    "simple gallery pro": "com.simplemobiletools.gallery.pro",
    "pro expense": "com.arduia.expense",
    "broccoli app": "com.flauschcode.broccoli",
    "retro music": "code.name.monkey.retromusic",
    "vlc": "org.videolan.vlc",
    "markor": "net.gsantner.markor",
    "tasks": "org.tasks",
    "clock": "com.google.android.deskclock",
    "contacts": "com.google.android.contacts",
    "dialer": "com.google.android.dialer",
    "files": "com.google.android.documentsui",
}
ALIASES = {
    "calendar": "simple calendar pro",
    "sms": "simple sms messenger",
    "messages": "simple sms messenger",
    "sms messenger": "simple sms messenger",
    "gallery": "simple gallery pro",
    "expense": "pro expense",
    "phone": "dialer",
    "broccoli": "broccoli app",
    "music": "retro music",
    "tasks.org": "tasks",
}
convert_to_posix_path = posixpath.join


@dataclass(frozen=True)
class Response:
    output: bytes


class Device:
    def __init__(self, serial, snapshot):
        if not re.fullmatch(r"emulator-[0-9]+", serial) or not re.fullmatch(
            r"[A-Za-z0-9_-]+", snapshot
        ):
            raise ValueError("Specify a local emulator serial and a named clean snapshot")
        self.serial = serial
        self.snapshot = snapshot
        self.controller = self
        self.size = None

    def adb(self, *args, timeout=60, data=None):
        result = subprocess.run(
            ["adb", "-s", self.serial, *args],
            input=data,
            capture_output=True,
            timeout=timeout,
            check=False,
        )
        if result.returncode or result.stdout.startswith(b"KO:"):
            raise RuntimeError(f"ADB {args[0]} failed on {self.serial}")
        return result.stdout

    def shell(self, *args):
        return self.adb("shell", shlex.join([str(arg) for arg in args]))

    def check(self):
        if (
            self.shell("getprop", "ro.kernel.qemu").strip() != b"1"
            and self.shell("getprop", "ro.boot.qemu").strip() != b"1"
        ):
            raise RuntimeError("A dedicated Android emulator is required")

    def restore(self):
        self.check()
        result = self.adb("emu", "avd", "snapshot", "load", self.snapshot, timeout=120)
        if b"OK" not in result.splitlines():
            raise RuntimeError("Could not restore the clean snapshot")
        self.adb("wait-for-device")
        self.adb("root")
        self.adb("wait-for-device")
        self.check()
        if self.shell("id", "-u").strip() != b"0":
            raise RuntimeError("Use an emulator image that supports adb root")
        self.shell("sqlite3", "-version")
        self.shell("settings", "put", "global", "auto_time", "0")
        self.shell("settings", "put", "global", "auto_time_zone", "0")
        self.shell("setprop", "persist.sys.timezone", "UTC")
        self.shell("date", "-u", DT.strftime("%m%d%H%M%Y.%S"))
        self.shell("cmd", "connectivity", "airplane-mode", "disable")
        self.shell("input", "keyevent", "KEYCODE_HOME")
        self.size = None

    @contextmanager
    def pull_file(self, remote, timeout_sec=30):
        with tempfile.TemporaryDirectory() as tmp:
            local = Path(tmp, posixpath.basename(remote))
            if not check_file_exists(remote, self):
                raise FileNotFoundError(remote)
            if "/databases/" in remote or "/app_db/" in remote:
                # A single consistent database image, including outstanding WAL data.
                backup = "/data/local/tmp/datascope-backup.db"
                try:
                    self.shell("sqlite3", remote, ".backup " + backup)
                    self.adb("pull", backup, str(local), timeout=timeout_sec)
                finally:
                    self.shell("rm", "-f", backup)
            else:
                self.adb("pull", remote, str(local), timeout=timeout_sec)
            yield tmp

    def push_file(self, local, remote, timeout_sec=30):
        self.shell("mkdir", "-p", posixpath.dirname(remote))
        if "/databases/" in remote or "/app_db/" in remote:
            backup = "/data/local/tmp/datascope-restore.db"
            try:
                self.adb("push", str(local), backup, timeout=timeout_sec)
                self.shell("sqlite3", remote, ".restore " + backup)
            finally:
                self.shell("rm", "-f", backup)
        else:
            self.adb("push", str(local), remote, timeout=timeout_sec)

    def screenshot(self):
        raw = self.adb("exec-out", "screencap", "-p")
        if not raw.startswith(b"\x89PNG\r\n\x1a\n"):
            raise RuntimeError("ADB failed to capture a PNG screenshot")
        self.size = struct.unpack(">II", raw[16:24])
        return raw

    def execute_action(self, action):
        kind = action["action_type"]
        keys = {"navigate_home": "HOME", "navigate_back": "BACK", "keyboard_enter": "ENTER"}
        if kind in keys:
            self.shell("input", "keyevent", "KEYCODE_" + keys[kind])
        elif kind in {"click", "long_press", "scroll"}:
            if not self.size:
                self.screenshot()
            w, h = self.size
            if kind == "scroll":
                dx, dy = {"up": (0, 1), "down": (0, -1), "left": (-1, 0), "right": (1, 0)}[
                    action["direction"]
                ]
                x, y = w // 2, h // 2
                dx, dy = dx * (w // 4), dy * (h // 4)
                self.shell("input", "swipe", x - dx, y - dy, x + dx, y + dy, 400)
            else:
                x, y = int(action["x"]), int(action["y"])
                if not (0 <= x < w and 0 <= y < h):
                    raise ValueError("Tap is outside the screenshot")
                if kind == "click":
                    self.shell("input", "tap", x, y)
                else:
                    self.shell("input", "swipe", x, y, x, y, 800)
        elif kind == "input_text":
            value = action["text"]
            if os.getenv("DATASCOPE_ADB_KEYBOARD") == "1":
                text = base64.b64encode(value.encode()).decode()
                self.shell("am", "broadcast", "-a", "ADB_INPUT_B64", "--es", "msg", text)
            else:
                if not value.isascii():
                    raise ValueError("Enable the UTF-8 test keyboard for non-ASCII input")
                for i, line in enumerate(value.split("\n")):
                    if i:
                        self.shell("input", "keyevent", "KEYCODE_ENTER")
                    if line:
                        self.shell("input", "text", line.replace(" ", "%s"))
        elif kind == "open_app":
            launch_app(action["app_name"], self)
        elif kind == "wait":
            time.sleep(1)
        elif kind != "answer":
            raise ValueError("Unknown action")


def issue_generic_request(args, controller, timeout_sec=30):
    return Response(controller.adb(*args, timeout=timeout_sec))


def execute_sql_command(db_path, sql, controller):
    return Response(controller.shell("sqlite3", db_path, sql))


def clear_android_emulator_call_log(controller):
    controller.shell("content", "delete", "--uri", "content://call_log/calls")


def clear_app_data(package, controller):
    controller.shell("pm", "clear", package)


def package_for(name):
    key = name.strip().lower()
    return PACKAGES[ALIASES.get(key, key)]


def launch_app(name, controller):
    controller.shell(
        "monkey", "-p", package_for(name), "-c", "android.intent.category.LAUNCHER", "1"
    )


def close_app(name, controller):
    controller.shell("am", "force-stop", package_for(name))


def send_android_intent(command, action, env, data_uri):
    env.shell("am", command, "-a", action, "-d", data_uri)


def clear_directory(root, controller):
    if root not in (MARKOR_DATA, DOWNLOAD_DATA):
        raise ValueError("Invalid task data directory")
    controller.shell("mkdir", "-p", root)
    controller.shell("find", root, "-mindepth", "1", "-delete")


def clear_download_filesystem_and_mediastore(controller):
    clear_directory(DOWNLOAD_DATA, controller)
    controller.shell(
        "content",
        "delete",
        "--uri",
        "content://media/external/file",
        "--where",
        f"_data LIKE '{DOWNLOAD_DATA}/%'",
    )


def remove_single_file(name, directory, controller):
    if posixpath.basename(name) != name:
        raise ValueError("Expected a filename")
    controller.shell("rm", "-f", posixpath.join(directory, name))


def copy_file_to_device(src, dst, controller):
    controller.push_file(src, dst)


def check_file_exists(path, controller):
    return (
        controller.adb("shell", f"if test -f {shlex.quote(path)}; then echo yes; fi").strip()
        == b"yes"
    )


@contextmanager
def tmp_file_from_device(path, controller):
    with controller.pull_file(path) as tmp:
        yield str(Path(tmp, posixpath.basename(path)))
