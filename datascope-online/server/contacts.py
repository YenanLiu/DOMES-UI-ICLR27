# SPDX-License-Identifier: Apache-2.0
# Adapted for DataScope. See NOTICE for attribution.
from __future__ import annotations

import dataclasses
import re
import shlex
import time
from typing import Iterator

from server import device


def _adb_shell_issue(controller: device.Device, argv: list[str]) -> str:
    """Runs `argv` on the device shell; args are posix-quoted before join.

    ADB merges generic request args into one string separated by ASCII spaces only,
    so every token must be shell-safe once joined — use shlex.join like a local argv.

    Args:
      controller: device.Device (i.e. env.controller).
      argv: Argument vector after `adb shell`, e.g. ``["content", "query", ...]``.

    Returns:
      adb stdout decoded as UTF-8 (replacement on errors).
    """
    resp = device.issue_generic_request(["shell", shlex.join(argv)], controller)
    return resp.output.decode("utf-8", errors="replace").strip()


def _fetch_raw_starred_map(
    controller: device.Device,
) -> dict[str, int]:
    """Maps raw_contact _id -> starred flag (0/1) from the contacts provider."""
    out = _adb_shell_issue(
        controller,
        [
            "content",
            "query",
            "--uri",
            "content://com.android.contacts/raw_contacts",
            "--projection",
            "_id:starred",
        ],
    )
    result: dict[str, int] = {}
    for line in out.splitlines():
        line = line.strip()
        if not line.startswith("Row:"):
            continue
        mid = re.search(r"_id=(\d+)", line)
        mst = re.search(r"starred=(\d+)", line)
        if mid and mst:
            result[mid.group(1)] = int(mst.group(1))
    return result


def _fetch_primary_display_name_by_raw_id(
    controller: device.Device,
) -> dict[str, str]:
    """Maps raw_contact_id -> DISPLAY_NAME (`data1` on structured-name mime rows)."""
    out = _adb_shell_issue(
        controller,
        [
            "content",
            "query",
            "--uri",
            "content://com.android.contacts/data",
            "--projection",
            "raw_contact_id:mimetype:data1",
        ],
    )
    by_raw: dict[str, str] = {}
    for line in out.splitlines():
        line = line.strip()
        if not line.startswith("Row:"):
            continue
        if "vnd.android.cursor.item/name" not in line:
            continue
        m_raw = re.search(r"raw_contact_id=(\d+)", line)
        # data1 is last in our projection — take rest of row after last data1=
        m_data = re.search(r"\bdata1=(.*)$", line)
        if m_raw and m_data:
            by_raw[m_raw.group(1)] = m_data.group(1)
    return by_raw


def list_starred_contact_display_names(
    controller: device.Device,
) -> list[str]:
    """Returns distinct display names for contacts marked favorite (starred) on device."""
    starred_map = _fetch_raw_starred_map(controller)
    names = _fetch_primary_display_name_by_raw_id(controller)
    starred_names: list[str] = []
    for raw_id, st in starred_map.items():
        if st and raw_id in names and names[raw_id]:
            starred_names.append(names[raw_id])
    return sorted(set(starred_names))


def set_contact_starred_by_display_name(
    display_name: str,
    controller: device.Device,
    *,
    starred: bool = True,
) -> None:
    """Sets the starred/favorite flag for every raw contact matching `display_name`."""
    names = _fetch_primary_display_name_by_raw_id(controller)
    raw_ids = [rid for rid, n in names.items() if n == display_name]
    if not raw_ids:
        raise RuntimeError(
            "set_contact_starred_by_display_name: "
            f"no seeded contact has display_name={display_name!r}"
        )
    star_val = 1 if starred else 0
    for rid in raw_ids:
        _adb_shell_issue(
            controller,
            [
                "content",
                "update",
                "--uri",
                f"content://com.android.contacts/raw_contacts/{rid}",
                "--bind",
                f"starred:i:{star_val}",
            ],
        )


def clean_phone_number(phone_number: str) -> str:
    """Removes all non-numeric characters from a phone number.

    Args:
      phone_number: The phone number to clean.

    Returns:
      The phone number with all non-numeric characters removed.
    """
    return re.sub(r"\D", "", phone_number)


@dataclasses.dataclass(frozen=True)
class Contact:
    """Basic contact information."""

    name: str
    number: str


def list_contacts(
    env: device.Device,
) -> list[Contact]:
    """Lists all contacts available in the Android environment.

    Args:
      env: Android environment to search for contacts.

    Returns:
      A list of all contact names and numbers present on the device.
    """
    intent_command = (
        "content query --uri content://contacts/phones/ --projection display_name:number"
    )
    adb_command = ["shell", intent_command]

    def parse(adb_output: str) -> Iterator[Contact]:
        for match in re.finditer(r"display_name=(.*), number=(.*)", adb_output):
            yield Contact(match.group(1), clean_phone_number(match.group(2)))

    return list(parse(device.issue_generic_request(adb_command, env).output.decode("utf-8")))


def clear_contacts(env: device.Device):
    """Clears all contacts on the device."""
    device.clear_app_data("com.android.providers.contacts", env)


def add_contact_for_seed(
    name: str,
    phone_number: str,
    controller: device.Device,
    note: str | None = None,
):
    """Adds a contact during task seeding via ContentProvider (no UI, language-independent).

    Uses direct ADB content-provider inserts into the Contacts DB so that the
    result is independent of the device UI language (avoids "SAVE" / "保存"
    button lookup failures).

    Steps:
      1. Insert a new raw_contact row → parse back the assigned row ID.
      2. Insert a structured_name data row for the display name.
      3. Insert a phone data row.
      4. Optionally insert a note data row.

    Args:
      name: The display name of the new contact.
      phone_number: The phone number belonging to that contact.
      controller: device.Device (i.e. env.controller).
      note: Optional note/memo to attach to the contact.
    """
    # Step 1: create raw_contact entry.
    # Some Android versions echo "Result: content://…/raw_contacts/N";
    # others produce empty output.  Try to parse the URI first, then fall back
    # to querying the max _id (which is the row we just inserted).
    _INSERT_RAW = [
        "content",
        "insert",
        "--uri",
        "content://com.android.contacts/raw_contacts",
        "--bind",
        "account_type:s:",
        "--bind",
        "account_name:s:",
    ]
    out = _adb_shell_issue(controller, _INSERT_RAW)
    m = re.search(r"/raw_contacts/(\d+)", out)
    if m:
        raw_id = m.group(1)
    else:
        # Fallback: query all raw_contact IDs and take the largest (just inserted).
        query_out = _adb_shell_issue(
            controller,
            [
                "content",
                "query",
                "--uri",
                "content://com.android.contacts/raw_contacts",
                "--projection",
                "_id",
            ],
        )
        ids = [int(x) for x in re.findall(r"_id=(\d+)", query_out)]
        if not ids:
            # Provider may still be starting after a clear — wait and retry once.
            time.sleep(2.0)
            out = _adb_shell_issue(controller, _INSERT_RAW)
            m = re.search(r"/raw_contacts/(\d+)", out)
            if m:
                raw_id = m.group(1)
            else:
                query_out = _adb_shell_issue(
                    controller,
                    [
                        "content",
                        "query",
                        "--uri",
                        "content://com.android.contacts/raw_contacts",
                        "--projection",
                        "_id",
                    ],
                )
                ids = [int(x) for x in re.findall(r"_id=(\d+)", query_out)]
                if not ids:
                    raise RuntimeError(
                        f"add_contact_for_seed: could not find raw_contact after insert;"
                        f" insert_out={out!r}; query_out={query_out!r}"
                    )
                raw_id = str(max(ids))
        else:
            raw_id = str(max(ids))

    # Step 2: display name — data1=DISPLAY_NAME, data2=GIVEN_NAME
    # Setting both ensures Android's aggregation engine picks up the name
    # correctly and does not fall back to showing the phone number.
    parts = name.split(None, 1)
    given = parts[0]
    family = parts[1] if len(parts) > 1 else ""
    _adb_shell_issue(
        controller,
        [
            "content",
            "insert",
            "--uri",
            "content://com.android.contacts/data",
            "--bind",
            f"raw_contact_id:i:{raw_id}",
            "--bind",
            "mimetype:s:vnd.android.cursor.item/name",
            "--bind",
            f"data1:s:{name}",
            "--bind",
            f"data2:s:{given}",
            "--bind",
            f"data3:s:{family}",
        ],
    )

    # Step 3: phone number (data2=2 → TYPE_MOBILE)
    _adb_shell_issue(
        controller,
        [
            "content",
            "insert",
            "--uri",
            "content://com.android.contacts/data",
            "--bind",
            f"raw_contact_id:i:{raw_id}",
            "--bind",
            "mimetype:s:vnd.android.cursor.item/phone_v2",
            "--bind",
            f"data1:s:{phone_number}",
            "--bind",
            "data2:i:2",
        ],
    )

    # Step 4: optional note
    if note:
        _adb_shell_issue(
            controller,
            [
                "content",
                "insert",
                "--uri",
                "content://com.android.contacts/data",
                "--bind",
                f"raw_contact_id:i:{raw_id}",
                "--bind",
                "mimetype:s:vnd.android.cursor.item/note",
                "--bind",
                f"data1:s:{note}",
            ],
        )
