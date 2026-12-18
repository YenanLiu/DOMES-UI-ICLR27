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

"""Utils for contacts operations using adb."""

import dataclasses
import re
import shlex
import time
from typing import Iterator

from aw_imit.aw_task_imit.env import actuation
from aw_imit.aw_task_imit.env import adb_utils
from aw_imit.aw_task_imit.env import android_world_controller


def _run_adb_shell_args(
    args: list[str],
    controller: android_world_controller.AndroidWorldController,
) -> str:
  """Runs an ADB shell command, safely quoting every token.

  ADB joins all args after 'shell' into a single string that the device's
  /system/bin/sh re-parses.  Any token containing shell metacharacters
  (whitespace, ``'``, ``"``, ``(``, ``)``, ``&``, ``;``, ``|``, ``*``,
  ``?``, ``$``, ``` ` ```, ``<``, ``>`` ...) therefore needs full shell
  quoting; ``shlex.quote`` does this correctly by wrapping the value in
  single quotes and escaping embedded single quotes.  Tokens that are
  already shell-safe (flags like ``--bind``, simple identifiers) are
  returned unchanged by ``shlex.quote``.

  Args:
    args: Argument vector as it would be typed at a shell prompt.
    controller: AndroidWorldController to issue the request through.

  Returns:
    Decoded device stdout, with surrounding whitespace stripped.
  """
  cmd = ' '.join(shlex.quote(a) for a in args)
  resp = adb_utils.issue_generic_request(["shell", cmd], controller)
  return resp.generic.output.decode("utf-8", errors="replace").strip()


def clean_phone_number(phone_number: str) -> str:
  """Removes all non-numeric characters from a phone number.

  Args:
    phone_number: The phone number to clean.

  Returns:
    The phone number with all non-numeric characters removed.
  """
  return re.sub(r"\D", "", phone_number)


def add_contact(
    name: str,
    phone_number: str,
    env: android_world_controller.AndroidWorldController,
    ui_delay_sec: float = 1.0,
):
  """Adds a contact with the specified name and phone number.

  This function sends an intent to the Android system to add a contact with
  the information pre-filled, clicks the "Save" button to create it, and then
  returns from the activity.

  Args:
    name: The name of the new contact
    phone_number: The phone number belonging to that contact.
    env: The android environment to add the contact to.
    ui_delay_sec: Delay between UI interactions. If this value is too low, the
      "save" button may be mis-clicked.
  """
  intent_command = (
      "am start -a android.intent.action.INSERT -t"
      f' vnd.android.cursor.dir/contact -e name "{name}" -e phone'
      f" {phone_number}"
  )

  adb_command = ["shell", intent_command]
  adb_utils.issue_generic_request(adb_command, env)
  time.sleep(ui_delay_sec)
  actuation.find_and_click_element("SAVE", env)
  time.sleep(ui_delay_sec)
  adb_utils.press_back_button(env)
  time.sleep(ui_delay_sec)


@dataclasses.dataclass(frozen=True)
class Contact:
  """Basic contact information."""
  name: str
  number: str


def list_contacts(
    env: android_world_controller.AndroidWorldController,
) -> list[Contact]:
  """Lists all contacts available in the Android environment.

  Args:
    env: Android environment to search for contacts.

  Returns:
    A list of all contact names and numbers present on the device.
  """
  intent_command = (
      "content query --uri content://contacts/phones/ --projection"
      " display_name:number"
  )
  adb_command = ["shell", intent_command]

  def parse(adb_output: str) -> Iterator[Contact]:
    for match in re.finditer(r"display_name=(.*), number=(.*)", adb_output):
      yield Contact(match.group(1), clean_phone_number(match.group(2)))

  return list(
      parse(
          adb_utils.issue_generic_request(
              adb_command, env
          ).generic.output.decode("utf-8")
      )
  )


def clear_contacts(env: android_world_controller.AndroidWorldController):
  """Clears all contacts on the device."""
  adb_utils.clear_app_data("com.android.providers.contacts", env)


def add_contact_for_seed(
    name: str,
    phone_number: str,
    controller: android_world_controller.AndroidWorldController,
    note: str | None = None,
):
  """Adds a contact during task seeding via ContentProvider (no UI, language-independent).

  Uses direct ADB content-provider inserts into the Contacts DB so that the
  result is independent of the device UI language (avoids a localized save label
  button lookup failures).

  Steps:
    1. Insert a new raw_contact row → parse back the assigned row ID.
    2. Insert a structured_name data row for the display name.
    3. Insert a phone data row.
    4. Optionally insert a note data row.

  Args:
    name: The display name of the new contact.
    phone_number: The phone number belonging to that contact.
    controller: AndroidWorldController (i.e. env.controller).
    note: Optional note/memo to attach to the contact.
  """
  def _run_args(args: list[str]) -> str:
    return _run_adb_shell_args(args, controller)

  # Step 1: create raw_contact entry.
  # Some Android versions echo "Result: content://…/raw_contacts/N";
  # others produce empty output.  Try to parse the URI first, then fall back
  # to querying the max _id (which is the row we just inserted).
  _INSERT_RAW = [
      "content", "insert",
      "--uri", "content://com.android.contacts/raw_contacts",
      "--bind", "account_type:s:",
      "--bind", "account_name:s:",
  ]
  out = _run_args(_INSERT_RAW)
  m = re.search(r"/raw_contacts/(\d+)", out)
  if m:
    raw_id = m.group(1)
  else:
    # Fallback: query all raw_contact IDs and take the largest (just inserted).
    query_out = _run_args([
        "content", "query",
        "--uri", "content://com.android.contacts/raw_contacts",
        "--projection", "_id",
    ])
    ids = [int(x) for x in re.findall(r"_id=(\d+)", query_out)]
    if not ids:
      # Provider may still be starting after a clear — wait and retry once.
      time.sleep(2.0)
      out = _run_args(_INSERT_RAW)
      m = re.search(r"/raw_contacts/(\d+)", out)
      if m:
        raw_id = m.group(1)
      else:
        query_out = _run_args([
            "content", "query",
            "--uri", "content://com.android.contacts/raw_contacts",
            "--projection", "_id",
        ])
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
  _run_args([
      "content", "insert",
      "--uri", "content://com.android.contacts/data",
      "--bind", f"raw_contact_id:i:{raw_id}",
      "--bind", "mimetype:s:vnd.android.cursor.item/name",
      "--bind", f"data1:s:{name}",
      "--bind", f"data2:s:{given}",
      "--bind", f"data3:s:{family}",
  ])

  # Step 3: phone number (data2=2 → TYPE_MOBILE)
  _run_args([
      "content", "insert",
      "--uri", "content://com.android.contacts/data",
      "--bind", f"raw_contact_id:i:{raw_id}",
      "--bind", "mimetype:s:vnd.android.cursor.item/phone_v2",
      "--bind", f"data1:s:{phone_number}",
      "--bind", "data2:i:2",
  ])

  # Step 4: optional note
  if note:
    _run_args([
        "content", "insert",
        "--uri", "content://com.android.contacts/data",
        "--bind", f"raw_contact_id:i:{raw_id}",
        "--bind", "mimetype:s:vnd.android.cursor.item/note",
        "--bind", f"data1:s:{note}",
    ])


def set_contact_starred_by_display_name(
    name: str,
    controller: android_world_controller.AndroidWorldController,
    starred: bool = True,
) -> int:
  """Sets the ``starred`` flag on raw_contacts whose display name equals ``name``.

  Implementation strategy: query the ``raw_contacts`` table for ``_id`` and
  ``display_name``, then issue a row-by-row ``content update`` keyed on
  ``_id``.  This deliberately avoids embedding the (potentially apostrophe-
  containing) display name into a SQL ``--where`` clause, which would require
  juggling SQL- and shell-escaping at the same time.

  Args:
    name: Exact display-name match (whitespace-trimmed on both sides).
    controller: AndroidWorldController to issue ADB calls through.
    starred: Whether to star (True) or un-star (False) matching contacts.

  Returns:
    The number of raw_contacts rows updated.  ``0`` if the contact does not
    exist (callers may treat this as a soft warning).
  """
  target = (name or "").strip()
  if not target:
    return 0

  query_out = _run_adb_shell_args(
      [
          "content", "query",
          "--uri", "content://com.android.contacts/raw_contacts",
          "--projection", "_id:display_name",
      ],
      controller,
  )

  # Each row looks like: ``Row: 0 _id=11, display_name=Liam O'Connor``.
  # display_name is the LAST projection, so anything after ``display_name=``
  # until end-of-line is the value (commas inside names are preserved).
  matched_ids: list[str] = []
  for line in query_out.splitlines():
    m = re.search(r"_id=(\d+),\s*display_name=(.*)$", line)
    if not m:
      continue
    if m.group(2).strip() == target:
      matched_ids.append(m.group(1))

  starred_val = 1 if starred else 0
  for raw_id in matched_ids:
    _run_adb_shell_args(
        [
            "content", "update",
            "--uri", "content://com.android.contacts/raw_contacts",
            "--bind", f"starred:i:{starred_val}",
            "--where", f"_id={raw_id}",
        ],
        controller,
    )
  return len(matched_ids)


def list_starred_contact_display_names(
    controller: android_world_controller.AndroidWorldController,
) -> set[str]:
  """Returns display names for contacts whose ``raw_contacts.starred`` is 1.

  Used by :mod:`lh_v1_scoring` for ``contacts_state`` rules (e.g.
  ``CallLogTopContactsFavorite``).  Projection order puts ``display_name`` last
  so commas inside names do not break parsing.

  Args:
    controller: AndroidWorldController used for ADB content-provider calls.

  Returns:
    A (possibly empty) set of starred contacts' display names.
  """
  query_out = _run_adb_shell_args(
      [
          "content",
          "query",
          "--uri",
          "content://com.android.contacts/raw_contacts",
          "--projection",
          "starred:display_name",
      ],
      controller,
  )
  starred: set[str] = set()
  for line in query_out.splitlines():
    m = re.search(r"starred=(\d+),\s*display_name=(.*)$", line)
    if not m:
      continue
    if m.group(1) != "1":
      continue
    name = (m.group(2) or "").strip()
    if name:
      starred.add(name)
  return starred
