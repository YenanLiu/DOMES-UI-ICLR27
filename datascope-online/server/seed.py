# SPDX-License-Identifier: Apache-2.0
# Adapted for DataScope. See NOTICE for attribution.
"""Seed the apps used by the DC tasks."""

from __future__ import annotations

import datetime
import logging
import os
import random
import shlex
import sqlite3 as _sqlite3
import tempfile
import time
import uuid
from collections import defaultdict
from typing import Any

from server import contacts, device, media, models, storage

_MMSSMS_DB = "/data/data/com.android.providers.telephony/databases/mmssms.db"
_EXPENSE_DB = "/data/data/com.arduia.expense/databases/accounting.db"
_EXPENSE_TABLE = "expense"
_EXPENSE_APP = "pro expense"
_RECIPE_DB = "/data/data/com.flauschcode.broccoli/databases/broccoli"
_RECIPE_TABLE = "recipes"
_RECIPE_APP = "broccoli app"


def _sql_escape(value: str) -> str:
    return value.replace("'", "''")


def _sms_body_sql_expr(body: str) -> str:
    """UTF-8 body via SQLite hex literal (avoids adb shell mangling Unicode/newlines)."""
    hx = str(body).encode("utf-8").hex()
    return f"CAST(x'{hx}' AS TEXT)"


def _sqlite_cli_failed(resp: Any) -> bool:
    """True if ``sqlite3`` stderr/stdout looks like a failure (not loose ``error`` substring)."""
    raw = (resp.output or b"").decode(errors="replace").lower()
    if not raw.strip():
        return False
    return "error:" in raw or raw.strip().startswith("error ")


def _sms_seed_rows(sms_messages: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for key in (
        "target_messages",
        "noise_messages",
        "noise_messages_time_filter",
        "noise_messages_unrelated",
        "bank_notifications",
        "noise_sms",
    ):
        rows.extend(sms_messages.get(key, []))
    return rows


def _insert_inbox_sms_hex_plain(env: device.Device, address: str, body: str, date_ms: int) -> None:
    """Single inbox row with UTF-8-safe body (used as fallback in provider-thread path)."""
    body_sql = _sms_body_sql_expr(body)
    sql = (
        "INSERT INTO sms (address, date, date_sent, read, type, body, seen, status, protocol) "
        f"VALUES ('{_sql_escape(address)}', {date_ms}, {date_ms}, 1, 1, "
        f"{body_sql}, 1, -1, 0);"
    )
    device.execute_sql_command(_MMSSMS_DB, sql, env.controller)


def _seed_sms_inbox_legacy(env: device.Device, sms_messages: dict[str, Any]) -> None:
    """Historical behavior: one ``INSERT`` per row, quoted body only (max compatibility)."""
    storage.clear_sms_and_threads(env.controller)
    for row in _sms_seed_rows(sms_messages):
        address = row.get("number", "")
        body = row.get("message", "")
        date_ms = int(row.get("timestamp", 0))
        sql = (
            "INSERT INTO sms (address, date, date_sent, read, type, body) "
            f"VALUES ('{_sql_escape(address)}', {date_ms}, {date_ms}, 1, 1, "
            f"'{_sql_escape(body)}');"
        )
        device.execute_sql_command(_MMSSMS_DB, sql, env.controller)


def _seed_sms_inbox_with_provider_threads(env: device.Device, sms_messages: dict[str, Any]) -> None:
    """``canonical_addresses`` + ``threads`` + hex UTF-8 body for Simple SMS UI / Unicode."""
    storage.clear_sms_and_threads(env.controller)
    rows = _sms_seed_rows(sms_messages)
    by_addr: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        addr = str(row.get("number", "") or "").strip()
        if not addr:
            continue
        by_addr[addr].append(row)

    for addr in sorted(by_addr.keys()):
        msgs = sorted(by_addr[addr], key=lambda r: int(r.get("timestamp", 0)))
        addr_esc = _sql_escape(addr)
        sql_ca = (
            "INSERT INTO canonical_addresses (address) "
            f"SELECT '{addr_esc}' WHERE NOT EXISTS "
            f"(SELECT 1 FROM canonical_addresses WHERE address='{addr_esc}');"
        )
        r0 = device.execute_sql_command(_MMSSMS_DB, sql_ca, env.controller)
        if _sqlite_cli_failed(r0):
            for m in msgs:
                _insert_inbox_sms_hex_plain(
                    env,
                    addr,
                    str(m.get("message", "") or ""),
                    int(m.get("timestamp", 0)),
                )
            continue

        max_ts = max(int(m.get("timestamp", 0)) for m in msgs)
        last_body = str(msgs[-1].get("message", "") or "")
        snippet_esc = _sql_escape(last_body.replace("\n", " ")[:160])
        sql_th = (
            "INSERT INTO threads (date, message_count, recipient_ids, snippet, read) "
            f"SELECT {max_ts}, {len(msgs)}, CAST(ca._id AS TEXT), '{snippet_esc}', 1 "
            f"FROM canonical_addresses ca WHERE ca.address='{addr_esc}' LIMIT 1;"
        )
        r1 = device.execute_sql_command(_MMSSMS_DB, sql_th, env.controller)
        if _sqlite_cli_failed(r1):
            for m in msgs:
                _insert_inbox_sms_hex_plain(
                    env,
                    addr,
                    str(m.get("message", "") or ""),
                    int(m.get("timestamp", 0)),
                )
            continue

        for m in msgs:
            body = str(m.get("message", "") or "")
            date_ms = int(m.get("timestamp", 0))
            body_sql = _sms_body_sql_expr(body)
            sql_sms = (
                "INSERT INTO sms (address, date, date_sent, read, type, body, thread_id, "
                "seen, status, protocol) "
                f"VALUES ('{addr_esc}', {date_ms}, {date_ms}, 1, 1, {body_sql}, "
                "(SELECT MAX(_id) FROM threads), 1, -1, 0);"
            )
            device.execute_sql_command(_MMSSMS_DB, sql_sms, env.controller)


_SIMPLE_SMS_MESSENGER_PKG = "com.simplemobiletools.smsmessenger"


def _restart_simple_sms_messenger(env: device.Device) -> None:
    """Best-effort silent refresh after raw SQL into mmssms.

    Only force-stops the app so it re-reads from the content provider next time
    it is opened. No foreground launch — initialization must stay silent.
    """
    try:
        device.issue_generic_request(
            ["shell", "am", "force-stop", _SIMPLE_SMS_MESSENGER_PKG],
            env.controller,
            timeout_sec=20.0,
        )
    except (RuntimeError, OSError, AttributeError, TypeError):
        pass


def start_sms_sent_normalizer(env: device.Device) -> None:
    """Start a background daemon on the device that auto-promotes outgoing SMS to SENT.

    On an Android emulator without a SIM card, the telephony layer stores outgoing
    messages as type=5 (FAILED) or type=4 (OUTBOX) instead of type=2 (SENT).
    This causes the messaging UI to display "failed", which can mislead the agent.

    This function launches a lightweight ``sh`` loop (via ``nohup``) that runs
    every second and flips any ``type IN (4,5,6)`` rows to ``type=2``.  The loop
    is best-effort: if the DB is momentarily locked it silently retries next cycle.

    Restoring the clean emulator snapshot at teardown stops the loop.
    """
    # One-liner: loop every second, UPDATE failed/queued/outbox to sent (type=2).
    # Redirects all output to /dev/null; nohup keeps it alive after the adb shell exits.
    cmd = (
        "nohup sh -c '"
        "while true; do "
        f"sqlite3 {_MMSSMS_DB} "
        '"UPDATE sms SET type=2 WHERE type IN (4,5,6);" '
        "2>/dev/null; "
        "sleep 1; "
        "done"
        "' >/dev/null 2>&1 &"
    )
    try:
        device.issue_generic_request(
            ["shell", cmd],
            env.controller,
            timeout_sec=10.0,
        )
    except (RuntimeError, OSError, AttributeError, TypeError) as e:
        logging.info("start_sms_sent_normalizer: could not start daemon: %s", e)


def _provider_threads_flag(sms_messages: dict[str, Any]) -> bool:
    """Tolerant read of the ``_provider_threads`` seeding flag; defaults to True.

    Simple SMS Messenger builds its conversation list by grouping the telephony
    provider on ``thread_id``.  Direct ``sqlite3`` inserts into ``mmssms.sms``
    (the legacy path) bypass the provider's thread auto-creation, leaving every
    row with ``thread_id = 0`` and no ``threads`` rows — so the app renders "No
    stored conversations." and number search returns nothing, even though the
    rows are present in ``content://sms``.  The thread-grouped path is therefore
    the correct default for every DC inbox-seeding task.

    Historical templates tried to opt in via ``_provider_threads`` but the flag
    was inconsistently authored across the template versions (missing entirely,
    mis-keyed as ``provider_threads`` without the underscore, or with a stray
    leading space ``" _provider_threads"``).  We accept any of those spellings
    and default to thread-grouped seeding when the flag is absent.  A template
    may still explicitly opt out with a falsey ``_provider_threads``.
    """
    for raw_key, value in sms_messages.items():
        if not isinstance(raw_key, str):
            continue
        if raw_key.strip().lstrip("_") == "provider_threads":
            return bool(value)
    return True


def seed_sms_inbox(
    env: device.Device,
    sms_messages: dict[str, Any],
    *,
    provider_threads: bool | None = None,
) -> None:
    """Clears SMS state and inserts inbox rows from template ``sms_messages``.

    **Default:** thread-grouped seeding (``canonical_addresses`` + ``threads`` +
    ``thread_id`` + hex-encoded UTF-8 bodies) followed by a silent Simple SMS
    Messenger refresh.  This is required for the seeded inbox to appear as
    conversations in the app (see :func:`_provider_threads_flag`); the legacy
    single-table path left messages unthreaded and therefore invisible in the UI.

    **Opt out:** set ``provider_threads=False`` (or ``"_provider_threads": false``
    under ``sms_messages`` in ``task_template.json``) to fall back to the legacy
    single-table inserts with quoted bodies.

    Args:
      env: Device env.
      sms_messages: Dict with ``target_messages`` / ``noise_messages`` / … lists.
      provider_threads: If set, overrides the template ``_provider_threads`` flag.
    """
    if provider_threads is None:
        use_threads = _provider_threads_flag(sms_messages)
    else:
        use_threads = provider_threads

    if use_threads:
        _seed_sms_inbox_with_provider_threads(env, sms_messages)
        _restart_simple_sms_messenger(env)
    else:
        _seed_sms_inbox_legacy(env, sms_messages)
    # Start background daemon so outgoing messages show as SENT (not FAILED) in
    # the UI.  On a SIM-less emulator the telephony layer writes type=5 (FAILED);
    # the daemon flips those rows to type=2 (SENT) within ~1 second.
    start_sms_sent_normalizer(env)


def _event_from_dict(d: dict[str, Any]) -> models.CalendarEvent:
    dt = datetime.datetime(
        d["year"],
        d["month"],
        d["day"],
        d["hour"],
        0,
        0,
        tzinfo=datetime.timezone.utc,
    )
    start_ts = int(dt.timestamp())
    end_ts = start_ts + int(d.get("duration_mins", 60)) * 60
    attendees_db = "[]"
    last_updated_ms = int(time.time() * 1000)
    import_id = f"{uuid.uuid4().hex}{int(time.time() * 1000)}"
    return models.CalendarEvent(
        start_ts=start_ts,
        end_ts=end_ts,
        title=d.get("title", ""),
        location=d.get("location", ""),
        description=d.get("description", ""),
        attendees=attendees_db,
        last_updated=last_updated_ms,
        import_id=import_id,
        source="simple-calendar",
        type=0,
    )


def seed_calendar_meeting_prep(env: device.Device, params: dict[str, Any]) -> None:
    """Calendar + Tasks + Contacts for CalendarMeetingPrepAndNotify."""
    cal = params.get("calendar_events") or {}
    events = [_event_from_dict(d) for d in cal.get("target_events", [])]
    events.extend(_event_from_dict(d) for d in cal.get("noise_events", []))
    storage.clear_calendar_db(env)
    if events:
        storage.add_events(events, env)

    tasks_block = params.get("tasks_app_data") or {}
    task_dicts: list[dict[str, Any]] = []
    task_dicts.extend(tasks_block.get("target_tasks", []))
    task_dicts.extend(tasks_block.get("noise_tasks", []))
    if task_dicts:
        storage.setup_task_state_with_database(task_dicts, env)

    contacts_block = params.get("contacts_data") or {}
    contacts.clear_contacts(env.controller)
    for c in contacts_block.get("target_contacts", []):
        contacts.add_contact_for_seed(c["name"], c["number"], env.controller, note=c.get("note"))
    for c in contacts_block.get("noise_contacts", []):
        contacts.add_contact_for_seed(c["name"], c["number"], env.controller, note=c.get("note"))


def _ensure_expense_db_silent(env: device.Device) -> None:
    """Silently create the expense DB directory and table if they don't exist.

    Avoids launching the Pro Expense app (which switches the UI). Uses direct
    ADB sqlite3 commands instead of the app's onboarding flow.
    """
    if storage.table_exists(_EXPENSE_TABLE, _EXPENSE_DB, env):
        return
    db_dir = "/data/data/com.arduia.expense/databases"
    device.issue_generic_request(["shell", "mkdir", "-p", db_dir], env.controller)
    create_sql = (
        "CREATE TABLE IF NOT EXISTS expense ("
        "expense_id INTEGER PRIMARY KEY AUTOINCREMENT, "
        "name TEXT NOT NULL DEFAULT '', "
        "amount INTEGER NOT NULL DEFAULT 0, "
        "category INTEGER NOT NULL DEFAULT 0, "
        "note TEXT DEFAULT '', "
        "created_date INTEGER NOT NULL DEFAULT 0, "
        "modified_date INTEGER NOT NULL DEFAULT 0"
        ");"
    )
    device.execute_sql_command(_EXPENSE_DB, create_sql, env.controller)


def seed_expense_records(env: device.Device, records: list[dict[str, Any]]) -> None:
    if not storage.table_exists(_EXPENSE_TABLE, _EXPENSE_DB, env):
        _ensure_expense_db_silent(env)
    storage.delete_all_rows_from_table(_EXPENSE_TABLE, _EXPENSE_DB, env, _EXPENSE_APP)
    expenses: list[models.Expense] = []
    for r in records:
        expenses.append(
            models.Expense(
                name=r.get("name", ""),
                amount=int(r.get("amount", 0)),
                category=int(r.get("category", 0)),
                note=r.get("note") or "",
                created_date=int(r.get("created_date", 0)),
                modified_date=int(r.get("modified_date", 0)),
                expense_id=int(r.get("expense_id", -1)),
            )
        )
    if expenses:
        storage.insert_rows_to_remote_db(
            expenses,
            "expense_id",
            _EXPENSE_TABLE,
            _EXPENSE_DB,
            _EXPENSE_APP,
            env,
        )


def seed_sms_colleague_trip_reimburse(env: device.Device, params: dict[str, Any]) -> None:
    """Colleague trip SMS + pre-seeded noise expense records for SmsColleagueTripReimburseToExpense.

    Seeds the inbox with the colleague's reimbursement message (plus noise_messages),
    then pre-populates Pro Expense with unrelated noise records so the agent must
    identify only the eligible rows without being confused by existing entries.
    """
    seed_sms_inbox(env, params.get("sms_messages") or {})
    seed_expense_records(env, params.get("expense_app_records") or [])


def seed_sms_expense_audit_report(env: device.Device, params: dict[str, Any]) -> None:
    """Bank SMS + pre-seeded Expense rows for SmsExpenseAuditAndReport.

    Clears Markor data dir so ``expense_audit.csv`` can be created fresh; seeds inbox
    (``bank_notifications`` / ``noise_sms`` / ``_provider_threads`` per template),
    then Pro Expense from either a flat ``expense_app_records`` list or a dict with
    ``confirmed_records`` and ``unverified_records``.
    """
    device.clear_directory(device.MARKOR_DATA, env.controller)
    seed_sms_inbox(env, params.get("sms_messages") or {})
    ear = params.get("expense_app_records")
    rows: list[dict[str, Any]]
    if isinstance(ear, dict):
        rows = []
        rows.extend(list(ear.get("confirmed_records") or []))
        rows.extend(list(ear.get("unverified_records") or []))
    else:
        rows = list(ear or [])
    seed_expense_records(env, rows)


def _ensure_broccoli_db_silent(env: device.Device) -> None:
    """Silently create the Broccoli recipe DB and table if they don't exist.

    Avoids launching the Broccoli app (which switches the UI). Uses direct
    ADB sqlite3 commands instead of the app's onboarding flow. Under normal
    operation restore_snapshot('broccoli app') already ensures the DB exists.
    """
    if storage.table_exists(_RECIPE_TABLE, _RECIPE_DB, env):
        return
    db_dir = "/data/data/com.flauschcode.broccoli/databases"
    device.issue_generic_request(["shell", "mkdir", "-p", db_dir], env.controller)
    create_sql = (
        "CREATE TABLE IF NOT EXISTS recipes ("
        "recipeId INTEGER PRIMARY KEY AUTOINCREMENT, "
        "title TEXT NOT NULL DEFAULT '', "
        "description TEXT DEFAULT '', "
        "servings TEXT DEFAULT '', "
        "preparationTime TEXT DEFAULT '', "
        "source TEXT DEFAULT '', "
        "ingredients TEXT DEFAULT '', "
        "directions TEXT DEFAULT '', "
        "favorite INTEGER NOT NULL DEFAULT 0, "
        "imageName TEXT DEFAULT ''"
        ");"
    )
    device.execute_sql_command(_RECIPE_DB, create_sql, env.controller)


def seed_recipe_records(env: device.Device, records: list[dict[str, Any]]) -> None:
    """Clears Broccoli recipes and inserts rows from ``records`` (see ``models.Recipe``)."""
    if not storage.table_exists(_RECIPE_TABLE, _RECIPE_DB, env):
        _ensure_broccoli_db_silent(env)
    storage.delete_all_rows_from_table(_RECIPE_TABLE, _RECIPE_DB, env, _RECIPE_APP)
    recipes: list[models.Recipe] = []
    for r in records:
        recipes.append(
            models.Recipe(
                title=r.get("title", ""),
                description=r.get("description", ""),
                servings=r.get("servings", ""),
                preparationTime=r.get("preparationTime", ""),
                source=r.get("source", ""),
                ingredients=r.get("ingredients", ""),
                directions=r.get("directions", ""),
                favorite=int(r.get("favorite", 0)),
                imageName=r.get("imageName", ""),
                recipeId=int(r.get("recipeId", -1)),
            )
        )
    if recipes:
        storage.insert_rows_to_remote_db(
            recipes,
            "recipeId",
            _RECIPE_TABLE,
            _RECIPE_DB,
            _RECIPE_APP,
            env,
        )


def _clear_music_dir_mp3s(env: device.Device) -> None:
    """Removes ``*.mp3`` directly under ``/sdcard/Music`` (does not wipe all internal storage)."""
    music_root = device.MUSIC_DATA.rstrip("/")
    # Pass as a single shell string so the device shell expands the glob correctly.
    # Using ["shell", "sh", "-c", cmd] would split sh -c's argument incorrectly.
    device.issue_generic_request(
        [
            "shell",
            f"find {shlex.quote(music_root)} -maxdepth 1 -name '*.mp3' -delete 2>/dev/null; true",
        ],
        env.controller,
    )


def seed_retro_music_library(
    env: device.Device,
    track_specs: list[dict[str, Any]],
    noise_tracks: list[dict[str, Any]] | None = None,
) -> None:
    """Clears Retro playlist DBs and ``Music/*.mp3``, writes MP3s, rescan.

    Each dict may include: ``filename`` (e.g. ``Night Drive.mp3``), optional ``title``,
    ``artist``, ``duration_ms``.
    """
    storage._clear_playlist_dbs(env)  # pylint: disable=protected-access
    _clear_music_dir_mp3s(env)
    noise_tracks = noise_tracks or []
    for spec in list(track_specs) + list(noise_tracks):
        fn = str(spec.get("filename") or "").strip()
        if not fn:
            continue
        remote = device.convert_to_posix_path(device.MUSIC_DATA, fn)
        base = fn.rsplit(".", 1)[0] if "." in fn else fn
        title = str(spec.get("title") or base)
        artist = spec.get("artist") or random.choice(media.COMMON_GIVEN_NAMES)
        dur = int(spec.get("duration_ms") or random.randint(3 * 60 * 1000, 5 * 60 * 1000))
        media.write_mp3_file_to_device(
            remote,
            env,
            title=title,
            artist=str(artist),
            duration_milliseconds=dur,
        )
    storage._scan_music_directory(env)  # pylint: disable=protected-access


_RETRO_PLAYLIST_DB = "/data/data/code.name.monkey.retromusic/databases/playlist.db"


def seed_retro_playlists_room(
    env: device.Device,
    playlists: list[dict[str, Any]],
) -> None:
    """Inserts Retro Room ``PlaylistEntity`` / ``SongEntity`` after library seeding.

    Call only after :func:`seed_retro_music_library` so ``Music/*.mp3`` paths exist.

    Each playlist dict: ``playlist_id`` (int), ``playlist_name`` (str), ``songs``
    list of dicts with ``filename``, ``title``, ``duration_ms``, optional
    ``track_number`` (defaults to 1..n), optional ``media_id``.
    """
    if not playlists:
        return
    device.close_app("retro music", env.controller)
    db_path = _RETRO_PLAYLIST_DB
    for pl in playlists:
        pid = int(pl["playlist_id"])
        pname = _sql_escape(str(pl["playlist_name"]))
        sql_pl = (
            f"INSERT INTO PlaylistEntity (playlist_id, playlist_name) VALUES ({pid}, '{pname}');"
        )
        device.execute_sql_command(db_path, sql_pl, env.controller)
        songs = pl.get("songs") or []
        for idx, song in enumerate(songs, start=1):
            fn = str(song["filename"])
            title = _sql_escape(str(song["title"]))
            dur = int(song["duration_ms"])
            tn = int(song.get("track_number", idx))
            fake_id = int(song.get("media_id", 30_000 + pid * 100 + tn))
            data_raw = device.convert_to_posix_path(device.MUSIC_DATA, fn)
            data_sql = _sql_escape(data_raw)
            sql_s = (
                "INSERT INTO SongEntity (playlist_creator_id, id, title, track_number, "
                "year, duration, data, date_modified, album_id, album_name, artist_id, "
                "artist_name, composer, album_artist) VALUES ("
                f"{pid}, {fake_id}, '{title}', {tn}, 2024, {dur}, '{data_sql}', 0, "
                "1, 'Seeding', 1, 'Artist', NULL, NULL);"
            )
            device.execute_sql_command(db_path, sql_s, env.controller)


def seed_calendar_events_for_dc(env: device.Device, params: dict[str, Any]) -> None:
    """Replaces Simple Calendar DB with ``calendar_events.target_events`` + ``noise_events``."""
    cal = params.get("calendar_events") or {}
    events = [_event_from_dict(d) for d in cal.get("target_events", [])]
    events.extend(_event_from_dict(d) for d in cal.get("noise_events", []))
    storage.clear_calendar_db(env)
    if events:
        storage.add_events(events, env)


def write_markor_file(env: device.Device, file_name: str, content: str) -> None:
    """Writes one text file under Markor without clearing the directory."""
    remote = device.convert_to_posix_path(device.MARKOR_DATA, file_name)
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=os.path.splitext(file_name)[1], delete=False, encoding="utf-8"
    ) as tmp:
        tmp.write(content)
        tmp_path = tmp.name
    try:
        device.copy_file_to_device(tmp_path, remote, env.controller)
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            logging.exception("Failed to remove temp file %s", tmp_path)


def seed_markor_text_file(env: device.Device, file_name: str, content: str) -> None:
    device.clear_directory(device.MARKOR_DATA, env.controller)
    write_markor_file(env, file_name, content)


def seed_download_file(env: device.Device, relative_or_abs: str, content: str) -> None:
    """Writes text content to Downloads (e.g. task.html)."""
    if relative_or_abs.startswith("/storage/"):
        remote = relative_or_abs
    else:
        remote = device.convert_to_posix_path(device.DOWNLOAD_DATA, relative_or_abs)
    base = os.path.basename(remote)
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=os.path.splitext(base)[1], delete=False, encoding="utf-8"
    ) as tmp:
        tmp.write(content)
        tmp_path = tmp.name
    try:
        device.copy_file_to_device(tmp_path, remote, env.controller)
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            logging.exception("Failed to remove temp file %s", tmp_path)


def seed_chrome_invite_task(env: device.Device, params: dict[str, Any]) -> None:
    """Clears Downloads, writes HTML invite, then seeds contacts for ChromeInviteCodeAndSmsSend."""
    device.clear_download_filesystem_and_mediastore(env.controller)
    path = params.get("path", "/storage/emulated/0/Download/task.html")
    html = params.get("content", "")
    seed_download_file(env, path, html)
    contacts.clear_contacts(env.controller)
    for c in params.get("target_contacts", []):
        contacts.add_contact_for_seed(c["name"], c["number"], env.controller, note=c.get("note"))
    for c in params.get("noise_contacts", []):
        contacts.add_contact_for_seed(c["name"], c["number"], env.controller, note=c.get("note"))
    for raw_name in params.get("starred_contact_names") or []:
        n = str(raw_name).strip()
        if n:
            contacts.set_contact_starred_by_display_name(n, env.controller, starred=True)

    call_block = params.get("call_log") or {}
    call_specs: list[dict[str, Any]] = list(call_block.get("call_specs") or [])
    if call_specs:
        seed_call_log_from_specs(
            env,
            call_specs,
            shuffle_durations=bool(call_block.get("shuffle_durations", False)),
            duration_min_sec=int(call_block.get("duration_min_sec", 15)),
            duration_max_sec=int(call_block.get("duration_max_sec", 420)),
        )


def seed_download_files(env: device.Device, files: list[dict[str, Any]]) -> None:
    """Writes multiple text files under Downloads (relative names or absolute paths)."""
    for f in files:
        rel = f.get("relative_or_abs") or f.get("file_name", "")
        seed_download_file(env, rel, f.get("content", ""))


def seed_download_file_nested(env: device.Device, relative_path: str, content: str) -> None:
    """Writes a file under Downloads, creating parent directories (e.g. date folders)."""
    relative_path = relative_path.lstrip("/")
    remote = device.convert_to_posix_path(device.DOWNLOAD_DATA, relative_path)
    parent = os.path.dirname(remote)
    device.issue_generic_request(["shell", "mkdir", "-p", parent], env.controller)
    base = os.path.basename(remote)
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=os.path.splitext(base)[1], delete=False, encoding="utf-8"
    ) as tmp:
        tmp.write(content)
        tmp_path = tmp.name
    try:
        device.copy_file_to_device(tmp_path, remote, env.controller)
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            logging.exception("Failed to remove temp file %s", tmp_path)


def flatten_download_nested_spec(
    spec: list[dict[str, Any]] | dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Normalize nested download seed: list of file dicts, or dict with ``target_files`` + ``additional_files``.

    Legacy alias: ``noise_files`` is treated like ``additional_files`` if the latter is absent.
    """
    if isinstance(spec, dict):
        rows: list[dict[str, Any]] = []
        rows.extend(spec.get("target_files") or [])
        rows.extend(spec.get("additional_files") or spec.get("noise_files") or [])
        return rows
    return list(spec or [])


def seed_download_nested_files(
    env: device.Device,
    files: list[dict[str, Any]] | dict[str, Any] | None,
) -> None:
    """Clears Downloads and writes nested-path files (keys: ``relative_path``, ``content``).

    ``files`` may be a list or a dict with ``target_files`` / ``additional_files`` (see
    ``flatten_download_nested_spec``).
    """
    device.clear_download_filesystem_and_mediastore(env.controller)
    for f in flatten_download_nested_spec(files):
        rel = f.get("relative_path") or f.get("relative_or_abs", "")
        if not rel:
            continue
        seed_download_file_nested(env, rel, f.get("content", ""))


def expense_records_from_params(params: dict[str, Any]) -> list[dict[str, Any]]:
    """Merge expense rows from ``expense_seed`` or fall back to ``expense_app_records`` list."""
    es = params.get("expense_seed")
    if isinstance(es, dict):
        return list(es.get("target_records") or []) + list(es.get("existing_records") or [])
    return list(params.get("expense_app_records") or [])


def recipe_records_from_params(params: dict[str, Any]) -> list[dict[str, Any]]:
    """Merge Broccoli seed rows from ``recipe_seed`` or fall back to ``recipe_app_records`` list."""
    rs = params.get("recipe_seed")
    if isinstance(rs, dict):
        return list(rs.get("purge_targets") or []) + list(rs.get("retained_records") or [])
    return list(params.get("recipe_app_records") or [])


def seed_contacts_if_specified(env: device.Device, params: dict[str, Any]) -> None:
    """If ``contacts_data`` lists any rows, clear contacts then insert target + additional.

    ``additional_contacts`` is preferred; ``noise_contacts`` is accepted as an alias.
    """
    block = params.get("contacts_data")
    if not isinstance(block, dict):
        return
    targets = list(block.get("target_contacts") or [])
    extra = list(block.get("additional_contacts") or block.get("noise_contacts") or [])
    if not targets and not extra:
        return
    contacts.clear_contacts(env.controller)
    time.sleep(1.5)  # let contacts provider restart after pm clear
    for c in targets:
        contacts.add_contact_for_seed(c["name"], c["number"], env.controller, note=c.get("note"))
    for c in extra:
        contacts.add_contact_for_seed(c["name"], c["number"], env.controller, note=c.get("note"))


def seed_closed_project_files_and_contacts(env: device.Device, params: dict[str, Any]) -> None:
    """Downloads text files + Contacts for FilesClosedProjectContactDelete."""
    device.clear_download_filesystem_and_mediastore(env.controller)
    seed_download_files(env, params.get("download_files") or [])
    contacts.clear_contacts(env.controller)
    block = params.get("contacts_data") or {}
    for c in block.get("target_contacts", []):
        contacts.add_contact_for_seed(c["name"], c["number"], env.controller, note=c.get("note"))
    for c in block.get("noise_contacts", []):
        contacts.add_contact_for_seed(c["name"], c["number"], env.controller, note=c.get("note"))


def seed_david_clients_to_contacts(env: device.Device, params: dict[str, Any]) -> None:
    """Inbox SMS (David) + optional noise contacts only — agent adds client contacts."""
    sms = params.get("sms_messages") or {}
    seed_sms_inbox(env, sms)
    contacts.clear_contacts(env.controller)
    for c in (params.get("contacts_data") or {}).get("noise_contacts", []):
        contacts.add_contact_for_seed(c["name"], c["number"], env.controller, note=c.get("note"))


def _insert_call_log_row(
    env: device.Device,
    number: str,
    date_ms: int,
    duration_sec: int,
    call_type: int,
) -> None:
    # adb joins args after 'shell' with spaces and the device shell re-parses
    # them, so quote every token: numbers with spaces (e.g. "+1 555 0100")
    # would otherwise split into separate arguments.
    # :l: = 64-bit long for date_ms; :i: overflows for ms-epoch timestamps.
    device.issue_generic_request(
        [
            "shell",
            shlex.join(
                [
                    "content",
                    "insert",
                    "--uri",
                    "content://call_log/calls",
                    "--bind",
                    f"number:s:{number}",
                    "--bind",
                    f"date:l:{date_ms}",
                    "--bind",
                    f"duration:i:{duration_sec}",
                    "--bind",
                    f"type:i:{call_type}",
                    "--bind",
                    "new:i:1",
                ]
            ),
        ],
        env.controller,
        timeout_sec=60.0,
    )


def seed_call_log_from_specs(
    env: device.Device,
    specs: list[dict[str, Any]],
    *,
    shuffle_durations: bool = False,
    duration_min_sec: int = 15,
    duration_max_sec: int = 420,
) -> None:
    """Clears call history and inserts synthetic rows (frequency controlled by call_count).

    If shuffle_durations is True, each row gets a random duration in
    [duration_min_sec, duration_max_sec] and assignments are shuffled so duration
    order is uncorrelated with insertion/time order (environmental noise).

    Timestamps are anchored to the emulator's frozen clock (device.DT,
    Oct 15 2023) so the Phone app shows the calls in its "recent" window.
    Using the host machine's time.time() would produce 2026 timestamps that appear
    as "future" calls to the emulator and would be hidden from the call history UI.
    """
    device.clear_android_emulator_call_log(env.controller)
    now_ms = int(device.DT.timestamp() * 1000)
    day_ms = 24 * 3600 * 1000
    rows: list[tuple[str, int, int, int]] = []
    for spec in specs:
        number = str(spec.get("number", ""))
        n_calls = int(spec.get("call_count", 1))
        duration_sec = int(spec.get("duration_sec", 40))
        call_type = int(spec.get("type", 2))
        # days_back_min/max control the age window for this spec's calls.
        # Default (0–7) → within the task's "last 7 days" window (visible & counted).
        # Setting days_back_min=8, days_back_max=30 produces out-of-window calls that
        # appear in the full call history but should NOT be counted by the agent.
        days_back_min = float(spec.get("days_back_min", 0))
        days_back_max = float(spec.get("days_back_max", 7))
        for i in range(n_calls):
            frac = (i + 1) / max(n_calls + 1, 2)
            days_back = days_back_min + frac * (days_back_max - days_back_min) * 0.99
            date_ms = now_ms - int(days_back * day_ms)
            rows.append((number, date_ms, duration_sec, call_type))

    if shuffle_durations:
        new_durations = [random.randint(duration_min_sec, duration_max_sec) for _ in rows]
        random.shuffle(new_durations)
        rows = [(rows[i][0], rows[i][1], new_durations[i], rows[i][3]) for i in range(len(rows))]

    for number, date_ms, duration_sec, call_type in rows:
        _insert_call_log_row(env, number, date_ms, duration_sec, call_type)


def seed_call_log_top_favorites(env: device.Device, params: dict[str, Any]) -> None:
    """Call log (past week) + Contacts for CallLogTopContactsFavorite."""
    # Clear contacts FIRST: clear_contacts does `pm clear com.android.providers.contacts`
    # which wipes the entire data dir including calllog.db.  Call log must be seeded AFTER.
    contacts.clear_contacts(env.controller)
    block = params.get("contacts_data") or {}
    for c in block.get("target_contacts", []):
        contacts.add_contact_for_seed(c["name"], c["number"], env.controller, note=c.get("note"))
    for c in block.get("noise_contacts", []):
        contacts.add_contact_for_seed(c["name"], c["number"], env.controller, note=c.get("note"))
    # Seed call log AFTER contacts are in place (clear_contacts wipes calllog.db too).
    call_block = params.get("call_log") or {}
    specs: list[dict[str, Any]] = list(call_block.get("call_specs") or [])
    seed_call_log_from_specs(env, specs)


_VLC_DB = "/data/data/org.videolan.vlc/app_db/vlc_media.db"
_VLC_APP = "vlc"
_VLC_FOLDER_MRL = "file:///storage/emulated/0/VLCVideos/"


def _remote_file_size_bytes(env: device.Device, posix_path: str) -> int:
    """Best-effort size for a path on device (toybox ``stat``)."""
    escaped = posix_path.replace("'", "'\\''")
    r = device.issue_generic_request(
        ["shell", f"stat -c %s '{escaped}' 2>/dev/null || echo 0"],
        env.controller,
        timeout_sec=20.0,
    )
    raw = (r.output or b"").decode(errors="replace").strip().split()
    if not raw:
        return 0
    try:
        return max(0, int(raw[0]))
    except ValueError:
        return 0


def _nudge_vlc_to_scan_library(env: device.Device) -> None:
    """Foreground VLC briefly so MediaParsingService indexes ``VLCVideos`` (newer APK UI).

    With VideoTrack rows already pre-populated in the DB (see
    ``_insert_vlc_media_entries``), VLC's MediaParsingService only needs to
    verify file presence rather than re-parsing each video, so the scan
    completes much faster than without VideoTrack entries.
    """
    if os.environ.get("DATASCOPE_SKIP_VLC_FOREGROUND_SCAN", "").strip().lower() in (
        "1",
        "true",
        "yes",
    ):
        return
    try:
        device.launch_app(_VLC_APP, env.controller)
        time.sleep(25.0)
    except (RuntimeError, OSError, AttributeError, TypeError):
        logging.warning("VLC foreground nudge failed; library may stay empty until manual open.")
    finally:
        device.close_app(_VLC_APP, env.controller)


def _insert_vlc_media_entries(
    env: device.Device,
    filenames: list[str],
    file_sizes: dict[str, int] | None = None,
    video_meta: dict[str, dict] | None = None,
) -> None:
    """Directly writes Media+File+VideoTrack rows into vlc_media.db so files appear instantly.

    This bypasses VLC's background MediaParsingService scan, which would
    otherwise require opening the app and waiting several seconds.

    ``video_meta`` maps filename → dict with optional keys:
      width (int), height (int), fps (int), duration_ms (int).
    When provided, a VideoTrack row is inserted immediately so VLC's Videos
    library shows the entry without needing to re-parse the file first.
    """
    with env.controller.pull_file(_VLC_DB) as local_dir:
        local_db = os.path.join(local_dir, "vlc_media.db")
        conn = _sqlite3.connect(local_db)
        cursor = conn.cursor()

        # Resolve folder_id and device_id for the VLCVideos directory.
        cursor.execute(
            "SELECT id_folder, device_id FROM Folder WHERE path=?",
            (_VLC_FOLDER_MRL,),
        )
        row = cursor.fetchone()
        if row is None:
            # Folder not yet tracked — insert it linked to the first device.
            cursor.execute("SELECT id_device FROM Device LIMIT 1")
            dev = cursor.fetchone()
            device_id = dev[0] if dev else 1
            cursor.execute(
                "INSERT OR IGNORE INTO Folder"
                "(path, name, is_banned, device_id, is_removable)"
                " VALUES(?, 'VLCVideos', 0, ?, 0)",
                (_VLC_FOLDER_MRL, device_id),
            )
            cursor.execute(
                "SELECT id_folder, device_id FROM Folder WHERE path=?",
                (_VLC_FOLDER_MRL,),
            )
            row = cursor.fetchone()
        folder_id, device_id = row

        # Wipe all MediaGroups that belong to VLCVideos media so we can re-create
        # them as forced singletons (one group per file = flat, un-grouped list).
        cursor.execute(
            "DELETE FROM MediaGroup WHERE id_group IN"
            " (SELECT DISTINCT group_id FROM Media"
            "  WHERE folder_id=? AND group_id IS NOT NULL)",
            (folder_id,),
        )

        now = int(time.time())
        for fn in filenames:
            mrl = f"{_VLC_FOLDER_MRL}{fn}"
            # Remove stale entries for this exact file, including orphaned VideoTrack rows.
            cursor.execute("DELETE FROM File WHERE mrl=?", (mrl,))
            cursor.execute(
                "SELECT id_media FROM Media WHERE filename=? AND folder_id=?",
                (fn, folder_id),
            )
            old_rows = cursor.fetchall()
            for (old_mid,) in old_rows:
                cursor.execute("DELETE FROM VideoTrack WHERE media_id=?", (old_mid,))
            cursor.execute(
                "DELETE FROM Media WHERE filename=? AND folder_id=?",
                (fn, folder_id),
            )

            meta = (video_meta or {}).get(fn) or {}
            width = int(meta.get("width", 320))
            height = int(meta.get("height", 240))
            fps = max(1, int(meta.get("fps", 1)))
            duration_ms = int(meta.get("duration_ms", -1))

            # Create a forced-singleton MediaGroup for this file so VLC shows every
            # video individually instead of auto-grouping by filename prefix.
            # nb_video starts at 0; it will be incremented to 1 by the SQLite
            # trigger `media_group_update_nb_media_types` below when we UPDATE
            # Media.group_id from NULL → the new id (INSERT won't fire that trigger).
            group_name = fn[:-4] if fn.lower().endswith(".mp4") else fn
            cursor.execute(
                "INSERT INTO MediaGroup"
                "(name, nb_video, nb_present_video, duration,"
                " creation_date, last_modification_date,"
                " user_interacted, forced_singleton)"
                " VALUES(?, 0, 0, ?, ?, ?, 0, 1)",
                (group_name, max(0, duration_ms), now, now),
            )
            group_id = cursor.lastrowid

            # Insert Media WITHOUT group_id first (group_id=NULL).
            # The trigger `media_group_update_nb_media_types` only fires on UPDATE
            # of group_id, not INSERT — so we insert without group_id and then
            # update it to fire the trigger and get nb_video incremented to 1.
            cursor.execute(
                "INSERT INTO Media"
                "(type, subtype, duration, last_position, last_time,"
                " play_count, insertion_date, filename, is_present,"
                " device_id, folder_id, import_type)"
                " VALUES(1, 0, ?, -1.0, -1, 0, ?, ?, 1, ?, ?, 0)",
                (duration_ms, now, fn, device_id, folder_id),
            )
            media_id = cursor.lastrowid
            # UPDATE group_id from NULL → group_id fires the trigger →
            # MediaGroup.nb_video increments 0 → 1 immediately in the DB.
            # This means VLC shows the Videos tab without any "Loading..." delay
            # when the user manually opens VLC after the task is seeded.
            cursor.execute(
                "UPDATE Media SET group_id=? WHERE id_media=?",
                (group_id, media_id),
            )
            fsize = 0
            if file_sizes:
                fsize = int(file_sizes.get(fn) or 0)
            # is_external=1: paths under /storage/emulated/0 are shared storage; 0
            # often hides entries in the «Video» library on current VLC Android builds.
            cursor.execute(
                "INSERT INTO File"
                "(media_id, mrl, type, last_modification_date,"
                " size, folder_id, is_removable, is_external, is_network)"
                " VALUES(?, ?, 0, ?, ?, ?, 0, 1, 0)",
                (media_id, mrl, now, fsize, folder_id),
            )
            # Insert VideoTrack so VLC shows the entry in the Videos library immediately
            # without waiting for its MediaParsingService to re-parse the file.
            # Codec "mp4v" matches OpenCV's VideoWriter default (mp4v/MPEG-4 Part-2);
            # if ffmpeg was used as fallback the actual codec is "avc1" but VLC will
            # correct this on its next file parse — the important thing is that a
            # VideoTrack row with valid duration exists so VLC skips the slow parse.
            bitrate = int(fsize * 8 / max(1, duration_ms / 1000)) if duration_ms > 0 else 0
            cursor.execute(
                "INSERT INTO VideoTrack"
                "(codec, width, height, fps_num, fps_den, bitrate,"
                " sar_num, sar_den, media_id)"
                " VALUES(?, ?, ?, ?, 1, ?, 0, 0, ?)",
                ("mp4v", width, height, fps, bitrate, media_id),
            )

        conn.commit()
        storage.finalize_sqlite_connection_after_write(conn)
        env.controller.push_file(local_db, _VLC_DB)
    device.close_app(_VLC_APP, env.controller)


def _clear_vlc_videos_dir(env: device.Device, root: str) -> None:
    """Removes ``*.mp4`` directly under ``root`` (``VlcApp.videos_path``)."""
    qroot = shlex.quote(root)
    device.issue_generic_request(
        [
            "shell",
            f"find {qroot} -maxdepth 1 -name '*.mp4' -delete 2>/dev/null; true",
        ],
        env.controller,
    )


def _require_vlc_mp4s_on_device(
    env: device.Device,
    root: str,
    basenames: list[str],
) -> None:
    """Raises if any expected mp4 is missing or zero-length (fail loud)."""
    missing: list[str] = []
    for fn in basenames:
        p = device.convert_to_posix_path(root, fn)
        qp = shlex.quote(p)
        r = device.issue_generic_request(
            ["shell", f"if test -s {qp}; then echo OK; else echo NO; fi"],
            env.controller,
            timeout_sec=25.0,
        )
        out = (r.output or b"").decode(errors="replace").strip()
        if "OK" not in out:
            missing.append(fn)
    if not missing:
        return
    ls_r = device.issue_generic_request(
        ["shell", f"ls -la {shlex.quote(root)} 2>&1"],
        env.controller,
        timeout_sec=25.0,
    )
    ls_txt = (ls_r.output or b"").decode(errors="replace")
    raise RuntimeError(
        "VLC seed verification failed: these files are missing or empty on device: "
        f"{missing!s}\nls {root}:\n{ls_txt}"
    )


def _trigger_media_scan_dir(env: device.Device, absolute_dir: str) -> None:
    """Try directory scan (API-dependent); best-effort."""
    uri = "file://" + absolute_dir.rstrip("/") + "/"
    # adb joins everything after 'shell' with spaces and the device shell
    # re-parses it, so the URI must be quoted or paths with spaces/parens
    # (e.g. "artist_sofia_04 (1).mp4") break the broadcast.
    device.issue_generic_request(
        [
            "shell",
            shlex.join(
                [
                    "am",
                    "broadcast",
                    "-a",
                    "android.intent.action.MEDIA_SCANNER_SCAN_DIR",
                    "-d",
                    uri,
                ]
            ),
        ],
        env.controller,
    )


def _trigger_media_scan_file(env: device.Device, absolute_path: str) -> None:
    """Best-effort legacy scan so new files show up in storage/VLC sooner."""
    uri = "file://" + absolute_path
    device.issue_generic_request(
        [
            "shell",
            shlex.join(
                [
                    "am",
                    "broadcast",
                    "-a",
                    "android.intent.action.MEDIA_SCANNER_SCAN_FILE",
                    "-d",
                    uri,
                ]
            ),
        ],
        env.controller,
    )


def seed_vlc_videos(
    env: device.Device,
    video_specs: list[dict[str, Any]],
    noise_videos: list[dict[str, Any]] | None = None,
) -> None:
    """Clears VLC playlists and video folder, writes MPEGs to VLCVideos.

    Deliberately does NOT clear the Media table so that VLC can display the
    newly written files immediately without waiting for a background rescan.
    Only Playlist and PlaylistMediaRelation are wiped to ensure a clean slate
    for playlist-related tasks.  VLC will update stale/missing media entries
    automatically the next time its MediaParsingService runs (on app open).

    **Order:** write and verify mp4s on disk *before* any step that launches VLC
    for sqlite (otherwise the first VLC open often sees an empty folder).
    """
    root = device.VIDEOS.rstrip("/")
    device.issue_generic_request(
        ["shell", f"mkdir -p {shlex.quote(root)}"],
        env.controller,
    )
    device.issue_generic_request(
        ["shell", f"chmod 777 {shlex.quote(root)}"],
        env.controller,
    )
    _clear_vlc_videos_dir(env, root)

    noise_videos = noise_videos or []
    file_sizes: dict[str, int] = {}
    video_meta: dict[str, dict] = {}
    for spec in list(video_specs) + list(noise_videos):
        fn = str(spec.get("filename") or "").strip()
        if not fn:
            continue
        raw_msgs = spec.get("messages")
        if raw_msgs is None:
            msgs = [media.generate_random_string(8)]
        elif isinstance(raw_msgs, str):
            msgs = [raw_msgs]
        else:
            msgs = list(raw_msgs)
        fps = int(spec.get("fps", 1))
        message_display_time = int(spec.get("message_display_time", 45))
        width = int(spec.get("width", 320))
        height = int(spec.get("height", 240))
        media.write_video_file_to_device(
            fn,
            device.VIDEOS,
            env,
            messages=msgs,
            fps=fps,
            message_display_time=message_display_time,
            width=width,
            height=height,
        )
        device_path = device.convert_to_posix_path(root, fn)
        _trigger_media_scan_file(env, device_path)
        file_sizes[fn] = _remote_file_size_bytes(env, device_path)
        duration_ms = len(msgs) * message_display_time * 1000
        video_meta[fn] = {
            "width": width,
            "height": height,
            "fps": fps,
            "duration_ms": duration_ms,
        }
    all_fns = [
        str(s.get("filename") or "").strip()
        for s in list(video_specs) + list(noise_videos)
        if str(s.get("filename") or "").strip()
    ]
    if all_fns:
        _require_vlc_mp4s_on_device(env, root, all_fns)
        _trigger_media_scan_dir(env, root)

    storage.delete_all_rows_from_table("Playlist", _VLC_DB, env, _VLC_APP)
    storage.delete_all_rows_from_table("PlaylistMediaRelation", _VLC_DB, env, _VLC_APP)

    if all_fns:
        _insert_vlc_media_entries(
            env, all_fns, file_sizes=file_sizes or None, video_meta=video_meta or None
        )
        _nudge_vlc_to_scan_library(env)
        _require_vlc_mp4s_on_device(env, root, all_fns)


def build_gallery_image_with_text(
    env: device.Device,
    file_name: str,
    text_on_image: str,
    font_size: int = 22,
) -> None:
    """Builds a JPEG with ``text_on_image`` rendered via PIL and pushes it to DCIM.

    Uses :func:`media.write_to_gallery`, which internally calls
    :func:`media._draw_text` to rasterize text on a white background.

    Simple Gallery Pro reads from ``device.GALLERY_DATA`` (typically DCIM).

    Args:
      env: Async env with controller for adb push / app close.
      file_name: Basename under DCIM (e.g. ``agent_batch_001.jpg``).
      text_on_image: Full string to draw on the image (supports ``\\n`` for multiple lines).
      font_size: Text size in pixels (smaller values fit long lines on screen).
    """
    media.write_to_gallery(text_on_image, file_name, env, font_size=font_size)


def seed_gallery_dcim_text_images(env: device.Device, images: list[dict[str, Any]]) -> None:
    """Renders text onto JPEGs in DCIM / Simple Gallery Pro folder (does not clear Markor)."""
    for img in images:
        fn = str(img.get("file_name", "card.jpg"))
        label = str(img.get("text_on_image", img.get("label_on_image", "")))
        fs = int(img.get("font_size", 18))
        build_gallery_image_with_text(env, fn, label, font_size=fs)


def seed_gallery_images_for_markor(env: device.Device, params: dict[str, Any]) -> None:
    """Seeds DCIM with text-on-image JPEGs + clears Markor.

    ``gallery_images`` may be:
    - a dict with ``target_images`` / ``noise_images`` sub-lists (preferred), or
    - a flat list (legacy).  Both sub-lists are seeded; only the file-name prefix
      determines which images the agent should process.
    """
    device.clear_directory(device.MARKOR_DATA, env.controller)
    raw = params.get("gallery_images") or []
    if isinstance(raw, dict):
        all_imgs: list[dict] = list(raw.get("target_images") or []) + list(
            raw.get("noise_images") or []
        )
    else:
        all_imgs = list(raw)
    for img in all_imgs:
        fn = str(img.get("file_name", "photo.jpg"))
        label = str(img.get("label_on_image", img.get("text_on_image", "img")))
        font_size = int(img.get("font_size", 22))
        build_gallery_image_with_text(env, fn, label, font_size=font_size)


def seed_work_ddmm_files_for_merge_csv(env: device.Device, params: dict[str, Any]) -> None:
    """Downloads work_ddmmyyyy target files + noise files + empty Markor for merged CSV task.

    Clears both Download and Markor before seeding so the function is self-contained
    regardless of whether a global reset was performed before calling it.
    """
    device.clear_download_filesystem_and_mediastore(env.controller)
    device.clear_directory(device.MARKOR_DATA, env.controller)
    dl = params.get("download_files") or {}
    if isinstance(dl, dict):
        all_files = (dl.get("target_files") or []) + (dl.get("noise_files") or [])
    else:
        all_files = dl
    seed_download_files(env, all_files)


def seed_sms_agent_phone_markor(env: device.Device, params: dict[str, Any]) -> None:
    """Inbox SMS (agent phone) + empty Markor; no stale Downloads backup from prior runs."""
    device.clear_directory(device.MARKOR_DATA, env.controller)
    out_dl = str((params.get("output_download_file") or "agent_phone_log.txt")).strip()
    if out_dl:
        device.remove_single_file(out_dl, device.DOWNLOAD_DATA, env.controller)
    seed_sms_inbox(env, params.get("sms_messages") or {})


def seed_call_log_and_markor_contact_todo(env: device.Device, params: dict[str, Any]) -> None:
    """Call history + pre-seeded Markor contact todo list."""
    device.clear_directory(device.MARKOR_DATA, env.controller)
    call_block = params.get("call_log") or {}
    seed_call_log_from_specs(env, list(call_block.get("call_specs") or []))
    mf = params.get("markor_file") or {}
    name = mf.get("file_name", "contact_todo.md")
    write_markor_file(env, name, mf.get("content", ""))


def _seed_calendar_events_only(env: device.Device, params: dict[str, Any]) -> None:
    cal = params.get("calendar_events") or {}
    events = [_event_from_dict(d) for d in cal.get("target_events", [])]
    events.extend(_event_from_dict(d) for d in cal.get("noise_events", []))
    storage.clear_calendar_db(env)
    if events:
        storage.add_events(events, env)


def seed_sms_david_bugfix_calendar(env: device.Device, params: dict[str, Any]) -> None:
    """Empty calendar + David SMS (bug-fix related) for SmsDavidBugfixToCalendar."""
    storage.clear_calendar_db(env)
    seed_sms_inbox(env, params.get("sms_messages") or {})


def seed_work_txt_files_calendar(env: device.Device, params: dict[str, Any]) -> None:
    """Empty calendar + work txt (target + noise) in Downloads; optional family SMS."""
    storage.clear_calendar_db(env)
    device.clear_download_filesystem_and_mediastore(env.controller)
    dl = params.get("download_files") or {}
    if isinstance(dl, dict):
        all_files = (dl.get("target_files") or []) + (dl.get("noise_files") or [])
    else:
        all_files = dl
    seed_download_files(env, all_files)
    sms = params.get("sms_messages") or {}
    if sms:
        seed_sms_inbox(env, sms)


_DESKCLOCK_PKG = "com.google.android.deskclock"
# DeskClock stores its data in device-encrypted storage, not the regular data dir.
_DESKCLOCK_ALARMS_DB = "/data/user_de/0/com.google.android.deskclock/databases/alarms.db"
_DESKCLOCK_DB_DIR = "/data/user_de/0/com.google.android.deskclock/databases"
_DESKCLOCK_APP_DIR = "/data/user_de/0/com.google.android.deskclock"


def _seed_clock_alarms_silent(env: device.Device, specs: list[dict[str, Any]]) -> None:
    """Insert noise alarms directly into DeskClock's DB — no UI, no intent.

    After ``pm clear`` the databases directory does not exist.  We create it,
    write the schema, insert rows, and fix ownership so DeskClock can read the
    file when opened.  The ownership UID/GID is read from the app's user_de
    directory so it works regardless of which app UID Android assigned.
    """
    if not specs:
        return
    ctrl = env.controller

    # Create DB directory.
    device.issue_generic_request(["shell", "mkdir", "-p", _DESKCLOCK_DB_DIR], ctrl)

    # Create tables matching DeskClock's ClockDatabaseHelper schema.
    # IMPORTANT: set user_version to the app's expected schema version (12) so
    # that SQLiteOpenHelper skips onCreate() when DeskClock first opens the DB.
    # Without this, DeskClock runs CREATE TABLE (no IF NOT EXISTS) and crashes.
    device.execute_sql_command(
        _DESKCLOCK_ALARMS_DB,
        "CREATE TABLE IF NOT EXISTS alarm_templates ("
        "_id INTEGER PRIMARY KEY AUTOINCREMENT, "
        "external_uuid TEXT, "
        "hour INTEGER NOT NULL, "
        "minutes INTEGER NOT NULL, "
        "daysofweek INTEGER NOT NULL DEFAULT 0, "
        "blackout_start TEXT, blackout_end TEXT, "
        "enabled INTEGER NOT NULL DEFAULT 1, "
        "vibrate INTEGER NOT NULL DEFAULT 1, "
        "label TEXT NOT NULL DEFAULT '', "
        "ringtone TEXT, "
        "delete_after_use INTEGER NOT NULL DEFAULT 0, "
        "wakeup INTEGER NOT NULL DEFAULT 0, "
        "workflow_label TEXT, workflow_data TEXT);"
        "CREATE TABLE IF NOT EXISTS alarm_instances ("
        "_id INTEGER PRIMARY KEY AUTOINCREMENT, "
        "year INTEGER NOT NULL, month INTEGER NOT NULL, "
        "day INTEGER NOT NULL, hour INTEGER NOT NULL, "
        "minutes INTEGER NOT NULL, vibrate INTEGER NOT NULL, "
        "label TEXT NOT NULL DEFAULT '', ringtone TEXT, "
        "alarm_state INTEGER NOT NULL, "
        "wakeup INTEGER NOT NULL DEFAULT 0, "
        "missed_reason_id INTEGER NOT NULL DEFAULT -1, "
        "missed_reason_args TEXT, "
        "alarm_id INTEGER REFERENCES alarm_templates (_id) ON DELETE CASCADE);"
        "PRAGMA user_version = 12;",
        ctrl,
    )

    # Build all INSERT statements and execute in a single ADB round-trip.
    insert_stmts = []
    for s in specs:
        if not isinstance(s, dict):
            continue
        try:
            hour = int(s["hour"])
            minutes = int(s.get("minutes", 0))
        except (KeyError, TypeError, ValueError):
            continue
        label = str(s.get("label", "")).strip().replace("'", "''")
        insert_stmts.append(
            f"INSERT INTO alarm_templates "
            f"(hour, minutes, daysofweek, enabled, vibrate, label, "
            f"delete_after_use, wakeup) "
            f"VALUES ({hour}, {minutes}, 0, 1, 1, '{label}', 0, 0);"
        )
    if insert_stmts:
        device.execute_sql_command(_DESKCLOCK_ALARMS_DB, "".join(insert_stmts), ctrl)

    # Fix ownership so DeskClock (non-root) can read the file.
    # Pass as a single shell string so the gRPC bridge doesn't split the command.
    device.issue_generic_request(
        [
            "shell",
            f'OWN=$(stat -c %u:%g {_DESKCLOCK_APP_DIR}); chown -R "$OWN" {_DESKCLOCK_DB_DIR}',
        ],
        ctrl,
    )


def seed_today_calendar_clock_task(env: device.Device, params: dict[str, Any]) -> None:
    """Today's calendar events + empty Markor for alarm proof file (CalendarTodayAlarmsInClock).

    Wipes DeskClock (pm clear covers both /data/data and /data/user_de), then
    inserts noise alarms directly into the DB via SQL — completely silent, no
    UI switch, no default alarm creation.

    After all noise alarms are on the device, captures the Jaccard FP baseline
    by reading the **actual device alarm state**.  This is the canonical source
    of "what the environment provided before the agent ran", so validation can
    exclude those alarms from FP without relying on template metadata or a
    separate pipeline-level baseline-capture call.
    """
    device.clear_directory(device.MARKOR_DATA, env.controller)
    # pm clear wipes both /data/data/... and /data/user_de/0/... (device-encrypted).
    device.clear_app_data(_DESKCLOCK_PKG, env.controller)
    _seed_calendar_events_only(env, params)
    clock_noise = params.get("clock_noise_alarms") or []
    if clock_noise:
        _seed_clock_alarms_silent(env, list(clock_noise))
    # Capture the FP baseline by reading the device state now that all seed data
    # is in place.  Scoring will subtract this snapshot so pre-seeded alarms are
    # never counted as spurious agent output.
    try:
        from server import scoring

        scoring.capture_jaccard_fp_baseline_into_params(env, params)
    except Exception:  # pylint: disable=broad-exception-caught
        logging.exception("seed_today_calendar_clock_task: alarm baseline capture failed")
