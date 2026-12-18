# SPDX-License-Identifier: Apache-2.0
# Adapted for DataScope. See NOTICE for attribution.
from __future__ import annotations

import dataclasses
import logging
import os
import re
import sqlite3
from contextlib import closing

from server import device, matching, models


def parse_message(row: str) -> dict[str, str]:
    """Parse a string representing a row of message data into a dictionary.

    The row should contain multiple key-value pairs separated by commas and an
    equal sign. The function specifically accounts for the 'body' field, which can
    contain commas, by handling it separately from other fields.

    Args:
      row (str): A string containing the row data, with key-value pairs separated
        by ",".

    Returns:
      A dictionary where the keys are the field names and the values are the
      respective field values from the row string.

    Example:
    >>> parse_message("Row: 0 _id=5, thread_id=5, body=Hello, World, read=1")
    {'Row': '0', '_id': '5', 'thread_id': '5', 'body': 'Hello, World', 'read':
    '1'}
    """
    parsed_dict = {}

    row = row.strip()
    body_start = row.find("body=")

    if body_start != -1:
        body_content = row[body_start + 5 :]
        next_equal_sign = body_content.find("=")
        if next_equal_sign != -1:
            comma_before_next_equal_sign = body_content.rfind(", ", 0, next_equal_sign)
            body_content = body_content[:comma_before_next_equal_sign]
        parsed_dict["body"] = body_content
        row = row[:body_start] + row[body_start + 5 + len(body_content) :]

    parts = row.split(", ")

    for part in parts:
        if "=" in part:
            key, value = part.split("=", 1)
            parsed_dict[key.strip()] = value.strip()
        elif ":" in part:
            key, value = part.split(":", 1)
            parsed_dict[key.strip()] = value.strip()
    return parsed_dict


def verify_playlist(
    device_playlist_rows: list[models.PlaylistInfo],
    candidate_playlist_name: str,
    candidate_files: list[str],
) -> bool:
    """Verifies if the playlist on the device matches the expected name, files, and their order.

    Args:
      device_playlist_rows: The playlist rows queried from the device.
      candidate_playlist_name: The expected name of the playlist.
      candidate_files: The list of expected media file names in the playlist.

    Returns:
      True if the actual playlist matches the expected criteria, False otherwise.
    """
    total = sum(
        1
        for actual_item in device_playlist_rows
        if matching.fuzzy_match(
            actual_item.playlist_name, candidate_playlist_name, ignore_case=True
        )
    )

    if total != len(candidate_files):
        return False

    matched_files = 0
    for index, expected_file in enumerate(candidate_files):
        if any(
            matching.fuzzy_match(
                actual_item.playlist_name, candidate_playlist_name, ignore_case=True
            )
            and actual_item.media_file_name == expected_file
            and (actual_item.order_in_playlist == index)
            for actual_item in device_playlist_rows
        ):
            matched_files += 1
        else:
            return False

    return matched_files == len(candidate_files)


_APP_NAME = "retro music"

_PLAYLIST_DB_PATH = "/data/data/code.name.monkey.retromusic/databases/playlist.db"

_PLAYBACK_DB_PATH = "/data/data/code.name.monkey.retromusic/databases/music_playback_state.db"

_QUEUE_TABLE_SONGS = "playing_queue_songs"

_QUEUE_TABLE_LEGACY = "playing_queue"


def _playback_table_names(cur: sqlite3.Cursor) -> set[str]:
    cur.execute("SELECT name FROM sqlite_master WHERE type='table'")
    return {str(r[0]) for r in cur.fetchall() if r[0]}


def _pick_playing_queue_table(names: set[str]) -> str | None:
    """Pick the physical queue table name (preserves casing from sqlite_master)."""
    lower = {n.lower(): n for n in names}
    if _QUEUE_TABLE_SONGS.lower() in lower:
        return lower[_QUEUE_TABLE_SONGS.lower()]
    if _QUEUE_TABLE_LEGACY.lower() in lower:
        return lower[_QUEUE_TABLE_LEGACY.lower()]
    for n in sorted(names):
        if "queue" in n.lower():
            return n
    return None


def _queue_title_order_sql(cur: sqlite3.Cursor, table: str) -> str:
    """ORDER BY clause fragment (leading space + ORDER BY ...) for stable queue order."""
    if not re.fullmatch(r"[A-Za-z0-9_]+", table):
        return " ORDER BY rowid"
    cur.execute(f'PRAGMA table_info("{table}")')
    cols = {str(r[1]) for r in cur.fetchall()}
    if "track_number" in cols:
        if "id" in cols:
            return " ORDER BY track_number, id"
        return " ORDER BY track_number, rowid"
    if "song_key" in cols:
        return " ORDER BY song_key"
    if "id" in cols:
        return " ORDER BY id"
    return " ORDER BY rowid"


def _quote_ident(table: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_]+", table):
        raise ValueError(f"unsafe queue table name: {table!r}")
    return f'"{table}"'


def _get_playing_queue(env: device.Device) -> list[str]:
    """Return track titles in the Retro Music playing queue (stable order)."""
    try:
        with env.controller.pull_file(_PLAYBACK_DB_PATH, timeout_sec=5) as local_db_directory:
            local_db_path = device.convert_to_posix_path(
                local_db_directory, os.path.split(_PLAYBACK_DB_PATH)[1]
            )
            conn = sqlite3.connect(local_db_path)
            try:
                cur = conn.cursor()
                names = _playback_table_names(cur)
                table = _pick_playing_queue_table(names)
                if not table:
                    return []
                order = _queue_title_order_sql(cur, table)
                qt = _quote_ident(table)
                cur.execute(f"SELECT title FROM {qt}{order}")
                out: list[str] = []
                for row in cur.fetchall():
                    t = row[0]
                    if t is not None and str(t).strip():
                        out.append(str(t))
                return out
            finally:
                conn.close()
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.info("_get_playing_queue: read failed: %s", e)
        return []


def _get_playlist_info_query() -> str:
    """Gets query for fetching playlists and their associated files."""
    # Note: Since we are using a window function, this requires sqlite 3.25.0.
    return """
    SELECT
        pe.playlist_name AS playlist_name,
        se.title AS media_file_name,
        se.duration AS duration_ms,
        ROW_NUMBER() OVER (
            PARTITION BY pe.playlist_name
            ORDER BY se.song_key
        ) - 1 AS order_in_playlist
    FROM
        PlaylistEntity pe
        JOIN SongEntity se ON pe.playlist_id = se.playlist_creator_id
    ORDER BY
        pe.playlist_name,
        order_in_playlist;
    """


def _get_playlist_data(
    env: device.Device,
) -> list[models.PlaylistInfo]:
    """Executes join query to fetch playlist file info."""
    with env.controller.pull_file(_PLAYLIST_DB_PATH, timeout_sec=3) as local_db_directory:
        local_db_path = device.convert_to_posix_path(
            local_db_directory, os.path.split(_PLAYLIST_DB_PATH)[1]
        )
        return execute_query(
            _get_playlist_info_query(),
            local_db_path,
            models.PlaylistInfo,
        )


def _clear_playlist_dbs(env: device.Device) -> None:
    """Clears all DBs related to playlists."""
    delete_all_rows_from_table("PlaylistEntity", _PLAYLIST_DB_PATH, env, _APP_NAME)
    delete_all_rows_from_table("SongEntity", _PLAYLIST_DB_PATH, env, _APP_NAME)


def _scan_music_directory(env: device.Device):
    """Scans the music directory to update the media store."""
    action = "android.intent.action.MEDIA_SCANNER_SCAN_FILE"
    data_uri = "file:///storage/emulated/0/Music"
    device.send_android_intent(
        command="broadcast", action=action, env=env.controller, data_uri=data_uri
    )
    device.close_app("retro music", env.controller)


_DB_PATH = "/data/data/org.videolan.vlc/app_db/vlc_media.db"


def _get_vlc_playlist_query() -> str:
    """Gets query for fetching playlists and their associated files."""
    return """
    SELECT
      Playlist.name AS playlist_name,
      Media.filename AS media_file_name,
      PlaylistMediaRelation.position AS order_in_playlist
    FROM
      PlaylistMediaRelation
    INNER JOIN Playlist ON Playlist.id_playlist = PlaylistMediaRelation.playlist_id
    INNER JOIN Media ON Media.id_media = PlaylistMediaRelation.media_id
    ORDER BY
      Playlist.name,
      PlaylistMediaRelation.position;
    """


def _get_playlist_file_info(
    env: device.Device,
) -> list[models.PlaylistInfo]:
    """Executes join query to fetch playlist file info."""
    with env.controller.pull_file(_DB_PATH, timeout_sec=3) as local_db_directory:
        local_db_path = device.convert_to_posix_path(local_db_directory, os.path.split(_DB_PATH)[1])
        return execute_query(
            _get_vlc_playlist_query(),
            local_db_path,
            models.PlaylistInfo,
        )


DB_PATH = "/data/data/com.simplemobiletools.calendar.pro/databases/events.db"
EVENTS_TABLE = "events"


def execute_query(query, path, row_type):
    names = {field.name for field in dataclasses.fields(row_type)}
    with closing(sqlite3.connect(path)) as conn:
        conn.row_factory = sqlite3.Row
        rows = [dict(row) for row in conn.execute(query)]
    return [row_type(**{k: v for k, v in row.items() if k in names}) for row in rows]


def get_rows_from_remote_device(table, path, row_type, env):
    with env.controller.pull_file(path) as directory:
        return execute_query(
            "SELECT * FROM " + _quote_ident(table),
            os.path.join(directory, os.path.basename(path)),
            row_type,
        )


def table_exists(table, path, env):
    if not device.check_file_exists(path, env.controller):
        return False
    query = "SELECT count(*) FROM sqlite_master WHERE type='table' AND name='" + table + "';"
    return device.execute_sql_command(path, query, env.controller).output.strip() == b"1"


def delete_all_rows_from_table(table, path, env, app):
    device.close_app(app, env.controller)
    device.execute_sql_command(path, "DELETE FROM " + _quote_ident(table) + ";", env.controller)


def finalize_sqlite_connection_after_write(conn):
    conn.commit()
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    conn.close()


def insert_rows_to_remote_db(rows, exclude, table, path, app, env):
    if not rows:
        return
    device.close_app(app, env.controller)
    with env.controller.pull_file(path) as directory:
        local = os.path.join(directory, os.path.basename(path))
        with closing(sqlite3.connect(local)) as conn:
            columns = {
                col[1] for col in conn.execute("PRAGMA table_info(" + _quote_ident(table) + ")")
            }
            fields = [
                f.name
                for f in dataclasses.fields(rows[0])
                if f.name != exclude and f.name in columns
            ]
            keys = ", ".join(map(_quote_ident, fields))
            values = ", ".join(["?"] * len(fields))
            conn.executemany(
                f"INSERT INTO {_quote_ident(table)} ({keys}) VALUES ({values})",
                [[getattr(row, k) for k in fields] for row in rows],
            )
            conn.commit()
        env.controller.push_file(local, path)


def clear_calendar_db(env):
    delete_all_rows_from_table(EVENTS_TABLE, DB_PATH, env, "simple calendar pro")


def add_events(events, env):
    insert_rows_to_remote_db(events, "id", EVENTS_TABLE, DB_PATH, "simple calendar pro", env)


def setup_task_state_with_database(database, env):
    path = "/data/data/org.tasks/databases/database"
    delete_all_rows_from_table("tasks", path, env, "tasks")
    names = {f.name for f in dataclasses.fields(models.Task)}
    rows = [models.Task(**{k: v for k, v in item.items() if k in names}) for item in database]
    insert_rows_to_remote_db(rows, "_id", "tasks", path, "tasks", env)


def clear_sms_and_threads(controller):
    device.execute_sql_command(
        "/data/data/com.android.providers.telephony/databases/mmssms.db",
        "DELETE FROM sms; DELETE FROM threads;",
        controller,
    )
