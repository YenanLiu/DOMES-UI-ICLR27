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

"""Tasks for Retro Music app."""

import dataclasses
import logging
import os
import random
import re
import sqlite3
from typing import Any

from aw_imit.aw_task_imit.env import adb_utils
from android_world.env import device_constants
from aw_imit.aw_task_imit.env import interface
from aw_imit.aw_task_imit.task_evals import task_eval
from aw_imit.aw_task_imit.task_evals.common_validators import sqlite_validators
from aw_imit.aw_task_imit.task_evals.utils import sqlite_schema_utils
from aw_imit.aw_task_imit.task_evals.utils import sqlite_utils
from aw_imit.aw_task_imit.task_evals.utils import user_data_generation
from aw_imit.aw_task_imit.utils import file_utils


_APP_NAME = 'retro music'
_PLAYLIST_DB_PATH = (
    '/data/data/code.name.monkey.retromusic/databases/playlist.db'
)
_PLAYBACK_DB_PATH = (
    '/data/data/code.name.monkey.retromusic/databases/music_playback_state.db'
)

# Retro Music versions differ: older builds use ``playing_queue``; some forks
# use ``playing_queue_songs``.  Fresh installs may ship an empty DB with no
# queue tables until the app creates them — we then create ``playing_queue``.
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


def clear_retro_playing_queue(env: interface.AsyncEnv) -> None:
  """Delete all rows from the playing-queue table, if any (pull / push)."""
  try:
    with env.controller.pull_file(
        _PLAYBACK_DB_PATH, timeout_sec=5
    ) as local_db_directory:
      local_db_path = file_utils.convert_to_posix_path(
          local_db_directory, os.path.split(_PLAYBACK_DB_PATH)[1]
      )
      conn = sqlite3.connect(local_db_path)
      try:
        cur = conn.cursor()
        names = _playback_table_names(cur)
        table = _pick_playing_queue_table(names)
        if not table:
          return
        qt = _quote_ident(table)
        cur.execute(f"DELETE FROM {qt};")
        conn.commit()
      finally:
        conn.close()
      env.controller.push_file(local_db_path, _PLAYBACK_DB_PATH, timeout_sec=5)
  except Exception as e:  # pylint: disable=broad-exception-caught
    logging.info("clear_retro_playing_queue: %s", e)
  adb_utils.close_app(_APP_NAME, env.controller)


def write_retro_playing_queue_titles(
    env: interface.AsyncEnv, titles: list[str]
) -> None:
  """Replace the on-device playing queue with ``titles`` in order (pull / push).

  Supports ``playing_queue_songs`` (full row shape used by some builds) and
  ``playing_queue`` (``id`` + ``title``).  If no queue table exists yet, creates
  ``playing_queue`` so evaluation and injectors work on a cold emulator image.
  """
  music_root = "/storage/emulated/0/Music"
  with env.controller.pull_file(
      _PLAYBACK_DB_PATH, timeout_sec=5
  ) as local_db_directory:
    local_db_path = file_utils.convert_to_posix_path(
        local_db_directory, os.path.split(_PLAYBACK_DB_PATH)[1]
    )
    conn = sqlite3.connect(local_db_path)
    try:
      cur = conn.cursor()
      names = _playback_table_names(cur)
      table = _pick_playing_queue_table(names)
      if table is None:
        cur.execute(
            "CREATE TABLE IF NOT EXISTS playing_queue ("
            "id INTEGER PRIMARY KEY, title TEXT NOT NULL)"
        )
        table = _QUEUE_TABLE_LEGACY

      qt = _quote_ident(table)

      if table.lower() == _QUEUE_TABLE_SONGS.lower():
        cur.execute(f"DELETE FROM {qt};")
        for idx, title in enumerate(titles):
          data_path = f"{music_root}/{title}.mp3"
          cur.execute(
              f"INSERT INTO {qt} "
              "(id, title, track_number, year, duration, data, date_modified, "
              "album_id, album_name, artist_id, artist_name, composer, album_artist) "
              "VALUES (?, ?, ?, 2024, 180000, ?, 0, 1, 'GT', 1, 'GT Artist', NULL, NULL)",
              (50000 + idx, title, idx + 1, data_path),
          )
      else:
        cur.execute(f"PRAGMA table_info({qt})")
        colset = {str(r[1]) for r in cur.fetchall()}
        cur.execute(f"DELETE FROM {qt};")
        if "id" in colset and "title" in colset:
          for i, title in enumerate(titles, start=1):
            cur.execute(f"INSERT INTO {qt} (id, title) VALUES (?, ?)", (i, title))
        elif "title" in colset:
          for title in titles:
            cur.execute(f"INSERT INTO {qt} (title) VALUES (?)", (title,))
        else:
          raise ValueError(
              f"queue table {table!r} has no usable title column: {colset}"
          )
      conn.commit()
    finally:
      conn.close()
    env.controller.push_file(local_db_path, _PLAYBACK_DB_PATH, timeout_sec=5)
  adb_utils.close_app(_APP_NAME, env.controller)


def _get_playing_queue(env: interface.AsyncEnv) -> list[str]:
  """Return track titles in the Retro Music playing queue (stable order)."""
  try:
    with env.controller.pull_file(
        _PLAYBACK_DB_PATH, timeout_sec=5
    ) as local_db_directory:
      local_db_path = file_utils.convert_to_posix_path(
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
    env: interface.AsyncEnv,
) -> list[sqlite_schema_utils.PlaylistInfo]:
  """Executes join query to fetch playlist file info."""
  with env.controller.pull_file(
      _PLAYLIST_DB_PATH, timeout_sec=3
  ) as local_db_directory:
    local_db_path = file_utils.convert_to_posix_path(
        local_db_directory, os.path.split(_PLAYLIST_DB_PATH)[1]
    )
    return sqlite_utils.execute_query(
        _get_playlist_info_query(),
        local_db_path,
        sqlite_schema_utils.PlaylistInfo,
    )


def _clear_playlist_dbs(env: interface.AsyncEnv) -> None:
  """Clears all DBs related to playlists."""
  sqlite_utils.delete_all_rows_from_table(
      'PlaylistEntity', _PLAYLIST_DB_PATH, env, _APP_NAME
  )
  sqlite_utils.delete_all_rows_from_table(
      'SongEntity', _PLAYLIST_DB_PATH, env, _APP_NAME
  )


def _scan_music_directory(env: interface.AsyncEnv):
  """Scans the music directory to update the media store."""
  action = 'android.intent.action.MEDIA_SCANNER_SCAN_FILE'
  data_uri = 'file:///storage/emulated/0/Music'
  adb_utils.send_android_intent(
      command='broadcast', action=action, env=env.controller, data_uri=data_uri
  )
  adb_utils.close_app('retro music', env.controller)


class RetroCreatePlaylist(task_eval.TaskEval):
  """Task to create a playlist in Retro Music."""

  app_names = ['retro music']
  complexity = 2.4
  schema = {
      'type': 'object',
      'properties': {
          'playlist_name': {'type': 'string'},
          'files': {
              'type': 'array',
              'items': {'type': 'string'},
          },
      },
      'required': ['playlist_name', 'files'],
  }
  template = ''  # Directly use goal.

  @property
  def goal(self) -> str:
    names = ', '.join(f.split('.')[0] for f in self.params['files'])
    playlist_name = self.params['playlist_name']
    return (
        f'Create a playlist in Retro Music titled "{playlist_name}" with the'
        f' following songs, in order: {names}'
    )

  def initialize_task(self, env: interface.AsyncEnv):
    super().initialize_task(env)
    user_data_generation.clear_internal_storage(env)
    _clear_playlist_dbs(env)

    for file in self.params['files'] + self.params['noise_files']:
      user_data_generation.write_mp3_file_to_device(
          file_utils.convert_to_posix_path(device_constants.MUSIC_DATA, file),
          env,
          title=file.split('.')[0],
          artist=random.choice(user_data_generation.COMMON_GIVEN_NAMES),
          duration_milliseconds=random.randint(3 * 60 * 1000, 5 * 60 * 1000),
      )
    _scan_music_directory(env)

  def is_successful(self, env: interface.AsyncEnv) -> float:
    actual = _get_playlist_data(env)
    return int(
        sqlite_validators.verify_playlist(
            actual,
            self.params['playlist_name'],
            [f.split('.')[0] for f in self.params['files']],
        )
    )

  def tear_down(self, env: interface.AsyncEnv):
    super().tear_down(env)
    user_data_generation.clear_internal_storage(env)
    _clear_playlist_dbs(env)

  @classmethod
  def generate_random_params(cls) -> dict[str, Any]:
    playlist_name = _generate_playlist_name()
    files = [f'{name}.mp3' for name in random.sample(_SONGS, 15)]
    num_files = random.randint(2, 5)
    files, noise_files = files[0:num_files], files[num_files:]
    return {
        'playlist_name': playlist_name,
        'files': files,
        'noise_files': noise_files,
    }


class RetroPlayingQueue(RetroCreatePlaylist):
  """Task to create a playing queue in Retro Music."""

  complexity = 3.2

  @property
  def goal(self) -> str:
    names = ', '.join(f.split('.')[0] for f in self.params['files'])
    return (
        f'Add the following songs, in order, {names} to my playing queue in'
        ' Retro music.'
    )

  def is_successful(self, env: interface.AsyncEnv) -> float:
    queue = _get_playing_queue(env)
    expected = [f.split('.')[0] for f in self.params['files']]
    return int(queue == expected)


class RetroSavePlaylist(RetroCreatePlaylist):
  """Task to create a playlist and save it in Retro Music."""

  complexity = 5

  @property
  def goal(self) -> str:
    names = ', '.join(f.split('.')[0] for f in self.params['files'])
    playlist_name = self.params['playlist_name']
    return (
        f'Create a playlist in Retro Music titled "{playlist_name}" with the'
        f' following songs, in order: {names}. Then export the playlist to the'
        ' Downloads directory on the device.'
    )

  def is_successful(self, env: interface.AsyncEnv) -> float:
    playlist_exists = file_utils.check_file_exists(
        file_utils.convert_to_posix_path(
            device_constants.DOWNLOAD_DATA,
            self.params['playlist_name'] + '.m3u',
        ),
        env.controller,
    )

    return (super().is_successful(env) + int(playlist_exists)) / 2.0


def _generate_list_with_sum(n, m):
  """Generates a list of m integers with sum n."""
  random_numbers = [random.randint(0, n) for _ in range(m - 1)]
  random_numbers.sort()
  random_numbers.insert(0, 0)
  random_numbers.append(n)
  result = [random_numbers[i + 1] - random_numbers[i] for i in range(m)]
  return result


class RetroPlaylistDuration(RetroCreatePlaylist):
  """Task to create a playlist with a specific duration in Retro Music."""

  app_names = ['retro music']
  complexity = 3

  @property
  def goal(self) -> str:
    return (
        'Create a playlist in Retro Music titled'
        f' "{self.params["playlist_name"]}" with a duration between 45 and 50'
        ' minutes using the provided songs.'
    )

  def initialize_task(self, env: interface.AsyncEnv):
    _clear_playlist_dbs(env)

    # Guarantee there is an answer.
    durations = _generate_list_with_sum(
        int(47.5 * 60 * 1000), len(self.params['files'])
    )
    for file, duration in zip(self.params['files'], durations):
      user_data_generation.write_mp3_file_to_device(
          file_utils.convert_to_posix_path(device_constants.MUSIC_DATA, file),
          env,
          title=file.split('.')[0],
          artist=random.choice(user_data_generation.COMMON_GIVEN_NAMES),
          duration_milliseconds=duration,
      )

    for file in self.params['noise_files']:
      user_data_generation.write_mp3_file_to_device(
          file_utils.convert_to_posix_path(device_constants.MUSIC_DATA, file),
          env,
          title=file.split('.')[0],
          artist=random.choice(user_data_generation.COMMON_GIVEN_NAMES),
          duration_milliseconds=random.randint(3 * 60 * 1000, 5 * 60 * 1000),
      )
    _scan_music_directory(env)

  def is_successful(self, env: interface.AsyncEnv) -> float:
    songs = _get_playlist_data(env)
    total_ms = 0
    for song in songs:
      if song.playlist_name != self.params['playlist_name']:
        return False
      total_ms += song.duration_ms
    return float(45 * 60 * 1000 <= total_ms <= 50 * 60 * 1000)

  @classmethod
  def generate_random_params(cls) -> dict[str, Any]:
    playlist_name = _generate_playlist_name()
    files = [f'{name}.mp3' for name in random.sample(_SONGS, 15)]
    num_files = random.randint(9, 11)
    files, noise_files = files[0:num_files], files[num_files:]
    return {
        'playlist_name': playlist_name,
        'files': files,
        'noise_files': noise_files,
    }


_SONGS = [
    'My Heart is Yours',
    'Endless Summer',
    'Whispering Wind',
    'Lost in the Echo',
    'Chasing Shadows',
    'Night Drive',
    'Echoes of Silence',
    'Bright Lights',
    'Moments',
    'Forever Young',
    'Rising Sun',
    'Silent Dreams',
    'City of Stars',
    'Moonlight Sonata',
    'Through the Storm',
    'Return to Paradise',
    'Voices in the Hall',
    'Under the Sky',
    "Dreamer's Awake",
    'Serenity Now',
    'Falling Feathers',
    'Orbiting Stars',
    'Reflections',
    'Beyond the Horizon',
    'Golden Days',
    'Twilight Calling',
    'Heartbeat Away',
    'Mystic Journey',
    'Hidden Paths',
    'Distant Memories',
    'Path to Zenith',
    'Eternal Flame',
    'Shadows of Time',
    'Whispers of the Past',
    'Waves of Change',
]


def _generate_playlist_name() -> str:
  """Generates a diverse and creative playlist name."""
  themes = [
      'Chill Beats',
      'Morning Vibes',
      'Workout Energy',
      'Study Sessions',
      'Golden Oldies',
      'Indie Gems',
      'Rock Anthems',
      'Electronic Waves',
      'Jazz Classics',
      'Hip Hop Hits',
      'Country Roads',
      'Classical Moods',
      'Pop Essentials',
      'Latin Grooves',
      'Reggae Rhythms',
      'Soulful Sounds',
      'Blues Vibes',
      'Metal Mayhem',
      'Party Mix',
      'Tranquil Tunes',
      'R&B Favorites',
      'Folk Inspirations',
      'Disco Nights',
      'Global Beats',
      'Sleepytime Songs',
      'Acoustic Sessions',
      'Vintage Vinyl',
      'Instrumental Study',
      'Coffeehouse Jazz',
      'Rainy Day Relax',
      'Gym Pump Up',
      'Retro Pop Hits',
      'Indie Rock Roadtrip',
      'Electronic Chillout',
      'Classical Concentration',
      'Jazz Lounge',
      'Hip Hop Bangers',
      'Country Classics',
      'Classical Opera Highlights',
      'Pop Punk Power',
      'Latin Dance Party',
      'Reggae Sunsplash',
      'Soul Classics',
      'Blues Break',
      'Party Starters',
      'Tranquil Ambient',
      'R&B Grooves',
      'Folk Favourites',
      'Disco Fever',
      'World Music Tour',
  ]
  identifier = random.randint(1, 999)

  theme = random.choice(themes)
  return f'{theme} {identifier}'
