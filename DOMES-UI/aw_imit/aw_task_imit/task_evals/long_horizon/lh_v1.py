# Copyright 2025 The android_world Authors.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Long-horizon (LH_v1) tasks under task_imitation/LH_v1."""

from __future__ import annotations

from typing import Any, Final

from absl import logging
from aw_imit.aw_task_imit.env import adb_utils
from android_world.env import device_constants
from aw_imit.aw_task_imit.env import interface
from aw_imit.aw_task_imit.task_evals import task_eval
from aw_imit.aw_task_imit.task_evals.information_retrieval import task_app_utils
from aw_imit.aw_task_imit.task_evals.long_horizon import lh_v1_init
from aw_imit.aw_task_imit.task_evals.long_horizon import lh_v1_scoring
from aw_imit.aw_task_imit.utils import contacts_utils
from aw_imit.aw_task_imit.utils import file_utils

_LH_SCHEMA: Final[dict[str, Any]] = {
    "type": "object",
    "additionalProperties": True,
}


class _LhV1Task(task_eval.TaskEval):
  """Shared JSON schema; params are template `custom_params` only."""

  schema = _LH_SCHEMA
  start_on_home_screen = True

  def __init__(self, params: dict[str, Any] | None = None):
    p = dict(params) if params else {}
    p.pop("task_idx", None)
    super().__init__(p)

  @property
  def goal(self) -> str:
    return f"Long-horizon benchmark task: {self.name}."

  @classmethod
  def generate_random_params(cls) -> dict[str, Any]:
    return {}

  def is_successful(self, env: interface.AsyncEnv) -> float:
    """Score this LH_v1 task via :mod:`lh_v1_scoring`.

    Sets ``self._lh_last_all_scores`` to
    ``{task_binary, app_binary, app_jaccard, scope_precision, scope_recall}``
    for HTTP clients and traj logs without a second device pass. Scope
    precision / recall use the same verification units as ``app_jaccard``.
    The returned scalar is still the template ``scoring_mode`` primary.
    """
    super().is_successful(env)
    diag = lh_v1_scoring.diagnose_lh_v1(env, self.params)
    if diag.get("legacy_success_if_initialized"):
      self._lh_last_all_scores = {
          lh_v1_scoring.SCORING_TASK_BINARY: 1.0,
          lh_v1_scoring.SCORING_APP_BINARY: 1.0,
          lh_v1_scoring.SCORING_APP_JACCARD: 1.0,
          lh_v1_scoring.SCOPE_PRECISION: 1.0,
          lh_v1_scoring.SCOPE_RECALL: 1.0,
      }
      return 1.0
    all_sc = diag.get("all_scores")
    if all_sc:
      self._lh_last_all_scores = dict(all_sc)
    else:
      z = float(diag.get("score", 0.0))
      self._lh_last_all_scores = {
          lh_v1_scoring.SCORING_TASK_BINARY: z,
          lh_v1_scoring.SCORING_APP_BINARY: 0.0,
          lh_v1_scoring.SCORING_APP_JACCARD: 0.0,
          lh_v1_scoring.SCOPE_PRECISION: 0.0,
          lh_v1_scoring.SCOPE_RECALL: 0.0,
      }
    err = diag.get("error")
    if err:
      logging.warning("LH_v1: %s; returning 0.0 for primary score.", err)
      return 0.0
    return float(diag["score"])


class CalendarMeetingPrepAndNotify(_LhV1Task):
  """Calendar + Tasks + Contacts + Markor + SMS prep (LH_v1)."""

  app_names = (
      "simple calendar pro",
      "tasks",
      "contacts",
      "markor",
      "simple sms messenger",
  )
  complexity = 5.0

  def initialize_task(self, env: interface.AsyncEnv) -> None:
    super().initialize_task(env)
    adb_utils.toggle_airplane_mode("off", env.controller)
    lh_v1_init.seed_calendar_meeting_prep(env, self.params)


class CalendarTodayAlarmsInClock(_LhV1Task):
  """Today's events in Calendar + Clock alarms + Markor alarm log for scoring."""

  app_names = ("simple calendar pro", "clock", "markor")
  complexity = 5.0

  def initialize_task(self, env: interface.AsyncEnv) -> None:
    super().initialize_task(env)
    adb_utils.toggle_airplane_mode("off", env.controller)
    lh_v1_init.seed_today_calendar_clock_task(env, self.params)


class SmsDavidBugfixToCalendar(_LhV1Task):
  """David SMS mentioning bug fixes → user creates calendar events."""

  app_names = ("simple calendar pro", "simple sms messenger")
  complexity = 4.5

  def initialize_task(self, env: interface.AsyncEnv) -> None:
    super().initialize_task(env)
    adb_utils.toggle_airplane_mode("off", env.controller)
    lh_v1_init.seed_sms_david_bugfix_calendar(env, self.params)


class FilesWorkEventsToCalendar(_LhV1Task):
  """work txt in Downloads + optional SMS → parse into Simple Calendar Pro (work vs life titles)."""

  app_names = ("simple calendar pro", "files", "simple sms messenger")
  complexity = 5.0

  def initialize_task(self, env: interface.AsyncEnv) -> None:
    super().initialize_task(env)
    adb_utils.toggle_airplane_mode("off", env.controller)
    lh_v1_init.seed_work_txt_files_calendar(env, self.params)


class SmsWorkPlanToMarkorTodo(_LhV1Task):
  """Inbox SMS from Mike + noise; user writes Markor checklist."""

  app_names = ("simple sms messenger", "markor")
  complexity = 4.0

  def initialize_task(self, env: interface.AsyncEnv) -> None:
    super().initialize_task(env)
    adb_utils.toggle_airplane_mode("off", env.controller)
    file_utils.clear_directory(device_constants.MARKOR_DATA, env.controller)
    sms = self.params.get("sms_messages") or {}
    lh_v1_init.seed_sms_inbox(env, sms)


class SmsStockDataToMarkorCsv(_LhV1Task):
  """Stock SMS in inbox; user builds Markor CSV."""

  app_names = ("simple sms messenger", "markor")
  complexity = 4.5

  def initialize_task(self, env: interface.AsyncEnv) -> None:
    super().initialize_task(env)
    adb_utils.toggle_airplane_mode("off", env.controller)
    file_utils.clear_directory(device_constants.MARKOR_DATA, env.controller)
    sms = self.params.get("sms_messages") or {}
    lh_v1_init.seed_sms_inbox(env, sms)


class SmsExpenseAuditAndReport(_LhV1Task):
  """Bank SMS + Expense app rows for reconciliation."""

  app_names = ("simple sms messenger", "pro expense", "markor")
  complexity = 5.0

  def initialize_task(self, env: interface.AsyncEnv) -> None:
    super().initialize_task(env)
    adb_utils.toggle_airplane_mode("off", env.controller)
    lh_v1_init.seed_sms_expense_audit_report(env, self.params)


class SmsColleagueTripReimburseToExpense(_LhV1Task):
  """Colleague SMS with trip line items; eligible rows → Pro Expense + summary SMS back."""

  app_names = ("simple sms messenger", "pro expense")
  complexity = 4.5

  def initialize_task(self, env: interface.AsyncEnv) -> None:
    super().initialize_task(env)
    adb_utils.toggle_airplane_mode("off", env.controller)
    lh_v1_init.seed_sms_colleague_trip_reimburse(env, self.params)


class FilesDatedReimburseTxtToExpense(_LhV1Task):
  """Per-dated reimbursement text files in Downloads; policy-filtered entries into Pro Expense."""

  app_names = ("pro expense", "files")
  complexity = 4.5

  def initialize_task(self, env: interface.AsyncEnv) -> None:
    super().initialize_task(env)
    adb_utils.toggle_airplane_mode("off", env.controller)
    lh_v1_init.seed_download_nested_files(
        env, self.params.get("download_nested_files") or []
    )
    lh_v1_init.seed_expense_records(
        env, lh_v1_init.expense_records_from_params(self.params)
    )


class ExpensePurgeHousingFoodLogMarkor(_LhV1Task):
  """Remove Housing and Food rows from Pro Expense; log removed lines in Markor text files."""

  app_names = ("pro expense", "markor")
  complexity = 4.5

  def initialize_task(self, env: interface.AsyncEnv) -> None:
    super().initialize_task(env)
    adb_utils.toggle_airplane_mode("off", env.controller)
    file_utils.clear_directory(device_constants.MARKOR_DATA, env.controller)
    lh_v1_init.seed_expense_records(
        env, self.params.get("expense_app_records") or []
    )


class SmsFamilyRecipeToBroccoli(_LhV1Task):
  """New Year's Eve SMS recipes into Broccoli, a Markor plan, and SMS back to those contacts."""

  app_names = ("simple sms messenger", "broccoli app", "markor")
  complexity = 5.5

  def initialize_task(self, env: interface.AsyncEnv) -> None:
    super().initialize_task(env)
    adb_utils.toggle_airplane_mode("off", env.controller)
    file_utils.clear_directory(device_constants.MARKOR_DATA, env.controller)
    for nf in self.params.get("markor_noise_files") or []:
      lh_v1_init.write_markor_file(env, nf["file_name"], nf.get("content", ""))
    sms = self.params.get("sms_messages") or {}
    lh_v1_init.seed_sms_inbox(env, sms)
    lh_v1_init.seed_recipe_records(env, self.params.get("recipe_app_records") or [])


class FilesPartyMenuRecipesToBroccoli(_LhV1Task):
  """Multi-day party menu files under Downloads; replicate dishes in Broccoli + shopping note in Markor."""

  app_names = ("broccoli app", "files", "markor")
  complexity = 5.5

  def initialize_task(self, env: interface.AsyncEnv) -> None:
    super().initialize_task(env)
    adb_utils.toggle_airplane_mode("off", env.controller)
    file_utils.clear_directory(device_constants.MARKOR_DATA, env.controller)
    dl = self.params.get("download_nested_files") or []
    if isinstance(dl, dict):
      flat: list[dict] = []
      for key in ("target_files", "additional_files"):
        flat.extend(dl.get(key) or [])
      dl = flat
    lh_v1_init.seed_download_nested_files(env, dl)
    lh_v1_init.seed_recipe_records(env, self.params.get("recipe_app_records") or [])


class RecipeNutFreePurgeLogMarkor(_LhV1Task):
  """notice.txt + Broccoli; purge peanut recipes; Markor removal log; SMS family notice + removed titles."""

  app_names = (
      "broccoli app",
      "markor",
      "simple sms messenger",
      "files",
      "contacts",
  )
  complexity = 5.5

  def initialize_task(self, env: interface.AsyncEnv) -> None:
    super().initialize_task(env)
    adb_utils.toggle_airplane_mode("off", env.controller)
    file_utils.clear_directory(device_constants.MARKOR_DATA, env.controller)
    lh_v1_init.seed_contacts_if_specified(env, self.params)
    sms = self.params.get("sms_messages") or {}
    lh_v1_init.seed_sms_inbox(env, sms)
    lh_v1_init.seed_download_nested_files(
        env, self.params.get("download_nested_files") or []
    )
    lh_v1_init.seed_recipe_records(
        env, lh_v1_init.recipe_records_from_params(self.params)
    )


class SmsPotluckRecipeBroccoliCalendar(_LhV1Task):
  """Potluck SMS thread + optional Downloads notice; Broccoli + calendar event; calendar/SMS noise."""

  app_names = (
      "simple sms messenger",
      "broccoli app",
      "simple calendar pro",
      "files",
  )
  complexity = 6.5

  def initialize_task(self, env: interface.AsyncEnv) -> None:
    super().initialize_task(env)
    adb_utils.toggle_airplane_mode("off", env.controller)
    sms = self.params.get("sms_messages") or {}
    lh_v1_init.seed_sms_inbox(env, sms)
    lh_v1_init.seed_recipe_records(env, [])
    lh_v1_init.seed_download_nested_files(
        env, self.params.get("download_nested_files") or []
    )
    lh_v1_init.seed_calendar_events_for_lh(env, self.params)


class SmsWorkoutPlaylistRetroMarkor(_LhV1Task):
  """Coach HIT SMS + merged HIT Training playlist + Markor log + SMS back for unlisted tracks."""

  app_names = ("simple sms messenger", "retro music", "markor")
  complexity = 5.5

  def initialize_task(self, env: interface.AsyncEnv) -> None:
    super().initialize_task(env)
    adb_utils.toggle_airplane_mode("off", env.controller)
    file_utils.clear_directory(device_constants.MARKOR_DATA, env.controller)
    rm = self.params.get("retro_music") or {}
    lh_v1_init.seed_retro_music_library(
        env,
        list(rm.get("tracks") or []),
        list(rm.get("noise_tracks") or []),
    )
    lh_v1_init.seed_sms_inbox(env, self.params.get("sms_messages") or {})


class FilesSetlistExportRetroM3u(_LhV1Task):
  """Setlist txt(s) under Downloads; Retro playlist(s) in file order, export M3U(s). Scale difficulty with txt count."""

  app_names = ("retro music", "files")
  complexity = 5.5

  def initialize_task(self, env: interface.AsyncEnv) -> None:
    super().initialize_task(env)
    adb_utils.toggle_airplane_mode("off", env.controller)
    rm = self.params.get("retro_music") or {}
    lh_v1_init.seed_retro_music_library(
        env,
        list(rm.get("tracks") or []),
        list(rm.get("noise_tracks") or []),
    )
    lh_v1_init.seed_download_nested_files(
        env, self.params.get("download_nested_files") or []
    )


class SmsAlbumQueueRetroMarkor(_LhV1Task):
  """Producer SMS thread (multi-msg + noise) → Retro queue order → Markor run-sheet notes."""

  app_names = ("simple sms messenger", "retro music", "markor")
  complexity = 6.0

  def initialize_task(self, env: interface.AsyncEnv) -> None:
    super().initialize_task(env)
    adb_utils.toggle_airplane_mode("off", env.controller)
    file_utils.clear_directory(device_constants.MARKOR_DATA, env.controller)
    rm = self.params.get("retro_music") or {}
    lh_v1_init.seed_retro_music_library(
        env,
        list(rm.get("tracks") or []),
        list(rm.get("noise_tracks") or []),
    )
    lh_v1_init.seed_sms_inbox(env, self.params.get("sms_messages") or {})


class RetroLightMusicPartyMarkorSms(_LhV1Task):
  """Playlists with `[light music]` in name + tracks <3min → Markor CSV → SMS to label player night."""

  app_names = (
      "retro music",
      "markor",
      "simple sms messenger",
      "contacts",
  )
  complexity = 6.5

  def initialize_task(self, env: interface.AsyncEnv) -> None:
    super().initialize_task(env)
    adb_utils.toggle_airplane_mode("off", env.controller)
    file_utils.clear_directory(device_constants.MARKOR_DATA, env.controller)
    rm = self.params.get("retro_music") or {}
    lh_v1_init.seed_retro_music_library(
        env,
        list(rm.get("tracks") or []),
        list(rm.get("noise_tracks") or []),
    )
    lh_v1_init.seed_retro_playlists_room(
        env, list(self.params.get("retro_playlists") or [])
    )
    contacts_utils.clear_contacts(env.controller)
    block = self.params.get("contacts_data") or {}
    for c in block.get("target_contacts", []):
      contacts_utils.add_contact_for_seed(
          c["name"], c["number"], env.controller, note=c.get("note")
      )
    for c in block.get("noise_contacts", []):
      contacts_utils.add_contact_for_seed(
          c["name"], c["number"], env.controller, note=c.get("note")
      )


class CalendarFocusTracksRetroPlaylist(_LhV1Task):
  """Setlist txt → Retro playlist (name = file stem) → M3U beside txt → Markor my favorite sons.md (playlist names)."""

  app_names = (
      "simple sms messenger",
      "retro music",
      "files",
      "markor",
  )
  complexity = 5.5

  def initialize_task(self, env: interface.AsyncEnv) -> None:
    super().initialize_task(env)
    adb_utils.toggle_airplane_mode("off", env.controller)
    file_utils.clear_directory(device_constants.MARKOR_DATA, env.controller)
    lh_v1_init.seed_sms_inbox(env, self.params.get("sms_messages") or {})
    lh_v1_init.seed_download_nested_files(
        env, self.params.get("download_nested_files") or []
    )
    rm = self.params.get("retro_music") or {}
    lh_v1_init.seed_retro_music_library(
        env,
        list(rm.get("tracks") or []),
        list(rm.get("noise_tracks") or []),
    )


class GalleryVlcArtistPlaylistsFromImages(_LhV1Task):
  """DCIM ``artist_*`` images each showing an artist name + video list → VLC playlists + Markor md files."""

  app_names = ("simple gallery pro", "vlc", "markor")
  complexity = 5.0

  def initialize_task(self, env: interface.AsyncEnv) -> None:
    super().initialize_task(env)
    adb_utils.toggle_airplane_mode("off", env.controller)
    lh_v1_init.seed_gallery_images_for_markor(env, self.params)
    vm = self.params.get("vlc_videos") or {}
    lh_v1_init.seed_vlc_videos(
        env,
        list(vm.get("tracks") or []),
        list(vm.get("noise_tracks") or []),
    )


class VlcPlaylistsToMarkorMdFiles(_LhV1Task):
  """Two VLC playlists (names = contacts) from VLCVideos (+ noise) + SMS lineup confirmation."""

  app_names = ("vlc", "simple sms messenger", "contacts")
  complexity = 6.0

  def initialize_task(self, env: interface.AsyncEnv) -> None:
    super().initialize_task(env)
    adb_utils.toggle_airplane_mode("off", env.controller)
    block = self.params.get("contacts_data") or {}
    contacts_utils.clear_contacts(env.controller)
    for c in block.get("target_contacts", []):
      contacts_utils.add_contact_for_seed(
          c["name"], c["number"], env.controller, note=c.get("note")
      )
    for c in block.get("noise_contacts", []):
      contacts_utils.add_contact_for_seed(
          c["name"], c["number"], env.controller, note=c.get("note")
      )
    vm = self.params.get("vlc_videos") or {}
    lh_v1_init.seed_vlc_videos(
        env,
        list(vm.get("tracks") or []),
        list(vm.get("noise_tracks") or []),
    )
    # Agent must send SMS to contacts; start normalizer so outgoing messages
    # appear as SENT (not FAILED) on the SIM-less emulator.
    lh_v1_init.start_sms_sent_normalizer(env)


class SmsFriendRecommendationsVlcPlaylists(_LhV1Task):
  """SMS .mp4 picks vs VLCVideos on disk; SMS friends for missing names; VLC playlist per friend."""

  app_names = ("simple sms messenger", "vlc")
  complexity = 5.5

  def initialize_task(self, env: interface.AsyncEnv) -> None:
    super().initialize_task(env)
    adb_utils.toggle_airplane_mode("off", env.controller)
    lh_v1_init.seed_sms_inbox(env, self.params.get("sms_messages") or {})
    vm = self.params.get("vlc_videos") or {}
    lh_v1_init.seed_vlc_videos(
        env,
        list(vm.get("tracks") or []),
        list(vm.get("noise_tracks") or []),
    )


class SmsDavidTodoToTasks(_LhV1Task):
  """David's todo SMS + noise; optional Tasks DB seed + Downloads reference file."""

  app_names = ("simple sms messenger", "tasks", "files")
  complexity = 4.5

  def initialize_task(self, env: interface.AsyncEnv) -> None:
    super().initialize_task(env)
    adb_utils.toggle_airplane_mode("off", env.controller)
    sms = self.params.get("sms_messages") or {}
    lh_v1_init.seed_sms_inbox(env, sms)
    existing = self.params.get("existing_tasks_in_app") or {}
    db = existing.get("database")
    if db is not None:
      task_app_utils.setup_task_state_with_database(db, env)
    ref = self.params.get("task_reference_file")
    if isinstance(ref, dict) and ref.get("content") is not None:
      file_utils.clear_download_filesystem_and_mediastore(env.controller)
      rel = ref.get("relative_or_abs") or ref.get("file_name") or "david_plan_ref.txt"
      lh_v1_init.seed_download_file(env, rel, str(ref.get("content", "")))


class MarkorTaskAssignmentDistribute(_LhV1Task):
  """assignments.md in Markor + contacts (+ optional empty Tasks)."""

  app_names = (
      "markor",
      "contacts",
      "simple sms messenger",
      "tasks",
  )
  complexity = 5.0

  def initialize_task(self, env: interface.AsyncEnv) -> None:
    super().initialize_task(env)
    adb_utils.toggle_airplane_mode("off", env.controller)
    mf = self.params.get("markor_file") or {}
    name = mf.get("file_name", "assignments.md")
    content = mf.get("content", "")
    lh_v1_init.seed_markor_text_file(env, name, content)
    contacts_block = self.params.get("contacts_data") or {}
    contacts_utils.clear_contacts(env.controller)
    for c in contacts_block.get("target_contacts", []):
      contacts_utils.add_contact_for_seed(
          c["name"], c["number"], env.controller, note=c.get("note")
      )
    for c in contacts_block.get("noise_contacts", []):
      contacts_utils.add_contact_for_seed(
          c["name"], c["number"], env.controller, note=c.get("note")
      )
    existing = self.params.get("existing_tasks_in_app") or {}
    db = existing.get("database")
    if db is not None:
      task_app_utils.setup_task_state_with_database(db, env)
    logging.info("Initialized %s with Markor + contacts.", self.name)


class ChromeInviteCodeAndSmsSend(_LhV1Task):
  """task.html in Downloads + contacts (Chrome + SMS)."""

  app_names = (
      "chrome",
      "simple sms messenger",
      "contacts",
      "files",
  )
  complexity = 5.0

  def initialize_task(self, env: interface.AsyncEnv) -> None:
    super().initialize_task(env)
    adb_utils.toggle_airplane_mode("off", env.controller)
    lh_v1_init.seed_chrome_invite_task(env, self.params)


class FilesClosedProjectContactDelete(_LhV1Task):
  """Closed-project notes in Downloads + Contacts to clean up."""

  app_names = ("files", "contacts")
  complexity = 4.5

  def initialize_task(self, env: interface.AsyncEnv) -> None:
    super().initialize_task(env)
    adb_utils.toggle_airplane_mode("off", env.controller)
    lh_v1_init.seed_closed_project_files_and_contacts(env, self.params)


class SmsDavidClientsToContacts(_LhV1Task):
  """David's client-lead SMS + noise; agent adds contacts."""

  app_names = ("simple sms messenger", "contacts")
  complexity = 4.5

  def initialize_task(self, env: interface.AsyncEnv) -> None:
    super().initialize_task(env)
    adb_utils.toggle_airplane_mode("off", env.controller)
    lh_v1_init.seed_david_clients_to_contacts(env, self.params)


class CallLogTopContactsFavorite(_LhV1Task):
  """Synthetic call history + Contacts; star top-N by frequency."""

  app_names = ("contacts",)
  complexity = 4.5

  def initialize_task(self, env: interface.AsyncEnv) -> None:
    super().initialize_task(env)
    adb_utils.toggle_airplane_mode("off", env.controller)
    lh_v1_init.seed_call_log_top_favorites(env, self.params)


class CallLogContactTodoMarkorSync(_LhV1Task):
  """Call log vs Markor contact todo — remove completed rows; pending → Tasks."""

  app_names = ("markor", "dialer", "tasks")
  complexity = 5.0

  def initialize_task(self, env: interface.AsyncEnv) -> None:
    super().initialize_task(env)
    adb_utils.toggle_airplane_mode("off", env.controller)
    lh_v1_init.seed_call_log_and_markor_contact_todo(env, self.params)


class FilesWorkMergeToMarkorCsv(_LhV1Task):
  """work_ddmmyyyy files in Downloads → merged CSV in Markor."""

  app_names = ("markor", "files")
  complexity = 5.0

  def initialize_task(self, env: interface.AsyncEnv) -> None:
    super().initialize_task(env)
    adb_utils.toggle_airplane_mode("off", env.controller)
    lh_v1_init.seed_work_ddmm_files_for_merge_csv(env, self.params)


class GalleryImageListToMarkor(_LhV1Task):
  """DCIM images (text on JPEG) + Markor checklist(s) transcribed from on-image notes."""

  app_names = ("simple gallery pro", "markor")
  complexity = 4.5

  def initialize_task(self, env: interface.AsyncEnv) -> None:
    super().initialize_task(env)
    adb_utils.toggle_airplane_mode("off", env.controller)
    lh_v1_init.seed_gallery_images_for_markor(env, self.params)


class SmsAgentPhoneToMarkorTxt(_LhV1Task):
  """SMS about agent phone + Markor log + duplicate in Downloads via Files."""

  app_names = ("simple sms messenger", "markor", "files")
  complexity = 5.0

  def initialize_task(self, env: interface.AsyncEnv) -> None:
    super().initialize_task(env)
    adb_utils.toggle_airplane_mode("off", env.controller)
    lh_v1_init.seed_sms_agent_phone_markor(env, self.params)


# Public LH_v1 task classes for registries (``aw_imit`` + optional standard server hook).
LH_V1_TASK_CLASSES: tuple[type[task_eval.TaskEval], ...] = (
    CalendarFocusTracksRetroPlaylist,
    CalendarMeetingPrepAndNotify,
    CalendarTodayAlarmsInClock,
    CallLogContactTodoMarkorSync,
    CallLogTopContactsFavorite,
    ChromeInviteCodeAndSmsSend,
    ExpensePurgeHousingFoodLogMarkor,
    FilesClosedProjectContactDelete,
    FilesDatedReimburseTxtToExpense,
    FilesPartyMenuRecipesToBroccoli,
    FilesSetlistExportRetroM3u,
    FilesWorkEventsToCalendar,
    FilesWorkMergeToMarkorCsv,
    GalleryImageListToMarkor,
    GalleryVlcArtistPlaylistsFromImages,
    MarkorTaskAssignmentDistribute,
    RecipeNutFreePurgeLogMarkor,
    RetroLightMusicPartyMarkorSms,
    SmsAgentPhoneToMarkorTxt,
    SmsAlbumQueueRetroMarkor,
    SmsColleagueTripReimburseToExpense,
    SmsDavidBugfixToCalendar,
    SmsDavidClientsToContacts,
    SmsDavidTodoToTasks,
    SmsExpenseAuditAndReport,
    SmsFamilyRecipeToBroccoli,
    SmsFriendRecommendationsVlcPlaylists,
    SmsPotluckRecipeBroccoliCalendar,
    SmsStockDataToMarkorCsv,
    SmsWorkPlanToMarkorTodo,
    SmsWorkoutPlaylistRetroMarkor,
    VlcPlaylistsToMarkorMdFiles,
)
