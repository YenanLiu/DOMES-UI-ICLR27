# SPDX-License-Identifier: Apache-2.0
# Adapted for DataScope. See NOTICE for attribution.
"""Initializers and step budgets for the 32 DataScope task types."""

from __future__ import annotations

from server import contacts, device, seed, storage


class DCTask:
    def __init__(self, params):
        self.params = params

    @property
    def goal(self):
        return self.params["task_goal"]


class CalendarMeetingPrepAndNotify(DCTask):
    """Calendar + Tasks + Contacts + Markor + SMS prep."""

    app_names = (
        "simple calendar pro",
        "tasks",
        "contacts",
        "markor",
        "simple sms messenger",
    )
    complexity = 5.0

    def initialize_task(self, env: device.Device) -> None:
        seed.seed_calendar_meeting_prep(env, self.params)


class CalendarTodayAlarmsInClock(DCTask):
    """Today's events in Calendar + Clock alarms + Markor alarm log for scoring."""

    app_names = ("simple calendar pro", "clock", "markor")
    complexity = 5.0

    def initialize_task(self, env: device.Device) -> None:
        seed.seed_today_calendar_clock_task(env, self.params)


class SmsDavidBugfixToCalendar(DCTask):
    """David SMS mentioning bug fixes → user creates calendar events."""

    app_names = ("simple calendar pro", "simple sms messenger")
    complexity = 4.5

    def initialize_task(self, env: device.Device) -> None:
        seed.seed_sms_david_bugfix_calendar(env, self.params)


class FilesWorkEventsToCalendar(DCTask):
    """work txt in Downloads + optional SMS → parse into Simple Calendar Pro (work vs life titles)."""

    app_names = ("simple calendar pro", "files", "simple sms messenger")
    complexity = 5.0

    def initialize_task(self, env: device.Device) -> None:
        seed.seed_work_txt_files_calendar(env, self.params)


class SmsWorkPlanToMarkorTodo(DCTask):
    """Inbox SMS from Mike + noise; user writes Markor checklist."""

    app_names = ("simple sms messenger", "markor")
    complexity = 4.0

    def initialize_task(self, env: device.Device) -> None:
        device.clear_directory(device.MARKOR_DATA, env.controller)
        sms = self.params.get("sms_messages") or {}
        seed.seed_sms_inbox(env, sms)


class SmsStockDataToMarkorCsv(DCTask):
    """Stock SMS in inbox; user builds Markor CSV."""

    app_names = ("simple sms messenger", "markor")
    complexity = 4.5

    def initialize_task(self, env: device.Device) -> None:
        device.clear_directory(device.MARKOR_DATA, env.controller)
        sms = self.params.get("sms_messages") or {}
        seed.seed_sms_inbox(env, sms)


class SmsExpenseAuditAndReport(DCTask):
    """Bank SMS + Expense app rows for reconciliation."""

    app_names = ("simple sms messenger", "pro expense", "markor")
    complexity = 5.0

    def initialize_task(self, env: device.Device) -> None:
        seed.seed_sms_expense_audit_report(env, self.params)


class SmsColleagueTripReimburseToExpense(DCTask):
    """Colleague SMS with trip line items; eligible rows → Pro Expense + summary SMS back."""

    app_names = ("simple sms messenger", "pro expense")
    complexity = 4.5

    def initialize_task(self, env: device.Device) -> None:
        seed.seed_sms_colleague_trip_reimburse(env, self.params)


class FilesDatedReimburseTxtToExpense(DCTask):
    """Per-dated reimbursement text files in Downloads; policy-filtered entries into Pro Expense."""

    app_names = ("pro expense", "files")
    complexity = 4.5

    def initialize_task(self, env: device.Device) -> None:
        seed.seed_download_nested_files(env, self.params.get("download_nested_files") or [])
        seed.seed_expense_records(env, seed.expense_records_from_params(self.params))


class ExpensePurgeHousingFoodLogMarkor(DCTask):
    """Remove Housing and Food rows from Pro Expense; log removed lines in Markor text files."""

    app_names = ("pro expense", "markor")
    complexity = 4.5

    def initialize_task(self, env: device.Device) -> None:
        device.clear_directory(device.MARKOR_DATA, env.controller)
        seed.seed_expense_records(env, self.params.get("expense_app_records") or [])


class SmsFamilyRecipeToBroccoli(DCTask):
    """年夜饭 SMS → Broccoli [年夜饭] titles + weekend_cook_plan.md + SMS back to contacts."""

    app_names = ("simple sms messenger", "broccoli app", "markor")
    complexity = 5.5

    def initialize_task(self, env: device.Device) -> None:
        device.clear_directory(device.MARKOR_DATA, env.controller)
        for nf in self.params.get("markor_noise_files") or []:
            seed.write_markor_file(env, nf["file_name"], nf.get("content", ""))
        sms = self.params.get("sms_messages") or {}
        seed.seed_sms_inbox(env, sms)
        seed.seed_recipe_records(env, self.params.get("recipe_app_records") or [])


class FilesPartyMenuRecipesToBroccoli(DCTask):
    """Multi-day party menu files under Downloads; replicate dishes in Broccoli + shopping note in Markor."""

    app_names = ("broccoli app", "files", "markor")
    complexity = 5.5

    def initialize_task(self, env: device.Device) -> None:
        device.clear_directory(device.MARKOR_DATA, env.controller)
        dl = self.params.get("download_nested_files") or []
        if isinstance(dl, dict):
            flat: list[dict] = []
            for key in ("target_files", "additional_files"):
                flat.extend(dl.get(key) or [])
            dl = flat
        seed.seed_download_nested_files(env, dl)
        seed.seed_recipe_records(env, self.params.get("recipe_app_records") or [])


class RecipeNutFreePurgeLogMarkor(DCTask):
    """notice.txt + Broccoli; purge peanut recipes; Markor removal log; SMS family notice + removed titles."""

    app_names = (
        "broccoli app",
        "markor",
        "simple sms messenger",
        "files",
        "contacts",
    )
    complexity = 5.5

    def initialize_task(self, env: device.Device) -> None:
        device.clear_directory(device.MARKOR_DATA, env.controller)
        seed.seed_contacts_if_specified(env, self.params)
        sms = self.params.get("sms_messages") or {}
        seed.seed_sms_inbox(env, sms)
        seed.seed_download_nested_files(env, self.params.get("download_nested_files") or [])
        seed.seed_recipe_records(env, seed.recipe_records_from_params(self.params))


class SmsPotluckRecipeBroccoliCalendar(DCTask):
    """Potluck SMS thread + optional Downloads notice; Broccoli + calendar event; calendar/SMS noise."""

    app_names = (
        "simple sms messenger",
        "broccoli app",
        "simple calendar pro",
        "files",
    )
    complexity = 6.5

    def initialize_task(self, env: device.Device) -> None:
        sms = self.params.get("sms_messages") or {}
        seed.seed_sms_inbox(env, sms)
        seed.seed_recipe_records(env, [])
        seed.seed_download_nested_files(env, self.params.get("download_nested_files") or [])
        seed.seed_calendar_events_for_dc(env, self.params)


class SmsWorkoutPlaylistRetroMarkor(DCTask):
    """Coach HIT SMS + merged HIT Training playlist + Markor log + SMS back for unlisted tracks."""

    app_names = ("simple sms messenger", "retro music", "markor")
    complexity = 5.5

    def initialize_task(self, env: device.Device) -> None:
        device.clear_directory(device.MARKOR_DATA, env.controller)
        rm = self.params.get("retro_music") or {}
        seed.seed_retro_music_library(
            env,
            list(rm.get("tracks") or []),
            list(rm.get("noise_tracks") or []),
        )
        seed.seed_sms_inbox(env, self.params.get("sms_messages") or {})


class FilesSetlistExportRetroM3u(DCTask):
    """Setlist txt(s) under Downloads; Retro playlist(s) in file order, export M3U(s). Scale difficulty with txt count."""

    app_names = ("retro music", "files")
    complexity = 5.5

    def initialize_task(self, env: device.Device) -> None:
        rm = self.params.get("retro_music") or {}
        seed.seed_retro_music_library(
            env,
            list(rm.get("tracks") or []),
            list(rm.get("noise_tracks") or []),
        )
        seed.seed_download_nested_files(env, self.params.get("download_nested_files") or [])


class SmsAlbumQueueRetroMarkor(DCTask):
    """Producer SMS thread (multi-msg + noise) → Retro queue order → Markor run-sheet notes."""

    app_names = ("simple sms messenger", "retro music", "markor")
    complexity = 6.0

    def initialize_task(self, env: device.Device) -> None:
        device.clear_directory(device.MARKOR_DATA, env.controller)
        rm = self.params.get("retro_music") or {}
        seed.seed_retro_music_library(
            env,
            list(rm.get("tracks") or []),
            list(rm.get("noise_tracks") or []),
        )
        seed.seed_sms_inbox(env, self.params.get("sms_messages") or {})


class RetroLightMusicPartyMarkorSms(DCTask):
    """Playlists with `[light music]` in name + tracks <3min → Markor CSV → SMS to label player night."""

    app_names = (
        "retro music",
        "markor",
        "simple sms messenger",
        "contacts",
    )
    complexity = 6.5

    def initialize_task(self, env: device.Device) -> None:
        device.clear_directory(device.MARKOR_DATA, env.controller)
        rm = self.params.get("retro_music") or {}
        seed.seed_retro_music_library(
            env,
            list(rm.get("tracks") or []),
            list(rm.get("noise_tracks") or []),
        )
        seed.seed_retro_playlists_room(env, list(self.params.get("retro_playlists") or []))
        contacts.clear_contacts(env.controller)
        block = self.params.get("contacts_data") or {}
        for c in block.get("target_contacts", []):
            contacts.add_contact_for_seed(
                c["name"], c["number"], env.controller, note=c.get("note")
            )
        for c in block.get("noise_contacts", []):
            contacts.add_contact_for_seed(
                c["name"], c["number"], env.controller, note=c.get("note")
            )


class CalendarFocusTracksRetroPlaylist(DCTask):
    """Setlist txt → Retro playlist (name = file stem) → M3U beside txt → Markor my favorite sons.md (playlist names)."""

    app_names = (
        "simple sms messenger",
        "retro music",
        "files",
        "markor",
    )
    complexity = 5.5

    def initialize_task(self, env: device.Device) -> None:
        device.clear_directory(device.MARKOR_DATA, env.controller)
        seed.seed_sms_inbox(env, self.params.get("sms_messages") or {})
        seed.seed_download_nested_files(env, self.params.get("download_nested_files") or [])
        rm = self.params.get("retro_music") or {}
        seed.seed_retro_music_library(
            env,
            list(rm.get("tracks") or []),
            list(rm.get("noise_tracks") or []),
        )


class GalleryVlcArtistPlaylistsFromImages(DCTask):
    """DCIM ``artist_*`` images each showing an artist name + video list → VLC playlists + Markor md files."""

    app_names = ("simple gallery pro", "vlc", "markor")
    complexity = 5.0

    def initialize_task(self, env: device.Device) -> None:
        seed.seed_gallery_images_for_markor(env, self.params)
        vm = self.params.get("vlc_videos") or {}
        seed.seed_vlc_videos(
            env,
            list(vm.get("tracks") or []),
            list(vm.get("noise_tracks") or []),
        )


class VlcPlaylistsToMarkorMdFiles(DCTask):
    """Two VLC playlists (names = contacts) from VLCVideos (+ noise) + SMS lineup confirmation."""

    app_names = ("vlc", "simple sms messenger", "contacts")
    complexity = 6.0

    def initialize_task(self, env: device.Device) -> None:
        block = self.params.get("contacts_data") or {}
        contacts.clear_contacts(env.controller)
        for c in block.get("target_contacts", []):
            contacts.add_contact_for_seed(
                c["name"], c["number"], env.controller, note=c.get("note")
            )
        for c in block.get("noise_contacts", []):
            contacts.add_contact_for_seed(
                c["name"], c["number"], env.controller, note=c.get("note")
            )
        vm = self.params.get("vlc_videos") or {}
        seed.seed_vlc_videos(
            env,
            list(vm.get("tracks") or []),
            list(vm.get("noise_tracks") or []),
        )
        # Agent must send SMS to contacts; start normalizer so outgoing messages
        # appear as SENT (not FAILED) on the SIM-less emulator.
        seed.start_sms_sent_normalizer(env)


class SmsFriendRecommendationsVlcPlaylists(DCTask):
    """SMS .mp4 picks vs VLCVideos on disk; SMS friends for missing names; VLC playlist per friend."""

    app_names = ("simple sms messenger", "vlc")
    complexity = 5.5

    def initialize_task(self, env: device.Device) -> None:
        seed.seed_sms_inbox(env, self.params.get("sms_messages") or {})
        vm = self.params.get("vlc_videos") or {}
        seed.seed_vlc_videos(
            env,
            list(vm.get("tracks") or []),
            list(vm.get("noise_tracks") or []),
        )


class SmsDavidTodoToTasks(DCTask):
    """David's todo SMS + noise; optional Tasks DB seed + Downloads reference file."""

    app_names = ("simple sms messenger", "tasks", "files")
    complexity = 4.5

    def initialize_task(self, env: device.Device) -> None:
        sms = self.params.get("sms_messages") or {}
        seed.seed_sms_inbox(env, sms)
        existing = self.params.get("existing_tasks_in_app") or {}
        db = existing.get("database")
        if db is not None:
            storage.setup_task_state_with_database(db, env)
        ref = self.params.get("task_reference_file")
        if isinstance(ref, dict) and ref.get("content") is not None:
            device.clear_download_filesystem_and_mediastore(env.controller)
            rel = ref.get("relative_or_abs") or ref.get("file_name") or "david_plan_ref.txt"
            seed.seed_download_file(env, rel, str(ref.get("content", "")))


class MarkorTaskAssignmentDistribute(DCTask):
    """assignments.md in Markor + contacts (+ optional empty Tasks)."""

    app_names = (
        "markor",
        "contacts",
        "simple sms messenger",
        "tasks",
    )
    complexity = 5.0

    def initialize_task(self, env: device.Device) -> None:
        mf = self.params.get("markor_file") or {}
        name = mf.get("file_name", "assignments.md")
        content = mf.get("content", "")
        seed.seed_markor_text_file(env, name, content)
        contacts_block = self.params.get("contacts_data") or {}
        contacts.clear_contacts(env.controller)
        for c in contacts_block.get("target_contacts", []):
            contacts.add_contact_for_seed(
                c["name"], c["number"], env.controller, note=c.get("note")
            )
        for c in contacts_block.get("noise_contacts", []):
            contacts.add_contact_for_seed(
                c["name"], c["number"], env.controller, note=c.get("note")
            )
        existing = self.params.get("existing_tasks_in_app") or {}
        db = existing.get("database")
        if db is not None:
            storage.setup_task_state_with_database(db, env)


class ChromeInviteCodeAndSmsSend(DCTask):
    """task.html in Downloads + contacts (Chrome + SMS)."""

    app_names = (
        "chrome",
        "simple sms messenger",
        "contacts",
        "files",
    )
    complexity = 5.0

    def initialize_task(self, env: device.Device) -> None:
        seed.seed_chrome_invite_task(env, self.params)


class FilesClosedProjectContactDelete(DCTask):
    """Closed-project notes in Downloads + Contacts to clean up."""

    app_names = ("files", "contacts")
    complexity = 4.5

    def initialize_task(self, env: device.Device) -> None:
        seed.seed_closed_project_files_and_contacts(env, self.params)


class SmsDavidClientsToContacts(DCTask):
    """David's client-lead SMS + noise; agent adds contacts."""

    app_names = ("simple sms messenger", "contacts")
    complexity = 4.5

    def initialize_task(self, env: device.Device) -> None:
        seed.seed_david_clients_to_contacts(env, self.params)


class CallLogTopContactsFavorite(DCTask):
    """Synthetic call history + Contacts; star top-N by frequency."""

    app_names = ("contacts",)
    complexity = 4.5

    def initialize_task(self, env: device.Device) -> None:
        seed.seed_call_log_top_favorites(env, self.params)


class CallLogContactTodoMarkorSync(DCTask):
    """Call log vs Markor contact todo — remove completed rows; pending → Tasks."""

    app_names = ("markor", "dialer", "tasks")
    complexity = 5.0

    def initialize_task(self, env: device.Device) -> None:
        seed.seed_call_log_and_markor_contact_todo(env, self.params)


class FilesWorkMergeToMarkorCsv(DCTask):
    """work_ddmmyyyy files in Downloads → merged CSV in Markor."""

    app_names = ("markor", "files")
    complexity = 5.0

    def initialize_task(self, env: device.Device) -> None:
        seed.seed_work_ddmm_files_for_merge_csv(env, self.params)


class GalleryImageListToMarkor(DCTask):
    """DCIM images (text on JPEG) + Markor checklist(s) transcribed from on-image notes."""

    app_names = ("simple gallery pro", "markor")
    complexity = 4.5

    def initialize_task(self, env: device.Device) -> None:
        seed.seed_gallery_images_for_markor(env, self.params)


class SmsAgentPhoneToMarkorTxt(DCTask):
    """SMS about agent phone + Markor log + duplicate in Downloads via Files."""

    app_names = ("simple sms messenger", "markor", "files")
    complexity = 5.0

    def initialize_task(self, env: device.Device) -> None:
        seed.seed_sms_agent_phone_markor(env, self.params)


# Public DataScope task registry.
TASK_CLASSES: tuple[type[DCTask], ...] = (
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
