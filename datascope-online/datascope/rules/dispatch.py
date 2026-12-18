# Copyright 2025
"""Route task_type to template-specific GT cascade validators.

每个任务对应一个 ``*_gt_cascade.py`` 模块；模块名与 task_type 字符串完全一致。
所有任务均使用通用基础层（``_generic_cascade``）做结构级校验；
任务专属推导逻辑（如 ``CalendarMeetingPrepAndNotify``、``SmsDavidTodoToTasks``
等）在各自模块中实现。
"""

from __future__ import annotations

from typing import Any

# ── 全量任务注册表 ─────────────────────────────────────────────────────────────
# key: task_type 字符串（与 task_template.json 中 "task_type" 完全一致）
# value: 对应 *_gt_cascade 模块名（无 .py 后缀）

_CASCADE: dict[str, str] = {
    # Calendar
    "CalendarFocusTracksRetroPlaylist": "CalendarFocusTracksRetroPlaylist_gt_cascade",
    "CalendarMeetingPrepAndNotify": "CalendarMeetingPrepAndNotify_gt_cascade",
    "CalendarTodayAlarmsInClock": "CalendarTodayAlarmsInClock_gt_cascade",
    # CallLog
    "CallLogContactTodoMarkorSync": "CallLogContactTodoMarkorSync_gt_cascade",
    "CallLogTopContactsFavorite": "CallLogTopContactsFavorite_gt_cascade",
    # Chrome
    "ChromeInviteCodeAndSmsSend": "ChromeInviteCodeAndSmsSend_gt_cascade",
    # Expense / Files
    "ExpensePurgeHousingFoodLogMarkor": "ExpensePurgeHousingFoodLogMarkor_gt_cascade",
    "FilesClosedProjectContactDelete": "FilesClosedProjectContactDelete_gt_cascade",
    "FilesDatedReimburseTxtToExpense": "FilesDatedReimburseTxtToExpense_gt_cascade",
    "FilesPartyMenuRecipesToBroccoli": "FilesPartyMenuRecipesToBroccoli_gt_cascade",
    "FilesSetlistExportRetroM3u": "FilesSetlistExportRetroM3u_gt_cascade",
    "FilesWorkEventsToCalendar": "FilesWorkEventsToCalendar_gt_cascade",
    "FilesWorkMergeToMarkorCsv": "FilesWorkMergeToMarkorCsv_gt_cascade",
    # Gallery
    "GalleryImageListToMarkor": "GalleryImageListToMarkor_gt_cascade",
    "GalleryVlcArtistPlaylistsFromImages": "GalleryVlcArtistPlaylistsFromImages_gt_cascade",
    # Markor
    "MarkorTaskAssignmentDistribute": "MarkorTaskAssignmentDistribute_gt_cascade",
    # Recipe
    "RecipeNutFreePurgeLogMarkor": "RecipeNutFreePurgeLogMarkor_gt_cascade",
    # Retro
    "RetroLightMusicPartyMarkorSms": "RetroLightMusicPartyMarkorSms_gt_cascade",
    # Sms
    "SmsAgentPhoneToMarkorTxt": "SmsAgentPhoneToMarkorTxt_gt_cascade",
    "SmsAlbumQueueRetroMarkor": "SmsAlbumQueueRetroMarkor_gt_cascade",
    "SmsColleagueTripReimburseToExpense": "SmsColleagueTripReimburseToExpense_gt_cascade",
    "SmsDavidBugfixToCalendar": "SmsDavidBugfixToCalendar_gt_cascade",
    "SmsDavidClientsToContacts": "SmsDavidClientsToContacts_gt_cascade",
    "SmsDavidTodoToTasks": "SmsDavidTodoToTasks_gt_cascade",
    "SmsExpenseAuditAndReport": "SmsExpenseAuditAndReport_gt_cascade",
    "SmsFamilyRecipeToBroccoli": "SmsFamilyRecipeToBroccoli_gt_cascade",
    "SmsFriendRecommendationsVlcPlaylists": "SmsFriendRecommendationsVlcPlaylists_gt_cascade",
    "SmsPotluckRecipeBroccoliCalendar": "SmsPotluckRecipeBroccoliCalendar_gt_cascade",
    "SmsStockDataToMarkorCsv": "SmsStockDataToMarkorCsv_gt_cascade",
    "SmsWorkoutPlaylistRetroMarkor": "SmsWorkoutPlaylistRetroMarkor_gt_cascade",
    "SmsWorkPlanToMarkorTodo": "SmsWorkPlanToMarkorTodo_gt_cascade",
    # Vlc
    "VlcPlaylistsToMarkorMdFiles": "VlcPlaylistsToMarkorMdFiles_gt_cascade",
}

# 保留向后兼容别名（enrich == cascade）
_ENRICH = _CASCADE


# ── 内部工具 ──────────────────────────────────────────────────────────────────


def _call(mod_name: str, fn: str, data: dict[str, Any]) -> Any:
    import importlib

    m = importlib.import_module(f".{mod_name}", package=__package__)
    return getattr(m, fn)(data)


# ── 公共 API ──────────────────────────────────────────────────────────────────


def enrich_dc_task_template(data: dict[str, Any]) -> None:
    """Inject deterministic expected_output + rule_validation per task_type. In-place.

    大多数任务的 expected_output 已由 task_template.json 维护，此函数为保持
    与旧代码的向后兼容而保留；新任务无需实现 enrich_task_template。
    """
    tt = str(data.get("task_type", ""))
    mod = _ENRICH.get(tt)
    if mod:
        _call(mod, "enrich_task_template", data)


def cascade_validate_dc_task_template(data: dict[str, Any]) -> dict[int, list[str]]:
    """Returns variant_id -> list of error messages per variant.

    Unknown task types return {} (no cascade implemented).
    """
    tt = str(data.get("task_type", ""))
    mod = _CASCADE.get(tt)
    if mod:
        return _call(mod, "cascade_validate_task_template", data)
    return {}


def list_registered_task_types() -> list[str]:
    """Return all task types with registered cascade modules (sorted)."""
    return sorted(_CASCADE.keys())
