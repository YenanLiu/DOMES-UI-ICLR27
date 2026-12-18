"""Resolve only tasks whose published templates require derived rules."""
from importlib import import_module

_DERIVED = frozenset({
    "CalendarMeetingPrepAndNotify",
    "CallLogContactTodoMarkorSync",
    "CallLogTopContactsFavorite",
    "ChromeInviteCodeAndSmsSend",
    "FilesClosedProjectContactDelete",
    "FilesWorkMergeToMarkorCsv",
    "MarkorTaskAssignmentDistribute",
    "SmsDavidClientsToContacts",
})

def enrich_lh_task_template(data):
    """Preserve explicit rubrics and fill missing ones for known tasks."""
    name = data["task_type"]
    for variant in data["variants"]:
        custom = variant["init_data"]["custom_params"]
        if (custom.get("rule_validation") or {}).get("rules"):
            continue
        if name not in _DERIVED:
            raise ValueError(f"No grading rules for {name}")
        module = import_module(f".{name}_gt_cascade", __package__)
        module.enrich_task_template({**data, "variants":[variant]})
        if not (custom.get("rule_validation") or {}).get("rules"):
            raise ValueError(f"Could not derive grading rules for {name}")
