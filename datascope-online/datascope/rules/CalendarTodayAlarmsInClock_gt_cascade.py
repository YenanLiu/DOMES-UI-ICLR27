# Copyright 2025
"""GT cascade for CalendarTodayAlarmsInClock.

Task logic
----------
Read today's work-related events from Simple Calendar Pro.
For each work event:
  * Set a Clock alarm at the event's start time, label = event title.
  * Write one line in Markor file ``alarm_setup_log.md``:
      HH:MM - event title  (24-hour clock, no header row)

Two app buckets (weight = 1/2 each):
  ``clock``  — one ``alarm_state`` rule  (one entry per required alarm)
  ``markor`` — one ``markor_file`` rule  (one row per alarm in the log)

Derivation mapping (expected_output → rule_validation):

  ``expected_output.clock_alarms[i]`` → ``alarm_state`` rule entry
    {hour, minutes, label} as-is; alarm is TP only if BOTH time AND label match.
    Pre-seeded noise alarms are excluded from FP via ``jaccard_fp_baseline``,
    which is captured by ``seed_today_calendar_clock_task`` **after** all noise
    alarms are written to the device — reading the actual device state rather
    than relying on template metadata.

  ``expected_output.markor_files[i]`` → ``markor_file`` rule with:
    ``exact_data_rows``                  : list of expected CSV rows (no header).
    ``has_header: False``                : file has no header row.
    ``ignore_symbols_in_exact_data_rows``: punctuation differences ignored
                                          (e.g. "09:00 - Morning" == "09:00  Morning").
    ``penalize_extra_file_rows: True``   : each non-empty line in an EXTRA or
                                          wrong-named Markor file counts as one FP.
    Wrong filename → FN = n (expected rows absent) + FP = rows in wrong file.

Scoring (variant 1, n_alarms=2, n_rows=2, n_apps=2):
  Noise alarms are always in baseline → never counted as FP.
  all correct          → app_jaccard = 1.0
  1 alarm missing      → J_clock=1/2 → app_jaccard = (1/2+1)/2 = 3/4 = 0.75
  2 alarms missing     → J_clock=0/2 → app_jaccard = (0+1)/2 = 0.5
  1 spurious alarm     → FP_clock+1 → J_clock=2/3 → app_jaccard = (2/3+1)/2 ≈ 0.833
  2 spurious alarms    → FP_clock+2 → J_clock=2/4 → app_jaccard = (1/2+1)/2 = 0.75
  1 markor row missing → J_m=1/2 → app_jaccard = (1+1/2)/2 = 3/4 = 0.75
  1 extra markor row   → FP_m+1 → J_m=2/3 → app_jaccard = (1+2/3)/2 ≈ 0.833
  wrong markor name (2-row file) → J_m=0/4=0 → app_jaccard=0.5
  (Previously: noise alarms caused FP=3 → J_clock=2/5=0.4 → app_jaccard=0.7
   even when correct. Fixed by capturing alarm baseline inside seed function.)
"""

from __future__ import annotations

from typing import Any

TASK_TYPE = "CalendarTodayAlarmsInClock"

# Fields that must NOT appear in expected_output (rule metadata goes in cascade only)
_FORBIDDEN_EO_FIELDS: set[str] = {"rule_validation", "rules"}
_FORBIDDEN_MARKOR_FIELDS: set[str] = {
    "has_header",
    "ignore_symbols_in_exact_data_rows",
    "must_contain_substrings",
    "must_contain",
    "penalize_extra_file_rows",
}


# ── rule derivation ───────────────────────────────────────────────────────────


def derive_rule_validation(expected_output: dict[str, Any]) -> dict[str, Any]:
    """Convert ``expected_output`` → ``rule_validation`` dict for the scoring engine.

    Always call this fresh from ``expected_output``; never read from template cache.
    """
    rules: list[dict[str, Any]] = []

    # alarm_state rule — one entry per required Clock alarm
    clock_alarms = [a for a in (expected_output.get("clock_alarms") or []) if isinstance(a, dict)]
    if clock_alarms:
        rules.append(
            {
                "kind": "alarm_state",
                "alarms_required": [
                    {
                        "hour": int(a["hour"]),
                        "minutes": int(a["minutes"]),
                        "label": str(a["label"]),
                    }
                    for a in clock_alarms
                ],
            }
        )

    # markor_file rule — per-row Jaccard; wrong filename → FP per row
    for mf in expected_output.get("markor_files") or []:
        if not isinstance(mf, dict):
            continue
        file_name = str(mf.get("file_name") or "").strip()
        exact_rows = [str(r).strip() for r in (mf.get("exact_data_rows") or []) if str(r).strip()]
        if not file_name or not exact_rows:
            continue
        rules.append(
            {
                "kind": "markor_file",
                "file_name": file_name,
                "exact_data_rows": exact_rows,
                "has_header": False,
                "ignore_symbols_in_exact_data_rows": True,
                "penalize_extra_file_rows": True,
            }
        )

    return {"scoring_mode": "app_jaccard", "rules": rules}


# ── enrichment ────────────────────────────────────────────────────────────────


def enrich_task_template(data: dict[str, Any]) -> None:
    """Inject ``rule_validation`` into ``custom_params`` from ``expected_output`` (in-place).

    Called by ``dispatch.enrich_dc_task_template`` before any scoring or
    validation.  Always overwrites any pre-existing ``rule_validation`` so the
    template ``expected_output`` is the authoritative source of truth.
    """
    if str(data.get("task_type", "")) != TASK_TYPE:
        return
    for variant in data.get("variants") or []:
        if not isinstance(variant, dict):
            continue
        eo = variant.get("expected_output")
        if not isinstance(eo, dict):
            continue
        init = variant.setdefault("init_data", {})
        cp = init.setdefault("custom_params", {})
        cp["rule_validation"] = derive_rule_validation(eo)


# ── validation ────────────────────────────────────────────────────────────────


def cascade_validate_variant(variant: dict[str, Any]) -> list[str]:
    """Validate a single variant dict; return list of error strings (empty = ok).

    Assumes ``enrich_task_template`` has already been called.
    """
    errs: list[str] = []

    eo = variant.get("expected_output")
    if not isinstance(eo, dict) or not eo:
        return ["cascade: expected_output missing or empty"]

    # Forbidden top-level keys in expected_output
    for key in _FORBIDDEN_EO_FIELDS:
        if key in eo:
            errs.append(
                f"cascade: expected_output must not contain {key!r}; "
                "rule_validation is derived from expected_output at runtime"
            )

    # ── clock_alarms ──────────────────────────────────────────────────────────
    ca_list = eo.get("clock_alarms")
    if not isinstance(ca_list, list) or not ca_list:
        errs.append("cascade: expected_output.clock_alarms must be a non-empty list")
    else:
        for i, ca in enumerate(ca_list):
            if not isinstance(ca, dict):
                errs.append(f"cascade: clock_alarms[{i}] is not a dict")
                continue
            if "hour" not in ca or "minutes" not in ca:
                errs.append(f"cascade: clock_alarms[{i}] missing 'hour' or 'minutes'")
            if not str(ca.get("label") or "").strip():
                errs.append(f"cascade: clock_alarms[{i}].label is empty")

    # ── markor_files ──────────────────────────────────────────────────────────
    mf_list = eo.get("markor_files")
    if not isinstance(mf_list, list) or not mf_list:
        errs.append("cascade: expected_output.markor_files must be a non-empty list")
    else:
        for i, mf in enumerate(mf_list):
            if not isinstance(mf, dict):
                errs.append(f"cascade: markor_files[{i}] is not a dict")
                continue
            for bad in _FORBIDDEN_MARKOR_FIELDS:
                if bad in mf:
                    errs.append(
                        f"cascade: markor_files[{i}] contains forbidden field {bad!r}; "
                        "rule-level metadata belongs in the cascade, not the template"
                    )
            if not str(mf.get("file_name") or "").strip():
                errs.append(f"cascade: markor_files[{i}].file_name is missing or empty")
            rows = mf.get("exact_data_rows")
            if not isinstance(rows, list) or not rows:
                errs.append(
                    f"cascade: markor_files[{i}].exact_data_rows must be "
                    "a non-empty list of row strings"
                )

    # ── injected rule_validation ───────────────────────────────────────────────
    init = variant.get("init_data") or {}
    cp = init.get("custom_params") if isinstance(init, dict) else None
    if not isinstance(cp, dict):
        return errs + ["cascade: missing init_data.custom_params"]

    rv = cp.get("rule_validation")
    if not isinstance(rv, dict):
        errs.append(
            "cascade: rule_validation not found in custom_params (was enrich_task_template called?)"
        )
        return errs

    if rv.get("scoring_mode") != "app_jaccard":
        errs.append("cascade: rule_validation.scoring_mode must be 'app_jaccard'")

    rules = rv.get("rules") or []
    kinds = [r.get("kind") for r in rules if isinstance(r, dict)]
    for expected_kind in ("alarm_state", "markor_file"):
        if expected_kind not in kinds:
            errs.append(f"cascade: expected rule kind {expected_kind!r} not found in derived rules")

    for i, r in enumerate(rules):
        if not isinstance(r, dict):
            continue
        if r.get("kind") == "alarm_state":
            alarms = r.get("alarms_required") or []
            if not alarms:
                errs.append(f"cascade: rules[{i}] alarm_state.alarms_required is empty")
        elif r.get("kind") == "markor_file":
            if not str(r.get("file_name") or "").strip():
                errs.append(f"cascade: rules[{i}] markor_file.file_name is empty")
            if not r.get("exact_data_rows"):
                errs.append(f"cascade: rules[{i}] markor_file.exact_data_rows is empty")
            if not r.get("penalize_extra_file_rows"):
                errs.append(f"cascade: rules[{i}] markor_file missing 'penalize_extra_file_rows'")
            if r.get("has_header") is not False:
                errs.append(f"cascade: rules[{i}] markor_file.has_header must be False")
            if not r.get("ignore_symbols_in_exact_data_rows"):
                errs.append(
                    f"cascade: rules[{i}] markor_file missing 'ignore_symbols_in_exact_data_rows'"
                )

    # Round-trip consistency check
    if isinstance(eo, dict) and not errs:
        derived = derive_rule_validation(eo)
        if len(derived.get("rules") or []) != len(rules):
            errs.append(
                f"cascade: round-trip rule count mismatch: "
                f"derived={len(derived.get('rules') or [])} vs stored={len(rules)}"
            )

    return errs


def cascade_validate_task_template(data: dict[str, Any]) -> dict[int, list[str]]:
    """Return ``{variant_id: [errors]}`` for all variants in ``data``.

    Calls ``enrich_task_template`` first, then validates each variant.
    """
    if str(data.get("task_type", "")) != TASK_TYPE:
        return {-1: [f"task_type mismatch: expected {TASK_TYPE!r}"]}
    enrich_task_template(data)
    out: dict[int, list[str]] = {}
    for v in data.get("variants") or []:
        if isinstance(v, dict):
            out[int(v.get("variant_id", -1))] = cascade_validate_variant(v)
    return out
