# Copyright 2025
"""GT cascade for SmsAgentPhoneToMarkorTxt.

**Source of truth**: ``expected_output`` in ``task_template.json``.

``rule_validation`` is **auto-derived** from ``expected_output`` by
``enrich_task_template`` — the template itself must **never** store
``rule_validation`` in ``init_data.custom_params``.

Each header line has the format ``<sender> | <send_time>`` (no ``***`` markers;
those appeared only as visual decoration in the task goal description).
Format: ``OpsBot | Oct 30, 2023, 4:00 PM`` — English month abbreviation,
day, year, 12-hour AM/PM clock, UTC, no leading zero in the hour.

Derivation mapping:

  ``expected_output.markor_files[].sms_header_items``
    → one ``markor_file`` rule per file with:
        - ``jaccard_count_each_must_contain: true``  (each header line = one Jaccard item)
        - ``ignore_symbols_in_substring_match: true`` (punctuation differences tolerated;
          sender name and timestamp must match as alphanumeric content)
        - ``must_contain_substrings`` = sms_header_items list

  ``expected_output.download_files[].must_contain`` + ``.path``
    → one ``download_file`` rule per file with:
        - ``jaccard_count_each_must_contain: true``  (each header line = one Jaccard item)
        - ``must_contain_substrings`` = must_contain list

**2 app buckets**: ``markor`` (from ``markor_file``) + ``download`` (from
``download_file``).  Equal weights 1/2 each.

Scoring:
  - ``app_jaccard``  : 0.5 × jaccard_markor + 0.5 × jaccard_download.
    Both buckets use per-item Jaccard: TP per header line found, FN per line
    missing; FP = extra lines in markor file or extra Markor files.
    Missing a single header line → FN = 1 (partial credit, not total failure).
"""

from __future__ import annotations

import json
from typing import Any

TASK_TYPE = "SmsAgentPhoneToMarkorTxt"


def derive_rule_validation(expected_output: dict[str, Any]) -> dict[str, Any]:
    """Convert ``expected_output`` → ``rule_validation`` for the scoring engine."""
    rules: list[dict[str, Any]] = []

    for mf in expected_output.get("markor_files") or []:
        if not isinstance(mf, dict):
            continue
        file_name = str(mf.get("file_name") or "").strip()
        if not file_name:
            continue
        items = [str(x).strip() for x in (mf.get("sms_header_items") or []) if str(x).strip()]
        rules.append(
            {
                "kind": "markor_file",
                "file_name": file_name,
                "must_contain_substrings": items,
                "jaccard_count_each_must_contain": True,
                "ignore_symbols_in_substring_match": True,
            }
        )

    for df in expected_output.get("download_files") or []:
        if not isinstance(df, dict):
            continue
        path = str(df.get("path") or "").strip()
        if not path:
            continue
        subs = [str(x).strip() for x in (df.get("must_contain") or []) if str(x).strip()]
        rules.append(
            {
                "kind": "download_file",
                "relative_or_abs": path,
                "must_contain_substrings": subs,
                "jaccard_count_each_must_contain": True,
            }
        )

    return {"scoring_mode": "app_jaccard", "rules": rules}


def enrich_task_template(data: dict[str, Any]) -> None:
    """Inject ``rule_validation`` from ``expected_output`` into ``custom_params`` (in-place)."""
    if str(data.get("task_type", "")) != TASK_TYPE:
        return
    for v in data.get("variants") or []:
        if not isinstance(v, dict):
            continue
        eo = v.get("expected_output")
        if not isinstance(eo, dict):
            continue
        init = v.get("init_data")
        if not isinstance(init, dict):
            v["init_data"] = {}
            init = v["init_data"]
        cp = init.get("custom_params")
        if not isinstance(cp, dict):
            init["custom_params"] = {}
            cp = init["custom_params"]
        cp["rule_validation"] = derive_rule_validation(eo)


def _norm(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2)


def cascade_validate_variant(variant: dict[str, Any]) -> list[str]:
    """Validate one variant (call after ``enrich_task_template``).

    Checks:
    1. ``expected_output`` has ``markor_files`` (with ``sms_header_items``) and
       ``download_files`` (with ``path`` + ``must_contain``).
    2. ``rule_validation`` was injected and matches ``derive_rule_validation``.
    3. Each derived rule carries the required fields.
    """
    errs: list[str] = []

    eo = variant.get("expected_output")
    if not isinstance(eo, dict):
        return ["cascade: missing expected_output"]

    # --- validate markor_files ---
    mf_list = eo.get("markor_files") or []
    if not isinstance(mf_list, list) or not mf_list:
        errs.append("cascade: expected_output.markor_files must be a non-empty list")
    else:
        for i, mf in enumerate(mf_list):
            if not isinstance(mf, dict):
                errs.append(f"cascade: markor_files[{i}] is not a dict")
                continue
            if not str(mf.get("file_name") or "").strip():
                errs.append(f"cascade: markor_files[{i}].file_name missing")
            items = mf.get("sms_header_items")
            if not isinstance(items, list) or not items:
                errs.append(f"cascade: markor_files[{i}].sms_header_items must be a non-empty list")

    # --- validate download_files ---
    df_list = eo.get("download_files") or []
    if not isinstance(df_list, list) or not df_list:
        errs.append("cascade: expected_output.download_files must be a non-empty list")
    else:
        for i, df in enumerate(df_list):
            if not isinstance(df, dict):
                errs.append(f"cascade: download_files[{i}] is not a dict")
                continue
            if not str(df.get("path") or "").strip():
                errs.append(f"cascade: download_files[{i}].path missing")
            subs = df.get("must_contain")
            if not isinstance(subs, list) or not subs:
                errs.append(f"cascade: download_files[{i}].must_contain must be a non-empty list")

    if errs:
        return errs

    # --- check rule_validation consistency ---
    init = variant.get("init_data") or {}
    cp = init.get("custom_params")
    if not isinstance(cp, dict):
        return errs + ["cascade: missing init_data.custom_params"]

    rv = cp.get("rule_validation")
    if not isinstance(rv, dict) or not rv.get("rules"):
        errs.append("cascade: rule_validation not injected (was enrich_task_template called?)")
        return errs

    synthetic = derive_rule_validation(eo)
    if _norm(rv) != _norm(synthetic):
        errs.append(
            f"cascade: rule_validation JSON != derive_rule_validation(expected_output)\n"
            f"  actual  = {_norm(rv)}\n"
            f"  derived = {_norm(synthetic)}"
        )

    # --- validate derived rule fields ---
    for i, r in enumerate(rv.get("rules") or []):
        if not isinstance(r, dict):
            continue
        kind = r.get("kind")
        if kind == "markor_file":
            if not r.get("jaccard_count_each_must_contain"):
                errs.append(
                    f"cascade: rules[{i}] markor_file missing jaccard_count_each_must_contain"
                )
            if not r.get("must_contain_substrings"):
                errs.append(f"cascade: rules[{i}] markor_file missing must_contain_substrings")
        elif kind == "download_file":
            if not r.get("must_contain_substrings"):
                errs.append(f"cascade: rules[{i}] download_file missing must_contain_substrings")
            if not r.get("jaccard_count_each_must_contain"):
                errs.append(
                    f"cascade: rules[{i}] download_file missing "
                    "jaccard_count_each_must_contain (each header line must be "
                    "an independent data point)"
                )

    return errs


def cascade_validate_task_template(data: dict[str, Any]) -> dict[int, list[str]]:
    """Return ``{variant_id: [errors]}`` for all variants.

    Calls ``enrich_task_template`` first so ``rule_validation`` is present
    when ``cascade_validate_variant`` runs its consistency checks.
    """
    if str(data.get("task_type", "")) != TASK_TYPE:
        return {-1: [f"task_type mismatch: expected {TASK_TYPE!r}"]}
    enrich_task_template(data)
    out: dict[int, list[str]] = {}
    for v in data.get("variants") or []:
        if isinstance(v, dict):
            out[int(v.get("variant_id", -1))] = cascade_validate_variant(v)
    return out
