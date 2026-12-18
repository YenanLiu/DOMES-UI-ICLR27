# Copyright 2025
"""GT cascade for ExpensePurgeHousingFoodLogMarkor.

**Source of truth**: ``expected_output`` in ``task_template.json``.

``rule_validation`` is **auto-derived** from ``expected_output`` by
``enrich_task_template`` — the template itself never stores ``rule_validation``.

Derivation mapping (expected_output → rule_validation):
  ``expected_output.expense_remaining`` — list of expense-record dicts, each with
    ``name``, ``amount``, ``category``, ``note`` (same schema as
    ``init_data.custom_params.expense_app_records``).  Cascade derives:
      • ``min_row_count`` = ``max_row_count`` = len(expense_remaining)
      • ``name_note_must_contain_each`` = [item["name"] …]
      • ``categories_must_not_include`` = (seeded_categories − remaining_categories),
        computed from ``custom_params.expense_app_records`` when available.

  ``expected_output.markor_files[i]`` → one ``markor_file`` rule each.
    ``content`` (multi-line string showing the expected document) is split on
    newlines; each non-empty line becomes one entry in
    ``must_contain_substrings``.  ``jaccard_count_each_must_contain=True``
    enables per-line-item Jaccard (missing a line → FN).
    ``penalize_extra_lines=True`` penalizes extra lines within the file as FP.
    Extra Markor files at the app level also add FP in aggregation.

Two app buckets:
  ``pro expense`` — expense_state rule (categories 3/4 absent, Airport express
                    row present after deletion, exact row count enforced).
  ``markor``      — two markor_file rules (delete-house-item.txt /
                    delete-food-item.txt, per-line Jaccard).
"""

from __future__ import annotations

from typing import Any

from .dc_shared import lines_as_substrings

TASK_TYPE = "ExpensePurgeHousingFoodLogMarkor"


def derive_rule_validation(
    expected_output: dict[str, Any],
    *,
    custom_params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Convert ``expected_output`` → ``rule_validation`` for the scoring engine.

    ``custom_params`` (the variant's ``init_data.custom_params``) is used to
    derive ``categories_must_not_include`` by comparing the seeded categories
    against the remaining categories in ``expense_remaining``.
    """
    rules: list[dict[str, Any]] = []

    # expense_state rule — derived from expense_remaining list of records
    exp_remaining = expected_output.get("expense_remaining")
    if isinstance(exp_remaining, list) and exp_remaining:
        names = [
            str(r.get("name") or "").strip()
            for r in exp_remaining
            if isinstance(r, dict) and r.get("name")
        ]
        remaining_cats = {
            int(r.get("category") or 0)
            for r in exp_remaining
            if isinstance(r, dict) and r.get("category")
        }

        rule: dict[str, Any] = {
            "kind": "expense_state",
            "app": "pro expense",
            "min_row_count": len(exp_remaining),
            "max_row_count": len(exp_remaining),
        }
        if names:
            rule["name_note_must_contain_each"] = names

        # Derive which categories were deleted (seeded − remaining)
        if custom_params is not None:
            seeded = custom_params.get("expense_app_records") or []
            seeded_cats = {
                int(r.get("category") or 0)
                for r in seeded
                if isinstance(r, dict) and r.get("category")
            }
            must_not = sorted(seeded_cats - remaining_cats)
            if must_not:
                rule["categories_must_not_include"] = must_not

        rules.append(rule)

    # markor_file rules — one per entry in markor_files list
    for mf in expected_output.get("markor_files") or []:
        if not isinstance(mf, dict):
            continue
        mf_rule: dict[str, Any] = {
            "kind": "markor_file",
            "file_name": str(mf.get("file_name") or ""),
            "must_contain_substrings": lines_as_substrings(str(mf.get("content") or "")),
            "jaccard_count_each_must_contain": True,
            "penalize_extra_lines": True,
        }
        rules.append(mf_rule)

    return {
        "scoring_mode": "app_jaccard",
        "rules": rules,
    }


def enrich_task_template(data: dict[str, Any]) -> None:
    """Inject ``rule_validation`` into ``custom_params`` from ``expected_output`` (in-place).

    Called by ``dispatch.enrich_dc_task_template`` before any scoring or validation.
    """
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
            continue
        cp = init.get("custom_params")
        if not isinstance(cp, dict):
            cp = {}
            init["custom_params"] = cp
        cp["rule_validation"] = derive_rule_validation(eo, custom_params=cp)


def cascade_validate_variant(variant: dict[str, Any]) -> list[str]:
    """Validate a single variant dict; return list of error strings (empty = ok)."""
    errs: list[str] = []

    eo = variant.get("expected_output")
    if not isinstance(eo, dict):
        return ["cascade: missing expected_output"]

    # Validate expense_remaining — must be a non-empty list of record dicts
    exp_remaining = eo.get("expense_remaining")
    if not isinstance(exp_remaining, list) or not exp_remaining:
        errs.append(
            "cascade: expected_output.expense_remaining must be a non-empty list "
            "of expense record dicts (name, amount, category, note)"
        )
    else:
        required_keys = {"name", "amount", "category", "note"}
        for i, item in enumerate(exp_remaining):
            if not isinstance(item, dict):
                errs.append(f"cascade: expense_remaining[{i}] is not a dict")
                continue
            missing = required_keys - set(item.keys())
            if missing:
                errs.append(f"cascade: expense_remaining[{i}] missing keys: {sorted(missing)!r}")
            forbidden = {
                "min_row_count",
                "max_row_count",
                "categories_must_not_include",
                "name_note_must_contain_each",
            }
            present_forbidden = forbidden & set(item.keys())
            if present_forbidden:
                errs.append(
                    f"cascade: expense_remaining[{i}] must not contain validation "
                    f"params (use plain record fields): {sorted(present_forbidden)!r}"
                )

    # Validate markor_files
    mf_list = eo.get("markor_files")
    if not isinstance(mf_list, list) or not mf_list:
        errs.append("cascade: expected_output.markor_files must be a non-empty list")
    else:
        for i, mf in enumerate(mf_list):
            if not isinstance(mf, dict):
                errs.append(f"cascade: markor_files[{i}] is not a dict")
                continue
            allowed_mf_keys = {"file_name", "content"}
            extra_mf = set(mf.keys()) - allowed_mf_keys
            if extra_mf:
                errs.append(f"cascade: markor_files[{i}] has unexpected keys: {sorted(extra_mf)!r}")
            if not str(mf.get("file_name") or "").strip():
                errs.append(f"cascade: markor_files[{i}].file_name is missing or empty")
            content = mf.get("content")
            if not isinstance(content, str) or not content.strip():
                errs.append(f"cascade: markor_files[{i}].content must be a non-empty string")
            elif not lines_as_substrings(content):
                errs.append(f"cascade: markor_files[{i}].content has no non-empty lines")

    # Validate that rule_validation was injected (requires enrich to have run)
    init = variant.get("init_data") or {}
    cp = init.get("custom_params")
    if not isinstance(cp, dict):
        return errs + ["cascade: missing init_data.custom_params"]

    rv = cp.get("rule_validation")
    if not isinstance(rv, dict):
        errs.append(
            "cascade: rule_validation not found in custom_params (was enrich_task_template called?)"
        )
        return errs

    rules = rv.get("rules") or []
    kinds = [r.get("kind") for r in rules if isinstance(r, dict)]
    for expected_kind in ("expense_state", "markor_file"):
        if expected_kind not in kinds:
            errs.append(f"cascade: expected rule kind {expected_kind!r} not found in derived rules")

    # expense_state must have both min and max row count set
    for r in rules:
        if isinstance(r, dict) and r.get("kind") == "expense_state":
            if not r.get("min_row_count"):
                errs.append("cascade: expense_state rule missing min_row_count")
            if not r.get("max_row_count"):
                errs.append("cascade: expense_state rule missing max_row_count")

    # markor_file rules must have jaccard_count_each_must_contain and penalize_extra_lines
    for r in rules:
        if isinstance(r, dict) and r.get("kind") == "markor_file":
            if not r.get("jaccard_count_each_must_contain"):
                errs.append(
                    f"cascade: markor_file {r.get('file_name')!r} missing "
                    "jaccard_count_each_must_contain"
                )
            if not r.get("penalize_extra_lines"):
                errs.append(
                    f"cascade: markor_file {r.get('file_name')!r} missing "
                    "penalize_extra_lines (extra lines in file must count as FP)"
                )

    # Round-trip consistency
    if isinstance(eo, dict):
        derived = derive_rule_validation(eo, custom_params=cp)
        if len(derived.get("rules") or []) != len(rules):
            errs.append(
                f"cascade: round-trip rule count mismatch: "
                f"derived={len(derived.get('rules') or [])} vs stored={len(rules)}"
            )

    return errs


def cascade_validate_task_template(data: dict[str, Any]) -> dict[int, list[str]]:
    """Return ``{variant_id: [errors]}`` for all variants in ``data``.

    Calls ``enrich_task_template`` first to inject ``rule_validation``,
    then validates each variant.
    """
    if str(data.get("task_type", "")) != TASK_TYPE:
        return {-1: [f"task_type mismatch: expected {TASK_TYPE!r}"]}
    enrich_task_template(data)
    out: dict[int, list[str]] = {}
    for v in data.get("variants") or []:
        if isinstance(v, dict):
            out[int(v.get("variant_id", -1))] = cascade_validate_variant(v)
    return out
