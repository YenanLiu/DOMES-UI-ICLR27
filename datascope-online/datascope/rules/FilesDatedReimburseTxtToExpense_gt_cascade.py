# Copyright 2025
"""GT cascade for FilesDatedReimburseTxtToExpense.

**Source of truth**: ``expected_output`` in ``task_template.json``.

``rule_validation`` is **auto-derived** from ``expected_output`` by
``enrich_task_template`` — the template itself never stores ``rule_validation``.

expected_output format (per-item, agent-actions only):
  ``expenses_added`` – list of items the agent must ADD; each item has
                       ``name_note_contains`` (matching substring),
                       ``category`` (int, Pro Expense category id), and optionally
                       ``amount`` (int, stored amount in cents).
  Pre-seeded background records (``expense_seed.existing_records``) are NOT listed
  in ``expected_output`` and are NOT counted in ``min_row_count``.

Derivation → single ``expense_state`` rule:
  min_row_count          = len(expenses_added)  (GT items only; cascade does NOT
                           add the baseline count — validation runner clears DB first)
  name_note_must_contain_each = name_note_contains values from expenses_added
  item_amounts           = parallel list of amounts (cents) from expenses_added;
                           each item's TP in Jaccard requires both substring AND
                           matching amount on the same row
  amounts_must_include   = flat list of amounts for the binary eval check
  category_count_minimum = per-category count derived from expenses_added items
                           that carry a ``category`` field
"""

from __future__ import annotations

from typing import Any

TASK_TYPE = "FilesDatedReimburseTxtToExpense"


def derive_rule_validation(expected_output: dict[str, Any]) -> dict[str, Any]:
    """Convert per-item ``expected_output`` → ``rule_validation`` for the scoring engine.

    ``min_row_count`` is derived from ``len(expenses_added)`` only (GT items the agent
    must add).  Pre-seeded background records are NOT included — the validation scenario
    runner calls ``clear_all`` before each scenario so they are not present when scoring.
    """
    added: list[dict[str, Any]] = [
        item for item in (expected_output.get("expenses_added") or []) if isinstance(item, dict)
    ]

    substrings = [
        str(item["name_note_contains"]) for item in added if item.get("name_note_contains")
    ]

    # Per-item amounts (cents): parallel to substrings list.
    amounts: list[int | None] = [
        int(item["amount"]) if "amount" in item else None for item in added
    ]
    has_amounts = any(a is not None for a in amounts)

    # Per-item category list — used by the injector to assign each named row the correct
    # category so it doesn't need to add extra rows to satisfy category_count_minimum.
    cat_list: list[int] = [int(item["category"]) for item in added if "category" in item]

    cat_counts: dict[str, int] = {}
    for cat in cat_list:
        cat_counts[str(cat)] = cat_counts.get(str(cat), 0) + 1

    rule: dict[str, Any] = {
        "kind": "expense_state",
        "app": "pro expense",
        "min_row_count": len(added),
        # Per-item Jaccard: each required substring is one item.
        # Missing one item yields a partial score instead of zero.
        "jaccard_count_each_must_contain": True,
    }
    if substrings:
        rule["name_note_must_contain_each"] = substrings
    if has_amounts:
        # Parallel to name_note_must_contain_each: TP requires both substring AND amount.
        rule["item_amounts"] = amounts
        # Flat list for binary eval: each amount must appear in at least one row.
        rule["amounts_must_include"] = [a for a in amounts if a is not None]
    if cat_list:
        # Full list (with duplicates) so injector cycles through and assigns each named
        # row its own category; scorer deduplicates this to a presence check.
        rule["categories_must_include"] = cat_list
    if cat_counts:
        rule["category_count_minimum"] = cat_counts

    return {
        "scoring_mode": "app_jaccard",
        "rules": [rule],
    }


def enrich_task_template(data: dict[str, Any]) -> None:
    """Inject ``rule_validation`` into ``custom_params`` from ``expected_output``.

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
        cp["rule_validation"] = derive_rule_validation(eo)


def cascade_validate_variant(variant: dict[str, Any]) -> list[str]:
    """Validate a single variant dict; return list of error strings (empty = ok).

    Assumes ``enrich_task_template`` has already been called so that
    ``custom_params.rule_validation`` exists.
    """
    errs: list[str] = []

    eo = variant.get("expected_output")
    if not isinstance(eo, dict):
        return ["cascade: missing expected_output"]

    # expenses_added: non-empty list of per-item dicts, each with name_note_contains
    added = eo.get("expenses_added") or []
    if not added:
        errs.append("cascade: expected_output.expenses_added is empty")
    else:
        for i, item in enumerate(added):
            if not isinstance(item, dict):
                errs.append(f"cascade: expenses_added[{i}] is not a dict")
                continue
            if not item.get("name_note_contains"):
                errs.append(f"cascade: expenses_added[{i}] missing name_note_contains")

    # expenses_existing must NOT appear (pre-seeded items belong in expense_seed, not here)
    if "expenses_existing" in eo:
        errs.append(
            "cascade: expected_output must not contain 'expenses_existing'; "
            "pre-seeded records belong in expense_seed.existing_records, not in expected_output"
        )

    # Verify rule_validation was injected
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
    if "expense_state" not in kinds:
        errs.append("cascade: expected rule kind 'expense_state' not found in derived rules")

    # Round-trip: derive with baseline_count=0 (structure check only, count may differ)
    derived = derive_rule_validation(eo)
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
    enrich_task_template(data)
    out: dict[int, list[str]] = {}
    if str(data.get("task_type", "")) != TASK_TYPE:
        return {-1: [f"task_type mismatch: expected {TASK_TYPE!r}"]}
    for v in data.get("variants") or []:
        if isinstance(v, dict):
            out[int(v.get("variant_id", -1))] = cascade_validate_variant(v)
    return out
