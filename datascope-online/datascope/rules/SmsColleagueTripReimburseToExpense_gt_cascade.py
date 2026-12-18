# Copyright 2025
"""Validate expense records and the independent checks on the SMS reply.

Expense amounts use integer cents. Each name and amount pair is one item in
the expense app. The SMS rubric covers the total and the specific details
listed by the template. Some versions check only a subset of the expenses.
Retain explicit grading rules and derive them only when absent.
"""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
from typing import Any

TASK_TYPE = "SmsColleagueTripReimburseToExpense"


def derive_rule_validation(expected_output: dict[str, Any]) -> dict[str, Any]:
    """Convert ``expected_output`` → ``rule_validation`` for the scoring engine."""
    rules: list[dict[str, Any]] = []

    # expense_state rule — aggregate per-item entries into one bulk rule
    exp_items = [
        item for item in (expected_output.get("expenses_added") or []) if isinstance(item, dict)
    ]
    if exp_items:
        name_subs = [
            str(item["name_note_contains"]) for item in exp_items if item.get("name_note_contains")
        ]
        categories = [int(item["category"]) for item in exp_items if "category" in item]
        # item_amounts is parallel to name_subs; None means no amount check for that item
        item_amounts = [
            int(item["amount"]) if item.get("amount") is not None else None for item in exp_items
        ]
        rule: dict[str, Any] = {
            "kind": "expense_state",
            "app": "pro expense",
            "name_note_must_contain_each": name_subs,
            "item_amounts": item_amounts,
            "categories_must_include": categories,
            # min_row_count auto-derived; not stored in expected_output
            "min_row_count": len(exp_items),
            # per-item Jaccard: each (name + amount) pair counts as one TP/FN
            "jaccard_count_each_must_contain": True,
        }
        rules.append(rule)

    # sms_sent rules — one rule per data point so each is scored independently:
    #   entry 0: total amount keyword        → 1 data point
    #   entry 1-N: expense name+amount pair  → 1 data point each
    sms_list = expected_output.get("sms_sent") or []
    for sms_spec in sms_list:
        if not isinstance(sms_spec, dict):
            continue
        rule = {
            "kind": "sms_sent",
            "address": str(sms_spec.get("to") or ""),
            "body_contains_all": list(sms_spec.get("body_must_contain") or []),
            # compare after stripping punctuation/symbols so formatting differences are ignored
            "ignore_symbols_in_body_match": True,
        }
        rules.append(rule)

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
        if "rule_validation" not in cp:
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

    # Validate expenses_added
    exp_list = eo.get("expenses_added") or []
    if not exp_list:
        errs.append("cascade: expected_output.expenses_added is empty")
    else:
        for idx, item in enumerate(exp_list):
            if not isinstance(item, dict):
                errs.append(f"cascade: expected_output.expenses_added[{idx}] is not a dict")
                continue
            if not str(item.get("name_note_contains") or "").strip():
                errs.append(
                    f"cascade: expected_output.expenses_added[{idx}].name_note_contains is missing"
                )
            if "category" not in item:
                errs.append(f"cascade: expected_output.expenses_added[{idx}].category is missing")
            if "amount" not in item:
                errs.append(
                    f"cascade: expected_output.expenses_added[{idx}].amount is missing "
                    "(must be in cents, e.g. 120 CNY → 12000)"
                )
            if "min_row_count" in item:
                errs.append(
                    f"cascade: expected_output.expenses_added[{idx}] must NOT contain "
                    "min_row_count (auto-derived from len(expenses_added))"
                )

    # Validate sms_sent
    sms_list = eo.get("sms_sent") or []
    if not sms_list:
        errs.append("cascade: expected_output.sms_sent is empty")
    else:
        sms = sms_list[0] if isinstance(sms_list[0], dict) else {}
        if not str(sms.get("to") or "").strip():
            errs.append("cascade: expected_output.sms_sent[0].to is missing")
        if not (sms.get("body_must_contain") or []):
            errs.append("cascade: expected_output.sms_sent[0].body_must_contain is empty")

    # Validate rule_validation was injected (requires enrich to have run)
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
    for expected_kind in ("expense_state", "sms_sent"):
        if expected_kind not in kinds:
            errs.append(f"cascade: expected rule kind {expected_kind!r} not found in derived rules")

    # Check expense_state rule has item_amounts (per-item amount validation)
    for r in rules:
        if isinstance(r, dict) and r.get("kind") == "expense_state":
            if not r.get("item_amounts"):
                errs.append(
                    "cascade: expense_state rule missing item_amounts "
                    "(add 'amount' in cents to each expenses_added entry)"
                )
            break

    sms_rules = [r for r in rules if isinstance(r, dict) and r.get("kind") == "sms_sent"]
    if len(sms_rules) != len(sms_list):
        errs.append(f"Expected {len(sms_list)} declared SMS checks, found {len(sms_rules)}")
    for index, (spec, rule) in enumerate(zip(sms_list, sms_rules)):
        if not isinstance(spec, dict) or not spec.get("to") or not spec.get("body_must_contain"):
            errs.append(f"Incomplete SMS check {index}")
            continue
        if (
            rule.get("address") != spec["to"]
            or rule.get("body_contains_all") != spec["body_must_contain"]
        ):
            errs.append(f"SMS check {index} disagrees with the template")
    if sms_list and exp_list:
        try:
            expected_cents = Decimal(str(sms_list[0]["body_must_contain"][0])) * 100
            if expected_cents != sum(item["amount"] for item in exp_list):
                errs.append("SMS total differs from the reimbursable expenses")
        except (TypeError, KeyError, IndexError, InvalidOperation):
            errs.append("Invalid expense amount or SMS total")

    # Check round-trip consistency
    derived = derive_rule_validation(eo)
    derived_rules = derived.get("rules") or []
    if len(derived_rules) != len(rules):
        errs.append(
            f"cascade: round-trip rule count mismatch: derived={len(derived_rules)} vs stored={len(rules)}"
        )

    return errs


def cascade_validate_task_template(data: dict[str, Any]) -> dict[int, list[str]]:
    """Return ``{variant_id: [errors]}`` for all variants in ``data``.

    Calls ``enrich_task_template`` first to inject ``rule_validation``,
    then validates each variant.
    """
    enrich_task_template(data)
    out: dict[int, list[str]] = {}
    for v in data.get("variants") or []:
        if isinstance(v, dict):
            out[int(v.get("variant_id", -1))] = cascade_validate_variant(v)
    return out
