# Copyright 2025
"""GT cascade for RecipeNutFreePurgeLogMarkor.

**Source of truth**: ``expected_output`` in ``task_template.json``.

``rule_validation`` is **auto-derived** from ``expected_output`` by
``enrich_task_template`` — the template itself never stores ``rule_validation``
in ``custom_params``.

Derivation mapping (expected_output → rule_validation):
  ``expected_output.recipe_remaining`` — list of retained recipe dicts, each
    with ``title`` and ``ingredients``.  Cascade derives:
      • ``min_row_count`` = ``max_row_count`` = len(recipe_remaining)
      • ``all_ingredients_must_not_contain_each`` = ["peanut"]  (hard-coded
        because this task specifically purges peanut recipes)

  ``expected_output.markor_files[i]`` → one ``markor_file`` rule each.
    ``content`` (multi-line string showing the expected document) is split on
    newlines; each non-empty line becomes one entry in
    ``must_contain_substrings``.  ``jaccard_count_each_must_contain=True``
    enables per-line-item Jaccard (missing a line → FN).
    ``penalize_extra_lines=True`` penalises extra lines within the file as FP.
    Extra Markor files at the app level also add FP in aggregation.

  ``expected_output.sms_sent[i]`` → one ``sms_sent`` rule each.
    ``to`` → ``address``, ``body_must_contain`` → ``body_contains_all``.
    ``jaccard_count_each_body_must_contain=True`` so **each item in
    ``body_must_contain`` is an independent data point** (missing one item → FN,
    not the whole SMS rule failing).  ``ignore_symbols_in_body_match=True`` so
    punctuation differences (em-dash vs hyphen etc.) are ignored.

Three app buckets:
  ``broccoli app`` — recipe_state rule (exact retained count = 3, no peanut in
                     any ingredient after deletion).
  ``markor``       — one markor_file rule (nut-removed-recipes.txt, per-line
                     Jaccard with penalize_extra_lines).
  ``sms``          — one sms_sent rule (SMS to 妈妈 +8613920203030 with
                     notice excerpt + removed dish names, symbols ignored).

Jaccard granularity (n_apps=3, weight=1/3 each):
  broccoli app — count-mode recipe_state:
    content_ok=True always in Jaccard (all_ingredients_must_not_contain_each
    is not evaluated by _jaccard_recipe_state_items in count mode; only the
    binary evaluator checks it).
    tp=min(actual,3), fp=max(0,actual-3), fn=max(0,3-actual).
  markor — per-line-item: tp/fn per must_contain substring; fp per extra line.
  sms    — per-item: each entry in ``body_must_contain`` is one data point
           (jaccard_count_each_body_must_contain=True); fp per extra sent address.
"""

from __future__ import annotations

from typing import Any

from .dc_shared import lines_as_substrings

TASK_TYPE = "RecipeNutFreePurgeLogMarkor"


def derive_rule_validation(
    expected_output: dict[str, Any],
    *,
    custom_params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Convert ``expected_output`` → ``rule_validation`` for the scoring engine."""
    rules: list[dict[str, Any]] = []

    # recipe_state rule — derived from recipe_remaining list
    recipe_remaining = expected_output.get("recipe_remaining")
    if isinstance(recipe_remaining, list) and recipe_remaining:
        n = len(recipe_remaining)
        recipe_rule: dict[str, Any] = {
            "kind": "recipe_state",
            "app": "broccoli app",
            "min_row_count": n,
            "max_row_count": n,
            "all_ingredients_must_not_contain_each": ["peanut"],
        }
        rules.append(recipe_rule)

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

    # sms_sent rules — one per entry in sms_sent list
    for sms in expected_output.get("sms_sent") or []:
        if not isinstance(sms, dict):
            continue
        sms_rule: dict[str, Any] = {
            "kind": "sms_sent",
            "address": str(sms.get("to") or ""),
            "body_contains_all": list(sms.get("body_must_contain") or []),
            "jaccard_count_each_body_must_contain": True,
            "ignore_symbols_in_body_match": True,
        }
        rules.append(sms_rule)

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

    # Validate recipe_remaining — must be a non-empty list of dicts with title
    recipe_remaining = eo.get("recipe_remaining")
    if not isinstance(recipe_remaining, list) or not recipe_remaining:
        errs.append(
            "cascade: expected_output.recipe_remaining must be a non-empty list "
            "of recipe dicts (title, ingredients)"
        )
    else:
        for i, r in enumerate(recipe_remaining):
            if not isinstance(r, dict):
                errs.append(f"cascade: recipe_remaining[{i}] is not a dict")
                continue
            if not str(r.get("title") or "").strip():
                errs.append(f"cascade: recipe_remaining[{i}].title is missing or empty")
            allowed_keys = {"title", "ingredients"}
            extra_keys = set(r.keys()) - allowed_keys
            if extra_keys:
                errs.append(
                    f"cascade: recipe_remaining[{i}] has unexpected keys: {sorted(extra_keys)!r}"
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

    # Validate sms_sent
    sms_list = eo.get("sms_sent")
    if not isinstance(sms_list, list) or not sms_list:
        errs.append("cascade: expected_output.sms_sent must be a non-empty list")
    else:
        for i, sms in enumerate(sms_list):
            if not isinstance(sms, dict):
                errs.append(f"cascade: sms_sent[{i}] is not a dict")
                continue
            allowed_sms_keys = {"to", "body_must_contain"}
            extra_sms = set(sms.keys()) - allowed_sms_keys
            if extra_sms:
                errs.append(f"cascade: sms_sent[{i}] has unexpected keys: {sorted(extra_sms)!r}")
            if not str(sms.get("to") or "").strip():
                errs.append(f"cascade: sms_sent[{i}].to is missing or empty")
            body = sms.get("body_must_contain")
            if not isinstance(body, list) or not body:
                errs.append(f"cascade: sms_sent[{i}].body_must_contain must be a non-empty list")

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
    for expected_kind in ("recipe_state", "markor_file", "sms_sent"):
        if expected_kind not in kinds:
            errs.append(f"cascade: expected rule kind {expected_kind!r} not found in derived rules")

    # recipe_state must have min and max row count
    for r in rules:
        if isinstance(r, dict) and r.get("kind") == "recipe_state":
            if not r.get("min_row_count"):
                errs.append("cascade: recipe_state rule missing min_row_count")
            if not r.get("max_row_count"):
                errs.append("cascade: recipe_state rule missing max_row_count")
            if not r.get("all_ingredients_must_not_contain_each"):
                errs.append(
                    "cascade: recipe_state rule missing all_ingredients_must_not_contain_each"
                )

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

    # sms_sent rules must have jaccard_count_each_body_must_contain and ignore_symbols_in_body_match
    for r in rules:
        if isinstance(r, dict) and r.get("kind") == "sms_sent":
            if not r.get("jaccard_count_each_body_must_contain"):
                errs.append(
                    f"cascade: sms_sent {r.get('address')!r} missing "
                    "jaccard_count_each_body_must_contain (each body item must be "
                    "an independent data point)"
                )
            if not r.get("ignore_symbols_in_body_match"):
                errs.append(
                    f"cascade: sms_sent {r.get('address')!r} missing ignore_symbols_in_body_match"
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
