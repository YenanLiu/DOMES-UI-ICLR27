# Copyright 2025
"""GT cascade for SmsPotluckRecipeBroccoliCalendar.

**Source of truth**: ``expected_output`` in ``task_template.json``.

``rule_validation`` is **auto-derived** from ``expected_output`` by
``enrich_task_template`` — the template itself never stores ``rule_validation``
in ``custom_params``.

Derivation mapping (expected_output → rule_validation):

  ``expected_output.recipes_added`` — list of recipe dicts the agent must ADD
    to Broccoli, each with ``title``, ``ingredients``, ``directions``.
    Cascade derives:
      • ``min_row_count`` = ``max_row_count`` = pre_existing + len(recipes_added)
        (pre_existing counted from ``custom_params.recipe_app_records`` if present)
      • ``title_must_contain_each`` = [item["title"] for item in recipes_added]
      • ``ingredients_must_contain_each`` = up to 4 key ingredient names extracted
        from the ingredients field (quantity/unit suffixes stripped)

  ``expected_output.calendar_events.events_required`` — list of per-event specs.
    Each spec MUST contain all three field groups:
      • ``title_must_contain_all`` — list of substrings the event title must include
      • ``start_ts_exact``         — Unix-second timestamp (must be non-zero)
      • ``description_contains_all`` — list of key highlights from SMS / office file
    An event is counted as correct ONLY when ALL three groups match
    (one spec = one indivisible TP/FN; no partial credit within a spec).
    Cascade derives a single ``calendar_state`` rule with those specs.
    Extra calendar events on the device count as FP (per-event Jaccard).
    Pre-seeded noise events are excluded via ``jaccard_fp_baseline`` in the
    live scenario runner; in unit tests pass ``cal_baseline`` to replicate.

  ``expected_output.sms_sent`` — list of SMS dicts with ``to`` and
    ``body_must_contain``.  Cascade derives one ``sms_sent`` rule per entry.
    ``ignore_symbols_in_body_match=True`` so punctuation differences are ignored.

Three app buckets (weight = 1/3 each):
  ``broccoli app`` — recipe_state (count-mode Jaccard; max_row_count enforces
                     no extra recipes).
  ``calendar``     — calendar_state (per-event Jaccard; extra events are FP).
  ``sms``          — sms_sent (binary-per-address Jaccard; extra SMS → FP).

Expected scores by scenario (n_apps=3):
  gt_all                → task=1.0  / app_binary=1.0 / app_jaccard=1.0
  empty                 → task=0.0  / app_binary=0.0 / app_jaccard=0.0
  recipe_extra_1        → task=0.0  / app_binary=2/3 / app_jaccard=5/6
    (2 recipes, max=1 → J_recipe=1/2)
  recipe_extra_2        → task=0.0  / app_binary=2/3 / app_jaccard=7/9
    (3 recipes → J_recipe=1/3)
  recipe_missing        → task=0.0  / app_binary=2/3 / app_jaccard=2/3
    (0 recipes → J_recipe=0)
  calendar_extra_1      → task=1.0  / app_binary=1.0 / app_jaccard=5/6
    (GT event + 1 extra → J_cal=1/2)
  calendar_extra_2      → task=1.0  / app_binary=1.0 / app_jaccard=7/9
    (GT event + 2 extra → J_cal=1/3)
  calendar_missing      → task=0.0  / app_binary=2/3 / app_jaccard=2/3
    (no Potluck event → J_cal=0)
  sms_extra_1           → task=1.0  / app_binary=1.0 / app_jaccard=5/6
    (correct + 1 extra addr → J_sms=1/2)
  sms_missing           → task=0.0  / app_binary=2/3 / app_jaccard=2/3
    (no SMS → J_sms=0)
"""

from __future__ import annotations

import re
from typing import Any

TASK_TYPE = "SmsPotluckRecipeBroccoliCalendar"

_QUANTITY_UNITS = frozenset(
    (
        "g",
        "kg",
        "ml",
        "l",
        "lb",
        "lbs",
        "oz",
        "tbsp",
        "tsp",
        "cup",
        "cups",
        "tbs",
    )
)


def _extract_ingredient_names(ingredients_str: str, max_count: int = 4) -> list[str]:
    """Extract ingredient names (without quantity/unit suffixes).

    Example: "red lentil 200g, walnut 80g, oats 60g, onion, herbs, salt"
          → ["red lentil", "walnut", "oats", "onion"]  (max_count=4)
    """
    result: list[str] = []
    for part in ingredients_str.split(","):
        tokens = part.strip().split()
        # Drop trailing quantity/unit tokens (numbers or known unit words)
        while tokens and (re.match(r"^\d", tokens[-1]) or tokens[-1].lower() in _QUANTITY_UNITS):
            tokens.pop()
        name = " ".join(tokens).strip()
        if name:
            result.append(name)
        if len(result) >= max_count:
            break
    return result


def derive_rule_validation(
    expected_output: dict[str, Any],
    *,
    custom_params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Convert ``expected_output`` → ``rule_validation`` for the scoring engine.

    Args:
        expected_output: the variant's ``expected_output`` dict.
        custom_params:   optional ``init_data.custom_params`` for counting
                         pre-seeded recipe_app_records (adds to min/max_row_count).
    """
    rules: list[dict[str, Any]] = []

    # ── recipe_state rule (Broccoli app) ─────────────────────────────────────
    recipes_added = [
        item for item in (expected_output.get("recipes_added") or []) if isinstance(item, dict)
    ]
    if recipes_added:
        pre_existing = len((custom_params or {}).get("recipe_app_records") or [])
        n = pre_existing + len(recipes_added)

        titles = [str(item["title"]) for item in recipes_added if item.get("title")]

        # Collect up to 4 key ingredient names across all added recipes.
        all_key_ingrs: list[str] = []
        seen: set[str] = set()
        per_recipe_max = max(1, 4 // len(recipes_added))
        for item in recipes_added:
            for ing in _extract_ingredient_names(
                str(item.get("ingredients") or ""), max_count=per_recipe_max + 1
            ):
                if ing not in seen:
                    seen.add(ing)
                    all_key_ingrs.append(ing)
        key_ingrs = all_key_ingrs[:4]

        recipe_rule: dict[str, Any] = {
            "kind": "recipe_state",
            "app": "broccoli app",
            "min_row_count": n,
            "max_row_count": n,
            "title_must_contain_each": titles,
        }
        if key_ingrs:
            recipe_rule["ingredients_must_contain_each"] = key_ingrs
        # Optional: verify cooking instructions via recipe_text_must_contain_each.
        # Derived from direction_keywords if provided in the expected_output item.
        dir_kws: list[str] = []
        for item in recipes_added:
            for kw in item.get("direction_keywords") or []:
                kw_s = str(kw).strip()
                if kw_s and kw_s not in dir_kws:
                    dir_kws.append(kw_s)
        if dir_kws:
            recipe_rule["recipe_text_must_contain_each"] = dir_kws
        rules.append(recipe_rule)

    # ── calendar_state rule ───────────────────────────────────────────────────
    cal = expected_output.get("calendar_events") or {}
    cal_specs_raw = [s for s in (cal.get("events_required") or []) if isinstance(s, dict)]
    if cal_specs_raw:
        specs: list[dict[str, Any]] = []
        for s in cal_specs_raw:
            spec: dict[str, Any] = {}
            if s.get("title_must_contain_all"):
                spec["title_must_contain_all"] = list(s["title_must_contain_all"])
            if s.get("title_contains"):
                spec["title_contains"] = str(s["title_contains"])
            # description_contains_all: required substrings in the event's description/notes
            dca = [
                str(x).strip() for x in (s.get("description_contains_all") or []) if str(x).strip()
            ]
            if dca:
                spec["description_contains_all"] = dca
            ts = s.get("start_ts_exact")
            if ts is not None and int(ts) != 0:
                spec["start_ts_exact"] = int(ts)
            specs.append(spec)
        rules.append(
            {
                "kind": "calendar_state",
                "events_required": specs,
            }
        )

    # ── sms_sent rules ────────────────────────────────────────────────────────
    for sms_item in expected_output.get("sms_sent") or []:
        if not isinstance(sms_item, dict):
            continue
        sms_rule: dict[str, Any] = {
            "kind": "sms_sent",
            "address": str(sms_item.get("to") or ""),
            "body_contains_all": list(sms_item.get("body_must_contain") or []),
            "ignore_symbols_in_body_match": True,
        }
        rules.append(sms_rule)

    return {
        "scoring_mode": "app_jaccard",
        "rules": rules,
    }


def enrich_task_template(data: dict[str, Any]) -> None:
    """Inject ``rule_validation`` into ``custom_params`` from ``expected_output``.

    Called by ``dispatch.enrich_dc_task_template`` before any scoring or validation.
    The template must NOT store ``rule_validation`` in ``custom_params`` directly;
    this function derives and injects it at load time.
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
    """Validate a single variant dict; return list of error strings (empty = ok).

    Assumes ``enrich_task_template`` has already been called so that
    ``custom_params.rule_validation`` exists.
    """
    errs: list[str] = []

    eo = variant.get("expected_output")
    if not isinstance(eo, dict):
        return ["cascade: missing expected_output"]

    # ── validate recipes_added ────────────────────────────────────────────────
    recipes_added = eo.get("recipes_added")
    if not isinstance(recipes_added, list) or not recipes_added:
        errs.append("cascade: expected_output.recipes_added must be a non-empty list")
    else:
        _ALLOWED_RECIPE_KEYS = {"title", "ingredients", "directions", "direction_keywords"}
        _BULK_KEYS = {"min_row_count", "max_row_count", "title_must_contain_each"}
        for i, item in enumerate(recipes_added):
            if not isinstance(item, dict):
                errs.append(f"cascade: recipes_added[{i}] is not a dict")
                continue
            if not str(item.get("title") or "").strip():
                errs.append(f"cascade: recipes_added[{i}].title is missing or empty")
            if not str(item.get("ingredients") or "").strip():
                errs.append(f"cascade: recipes_added[{i}].ingredients is missing or empty")
            extra_keys = set(item.keys()) - _ALLOWED_RECIPE_KEYS
            if extra_keys:
                errs.append(
                    f"cascade: recipes_added[{i}] has unexpected keys: {sorted(extra_keys)!r}"
                )
            for bk in _BULK_KEYS:
                if bk in item:
                    errs.append(
                        f"cascade: recipes_added[{i}] must not use bulk key {bk!r}; "
                        "use per-item format (title, ingredients, directions)"
                    )

    # ── validate calendar_events ──────────────────────────────────────────────
    # Each event spec must contain ALL THREE field groups so that an event is
    # only counted as correct when title, timestamp, AND description all match
    # (one spec = one indivisible TP/FN unit, no partial credit within a spec).
    cal = eo.get("calendar_events")
    if not isinstance(cal, dict):
        errs.append("cascade: expected_output.calendar_events must be a dict")
    else:
        specs = cal.get("events_required")
        if not isinstance(specs, list) or not specs:
            errs.append(
                "cascade: expected_output.calendar_events.events_required must be a non-empty list"
            )
        else:
            for i, spec in enumerate(specs):
                if not isinstance(spec, dict):
                    errs.append(f"cascade: calendar_events.events_required[{i}] not a dict")
                    continue
                # 1. Title constraint (title_must_contain_all preferred, title_contains allowed)
                has_title = bool(spec.get("title_must_contain_all") or spec.get("title_contains"))
                if not has_title:
                    errs.append(
                        f"cascade: calendar_events.events_required[{i}] "
                        "has no title constraint (add title_must_contain_all or title_contains)"
                    )
                # 2. Timestamp constraint — required so event time is validated.
                ts = spec.get("start_ts_exact")
                if ts is None or int(ts) == 0:
                    errs.append(
                        f"cascade: calendar_events.events_required[{i}] "
                        "missing start_ts_exact — all events must have an exact timestamp"
                    )
                # 3. Description constraint — required so SMS / file highlights are validated.
                dca = spec.get("description_contains_all")
                if not isinstance(dca, list) or not dca:
                    errs.append(
                        f"cascade: calendar_events.events_required[{i}] "
                        "missing description_contains_all — add key SMS/file highlights "
                        "so the event notes are part of the correctness check"
                    )

    # ── validate sms_sent ─────────────────────────────────────────────────────
    sms_list = eo.get("sms_sent")
    if not isinstance(sms_list, list) or not sms_list:
        errs.append("cascade: expected_output.sms_sent must be a non-empty list")
    else:
        _ALLOWED_SMS_KEYS = {"to", "body_must_contain"}
        for i, sms_item in enumerate(sms_list):
            if not isinstance(sms_item, dict):
                errs.append(f"cascade: sms_sent[{i}] is not a dict")
                continue
            extra_keys = set(sms_item.keys()) - _ALLOWED_SMS_KEYS
            if extra_keys:
                errs.append(f"cascade: sms_sent[{i}] has unexpected keys: {sorted(extra_keys)!r}")
            if not str(sms_item.get("to") or "").strip():
                errs.append(f"cascade: sms_sent[{i}].to is missing or empty")
            body = sms_item.get("body_must_contain")
            if not isinstance(body, list) or not body:
                errs.append(f"cascade: sms_sent[{i}].body_must_contain must be a non-empty list")

    # ── check for forbidden fields in expected_output ─────────────────────────
    for forbidden in ("rule_validation", "download_files", "recipes_added_bulk"):
        if forbidden in eo:
            errs.append(f"cascade: expected_output must not contain legacy field {forbidden!r}")

    # ── verify rule_validation was injected ──────────────────────────────────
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
    for expected_kind in ("recipe_state", "calendar_state", "sms_sent"):
        if expected_kind not in kinds:
            errs.append(f"cascade: expected rule kind {expected_kind!r} not found in derived rules")

    # recipe_state must have min and max row count + title check
    for r in rules:
        if isinstance(r, dict) and r.get("kind") == "recipe_state":
            if not r.get("min_row_count"):
                errs.append("cascade: recipe_state rule missing min_row_count")
            if not r.get("max_row_count"):
                errs.append("cascade: recipe_state rule missing max_row_count")
            if not r.get("title_must_contain_each"):
                errs.append("cascade: recipe_state rule missing title_must_contain_each")

    # sms_sent rules must have ignore_symbols_in_body_match
    for r in rules:
        if isinstance(r, dict) and r.get("kind") == "sms_sent":
            if not r.get("ignore_symbols_in_body_match"):
                errs.append(
                    f"cascade: sms_sent {r.get('address')!r} missing ignore_symbols_in_body_match"
                )

    # calendar_state must have events_required
    for r in rules:
        if isinstance(r, dict) and r.get("kind") == "calendar_state":
            if not r.get("events_required"):
                errs.append("cascade: calendar_state rule missing events_required")

    # Round-trip: derived rule count must match stored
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
