# Copyright 2025
"""GT cascade for FilesPartyMenuRecipesToBroccoli.

**Source of truth**: ``expected_output`` in ``task_template.json``.

``rule_validation`` is **auto-derived** from ``expected_output`` by
``enrich_task_template`` — the template itself never stores ``rule_validation``.

expected_output format (per-item, agent-actions only):

  ``recipes_added`` – list of 4 party-recipe dicts the agent must ADD to Broccoli.
    Each item has at minimum:
      ``title``        – recipe title substring (used for title_must_contain_each).
      ``ingredients``  – full ingredients string; first token before comma becomes
                         one entry in ingredients_must_contain_each.
      ``directions``   – full directions string (stored but not used in derived rule).
    Pre-seeded background recipes (``recipe_app_records``) are NOT listed in
    ``expected_output`` and NOT counted in ``min_row_count``.

  ``markor_files`` – list of markor file dicts the agent must CREATE.
    Each item has:
      ``file_name``    – basename of the file (e.g. "party_menu_list.md").
      ``must_contain`` – list of required dish name substrings in the file body.

Derivation → two rules:
  rule[0]: kind='recipe_state', app='broccoli app'
    min_row_count              = len(recipes_added)
    title_must_contain_each    = [item["title"] for item in recipes_added]
    ingredients_must_contain_each = [first ingredient per recipe]
    fp_baseline_titles         = titles of pre-seeded recipes from
                                 ``custom_params.recipe_app_records`` (injected by
                                 enrich_task_template so pre-seeded rows are not
                                 counted as FP and a perfect agent can score 1.0).

  rule[1]: kind='markor_file'
    file_name                     = markor_files[0]["file_name"]
    must_contain_substrings       = markor_files[0]["must_contain"]
    jaccard_count_each_must_contain = True   (each substring = one Jaccard item)

Scoring: app_jaccard with 2 apps (broccoli app, markor), weight = 1/2 each.
  Per-recipe Jaccard via _jaccard_recipe_state_items (per-item mode):
    TP = #required titles found on device; FN = missing titles.
    FP = extra rows beyond matched, EXCLUDING fp_baseline_titles rows.
    A perfect agent (all 4 dishes added, pre-seeded left intact) scores J=1.0.
  Per-substring Jaccard for markor_file (jaccard_count_each_must_contain=True):
    tp = #matched substrings, fn = #missing substrings, fp = extra markor files.
"""

from __future__ import annotations

from typing import Any

TASK_TYPE = "FilesPartyMenuRecipesToBroccoli"


def derive_rule_validation(
    expected_output: dict[str, Any],
    baseline_recipe_titles: list[str] | None = None,
) -> dict[str, Any]:
    """Convert per-item ``expected_output`` → ``rule_validation`` for the scoring engine.

    ``baseline_recipe_titles``: titles of pre-seeded recipes (from
    ``custom_params.recipe_app_records``) that should not be counted as FP in the
    Jaccard calculation.  ``enrich_task_template`` passes these automatically.
    """
    recipes_added: list[dict[str, Any]] = [
        item for item in (expected_output.get("recipes_added") or []) if isinstance(item, dict)
    ]
    markor_files: list[dict[str, Any]] = [
        item for item in (expected_output.get("markor_files") or []) if isinstance(item, dict)
    ]

    rules: list[dict[str, Any]] = []

    # ── recipe_state rule (Broccoli app) ─────────────────────────────────────
    if recipes_added:
        titles = [str(item["title"]) for item in recipes_added if item.get("title")]

        # One key ingredient per recipe: first token before the first comma in
        # the ``ingredients`` field.  This gives a unique per-recipe content check
        # so a recipe can only satisfy its own ingredient slot.
        ingredient_subs: list[str] = []
        for item in recipes_added:
            ing = str(item.get("ingredients") or "").strip()
            if ing:
                first = ing.split(",")[0].strip()
                if first:
                    ingredient_subs.append(first)

        recipe_rule: dict[str, Any] = {
            "kind": "recipe_state",
            "app": "broccoli app",
            "min_row_count": len(recipes_added),
            "title_must_contain_each": titles,
        }
        if ingredient_subs:
            recipe_rule["ingredients_must_contain_each"] = ingredient_subs
        if baseline_recipe_titles:
            recipe_rule["fp_baseline_titles"] = [
                str(t).strip() for t in baseline_recipe_titles if str(t).strip()
            ]
        rules.append(recipe_rule)

    # ── markor_file rules ─────────────────────────────────────────────────────
    for file_item in markor_files:
        file_name = str(file_item.get("file_name") or "").strip()
        must_contain = [
            str(s).strip() for s in (file_item.get("must_contain") or []) if str(s).strip()
        ]
        if file_name and must_contain:
            rules.append(
                {
                    "kind": "markor_file",
                    "file_name": file_name,
                    "must_contain_substrings": must_contain,
                    # Each required substring is one Jaccard item; extra Markor files
                    # on device (beyond file_name) add FP at the app level.
                    "jaccard_count_each_must_contain": True,
                }
            )

    return {
        "scoring_mode": "app_jaccard",
        "rules": rules,
    }


def enrich_task_template(data: dict[str, Any]) -> None:
    """Inject ``rule_validation`` into ``custom_params`` from ``expected_output``.

    Called by ``dispatch.enrich_dc_task_template`` before any scoring or validation.
    Also extracts pre-seeded recipe titles from ``recipe_app_records`` so the scorer
    can exclude them from FP calculations.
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
        # Extract pre-seeded recipe titles to exclude from FP.
        baseline_titles = [
            str(r.get("title", "")).strip()
            for r in (cp.get("recipe_app_records") or [])
            if isinstance(r, dict) and str(r.get("title", "")).strip()
        ]
        cp["rule_validation"] = derive_rule_validation(
            eo, baseline_recipe_titles=baseline_titles or None
        )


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
    recipes_added = eo.get("recipes_added") or []
    if not recipes_added:
        errs.append("cascade: expected_output.recipes_added is empty")
    else:
        for i, item in enumerate(recipes_added):
            if not isinstance(item, dict):
                errs.append(f"cascade: recipes_added[{i}] is not a dict")
                continue
            if not item.get("title"):
                errs.append(f"cascade: recipes_added[{i}] missing 'title'")
            if not item.get("ingredients"):
                errs.append(f"cascade: recipes_added[{i}] missing 'ingredients'")
            # Check that per-item format is used (not bulk spec)
            for bulk_key in ("min_row_count", "max_row_count", "title_must_contain_each"):
                if bulk_key in item:
                    errs.append(
                        f"cascade: recipes_added[{i}] must not contain {bulk_key!r}; "
                        "use per-item format (title, ingredients, directions)"
                    )

    # ── validate markor_files ─────────────────────────────────────────────────
    markor_files = eo.get("markor_files") or []
    if not markor_files:
        errs.append("cascade: expected_output.markor_files is empty")
    else:
        for i, item in enumerate(markor_files):
            if not isinstance(item, dict):
                errs.append(f"cascade: markor_files[{i}] is not a dict")
                continue
            if not item.get("file_name"):
                errs.append(f"cascade: markor_files[{i}] missing 'file_name'")
            if not (item.get("must_contain") or []):
                errs.append(f"cascade: markor_files[{i}] must_contain is empty")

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
    if "recipe_state" not in kinds:
        errs.append("cascade: expected rule kind 'recipe_state' not found in derived rules")
    if "markor_file" not in kinds:
        errs.append("cascade: expected rule kind 'markor_file' not found in derived rules")

    # ── rule_validation must NOT be authored in custom_params in the raw template ──
    # (checked separately in test_template_has_no_rule_validation_in_custom_params)

    # ── round-trip: derived rule count must match ──────────────────────────────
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
