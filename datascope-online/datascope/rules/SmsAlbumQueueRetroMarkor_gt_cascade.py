# Copyright 2025
"""GT cascade for SmsAlbumQueueRetroMarkor.

``expected_output`` format::

    {
        "retro_queue": {
            "queue_titles_in_order": [
                "Lost in the Echo",
                "Chasing Shadows",
                "Night Drive"
            ]
        },
        "markor_files": [
            {
                "file_name": "radio_show_notes.txt",
                "must_contain_substrings": [
                    "Lost in the Echo",
                    "Chasing Shadows",
                    "Night Drive"
                ]
            }
        ]
    }

``enrich_task_template`` derives ``rule_validation`` from ``expected_output``
and injects it at runtime.  ``rule_validation`` must NOT be stored in the
template ``custom_params``.

Two app buckets (weight = 1/2 each):
  ``retro music`` — one ``retro_queue_state`` rule with ``song_level_jaccard: true``
                    (app_jaccard: multiset TP/FP/FN per **queue title**, same
                    item count as Markor song-name items).  Task binary still
                    requires exact ordered queue match.
  ``markor``      — one ``markor_file`` rule per file, with
                    ``jaccard_count_each_must_contain: true`` (each song title
                    is one TP/FN item) and ``penalize_extra_lines: true``
                    (each extra non-empty line beyond the matched count = FP).

Jaccard behaviour:
  retro_queue (``song_level_jaccard``): multiset over titles (order ignored for J)
    e.g. n=3 all correct → TP=3, FP=0, FN=0  → J=1.0
    one extra title in queue → TP=3, FP=1, FN=0  → J=3/4
  markor (per-substring items):
    file missing       → TP=0, FP=0, FN=n  → J=0.0
    all n substrings + 0 extra lines → J=1.0
    all n substrings + k extra lines → TP=n, FP=k, FN=0 → J=n/(n+k)
    m of n found, 0 extra → TP=m, FP=0, FN=n-m → J=m/n
"""

from __future__ import annotations

from typing import Any

TASK_TYPE = "SmsAlbumQueueRetroMarkor"

_FORBIDDEN_EO_FIELDS: set[str] = {"rule_validation", "rules"}
_FORBIDDEN_MARKOR_FIELDS: set[str] = {"must_contain"}


# ── rule derivation ───────────────────────────────────────────────────────────


def derive_rule_validation(expected_output: dict[str, Any]) -> dict[str, Any]:
    """Build ``rule_validation`` from ``expected_output``.

    retro_queue  → retro_queue_state  (``song_level_jaccard`` + exact-order binary)
    markor_files → markor_file        (jaccard_count_each_must_contain +
                                       penalize_extra_lines)
    """
    rules: list[dict[str, Any]] = []

    retro_q = expected_output.get("retro_queue")
    if isinstance(retro_q, dict):
        titles = [str(t) for t in (retro_q.get("queue_titles_in_order") or []) if str(t).strip()]
        if titles:
            rules.append(
                {
                    "kind": "retro_queue_state",
                    "app": "retro music",
                    "queue_titles_in_order": titles,
                    # Per-title TP/FP/FN in app_jaccard (same n as Markor must_contain items).
                    "song_level_jaccard": True,
                }
            )

    for mf in expected_output.get("markor_files") or []:
        if not isinstance(mf, dict):
            continue
        file_name = str(mf.get("file_name") or "").strip()
        subs = [
            str(s)
            for s in (mf.get("must_contain_substrings") or mf.get("must_contain") or [])
            if str(s).strip()
        ]
        if not file_name or not subs:
            continue
        rules.append(
            {
                "kind": "markor_file",
                "app": "markor",
                "file_name": file_name,
                "must_contain_substrings": subs,
                "jaccard_count_each_must_contain": True,
                "penalize_extra_lines": True,
            }
        )

    return {"scoring_mode": "app_jaccard", "rules": rules}


# ── enrichment ────────────────────────────────────────────────────────────────


def enrich_task_template(data: dict[str, Any]) -> None:
    """Derive and inject ``rule_validation`` from ``expected_output``."""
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


def _validate_expected_output(variant: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    eo = variant.get("expected_output")
    if not isinstance(eo, dict) or not eo:
        return ["cascade: expected_output missing or empty"]

    for key in _FORBIDDEN_EO_FIELDS:
        if key in eo:
            errs.append(
                f"cascade: expected_output must not contain {key!r}; "
                "rule_validation is derived from expected_output at runtime"
            )

    # retro_queue
    rq = eo.get("retro_queue")
    if not isinstance(rq, dict):
        errs.append("cascade: expected_output.retro_queue must be a dict")
    else:
        titles = rq.get("queue_titles_in_order")
        if not isinstance(titles, list) or not titles:
            errs.append(
                "cascade: expected_output.retro_queue.queue_titles_in_order "
                "must be a non-empty list"
            )

    # markor_files
    mfiles = eo.get("markor_files")
    if not isinstance(mfiles, list) or not mfiles:
        errs.append("cascade: expected_output.markor_files must be a non-empty list")
    else:
        for i, mf in enumerate(mfiles):
            if not isinstance(mf, dict):
                errs.append(f"cascade: markor_files[{i}] is not a dict")
                continue
            if not str(mf.get("file_name") or "").strip():
                errs.append(f"cascade: markor_files[{i}].file_name is missing")
            for bad in _FORBIDDEN_MARKOR_FIELDS:
                if bad in mf:
                    errs.append(
                        f"cascade: markor_files[{i}] uses forbidden field {bad!r}; "
                        "use 'must_contain_substrings' instead"
                    )
            subs = mf.get("must_contain_substrings")
            if not isinstance(subs, list) or not subs:
                errs.append(
                    f"cascade: markor_files[{i}].must_contain_substrings must be a non-empty list"
                )

    return errs


def _validate_injected_rule_validation(variant: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    init = variant.get("init_data") or {}
    cp = init.get("custom_params") if isinstance(init, dict) else None
    if not isinstance(cp, dict):
        return ["cascade: missing init_data.custom_params"]

    rv = cp.get("rule_validation")
    if not isinstance(rv, dict):
        errs.append("cascade: rule_validation not found in custom_params after enrichment")
        return errs

    rules = rv.get("rules") or []
    if not rules:
        errs.append("cascade: rule_validation.rules is empty after enrichment")
        return errs

    kinds = [r.get("kind") for r in rules if isinstance(r, dict)]
    for expected_kind in ("retro_queue_state", "markor_file"):
        if expected_kind not in kinds:
            errs.append(f"cascade: expected rule kind {expected_kind!r} not found after enrichment")

    for i, r in enumerate(rules):
        if not isinstance(r, dict):
            continue
        if r.get("kind") == "retro_queue_state":
            if not (r.get("queue_titles_in_order") or []):
                errs.append(f"cascade: rules[{i}] retro_queue_state.queue_titles_in_order is empty")
            if not r.get("song_level_jaccard"):
                errs.append(
                    f"cascade: rules[{i}] retro_queue_state missing "
                    "'song_level_jaccard: true' (required for per-title app_jaccard)"
                )
        elif r.get("kind") == "markor_file":
            if not str(r.get("file_name") or "").strip():
                errs.append(f"cascade: rules[{i}] markor_file.file_name is empty")
            if not (r.get("must_contain_substrings") or []):
                errs.append(f"cascade: rules[{i}] markor_file.must_contain_substrings is empty")
            if not r.get("jaccard_count_each_must_contain"):
                errs.append(
                    f"cascade: rules[{i}] markor_file missing "
                    "'jaccard_count_each_must_contain: true'"
                )
            if not r.get("penalize_extra_lines"):
                errs.append(f"cascade: rules[{i}] markor_file missing 'penalize_extra_lines: true'")

    # Round-trip consistency
    eo = variant.get("expected_output")
    if isinstance(eo, dict) and not errs:
        derived = derive_rule_validation(eo)
        if len(derived.get("rules") or []) != len(rules):
            errs.append(
                f"cascade: round-trip rule count mismatch: "
                f"derived={len(derived.get('rules') or [])} vs stored={len(rules)}"
            )

    return errs


def cascade_validate_variant(variant: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    errs.extend(_validate_expected_output(variant))
    errs.extend(_validate_injected_rule_validation(variant))
    return errs


def cascade_validate_task_template(data: dict[str, Any]) -> dict[int, list[str]]:
    """Returns ``{variant_id: [errors]}`` for all variants."""
    if str(data.get("task_type", "")) != TASK_TYPE:
        return {-1: [f"task_type mismatch: expected {TASK_TYPE!r}"]}

    enrich_task_template(data)

    out: dict[int, list[str]] = {}
    for v in data.get("variants") or []:
        if isinstance(v, dict):
            vid = int(v.get("variant_id", -1))
            out[vid] = cascade_validate_variant(v)
    return out
