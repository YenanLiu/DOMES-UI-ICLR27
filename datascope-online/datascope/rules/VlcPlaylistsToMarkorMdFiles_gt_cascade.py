# Copyright 2025
"""GT cascade for VlcPlaylistsToMarkorMdFiles.

**Source of truth**: ``expected_output`` in ``task_template.json``.

``rule_validation`` is **auto-derived** from ``expected_output`` by
``enrich_task_template`` — the template itself must **never** store
``rule_validation`` in ``init_data.custom_params``.

Derivation mapping (expected_output → rule_validation):

  ``expected_output.vlc_playlists`` — list of playlists the agent must create,
    each with ``playlist_name`` and ``items_in_order``.
    Cascade derives one ``vlc_playlist_state`` rule per entry with
    ``song_titles_in_order`` copied from ``items_in_order``.

  ``expected_output.sms_sent`` — list of SMS the agent must send, each with
    ``to`` and ``body_must_contain``.  Cascade derives one ``sms_sent`` rule
    per entry with ``body_contains_all`` copied from ``body_must_contain``.

Two app buckets: ``vlc`` (from ``vlc_playlist_state``) + ``sms``
(from ``sms_sent``).  Equal weights under ``app_jaccard``.
"""

from __future__ import annotations

import json
from typing import Any

TASK_TYPE = "VlcPlaylistsToMarkorMdFiles"


def derive_rule_validation(expected_output: dict[str, Any]) -> dict[str, Any]:
    """Convert ``expected_output`` → ``rule_validation`` for the scoring engine."""
    rules: list[dict[str, Any]] = []

    for pl in expected_output.get("vlc_playlists") or []:
        if not isinstance(pl, dict):
            continue
        name = str(pl.get("playlist_name") or "").strip()
        if not name:
            continue
        items = [str(x).strip() for x in (pl.get("items_in_order") or []) if str(x).strip()]
        rules.append(
            {
                "kind": "vlc_playlist_state",
                "playlist_name": name,
                "song_titles_in_order": items,
            }
        )

    for sms in expected_output.get("sms_sent") or []:
        if not isinstance(sms, dict):
            continue
        addr = str(sms.get("to") or "").strip()
        if not addr:
            continue
        body = [str(x).strip() for x in (sms.get("body_must_contain") or []) if str(x).strip()]
        rules.append(
            {
                "kind": "sms_sent",
                "address": addr,
                "body_contains_all": body,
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
        init = v.setdefault("init_data", {})
        cp = init.setdefault("custom_params", {})
        cp["rule_validation"] = derive_rule_validation(eo)


def _norm(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2)


def cascade_validate_variant(variant: dict[str, Any]) -> list[str]:
    """Validate one variant (call after ``enrich_task_template``)."""
    errs: list[str] = []

    eo = variant.get("expected_output")
    if not isinstance(eo, dict):
        return ["cascade: missing expected_output"]

    pls = eo.get("vlc_playlists") or []
    if not isinstance(pls, list) or not pls:
        errs.append("cascade: expected_output.vlc_playlists must be a non-empty list")
    else:
        for i, pl in enumerate(pls):
            if not isinstance(pl, dict):
                errs.append(f"cascade: vlc_playlists[{i}] is not a dict")
                continue
            if not str(pl.get("playlist_name") or "").strip():
                errs.append(f"cascade: vlc_playlists[{i}].playlist_name missing")
            items = pl.get("items_in_order")
            if not isinstance(items, list) or not items:
                errs.append(f"cascade: vlc_playlists[{i}].items_in_order must be a non-empty list")

    sms_list = eo.get("sms_sent") or []
    if not isinstance(sms_list, list) or not sms_list:
        errs.append("cascade: expected_output.sms_sent must be a non-empty list")
    else:
        for i, sms in enumerate(sms_list):
            if not isinstance(sms, dict):
                errs.append(f"cascade: sms_sent[{i}] is not a dict")
                continue
            if not str(sms.get("to") or "").strip():
                errs.append(f"cascade: sms_sent[{i}].to missing")
            body = sms.get("body_must_contain")
            if not isinstance(body, list) or not body:
                errs.append(f"cascade: sms_sent[{i}].body_must_contain must be a non-empty list")

    if errs:
        return errs

    init = variant.get("init_data") or {}
    cp = init.get("custom_params")
    if not isinstance(cp, dict):
        return errs + ["cascade: missing init_data.custom_params"]

    if "rule_validation" in eo:
        errs.append("cascade: expected_output must not contain legacy field 'rule_validation'")

    rv = cp.get("rule_validation")
    if not isinstance(rv, dict) or not rv.get("rules"):
        errs.append("cascade: rule_validation not injected (was enrich_task_template called?)")
        return errs

    synthetic = derive_rule_validation(eo)
    if _norm(rv) != _norm(synthetic):
        errs.append("cascade: rule_validation JSON != derive_rule_validation(expected_output)")

    return errs


def cascade_validate_task_template(data: dict[str, Any]) -> dict[int, list[str]]:
    """Return ``{variant_id: [errors]}`` for all variants."""
    if str(data.get("task_type", "")) != TASK_TYPE:
        return {-1: [f"task_type mismatch: expected {TASK_TYPE!r}"]}
    enrich_task_template(data)
    out: dict[int, list[str]] = {}
    for v in data.get("variants") or []:
        if isinstance(v, dict):
            out[int(v.get("variant_id", -1))] = cascade_validate_variant(v)
    return out
