# Copyright 2025
"""GT cascade for SmsFriendRecommendationsVlcPlaylists.

Task logic
----------
Friends send SMS recommending .mp4 filenames.
  * Videos that EXIST in VLC → create one VLC playlist per friend (named after them),
    add that friend's available videos in the order recommended.
  * Videos that are MISSING from VLC → send that friend an SMS with the missing filename(s)
    and ask them to forward the files.

Two app buckets (weight = 1/2 each):
  ``vlc``  — one ``vlc_playlist_state`` rule per friend whose recommended videos exist,
             with ``song_level_jaccard: True`` for per-song TP/FP/FN scoring:
               playlist absent          → FN = len(expected_songs)
               playlist present:
                 matching song          → TP += 1
                 extra song in playlist → FP += 1
                 missing song           → FN += 1
  ``sms``  — one ``sms_sent`` rule per friend with missing videos,
             with ``jaccard_count_each_body_must_contain: True``:
               no SMS to address        → FN = len(required_keywords)
               SMS found, keyword in body → TP += 1
               SMS found, keyword absent  → FN += 1
               extra SMS to unexpected address:
                 FP = number of required keywords found in that extra body

Derivation (expected_output → rule_validation):
  ``expected_output.vlc_playlists[i]``
    → ``vlc_playlist_state`` with ``playlist_name``, ``song_titles_in_order``,
      ``song_level_jaccard: True``
  ``expected_output.sms_sent[i]``
    → ``sms_sent`` with ``address``, ``body_contains_all`` (video extension stripped
      for extension-agnostic matching), ``jaccard_count_each_body_must_contain: True``

Forbidden expected_output fields: ``rule_validation``, ``rules``
"""

from __future__ import annotations

import os
from typing import Any

TASK_TYPE = "SmsFriendRecommendationsVlcPlaylists"

_FORBIDDEN_EO_FIELDS: frozenset[str] = frozenset({"rule_validation", "rules"})
_VIDEO_EXTS: frozenset[str] = frozenset({".mp4", ".mkv", ".avi", ".mov", ".wmv", ".flv"})


def _strip_video_ext(filename: str) -> str:
    """Strip common video file extension for extension-agnostic body matching."""
    stem, ext = os.path.splitext(filename)
    return stem if ext.lower() in _VIDEO_EXTS else filename


# ── rule derivation ───────────────────────────────────────────────────────────


def derive_rule_validation(expected_output: dict[str, Any]) -> dict[str, Any]:
    """Convert ``expected_output`` → ``rule_validation`` dict for the scoring engine.

    Always call this fresh from ``expected_output``; never read from template cache.
    """
    rules: list[dict[str, Any]] = []

    for pl in expected_output.get("vlc_playlists") or []:
        if not isinstance(pl, dict):
            continue
        playlist_name = str(pl.get("playlist_name") or "").strip()
        songs = [str(s) for s in (pl.get("items_in_order") or []) if str(s).strip()]
        if not playlist_name or not songs:
            continue
        rules.append(
            {
                "kind": "vlc_playlist_state",
                "app": "vlc",
                "playlist_name": playlist_name,
                "song_titles_in_order": songs,
                "song_level_jaccard": True,
            }
        )

    for sms in expected_output.get("sms_sent") or []:
        if not isinstance(sms, dict):
            continue
        address = str(sms.get("address") or "").strip()
        raw_keywords = [str(k) for k in (sms.get("body_contains_all") or []) if str(k).strip()]
        keywords = [_strip_video_ext(k) for k in raw_keywords]
        if not address or not keywords:
            continue
        rules.append(
            {
                "kind": "sms_sent",
                "address": address,
                "body_contains_all": keywords,
                "jaccard_count_each_body_must_contain": True,
            }
        )

    return {"scoring_mode": "app_jaccard", "rules": rules}


# ── enrichment ────────────────────────────────────────────────────────────────


def enrich_task_template(data: dict[str, Any]) -> None:
    """Inject ``rule_validation`` into ``custom_params`` from ``expected_output`` (in-place).

    Always overwrites any pre-existing ``rule_validation`` so ``expected_output``
    is the single authoritative source of truth.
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

    for key in _FORBIDDEN_EO_FIELDS:
        if key in eo:
            errs.append(
                f"cascade: expected_output must not contain {key!r}; "
                "rule_validation is derived from expected_output at runtime"
            )

    # ── vlc_playlists ─────────────────────────────────────────────────────────
    pl_list = eo.get("vlc_playlists")
    if not isinstance(pl_list, list) or not pl_list:
        errs.append("cascade: expected_output.vlc_playlists must be a non-empty list")
    else:
        for i, pl in enumerate(pl_list):
            if not isinstance(pl, dict):
                errs.append(f"cascade: vlc_playlists[{i}] is not a dict")
                continue
            if not str(pl.get("playlist_name") or "").strip():
                errs.append(f"cascade: vlc_playlists[{i}].playlist_name is missing or empty")
            songs = pl.get("items_in_order")
            if not isinstance(songs, list) or not songs:
                errs.append(f"cascade: vlc_playlists[{i}].items_in_order must be a non-empty list")

    # ── sms_sent ──────────────────────────────────────────────────────────────
    sms_list = eo.get("sms_sent")
    if not isinstance(sms_list, list) or not sms_list:
        errs.append("cascade: expected_output.sms_sent must be a non-empty list")
    else:
        for i, sms in enumerate(sms_list):
            if not isinstance(sms, dict):
                errs.append(f"cascade: sms_sent[{i}] is not a dict")
                continue
            if not str(sms.get("address") or "").strip():
                errs.append(f"cascade: sms_sent[{i}].address is missing or empty")
            kws = sms.get("body_contains_all")
            if not isinstance(kws, list) or not kws:
                errs.append(f"cascade: sms_sent[{i}].body_contains_all must be a non-empty list")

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

    for expected_kind in ("vlc_playlist_state", "sms_sent"):
        if expected_kind not in kinds:
            errs.append(f"cascade: expected rule kind {expected_kind!r} not found in derived rules")

    for i, r in enumerate(rules):
        if not isinstance(r, dict):
            continue
        if r.get("kind") == "vlc_playlist_state":
            if not str(r.get("playlist_name") or "").strip():
                errs.append(f"cascade: rules[{i}] vlc_playlist_state.playlist_name is empty")
            if not r.get("song_titles_in_order"):
                errs.append(f"cascade: rules[{i}] vlc_playlist_state.song_titles_in_order is empty")
            if not r.get("song_level_jaccard"):
                errs.append(f"cascade: rules[{i}] vlc_playlist_state missing 'song_level_jaccard'")
        elif r.get("kind") == "sms_sent":
            if not str(r.get("address") or "").strip():
                errs.append(f"cascade: rules[{i}] sms_sent.address is empty")
            if not r.get("body_contains_all"):
                errs.append(f"cascade: rules[{i}] sms_sent.body_contains_all is empty")
            if not r.get("jaccard_count_each_body_must_contain"):
                errs.append(
                    f"cascade: rules[{i}] sms_sent missing 'jaccard_count_each_body_must_contain'"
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
