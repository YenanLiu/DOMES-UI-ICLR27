# Copyright 2025
"""GT cascade for SmsWorkoutPlaylistRetroMarkor.

``expected_output`` format::

    {
        "retro_playlists": [
            {
                "playlist_name": "HIT Training",
                "song_titles_in_order": ["Moments", "Forever Young", ...]
            }
        ],
        "markor_files": [
            {
                "file_name": "gym_session_log.md",
                "must_contain_substrings": ["HIT Training", "Retro"]
            }
        ],
        "sms_sent": [
            {
                "address": "+8615900112233",
                "body_contains_all": ["Moments", "Forever Young"]
            }
        ]
    }

``enrich_task_template`` derives ``rule_validation`` from ``expected_output``
and injects it at runtime.  ``rule_validation`` must NOT be stored in the
template.

Retro playlist rules carry ``song_level_jaccard: true`` so the Jaccard loop
awards per-song TP/FP/FN credit:
  TP = song present in the correct playlist
  FP = extra song in the playlist that is not in GT
  FN = GT song absent from the playlist

App buckets:
  "retro music" — retro_playlist_state  (song-level Jaccard via song_level_jaccard:true)
  "markor"      — markor_file            (per-item Jaccard via jaccard_count_each_must_contain:true)
  "sms"         — sms_sent              (per-item Jaccard via jaccard_count_each_must_contain:true)

SMS environment note:
  On a SIM-less emulator, sent SMS messages may appear as "failed" in the UI.
  This is an environment limitation — not an agent error.  The scoring engine
  already reads all outgoing SMS types (SENT/OUTBOX/FAILED/QUEUED, types 2/4/5/6)
  from mmssms.db, so agent-sent messages are scored regardless of UI status.
  A background daemon started by ``seed_sms_inbox`` also flips failed/outbox rows
  to SENT (type=2) within ~1 second, keeping the UI consistent for the agent.
"""

from __future__ import annotations

from typing import Any

TASK_TYPE = "SmsWorkoutPlaylistRetroMarkor"

_FORBIDDEN_EO_FIELDS: set[str] = {"rule_validation", "rules"}
_FORBIDDEN_MARKOR_FIELDS: set[str] = {"must_contain"}
_FORBIDDEN_SMS_FIELDS: set[str] = {"to", "body_must_contain"}
_FORBIDDEN_RETRO_FIELDS: set[str] = {"songs_in_order"}


# ── rule derivation ───────────────────────────────────────────────────────────


def derive_rule_validation(expected_output: dict[str, Any]) -> dict[str, Any]:
    """Build ``rule_validation`` from ``expected_output``.

    retro_playlists  → retro_playlist_state  with ``song_level_jaccard: true``
    markor_files     → markor_file
    sms_sent         → sms_sent
    """
    rules: list[dict[str, Any]] = []

    for pl in expected_output.get("retro_playlists") or []:
        if not isinstance(pl, dict):
            continue
        rules.append(
            {
                "kind": "retro_playlist_state",
                "app": "retro music",
                "playlist_name": str(pl.get("playlist_name") or ""),
                "song_titles_in_order": list(pl.get("song_titles_in_order") or []),
                "song_level_jaccard": True,
            }
        )

    for mf in expected_output.get("markor_files") or []:
        if not isinstance(mf, dict):
            continue
        subs = mf.get("must_contain_substrings") or mf.get("must_contain") or []
        rules.append(
            {
                "kind": "markor_file",
                "app": "markor",
                "file_name": str(mf.get("file_name") or ""),
                "must_contain_substrings": list(subs),
                "jaccard_count_each_must_contain": True,
            }
        )

    for sms in expected_output.get("sms_sent") or []:
        if not isinstance(sms, dict):
            continue
        rules.append(
            {
                "kind": "sms_sent",
                "address": str(sms.get("address") or sms.get("to") or ""),
                "body_contains_all": list(
                    sms.get("body_contains_all") or sms.get("body_must_contain") or []
                ),
                "jaccard_count_each_must_contain": True,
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

    # retro_playlists
    playlists = eo.get("retro_playlists")
    if not isinstance(playlists, list) or not playlists:
        errs.append("cascade: expected_output.retro_playlists must be a non-empty list")
    else:
        for i, pl in enumerate(playlists):
            if not isinstance(pl, dict):
                errs.append(f"cascade: retro_playlists[{i}] is not a dict")
                continue
            if not str(pl.get("playlist_name") or "").strip():
                errs.append(f"cascade: retro_playlists[{i}].playlist_name is missing")
            for bad in _FORBIDDEN_RETRO_FIELDS:
                if bad in pl:
                    errs.append(
                        f"cascade: retro_playlists[{i}] uses forbidden field {bad!r}; "
                        "use 'song_titles_in_order' instead"
                    )
            titles = pl.get("song_titles_in_order")
            if not isinstance(titles, list) or not titles:
                errs.append(
                    f"cascade: retro_playlists[{i}].song_titles_in_order must be a non-empty list"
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

    # sms_sent
    smss = eo.get("sms_sent")
    if not isinstance(smss, list) or not smss:
        errs.append("cascade: expected_output.sms_sent must be a non-empty list")
    else:
        for i, sms in enumerate(smss):
            if not isinstance(sms, dict):
                errs.append(f"cascade: sms_sent[{i}] is not a dict")
                continue
            for bad in _FORBIDDEN_SMS_FIELDS:
                if bad in sms:
                    errs.append(
                        f"cascade: sms_sent[{i}] uses forbidden field {bad!r}; "
                        "use 'address'/'body_contains_all' instead"
                    )
            if not str(sms.get("address") or "").strip():
                errs.append(f"cascade: sms_sent[{i}].address is missing")
            body = sms.get("body_contains_all")
            if not isinstance(body, list) or not body:
                errs.append(f"cascade: sms_sent[{i}].body_contains_all must be a non-empty list")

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
    for expected_kind in ("retro_playlist_state", "markor_file", "sms_sent"):
        if expected_kind not in kinds:
            errs.append(f"cascade: expected rule kind {expected_kind!r} not found after enrichment")

    # Verify retro rules have song_level_jaccard: true
    for i, r in enumerate(rules):
        if not isinstance(r, dict):
            continue
        if r.get("kind") == "retro_playlist_state":
            if not r.get("song_level_jaccard"):
                errs.append(
                    f"cascade: rules[{i}] retro_playlist_state is missing "
                    "'song_level_jaccard: true'"
                )
            if not str(r.get("playlist_name") or "").strip():
                errs.append(f"cascade: rules[{i}] retro_playlist_state.playlist_name is empty")
            if not (r.get("song_titles_in_order") or []):
                errs.append(
                    f"cascade: rules[{i}] retro_playlist_state.song_titles_in_order is empty"
                )
        elif r.get("kind") == "markor_file":
            if not str(r.get("file_name") or "").strip():
                errs.append(f"cascade: rules[{i}] markor_file.file_name is empty")
        elif r.get("kind") == "sms_sent":
            if not str(r.get("address") or "").strip():
                errs.append(f"cascade: rules[{i}] sms_sent.address is empty")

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
