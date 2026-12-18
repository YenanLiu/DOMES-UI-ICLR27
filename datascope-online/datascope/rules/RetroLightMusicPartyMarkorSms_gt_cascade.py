# Copyright 2025
"""GT cascade for RetroLightMusicPartyMarkorSms.

**Source of truth**: ``expected_output`` in ``task_template.json``.

``rule_validation`` is **auto-derived** from ``expected_output`` by
``enrich_task_template`` — the template itself never stores ``rule_validation``
in ``custom_params``.

Task logic:
  Read Retro Music playlists whose name **contains "light"** (case-insensitive).
  This matches playlists like "Light jazz lounge [light music]",
  "Soft piano FM [light music]", and "Light rock arena" — any playlist whose
  name has "light" anywhere.  Playlists without "light" (e.g. "Gym metal crush")
  are ignored.
  Select only tracks strictly under 3:00 (< 180 000 ms).
  Sort by playlist name A→Z, then original track order within each playlist.
  Write ``light_music.csv`` to Markor (no header):
    col 1 = 1-based index, col 2 = duration as m:ss, col 3 = song title.
  Send all qualifying song titles via SMS to every contact labelled
  ``player night``.

Derivation mapping (expected_output → rule_validation):

  ``expected_output.markor_files[i]``  → ``markor_file`` rule with:
    ``content`` (multi-line string, one CSV row per line) — the **song title**
    (last CSV column) of each non-empty line becomes one entry in
    ``must_contain_substrings``.  One title = one Jaccard item.
    ``jaccard_count_each_must_contain=True``: each song title is one item.
    ``penalize_extra_lines=True``: extra non-empty lines in the CORRECT file
    beyond the number of matched titles → FP (one per extra line).
    ``penalize_extra_file_rows=True``: each non-empty line in any EXTRA file
      (wrong name or additional file) counts as one FP instead of 1 FP per
      file.  Pre-existing Markor files (captured in the FP baseline before
      injection) are excluded and never counted as FP.

  ``expected_output.sms_sent[i]``  → ``sms_sent`` rule with:
    ``to``                → ``address``
    ``body_must_contain`` → ``body_contains_all``
    ``ignore_symbols_in_body_match=True``: punctuation differences ignored.
    ``jaccard_count_each_body_must_contain=True``: each song title in
      ``body_contains_all`` is one independent Jaccard item (TP if present
      in the SMS body, FN if absent).  This gives partial credit when only
      some songs are missing from the message.

Two app buckets (weight = 1/2 each):
  ``markor``  — one ``markor_file`` rule  (4 items = 4 song titles)
  ``sms``     — two ``sms_sent`` rules, one per ``player night`` contact
                (4 keywords × 2 contacts = 8 items total in the SMS bucket)

Jaccard granularity summary:
  markor  : per-song-title; extra lines in correct file → FP; missing titles
            → FN; wrong-named file → each row +1 FP (penalize_extra_file_rows);
            pre-existing Markor files excluded via FP baseline.
  sms     : per-keyword per rule; extra sent addresses contribute FP equal to
            the number of required keywords found in that spurious SMS body
            (0 FP if the body contains none of the required song names);
            missing keywords → FN.

Qualifying songs (variant 1): Light Rain (2:30), Light Mist (2:00),
  Daylight Sprint (2:10) from "Light rock arena", Piano Light (2:45).
  Excluded: Calm Ocean (5:30), Night Jazz Long (4:00) — too long;
            Heavy Riff — in "Gym metal crush" (no "light" in name).
"""

from __future__ import annotations

from typing import Any

from .dc_shared import lines_as_substrings

TASK_TYPE = "RetroLightMusicPartyMarkorSms"

_FORBIDDEN_EO_FIELDS: set[str] = {"rule_validation", "rules"}
_FORBIDDEN_MARKOR_FIELDS: set[str] = {"must_contain", "must_contain_substrings"}
_FORBIDDEN_SMS_FIELDS: set[str] = {"address", "body_contains_all"}


def _csv_title_substrings(content: str) -> list[str]:
    """Extract the song-title column (last CSV column) from each non-empty line.

    CSV format: ``index,duration,song_title``.  Returns one entry per
    non-empty line so that one song name = one Jaccard item.  Falls back to
    the whole line when fewer than 3 comma-separated parts are found.
    """
    result: list[str] = []
    for ln in content.splitlines():
        ln = ln.strip()
        if not ln:
            continue
        parts = [p.strip() for p in ln.split(",")]
        if len(parts) >= 3:
            result.append(",".join(parts[2:]).strip())
        else:
            result.append(ln)
    return result


# ── rule derivation ───────────────────────────────────────────────────────────


def derive_rule_validation(
    expected_output: dict[str, Any],
    *,
    custom_params: dict[str, Any] | None = None,  # noqa: ARG001 (future use)
) -> dict[str, Any]:
    """Convert ``expected_output`` → ``rule_validation`` for the scoring engine."""
    rules: list[dict[str, Any]] = []

    # markor_file rules — per-song-title Jaccard with extra-line penalty
    for mf in expected_output.get("markor_files") or []:
        if not isinstance(mf, dict):
            continue
        content = str(mf.get("content") or "")
        rules.append(
            {
                "kind": "markor_file",
                "app": "markor",
                "file_name": str(mf.get("file_name") or ""),
                "must_contain_substrings": _csv_title_substrings(content),
                "jaccard_count_each_must_contain": True,
                "penalize_extra_lines": True,
                "penalize_extra_file_rows": True,
            }
        )

    # sms_sent rules — per-keyword Jaccard (one item per song title)
    for sms in expected_output.get("sms_sent") or []:
        if not isinstance(sms, dict):
            continue
        rules.append(
            {
                "kind": "sms_sent",
                "app": "sms",
                "address": str(sms.get("to") or ""),
                "body_contains_all": list(sms.get("body_must_contain") or []),
                "ignore_symbols_in_body_match": True,
                "jaccard_count_each_body_must_contain": True,
            }
        )

    return {"scoring_mode": "app_jaccard", "rules": rules}


# ── enrichment ────────────────────────────────────────────────────────────────


def enrich_task_template(data: dict[str, Any]) -> None:
    """Inject ``rule_validation`` into ``custom_params`` from ``expected_output`` (in-place).

    Called by ``dispatch.enrich_dc_task_template`` before any scoring or
    validation.  Overwrites any pre-existing ``rule_validation`` so the
    template ``expected_output`` is always the authoritative source of truth.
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

    Assumes ``enrich_task_template`` has already been called so that
    ``custom_params.rule_validation`` exists.
    """
    errs: list[str] = []

    eo = variant.get("expected_output")
    if not isinstance(eo, dict) or not eo:
        return ["cascade: expected_output missing or empty"]

    # Forbidden top-level keys in expected_output
    for key in _FORBIDDEN_EO_FIELDS:
        if key in eo:
            errs.append(
                f"cascade: expected_output must not contain {key!r}; "
                "rule_validation is derived from expected_output at runtime"
            )

    # ── markor_files ──────────────────────────────────────────────────────────
    mf_list = eo.get("markor_files")
    if not isinstance(mf_list, list) or not mf_list:
        errs.append("cascade: expected_output.markor_files must be a non-empty list")
    else:
        for i, mf in enumerate(mf_list):
            if not isinstance(mf, dict):
                errs.append(f"cascade: markor_files[{i}] is not a dict")
                continue
            for bad in _FORBIDDEN_MARKOR_FIELDS:
                if bad in mf:
                    errs.append(
                        f"cascade: markor_files[{i}] uses forbidden field {bad!r}; "
                        "use 'content' (multi-line string) instead"
                    )
            if not str(mf.get("file_name") or "").strip():
                errs.append(f"cascade: markor_files[{i}].file_name is missing or empty")
            content = mf.get("content")
            if not isinstance(content, str) or not content.strip():
                errs.append(
                    f"cascade: markor_files[{i}].content must be a non-empty string "
                    "(one CSV row per line, no header)"
                )
            elif not lines_as_substrings(content):
                errs.append(f"cascade: markor_files[{i}].content has no non-empty lines")

    # ── sms_sent ──────────────────────────────────────────────────────────────
    sms_list = eo.get("sms_sent")
    if not isinstance(sms_list, list) or not sms_list:
        errs.append("cascade: expected_output.sms_sent must be a non-empty list")
    else:
        for i, sms in enumerate(sms_list):
            if not isinstance(sms, dict):
                errs.append(f"cascade: sms_sent[{i}] is not a dict")
                continue
            for bad in _FORBIDDEN_SMS_FIELDS:
                if bad in sms:
                    errs.append(
                        f"cascade: sms_sent[{i}] uses forbidden field {bad!r}; "
                        "use 'to' and 'body_must_contain' instead"
                    )
            if not str(sms.get("to") or "").strip():
                errs.append(f"cascade: sms_sent[{i}].to is missing or empty")
            body = sms.get("body_must_contain")
            if not isinstance(body, list) or not body:
                errs.append(f"cascade: sms_sent[{i}].body_must_contain must be a non-empty list")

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

    rules = rv.get("rules") or []
    kinds = [r.get("kind") for r in rules if isinstance(r, dict)]
    for expected_kind in ("markor_file", "sms_sent"):
        if expected_kind not in kinds:
            errs.append(f"cascade: expected rule kind {expected_kind!r} not found in derived rules")

    for i, r in enumerate(rules):
        if not isinstance(r, dict):
            continue
        if r.get("kind") == "markor_file":
            if not r.get("jaccard_count_each_must_contain"):
                errs.append(
                    f"cascade: rules[{i}] markor_file missing 'jaccard_count_each_must_contain'"
                )
            if not r.get("penalize_extra_lines"):
                errs.append(f"cascade: rules[{i}] markor_file missing 'penalize_extra_lines'")
            if not r.get("penalize_extra_file_rows"):
                errs.append(f"cascade: rules[{i}] markor_file missing 'penalize_extra_file_rows'")
            if not str(r.get("file_name") or "").strip():
                errs.append(f"cascade: rules[{i}] markor_file.file_name is empty")
            if not (r.get("must_contain_substrings") or []):
                errs.append(f"cascade: rules[{i}] markor_file.must_contain_substrings is empty")
        elif r.get("kind") == "sms_sent":
            if not r.get("jaccard_count_each_body_must_contain"):
                errs.append(
                    f"cascade: rules[{i}] sms_sent missing 'jaccard_count_each_body_must_contain'"
                )
            if not r.get("ignore_symbols_in_body_match"):
                errs.append(f"cascade: rules[{i}] sms_sent missing 'ignore_symbols_in_body_match'")
            if not str(r.get("address") or "").strip():
                errs.append(f"cascade: rules[{i}] sms_sent.address is empty")
            if not (r.get("body_contains_all") or []):
                errs.append(f"cascade: rules[{i}] sms_sent.body_contains_all is empty")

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
