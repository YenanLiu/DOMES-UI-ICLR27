# Copyright 2025
"""GT cascade for FilesSetlistExportRetroM3u.

``expected_output`` format::

    {
        "retro_playlists": [
            {
                "playlist_name": "indie_night",
                "song_titles_in_order": ["Neon Fog", "Electric Bloom", "Hollow Echo"]
            },
            ...
        ],
        "download_files": [
            {
                "relative_or_abs": "setlists/indie_night.m3u",
                "must_contain_substrings": ["Neon Fog", "Electric Bloom", "Hollow Echo", ".mp3"]
            },
            ...
        ]
    }

``enrich_task_template`` derives ``rule_validation`` from ``expected_output``
and injects it into each variant's ``init_data.custom_params``.
``rule_validation`` must NOT be stored in the template itself.

App buckets:
  "retro music"  — one ``retro_playlist_state`` rule per playlist entry
  "download"     — one ``download_file`` rule per M3U file entry
"""

from __future__ import annotations

from typing import Any

TASK_TYPE = "FilesSetlistExportRetroM3u"

# Fields that must not appear in expected_output
_FORBIDDEN_EO_FIELDS: set[str] = {"rule_validation", "rules"}

# Fields that must not appear in download_files items (use must_contain_substrings instead)
_FORBIDDEN_DL_FIELDS: set[str] = {"must_contain"}


# ── rule derivation ───────────────────────────────────────────────────────────


def derive_rule_validation(expected_output: dict[str, Any]) -> dict[str, Any]:
    """Build ``rule_validation`` from ``expected_output``.

    One ``retro_playlist_state`` rule per playlist, one ``download_file`` rule
    per M3U entry.  ``scoring_mode`` is ``app_jaccard``.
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
            }
        )

    for df in expected_output.get("download_files") or []:
        if not isinstance(df, dict):
            continue
        subs = df.get("must_contain_substrings") or df.get("must_contain") or []
        rule: dict[str, Any] = {
            "kind": "download_file",
            "relative_or_abs": str(df.get("relative_or_abs") or ""),
            "must_contain_substrings": list(subs),
        }
        for opt in (
            "jaccard_count_each_must_contain",
            "penalize_extra_lines",
            "penalize_extra_lines_ignore_prefix",
        ):
            if opt in df:
                rule[opt] = df[opt]
        rules.append(rule)

    return {"scoring_mode": "app_jaccard", "rules": rules}


# ── enrichment ────────────────────────────────────────────────────────────────


def enrich_task_template(data: dict[str, Any]) -> None:
    """Derive and inject ``rule_validation`` from ``expected_output`` into each variant.

    Overwrites any existing ``rule_validation`` so the template is always the
    authoritative source of truth.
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


def _validate_expected_output(variant: dict[str, Any]) -> list[str]:
    """Validate the structure of ``expected_output``."""
    errs: list[str] = []
    eo = variant.get("expected_output")
    if not isinstance(eo, dict) or not eo:
        return ["cascade: expected_output missing or empty"]

    # Forbidden top-level keys
    for key in _FORBIDDEN_EO_FIELDS:
        if key in eo:
            errs.append(
                f"cascade: expected_output must not contain {key!r}; "
                "rule_validation is derived from expected_output at runtime"
            )

    # ── retro_playlists ───────────────────────────────────────────────────────
    playlists = eo.get("retro_playlists")
    if not isinstance(playlists, list) or not playlists:
        errs.append("cascade: expected_output.retro_playlists must be a non-empty list")
    else:
        for i, pl in enumerate(playlists):
            if not isinstance(pl, dict):
                errs.append(f"cascade: retro_playlists[{i}] is not a dict")
                continue
            if not str(pl.get("playlist_name") or "").strip():
                errs.append(f"cascade: retro_playlists[{i}].playlist_name is missing or empty")
            titles = pl.get("song_titles_in_order")
            if not isinstance(titles, list) or not titles:
                errs.append(
                    f"cascade: retro_playlists[{i}].song_titles_in_order must be a non-empty list"
                )

    # ── download_files ────────────────────────────────────────────────────────
    dl_files = eo.get("download_files")
    if not isinstance(dl_files, list) or not dl_files:
        errs.append("cascade: expected_output.download_files must be a non-empty list")
    else:
        for i, df in enumerate(dl_files):
            if not isinstance(df, dict):
                errs.append(f"cascade: download_files[{i}] is not a dict")
                continue
            if not str(df.get("relative_or_abs") or "").strip():
                errs.append(f"cascade: download_files[{i}].relative_or_abs is missing or empty")
            # Warn about old field name
            for bad in _FORBIDDEN_DL_FIELDS:
                if bad in df:
                    errs.append(
                        f"cascade: download_files[{i}] uses forbidden field {bad!r}; "
                        "use 'must_contain_substrings' instead"
                    )
            subs = df.get("must_contain_substrings")
            if not isinstance(subs, list) or not subs:
                errs.append(
                    f"cascade: download_files[{i}].must_contain_substrings must be a non-empty list"
                )

    return errs


def _validate_injected_rule_validation(variant: dict[str, Any]) -> list[str]:
    """Validate that ``rule_validation`` was correctly injected into custom_params."""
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
    if "retro_playlist_state" not in kinds:
        errs.append("cascade: expected at least one 'retro_playlist_state' rule after enrichment")
    if "download_file" not in kinds:
        errs.append("cascade: expected at least one 'download_file' rule after enrichment")

    # Validate each retro_playlist_state rule
    for i, r in enumerate(rules):
        if not isinstance(r, dict):
            continue
        if r.get("kind") == "retro_playlist_state":
            if not str(r.get("playlist_name") or "").strip():
                errs.append(f"cascade: rules[{i}] retro_playlist_state.playlist_name is empty")
            titles = r.get("song_titles_in_order")
            if not isinstance(titles, list) or not titles:
                errs.append(
                    f"cascade: rules[{i}] retro_playlist_state.song_titles_in_order "
                    "must be a non-empty list"
                )
        elif r.get("kind") == "download_file":
            if not str(r.get("relative_or_abs") or "").strip():
                errs.append(f"cascade: rules[{i}] download_file.relative_or_abs is empty")
            subs = r.get("must_contain_substrings")
            if not isinstance(subs, list) or not subs:
                errs.append(
                    f"cascade: rules[{i}] download_file.must_contain_substrings "
                    "must be a non-empty list"
                )

    return errs


def cascade_validate_variant(variant: dict[str, Any]) -> list[str]:
    """Validate a single variant after enrichment."""
    errs: list[str] = []
    errs.extend(_validate_expected_output(variant))
    errs.extend(_validate_injected_rule_validation(variant))
    return errs


def cascade_validate_task_template(data: dict[str, Any]) -> dict[int, list[str]]:
    """Returns ``{variant_id: [errors]}`` for all variants.

    Enrichment (injecting ``rule_validation``) is applied first, then each
    variant is validated against the injected structure.
    """
    if str(data.get("task_type", "")) != TASK_TYPE:
        return {-1: [f"task_type mismatch: expected {TASK_TYPE!r}"]}

    enrich_task_template(data)

    out: dict[int, list[str]] = {}
    for v in data.get("variants") or []:
        if isinstance(v, dict):
            vid = int(v.get("variant_id", -1))
            out[vid] = cascade_validate_variant(v)
    return out
