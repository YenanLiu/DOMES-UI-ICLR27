# Copyright 2025 The android_world Authors.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

from types import SimpleNamespace
from unittest import mock

from absl.testing import absltest
from aw_imit.aw_task_imit.task_evals.long_horizon import lh_v1_scoring
from aw_imit.aw_task_imit.task_evals.utils import sqlite_schema_utils
from aw_imit.aw_task_imit.utils import fuzzy_match_lib


class LhV1RulesTest(absltest.TestCase):

  def test_loose_normalize_strips_layout_chars(self):
    a = fuzzy_match_lib.loose_normalize_for_substring_match(
        "# Title\n- Date: 2023-10-22"
    )
    b = fuzzy_match_lib.loose_normalize_for_substring_match(
        "Title Date: 2023 10 22"
    )
    self.assertEqual(a, b)

  def test_rule_loose_substring_default_true(self):
    self.assertTrue(fuzzy_match_lib.rule_uses_loose_substring_match({}))
    self.assertTrue(fuzzy_match_lib.rule_uses_loose_substring_match({"loose_text_match": True}))
    self.assertFalse(fuzzy_match_lib.rule_uses_loose_substring_match({"loose_text_match": False}))

  def test_sms_exact_code_requires_verbatim_body(self):
    env = mock.MagicMock()
    row_ok = (
        "Row: 0, address=+1, read=1, type=1, "
        "body=Your invitation code is EZ-7K2M. Please keep it secure."
    )
    row_wrong_code = (
        "Row: 0, address=+1, read=1, type=1, "
        "body=Your invitation code is EZ7K2M. Please keep it secure."
    )
    rule = {
        "kind": "sms_sent",
        "address": "+1",
        "loose_text_match": False,
        "exact_code": "EZ-7K2M",
        "body_contains_all": ["Your invitation code is EZ-7K2M. Please keep it secure."],
    }
    with mock.patch.object(lh_v1_scoring, "_query_sent_sms_messages", return_value=[row_ok]):
      ok, detail = lh_v1_scoring._eval_sms_sent_rule_detail(env, rule)
      self.assertTrue(ok)
    with mock.patch.object(lh_v1_scoring, "_query_sent_sms_messages", return_value=[row_wrong_code]):
      ok, detail = lh_v1_scoring._eval_sms_sent_rule_detail(env, rule)
      self.assertFalse(ok)

  def test_score_missing_rule_validation(self):
    env = mock.MagicMock()
    self.assertEqual(lh_v1_scoring.score_lh_v1(env, {}), 0.0)

  def test_score_legacy_success(self):
    env = mock.MagicMock()
    self.assertEqual(
        lh_v1_scoring.score_lh_v1(
            env,
            {
                "rule_validation": {
                    "legacy_success_if_initialized": True,
                },
            },
        ),
        1.0,
    )

  def test_score_empty_rules(self):
    env = mock.MagicMock()
    self.assertEqual(
        lh_v1_scoring.score_lh_v1(
            env,
            {"rule_validation": {"rules": []}},
        ),
        0.0,
    )

  def test_vlc_playlist_state_verify(self):
    env = mock.MagicMock()
    rows = [
        sqlite_schema_utils.PlaylistInfo(
            playlist_name="P1",
            media_file_name="a.mp4",
            order_in_playlist=0,
        ),
        sqlite_schema_utils.PlaylistInfo(
            playlist_name="P1",
            media_file_name="b.mp4",
            order_in_playlist=1,
        ),
    ]
    rule = {
        "kind": "vlc_playlist_state",
        "playlist_name": "P1",
        "song_titles_in_order": ["a.mp4", "b.mp4"],
    }
    with mock.patch.object(
        lh_v1_scoring.vlc_eval,
        "_get_playlist_file_info",
        return_value=rows,
    ):
      ok, detail = lh_v1_scoring._eval_vlc_playlist_state_rule_detail(env, rule)
      self.assertTrue(ok, detail)

  def test_retro_playlist_state_matches_order(self):
    env = mock.MagicMock()
    rows = [
        sqlite_schema_utils.PlaylistInfo(
            playlist_name="Test PL",
            media_file_name="Song A",
            order_in_playlist=0,
        ),
        sqlite_schema_utils.PlaylistInfo(
            playlist_name="Test PL",
            media_file_name="Song B",
            order_in_playlist=1,
        ),
    ]
    rule = {
        "kind": "retro_playlist_state",
        "playlist_name": "Test PL",
        "song_titles_in_order": ["Song A", "Song B"],
    }
    with mock.patch.object(
        lh_v1_scoring.retro_music_eval,
        "_get_playlist_data",
        return_value=rows,
    ):
      ok, detail = lh_v1_scoring._eval_retro_playlist_state_rule_detail(env, rule)
      self.assertTrue(ok, detail)

  def test_recipe_state_titles_and_forbidden_ingredients(self):
    env = mock.MagicMock()
    rows = [
        sqlite_schema_utils.Recipe(
            title="Tomato salad",
            ingredients="tomato, basil",
            directions="",
        ),
        sqlite_schema_utils.Recipe(
            title="Rice bowl",
            ingredients="rice, water",
            directions="",
        ),
    ]
    rule_ok = {
        "kind": "recipe_state",
        "min_row_count": 2,
        "all_ingredients_must_not_contain_each": ["peanut"],
    }
    with mock.patch.object(lh_v1_scoring, "_list_recipe_rows", return_value=rows):
      ok, detail = lh_v1_scoring._eval_recipe_state_rule_detail(env, rule_ok)
      self.assertTrue(ok, detail)

    rows_bad = list(rows) + [
        sqlite_schema_utils.Recipe(
            title="Bad",
            ingredients="peanut oil",
            directions="",
        )
    ]
    with mock.patch.object(lh_v1_scoring, "_list_recipe_rows", return_value=rows_bad):
      ok, detail = lh_v1_scoring._eval_recipe_state_rule_detail(env, rule_ok)
      self.assertFalse(ok)

  def test_expense_state_categories_and_substrings(self):
    env = mock.MagicMock()
    rows = [
        sqlite_schema_utils.Expense(
            name="Taxi A",
            amount=8800,
            category=7,
            note="night A 21:45",
        ),
        sqlite_schema_utils.Expense(
            name="Lunch",
            amount=5800,
            category=3,
            note="lunch Wed cafe",
        ),
    ]
    rule_ok = {
        "kind": "expense_state",
        "min_row_count": 2,
        "categories_must_include": [7, 3],
        "name_note_must_contain_each": ["night A 21:45", "lunch Wed cafe"],
    }
    with mock.patch.object(lh_v1_scoring, "_list_expense_rows", return_value=rows):
      ok, detail = lh_v1_scoring._eval_expense_state_rule_detail(env, rule_ok)
      self.assertTrue(ok, detail)

    rule_bad = {**rule_ok, "categories_must_not_include": [7]}
    with mock.patch.object(lh_v1_scoring, "_list_expense_rows", return_value=rows):
      ok, detail = lh_v1_scoring._eval_expense_state_rule_detail(env, rule_bad)
      self.assertFalse(ok)

  def test_app_binary_two_apps_partial(self):
    env = mock.MagicMock()
    params = {
        "rule_validation": {
            "scoring_mode": lh_v1_scoring.SCORING_APP_BINARY,
            "rules": [
                {"kind": "markor_file", "file_name": "a.md"},
                {"kind": "sms_sent", "address": "+1"},
            ],
        },
    }
    with mock.patch.object(
        lh_v1_scoring,
        "_eval_one_rule_detail",
        side_effect=[(True, "ok"), (False, "no")],
    ):
      self.assertAlmostEqual(lh_v1_scoring.score_lh_v1(env, params), 0.5)

  def test_app_fractional_f1_mocked_channels(self):
    env = mock.MagicMock()
    params = {
        "rule_validation": {
            "scoring_mode": "app_fractional_f1",
            "precision_constraints": {
                "markor_allowed_file_names": ["a.md"],
                "sms_allowed_addresses": ["+1"],
            },
            "rules": [
                {"kind": "markor_file", "file_name": "a.md"},
                {"kind": "sms_sent", "address": "+1"},
            ],
        },
    }
    with mock.patch.object(
        lh_v1_scoring,
        "_eval_one_rule_detail",
        side_effect=[(True, "ok"), (True, "ok")],
    ):
      with mock.patch.object(
          lh_v1_scoring,
          "list_markor_basenames_on_device",
          return_value=["a.md"],
      ):
        with mock.patch.object(
            lh_v1_scoring,
            "_query_sent_sms_messages",
            return_value=["Row: 0, address=+1, read=1, type=1, body=x"],
        ):
          s = lh_v1_scoring.score_lh_v1(env, params)
    self.assertAlmostEqual(s, 1.0)

  def test_contacts_state_absent_present_starred(self):
    env = mock.MagicMock()
    rule = {
        "kind": "contacts_state",
        "absent_display_names": ["Gone User"],
        "present_display_names": ["Keep Friend"],
        "starred_display_names_exact": ["VIP One"],
        "must_not_be_starred_display_names": ["Keep Friend"],
    }
    with mock.patch.object(
        lh_v1_scoring.contacts_utils,
        "list_contacts",
        return_value=[
            SimpleNamespace(name="Keep Friend", number="111"),
        ],
    ):
      with mock.patch.object(
          lh_v1_scoring.contacts_utils,
          "list_starred_contact_display_names",
          return_value=["VIP One"],
      ):
        ok, detail = lh_v1_scoring._eval_contacts_state_rule_detail(env, rule)
    self.assertTrue(ok, detail)

  def test_calendar_state_titles_must_contain(self):
    env = mock.MagicMock()
    rule = {
        "kind": "calendar_state",
        "titles_must_contain": ["Alpha", "Beta"],
        "min_event_count": 2,
    }
    with mock.patch.object(
        lh_v1_scoring,
        "_list_calendar_events",
        return_value=[SimpleNamespace(title=t) for t in ("Alpha meeting", "Beta review", "Other")],
    ):
      ok, detail = lh_v1_scoring._eval_calendar_state_rule_detail(env, rule)
    self.assertTrue(ok, detail)

  def test_calendar_state_missing_title(self):
    env = mock.MagicMock()
    rule = {
        "kind": "calendar_state",
        "titles_must_contain": ["Missing"],
    }
    with mock.patch.object(
        lh_v1_scoring,
        "_list_calendar_events",
        return_value=[SimpleNamespace(title="Only this")],
    ):
      ok, detail = lh_v1_scoring._eval_calendar_state_rule_detail(env, rule)
    self.assertFalse(ok)

  def test_contacts_state_starred_mismatch(self):
    env = mock.MagicMock()
    rule = {
        "kind": "contacts_state",
        "starred_display_names_exact": ["A", "B"],
    }
    with mock.patch.object(
        lh_v1_scoring.contacts_utils,
        "list_contacts",
        return_value=[],
    ):
      with mock.patch.object(
          lh_v1_scoring.contacts_utils,
          "list_starred_contact_display_names",
          return_value=["A"],
      ):
        ok, detail = lh_v1_scoring._eval_contacts_state_rule_detail(env, rule)
    self.assertFalse(ok)
    self.assertIn("starred favorites mismatch", detail)

  def test_app_fractional_two_sms_one_fail(self):
    env = mock.MagicMock()
    params = {
        "rule_validation": {
            "scoring_mode": "app_fractional",
            "rules": [
                {"kind": "markor_file", "file_name": "a.md"},
                {"kind": "sms_sent", "address": "+1"},
                {"kind": "sms_sent", "address": "+2"},
            ],
        },
    }
    with mock.patch.object(
        lh_v1_scoring,
        "_eval_one_rule_detail",
        side_effect=[(True, "ok"), (True, "ok"), (False, "no")],
    ):
      # markor: 1/2 * 1 ; sms: 1/2 * 1/2 → 0.5 + 0.25
      self.assertAlmostEqual(lh_v1_scoring.score_lh_v1(env, params), 0.75)

  # ── tasks_state ─────────────────────────────────────────────────────────────

  def _make_task(self, title, notes="", importance=0, deleted=0):
    return sqlite_schema_utils.Task(
        title=title,
        notes=notes,
        importance=importance,
        deleted=deleted,
    )

  def test_tasks_state_min_count_pass(self):
    env = mock.MagicMock()
    rows = [
        self._make_task("Buy groceries"),
        self._make_task("Schedule dentist"),
        self._make_task("Prepare slide deck"),
    ]
    rule = {"kind": "tasks_state", "min_new_task_count": 3}
    with mock.patch.object(lh_v1_scoring, "_list_task_rows", return_value=rows):
      ok, detail = lh_v1_scoring._eval_tasks_state_rule_detail(env, rule)
    self.assertTrue(ok, detail)

  def test_tasks_state_min_count_fail(self):
    env = mock.MagicMock()
    rows = [self._make_task("Buy groceries")]
    rule = {"kind": "tasks_state", "min_new_task_count": 5}
    with mock.patch.object(lh_v1_scoring, "_list_task_rows", return_value=rows):
      ok, detail = lh_v1_scoring._eval_tasks_state_rule_detail(env, rule)
    self.assertFalse(ok)
    self.assertIn("at least 5", detail)

  def test_tasks_state_deleted_rows_excluded(self):
    env = mock.MagicMock()
    rows = [
        self._make_task("Active task"),
        self._make_task("Deleted task", deleted=1),
    ]
    rule = {"kind": "tasks_state", "min_new_task_count": 2}
    with mock.patch.object(lh_v1_scoring, "_list_task_rows", return_value=rows):
      ok, detail = lh_v1_scoring._eval_tasks_state_rule_detail(env, rule)
    # Only 1 non-deleted row → should fail the min_count=2 check
    self.assertFalse(ok)

  def test_tasks_state_new_tasks_spec_title_match(self):
    env = mock.MagicMock()
    rows = [
        self._make_task("Fix login bug - WP-2024-Q1"),
        self._make_task("Update API docs - WP-2024-Q1"),
        self._make_task("Write unit tests - WP-2024-Q1"),
    ]
    rule = {
        "kind": "tasks_state",
        "new_tasks_spec": [
            {"title_substring": "Fix login bug"},
            {"title_substring": "Update API docs"},
            {"title_substring": "Write unit tests"},
        ],
    }
    with mock.patch.object(lh_v1_scoring, "_list_task_rows", return_value=rows):
      ok, detail = lh_v1_scoring._eval_tasks_state_rule_detail(env, rule)
    self.assertTrue(ok, detail)

  def test_tasks_state_new_tasks_spec_missing_title(self):
    env = mock.MagicMock()
    rows = [self._make_task("Fix login bug")]
    rule = {
        "kind": "tasks_state",
        "new_tasks_spec": [
            {"title_substring": "Fix login bug"},
            {"title_substring": "Missing task"},
        ],
    }
    with mock.patch.object(lh_v1_scoring, "_list_task_rows", return_value=rows):
      ok, detail = lh_v1_scoring._eval_tasks_state_rule_detail(env, rule)
    self.assertFalse(ok)
    self.assertIn("Missing task", detail)

  def test_tasks_state_new_tasks_spec_notes_must_contain(self):
    env = mock.MagicMock()
    rows = [
        self._make_task("Fix login bug", notes="project: WP-2024-Q1"),
        self._make_task("Other task", notes="no marker"),
    ]
    rule = {
        "kind": "tasks_state",
        "new_tasks_spec": [
            {"title_substring": "Fix login bug", "notes_must_contain": "WP-2024-Q1"},
        ],
    }
    with mock.patch.object(lh_v1_scoring, "_list_task_rows", return_value=rows):
      ok, detail = lh_v1_scoring._eval_tasks_state_rule_detail(env, rule)
    self.assertTrue(ok, detail)

  def test_tasks_state_new_tasks_spec_notes_fail(self):
    env = mock.MagicMock()
    rows = [self._make_task("Fix login bug", notes="wrong notes")]
    rule = {
        "kind": "tasks_state",
        "new_tasks_spec": [
            {"title_substring": "Fix login bug", "notes_must_contain": "WP-2024-Q1"},
        ],
    }
    with mock.patch.object(lh_v1_scoring, "_list_task_rows", return_value=rows):
      ok, detail = lh_v1_scoring._eval_tasks_state_rule_detail(env, rule)
    self.assertFalse(ok)

  def test_tasks_state_importance_exact_match(self):
    env = mock.MagicMock()
    rows = [self._make_task("Critical fix", importance=2)]
    rule = {
        "kind": "tasks_state",
        "new_tasks_spec": [
            {"title_substring": "Critical fix", "importance_exact": 2},
        ],
    }
    with mock.patch.object(lh_v1_scoring, "_list_task_rows", return_value=rows):
      ok, detail = lh_v1_scoring._eval_tasks_state_rule_detail(env, rule)
    self.assertTrue(ok, detail)

  def test_tasks_state_importance_mismatch(self):
    env = mock.MagicMock()
    rows = [self._make_task("Critical fix", importance=0)]
    rule = {
        "kind": "tasks_state",
        "new_tasks_spec": [
            {"title_substring": "Critical fix", "importance_exact": 2},
        ],
    }
    with mock.patch.object(lh_v1_scoring, "_list_task_rows", return_value=rows):
      ok, detail = lh_v1_scoring._eval_tasks_state_rule_detail(env, rule)
    self.assertFalse(ok)

  def test_tasks_state_preserved_title_pass(self):
    env = mock.MagicMock()
    rows = [
        self._make_task("Buy groceries"),
        self._make_task("Schedule dentist appointment"),
        self._make_task("New project task"),
    ]
    rule = {
        "kind": "tasks_state",
        "preserved_task_title_substrings": ["Buy groceries", "Schedule dentist"],
    }
    with mock.patch.object(lh_v1_scoring, "_list_task_rows", return_value=rows):
      ok, detail = lh_v1_scoring._eval_tasks_state_rule_detail(env, rule)
    self.assertTrue(ok, detail)

  def test_tasks_state_preserved_title_missing(self):
    env = mock.MagicMock()
    rows = [self._make_task("New project task")]
    rule = {
        "kind": "tasks_state",
        "preserved_task_title_substrings": ["Buy groceries"],
    }
    with mock.patch.object(lh_v1_scoring, "_list_task_rows", return_value=rows):
      ok, detail = lh_v1_scoring._eval_tasks_state_rule_detail(env, rule)
    self.assertFalse(ok)
    self.assertIn("Buy groceries", detail)

  def test_tasks_state_combined_all_pass(self):
    """Full scenario: min count + spec match + preserved titles."""
    env = mock.MagicMock()
    rows = [
        self._make_task("Buy groceries"),
        self._make_task("Schedule dentist appointment"),
        self._make_task("Fix login bug", notes="WP-2024-Q1"),
        self._make_task("Update API docs", notes="WP-2024-Q1"),
        self._make_task("Write unit tests", notes="WP-2024-Q1"),
    ]
    rule = {
        "kind": "tasks_state",
        "min_new_task_count": 5,
        "new_tasks_spec": [
            {"title_substring": "Fix login bug", "notes_must_contain": "WP-2024-Q1"},
            {"title_substring": "Update API docs", "notes_must_contain": "WP-2024-Q1"},
        ],
        "preserved_task_title_substrings": ["Buy groceries", "Schedule dentist"],
    }
    with mock.patch.object(lh_v1_scoring, "_list_task_rows", return_value=rows):
      ok, detail = lh_v1_scoring._eval_tasks_state_rule_detail(env, rule)
    self.assertTrue(ok, detail)

  def test_tasks_state_empty_db_returns_false(self):
    env = mock.MagicMock()
    rule = {"kind": "tasks_state", "min_new_task_count": 1}
    with mock.patch.object(lh_v1_scoring, "_list_task_rows", return_value=[]):
      ok, detail = lh_v1_scoring._eval_tasks_state_rule_detail(env, rule)
    self.assertFalse(ok)

  def test_tasks_state_db_error_returns_false(self):
    """If DB cannot be read, _list_task_rows returns [] → rule fails gracefully."""
    env = mock.MagicMock()
    rule = {"kind": "tasks_state", "min_new_task_count": 1}
    with mock.patch.object(
        lh_v1_scoring, "_list_task_rows", side_effect=OSError("adb fail")
    ):
      # _list_task_rows catches the exception itself; mock the whole function
      # returning empty list to simulate DB unavailability.
      pass
    with mock.patch.object(lh_v1_scoring, "_list_task_rows", return_value=[]):
      ok, detail = lh_v1_scoring._eval_tasks_state_rule_detail(env, rule)
    self.assertFalse(ok)

  def test_score_tasks_state_rule_via_score_fn(self):
    """End-to-end: score_lh_v1 dispatches tasks_state correctly."""
    env = mock.MagicMock()
    rows = [
        self._make_task("Fix login bug", notes="WP-2024-Q1"),
    ]
    params = {
        "rule_validation": {
            "rules": [
                {
                    "kind": "tasks_state",
                    "min_new_task_count": 1,
                    "new_tasks_spec": [
                        {"title_substring": "Fix login bug",
                         "notes_must_contain": "WP-2024-Q1"},
                    ],
                }
            ]
        }
    }
    with mock.patch.object(lh_v1_scoring, "_list_task_rows", return_value=rows):
      score = lh_v1_scoring.score_lh_v1(env, params)
    self.assertAlmostEqual(score, 1.0)

  def test_scope_precision_recall_pools_verification_units(self):
    precision, recall = lh_v1_scoring.scope_precision_recall([
        {"app": "markor", "tp": 2, "fp": 1, "fn": 1},
        {"app": "sms", "tp": 1, "fp": 0, "fn": 2},
    ])
    # TP=3, FP=1, FN=3 → precision 3/4, recall 3/6.
    self.assertAlmostEqual(precision, 0.75)
    self.assertAlmostEqual(recall, 0.5)

    precision, recall = lh_v1_scoring.scope_precision_recall([])
    self.assertEqual(precision, 0.0)
    self.assertEqual(recall, 0.0)

    # Nothing produced: omissions only, both ratios stay 0.
    precision, recall = lh_v1_scoring.scope_precision_recall(
        [{"tp": 0, "fp": 0, "fn": 3}]
    )
    self.assertEqual(precision, 0.0)
    self.assertEqual(recall, 0.0)

    precision, recall = lh_v1_scoring.scope_precision_recall(
        [{"tp": 2, "fp": 0, "fn": 0}]
    )
    self.assertEqual(precision, 1.0)
    self.assertEqual(recall, 1.0)

  def test_diagnose_emits_scope_precision_and_recall(self):
    """One completed unit and one omission, no extras → P=1, R=0.5."""
    env = mock.MagicMock()
    params = {
        "rule_validation": {
            "scoring_mode": lh_v1_scoring.SCORING_APP_JACCARD,
            "rules": [
                {"kind": "note", "app": "alpha"},
                {"kind": "note", "app": "beta"},
            ],
        },
    }
    with mock.patch.object(
        lh_v1_scoring,
        "_eval_one_rule_detail",
        side_effect=[(True, "ok"), (False, "missing")],
    ):
      diag = lh_v1_scoring.diagnose_lh_v1(env, params)
    scores = diag["all_scores"]
    self.assertAlmostEqual(scores[lh_v1_scoring.SCOPE_PRECISION], 1.0)
    self.assertAlmostEqual(scores[lh_v1_scoring.SCOPE_RECALL], 0.5)
    self.assertIn(lh_v1_scoring.SCORING_APP_JACCARD, scores)

  def test_all_modes_scope_metrics_zero_without_rules(self):
    env = mock.MagicMock()
    scores = lh_v1_scoring.score_lh_v1_all_modes(env, {})
    self.assertEqual(scores[lh_v1_scoring.SCOPE_PRECISION], 0.0)
    self.assertEqual(scores[lh_v1_scoring.SCOPE_RECALL], 0.0)


if __name__ == "__main__":
  absltest.main()
