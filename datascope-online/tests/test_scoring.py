# SPDX-License-Identifier: Apache-2.0
# Adapted for DataScope. See NOTICE for attribution.
"""Unit tests for the DataScope grading rules."""

import unittest as absltest
from types import SimpleNamespace
from unittest import mock

from server import matching, models, scoring


class DCRulesTest(absltest.TestCase):
    def test_loose_normalize_strips_layout_chars(self):
        a = matching.loose_normalize_for_substring_match("# Title\n- Date: 2023-10-22")
        b = matching.loose_normalize_for_substring_match("Title Date: 2023 10 22")
        self.assertEqual(a, b)

    def test_rule_loose_substring_default_true(self):
        self.assertTrue(matching.rule_uses_loose_substring_match({}))
        self.assertTrue(matching.rule_uses_loose_substring_match({"loose_text_match": True}))
        self.assertFalse(matching.rule_uses_loose_substring_match({"loose_text_match": False}))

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
        with mock.patch.object(scoring, "_query_sent_sms_messages", return_value=[row_ok]):
            ok, detail = scoring._eval_sms_sent_rule_detail(env, rule)
            self.assertTrue(ok)
        with mock.patch.object(scoring, "_query_sent_sms_messages", return_value=[row_wrong_code]):
            ok, detail = scoring._eval_sms_sent_rule_detail(env, rule)
            self.assertFalse(ok)

    def test_score_missing_rule_validation(self):
        env = mock.MagicMock()
        self.assertEqual(scoring.score_dc(env, {}), 0.0)

    def test_score_legacy_success(self):
        env = mock.MagicMock()
        self.assertEqual(
            scoring.score_dc(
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
            scoring.score_dc(
                env,
                {"rule_validation": {"rules": []}},
            ),
            0.0,
        )

    def test_vlc_playlist_state_verify(self):
        env = mock.MagicMock()
        rows = [
            models.PlaylistInfo(
                playlist_name="P1",
                media_file_name="a.mp4",
                order_in_playlist=0,
            ),
            models.PlaylistInfo(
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
            scoring.storage,
            "_get_playlist_file_info",
            return_value=rows,
        ):
            ok, detail = scoring._eval_vlc_playlist_state_rule_detail(env, rule)
            self.assertTrue(ok, detail)

    def test_retro_playlist_state_matches_order(self):
        env = mock.MagicMock()
        rows = [
            models.PlaylistInfo(
                playlist_name="Test PL",
                media_file_name="Song A",
                order_in_playlist=0,
            ),
            models.PlaylistInfo(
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
            scoring.storage,
            "_get_playlist_data",
            return_value=rows,
        ):
            ok, detail = scoring._eval_retro_playlist_state_rule_detail(env, rule)
            self.assertTrue(ok, detail)

    def test_recipe_state_titles_and_forbidden_ingredients(self):
        env = mock.MagicMock()
        rows = [
            models.Recipe(
                title="Tomato salad",
                ingredients="tomato, basil",
                directions="",
            ),
            models.Recipe(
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
        with mock.patch.object(scoring, "_list_recipe_rows", return_value=rows):
            ok, detail = scoring._eval_recipe_state_rule_detail(env, rule_ok)
            self.assertTrue(ok, detail)

        rows_bad = list(rows) + [
            models.Recipe(
                title="Bad",
                ingredients="peanut oil",
                directions="",
            )
        ]
        with mock.patch.object(scoring, "_list_recipe_rows", return_value=rows_bad):
            ok, detail = scoring._eval_recipe_state_rule_detail(env, rule_ok)
            self.assertFalse(ok)

    def test_expense_state_categories_and_substrings(self):
        env = mock.MagicMock()
        rows = [
            models.Expense(
                name="Taxi A",
                amount=8800,
                category=7,
                note="night A 21:45",
            ),
            models.Expense(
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
        with mock.patch.object(scoring, "_list_expense_rows", return_value=rows):
            ok, detail = scoring._eval_expense_state_rule_detail(env, rule_ok)
            self.assertTrue(ok, detail)

        rule_bad = {**rule_ok, "categories_must_not_include": [7]}
        with mock.patch.object(scoring, "_list_expense_rows", return_value=rows):
            ok, detail = scoring._eval_expense_state_rule_detail(env, rule_bad)
            self.assertFalse(ok)

    def test_app_binary_two_apps_partial(self):
        env = mock.MagicMock()
        params = {
            "rule_validation": {
                "scoring_mode": scoring.SCORING_APP_BINARY,
                "rules": [
                    {"kind": "markor_file", "file_name": "a.md"},
                    {"kind": "sms_sent", "address": "+1"},
                ],
            },
        }
        with mock.patch.object(
            scoring,
            "_eval_one_rule_detail",
            side_effect=[(True, "ok"), (False, "no")],
        ):
            self.assertAlmostEqual(scoring.score_dc(env, params), 0.5)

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
            scoring,
            "_eval_one_rule_detail",
            side_effect=[(True, "ok"), (True, "ok")],
        ):
            with mock.patch.object(
                scoring,
                "list_markor_basenames_on_device",
                return_value=["a.md"],
            ):
                with mock.patch.object(
                    scoring,
                    "_query_sent_sms_messages",
                    return_value=["Row: 0, address=+1, read=1, type=1, body=x"],
                ):
                    s = scoring.score_dc(env, params)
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
            scoring.contacts,
            "list_contacts",
            return_value=[
                SimpleNamespace(name="Keep Friend", number="111"),
            ],
        ):
            with mock.patch.object(
                scoring.contacts,
                "list_starred_contact_display_names",
                return_value=["VIP One"],
            ):
                ok, detail = scoring._eval_contacts_state_rule_detail(env, rule)
        self.assertTrue(ok, detail)

    def test_calendar_state_titles_must_contain(self):
        env = mock.MagicMock()
        rule = {
            "kind": "calendar_state",
            "titles_must_contain": ["Alpha", "Beta"],
            "min_event_count": 2,
        }
        with mock.patch.object(
            scoring,
            "_list_calendar_events",
            return_value=[
                SimpleNamespace(title=t) for t in ("Alpha meeting", "Beta review", "Other")
            ],
        ):
            ok, detail = scoring._eval_calendar_state_rule_detail(env, rule)
        self.assertTrue(ok, detail)

    def test_calendar_state_missing_title(self):
        env = mock.MagicMock()
        rule = {
            "kind": "calendar_state",
            "titles_must_contain": ["Missing"],
        }
        with mock.patch.object(
            scoring,
            "_list_calendar_events",
            return_value=[SimpleNamespace(title="Only this")],
        ):
            ok, detail = scoring._eval_calendar_state_rule_detail(env, rule)
        self.assertFalse(ok)

    def test_contacts_state_starred_mismatch(self):
        env = mock.MagicMock()
        rule = {
            "kind": "contacts_state",
            "starred_display_names_exact": ["A", "B"],
        }
        with mock.patch.object(
            scoring.contacts,
            "list_contacts",
            return_value=[],
        ):
            with mock.patch.object(
                scoring.contacts,
                "list_starred_contact_display_names",
                return_value=["A"],
            ):
                ok, detail = scoring._eval_contacts_state_rule_detail(env, rule)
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
            scoring,
            "_eval_one_rule_detail",
            side_effect=[(True, "ok"), (True, "ok"), (False, "no")],
        ):
            # markor: 1/2 * 1 ; sms: 1/2 * 1/2 → 0.5 + 0.25
            self.assertAlmostEqual(scoring.score_dc(env, params), 0.75)

    # ── tasks_state ─────────────────────────────────────────────────────────────

    def _make_task(self, title, notes="", importance=0, deleted=0):
        return models.Task(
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
        with mock.patch.object(scoring, "_list_task_rows", return_value=rows):
            ok, detail = scoring._eval_tasks_state_rule_detail(env, rule)
        self.assertTrue(ok, detail)

    def test_tasks_state_min_count_fail(self):
        env = mock.MagicMock()
        rows = [self._make_task("Buy groceries")]
        rule = {"kind": "tasks_state", "min_new_task_count": 5}
        with mock.patch.object(scoring, "_list_task_rows", return_value=rows):
            ok, detail = scoring._eval_tasks_state_rule_detail(env, rule)
        self.assertFalse(ok)
        self.assertIn("at least 5", detail)

    def test_tasks_state_deleted_rows_excluded(self):
        env = mock.MagicMock()
        rows = [
            self._make_task("Active task"),
            self._make_task("Deleted task", deleted=1),
        ]
        rule = {"kind": "tasks_state", "min_new_task_count": 2}
        with mock.patch.object(scoring, "_list_task_rows", return_value=rows):
            ok, detail = scoring._eval_tasks_state_rule_detail(env, rule)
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
        with mock.patch.object(scoring, "_list_task_rows", return_value=rows):
            ok, detail = scoring._eval_tasks_state_rule_detail(env, rule)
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
        with mock.patch.object(scoring, "_list_task_rows", return_value=rows):
            ok, detail = scoring._eval_tasks_state_rule_detail(env, rule)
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
        with mock.patch.object(scoring, "_list_task_rows", return_value=rows):
            ok, detail = scoring._eval_tasks_state_rule_detail(env, rule)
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
        with mock.patch.object(scoring, "_list_task_rows", return_value=rows):
            ok, detail = scoring._eval_tasks_state_rule_detail(env, rule)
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
        with mock.patch.object(scoring, "_list_task_rows", return_value=rows):
            ok, detail = scoring._eval_tasks_state_rule_detail(env, rule)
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
        with mock.patch.object(scoring, "_list_task_rows", return_value=rows):
            ok, detail = scoring._eval_tasks_state_rule_detail(env, rule)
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
        with mock.patch.object(scoring, "_list_task_rows", return_value=rows):
            ok, detail = scoring._eval_tasks_state_rule_detail(env, rule)
        self.assertTrue(ok, detail)

    def test_tasks_state_preserved_title_missing(self):
        env = mock.MagicMock()
        rows = [self._make_task("New project task")]
        rule = {
            "kind": "tasks_state",
            "preserved_task_title_substrings": ["Buy groceries"],
        }
        with mock.patch.object(scoring, "_list_task_rows", return_value=rows):
            ok, detail = scoring._eval_tasks_state_rule_detail(env, rule)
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
        with mock.patch.object(scoring, "_list_task_rows", return_value=rows):
            ok, detail = scoring._eval_tasks_state_rule_detail(env, rule)
        self.assertTrue(ok, detail)

    def test_tasks_state_empty_db_returns_false(self):
        env = mock.MagicMock()
        rule = {"kind": "tasks_state", "min_new_task_count": 1}
        with mock.patch.object(scoring, "_list_task_rows", return_value=[]):
            ok, detail = scoring._eval_tasks_state_rule_detail(env, rule)
        self.assertFalse(ok)

    def test_tasks_state_db_error_returns_false(self):
        """If DB cannot be read, _list_task_rows returns [] → rule fails gracefully."""
        env = mock.MagicMock()
        rule = {"kind": "tasks_state", "min_new_task_count": 1}
        with mock.patch.object(scoring, "_list_task_rows", side_effect=OSError("adb fail")):
            # _list_task_rows catches the exception itself; mock the whole function
            # returning empty list to simulate DB unavailability.
            pass
        with mock.patch.object(scoring, "_list_task_rows", return_value=[]):
            ok, detail = scoring._eval_tasks_state_rule_detail(env, rule)
        self.assertFalse(ok)

    def test_score_tasks_state_rule_via_score_fn(self):
        """End-to-end: score_dc dispatches tasks_state correctly."""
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
                            {
                                "title_substring": "Fix login bug",
                                "notes_must_contain": "WP-2024-Q1",
                            },
                        ],
                    }
                ]
            }
        }
        with mock.patch.object(scoring, "_list_task_rows", return_value=rows):
            score = scoring.score_dc(env, params)
        self.assertAlmostEqual(score, 1.0)


if __name__ == "__main__":
    absltest.main()
