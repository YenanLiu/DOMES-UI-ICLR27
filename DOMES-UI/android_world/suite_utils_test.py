# Copyright 2025 The android_world Authors.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for suite utils."""

import copy
from unittest import mock
from absl.testing import absltest
from absl.testing import parameterized
from android_world import registry
from android_world import suite_utils
from android_world.utils import test_utils


class TestCreateSuite(parameterized.TestCase):
  """Test that entire suite can be created.

  Later tests probe specific features related to the registry.
  """

  @parameterized.named_parameters(
      dict(testcase_name='android', family='android'),
      dict(testcase_name='miniwob', family='miniwob'),
      dict(
          testcase_name='information_retrieval', family='information_retrieval'
      ),
  )
  def test_create_suite(self, family: str):
    suite_utils.create_suite(
        registry.TaskRegistry().get_registry(family), n_task_combinations=2
    )


class TestSuite(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.task_registry = registry.TaskRegistry()
    self.original_registry = copy.deepcopy(
        self.task_registry.ANDROID_TASK_REGISTRY
    )
    self.testing_registry = {
        'Task1': test_utils.FakeCurrentStateEval,
        'Task2': test_utils.FakeAdbEval,
    }
    self.seed = 42

  def test_create_entire_suite(self):
    suite_utils.create_suite(self.original_registry, n_task_combinations=2)

  def test_create_suite(self):
    n_task_combinations = 2
    suite = suite_utils.create_suite(
        self.testing_registry, n_task_combinations=n_task_combinations
    )
    self.assertLen(
        suite['Task1'],
        n_task_combinations,
        'Should create 2 instances for Task1',
    )
    self.assertLen(
        suite['Task2'],
        n_task_combinations,
        'Should create 2 instances for Task2',
    )

  def test_determinism_with_same_seed(self):
    suite1 = suite_utils.create_suite(
        self.testing_registry, n_task_combinations=2, seed=self.seed
    )
    suite2 = suite_utils.create_suite(
        self.testing_registry, n_task_combinations=2, seed=self.seed
    )

    self.assertEqual(
        suite1['Task1'][0].params,
        suite2['Task1'][0].params,
        'Task1 instance 1 params should match with the same seed',
    )
    self.assertEqual(
        suite1['Task1'][1].params,
        suite2['Task1'][1].params,
        'Task1 instance 2 params should match with the same seed',
    )
    self.assertEqual(
        suite1['Task2'][0].params,
        suite2['Task2'][0].params,
        'Task2 instance 1 params should match with the same seed',
    )
    self.assertEqual(
        suite1['Task2'][1].params,
        suite2['Task2'][1].params,
        'Task2 instance 2 params should match with the same seed',
    )

  def test_variation_with_different_seed(self):
    suite1 = suite_utils.create_suite(
        self.testing_registry, n_task_combinations=2, seed=self.seed
    )
    suite2 = suite_utils.create_suite(
        self.testing_registry, n_task_combinations=2, seed=self.seed + 1
    )

    self.assertNotEqual(
        suite1['Task1'][0].params,
        suite2['Task1'][0].params,
        'Task1 instance 1 params should not match with different seeds',
    )
    self.assertNotEqual(
        suite1['Task2'][0].params,
        suite2['Task2'][0].params,
        'Task2 instance 1 params should not match with different seeds',
    )

  @mock.patch.object(suite_utils.random, 'seed')
  def test_no_seed_provides_randomness(self, mock_seed):
    suite_utils.create_suite(self.testing_registry, n_task_combinations=2)
    mock_seed.assert_not_called()

  def test_return_all_when_tasks_none(self):
    suite = suite_utils.Suite(
        **{
            'Task1': [
                test_utils.FakeCurrentStateEval(
                    test_utils.FakeCurrentStateEval.generate_random_params()
                ),
                test_utils.FakeCurrentStateEval(
                    test_utils.FakeCurrentStateEval.generate_random_params()
                ),
            ],
            'Task2': [
                test_utils.FakeAdbEval(
                    test_utils.FakeAdbEval.generate_random_params()
                )
            ],
        },
    )
    suite.suite_family = 'test'
    tasks = None

    result = suite_utils._filter_tasks(
        suite,
        self.task_registry.get_registry(registry.TaskRegistry.ANDROID_FAMILY),
        tasks,
    )

    self.assertEqual(
        result, suite, 'Should return the same suite when tasks is None'
    )

  def test_valid_tasks_subset(self):
    expected = [
        test_utils.FakeCurrentStateEval(
            test_utils.FakeCurrentStateEval.generate_random_params()
        )
    ]
    tasks = ['Task1']

    result = suite_utils._filter_tasks(
        {
            'Task1': expected,
            'Task2': [
                test_utils.FakeCurrentStateEval(
                    test_utils.FakeCurrentStateEval.generate_random_params()
                )
            ],
            'Task3': [
                test_utils.FakeAdbEval(
                    test_utils.FakeAdbEval.generate_random_params()
                )
            ],
        },
        self.testing_registry,
        tasks,
    )

    self.assertEqual(
        result, {'Task1': expected}, 'Should return the subset of tasks'
    )

  def test_invalid_task_raises_value_error(self):
    suite = suite_utils.Suite(
        **{
            'Task1': [
                test_utils.FakeCurrentStateEval(
                    test_utils.FakeCurrentStateEval.generate_random_params()
                )
            ],
            'Task2': [
                test_utils.FakeAdbEval(
                    test_utils.FakeAdbEval.generate_random_params()
                )
            ],
        },
    )
    suite.suite_family = 'test'
    tasks = ['Task1', 'Task3']

    with self.assertRaises(ValueError):
      suite_utils._filter_tasks(
          suite,
          self.task_registry.get_registry(registry.TaskRegistry.ANDROID_FAMILY),
          tasks,
      )
