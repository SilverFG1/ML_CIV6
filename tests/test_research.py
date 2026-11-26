"""Technology prerequisites and investment remain independent of game turns."""

from copy import deepcopy
import math
import unittest

from research import ResearchState, TECHNOLOGIES


class ResearchTests(unittest.TestCase):
    def test_fractional_population_science_does_not_delay_completion_or_eta(self):
        state = ResearchState()
        state.advance(21.599999999999998)
        self.assertEqual(state.turns_remaining(3.4), 1)
        self.assertEqual(state.advance(3.4), 'mining')
        self.assertEqual(state.progress['mining'], 25)
        self.assertEqual(state.overflow, 0)

    def test_initial_choices_and_completed_prerequisites_open_branches(self):
        state = ResearchState()
        self.assertEqual(state.current, 'mining')
        self.assertEqual(state.available_technologies(), ('mining', 'animal_husbandry', 'pottery', 'sailing'))
        self.assertEqual(state.advance(25), 'mining')
        self.assertEqual(state.available_technologies(),
                         ('animal_husbandry', 'bronze_working', 'the_wheel', 'masonry', 'pottery', 'sailing'))
        state.select('animal_husbandry')
        state.advance(25)
        self.assertEqual(state.available_technologies(),
                         ('archery', 'bronze_working', 'the_wheel', 'masonry', 'pottery', 'sailing'))

    def test_standard_speed_costs_and_complete_prerequisite_subgraph(self):
        self.assertEqual({key: spec.cost for key, spec in TECHNOLOGIES.items()},
                         {'mining': 25, 'animal_husbandry': 25, 'archery': 50,
                          'bronze_working': 80, 'the_wheel': 80, 'masonry': 80,
                          'pottery': 25, 'irrigation': 50, 'sailing': 50})
        for spec in TECHNOLOGIES.values():
            self.assertTrue(set(spec.prerequisites) <= TECHNOLOGIES.keys())

    def test_switching_research_preserves_each_technologys_progress(self):
        state = ResearchState()
        state.advance(7.5)
        state.select('animal_husbandry')
        state.advance(4)
        state.select('mining')
        self.assertEqual(state.progress['mining'], 7.5)
        self.assertEqual(state.progress['animal_husbandry'], 4.0)
        self.assertEqual(state.turns_remaining(2.5), 7)
        self.assertIsNone(state.advance(2.5))
        self.assertEqual(state.progress['mining'], 10.0)
        self.assertEqual(state.progress['animal_husbandry'], 4.0)

    def test_invalid_selections_leave_all_state_unchanged(self):
        state = ResearchState()
        state.advance(3)
        for invalid in ('unknown', 'archery', 'masonry', None, True, []):
            before = deepcopy(state)
            with self.subTest(technology=invalid), self.assertRaises(ValueError):
                state.select(invalid)
            self.assertEqual(state, before)
        state.advance(22)
        before = deepcopy(state)
        with self.assertRaises(ValueError):
            state.select('mining')
        self.assertEqual(state, before)

    def test_overflow_applies_to_next_selected_technology_once(self):
        state = ResearchState()
        self.assertEqual(state.advance(35), 'mining')
        self.assertIsNone(state.current)
        self.assertEqual(state.progress['mining'], 25.0)
        self.assertEqual(state.overflow, 10.0)
        state.select('masonry')
        self.assertEqual(state.turns_remaining(5), 14)
        self.assertIsNone(state.advance(5))
        self.assertEqual(state.progress['masonry'], 15.0)
        self.assertEqual(state.overflow, 0.0)
        state.advance(5)
        self.assertEqual(state.progress['masonry'], 20.0)

    def test_large_income_completes_only_current_and_idle_income_does_not_bank(self):
        state = ResearchState()
        self.assertEqual(state.advance(200), 'mining')
        self.assertEqual(state.completed, {'mining'})
        self.assertEqual(state.overflow, 175.0)
        self.assertIsNone(state.advance(100))
        self.assertEqual(state.overflow, 175.0)
        state.select('masonry')
        self.assertEqual(state.current, 'masonry')
        self.assertNotIn('masonry', state.completed)
        self.assertEqual(state.progress['masonry'], 0.0)
        self.assertEqual(state.turns_remaining(5), 1)
        self.assertEqual(state.advance(0), 'masonry')
        self.assertEqual(state.overflow, 95.0)
        self.assertEqual(state.completed, {'mining', 'masonry'})

    def test_nonfinite_negative_and_nonnumeric_income_are_rejected_atomically(self):
        state = ResearchState()
        state.advance(4)
        invalid_amounts = (-1, math.inf, -math.inf, math.nan, True, None, '5', [], 10 ** 1000)
        for amount in invalid_amounts:
            before = deepcopy(state)
            with self.subTest(amount=amount), self.assertRaises(ValueError):
                state.advance(amount)
            self.assertEqual(state, before)
            with self.assertRaises(ValueError):
                state.turns_remaining(amount)
        state.current = None
        with self.assertRaises(ValueError):
            state.advance(math.nan)

    def test_overflowed_float_sum_is_rejected_without_mutation(self):
        state = ResearchState(overflow=1.7e308)
        before = deepcopy(state)
        with self.assertRaises(ValueError):
            state.advance(1.7e308)
        self.assertEqual(state, before)

    def test_estimates_handle_fractional_income_zero_rate_and_no_selection(self):
        state = ResearchState()
        self.assertEqual(state.turns_remaining(2.7), 10)
        state.advance(3)
        self.assertEqual(state.turns_remaining(2.7), 9)
        self.assertIsNone(state.turns_remaining(0))
        state.advance(22)
        self.assertIsNone(state.turns_remaining(2.7))

    def test_research_states_do_not_share_mutable_progress_or_completion(self):
        first, second = ResearchState(), ResearchState()
        first.advance(30)
        first.select('bronze_working')
        first.advance(5)
        self.assertEqual(second.completed, set())
        self.assertEqual(second.current, 'mining')
        self.assertEqual(second.overflow, 0.0)
        self.assertTrue(all(value == 0 for value in second.progress.values()))


if __name__ == '__main__':
    unittest.main()
