"""Food ticks and citizen allocation are deterministic and independent of UI."""

from copy import deepcopy
import math
import unittest

from city_economy import CityEconomy, YIELD_TYPES, growth_threshold, select_worked_tiles


def tile(**values):
    result = dict.fromkeys(YIELD_TYPES, 0)
    result.update(values)
    return result


class CityEconomyTests(unittest.TestCase):
    def test_growth_uses_declared_formula_and_preserves_food_overflow(self):
        self.assertEqual([growth_threshold(population) for population in range(1, 7)],
                         [15, 24, 34, 44, 55, 66])
        state = CityEconomy(food_stockpile=14)
        self.assertEqual(state.advance(3), 'grew')
        self.assertEqual((state.population, state.food_stockpile), (2, 2))
        self.assertIsNone(state.advance(0))
        self.assertEqual((state.population, state.food_stockpile), (2, 2))

    def test_large_food_surplus_adds_at_most_one_citizen_per_tick(self):
        state = CityEconomy()
        self.assertEqual(state.advance(100), 'grew')
        self.assertEqual((state.population, state.food_stockpile), (2, 85))
        self.assertEqual(state.turns_to_growth(1), 1)
        self.assertEqual(state.advance(0), 'grew')
        self.assertEqual((state.population, state.food_stockpile), (3, 61))

    def test_starvation_requires_negative_stockpile_and_never_drops_below_one(self):
        state = CityEconomy(population=3, food_stockpile=1)
        self.assertIsNone(state.advance(-1))
        self.assertEqual((state.population, state.food_stockpile), (3, 0))
        self.assertEqual(state.advance(-0.25), 'starved')
        self.assertEqual((state.population, state.food_stockpile), (2, 0))
        self.assertEqual(state.advance(-100), 'starved')
        self.assertEqual((state.population, state.food_stockpile), (1, 0))
        self.assertIsNone(state.advance(-100))
        self.assertEqual((state.population, state.food_stockpile), (1, 0))

    def test_growth_and_starvation_estimates_match_tick_boundaries(self):
        state = CityEconomy(food_stockpile=14)
        self.assertEqual(state.turns_to_growth(0.6), 2)
        self.assertIsNone(state.turns_to_growth(0))
        self.assertIsNone(state.turns_to_growth(-1))
        self.assertIsNone(state.turns_to_starvation(-1))
        state = CityEconomy(population=2, food_stockpile=4)
        self.assertEqual(state.turns_to_starvation(-2), 3)
        self.assertEqual(state.turns_to_starvation(-3), 2)
        self.assertIsNone(state.turns_to_starvation(0))
        self.assertIsNone(state.turns_to_starvation(1))
        for _ in range(2):
            self.assertIsNone(state.advance(-2))
        self.assertEqual(state.advance(-2), 'starved')

    def test_invalid_construction_and_food_inputs_are_rejected(self):
        for population in (0, -1, True, 1.5):
            with self.subTest(population=population), self.assertRaises(ValueError):
                CityEconomy(population=population)
        for food in (-1, math.nan, math.inf, True, '1'):
            with self.subTest(food=food), self.assertRaises(ValueError):
                CityEconomy(food_stockpile=food)
        with self.assertRaises(ValueError):
            CityEconomy(focus='unknown')
        state = CityEconomy(food_stockpile=4)
        for invalid in (math.nan, math.inf, -math.inf, True, None, '2'):
            before = deepcopy(state)
            with self.subTest(surplus=invalid), self.assertRaises(ValueError):
                state.advance(invalid)
            self.assertEqual(state, before)
            with self.assertRaises(ValueError):
                state.turns_to_growth(invalid)
            with self.assertRaises(ValueError):
                state.turns_to_starvation(invalid)

    def test_nonfinite_accumulation_is_atomic_and_states_are_independent(self):
        state = CityEconomy(food_stockpile=1.7e308)
        before = deepcopy(state)
        with self.assertRaises(ValueError):
            state.advance(1.7e308)
        self.assertEqual(state, before)
        first, second = CityEconomy(), CityEconomy()
        first.pinned_tiles.add((1, 1))
        first.advance(20)
        self.assertEqual((second.population, second.food_stockpile, second.pinned_tiles), (1, 0, set()))


class WorkedTileTests(unittest.TestCase):
    def test_each_explicit_focus_favors_its_yield(self):
        candidates = {(1, 1): tile(food=3), (2, 1): tile(production=4), (3, 1): tile(science=2)}
        for focus, expected in [('food', (1, 1)), ('production', (2, 1)), ('science', (3, 1))]:
            with self.subTest(focus=focus):
                self.assertEqual(select_worked_tiles(candidates, 1, 2, focus), (expected,))

    def test_balanced_switches_to_production_after_food_target_is_covered(self):
        candidates = {(1, 1): tile(food=4), (2, 1): tile(food=2),
                      (3, 1): tile(production=8), (4, 1): tile(food=1, production=7)}
        self.assertEqual(select_worked_tiles(candidates, 3, 2), ((1, 1), (2, 1), (3, 1)))
        self.assertEqual(select_worked_tiles(candidates, 1, 4), ((3, 1),))

    def test_pins_are_preserved_first_and_count_toward_food_target(self):
        candidates = {(1, 1): tile(food=4), (2, 1): tile(food=2), (3, 1): tile(production=8)}
        self.assertEqual(select_worked_tiles(candidates, 2, 2, pinned_tiles=((1, 1),)),
                         ((1, 1), (3, 1)))
        self.assertEqual(select_worked_tiles(candidates, 2, 2, 'food', ((3, 1), (1, 1))),
                         ((1, 1), (3, 1)))

    def test_coordinate_ties_are_stable_across_candidate_order_and_inputs_do_not_change(self):
        candidates = {(2, 1): tile(food=2), (0, 2): tile(food=2), (0, 1): tile(food=2)}
        before = deepcopy(candidates)
        expected = ((0, 1), (0, 2))
        self.assertEqual(select_worked_tiles(candidates, 2, 2), expected)
        self.assertEqual(select_worked_tiles(dict(reversed(list(candidates.items()))), 2, 2), expected)
        self.assertEqual(candidates, before)

    def test_insufficient_tiles_leave_idle_citizens_and_empty_candidates_are_valid(self):
        self.assertEqual(select_worked_tiles({(1, 1): tile(food=2)}, 3, 2), ((1, 1),))
        self.assertEqual(select_worked_tiles({}, 3, 2), ())

    def test_invalid_pins_focus_population_and_yields_are_rejected(self):
        candidates = {(1, 1): tile(food=2), (2, 1): tile(food=2)}
        for pins in (((9, 9),), ((1, 1), (1, 1)), ((1, 1), (2, 1))):
            with self.subTest(pins=pins), self.assertRaises(ValueError):
                select_worked_tiles(candidates, 1, 2, pinned_tiles=pins)
        with self.assertRaises(ValueError):
            select_worked_tiles(candidates, 1, 2, 'unknown')
        with self.assertRaises(ValueError):
            select_worked_tiles(candidates, False, 2)
        with self.assertRaises(ValueError):
            select_worked_tiles({(1, 1): {'food': 2}}, 1, 2)
        with self.assertRaises(ValueError):
            select_worked_tiles({(1, 1): tile(food=math.nan)}, 1, 2)


if __name__ == '__main__':
    unittest.main()
