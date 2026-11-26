"""Citizen allocation and food affect real production-game turns and income."""

import json
import unittest
from unittest.mock import patch

import constants
from game import GameConfig
from production_game import ProductionGame


class CityEconomyIntegrationTests(unittest.TestCase):
    def make_env(self):
        env = ProductionGame(config=GameConfig(unit_count=1, city_heals=False),
                             terrain_profile='legacy')
        env.reset(seed=7)
        self.addCleanup(env.close)
        return env

    def arrange_tiles(self, env, player_tiles, enemy_tiles=()):
        """Give each capital a controlled set of jobs without changing rules."""
        env.player_city.x, env.player_city.y = 2, 2
        env.city.x, env.city.y = 6, 6
        env.units[0].x, env.units[0].y = 0, 7
        for cell in env.map.grid.values():
            cell.owner = None
            cell.set_terrain('GRASSLAND')
        for owner, city, positions in ((constants.PLAYER_OWNER, env.player_city, player_tiles),
                                       (constants.DEFENDER_OWNER, env.city, enemy_tiles)):
            env.map.grid[city.position].owner = owner
            for position in positions:
                env.map.grid[position].owner = owner

    def economy_turn(self, env):
        # Cancel only the opponent's build so long growth checks stay peaceful.
        # Food, production, research, and both capitals' economy still run normally.
        env.city.cancel_last()
        return env.end_turn()

    def test_center_is_free_but_each_citizen_works_only_one_additional_tile(self):
        env = self.make_env()
        positions = ((1, 2), (2, 1), (3, 2), (2, 3))
        self.arrange_tiles(env, positions)
        city = env.player_city
        for position in positions:
            env.map.grid[position].set_terrain('FOREST')
        self.assertEqual(city.population, 1)
        self.assertEqual(len(city.worked_tiles), 1)
        self.assertNotIn(city.position, city.worked_tiles)
        self.assertEqual((city.food_per_turn, city.food_consumption, city.food_surplus), (4, 2, 2))
        self.assertEqual(city.production_per_turn, 4)  # Center 1 + capital 2 + one forest.
        self.assertAlmostEqual(city.science_per_turn, 2.7)

        city.population = 2
        self.assertEqual(len(set(city.worked_tiles)), 2)
        self.assertEqual(city.production_per_turn, 5)
        self.assertEqual(city.food_per_turn, 6)
        self.assertAlmostEqual(city.science_per_turn, 3.4)
        city.population = 6
        self.assertEqual(len(city.worked_tiles), 4)
        self.assertEqual(city.idle_citizens, 2)
        self.assertEqual(city.food_consumption, 12)

    def test_only_owned_nearby_workable_tiles_count_but_water_and_lakes_are_jobs(self):
        env = self.make_env()
        coast, lake, mountain, ice, distant = (3, 2), (2, 1), (1, 2), (2, 3), (7, 2)
        self.arrange_tiles(env, (coast, lake, mountain, ice, distant))
        env.map.grid[coast].set_terrain('TERRAIN_COAST', 'FEATURE_BARRIER_REEF')
        env.map.grid[lake].set_terrain('TERRAIN_PLAINS', 'FEATURE_CRATER_LAKE')
        env.map.grid[mountain].set_terrain('MOUNTAIN')
        env.map.grid[ice].set_terrain('TERRAIN_COAST', 'FEATURE_ICE')
        # Even an owned neighboring city center cannot be assigned a citizen.
        env.city.x, env.city.y = 3, 3
        env.map.grid[env.city.position].owner = constants.PLAYER_OWNER
        city = env.player_city
        city.population = 6
        self.assertEqual(set(city.worked_tiles), {coast, lake})
        self.assertEqual(city.idle_citizens, 4)
        self.assertTrue(env.map.grid[coast].block_path)
        self.assertTrue(env.map.grid[lake].block_path)
        self.assertAlmostEqual(city.science_per_turn, 2 + .7 * 6 + 2 + 1)
        self.assertEqual(city.food_per_turn, 5)

    def test_focus_changes_actual_work_and_income_without_advancing_time(self):
        env = self.make_env()
        food, production, science = (3, 2), (2, 1), (1, 2)
        self.arrange_tiles(env, (food, production, science))
        env.map.grid[food].set_terrain('TERRAIN_DESERT', 'FEATURE_OASIS')
        env.map.grid[production].set_terrain('TERRAIN_PLAINS_HILLS', 'FEATURE_FOREST')
        env.map.grid[science].set_terrain('TERRAIN_PLAINS', 'FEATURE_CRATER_LAKE')
        city = env.player_city
        for focus, expected in (('balanced', food), ('food', food),
                                ('production', production), ('science', science)):
            with self.subTest(focus=focus):
                env.set_city_focus(focus)
                self.assertEqual(city.worked_tiles, (expected,))
        self.assertAlmostEqual(city.science_per_turn, 3.7)
        self.assertEqual(city.food_stockpile, 0)
        self.assertEqual(env.turn_number, 0)
        self.assertEqual([item.queue[0].progress for item in env.cities], [0, 0])
        self.assertEqual(env.player_research.progress['mining'], 0)
        env.set_city_focus('production')
        self.assertEqual(city.production_per_turn, 6)

    def test_pinned_jobs_are_preserved_and_remaining_citizens_are_automatic(self):
        env = self.make_env()
        food, production, science = (3, 2), (2, 1), (1, 2)
        self.arrange_tiles(env, (food, production, science))
        env.map.grid[food].set_terrain('TERRAIN_DESERT', 'FEATURE_OASIS')
        env.map.grid[production].set_terrain('TERRAIN_PLAINS_HILLS', 'FEATURE_FOREST')
        env.map.grid[science].set_terrain('TERRAIN_PLAINS', 'FEATURE_CRATER_LAKE')
        city = env.player_city
        city.population = 2
        env.set_city_focus('production')
        env.toggle_worked_tile(food)
        self.assertEqual(city.pinned_tiles, frozenset((food,)))
        self.assertEqual(set(city.worked_tiles), {food, production})
        env.toggle_worked_tile(science)
        self.assertEqual(set(city.worked_tiles), {food, science})
        before = env.get_observation()
        with self.assertRaisesRegex(ValueError, '(?i)pinned|unpin'):
            env.toggle_worked_tile(production)
        self.assertEqual(env.get_observation(), before)
        env.toggle_worked_tile(food)
        self.assertEqual(city.pinned_tiles, frozenset((science,)))
        self.assertEqual(set(city.worked_tiles), {science, production})

    def test_invalid_management_and_opponent_phase_are_atomic(self):
        env = self.make_env()
        valid, mountain, distant = (3, 2), (1, 2), (7, 2)
        self.arrange_tiles(env, (valid, mountain, distant))
        env.map.grid[mountain].set_terrain('MOUNTAIN')
        invalid_positions = (env.player_city.position, mountain, distant,
                             (0, 0), (99, 99), (True, 2), (1,), '3,2')
        for position in invalid_positions:
            with self.subTest(position=position):
                before = env.get_observation()
                with self.assertRaises(ValueError):
                    env.toggle_worked_tile(position)
                self.assertEqual(env.get_observation(), before)
        for focus in ('unknown', None, True):
            before = env.get_observation()
            with self.subTest(focus=focus), self.assertRaises(ValueError):
                env.set_city_focus(focus)
            self.assertEqual(env.get_observation(), before)
        env.active_owner = constants.DEFENDER_OWNER
        before = env.get_observation()
        with self.assertRaises(RuntimeError):
            env.set_city_focus('food')
        with self.assertRaises(RuntimeError):
            env.toggle_worked_tile(valid)
        self.assertEqual(env.get_observation(), before)

    def test_lost_ownership_blocked_terrain_and_population_loss_reconcile_pins(self):
        env = self.make_env()
        first, second, third = (1, 2), (2, 1), (3, 2)
        self.arrange_tiles(env, (first, second, third))
        city = env.player_city
        city.population = 3
        for position in (first, second, third):
            env.toggle_worked_tile(position)
        env.map.grid[first].owner = None
        self.assertNotIn(first, city.pinned_tiles)
        self.assertNotIn(first, city.worked_tiles)
        env.map.grid[second].set_terrain('MOUNTAIN')
        self.assertEqual(city.pinned_tiles, frozenset((third,)))
        env.map.grid[first].owner = constants.PLAYER_OWNER
        env.map.grid[second].set_terrain('GRASSLAND')
        self.assertNotIn(first, city.pinned_tiles)  # Old pins do not silently return.
        env.toggle_worked_tile(first)
        env.toggle_worked_tile(second)
        city.population = 1
        self.assertEqual(city.pinned_tiles, frozenset((first,)))
        self.assertEqual(city.worked_tiles, (first,))
        self.assertEqual(city.food_stockpile, 0)
        self.assertEqual(env.turn_number, 0)

    def test_orders_and_repeated_observations_do_not_tick_city_economies(self):
        env = self.make_env()
        self.arrange_tiles(env, ((3, 2), (2, 1)), ((6, 5),))
        before = [(city.population, city.food_stockpile, city.queue[0].progress) for city in env.cities]
        env.set_city_focus('food')
        env.toggle_worked_tile((3, 2))
        env.step_unit(0, 'E')
        env.step_unit(0, 'SPACE')
        for _ in range(3):
            json.dumps(env.get_observation(), allow_nan=False)
        self.assertEqual([(city.population, city.food_stockpile, city.queue[0].progress)
                          for city in env.cities], before)
        self.assertTrue(all(all(value == 0 for value in state.progress.values())
                            for state in (env.player_research, env.enemy_research)))
        self.assertEqual(env.turn_number, 0)

    def test_growth_carries_food_and_new_workers_do_not_supply_birth_turn_income(self):
        env = self.make_env()
        forest, wooded_hills = (3, 2), (2, 1)
        self.arrange_tiles(env, (forest, wooded_hills))
        env.map.grid[forest].set_terrain('FOREST')
        env.map.grid[wooded_hills].set_terrain('TERRAIN_PLAINS_HILLS', 'FEATURE_FOREST')
        city = env.player_city
        env.toggle_worked_tile(forest)
        city.food_stockpile = 14
        self.assertEqual(city.production_per_turn, 4)
        self.economy_turn(env)
        self.assertEqual((city.population, city.food_stockpile), (2, 1))
        self.assertEqual(city.queue[0].progress, 4)
        self.assertEqual(city.production_per_turn, 7)
        self.assertAlmostEqual(env.player_research.progress['mining'], 2.7)
        self.assertAlmostEqual(city.science_per_turn, 3.4)
        events = [event for event in env.events if event['type'] == 'city_grew'
                  and event['owner'] == constants.PLAYER_OWNER]
        self.assertEqual(len(events), 1)
        self.assertEqual((events[0]['previous_population'], events[0]['population']), (1, 2))
        self.economy_turn(env)
        self.assertEqual(city.queue[0].progress, 11)
        self.assertAlmostEqual(env.player_research.progress['mining'], 6.1)

    def test_natural_growth_adds_a_worker_and_fractional_science_completes_research(self):
        env = self.make_env()
        city = env.player_city
        self.assertEqual(city.growth_turns_remaining, 8)
        for _ in range(7):
            self.economy_turn(env)
            self.assertEqual(city.population, 1)
        self.economy_turn(env)
        self.assertEqual((city.population, city.food_stockpile), (2, 1))
        self.assertEqual(len(city.worked_tiles), 2)
        self.assertAlmostEqual(env.player_research.progress['mining'], 21.6)
        self.assertEqual(env.player_research.turns_remaining(city.science_per_turn), 1)
        self.economy_turn(env)
        self.assertIn('mining', env.player_research.completed)
        self.assertAlmostEqual(env.player_research.progress['mining'], 25)

    def test_large_food_bank_causes_only_one_population_change_per_turn(self):
        env = self.make_env()
        self.arrange_tiles(env, ((3, 2), (2, 1)))
        city = env.player_city
        city.food_stockpile = 100
        self.economy_turn(env)
        self.assertEqual((city.population, city.food_stockpile), (2, 87))
        self.assertEqual(city.growth_turns_remaining, 1)
        events = [event for event in env.events if event['type'] == 'city_grew'
                  and event['owner'] == constants.PLAYER_OWNER]
        self.assertEqual(len(events), 1)

    def test_food_deficit_uses_stored_food_before_starvation(self):
        env = self.make_env()
        position = (3, 2)
        self.arrange_tiles(env, (position,))
        env.map.grid[position].set_terrain('TERRAIN_DESERT_HILLS')
        city = env.player_city
        city.population = 2
        city.food_stockpile = 2
        self.assertEqual(city.food_surplus, -2)
        self.assertEqual(city.starvation_turns_remaining, 2)
        self.economy_turn(env)
        self.assertEqual((city.population, city.food_stockpile), (2, 0))
        self.assertEqual(city.starvation_turns_remaining, 1)
        self.economy_turn(env)
        self.assertEqual((city.population, city.food_stockpile), (1, 0))

    def test_starvation_loses_at_most_one_citizen_and_preserves_the_population_floor(self):
        env = self.make_env()
        position = (3, 2)
        self.arrange_tiles(env, (position,))
        env.map.grid[position].set_terrain('TERRAIN_PLAINS_HILLS', 'FEATURE_FOREST')
        city = env.player_city
        city.population = 3
        city.food_stockpile = 1
        self.assertEqual((city.food_per_turn, city.food_consumption, city.food_surplus), (3, 6, -3))
        self.economy_turn(env)
        self.assertEqual((city.population, city.food_stockpile), (2, 0))
        self.assertAlmostEqual(env.player_research.progress['mining'], 4.1)
        event = next(event for event in env.events if event['type'] == 'city_starved')
        self.assertEqual((event['previous_population'], event['population']), (3, 2))
        self.economy_turn(env)
        self.assertEqual((city.population, city.food_stockpile), (1, 0))
        self.economy_turn(env)
        self.assertEqual((city.population, city.food_stockpile), (1, 1))
        self.assertFalse(any(event['type'] == 'city_starved' for event in env.events))

    def test_each_capital_resolves_its_own_assignment_and_food_state(self):
        env = self.make_env()
        own, enemy = (3, 2), (6, 5)
        self.arrange_tiles(env, (own,), (enemy,))
        env.map.grid[own].set_terrain('TERRAIN_DESERT_HILLS')
        env.map.grid[enemy].set_terrain('FOREST')
        env.player_city.population = 2
        env.set_city_focus('production')
        env.toggle_worked_tile(own)
        env.city.food_stockpile = 14
        self.economy_turn(env)
        self.assertEqual((env.player_city.population, env.player_city.food_stockpile), (1, 0))
        self.assertEqual((env.city.population, env.city.food_stockpile), (2, 1))
        self.assertEqual(env.city.focus, 'balanced')
        self.assertFalse(env.city.pinned_tiles)
        self.assertIsNot(env.player_city.economy, env.city.economy)
        changes = {(event['type'], event['owner']) for event in env.events
                   if event['type'] in ('city_grew', 'city_starved')}
        self.assertEqual(changes, {('city_starved', constants.PLAYER_OWNER),
                                   ('city_grew', constants.DEFENDER_OWNER)})

    def test_observations_expose_worked_jobs_and_income_without_aliasing_state(self):
        env = self.make_env()
        position = (3, 2)
        self.arrange_tiles(env, (position, (2, 1)))
        env.map.grid[position].set_terrain('FOREST')
        env.toggle_worked_tile(position)
        state = env.get_observation()
        self.assertEqual(state['schema'], 'ml_civ6.production.v6')
        city = next(item for item in state['cities'] if item['owner'] == constants.PLAYER_OWNER)
        self.assertEqual(city['worked_tiles'], [[3, 2]])
        self.assertEqual(city['pinned_tiles'], [[3, 2]])
        self.assertEqual((city['population'], city['food_per_turn'], city['food_consumption']), (1, 4, 2))
        self.assertEqual(city['total_yields']['production'], 4)
        worked = next(item for item in state['tiles'] if item['position'] == [3, 2])
        center = next(item for item in state['tiles'] if item['position'] == [2, 2])
        self.assertEqual((worked['worked_by'], worked['pinned']), (constants.PLAYER_OWNER, True))
        self.assertEqual(center['worked_by'], constants.PLAYER_OWNER)
        json.dumps(state, allow_nan=False)
        city['total_yields']['food'] = 999
        city['worked_tiles'][0][0] = 99
        city['pinned_tiles'].append([7, 7])
        worked['yields']['production'] = 999
        self.assertEqual(env.player_city.food_per_turn, 4)
        self.assertEqual(env.player_city.worked_tiles, ((3, 2),))
        self.assertEqual(env.player_city.pinned_tiles, frozenset(((3, 2),)))
        self.assertEqual(env.map.grid[position].yields['production'], 1)

    def test_reset_restores_economy_and_terminal_games_freeze_food_and_management(self):
        env = self.make_env()
        initial = env.get_observation()
        env.set_city_focus('food')
        env.toggle_worked_tile(env.player_city.worked_tiles[0])
        env.player_city.food_stockpile = 14
        self.economy_turn(env)
        self.assertEqual(env.player_city.population, 2)
        self.assertEqual(env.reset(seed=7), initial)
        unit = env.units[0]
        unit.x, unit.y = 3, 4
        env.city.hp = 1
        with patch('production_game.attack', return_value=(10, 0)):
            _, reward, done = env.step_unit(0, 'E')
        self.assertTrue(done)
        self.assertEqual(reward, 10)
        before = env.get_observation()
        with self.assertRaises(ValueError):
            env.set_city_focus('production')
        with self.assertRaises(ValueError):
            env.toggle_worked_tile((0, 1))
        env.player_city.advance_population()
        env.player_city.produce()
        self.assertEqual(env.end_turn(), (before, 0.0, True))
        self.assertEqual(env.get_observation(), before)


if __name__ == '__main__':
    unittest.main()
