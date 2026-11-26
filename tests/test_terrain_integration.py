"""Layered terrain affects generated maps, orders, combat and city income."""

import json
import random
import unittest

import numpy as np

import constants
from game import Game, GameConfig, attack
from production_game import BASE_CITY_SCIENCE, COMMANDS, ProductionGame


class TerrainIntegrationTests(unittest.TestCase):
    def make_env(self, profile='legacy', seed=7, **config):
        config.setdefault('unit_count', 1)
        env = ProductionGame(config=GameConfig(**config), terrain_profile=profile)
        env.reset(seed=seed)
        self.addCleanup(env.close)
        return env

    def test_base_maps_are_seeded_and_keep_cities_and_starting_units_connected(self):
        seen_terrains, seen_features, signatures = set(), set(), set()
        for seed in range(8):
            with self.subTest(seed=seed):
                env = self.make_env(profile='base', seed=seed, unit_count=4)
                initial = env.get_observation()
                signature = tuple((cell.terrain_id, cell.feature_type) for cell in env.map.grid.values())
                signatures.add(signature)
                seen_terrains.update(cell.terrain_id for cell in env.map.grid.values())
                seen_features.update(cell.feature_type for cell in env.map.grid.values() if cell.feature_type)
                connected = env.map.reachable(env.city.position)
                self.assertNotEqual(env.player_city.position, env.city.position)
                self.assertIn(env.player_city.position, connected)
                for obj in env.cities + env.units:
                    cell = env.map.grid[obj.position]
                    self.assertFalse(cell.is_water)
                    self.assertFalse(cell.block_path)
                    self.assertIn(obj.position, connected)
                self.assertEqual(env.reset(seed=seed), initial)
                json.dumps(initial, allow_nan=False)
        self.assertGreater(len(signatures), 1)
        self.assertGreaterEqual(len(seen_terrains), 8)
        self.assertTrue(seen_features)
        self.assertTrue({'TERRAIN_COAST', 'TERRAIN_OCEAN'} & seen_terrains)
        self.assertTrue(any(identifier.endswith('_HILLS') for identifier in seen_terrains))

    def test_small_base_maps_still_have_two_distinct_reachable_city_sites(self):
        for seed in range(8):
            with self.subTest(seed=seed):
                env = self.make_env(profile='base', seed=seed, width=3, height=3, unit_count=4,
                                    mountain_density=.7)
                occupied = [obj.position for obj in env.cities + env.units]
                self.assertEqual(len(occupied), len(set(occupied)))
                connected = env.map.reachable(env.city.position)
                self.assertTrue(set(occupied) <= connected)
                self.assertTrue(all(not env.map.grid[position].block_path for position in occupied))

    def test_invalid_terrain_profile_is_rejected_before_gameplay(self):
        for profile in ('unknown', None, True):
            with self.subTest(profile=profile), self.assertRaises(ValueError):
                ProductionGame(terrain_profile=profile)

    def test_fresh_unit_can_enter_wooded_hills_that_cost_more_than_its_full_allowance(self):
        env = self.make_env()
        unit = env.units[0]
        unit.x, unit.y = 1, 1
        target = env.map.grid[(2, 1)]
        target.set_terrain('TERRAIN_PLAINS_HILLS', 'FEATURE_FOREST')
        self.assertEqual(target.movement_cost, 3)
        self.assertEqual(unit.moves_remaining, 2)
        self.assertIn(COMMANDS.index('E'), env.valid_actions())
        env.step_unit(0, 'E')
        self.assertEqual(unit.position, (2, 1))
        self.assertEqual(unit.moves_remaining, 0)
        self.assertEqual(env.turn_number, 0)
        env.step_unit(0, 'E')
        self.assertEqual(unit.position, (2, 1))

    def test_partly_spent_unit_cannot_enter_wooded_hills_until_next_turn(self):
        env = self.make_env()
        unit = env.units[0]
        unit.x, unit.y = 1, 1
        env.map.grid[(3, 1)].set_terrain('TERRAIN_GRASS_HILLS', 'FEATURE_FOREST')
        env.step_unit(0, 'E')
        self.assertEqual(unit.moves_remaining, 1)
        self.assertNotIn(COMMANDS.index('E'), env.valid_actions())
        env.step_unit(0, 'E')
        self.assertEqual(unit.position, (2, 1))
        self.assertEqual(unit.moves_remaining, 1)
        env.end_turn()
        env.step_unit(0, 'E')
        self.assertEqual(unit.position, (3, 1))
        self.assertEqual(unit.moves_remaining, 0)

    def test_support_units_follow_the_same_expensive_tile_entry_rule(self):
        env = self.make_env(unit_count=2, unit_types=('warrior', 'battering_ram'))
        ram = env.units[1]
        ram.x, ram.y = 1, 1
        env.units[0].x, env.units[0].y = 7, 7
        env.map.grid[(2, 1)].set_terrain('TERRAIN_GRASS_HILLS', 'FEATURE_FOREST')
        self.assertIn(COMMANDS.index('E'), env.valid_actions(1))
        env.step_unit(1, 'E')
        self.assertEqual(ram.position, (2, 1))
        self.assertEqual((ram.moves_remaining, ram.attacks_remaining), (0, 0))

    def test_land_units_cannot_enter_water_lakes_or_impassable_features(self):
        cases = [('TERRAIN_COAST', None), ('TERRAIN_OCEAN', None),
                 ('TERRAIN_COAST', 'FEATURE_ICE'), ('TERRAIN_PLAINS', 'FEATURE_CRATER_LAKE'),
                 ('TERRAIN_GRASS', 'FEATURE_DEAD_SEA'), ('TERRAIN_GRASS', 'FEATURE_PIOPIOTAHI')]
        for terrain, feature in cases:
            with self.subTest(terrain=terrain, feature=feature):
                env = self.make_env()
                unit = env.units[0]
                unit.x, unit.y = 1, 1
                target = env.map.grid[(2, 1)]
                target.set_terrain(terrain, feature)
                self.assertNotIn(COMMANDS.index('E'), env.valid_actions())
                env.step_unit(0, 'E')
                self.assertEqual(unit.position, (1, 1))
                self.assertEqual(unit.moves_remaining, 2)

    def test_land_deployment_waits_when_only_water_is_free(self):
        env = self.make_env()
        city = env.player_city
        neighbors = env.map.grid[city.position].get_neighbors(env.map.grid)
        for cell in neighbors:
            cell.set_terrain('TERRAIN_COAST')
        city.queue[0].progress = 40
        before = len(env.units)
        city.produce()
        self.assertEqual(len(env.units), before)
        self.assertIn('clear a neighboring tile', city.production_status)
        destination = next(cell for cell in neighbors if env.occupant(cell.index) is None)
        destination.set_terrain('TERRAIN_TUNDRA_HILLS')
        city.produce()
        self.assertEqual(env.units[-1].position, destination.index)
        self.assertFalse(env.map.grid[env.units[-1].position].is_water)
        self.assertFalse(city.queue)

    def test_chariot_bonus_uses_all_flat_open_land_but_excludes_hills_and_features(self):
        cases = [('TERRAIN_GRASS', None, 3), ('TERRAIN_PLAINS', None, 3),
                 ('TERRAIN_DESERT', None, 3), ('TERRAIN_TUNDRA', None, 3),
                 ('TERRAIN_SNOW', None, 3), ('TERRAIN_GRASS_HILLS', None, 2),
                 ('TERRAIN_PLAINS', 'FEATURE_FOREST', 2),
                 ('TERRAIN_PLAINS', 'FEATURE_JUNGLE', 2),
                 ('TERRAIN_GRASS', 'FEATURE_MARSH', 2),
                 ('TERRAIN_DESERT', 'FEATURE_OASIS', 2)]
        for terrain, feature, expected in cases:
            with self.subTest(terrain=terrain, feature=feature):
                env = self.make_env(unit_types=('heavy_chariot',))
                unit = env.units[0]
                unit.x, unit.y = 2, 1
                env.map.grid[unit.position].set_terrain(terrain, feature)
                env.end_turn()
                self.assertEqual((unit.max_moves, unit.moves_remaining), (expected, expected))

    def test_enemy_can_enter_expensive_hills_only_with_its_full_allowance(self):
        env = self.make_env()
        enemy, _ = env.spawn_unit(env.city, 'warrior')
        home = env.player_city.position
        dx = 1 if home[0] + 2 < env.config.width else -1
        middle = (home[0] + dx, home[1])
        origin = (home[0] + 2 * dx, home[1])
        env.units[0].x, env.units[0].y = 7, 7
        enemy.x, enemy.y = origin
        for cell in env.map.grid.values():
            cell.set_terrain('MOUNTAIN')
        for position in (home, origin, env.city.position, env.units[0].position):
            env.map.grid[position].set_terrain('GRASSLAND')
        env.map.grid[middle].set_terrain('TERRAIN_PLAINS_HILLS', 'FEATURE_FOREST')
        env.end_turn()
        self.assertEqual(enemy.position, middle)
        self.assertEqual(enemy.moves_remaining, 0)
        self.assertEqual(env.player_city.hp, 100)

    def test_layered_defense_reduces_combat_damage_and_real_tile_yields_feed_income(self):
        env = self.make_env(unit_types=('archer',))
        player = env.units[0]
        player.x, player.y = 1, 1
        enemy, _ = env.spawn_unit(env.city, 'warrior')
        enemy.x, enemy.y = 2, 1
        target = env.map.grid[enemy.position]
        target.set_terrain('TERRAIN_PLAINS')
        plain_damage, _ = attack(player, enemy, ranged=True, rng=random.Random(7))
        target.set_terrain('TERRAIN_PLAINS_HILLS', 'FEATURE_FOREST')
        wooded_damage, _ = attack(player, enemy, ranged=True, rng=random.Random(7))
        self.assertEqual(target.defense_bonus, 6)
        self.assertLess(wooded_damage, plain_damage)

        owned = [cell for cell in env.map.grid.values()
                 if cell.owner == constants.PLAYER_OWNER and cell.index != env.player_city.position]
        owned[0].set_terrain('TERRAIN_PLAINS_HILLS', 'FEATURE_FOREST')
        owned[1].set_terrain('TERRAIN_COAST', 'FEATURE_BARRIER_REEF')
        env.toggle_worked_tile(owned[0].index)
        self.assertEqual(env.player_city.production_per_turn, 6)
        self.assertAlmostEqual(env.science_per_turn(constants.PLAYER_OWNER), BASE_CITY_SCIENCE + .7)
        env.toggle_worked_tile(owned[0].index)
        env.toggle_worked_tile(owned[1].index)
        self.assertEqual(env.player_city.production_per_turn, 3)
        self.assertAlmostEqual(env.science_per_turn(constants.PLAYER_OWNER), BASE_CITY_SCIENCE + .7 + 2)
        self.assertAlmostEqual(env.science_per_turn(constants.DEFENDER_OWNER), BASE_CITY_SCIENCE + .7)
        self.assertEqual(env.turn_number, 0)

    def test_tile_observations_report_layers_and_rules_without_aliasing_the_map(self):
        env = self.make_env()
        cell = env.map.grid[(2, 1)]
        cell.set_terrain('TERRAIN_PLAINS_HILLS', 'FEATURE_FOREST')
        state = env.get_observation()
        self.assertEqual(state['schema'], 'ml_civ6.production.v6')
        self.assertEqual(state['terrain_profile'], 'legacy')
        self.assertEqual(len(state['tiles']), env.config.width * env.config.height)
        tile = next(tile for tile in state['tiles'] if tile['position'] == [2, 1])
        self.assertEqual(tile['terrain_id'], 'TERRAIN_PLAINS_HILLS')
        self.assertEqual(tile['feature_type'], 'FEATURE_FOREST')
        self.assertEqual((tile['movement_cost'], tile['defense_bonus']), (3, 6))
        self.assertTrue(tile['is_hills'])
        self.assertFalse(tile['is_mountain'])
        self.assertFalse(tile['is_water'])
        self.assertFalse(tile['blocked'])
        self.assertEqual((tile['yields']['food'], tile['yields']['production']), (1, 3))
        json.dumps(state, allow_nan=False)
        tile['position'][0] = 99
        tile['yields']['production'] = 99
        tile['terrain_id'] = 'TERRAIN_OCEAN'
        self.assertEqual(cell.index, (2, 1))
        self.assertEqual(cell.yields['production'], 3)
        self.assertEqual(cell.terrain_id, 'TERRAIN_PLAINS_HILLS')

    def test_legacy_trainer_observation_accepts_equivalents_but_rejects_new_rules(self):
        env = Game(config=GameConfig(unit_count=1))
        self.addCleanup(env.close)
        original = env.reset(seed=7)
        cell = env.map.grid[(0, 0)]
        cell.set_terrain('TERRAIN_GRASS')
        np.testing.assert_array_equal(env.get_observation(), original)
        cell.set_terrain('TERRAIN_GRASS', 'FEATURE_FOREST')
        canonical_forest = env.get_observation()
        cell.set_terrain('FOREST')
        np.testing.assert_array_equal(env.get_observation(), canonical_forest)
        cell.set_terrain('TERRAIN_PLAINS')
        with self.assertRaisesRegex(ValueError, '(?i)terrain|training|legacy|fixed'):
            env.get_observation()
        cell.set_terrain('TERRAIN_GRASS', 'FEATURE_MARSH')
        with self.assertRaisesRegex(ValueError, '(?i)terrain|training|legacy|fixed'):
            env.get_observation()

    def test_feature_changes_invalidate_legacy_action_and_path_caches(self):
        env = Game(config=GameConfig(unit_count=1))
        env.reset(seed=7)
        self.addCleanup(env.close)
        unit = env.units[0]
        unit.x, unit.y = 1, 1
        target = env.map.grid[(2, 1)]
        east = env.encode_action(['E'])
        self.assertIn(east, env.valid_actions())
        target.set_feature('FEATURE_PIOPIOTAHI')
        self.assertNotIn(east, env.valid_actions())
        target.set_feature(None)
        self.assertIn(east, env.valid_actions())

        for cell in env.map.grid.values():
            cell.set_terrain('MOUNTAIN')
        for position in ((1, 4), (2, 4), (3, 4), env.city.position):
            env.map.grid[position].set_terrain('GRASSLAND')
        unit.x, unit.y = 1, 4
        self.assertEqual(env._distances()[unit.position], 3)
        env.map.grid[(2, 4)].set_feature('FEATURE_FOREST')
        self.assertEqual(env._distances()[unit.position], 4)


if __name__ == '__main__':
    unittest.main()
