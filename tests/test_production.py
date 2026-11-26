"""Production, deployment, and two-sided combat use real simulation turns."""

import json
import unittest
from unittest.mock import patch

import constants
from game import GameConfig, UNIT_SPECS, UnitSpec, hex_distance
from production_game import COMMANDS, MAX_ARMY, MAX_QUEUE, ProductionGame, ProductionOrder
from research import TECHNOLOGIES


class ProductionTests(unittest.TestCase):
    def make_env(self, **config):
        config.setdefault('unit_count', 1)
        env = ProductionGame(config=GameConfig(**config), terrain_profile='legacy')
        env.reset(seed=7)
        self.addCleanup(env.close)
        return env

    def research_turn(self, env):
        # Cancel the opponent's active build to keep long research scenarios
        # independent of combat, while retaining actual growth and science.
        env.city.cancel_last()
        return env.end_turn()

    def test_standard_speed_base_unit_costs(self):
        self.assertEqual({kind: spec.production_cost for kind, spec in UNIT_SPECS.items()},
                         {'warrior': 40, 'slinger': 35, 'archer': 60, 'spearman': 65,
                          'heavy_chariot': 65, 'battering_ram': 65, 'builder': 50})

    def test_new_unit_definitions_require_an_explicit_positive_production_cost(self):
        with self.assertRaises(TypeError):
            UnitSpec(strength=20)
        for cost in (0, -1, True, 1.5, None):
            with self.subTest(cost=cost), self.assertRaises(ValueError):
                UnitSpec(strength=20, production_cost=cost)

    def test_both_cities_count_down_and_deploy_on_the_completion_turn(self):
        env = self.make_env()
        for city in env.cities:
            self.assertEqual(city.production_per_turn, 3)
            self.assertEqual(city.turns_remaining, 14)
            city.queue[0].progress = 34
        env.end_turn()
        self.assertEqual([city.turns_remaining for city in env.cities], [1, 1])
        self.assertEqual(len(env.units), 1)
        self.assertEqual(len(env.enemy_units), 0)
        env.end_turn()
        self.assertEqual(len(env.units), 2)
        self.assertEqual(len(env.enemy_units), 1)
        self.assertFalse(any(city.queue for city in env.cities))
        for city, unit in [(env.player_city, env.units[-1]), (env.city, env.enemy_units[-1])]:
            self.assertEqual(unit.owner, city.owner)
            self.assertEqual(unit.hp, 100)
            self.assertEqual(hex_distance(unit.position, city.position), 1)
        produced = [event for event in env.events if event['type'] == 'unit_produced']
        self.assertEqual(len(produced), 2)
        self.assertEqual(env.enemy_units[0].hp, 100)
        self.assertEqual(env.units[-1].moves_remaining, env.units[-1].max_moves)
        self.assertEqual(env.enemy_units[-1].moves_remaining, 0)

    def test_owned_tile_yields_change_rate_and_estimate_without_advancing_time(self):
        env = self.make_env()
        city = env.player_city
        tile = next(cell for cell in env.map.grid.values()
                    if cell.owner == city.owner and cell.index != city.position)
        tile.set_terrain('FOREST')
        self.assertEqual(city.production_per_turn, 4)
        self.assertEqual(city.turns_remaining, 10)
        enemy_tile = next(cell for cell in env.map.grid.values()
                          if cell.owner == constants.DEFENDER_OWNER)
        enemy_tile.set_terrain('FOREST')
        self.assertEqual(city.production_per_turn, 4)
        self.assertEqual(city.queue[0].progress, 0)
        env.end_turn()
        self.assertEqual(city.queue[0].progress, 4)
        self.assertEqual(city.turns_remaining, 9)
        tile.set_terrain('GRASSLAND')
        self.assertEqual(city.turns_remaining, 12)

    def test_overflow_carries_to_next_project_and_idle_time_does_not_bank(self):
        env = self.make_env()
        city = env.player_city
        city.queue[0].progress = 42
        city.queue_unit('slinger')
        city.produce()
        self.assertEqual(city.overflow, 2)
        self.assertEqual(city.queue[0].unit_type, 'slinger')
        self.assertEqual(city.queue[0].progress, 0)
        city.produce()
        self.assertEqual(city.queue[0].progress, 5)
        city.cancel_last()
        for _ in range(10):
            city.produce()
        env.player_research.completed.update(('archery',))
        city.queue_unit('archer')
        self.assertEqual(city.queue[0].progress, 0)
        self.assertEqual(city.turns_remaining, 20)

    def test_finished_unit_waits_for_space_without_losing_or_banking_production(self):
        env = self.make_env()
        city = env.player_city
        neighbors = env.map.grid[city.position].get_neighbors(env.map.grid)
        original = {cell.index: cell.terrain_type for cell in neighbors}
        for cell in neighbors:
            cell.set_terrain('MOUNTAIN')
        city.queue[0].progress = 37
        city.produce()
        self.assertEqual(city.production_status, 'Ready - clear a neighboring tile')
        for _ in range(5):
            city.produce()
        self.assertEqual(city.queue[0].progress, 40)
        self.assertEqual(city.turns_remaining, 0)
        self.assertEqual(len(env.units), 1)
        cell = next(cell for cell in neighbors if env.occupant(cell.index) is None)
        cell.set_terrain(original[cell.index])
        city.produce()
        self.assertEqual(env.units[-1].position, cell.index)
        self.assertEqual(city.queue, [])

    def test_army_limit_holds_completed_build_until_a_slot_is_free(self):
        env = self.make_env()
        while len(env.units) < MAX_ARMY:
            unit, reason = env.spawn_unit(env.player_city, 'warrior')
            self.assertIsNone(reason)
            # Move the new unit away to leave deployment tiles open.
            free = next(pos for pos in env.map.grid if env.occupant(pos) is None)
            unit.x, unit.y = free
        city = env.player_city
        city.queue[0].progress = 40
        city.produce()
        self.assertIn('army limit', city.production_status)
        self.assertEqual(len(env.units), MAX_ARMY)
        env.units[-1].death_unit()
        city.produce()
        self.assertEqual(sum(unit.alive for unit in env.units), MAX_ARMY)
        self.assertFalse(city.queue)

    def test_each_unit_type_can_be_built_with_its_correct_profile(self):
        for kind, spec in UNIT_SPECS.items():
            with self.subTest(kind=kind):
                env = self.make_env()
                city = env.player_city
                city.cancel_last()
                if spec.prereq_tech:
                    env.player_research.completed.update((spec.prereq_tech,))
                city.queue_unit(kind)
                city.queue[0].progress = spec.production_cost - city.production_per_turn
                env.end_turn()
                unit = env.units[-1]
                self.assertEqual(unit.unit_type, kind)
                self.assertEqual(unit.strength, spec.strength)
                self.assertEqual(unit.strength_ranged, spec.ranged_strength)
                self.assertEqual(unit.attack_range, spec.attack_range)

    def test_queue_limits_cancellation_and_invalid_types_do_not_advance_time(self):
        env = self.make_env()
        city = env.player_city
        env.player_research.completed.update(('archery',))
        city.queue[0].progress = 10
        for _ in range(MAX_QUEUE - 1):
            city.queue_unit('archer')
        with self.assertRaises(ValueError):
            city.queue_unit('warrior')
        with self.assertRaises(ValueError):
            city.queue_unit('invalid')
        city.cancel_last()
        self.assertEqual(len(city.queue), MAX_QUEUE - 1)
        self.assertEqual(city.queue[0].progress, 10)
        self.assertEqual(env.turn_number, 0)

    def test_enemy_automatically_requeues_and_uses_produced_units(self):
        env = self.make_env(city_heals=False)
        env.units[0].x, env.units[0].y = 7, 7
        enemy, _ = env.spawn_unit(env.city, 'warrior')
        before = hex_distance(enemy.position, env.player_city.position)
        env.city.cancel_last()
        env.end_turn()
        self.assertLess(hex_distance(enemy.position, env.player_city.position), before)
        self.assertEqual(env.city.queue[0].unit_type, 'builder')
        self.assertEqual(env.city.queue[0].progress, 3)

    def test_enemy_can_capture_the_player_city_and_production_stops(self):
        env = self.make_env(city_heals=False)
        enemy, _ = env.spawn_unit(env.city, 'warrior')
        neighbor = next(cell for cell in env.map.grid[env.player_city.position].get_neighbors(env.map.grid)
                        if env.occupant(cell.index) is None)
        enemy.x, enemy.y = neighbor.index
        env.player_city.hp = 1
        env.city.queue[0].progress = 39
        with patch('production_game.attack', return_value=(5, 0)):
            _, reward, done = env.end_turn()
        self.assertTrue(done)
        self.assertEqual(reward, -10)
        self.assertEqual(env.last_info['outcome'], 'loss')
        self.assertEqual(env.player_city.queue, [])
        self.assertEqual(env.city.queue[0].progress, 39)
        before = env.get_observation()
        self.assertEqual(env.step_unit(0, 'SPACE'), (before, 0.0, True))
        self.assertEqual(env.end_turn(), (before, 0.0, True))
        with self.assertRaises(ValueError):
            env.city.queue_unit('warrior')

    def test_enemy_units_block_and_fight_player_units_including_ranged(self):
        env = self.make_env()
        player = env.units[0]
        player.x, player.y = 2, 2
        enemy, _ = env.spawn_unit(env.city, 'slinger')
        enemy.x, enemy.y = 3, 2
        with patch('production_game.attack', return_value=(20, 5)):
            env.step_unit(0, 'E')
        self.assertEqual(player.position, (2, 2))
        self.assertEqual((player.hp, enemy.hp), (95, 80))
        with patch('production_game.attack', return_value=(15, 0)):
            env.end_turn()
        self.assertEqual((player.hp, enemy.hp), (80, 80))

    def test_player_can_capture_the_enemy_city_but_ranged_fire_cannot(self):
        env = self.make_env(unit_types=('archer',), city_heals=False)
        unit = env.units[0]
        unit.x, unit.y = 3, 4
        env.city.hp = 1
        with patch('production_game.attack', return_value=(20, 0)):
            env.step_unit(0, 'SHOOT')
        self.assertTrue(env.city.alive)
        self.assertEqual(env.city.hp, 1)
        env.end_turn()
        env.player_city.queue[0].progress = 39
        with patch('production_game.attack', return_value=(20, 0)):
            _, reward, done = env.step_unit(0, 'E')
        self.assertTrue(done)
        self.assertEqual(reward, 10)
        self.assertEqual(env.last_info['outcome'], 'win')
        self.assertEqual(env.player_city.queue[0].progress, 39)
        self.assertEqual(env.city.queue, [])
        self.assertEqual(env.map.grid[env.city.position].owner, constants.PLAYER_OWNER)
        self.assertEqual(unit.position, env.city.position)

    def test_invalid_commands_do_not_advance_production(self):
        env = self.make_env()
        for index, direction in [(True, 'SPACE'), (-1, 'SPACE'), (2, 'SPACE'), (0, 'INVALID')]:
            with self.subTest(index=index, direction=direction), self.assertRaises(ValueError):
                env.step_unit(index, direction)
        self.assertEqual(env.turn_number, 0)
        self.assertEqual(env.city.queue[0].progress, 0)

    def test_city_can_rebuild_after_all_player_units_are_lost(self):
        env = self.make_env()
        env.units[0].death_unit()
        env.player_city.queue[0].progress = 39
        _, _, done = env.end_turn()
        self.assertFalse(done)
        self.assertTrue(env.units[-1].alive)
        self.assertEqual(len(env.units), 2)

    def test_reset_is_seeded_and_clears_all_production_and_armies(self):
        env = self.make_env(forest_density=.3)
        initial = env.get_observation()
        env.player_city.queue[0].progress = 100
        env.end_turn()
        self.assertNotEqual(env.get_observation(), initial)
        self.assertEqual(env.reset(seed=7), initial)
        json.dumps(initial, allow_nan=False)

    def test_units_act_independently_until_explicit_end_turn(self):
        env = self.make_env(unit_count=2)
        first, second = env.units
        first.x, first.y = 1, 1
        second.x, second.y = 1, 3
        first.hp = second.hp = 50
        enemy, _ = env.spawn_unit(env.city, 'warrior')
        enemy.x, enemy.y = 6, 6
        enemy_before = (enemy.position, enemy.hp, enemy.moves_remaining)

        env.step_unit(0, 'E')
        self.assertEqual(first.position, (2, 1))
        self.assertEqual(second.position, (1, 3))
        self.assertEqual((first.moves_remaining, second.moves_remaining), (1, 2))
        env.step_unit(1, 'E')
        self.assertEqual(second.position, (2, 3))
        self.assertEqual((first.moves_remaining, second.moves_remaining), (1, 1))
        self.assertEqual((first.hp, second.hp), (50, 50))
        self.assertEqual((enemy.position, enemy.hp, enemy.moves_remaining), enemy_before)
        self.assertEqual(env.turn_number, 0)
        self.assertEqual([city.queue[0].progress for city in env.cities], [0, 0])

        env.end_turn()
        self.assertEqual(env.turn_number, 1)
        self.assertEqual([city.queue[0].progress for city in env.cities], [3, 3])
        self.assertEqual((first.moves_remaining, second.moves_remaining), (2, 2))
        self.assertEqual((first.hp, second.hp), (50, 50))
        env.step_unit(0, 'E')
        self.assertEqual(env.turn_number, 1)
        self.assertEqual([city.queue[0].progress for city in env.cities], [3, 3])

    def test_plain_moves_spend_budget_and_exhausted_orders_do_not_advance_world(self):
        env = self.make_env()
        unit = env.units[0]
        unit.x, unit.y = 1, 1
        env.step_unit(0, 'E')
        env.step_unit(0, 'E')
        self.assertEqual(unit.position, (3, 1))
        self.assertEqual(unit.moves_remaining, 0)
        self.assertNotIn(COMMANDS.index('E'), env.valid_actions())
        env.step_unit(0, 'E')
        self.assertEqual(unit.position, (3, 1))
        self.assertEqual(unit.moves_remaining, 0)
        self.assertEqual(env.turn_number, 0)
        self.assertEqual([city.queue[0].progress for city in env.cities], [0, 0])

    def test_forest_requires_two_remaining_movement_points(self):
        env = self.make_env()
        unit = env.units[0]
        unit.x, unit.y = 1, 1
        env.map.grid[(3, 1)].set_terrain('FOREST')
        env.step_unit(0, 'E')
        self.assertEqual(unit.moves_remaining, 1)
        self.assertNotIn(COMMANDS.index('E'), env.valid_actions())
        env.step_unit(0, 'E')
        self.assertEqual(unit.position, (2, 1))
        self.assertEqual(unit.moves_remaining, 1)
        env.end_turn()
        self.assertIn(COMMANDS.index('E'), env.valid_actions())
        env.step_unit(0, 'E')
        self.assertEqual(unit.position, (3, 1))
        self.assertEqual(unit.moves_remaining, 0)

    def test_impassable_off_map_and_friendly_occupied_moves_do_not_spend_points(self):
        env = self.make_env(unit_count=2)
        first, second = env.units
        first.x, first.y = 0, 1
        second.x, second.y = 1, 1
        env.map.grid[(1, 1)].set_terrain('MOUNTAIN')
        env.step_unit(0, 'W')
        env.step_unit(0, 'E')
        env.map.grid[(1, 1)].set_terrain('GRASSLAND')
        self.assertNotIn(COMMANDS.index('E'), env.valid_actions(0))
        env.step_unit(0, 'E')
        self.assertEqual(first.position, (0, 1))
        self.assertEqual(first.moves_remaining, 2)
        self.assertEqual(env.turn_number, 0)

    def test_action_masks_apply_to_the_selected_unit(self):
        env = self.make_env(unit_count=2)
        env.units[0].x, env.units[0].y = 1, 1
        env.units[1].x, env.units[1].y = 1, 3
        env.step_unit(0, 'E')
        env.step_unit(0, 'E')
        self.assertNotIn(COMMANDS.index('E'), env.valid_actions(0))
        self.assertIn(COMMANDS.index('E'), env.valid_actions(1))
        self.assertFalse(env.action_mask(0)[COMMANDS.index('E')])
        self.assertTrue(env.action_mask(1)[COMMANDS.index('E')])
        self.assertEqual([index for index, legal in enumerate(env.action_mask(1)) if legal],
                         env.valid_actions(1))
        self.assertIn(COMMANDS.index('END_TURN'), env.valid_actions(0))
        env.units[1].death_unit()
        self.assertNotIn(COMMANDS.index('E'), env.valid_actions(1))
        self.assertIn(COMMANDS.index('END_TURN'), env.valid_actions(1))

    def test_action_masks_validate_selected_unit_indexes(self):
        env = self.make_env()
        for index in [False, True, 0.0, -1, 1]:
            with self.subTest(index=index), self.assertRaises(ValueError):
                env.action_mask(index)

    def test_skip_consumes_only_selected_units_orders_and_idle_healing_occurs_once(self):
        env = self.make_env(unit_count=2)
        first, second = env.units
        first.hp = second.hp = 50
        env.step_unit(0, 'SPACE')
        env.step_unit(0, 'SPACE')
        self.assertEqual((first.moves_remaining, first.attacks_remaining), (0, 0))
        self.assertEqual((second.moves_remaining, second.attacks_remaining), (2, 1))
        self.assertEqual((first.hp, second.hp), (50, 50))
        self.assertEqual(env.turn_number, 0)
        env.end_turn()
        self.assertEqual((first.hp, second.hp), (60, 60))
        self.assertEqual((first.moves_remaining, first.attacks_remaining), (2, 1))
        env.end_turn()
        self.assertEqual((first.hp, second.hp), (70, 70))

    def test_heavy_chariot_bonus_depends_on_start_of_turn_terrain(self):
        env = self.make_env(unit_types=('heavy_chariot',))
        unit = env.units[0]
        unit.x, unit.y = 2, 2
        self.assertEqual((unit.max_moves, unit.moves_remaining), (3, 3))
        env.map.grid[(3, 2)].set_terrain('FOREST')
        env.step_unit(0, 'E')
        self.assertEqual(unit.moves_remaining, 1)
        env.end_turn()
        self.assertEqual((unit.max_moves, unit.moves_remaining), (2, 2))
        env.step_unit(0, 'E')
        self.assertEqual(unit.position, (4, 2))
        self.assertEqual((unit.max_moves, unit.moves_remaining), (2, 1))
        env.end_turn()
        self.assertEqual((unit.max_moves, unit.moves_remaining), (3, 3))

    def test_melee_attack_uses_last_point_even_against_forest_and_cannot_repeat(self):
        env = self.make_env()
        player = env.units[0]
        player.x, player.y = 1, 1
        enemy, _ = env.spawn_unit(env.city, 'warrior')
        enemy.x, enemy.y = 3, 1
        env.map.grid[enemy.position].set_terrain('FOREST')
        env.step_unit(0, 'E')
        self.assertEqual(player.moves_remaining, 1)
        self.assertIn(COMMANDS.index('E'), env.valid_actions())
        with patch('production_game.attack', return_value=(10, 0)) as combat:
            env.step_unit(0, 'E')
            env.step_unit(0, 'E')
        combat.assert_called_once()
        self.assertEqual(enemy.hp, 90)
        self.assertEqual(player.position, (2, 1))
        self.assertEqual((player.moves_remaining, player.attacks_remaining), (0, 0))
        self.assertEqual(env.turn_number, 0)

    def test_ranged_unit_can_move_then_shoot_but_cannot_attack_twice(self):
        env = self.make_env(unit_types=('archer',), city_heals=False)
        player = env.units[0]
        player.x, player.y = 1, 1
        enemy, _ = env.spawn_unit(env.city, 'warrior')
        enemy.x, enemy.y = 4, 1
        env.step_unit(0, 'E')
        self.assertIn(COMMANDS.index('SHOOT'), env.valid_actions())
        with patch('production_game.attack', return_value=(15, 0)) as combat:
            env.step_unit(0, 'SHOOT')
            env.step_unit(0, 'SHOOT')
        combat.assert_called_once()
        self.assertEqual(enemy.hp, 85)
        self.assertEqual(player.hp, 100)
        self.assertEqual((player.moves_remaining, player.attacks_remaining), (0, 0))
        self.assertNotIn(COMMANDS.index('SHOOT'), env.valid_actions())

    def test_surviving_melee_attacker_advances_into_defeated_units_tile(self):
        env = self.make_env()
        player = env.units[0]
        player.x, player.y = 2, 2
        enemy, _ = env.spawn_unit(env.city, 'warrior')
        enemy.x, enemy.y = 3, 2
        enemy.hp = 1
        with patch('production_game.attack', return_value=(10, 0)):
            env.step_unit(0, 'E')
        self.assertFalse(enemy.alive)
        self.assertEqual(player.position, (3, 2))
        self.assertEqual(player.moves_remaining, 0)

    def test_direct_unit_move_and_shoot_helpers_share_the_command_budget(self):
        env = self.make_env(unit_types=('archer',))
        player = env.units[0]
        player.x, player.y = 1, 1
        enemy, _ = env.spawn_unit(env.city, 'warrior')
        enemy.x, enemy.y = 4, 1
        player.move(1, 0)
        self.assertEqual(player.moves_remaining, 1)
        with patch('production_game.attack', return_value=(15, 0)) as combat:
            env.shoot(player)
            player.move(1, 0)
            env.shoot(player)
        combat.assert_called_once()
        self.assertEqual(player.position, (2, 1))
        self.assertEqual(enemy.hp, 85)
        self.assertEqual((player.moves_remaining, player.attacks_remaining), (0, 0))
        self.assertEqual(env.turn_number, 0)
        self.assertEqual([city.queue[0].progress for city in env.cities], [0, 0])

    def test_capture_through_unit_move_finalizes_terminal_state_immediately(self):
        env = self.make_env(city_heals=False)
        player = env.units[0]
        player.x, player.y = 3, 4
        env.city.hp = 1
        with patch('production_game.attack', return_value=(10, 0)):
            player.move(1, 0)
        self.assertTrue(env._done)
        self.assertEqual(env.last_info['outcome'], 'win')
        self.assertIsNone(env.active_owner)
        self.assertEqual(player.position, env.city.position)
        self.assertEqual((player.moves_remaining, player.attacks_remaining), (0, 0))
        with self.assertRaises(ValueError):
            env.player_city.queue_unit('archer')
        before = env.get_observation()
        player.move(-1, 0)
        env.shoot(player)
        self.assertEqual(env.get_observation(), before)
        self.assertEqual(env.end_turn(), (before, 0.0, True))

    def test_enemy_uses_same_movement_budget_and_forest_costs(self):
        for terrain, expected_distance in [('GRASSLAND', 2), ('FOREST', 1)]:
            with self.subTest(terrain=terrain):
                env = self.make_env()
                env.units[0].x, env.units[0].y = 7, 7
                enemy, _ = env.spawn_unit(env.city, 'warrior')
                enemy.x, enemy.y = 4, 2
                for cell in env.map.grid[enemy.position].get_neighbors(env.map.grid):
                    cell.set_terrain(terrain)
                before = enemy.position
                env.end_turn()
                self.assertEqual(hex_distance(before, enemy.position), expected_distance)
                self.assertEqual(enemy.moves_remaining, 0)

    def test_enemy_attacks_at_most_once_per_turn(self):
        env = self.make_env()
        player = env.units[0]
        player.x, player.y = 2, 2
        enemy, _ = env.spawn_unit(env.city, 'warrior')
        enemy.x, enemy.y = 3, 2
        with patch('production_game.attack', return_value=(10, 0)) as combat:
            env.end_turn()
        combat.assert_called_once()
        self.assertEqual(player.hp, 90)
        self.assertEqual((enemy.moves_remaining, enemy.attacks_remaining), (0, 0))

    def test_end_turn_action_and_observation_work_without_a_living_army(self):
        env = self.make_env()
        env.units.clear()
        self.assertIn(COMMANDS.index('END_TURN'), env.valid_actions())
        env.player_city.queue[0].progress = 39
        state, reward, done = env.step(COMMANDS.index('END_TURN'))
        self.assertFalse(done)
        self.assertEqual(reward, 0)
        self.assertEqual(state['schema'], 'ml_civ6.production.v6')
        self.assertEqual(state['turn'], 1)
        self.assertEqual(state['units'][0]['moves_remaining'], 2)
        self.assertEqual(state['units'][0]['max_moves'], 2)
        self.assertEqual(state['units'][0]['attacks_remaining'], 1)
        json.dumps(state, allow_nan=False)

    def test_initial_units_are_usable_and_basic_units_and_builders_can_be_built(self):
        env = self.make_env(unit_types=('archer',))
        self.assertEqual(env.units[0].unit_type, 'archer')
        self.assertEqual(env.units[0].attacks_remaining, 1)
        for kind in UNIT_SPECS:
            with self.subTest(kind=kind):
                self.assertEqual(env.unit_unlocked(kind), kind in ('warrior', 'slinger', 'builder'))
        before = env.get_observation()
        for kind in ('archer', 'spearman', 'heavy_chariot', 'battering_ram'):
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                env.player_city.queue_unit(kind)
        self.assertEqual(env.get_observation(), before)
        self.assertEqual(env.player_research.completed, set())

    def test_research_advances_once_only_when_the_player_ends_the_turn(self):
        env = self.make_env()
        unit = env.units[0]
        unit.x, unit.y = 1, 1
        env.select_research('animal_husbandry')
        env.step_unit(0, 'E')
        env.step_unit(0, 'SPACE')
        env.player_city.queue_unit('slinger')
        env.player_city.cancel_last()
        for _ in range(3):
            env.get_observation()
        self.assertEqual(env.player_research.progress['animal_husbandry'], 0)
        self.assertEqual(env.enemy_research.progress['mining'], 0)
        self.assertEqual(env.turn_number, 0)
        env.end_turn()
        self.assertAlmostEqual(env.player_research.progress['animal_husbandry'], 2.7)
        self.assertAlmostEqual(env.enemy_research.progress['mining'], 2.7)
        self.assertEqual(env.player_research.progress['mining'], 0)
        env.end_turn()
        self.assertAlmostEqual(env.player_research.progress['animal_husbandry'], 5.4)
        self.assertAlmostEqual(env.enemy_research.progress['mining'], 5.4)

    def test_invalid_research_choices_leave_selection_and_progress_unchanged(self):
        env = self.make_env()
        env.end_turn()
        before = env.get_observation()
        for technology in ('archery', 'bronze_working', 'the_wheel', 'masonry', 'unknown', None, True):
            with self.subTest(technology=technology), self.assertRaises(ValueError):
                env.select_research(technology)
            self.assertEqual(env.get_observation(), before)
        env.active_owner = constants.DEFENDER_OWNER
        before = env.get_observation()
        with self.assertRaises((RuntimeError, ValueError)):
            env.select_research('animal_husbandry')
        self.assertEqual(env.get_observation(), before)

    def test_switching_research_preserves_work_and_each_side_has_its_own_state(self):
        env = self.make_env()
        self.assertIs(env.research_for(constants.PLAYER_OWNER), env.player_research)
        self.assertIs(env.research_for(constants.DEFENDER_OWNER), env.enemy_research)
        self.assertIsNot(env.player_research, env.enemy_research)
        env.end_turn()
        env.select_research('animal_husbandry')
        env.end_turn()
        env.select_research('mining')
        self.assertAlmostEqual(env.player_research.progress['mining'], 2.7)
        self.assertAlmostEqual(env.player_research.progress['animal_husbandry'], 2.7)
        self.assertAlmostEqual(env.enemy_research.progress['mining'], 5.4)
        self.assertEqual(env.enemy_research.progress['animal_husbandry'], 0)
        env.end_turn()
        self.assertAlmostEqual(env.player_research.progress['mining'], 5.4)
        self.assertAlmostEqual(env.player_research.progress['animal_husbandry'], 2.7)
        self.assertAlmostEqual(env.enemy_research.progress['mining'], 8.1)

    def test_researching_animal_husbandry_then_archery_unlocks_archer_production(self):
        env = self.make_env()
        env.select_research('animal_husbandry')
        for _ in range(40):
            if 'animal_husbandry' in env.player_research.completed:
                break
            self.research_turn(env)
        self.assertIn('animal_husbandry', env.player_research.completed)
        self.assertIn('archery', env.player_research.available_technologies())
        self.assertFalse(env.unit_unlocked('archer'))
        env.select_research('archery')
        for _ in range(40):
            needed = TECHNOLOGIES['archery'].cost - env.player_research.progress['archery'] - env.player_research.overflow
            if needed <= env.science_per_turn(constants.PLAYER_OWNER):
                break
            self.research_turn(env)
        with self.assertRaises(ValueError):
            env.player_city.queue_unit('archer')
        self.assertLess(env.player_research.progress['archery'], TECHNOLOGIES['archery'].cost)
        self.research_turn(env)
        self.assertIn('archery', env.player_research.completed)
        self.assertTrue(env.unit_unlocked('archer'))
        env.player_city.queue_unit('archer')
        self.assertEqual(env.player_city.queue[-1].unit_type, 'archer')
        self.assertFalse(env.unit_unlocked('spearman'))
        with self.assertRaises(ValueError):
            env.select_research('archery')

    def test_each_technology_unlocks_its_unit_at_completion_for_its_owner_only(self):
        requirements = {'archer': 'archery', 'spearman': 'bronze_working',
                        'heavy_chariot': 'the_wheel', 'battering_ram': 'masonry'}
        for kind, technology in requirements.items():
            with self.subTest(kind=kind):
                env = self.make_env()
                spec = TECHNOLOGIES[technology]
                env.player_research.completed.update(spec.prerequisites)
                env.select_research(technology)
                env.player_research.progress[technology] = spec.cost - env.science_per_turn(constants.PLAYER_OWNER)
                self.assertFalse(env.unit_unlocked(kind))
                env.end_turn()
                self.assertTrue(env.unit_unlocked(kind))
                self.assertFalse(env.unit_unlocked(kind, constants.DEFENDER_OWNER))
                self.assertIn(technology, env.player_research.completed)
                self.assertNotEqual(env.player_research.current, technology)
                self.assertIn(env.player_research.current, env.player_research.available_technologies())
                env.player_city.queue_unit(kind)

    def test_science_income_uses_only_the_owners_current_tile_yields(self):
        env = self.make_env()
        own_tile = next(cell for cell in env.map.grid.values()
                        if cell.owner == constants.PLAYER_OWNER and cell.index != env.player_city.position)
        enemy_tile = next(cell for cell in env.map.grid.values()
                          if cell.owner == constants.DEFENDER_OWNER and cell.index != env.city.position)
        own_tile.set_terrain('FOREST')
        with patch.dict('class_hex.TERRAIN_YIELDS', FOREST=(2, 1, 0, 3, 0, 0)):
            self.assertAlmostEqual(env.science_per_turn(constants.PLAYER_OWNER), 5.7)
            self.assertAlmostEqual(env.science_per_turn(constants.DEFENDER_OWNER), 2.7)
            enemy_tile.set_terrain('FOREST')
            env.end_turn()
            self.assertAlmostEqual(env.player_research.progress['mining'], 5.7)
            self.assertAlmostEqual(env.enemy_research.progress['mining'], 5.7)
            own_tile.owner = None
            self.assertAlmostEqual(env.science_per_turn(constants.PLAYER_OWNER), 2.7)
            self.assertAlmostEqual(env.science_per_turn(constants.DEFENDER_OWNER), 5.7)

    def test_locked_units_cannot_bypass_research_through_production_or_deployment(self):
        env = self.make_env()
        city = env.player_city
        city.queue = [ProductionOrder('archer', progress=10)]
        before_count = len(env.units)
        city.produce()
        self.assertEqual(city.queue[0].progress, 10)
        self.assertEqual(len(env.units), before_count)
        unit, reason = env.spawn_unit(city, 'archer')
        self.assertIsNone(unit)
        self.assertTrue(reason)
        self.assertEqual(len(env.units), before_count)
        city.queue[0].progress = UNIT_SPECS['archer'].production_cost
        city.produce()
        self.assertEqual(len(env.units), before_count)
        self.assertEqual(city.queue[0].unit_type, 'archer')

    def test_research_reset_and_terminal_guards_preserve_observation_contract(self):
        env = self.make_env(city_heals=False)
        initial = env.get_observation()
        env.select_research('animal_husbandry')
        env.end_turn()
        self.assertNotEqual(env.get_observation(), initial)
        self.assertEqual(env.reset(seed=7), initial)
        player = env.units[0]
        player.x, player.y = 3, 4
        env.city.hp = 1
        with patch('production_game.attack', return_value=(10, 0)):
            _, _, done = env.step_unit(0, 'E')
        self.assertTrue(done)
        before = env.get_observation()
        with self.assertRaises((RuntimeError, ValueError)):
            env.select_research('animal_husbandry')
        self.assertEqual(env.end_turn(), (before, 0.0, True))
        self.assertEqual(env.get_observation(), before)
        self.assertEqual(env.player_research.progress['mining'], 0)
        self.assertEqual(env.enemy_research.progress['mining'], 0)
        self.assertEqual(before['schema'], 'ml_civ6.production.v6')
        json.dumps(before, allow_nan=False)

    def test_research_observations_and_completion_events_match_live_unlocks(self):
        env = self.make_env()
        for _ in range(4):
            state, _, _ = env.end_turn()
        player = state['research'][constants.PLAYER_OWNER]
        self.assertEqual(player['current'], 'mining')
        self.assertAlmostEqual(player['progress'], 10.8)
        self.assertEqual(player['cost'], 25)
        self.assertAlmostEqual(player['science_per_turn'], 2.7)
        self.assertEqual(player['turns_remaining'], 6)
        self.assertEqual(player['unlocked_units'], ['warrior', 'slinger', 'builder'])
        player['progress_by_technology']['mining'] = 999
        player['completed'].append('archery')
        player['unlocked_units'].append('archer')
        self.assertAlmostEqual(env.player_research.progress['mining'], 10.8)
        self.assertFalse(env.unit_unlocked('archer'))
        for _ in range(20):
            state, _, _ = env.end_turn()
            if 'mining' in env.player_research.completed:
                break
        self.assertIn('mining', state['research'][constants.PLAYER_OWNER]['completed'])
        self.assertNotEqual(state['research'][constants.PLAYER_OWNER]['current'], 'mining')
        events = [event for event in env.last_info['events'] if event['type'] == 'technology_researched']
        self.assertEqual({event['owner'] for event in events},
                         {constants.PLAYER_OWNER, constants.DEFENDER_OWNER})
        self.assertEqual([event['technology'] for event in events], ['mining', 'mining'])
        self.assertTrue(all(event['unlocked_units'] == [] for event in events))
        json.dumps(state, allow_nan=False)

    def test_enemy_research_unlocks_better_production_without_unlocking_player_units(self):
        env = self.make_env()
        for _ in range(60):
            if 'bronze_working' in env.enemy_research.completed:
                break
            self.research_turn(env)
        self.assertIn('bronze_working', env.enemy_research.completed)
        self.assertTrue(env.unit_unlocked('spearman', constants.DEFENDER_OWNER))
        self.assertFalse(env.unit_unlocked('spearman'))
        # A worker already exists, so the next choice exercises the military
        # research upgrade rather than the new domestic builder priority.
        worker, reason = env.spawn_unit(env.city, 'builder')
        self.assertIsNone(reason)
        self.assertIsNotNone(worker)
        env.city.cancel_last()
        env.end_turn()
        self.assertEqual(env.city.queue[0].unit_type, 'spearman')
        self.assertEqual(env.city.queue[0].progress, env.city.production_per_turn)

    def test_tiny_dense_maps_have_reachable_distinct_city_sites(self):
        for seed in range(15):
            env = ProductionGame(config=GameConfig(width=3, height=3, unit_count=4, mountain_density=.7),
                                 terrain_profile='legacy')
            self.addCleanup(env.close)
            env.reset(seed=seed)
            self.assertNotEqual(env.player_city.position, env.city.position)
            self.assertIn(env.player_city.position, env.map.reachable(env.city.position))
            self.assertNotIn(env.player_city.position, {unit.position for unit in env.units})


if __name__ == '__main__':
    unittest.main()
