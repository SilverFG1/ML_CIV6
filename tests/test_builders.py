"""Builder orders develop tiles without bypassing turns, ownership or research."""

import json
import unittest
from unittest.mock import patch

import constants
from game import GameConfig, UNIT_TYPES, hex_distance
from production_game import COMMANDS, MAX_ARMY, PRODUCTION_UNIT_TYPES, ProductionGame
from land_development import RESOURCE_SPECS, resource_allowed


class BuilderTests(unittest.TestCase):
    def make_env(self, **config):
        config.setdefault('unit_count', 1)
        env = ProductionGame(config=GameConfig(**config), terrain_profile='legacy')
        env.reset(seed=7)
        self.addCleanup(env.close)
        for city in env.cities:
            city.cancel_last()
        # Give domestic fixtures enough owned sites for three distinct builds.
        env.map.claim_territory(env.player_city.position, constants.PLAYER_OWNER, radius=2)
        centers = {city.position for city in env.cities}
        remote = max((position for position in env.map.grid if position not in centers),
                     key=lambda position: hex_distance(position, env.player_city.position))
        env.units[0].x, env.units[0].y = remote
        return env

    def owned_site(self, env, owner=constants.PLAYER_OWNER, exclude=()):
        city = env.player_city if owner == constants.PLAYER_OWNER else env.city
        centers = {other.position for other in env.cities}
        return next(cell for cell in env.map.grid.values()
                    if cell.owner == owner and cell.index not in centers and cell.index not in exclude
                    and hex_distance(cell.index, city.position) <= 3 and not cell.block_path)

    def builder(self, env, owner=constants.PLAYER_OWNER, site=None):
        city = env.player_city if owner == constants.PLAYER_OWNER else env.city
        unit, reason = env.spawn_unit(city, 'builder')
        self.assertIsNone(reason)
        self.assertIsNotNone(unit)
        site = self.owned_site(env, owner) if site is None else site
        unit.x, unit.y = site.index
        env._start_army_turn(owner)
        return unit, site

    def index(self, env, unit):
        return env.units.index(unit)

    def quiet_turn(self, env):
        env.city.cancel_last()
        return env.end_turn()

    def option(self, env, unit, command):
        return next(option for option in env.unit_builder_actions(self.index(env, unit))
                    if option['command'] == command)

    def test_builder_prices_follow_completed_and_earlier_queued_copies(self):
        env = self.make_env()
        city = env.player_city
        for _ in range(3):
            city.queue_unit('builder')
        self.assertEqual([order.cost for order in city.queue], [50, 54, 58])
        city.cancel_last()
        city.queue_unit('builder')
        self.assertEqual([order.cost for order in city.queue], [50, 54, 58])
        city.queue[0].progress = 50
        city.produce()
        self.assertEqual(env.units[-1].unit_type, 'builder')
        self.assertEqual(env.units[-1].build_charges, 3)
        self.assertEqual([order.cost for order in city.queue], [54, 58])
        city.queue_unit('builder')
        self.assertEqual([order.cost for order in city.queue], [54, 58, 62])
        self.assertEqual(env.turn_number, 0)

    def test_builder_is_a_production_civilian_and_not_a_training_unit(self):
        self.assertIn('builder', PRODUCTION_UNIT_TYPES)
        self.assertNotIn('builder', UNIT_TYPES)
        with self.assertRaises(ValueError):
            GameConfig(unit_count=1, unit_types=('builder',))
        env = self.make_env()
        unit, _ = self.builder(env)
        self.assertTrue(unit.civilian)
        self.assertFalse(unit.ranged)
        self.assertEqual(unit.attacks_remaining, 0)
        unit.x, unit.y = 3, 4
        before = (env.city.hp, unit.build_charges, unit.moves_remaining)
        self.assertNotIn(COMMANDS.index('E'), env.valid_actions(self.index(env, unit)))
        self.assertNotIn(COMMANDS.index('SHOOT'), env.valid_actions(self.index(env, unit)))
        env.step_unit(self.index(env, unit), 'E')
        self.assertEqual((env.city.hp, unit.build_charges, unit.moves_remaining), before)

    def test_farm_spends_one_charge_and_remaining_movement_without_advancing_world(self):
        env = self.make_env()
        unit, site = self.builder(env)
        site.set_terrain('TERRAIN_GRASS')
        env.toggle_worked_tile(site.index)
        before_food = env.player_city.food_stockpile
        before_research = dict(env.player_research.progress)
        self.assertTrue(self.option(env, unit, 'BUILD_FARM')['legal'])
        self.assertIn(COMMANDS.index('BUILD_FARM'), env.valid_actions(self.index(env, unit)))
        env.step_unit(self.index(env, unit), 'BUILD_FARM')
        self.assertEqual(site.improvement_type, 'farm')
        self.assertEqual((unit.build_charges, unit.moves_remaining), (2, 0))
        self.assertEqual(env.player_city.food_surplus, 3)
        self.assertEqual(env.player_city.food_stockpile, before_food)
        self.assertEqual(env.player_research.progress, before_research)
        self.assertEqual(env.turn_number, 0)
        env.step_unit(self.index(env, unit), 'BUILD_FARM')
        self.assertEqual(unit.build_charges, 2)
        self.quiet_turn(env)
        self.assertEqual(env.player_city.food_stockpile, 3)

    def test_locked_foreign_center_and_exhausted_orders_preserve_charges_and_tiles(self):
        env = self.make_env()
        unit, site = self.builder(env)
        site.set_terrain('TERRAIN_GRASS_HILLS')
        before = env.get_observation()
        option = self.option(env, unit, 'BUILD_MINE')
        self.assertFalse(option['legal'])
        self.assertTrue(option['reason'])
        env.step_unit(self.index(env, unit), 'BUILD_MINE')
        self.assertEqual(env.get_observation(), before)
        env.player_research.completed.add('mining')
        site.owner = constants.DEFENDER_OWNER
        self.assertFalse(self.option(env, unit, 'BUILD_MINE')['legal'])
        env.step_unit(self.index(env, unit), 'BUILD_MINE')
        self.assertIsNone(site.improvement_type)
        self.assertEqual((unit.build_charges, unit.moves_remaining), (3, 2))
        unit.x, unit.y = env.player_city.position
        self.assertFalse(self.option(env, unit, 'BUILD_FARM')['legal'])
        unit.x, unit.y = site.index
        site.owner = constants.PLAYER_OWNER
        unit.moves_remaining = 0
        self.assertFalse(self.option(env, unit, 'BUILD_MINE')['legal'])
        env.step_unit(self.index(env, unit), 'BUILD_MINE')
        self.assertEqual(unit.build_charges, 3)
        self.assertIsNone(site.improvement_type)

    def test_last_charge_expends_builder_without_ending_the_battle(self):
        env = self.make_env()
        unit, first = self.builder(env)
        sites = [first]
        for _ in range(2):
            sites.append(self.owned_site(env, exclude=[cell.index for cell in sites]))
        env.units[0].death_unit()
        for index, site in enumerate(sites):
            site.set_terrain('TERRAIN_GRASS')
            unit.x, unit.y = site.index
            env.step_unit(self.index(env, unit), 'BUILD_FARM')
            self.assertEqual(unit.build_charges, 2 - index)
            if index < 2:
                self.quiet_turn(env)
        self.assertFalse(unit.alive)
        self.assertEqual(unit.status, 'expended')
        self.assertFalse(env._done)
        self.assertTrue(env.player_city.alive)
        self.assertTrue(all(cell.improvement_type == 'farm' for cell in sites))

    def test_revealing_iron_changes_owner_income_and_connected_access_only_after_technology(self):
        env = self.make_env()
        unit, site = self.builder(env)
        site.set_terrain('TERRAIN_GRASS_HILLS')
        site.set_resource('RESOURCE_IRON')
        env.toggle_worked_tile(site.index)
        env.player_research.completed.add('mining')
        env.enemy_research.completed.add('bronze_working')
        self.assertIsNone(env.visible_resource(site))
        self.assertEqual(env.tile_yields(site)['science'], 0)
        self.assertNotIn('RESOURCE_IRON', env.connected_resources(constants.PLAYER_OWNER))
        self.assertTrue(self.option(env, unit, 'BUILD_MINE')['legal'])
        env.step_unit(self.index(env, unit), 'BUILD_MINE')
        self.assertEqual(site.improvement_type, 'mine')
        self.assertNotIn('RESOURCE_IRON', env.connected_resources(constants.PLAYER_OWNER))
        state = env.get_observation()
        tile = next(tile for tile in state['tiles'] if tile['position'] == list(site.index))
        self.assertIsNone(tile['resource_type'])
        self.assertEqual(tile['yields']['science'], 0)
        self.assertAlmostEqual(env.player_city.science_per_turn, 2.7)
        env.player_research.completed.add('bronze_working')
        self.assertEqual(env.visible_resource(site), 'RESOURCE_IRON')
        self.assertEqual(env.tile_yields(site)['science'], 1)
        self.assertAlmostEqual(env.player_city.science_per_turn, 3.7)
        self.assertEqual(env.connected_resources(constants.PLAYER_OWNER)['RESOURCE_IRON'], 1)
        # Access comes from the owned improvement, rather than citizen work.
        env.toggle_worked_tile(site.index)
        other = self.owned_site(env, exclude=(site.index,))
        env.toggle_worked_tile(other.index)
        self.assertNotIn(site.index, env.player_city.worked_tiles)
        self.assertEqual(env.connected_resources(constants.PLAYER_OWNER)['RESOURCE_IRON'], 1)

    def test_same_improvement_and_mismatched_visible_resource_are_rejected(self):
        env = self.make_env()
        unit, site = self.builder(env)
        site.set_terrain('TERRAIN_PLAINS')
        site.set_resource('RESOURCE_HORSES')
        env.player_research.completed.add('animal_husbandry')
        self.assertFalse(self.option(env, unit, 'BUILD_FARM')['legal'])
        env.step_unit(self.index(env, unit), 'BUILD_PASTURE')
        self.assertEqual(site.improvement_type, 'pasture')
        self.quiet_turn(env)
        before = (unit.build_charges, unit.moves_remaining, env.get_observation())
        self.assertFalse(self.option(env, unit, 'BUILD_PASTURE')['legal'])
        env.step_unit(self.index(env, unit), 'BUILD_PASTURE')
        self.assertEqual((unit.build_charges, unit.moves_remaining, env.get_observation()), before)

    def test_camp_preserves_forest_without_requiring_wood_clearing_technology(self):
        env = self.make_env()
        unit, site = self.builder(env)
        site.set_terrain('TERRAIN_GRASS', 'FEATURE_FOREST')
        site.set_resource('RESOURCE_DEER')
        env.player_research.completed.add('animal_husbandry')
        self.assertNotIn('mining', env.player_research.completed)
        self.assertTrue(self.option(env, unit, 'BUILD_CAMP')['legal'])
        env.step_unit(self.index(env, unit), 'BUILD_CAMP')
        self.assertEqual(site.feature_type, 'FEATURE_FOREST')
        self.assertEqual(site.improvement_type, 'camp')
        self.assertEqual((env.tile_yields(site)['food'], env.tile_yields(site)['production'],
                          env.tile_yields(site)['gold']), (2, 2, 1))

    def test_clearing_woods_banks_production_without_a_free_turn_tick(self):
        env = self.make_env()
        unit, site = self.builder(env)
        site.set_terrain('TERRAIN_GRASS', 'FEATURE_FOREST')
        env.player_city.queue_unit('warrior')
        self.assertFalse(self.option(env, unit, 'CLEAR_FEATURE')['legal'])
        env.player_research.completed.add('mining')
        env.step_unit(self.index(env, unit), 'CLEAR_FEATURE')
        self.assertIsNone(site.feature_type)
        self.assertEqual((unit.build_charges, unit.moves_remaining), (2, 0))
        self.assertEqual(env.player_city.overflow, 20)
        self.assertEqual(env.player_city.queue[0].progress, 0)
        self.assertEqual(env.turn_number, 0)
        self.quiet_turn(env)
        self.assertEqual(env.player_city.queue[0].progress, 23)
        self.assertEqual(env.player_city.overflow, 0)

    def test_chop_bank_survives_a_completed_build_waiting_for_an_army_slot(self):
        env = self.make_env()
        worker, site = self.builder(env)
        site.set_terrain('TERRAIN_GRASS', 'FEATURE_FOREST')
        env.player_research.completed.add('mining')
        while sum(unit.alive for unit in env.units) < MAX_ARMY:
            unit, reason = env.spawn_unit(env.player_city, 'warrior')
            self.assertIsNone(reason)
            free = next(position for position in env.map.grid
                        if env.occupant(position) is None and position != site.index)
            unit.x, unit.y = free
        city = env.player_city
        city.queue_unit('warrior')
        city.queue_unit('slinger')
        city.queue[0].progress = 40
        city.produce()
        self.assertIn('army limit', city.production_status)

        env.step_unit(self.index(env, worker), 'CLEAR_FEATURE')
        self.assertEqual(city.overflow, 20)
        self.assertEqual(city.queue[0].progress, 40)
        city.produce()
        self.assertIn('army limit', city.production_status)
        self.assertEqual(city.overflow, 20)
        env.units[-1].death_unit()
        city.produce()
        self.assertEqual(city.queue[0].unit_type, 'slinger')
        self.assertEqual(city.overflow, 20)
        self.assertEqual(city.queue[0].progress, 0)

        rate = city.production_per_turn
        city.produce()
        self.assertEqual(city.queue[0].progress, 20 + rate)
        self.assertEqual(city.overflow, 0)
        city.produce()
        self.assertEqual(city.queue[0].progress, 20 + 2 * rate)

    def test_harvesting_bonus_resource_banks_food_and_defers_growth(self):
        env = self.make_env()
        unit, site = self.builder(env)
        site.set_terrain('TERRAIN_PLAINS')
        site.set_resource('RESOURCE_WHEAT')
        env.player_research.completed.update(('pottery', 'irrigation', 'mining', 'animal_husbandry'))
        harvest = RESOURCE_SPECS['RESOURCE_WHEAT']['harvest']
        self.assertIsNotNone(harvest)
        self.assertTrue(self.option(env, unit, 'HARVEST_RESOURCE')['legal'])
        env.step_unit(self.index(env, unit), 'HARVEST_RESOURCE')
        self.assertIsNone(site.resource_type)
        self.assertEqual(env.player_city.food_stockpile, harvest['yields'].get('food', 0))
        self.assertEqual(env.player_city.population, 1)
        self.assertEqual(env.turn_number, 0)
        self.assertEqual((unit.build_charges, unit.moves_remaining), (2, 0))
        self.quiet_turn(env)
        self.assertEqual(env.player_city.population, 2)

    def test_gold_only_harvest_is_rejected_without_destroying_the_resource(self):
        env = self.make_env()
        unit, site = self.builder(env)
        site.set_terrain('TERRAIN_GRASS_HILLS')
        site.set_resource('RESOURCE_COPPER')
        env.player_research.completed.add('mining')
        before = env.get_observation()
        option = self.option(env, unit, 'HARVEST_RESOURCE')
        self.assertFalse(option['legal'])
        self.assertTrue(option['reason'])
        env.step_unit(self.index(env, unit), 'HARVEST_RESOURCE')
        self.assertEqual(env.get_observation(), before)
        self.assertEqual((site.resource_type, unit.build_charges, unit.moves_remaining),
                         ('RESOURCE_COPPER', 3, 2))

    def test_opponent_resource_access_snapshot_does_not_reveal_unknown_iron(self):
        env = self.make_env()
        site = self.owned_site(env, constants.DEFENDER_OWNER)
        site.set_terrain('TERRAIN_GRASS_HILLS')
        site.set_resource('RESOURCE_IRON')
        env.enemy_research.completed.update(('mining', 'bronze_working'))
        site.set_improvement('mine', completed_technologies=env.enemy_research.completed)
        self.assertEqual(env.connected_resources(constants.DEFENDER_OWNER)['RESOURCE_IRON'], 1)
        state = env.get_observation()
        self.assertNotIn('RESOURCE_IRON', state['connected_resources'][constants.DEFENDER_OWNER])
        tile = next(tile for tile in state['tiles'] if tile['position'] == list(site.index))
        self.assertIsNone(tile['resource_type'])
        self.assertEqual(tile['yields']['science'], 0)
        env.player_research.completed.add('bronze_working')
        state = env.get_observation()
        self.assertEqual(state['connected_resources'][constants.DEFENDER_OWNER]['RESOURCE_IRON'], 1)
        tile = next(tile for tile in state['tiles'] if tile['position'] == list(site.index))
        self.assertEqual(tile['resource_type'], 'RESOURCE_IRON')
        self.assertEqual(tile['yields']['science'], 1)

    def test_sailing_enables_builder_coast_work_but_not_ocean_or_military_embarkation(self):
        env = self.make_env()
        unit, _ = self.builder(env)
        # This controlled pair is within the player's initial expansion fixture.
        origin = env.player_city.position
        land = next(cell for cell in env.map.grid[origin].get_neighbors(env.map.grid)
                    if cell.index not in {other.position for other in env.cities})
        destinations = [cell for cell in land.get_neighbors(env.map.grid)
                        if cell.index not in {other.position for other in env.cities}]
        water = next(cell for cell in destinations if cell.index != origin)
        for cell in (land, water):
            cell.owner = constants.PLAYER_OWNER
        land.set_terrain('TERRAIN_GRASS')
        water.set_terrain('TERRAIN_COAST')
        water.set_resource('RESOURCE_FISH')
        unit.x, unit.y = land.index
        direction = next(direction for direction in constants.DIRECTIONS[:-1]
                         if (unit.x + constants.movement_delta(direction, unit.y)[0],
                             unit.y + constants.movement_delta(direction, unit.y)[1]) == water.index)
        self.assertNotIn(COMMANDS.index(direction), env.valid_actions(self.index(env, unit)))
        env.player_research.completed.add('sailing')
        self.assertIn(COMMANDS.index(direction), env.valid_actions(self.index(env, unit)))
        env.step_unit(self.index(env, unit), direction)
        self.assertEqual(unit.position, water.index)
        self.assertEqual(unit.moves_remaining, 1)
        self.assertTrue(self.option(env, unit, 'BUILD_FISHING_BOATS')['legal'])
        env.step_unit(self.index(env, unit), 'BUILD_FISHING_BOATS')
        self.assertEqual(water.improvement_type, 'fishing_boats')
        self.assertEqual(env.tile_yields(water)['food'], 3)
        water.set_terrain('TERRAIN_OCEAN')
        unit.x, unit.y = land.index
        env._start_army_turn(constants.PLAYER_OWNER)
        self.assertNotIn(COMMANDS.index(direction), env.valid_actions(self.index(env, unit)))
        water.set_terrain('TERRAIN_COAST')
        env.units[0].x, env.units[0].y = land.index
        self.assertNotIn(COMMANDS.index(direction), env.valid_actions(0))

    def test_melee_capture_transfers_builder_and_charges_without_combat_or_extra_copy_cost(self):
        env = self.make_env()
        warrior = env.units[0]
        warrior.x, warrior.y = 2, 2
        worker, _ = self.builder(env, constants.DEFENDER_OWNER)
        worker.x, worker.y = 3, 2
        worker.build_charges = 2
        with patch('production_game.attack') as combat:
            env.step_unit(0, 'E')
        combat.assert_not_called()
        self.assertEqual(worker.owner, constants.PLAYER_OWNER)
        self.assertIn(worker, env.units)
        self.assertNotIn(worker, env.enemy_units)
        self.assertEqual((worker.build_charges, worker.moves_remaining), (2, 0))
        self.assertEqual(warrior.position, (2, 2))
        self.assertEqual((warrior.moves_remaining, warrior.attacks_remaining), (0, 0))
        env.player_city.queue_unit('builder')
        self.assertEqual(env.player_city.queue[-1].cost, 50)

    def test_ranged_attack_kills_builder_instead_of_capturing_it(self):
        env = self.make_env(unit_types=('archer',))
        archer = env.units[0]
        archer.x, archer.y = 2, 2
        worker, _ = self.builder(env, constants.DEFENDER_OWNER)
        worker.x, worker.y = 3, 2
        with patch('production_game.attack', return_value=(100, 0)) as combat:
            env.step_unit(0, 'SHOOT')
        combat.assert_called_once()
        self.assertFalse(worker.alive)
        self.assertEqual(worker.owner, constants.DEFENDER_OWNER)
        self.assertNotIn(worker, env.units)
        self.assertFalse(env._done)

    def test_enemy_builder_uses_an_owned_tile_and_spends_only_one_charge_per_turn(self):
        env = self.make_env()
        worker, site = self.builder(env, constants.DEFENDER_OWNER)
        site.set_terrain('TERRAIN_GRASS')
        env.end_turn()
        self.assertEqual(site.improvement_type, 'farm')
        self.assertEqual((worker.build_charges, worker.moves_remaining), (2, 0))
        self.assertEqual(site.owner, constants.DEFENDER_OWNER)
        self.assertEqual(env.turn_number, 1)

    def test_three_adjacent_civilian_builders_do_not_prevent_city_healing(self):
        env = self.make_env(city_heals=True)
        centers = {city.position for city in env.cities}
        remote = max((position for position in env.map.grid if position not in centers),
                     key=lambda position: hex_distance(position, env.city.position))
        env.units[0].x, env.units[0].y = remote
        adjacent = [cell for cell in env.map.grid[env.city.position].get_neighbors(env.map.grid)
                    if not cell.block_path and env.occupant(cell.index) is None]
        self.assertGreaterEqual(len(adjacent), 3)
        for site in adjacent[:3]:
            worker, _ = self.builder(env)
            worker.x, worker.y = site.index
        env.city.hp = 50
        env.end_turn()
        self.assertEqual(env.city.hp, 60)
        self.assertEqual(env.turn_number, 1)

    def test_base_resource_generation_is_seeded_and_uses_compatible_noncity_tiles(self):
        signatures = set()
        total_resources = 0
        for seed in (2, 7, 11):
            env = ProductionGame(config=GameConfig(unit_count=1))
            self.addCleanup(env.close)
            state = env.reset(seed=seed)
            centers = {city.position for city in env.cities}
            signature = tuple((cell.resource_type, cell.improvement_type) for cell in env.map.grid.values())
            signatures.add(signature)
            for cell in env.map.grid.values():
                if cell.resource_type is not None:
                    total_resources += 1
                    self.assertNotIn(cell.index, centers)
                    self.assertTrue(resource_allowed(cell.resource_type, cell.terrain_id, cell.feature_type))
            self.assertEqual(env.reset(seed=seed), state)
        self.assertGreater(total_resources, 0)
        self.assertGreater(len(signatures), 1)

    def test_builder_snapshot_is_json_and_reset_and_terminal_orders_are_frozen(self):
        env = self.make_env()
        worker, site = self.builder(env)
        site.set_terrain('TERRAIN_PLAINS')
        site.set_resource('RESOURCE_WHEAT')
        env.step_unit(self.index(env, worker), 'BUILD_FARM')
        state = env.get_observation()
        self.assertEqual(state['schema'], 'ml_civ6.production.v6')
        observed = next(unit for unit in state['units'] if unit['unit_type'] == 'builder')
        self.assertTrue(observed['civilian'])
        self.assertEqual(observed['build_charges'], 2)
        tile = next(tile for tile in state['tiles'] if tile['position'] == list(site.index))
        self.assertEqual(tile['resource_type'], 'RESOURCE_WHEAT')
        self.assertEqual(tile['improvement_type'], 'farm')
        tile['yields']['food'] = 999
        self.assertNotEqual(env.tile_yields(site)['food'], 999)
        json.dumps(state, allow_nan=False)
        warrior = env.units[0]
        warrior.x, warrior.y = 3, 4
        env.city.hp = 1
        with patch('production_game.attack', return_value=(10, 0)):
            env.step_unit(0, 'E')
        self.assertTrue(env._done)
        before = env.get_observation()
        self.assertEqual(env.step_unit(self.index(env, worker), 'BUILD_FARM'), (before, 0.0, True))
        self.assertEqual(env.end_turn(), (before, 0.0, True))
        env.reset(seed=7)
        self.assertFalse(any(unit.unit_type == 'builder' for unit in env.units + env.enemy_units))
        self.assertTrue(all(cell.resource_type is None and cell.improvement_type is None
                            for cell in env.map.grid.values()))


if __name__ == '__main__':
    unittest.main()
