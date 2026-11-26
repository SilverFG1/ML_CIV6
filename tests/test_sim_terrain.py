"""Playable terrain layers use the bundled Base XML reference definitions."""

import unittest
from unittest.mock import patch

from class_hex import (FEATURE_SPECS, FEATURE_VALID_TERRAINS, TERRAIN_CODES,
                       TERRAIN_SPECS, HexCell, HexMap, YIELD_TYPES)


class SimulatorTerrainTests(unittest.TestCase):
    def test_every_base_terrain_identifier_can_be_used_on_a_cell(self):
        expected = {f'TERRAIN_{family}{suffix}' for family in ('GRASS', 'PLAINS', 'DESERT', 'TUNDRA', 'SNOW')
                    for suffix in ('', '_HILLS', '_MOUNTAIN')} | {'TERRAIN_COAST', 'TERRAIN_OCEAN'}
        self.assertEqual(set(TERRAIN_SPECS), expected)
        for identifier in expected:
            with self.subTest(terrain=identifier):
                cell = HexCell((0, 0), identifier)
                self.assertEqual(cell.terrain_id, identifier)
                self.assertIsNone(cell.feature_type)
                self.assertEqual(tuple(cell.yields), YIELD_TYPES)

    def test_land_families_hills_and_mountains_have_distinct_rules(self):
        for family, food, production in [('GRASS', 2, 0), ('PLAINS', 1, 1), ('DESERT', 0, 0),
                                         ('TUNDRA', 1, 0), ('SNOW', 0, 0)]:
            with self.subTest(family=family):
                flat = HexCell((0, 0), family)
                hills = HexCell((0, 0), family + '_HILLS')
                mountain = HexCell((0, 0), family + '_MOUNTAIN')
                self.assertEqual((flat.yields['food'], flat.yields['production']), (food, production))
                self.assertEqual((hills.yields['food'], hills.yields['production']), (food, production + 1))
                self.assertEqual((flat.movement_cost, flat.defense_bonus), (1, 0))
                self.assertEqual((hills.movement_cost, hills.defense_bonus), (2, 3))
                self.assertTrue(flat.is_open_ground)
                self.assertFalse(hills.is_open_ground)
                self.assertTrue(mountain.block_path)
                self.assertTrue(mountain.is_mountain)
                self.assertFalse(any(mountain.yields.values()))

    def test_water_has_yields_but_is_blocked_to_current_land_units(self):
        coast, ocean = HexCell((0, 0), 'coast'), HexCell((0, 0), 'ocean')
        self.assertEqual((coast.yields['food'], coast.yields['gold']), (1, 1))
        self.assertEqual((ocean.yields['food'], ocean.yields['gold']), (1, 0))
        for cell in (coast, ocean):
            self.assertTrue(cell.is_water)
            self.assertTrue(cell.block_path)
            self.assertFalse(cell.static_impassable)
            self.assertFalse(cell.is_open_ground)

    def test_forest_hills_combine_movement_defense_and_yields(self):
        cell = HexCell((0, 0), 'PLAINS_HILLS', feature_type='forest')
        self.assertEqual(cell.rule_key, ('TERRAIN_PLAINS_HILLS', 'FEATURE_FOREST', None, None))
        self.assertEqual((cell.movement_cost, cell.defense_bonus), (3, 6))
        self.assertEqual((cell.yields['food'], cell.yields['production']), (1, 3))
        self.assertIn('Plains Hills', cell.display_name)
        self.assertIn('Forest', cell.display_name)
        self.assertFalse(cell.block_path)
        self.assertFalse(cell.is_open_ground)

    def test_ordinary_feature_effects_are_separate_from_base_terrain(self):
        cases = [('PLAINS', 'jungle', 2, 1, 0, 2, 3),
                 ('GRASSLAND', 'marsh', 3, 0, 0, 2, -2),
                 ('DESERT', 'floodplains', 3, 0, 0, 1, -2),
                 ('DESERT', 'oasis', 3, 0, 1, 1, 0)]
        for terrain, feature, food, production, gold, movement, defense in cases:
            with self.subTest(feature=feature):
                cell = HexCell((0, 0), terrain, feature_type=feature)
                self.assertEqual((cell.yields['food'], cell.yields['production'], cell.yields['gold']),
                                 (food, production, gold))
                self.assertEqual((cell.movement_cost, cell.defense_bonus), (movement, defense))
                self.assertFalse(cell.is_open_ground)
        self.assertTrue(FEATURE_SPECS['FEATURE_OASIS']['adds_fresh_water'])
        ice = HexCell((0, 0), 'COAST', feature_type='ice')
        self.assertTrue(ice.static_impassable)
        self.assertTrue(ice.block_path)

    def test_all_eighteen_features_have_valid_supported_base_terrains(self):
        self.assertEqual(len(FEATURE_SPECS), 18)
        self.assertEqual(set(FEATURE_VALID_TERRAINS), set(FEATURE_SPECS))
        self.assertEqual(sum(spec['natural_wonder'] for spec in FEATURE_SPECS.values()), 12)
        for identifier, valid_terrains in FEATURE_VALID_TERRAINS.items():
            with self.subTest(feature=identifier):
                self.assertTrue(valid_terrains)
                self.assertTrue(valid_terrains <= TERRAIN_SPECS.keys())
                for terrain in valid_terrains:
                    cell = HexCell((0, 0), terrain, feature_type=identifier)
                    self.assertEqual(cell.feature_type, identifier)

    def test_natural_wonder_yields_replace_the_base_terrain_yields(self):
        reef = HexCell((0, 0), 'COAST', feature_type='BARRIER_REEF')
        self.assertEqual((reef.yields['food'], reef.yields['science'], reef.yields['gold']), (3, 2, 0))
        cliffs = HexCell((0, 0), 'PLAINS_HILLS', feature_type='CLIFFS_DOVER')
        self.assertEqual((cliffs.yields['food'], cliffs.yields['production'],
                          cliffs.yields['gold'], cliffs.yields['culture']), (2, 0, 3, 3))
        pantanal = HexCell((0, 0), 'PLAINS', feature_type='PANTANAL')
        self.assertEqual((pantanal.yields['food'], pantanal.yields['production'], pantanal.yields['culture']), (2, 0, 2))
        galapagos = HexCell((0, 0), 'COAST', feature_type='GALAPAGOS')
        self.assertFalse(any(galapagos.yields.values()))
        self.assertTrue(galapagos.static_impassable)

    def test_lake_wonders_block_land_units_despite_land_base_identifiers(self):
        crater = HexCell((0, 0), 'PLAINS', feature_type='CRATER_LAKE')
        dead_sea = HexCell((0, 0), 'GRASSLAND', feature_type='DEAD_SEA')
        self.assertEqual((crater.yields['science'], crater.yields['faith'], crater.yields['food']), (1, 5, 0))
        self.assertEqual((dead_sea.yields['faith'], dead_sea.yields['culture'], dead_sea.yields['food']), (2, 2, 0))
        for cell in (crater, dead_sea):
            self.assertTrue(cell.is_water)
            self.assertTrue(cell.block_path)
            self.assertFalse(cell.static_impassable)

    def test_invalid_terrain_or_feature_changes_are_atomic(self):
        cell = HexCell((0, 0), 'PLAINS_HILLS', feature_type='FOREST')
        before = (cell.terrain_type, cell.rule_key, cell.yields)
        invalid = [('NOT_A_TERRAIN', None), (None, None), ('COAST', 'FOREST'),
                   ('DESERT', 'MARSH'), ('SNOW', 'JUNGLE'), ('EDGE', 'ICE'),
                   ('GRASSLAND', 'UNKNOWN'), ('GRASSLAND', True)]
        for terrain, feature in invalid:
            with self.subTest(terrain=terrain, feature=feature), self.assertRaises(ValueError):
                cell.set_terrain(terrain, feature)
            self.assertEqual((cell.terrain_type, cell.rule_key, cell.yields), before)
        for feature in ('ICE', 'OASIS', [], ''):
            with self.subTest(feature=feature), self.assertRaises(ValueError):
                cell.set_feature(feature)
            self.assertEqual((cell.terrain_type, cell.rule_key, cell.yields), before)

    def test_feature_changes_and_base_replacement_update_rules_without_stale_layers(self):
        cell = HexCell((0, 0), 'GRASSLAND')
        plain_key = cell.rule_key
        cell.set_feature('forest')
        self.assertNotEqual(cell.rule_key, plain_key)
        self.assertEqual(cell.defense_bonus, 3)
        self.assertEqual(cell.yields['production'], 1)
        cell.set_feature('marsh')
        self.assertEqual(cell.defense_bonus, -2)
        self.assertEqual(cell.yields['food'], 3)
        cell.set_terrain('DESERT')
        self.assertIsNone(cell.feature_type)
        self.assertEqual(cell.movement_cost, 1)
        self.assertFalse(any(cell.yields.values()))

    def test_legacy_aliases_codes_and_yield_overrides_remain_compatible(self):
        self.assertEqual(TERRAIN_CODES, {'GRASSLAND': 0, 'FOREST': 1, 'MOUNTAIN': 2, 'EDGE': 2})
        forest = HexCell((0, 0), 'forest')
        self.assertEqual((forest.terrain_type, forest.feature), ('GRASSLAND', 'FOREST'))
        self.assertEqual(forest.rule_key, ('TERRAIN_GRASS', 'FEATURE_FOREST', None, None))
        self.assertEqual((forest.movement_cost, forest.defense_bonus), (2, 3))
        with patch.dict('class_hex.TERRAIN_YIELDS', FOREST=(2, 1, 0, 3, 0, 0)):
            self.assertEqual(forest.yields['science'], 3)
        forest.set_feature(None)
        self.assertEqual(forest.terrain_type, 'GRASSLAND')
        self.assertEqual(forest.yields['production'], 0)
        self.assertTrue(forest.is_open_ground)
        mountain, edge = HexCell((0, 0), 'MOUNTAIN'), HexCell((0, 0), 'EDGE')
        self.assertEqual(mountain.terrain_id, 'TERRAIN_GRASS_MOUNTAIN')
        self.assertIsNone(edge.terrain_id)
        self.assertTrue(edge.block_path)
        self.assertFalse(any(edge.yields.values()))

    def test_yield_results_and_layer_changes_do_not_mutate_other_cells(self):
        first = HexCell((0, 0), 'TERRAIN_TUNDRA_HILLS', feature_type='FOREST')
        second = HexCell((1, 0), 'TERRAIN_TUNDRA_HILLS', feature_type='FOREST')
        snapshot = first.yields
        snapshot['production'] = 999
        first.set_feature(None)
        self.assertEqual(first.yields['production'], 1)
        self.assertEqual(second.yields['production'], 2)
        self.assertEqual(second.feature_type, 'FEATURE_FOREST')

    def test_reachability_uses_water_and_impassable_feature_layers(self):
        tile_map = HexMap(1, 4)
        tile_map.grid[(1, 0)].set_terrain('COAST')
        self.assertEqual(tile_map.reachable((0, 0)), {(0, 0)})
        tile_map.grid[(1, 0)].set_terrain('GRASS_HILLS', 'PIOPIOTAHI')
        self.assertEqual(tile_map.reachable((0, 0)), {(0, 0)})
        tile_map.grid[(1, 0)].set_feature('FOREST')
        self.assertEqual(tile_map.reachable((0, 0)), set(tile_map.grid))

    def test_reachability_cannot_start_on_water_lakes_or_mountains(self):
        tile_map = HexMap(1, 2)
        for terrain, feature in [('COAST', None), ('PLAINS', 'CRATER_LAKE'),
                                  ('GRASSLAND', 'DEAD_SEA'), ('MOUNTAIN', None)]:
            with self.subTest(terrain=terrain, feature=feature):
                tile_map.grid[(0, 0)].set_terrain(terrain, feature)
                self.assertEqual(tile_map.reachable((0, 0)), set())
                self.assertEqual(tile_map.reachable((1, 0)), {(1, 0)})
        with self.assertRaises(ValueError):
            tile_map.reachable((-1, 0))


if __name__ == '__main__':
    unittest.main()
