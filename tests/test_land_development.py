"""Portable resource reference data and local improvement rules."""

from copy import deepcopy
import json
import unittest

from class_hex import HexCell, TERRAIN_SPECS, FEATURE_SPECS, YIELD_TYPES
from land_development import (CATALOG, RESOURCE_SPECS, IMPROVEMENT_SPECS, FEATURE_CLEARING,
                              normalize_resource, normalize_improvement, resource_allowed,
                              visible_resource, improvement_reason, harvest_reason)


class LandCatalogTests(unittest.TestCase):
    def test_catalog_covers_all_base_resources_and_seven_early_improvements(self):
        self.assertEqual(len(RESOURCE_SPECS), 49)
        self.assertEqual(set(IMPROVEMENT_SPECS),
                         {'farm', 'mine', 'quarry', 'pasture', 'camp', 'plantation', 'fishing_boats'})
        self.assertEqual(CATALOG['source']['rules_scope'], 'base_game_reference')
        self.assertEqual(len(CATALOG['source']['files']), 3)
        for digest in CATALOG['source']['sha256'].values():
            self.assertEqual(len(digest), 64)
            self.assertTrue(set(digest) <= set('0123456789abcdef'))
        for identifier, spec in RESOURCE_SPECS.items():
            with self.subTest(resource=identifier):
                self.assertTrue(set(spec['valid_terrains']) <= TERRAIN_SPECS.keys())
                self.assertTrue(set(spec['valid_features']) <= FEATURE_SPECS.keys())
                self.assertTrue(set(spec['yields']) <= set(YIELD_TYPES))
        for spec in IMPROVEMENT_SPECS.values():
            self.assertTrue(set(spec['valid_resources']) <= RESOURCE_SPECS.keys())
        json.dumps(CATALOG, allow_nan=False)

    def test_base_improvement_unlocks_and_initial_yields(self):
        self.assertEqual({kind: spec['prereq_tech'] for kind, spec in IMPROVEMENT_SPECS.items()},
                         {'farm': None, 'mine': 'mining', 'quarry': 'mining',
                          'pasture': 'animal_husbandry', 'camp': 'animal_husbandry',
                          'plantation': 'irrigation', 'fishing_boats': 'sailing'})
        for kind, key, amount in [('farm', 'food', 1), ('mine', 'production', 1),
                                   ('quarry', 'production', 1), ('pasture', 'production', 1),
                                   ('camp', 'gold', 1), ('plantation', 'gold', 2),
                                   ('fishing_boats', 'food', 1)]:
            self.assertEqual(IMPROVEMENT_SPECS[kind]['yields'][key], amount)
        self.assertEqual(FEATURE_CLEARING['FEATURE_FOREST'],
                         {'prereq_tech': 'mining', 'yields': {'production': 20}})
        self.assertEqual(FEATURE_CLEARING['FEATURE_JUNGLE']['yields'], {'food': 10, 'production': 10})
        self.assertEqual(FEATURE_CLEARING['FEATURE_MARSH']['prereq_tech'], 'irrigation')

    def test_resource_placement_respects_bare_terrain_and_explicit_feature_sites(self):
        cases = [('wheat', 'TERRAIN_PLAINS', None, True),
                 ('wheat', 'TERRAIN_DESERT', 'FEATURE_FLOODPLAINS', True),
                 ('wheat', 'TERRAIN_DESERT', None, False),
                 ('cattle', 'TERRAIN_GRASS', 'FEATURE_FOREST', False),
                 ('rice', 'TERRAIN_GRASS', 'FEATURE_MARSH', True),
                 ('silk', 'TERRAIN_PLAINS', 'FEATURE_FOREST', True),
                 ('silk', 'TERRAIN_PLAINS', None, False),
                 ('fish', 'TERRAIN_COAST', None, True),
                 ('fish', 'TERRAIN_OCEAN', None, False),
                 ('fish', 'TERRAIN_COAST', 'FEATURE_ICE', False),
                 ('jeans', 'TERRAIN_GRASS', None, False)]
        for resource, terrain, feature, expected in cases:
            with self.subTest(resource=resource, terrain=terrain, feature=feature):
                self.assertEqual(resource_allowed(resource, terrain, feature), expected)

    def test_resource_visibility_uses_base_reveal_requirements(self):
        self.assertEqual(visible_resource('horses', set()), 'RESOURCE_HORSES')
        self.assertIsNone(visible_resource('iron', {'mining'}))
        self.assertEqual(visible_resource('iron', {'bronze_working'}), 'RESOURCE_IRON')
        self.assertIsNone(visible_resource('antiquity_site', set()))
        self.assertEqual(visible_resource('antiquity_site', {'natural_history'}), 'RESOURCE_ANTIQUITY_SITE')
        self.assertEqual(visible_resource('iron', None), 'RESOURCE_IRON')

    def test_harvest_requires_visible_harvestable_resource_and_its_technology(self):
        wheat = HexCell((0, 0), 'PLAINS', resource_type='wheat')
        self.assertIn('Pottery', harvest_reason(wheat, set()))
        self.assertIsNone(harvest_reason(wheat, {'pottery'}))
        self.assertEqual(RESOURCE_SPECS['RESOURCE_WHEAT']['harvest']['yields'], {'food': 20})
        iron = HexCell((0, 0), 'GRASS_HILLS', resource_type='iron')
        self.assertNotIn('Iron', harvest_reason(iron, {'mining'}))
        self.assertIn('cannot be harvested', harvest_reason(iron, {'bronze_working'}))
        self.assertEqual(sum(spec['harvest'] is not None for spec in RESOURCE_SPECS.values()), 10)


class LandTileTests(unittest.TestCase):
    def test_resource_and_improvement_layers_add_to_the_worked_tile_yields(self):
        cases = [('PLAINS', None, 'wheat', 'farm', {'food': 3, 'production': 1}),
                 ('GRASS_HILLS', None, 'stone', 'quarry', {'food': 2, 'production': 3}),
                 ('GRASSLAND', None, 'horses', 'pasture', {'food': 3, 'production': 2}),
                 ('GRASSLAND', 'FOREST', 'deer', 'camp', {'food': 2, 'production': 2, 'gold': 1}),
                 ('GRASSLAND', 'MARSH', 'rice', 'farm', {'food': 5}),
                 ('GRASSLAND', 'MARSH', 'sugar', 'plantation', {'food': 5, 'gold': 2}),
                 ('PLAINS', 'FOREST', 'silk', 'plantation', {'food': 1, 'production': 2, 'gold': 2, 'culture': 1}),
                 ('COAST', None, 'fish', 'fishing_boats', {'food': 3, 'gold': 1})]
        for terrain, feature, resource, improvement, expected in cases:
            with self.subTest(resource=resource, improvement=improvement):
                cell = HexCell((0, 0), terrain, feature_type=feature, resource_type=resource)
                cell.set_improvement(improvement)
                for kind, amount in expected.items():
                    self.assertEqual(cell.yields[kind], amount)

    def test_hidden_resource_neither_changes_player_yields_nor_leaks_through_rejections(self):
        cell = HexCell((0, 0), 'GRASS_HILLS', resource_type='iron')
        self.assertEqual(cell.yields['science'], 1)
        self.assertEqual(cell.yields_for({'mining'})['science'], 0)
        self.assertIsNone(cell.visible_resource({'mining'}))
        self.assertIsNone(improvement_reason(cell, 'mine', {'mining'}))
        self.assertNotIn('Iron', improvement_reason(cell, 'quarry', {'mining'}))
        cell.set_improvement('mine', {'mining'})
        self.assertEqual(cell.yields_for({'mining'})['production'], 2)
        self.assertEqual(cell.yields_for({'mining'})['science'], 0)
        self.assertEqual(cell.yields_for({'mining', 'bronze_working'})['science'], 1)

    def test_visible_resource_rejects_incompatible_generic_improvement(self):
        cell = HexCell((0, 0), 'GRASSLAND', resource_type='cattle')
        self.assertIn('Cattle', improvement_reason(cell, 'farm', set()))
        self.assertIn('Animal Husbandry', improvement_reason(cell, 'pasture', set()))
        self.assertIsNone(improvement_reason(cell, 'pasture', {'animal_husbandry'}))
        before = cell.rule_key
        with self.assertRaises(ValueError):
            cell.set_improvement('farm', set())
        self.assertEqual(cell.rule_key, before)

    def test_forest_must_be_cleared_before_mine_but_resource_exceptions_preserve_features(self):
        cell = HexCell((0, 0), 'GRASS_HILLS')
        cell.set_feature('forest')
        self.assertIn('Clear Forest', improvement_reason(cell, 'mine', {'mining'}))
        cell.set_feature(None)
        cell.set_improvement('mine', {'mining'})
        self.assertEqual(cell.improvement_type, 'mine')
        rice = HexCell((0, 0), 'GRASSLAND', feature_type='marsh', resource_type='rice')
        rice.set_improvement('farm', set())
        self.assertEqual(rice.feature_type, 'FEATURE_MARSH')
        deer = HexCell((0, 0), 'GRASSLAND', feature_type='forest', resource_type='deer')
        deer.set_improvement('camp', {'animal_husbandry'})
        self.assertEqual(deer.feature_type, 'FEATURE_FOREST')

    def test_clearing_a_feature_preserves_resource_and_still_valid_improvement(self):
        cell = HexCell((0, 0), 'PLAINS', feature_type='forest', resource_type='silk')
        cell.set_improvement('plantation', {'irrigation'})
        cell.set_feature(None)
        self.assertEqual((cell.resource_type, cell.improvement_type), ('RESOURCE_SILK', 'plantation'))
        self.assertFalse(resource_allowed('silk', cell.terrain_id, None))
        self.assertIsNone(improvement_reason(cell, 'plantation', {'irrigation'}, check_existing=False))
        cell.set_resource(None)
        self.assertIsNone(cell.improvement_type)

    def test_changes_reconcile_improvements_and_terrain_replacement_clears_land_layers(self):
        cell = HexCell((0, 0), 'GRASS_HILLS', owner='player', resource_type='copper')
        cell.set_improvement('mine', {'mining'})
        cell.set_feature('forest')
        self.assertEqual(cell.resource_type, 'RESOURCE_COPPER')
        self.assertIsNone(cell.improvement_type)
        cell.set_feature(None)
        cell.set_improvement('mine', {'mining'})
        cell.set_resource(None)
        self.assertEqual(cell.improvement_type, 'mine')
        cell.set_terrain('PLAINS')
        self.assertEqual((cell.resource_type, cell.improvement_type, cell.owner), (None, None, 'player'))

    def test_flat_salt_supports_mining_but_a_resource_free_flat_tile_does_not(self):
        cell = HexCell((0, 0), 'DESERT', resource_type='salt')
        cell.set_improvement('mine', {'mining'})
        self.assertEqual(cell.yields['production'], 1)
        cell.set_resource(None)
        self.assertIsNone(cell.improvement_type)
        self.assertIsNotNone(improvement_reason(cell, 'mine', {'mining'}))

    def test_current_hill_farms_require_unimplemented_civic_but_reference_editor_can_set_them(self):
        cell = HexCell((0, 0), 'PLAINS_HILLS')
        self.assertIn('Civil Engineering', improvement_reason(cell, 'farm', set()))
        cell.set_improvement('farm')
        self.assertEqual(cell.improvement_type, 'farm')
        self.assertEqual(cell.yields['food'], 2)

    def test_water_and_natural_wonders_reject_incompatible_improvements(self):
        water = HexCell((0, 0), 'COAST', resource_type='fish')
        self.assertIsNotNone(improvement_reason(water, 'farm', set()))
        self.assertIn('Sailing', improvement_reason(water, 'fishing_boats', set()))
        self.assertIsNone(improvement_reason(water, 'fishing_boats', {'sailing'}))
        wonder = HexCell((0, 0), 'GRASS_HILLS', feature_type='cliffs_dover')
        self.assertIn('Natural wonders', improvement_reason(wonder, 'mine', {'mining'}))
        mountain = HexCell((0, 0), 'MOUNTAIN')
        self.assertIn('Impassable', improvement_reason(mountain, 'mine', {'mining'}))

    def test_invalid_setters_are_atomic_and_duplicate_builds_are_rejected(self):
        cell = HexCell((0, 0), 'PLAINS', resource_type='wheat', improvement_type='farm')
        for operation in (lambda: cell.set_resource('iron'), lambda: cell.set_resource('unknown'),
                          lambda: cell.set_improvement('mine', {'mining'}),
                          lambda: cell.set_improvement('farm', set()),
                          lambda: cell.set_terrain('unknown')):
            before = deepcopy(cell)
            with self.assertRaises(ValueError):
                operation()
            self.assertEqual(cell, before)
            self.assertEqual(cell.rule_key, before.rule_key)

    def test_yield_reads_are_independent_and_rule_keys_include_land_development(self):
        cell = HexCell((0, 0), 'GRASS_HILLS', resource_type='iron')
        before = cell.rule_key
        first = cell.yields_for({'mining'})
        first['science'] = 999
        self.assertEqual(cell.yields_for({'mining'})['science'], 0)
        self.assertEqual(cell.yields['science'], 1)
        cell.set_improvement('mine', {'mining'})
        self.assertNotEqual(cell.rule_key, before)
        self.assertEqual(cell.rule_key, ('TERRAIN_GRASS_HILLS', None, 'RESOURCE_IRON', 'mine'))
        self.assertEqual(normalize_resource(' iron '), 'RESOURCE_IRON')
        self.assertEqual(normalize_improvement('IMPROVEMENT_FISHING_BOATS'), 'fishing_boats')


if __name__ == '__main__':
    unittest.main()
