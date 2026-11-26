"""Optional display tests run with SDL's in-memory video driver."""

import importlib.util
import os
import unittest
from unittest.mock import patch

from class_hex import direction_between
from game import C_Raider, Game, GameConfig
import constants


@unittest.skipUnless(importlib.util.find_spec('pygame'), 'optional pygame not installed')
class RendererTests(unittest.TestCase):
    def setUp(self):
        self.environment = patch.dict(os.environ, {
            'SDL_VIDEODRIVER': 'dummy', 'SDL_AUDIODRIVER': 'dummy',
            'PYGAME_HIDE_SUPPORT_PROMPT': '1',
        })
        self.environment.start()
        self.addCleanup(self.environment.stop)
        self.env = Game(render=True, config=GameConfig(unit_count=2, unit_types=('warrior', 'archer')))
        self.env.reset(seed=7)
        self.addCleanup(self.env.close)

    def test_lazy_renderer_draw_and_close(self):
        self.assertIsNone(self.env._renderer)
        self.assertTrue(self.env.render_frame())
        renderer = self.env._renderer
        self.assertGreater(renderer.surface.get_width(), 0)
        self.assertTrue(renderer.pygame.display.get_init())
        self.env.close()
        self.assertFalse(renderer.pygame.display.get_init())

    def test_pause_single_step_speed_and_quit_events(self):
        self.env.render_frame()
        renderer = self.env._renderer
        p = renderer.pygame
        for key in [p.K_SPACE, p.K_MINUS, p.K_RIGHT]:
            p.event.post(p.event.Event(p.KEYDOWN, key=key))
        self.assertTrue(self.env.render_frame())
        self.assertTrue(renderer.paused)
        self.assertEqual(renderer.delay_ms, 50)
        p.event.post(p.event.Event(p.KEYDOWN, key=p.K_RIGHT))
        self.assertTrue(self.env.render_frame())
        self.assertTrue(renderer.paused)
        p.event.post(p.event.Event(p.KEYDOWN, key=p.K_ESCAPE))
        self.assertFalse(self.env.render_frame())
        self.assertTrue(self.env.quit)

    def test_draws_every_unit_type(self):
        for unit_types in [('warrior', 'spearman', 'slinger', 'archer'), ('heavy_chariot', 'battering_ram')]:
            env = Game(render=True, config=GameConfig(unit_count=len(unit_types), unit_types=unit_types))
            env.reset(seed=7)
            self.assertTrue(env.render_frame())
            env.close()

    def test_draws_rivers_along_tile_sides(self):
        from renderer import RIVER_COLOR, SIDE_CORNERS
        env = Game(render=True, config=GameConfig(unit_count=1, river_count=2))
        env.reset(seed=7)
        self.addCleanup(env.close)
        self.assertTrue(env.render_frame())
        renderer = env._renderer
        colors = []
        for edge in env.map.rivers:
            origin, neighbor = sorted(edge)
            polygon = renderer._polygon(origin)
            (x1, y1), (x2, y2) = (polygon[i] for i in SIDE_CORNERS[direction_between(origin, neighbor)])
            colors.append(tuple(renderer.surface.get_at((int((x1 + x2) / 2), int((y1 + y2) / 2))))[:3])
        self.assertGreater(colors.count(RIVER_COLOR), len(colors) // 2)

    def test_draws_intact_and_broken_ancient_walls(self):
        from renderer import RUINED_WALL_COLOR, WALL_COLOR
        env = Game(render=True, config=GameConfig(unit_count=1, walls='ancient'))
        env.reset(seed=7)
        self.addCleanup(env.close)
        for wall_hp, color in ((100, WALL_COLOR), (0, RUINED_WALL_COLOR)):
            env.city.wall_hp = wall_hp
            self.assertTrue(env.render_frame())
            renderer = env._renderer
            corners = [tuple(renderer.surface.get_at((int(x), int(y))))[:3] for x, y in renderer._wall_ring()]
            self.assertGreater(corners.count(color), 3)

    def test_draws_every_terrain_and_toggles_yields(self):
        from class_hex import TERRAINS
        from renderer import LAND_COLORS, MOUNTAIN_COLOR, WATER_COLORS, YIELD_COLORS
        env = Game(render=True, config=GameConfig(width=20, height=4, unit_count=1, city_position=(19, 3)))
        env.reset(seed=1)
        self.addCleanup(env.close)
        env.units[0].x, env.units[0].y = 18, 3
        names = list(TERRAINS)
        for x, name in enumerate(names):
            env.map.grid[(x, 0)].set_terrain(name)
        self.assertTrue(env.render_frame())
        renderer = env._renderer
        size = renderer.size
        for x, name in enumerate(names):
            spec = TERRAINS[name]
            expected = (WATER_COLORS[name] if spec.water else MOUNTAIN_COLOR
                        if spec.land_type is None or spec.elevation == 'MOUNTAIN' else LAND_COLORS[spec.land_type])
            left, top = renderer._position((x, 0))
            with self.subTest(terrain=name):
                self.assertEqual(tuple(renderer.surface.get_at((left + size // 2, top + int(size * .88))))[:3], expected)
        left, top = renderer._position((0, 0))  # Grassland: two food dots.
        dot = (int(left + size / 2 - 1.25 * max(2, size // 19)), int(top + size * .2))
        self.assertEqual(tuple(renderer.surface.get_at(dot))[:3], YIELD_COLORS['food'])
        p = renderer.pygame
        p.event.post(p.event.Event(p.KEYDOWN, key=p.K_y))
        self.assertTrue(env.render_frame())
        self.assertFalse(renderer.show_yields)
        self.assertEqual(tuple(renderer.surface.get_at(dot))[:3], LAND_COLORS['GRASSLAND'])

    def test_draws_buildings_and_lists_them_in_the_status(self):
        from renderer import GRANARY_COLOR, MONUMENT_COLOR
        self.env.render_frame()
        self.assertNotIn('Monument', self.env._renderer.status_text())
        env = Game(render=True, config=GameConfig(unit_count=1, walls='ancient', buildings=('monument', 'granary')))
        env.reset(seed=7)
        self.addCleanup(env.close)
        self.assertTrue(env.render_frame())
        renderer = env._renderer
        size = renderer.size
        self.assertIn('Monument, Granary (+1 food, +2 culture, +2 housing)', renderer.status_text())
        for name, height, color in (('monument', .1, MONUMENT_COLOR), ('granary', .05, GRANARY_COLOR)):
            x, base = renderer.building_spot(name)
            with self.subTest(building=name):
                self.assertEqual(tuple(renderer.surface.get_at((int(x), int(base - size * height))))[:3], color)

    def test_draws_territory_worked_tiles_and_economy_panel(self):
        from renderer import CITIZEN_COLOR, TERRITORY_COLOR
        env = Game(render=True, config=GameConfig(unit_count=1, economy=True, city_population=2))
        env.reset(seed=7)
        self.addCleanup(env.close)
        env.units[0].x, env.units[0].y = 0, 0
        self.assertTrue(env.render_frame())
        renderer = env._renderer
        worked = env.economy.worked_tiles()
        self.assertEqual(len(worked), 2)
        for position in worked:
            center = renderer.citizen_marker(position)
            self.assertEqual(tuple(renderer.surface.get_at((int(center[0]), int(center[1]))))[:3], CITIZEN_COLOR)
        # The ring's outer edge is outlined; the edge shared with the centre is not.
        x, y = env.city.position
        polygon = renderer._polygon((x + 1, y))  # East neighbour: its east side faces outside.
        cx = sum(px for px, _ in polygon) / 6
        cy = sum(py for _, py in polygon) / 6
        (x1, y1), (x2, y2) = ((cx + (px - cx) * .9, cy + (py - cy) * .9) for px, py in (polygon[1], polygon[2]))
        self.assertEqual(tuple(renderer.surface.get_at((int((x1 + x2) / 2), int((y1 + y2) / 2))))[:3], TERRITORY_COLOR)
        self.assertGreater(renderer.panel_height, 118)
        self.assertIn('Pop 2', env.economy.status_text())
    def test_yield_overlay_changes_map_pixels_and_can_be_restored(self):
        self.env.render_frame()
        renderer = self.env._renderer
        p = renderer.pygame
        cell = next(cell for cell in self.env.map.grid.values()
                    if self.env.occupant(cell.index) is None)
        x, y = renderer._position(cell.index)
        area = p.Rect(x, y, renderer.size, renderer.size)

        def tile_pixels():
            return p.image.tostring(renderer.surface.subsurface(area), 'RGB')

        initial = tile_pixels()
        self.assertTrue(renderer.show_yields)
        p.event.post(p.event.Event(p.KEYDOWN, key=p.K_y))
        self.env.render_frame()
        self.assertFalse(renderer.show_yields)
        self.assertNotEqual(tile_pixels(), initial)
        p.event.post(p.event.Event(p.KEYDOWN, key=p.K_y))
        self.env.render_frame()
        self.assertEqual(tile_pixels(), initial)
        self.assertEqual(self.env.turn_number, 0)

    def test_tile_hover_uses_hex_shape_for_both_row_parities(self):
        self.env.render_frame()
        renderer = self.env._renderer
        for cell in self.env.map.grid.values():
            x, y = renderer._position(cell.index)
            self.assertIs(renderer._cell_at_pixel((x + renderer.size / 2, y + renderer.size / 2)), cell)
        self.assertIsNone(renderer._cell_at_pixel((renderer.margin, renderer.margin)))
        self.assertIsNone(renderer._cell_at_pixel((0, 0)))
        self.assertIsNone(renderer._cell_at_pixel((renderer.margin, renderer.surface.get_height() - 10)))

    def test_border_overlay_toggle_restores_pixels_without_changing_ownership(self):
        self.env.render_frame()
        renderer = self.env._renderer
        p = renderer.pygame
        initial = p.image.tostring(renderer.surface, 'RGB')
        ownership = {pos: cell.owner for pos, cell in self.env.map.grid.items()}
        self.assertTrue(renderer.show_borders)
        p.event.post(p.event.Event(p.KEYDOWN, key=p.K_b))
        self.env.render_frame()
        self.assertFalse(renderer.show_borders)
        self.assertNotEqual(p.image.tostring(renderer.surface, 'RGB'), initial)
        p.event.post(p.event.Event(p.KEYDOWN, key=p.K_b))
        self.env.render_frame()
        self.assertEqual(p.image.tostring(renderer.surface, 'RGB'), initial)
        self.assertEqual({pos: cell.owner for pos, cell in self.env.map.grid.items()}, ownership)
        self.assertEqual(self.env.turn_number, 0)

    def test_capture_changes_visible_border_color(self):
        from renderer import TERRITORY_COLORS
        self.env.render_frame()
        renderer = self.env._renderer
        x, y = renderer._position((5, 4))
        pixel = (x + renderer.size - 2, y + renderer.size // 2)
        self.assertEqual(renderer.surface.get_at(pixel)[:3], TERRITORY_COLORS[constants.DEFENDER_OWNER])
        self.env.city.take_damage(self.env.city.hp)
        renderer.draw()
        self.assertEqual(renderer.surface.get_at(pixel)[:3], TERRITORY_COLORS[constants.PLAYER_OWNER])

    def test_human_overlay_toggles_do_not_advance_a_turn(self):
        self.env.human = True
        self.env.render_frame()
        renderer = self.env._renderer
        p = renderer.pygame
        for key in [p.K_y, p.K_b, p.K_ESCAPE]:
            p.event.post(p.event.Event(p.KEYDOWN, key=key))
        renderer.human_loop()
        self.assertFalse(renderer.show_yields)
        self.assertFalse(renderer.show_borders)
        self.assertEqual(self.env.turn_number, 0)

    def test_draws_captured_cities_and_domination_victory(self):
        from renderer import WALL_COLOR
        env = Game(render=True, config=GameConfig(city_count=3, walls='ancient'))
        env.reset(seed=7)
        self.addCleanup(env.close)
        env.cities[1].death()
        self.assertTrue(env.render_frame())
        renderer = env._renderer
        self.assertIn('Cities captured 1/3', renderer.status_text())
        # Every city draws its own walls.
        for city in env.cities:
            x, y = renderer._wall_ring(city)[0]
            self.assertEqual(tuple(renderer.surface.get_at((int(x), int(y))))[:3], WALL_COLOR)
        for city in env.cities:
            city.death()
        env.step(env.encode_action(['SPACE'] * 3))
        self.assertEqual(env.last_info['outcome'], 'win')
        self.assertTrue(env.render_frame())
        self.assertIn('DOMINATION VICTORY', renderer.status_text())

    def test_draws_capital_raiders_and_capital_loss(self):
        from renderer import RAIDER_COLOR
        env = Game(render=True, config=GameConfig(player_capital=True))
        env.reset(seed=7)
        self.addCleanup(env.close)
        free = next(position for position in sorted(env.map.grid) if env.occupant(position) is None)
        env.raiders.append(C_Raider(*free, name_instance='Raider 1', strength=20, env=env))
        self.assertTrue(env.render_frame())
        renderer = env._renderer
        corner = renderer._polygon(free)[1]
        self.assertEqual(tuple(renderer.surface.get_at((int(corner[0]) - 1, int(corner[1]))))[:3], RAIDER_COLOR)
        self.assertIn('Capital 100/100', renderer.status_text())
        env.capital.death()
        env.step(env.encode_action(['SPACE'] * 3))
        self.assertTrue(env.last_info['capital_lost'])
        self.assertTrue(env.render_frame())
        self.assertIn('CAPITAL LOST', renderer.status_text())

    def test_draws_districts_civilians_farms_founded_cities_and_status_icons(self):
        from renderer import BLOCKED_COLOR, DISTRICT_STYLES, FOUNDED_COLOR
        env = Game(render=True, config=GameConfig(
            unit_count=1, economy=True, city_population=4, districts=('campus', 'encampment'),
            buildings=('monument', 'library', 'barracks'), city_builders=1, city_settlers=1,
            city_governor='pingala', city_pantheon='fertility_rites', city_war_weariness=500))
        env.reset(seed=7)
        self.addCleanup(env.close)
        economy = env.economy
        blocked = sorted(economy.workable_tiles())[0]
        env.units[0].x, env.units[0].y = blocked
        economy.farms.add(sorted(economy.workable_tiles())[0])
        economy.founded_cities.append((0, 0))
        self.assertTrue(env.render_frame())
        renderer = env._renderer
        surface = renderer.surface
        for district in ('campus', 'encampment'):
            corner = renderer._polygon(economy.districts[district])[1]
            with self.subTest(district=district):
                self.assertEqual(tuple(surface.get_at((int(corner[0]) - 1, int(corner[1]) + 1)))[:3],
                                 DISTRICT_STYLES[district][1])
        corner = renderer._polygon((0, 0))[1]
        self.assertEqual(tuple(surface.get_at((int(corner[0]) - 1, int(corner[1]) + 1)))[:3], FOUNDED_COLOR)
        center = renderer.citizen_marker(blocked)
        self.assertEqual(tuple(surface.get_at((int(center[0]), int(center[1]))))[:3], BLOCKED_COLOR)
        text = economy.status_text()
        for expected in ('Pop 4', 'Amenities', 'Loyalty', 'War weariness 500', 'Science', 'Pingala, establishing',
                         'toward Fertility rites'):
            self.assertIn(expected, text)
        self.assertIn('Civilians captured 0', renderer.status_text())
        # Every status field with an icon draws it; a turn later the panel still fits.
        icon_names = [icon for icon, _ in renderer.status_fields() + economy.status_fields() if icon]
        self.assertIn('mood_displeased', icon_names)
        for name in icon_names:
            renderer.icons.get(name, 18)
        env.step(env.encode_action(['SPACE']))
        self.assertTrue(env.render_frame())

    def test_human_slinger_shoots_adjacent_city(self):
        env = Game(render=True, human=True, config=GameConfig(unit_count=1, unit_types=('slinger',)))
        env.reset(seed=7)
        self.addCleanup(env.close)
        env.render_frame()
        renderer = env._renderer
        p = renderer.pygame
        env.units[0].x, env.units[0].y = 5, 4
        for key in [p.K_f, p.K_ESCAPE]:
            p.event.post(p.event.Event(p.KEYDOWN, key=key))
        renderer.human_loop()
        self.assertIn('ranged_attack', [e['type'] for e in env.events])

    def test_human_can_change_unit_and_shoot(self):
        self.env.human = True
        self.env.render_frame()
        renderer = self.env._renderer
        p = renderer.pygame
        self.env.units[1].x, self.env.units[1].y = 6, 4
        for key in [p.K_TAB, p.K_f, p.K_ESCAPE]:
            p.event.post(p.event.Event(p.KEYDOWN, key=key))
        renderer.human_loop()
        self.assertEqual(renderer.selected_unit, 1)
        self.assertIn('ranged_attack', [e['type'] for e in self.env.events])

    def production_env(self, **config_changes):
        from production_game import ProductionGame
        config = {'unit_count': 1, 'city_heals': False}
        config.update(config_changes)
        env = ProductionGame(render=True, human=True, config=GameConfig(**config), terrain_profile='legacy')
        env.reset(seed=7)
        self.addCleanup(env.close)
        env.render_frame()
        return env, env._renderer

    def test_production_menu_queues_without_advancing_time(self):
        env, renderer = self.production_env()
        p = renderer.pygame
        for key in [p.K_p, p.K_4, p.K_ESCAPE]:
            p.event.post(p.event.Event(p.KEYDOWN, key=key))
        renderer.human_loop()
        self.assertEqual([order.unit_type for order in env.player_city.queue], ['warrior', 'slinger'])
        self.assertEqual(env.turn_number, 0)
        self.assertEqual(env.city.queue[0].progress, 0)

    def test_research_menu_selects_without_advancing_time_and_closes_production_menu(self):
        env, renderer = self.production_env()
        p = renderer.pygame
        for key in [p.K_p, p.K_t, p.K_2, p.K_ESCAPE]:
            p.event.post(p.event.Event(p.KEYDOWN, key=key))
        renderer.human_loop()
        self.assertTrue(renderer.research_menu)
        self.assertFalse(renderer.production_menu)
        self.assertEqual(env.player_research.current, 'animal_husbandry')
        self.assertEqual(env.player_research.progress['animal_husbandry'], 0)
        self.assertEqual(env.turn_number, 0)
        self.assertEqual([city.queue[0].progress for city in env.cities], [0, 0])

    def test_research_menu_rejects_missing_prerequisite_without_advancing_time(self):
        env, renderer = self.production_env()
        p = renderer.pygame
        for key in [p.K_t, p.K_3, p.K_ESCAPE]:
            p.event.post(p.event.Event(p.KEYDOWN, key=key))
        renderer.human_loop()
        self.assertEqual(env.player_research.current, 'mining')
        self.assertTrue(renderer.research_message)
        self.assertEqual(env.turn_number, 0)
        self.assertEqual(env.player_research.progress['mining'], 0)
        with patch.object(renderer, '_text', wraps=renderer._text) as labels:
            renderer.draw()
        text = ' '.join(call.args[0] for call in labels.call_args_list)
        self.assertIn('Archery (50) - Locked', text)
        self.assertIn('Requires: Animal Husbandry', text)

    def test_locked_unit_menu_shows_requirement_and_does_not_queue_it(self):
        env, renderer = self.production_env()
        p = renderer.pygame
        for key in [p.K_t, p.K_p, p.K_5, p.K_ESCAPE]:
            p.event.post(p.event.Event(p.KEYDOWN, key=key))
        renderer.human_loop()
        self.assertTrue(renderer.production_menu)
        self.assertFalse(renderer.research_menu)
        self.assertEqual([order.unit_type for order in env.player_city.queue], ['warrior'])
        self.assertTrue(renderer.production_message)
        self.assertEqual(env.turn_number, 0)
        with patch.object(renderer, '_text', wraps=renderer._text) as labels:
            renderer.draw()
        text = ' '.join(call.args[0] for call in labels.call_args_list)
        self.assertIn('Locked: needs Archery', text)

    def test_research_progress_ticks_only_when_turn_ends_and_completion_is_displayed(self):
        from research import TECHNOLOGIES
        env, renderer = self.production_env()
        invested = TECHNOLOGIES['mining'].cost - env.science_per_turn(constants.PLAYER_OWNER)
        env.player_research.progress['mining'] = invested
        renderer.draw()
        renderer.draw()
        self.assertEqual(env.player_research.progress['mining'], invested)
        p = renderer.pygame
        for key in [p.K_RETURN, p.K_ESCAPE]:
            p.event.post(p.event.Event(p.KEYDOWN, key=key))
        renderer.human_loop()
        self.assertIn('mining', env.player_research.completed)
        self.assertEqual(env.turn_number, 1)
        self.assertIn('Mining', renderer.research_message)

    def test_rendering_does_not_tick_production_and_space_ticks_both_cities_once(self):
        env, renderer = self.production_env()
        rates = [city.production_per_turn for city in env.cities]
        for _ in range(3):
            renderer.draw()
        self.assertEqual(env.turn_number, 0)
        self.assertEqual(env.player_city.queue[0].progress, 0)
        p = renderer.pygame
        for key in [p.K_SPACE, p.K_ESCAPE]:
            p.event.post(p.event.Event(p.KEYDOWN, key=key))
        renderer.human_loop()
        self.assertEqual(env.turn_number, 1)
        self.assertEqual([city.queue[0].progress for city in env.cities], rates)

    def test_selected_unit_can_move_twice_without_advancing_world(self):
        env, renderer = self.production_env()
        unit = env.units[0]
        unit.x, unit.y = 1, 2
        p = renderer.pygame
        for key in [p.K_d, p.K_d, p.K_ESCAPE]:
            p.event.post(p.event.Event(p.KEYDOWN, key=key))
        renderer.human_loop()
        self.assertEqual(unit.position, (3, 2))
        self.assertEqual(unit.moves_remaining, 0)
        self.assertEqual(env.turn_number, 0)
        self.assertEqual([city.queue[0].progress for city in env.cities], [0, 0])
        with patch.object(renderer, '_text', wraps=renderer._text) as labels:
            renderer.draw()
        text = ' '.join(call.args[0] for call in labels.call_args_list)
        self.assertIn('Move 0/2', text)
        self.assertIn('Attack unavailable', text)
        self.assertIn('Exhausted', text)

    def test_multiple_units_can_act_before_ending_turn(self):
        env, renderer = self.production_env(unit_count=2)
        env.units[0].x, env.units[0].y = 1, 2
        env.units[1].x, env.units[1].y = 1, 5
        p = renderer.pygame
        for key in [p.K_d, p.K_TAB, p.K_d, p.K_ESCAPE]:
            p.event.post(p.event.Event(p.KEYDOWN, key=key))
        renderer.human_loop()
        self.assertEqual([unit.position for unit in env.units], [(2, 2), (2, 5)])
        self.assertEqual([unit.moves_remaining for unit in env.units], [1, 1])
        self.assertEqual(env.turn_number, 0)
        self.assertEqual([city.queue[0].progress for city in env.cities], [0, 0])

    def test_skipping_only_finishes_selected_unit(self):
        env, renderer = self.production_env(unit_count=2)
        env.units[0].x, env.units[0].y = 1, 2
        env.units[1].x, env.units[1].y = 1, 5
        p = renderer.pygame
        for key in [p.K_v, p.K_TAB, p.K_d, p.K_ESCAPE]:
            p.event.post(p.event.Event(p.KEYDOWN, key=key))
        renderer.human_loop()
        self.assertEqual([unit.position for unit in env.units], [(1, 2), (2, 5)])
        self.assertEqual([unit.moves_remaining for unit in env.units], [0, 1])
        self.assertEqual(env.turn_number, 0)
        self.assertEqual([city.queue[0].progress for city in env.cities], [0, 0])

    def test_enter_ends_turn_once_and_refreshes_unit_for_more_orders(self):
        env, renderer = self.production_env()
        rates = [city.production_per_turn for city in env.cities]
        unit = env.units[0]
        unit.x, unit.y = 1, 2
        p = renderer.pygame
        for key in [p.K_d, p.K_d, p.K_RETURN, p.K_d, p.K_ESCAPE]:
            p.event.post(p.event.Event(p.KEYDOWN, key=key))
        renderer.human_loop()
        self.assertEqual(unit.position, (4, 2))
        self.assertEqual(unit.moves_remaining, 1)
        self.assertEqual(env.turn_number, 1)
        self.assertEqual([city.queue[0].progress for city in env.cities], rates)

    def test_newly_produced_ranged_unit_can_be_selected_and_controlled(self):
        env, renderer = self.production_env()
        env.player_research.select('animal_husbandry')
        env.player_research.advance(25)
        env.player_research.select('archery')
        env.player_research.advance(50)
        env.player_city.cancel_last()
        env.player_city.queue_unit('archer')
        env.player_city.queue[0].progress = 59
        env.end_turn()
        env.units[1].x, env.units[1].y = 6, 4
        p = renderer.pygame
        for key in [p.K_TAB, p.K_f, p.K_ESCAPE]:
            p.event.post(p.event.Event(p.KEYDOWN, key=key))
        with patch('production_game.attack', return_value=(20, 0)):
            renderer.human_loop()
        self.assertEqual(renderer.selected_unit, 1)
        self.assertEqual(env.city.hp, 80)

    def test_draws_all_base_terrain_and_feature_layers(self):
        from class_hex import FEATURE_SPECS, FEATURE_VALID_TERRAINS, TERRAIN_SPECS

        env, renderer = self.production_env()
        cell = next(cell for cell in env.map.grid.values() if env.occupant(cell.index) is None)
        for identifier in TERRAIN_SPECS:
            with self.subTest(terrain=identifier):
                cell.set_terrain(identifier)
                renderer.draw()
                self.assertIn(cell.display_name, ' '.join(renderer._tile_details(cell)))
        for identifier in FEATURE_SPECS:
            with self.subTest(feature=identifier):
                terrain = sorted(FEATURE_VALID_TERRAINS[identifier])[0]
                cell.set_terrain(terrain, feature_type=identifier)
                renderer.draw()
                details = ' '.join(renderer._tile_details(cell))
                self.assertIn(cell.display_name, details)
                self.assertNotIn('TERRAIN_', details)
                self.assertNotIn('FEATURE_', details)
        self.assertEqual(env.turn_number, 0)

    def test_hover_reports_combined_rules_and_water_restrictions(self):
        env, renderer = self.production_env()
        cell = next(cell for cell in env.map.grid.values() if env.occupant(cell.index) is None)
        cell.set_terrain('TERRAIN_PLAINS_HILLS', feature_type='FEATURE_FOREST')
        x, y = renderer._position(cell.index)
        with patch.object(renderer.pygame.mouse, 'get_pos', return_value=(x + renderer.size / 2, y + renderer.size / 2)), \
                patch.object(renderer, '_text', wraps=renderer._text) as labels:
            renderer.draw()
        text = ' '.join(call.args[0] for call in labels.call_args_list)
        for expected in ['Plains Hills', 'Forest', 'Move 3', 'Defense +6', 'Land passable',
                         'Food 1', 'Production 3']:
            self.assertIn(expected, text)
        cell.set_terrain('TERRAIN_COAST')
        self.assertIn('Water: Builders need Sailing', ' '.join(renderer._tile_details(cell)))
        env.player_research.completed.add('sailing')
        self.assertIn('Water: Builders can enter', ' '.join(renderer._tile_details(cell)))
        cell.set_terrain('TERRAIN_OCEAN')
        self.assertIn('Deep ocean: inaccessible', ' '.join(renderer._tile_details(cell)))
        ocean_color = renderer._terrain_color(cell)
        cell.set_terrain('TERRAIN_COAST')
        self.assertNotEqual(renderer._terrain_color(cell), ocean_color)
        cell.set_feature('FEATURE_ICE')
        self.assertIn('Blocked for land units', ' '.join(renderer._tile_details(cell)))
        cell.set_terrain('TERRAIN_PLAINS', 'FEATURE_CRATER_LAKE')
        self.assertIn('Water: Builders can enter', ' '.join(renderer._tile_details(cell)))
        self.assertEqual(env.turn_number, 0)

    def test_city_menu_changes_focus_without_ticking_and_closes_other_menus(self):
        env, renderer = self.production_env()
        p = renderer.pygame
        for key in [p.K_p, p.K_t, p.K_c, p.K_3, p.K_ESCAPE]:
            p.event.post(p.event.Event(p.KEYDOWN, key=key))
        renderer.human_loop()
        self.assertTrue(renderer.city_menu)
        self.assertFalse(renderer.production_menu)
        self.assertFalse(renderer.research_menu)
        self.assertEqual(env.player_city.focus, 'production')
        self.assertEqual(env.player_city.food_stockpile, 0)
        self.assertEqual(env.turn_number, 0)
        self.assertEqual([city.queue[0].progress for city in env.cities], [0, 0])
        self.assertEqual(env.player_research.progress['mining'], 0)

    def test_tile_clicks_pin_only_while_city_menu_is_open(self):
        env, renderer = self.production_env()
        p = renderer.pygame
        position = env.player_city.worked_tiles[0]
        x, y = renderer._position(position)
        click = (round(x + renderer.size / 2), round(y + renderer.size / 2))
        p.event.post(p.event.Event(p.MOUSEBUTTONDOWN, button=1, pos=click))
        p.event.post(p.event.Event(p.KEYDOWN, key=p.K_c))
        p.event.post(p.event.Event(p.MOUSEBUTTONDOWN, button=1, pos=click))
        p.event.post(p.event.Event(p.KEYDOWN, key=p.K_ESCAPE))
        with patch.object(env, 'toggle_worked_tile', wraps=env.toggle_worked_tile) as pin:
            renderer.human_loop()
        pin.assert_called_once_with(position)
        self.assertEqual(env.player_city.pinned_tiles, frozenset((position,)))
        self.assertIn('Citizen: pinned', ' '.join(renderer._tile_details(env.map.grid[position])))
        self.assertEqual(env.turn_number, 0)
        self.assertEqual(env.player_city.food_stockpile, 0)

    def test_city_click_reports_unworkable_tiles_without_advancing_time(self):
        env, renderer = self.production_env()
        p = renderer.pygame
        x, y = renderer._position(env.city.position)
        for event in [p.event.Event(p.KEYDOWN, key=p.K_c),
                      p.event.Event(p.MOUSEBUTTONDOWN, button=1,
                                    pos=(round(x + renderer.size / 2), round(y + renderer.size / 2))),
                      p.event.Event(p.KEYDOWN, key=p.K_ESCAPE)]:
            p.event.post(event)
        renderer.human_loop()
        self.assertTrue(renderer.city_message)
        self.assertFalse(env.player_city.pinned_tiles)
        self.assertEqual(env.turn_number, 0)
        self.assertEqual(env.player_city.food_stockpile, 0)

    def test_city_markers_are_visible_only_in_management_and_show_pins(self):
        env, renderer = self.production_env()
        p = renderer.pygame
        position = env.player_city.worked_tiles[0]
        x, y = renderer._position(position)
        area = p.Rect(x, y, renderer.size, renderer.size)
        renderer.draw()
        plain = p.image.tostring(renderer.surface.subsurface(area), 'RGB')
        renderer.city_menu = True
        renderer.draw()
        working = p.image.tostring(renderer.surface.subsurface(area), 'RGB')
        self.assertNotEqual(plain, working)
        env.toggle_worked_tile(position)
        renderer.draw()
        self.assertNotEqual(working, p.image.tostring(renderer.surface.subsurface(area), 'RGB'))
        renderer.city_menu = False
        renderer.draw()
        self.assertEqual(plain, p.image.tostring(renderer.surface.subsurface(area), 'RGB'))
        self.assertEqual(env.turn_number, 0)

    def test_city_panel_displays_food_growth_and_starvation(self):
        env, renderer = self.production_env()
        renderer.city_menu = True
        with patch.object(renderer, '_text', wraps=renderer._text) as labels:
            renderer.draw()
        text = ' '.join(call.args[0] for call in labels.call_args_list)
        for expected in ['Population 1', 'Food 4 - 2 consumed = +2/turn', 'Growth in', 'Stored 0/15',
                         'Citizens working 1/1', 'Science 2.7/turn', 'Focus: Balanced']:
            self.assertIn(expected, text)
        city = env.player_city
        city.population = 2
        city.food_stockpile = 3
        for cell in env.map.grid.values():
            if cell.owner == city.owner:
                cell.set_terrain('TERRAIN_SNOW')
        with patch.object(renderer, '_text', wraps=renderer._text) as labels:
            renderer.draw()
        text = ' '.join(call.args[0] for call in labels.call_args_list)
        self.assertIn('Starvation in', text)
        self.assertEqual(env.turn_number, 0)

    def test_growth_and_research_notices_preserve_city_management_choices(self):
        env, renderer = self.production_env()
        city = env.player_city
        env.set_city_focus('food')
        position = city.worked_tiles[0]
        env.toggle_worked_tile(position)
        city.food_stockpile = city.growth_threshold - 1
        env.player_research.progress['mining'] = 25 - city.science_per_turn
        renderer.city_menu = True
        p = renderer.pygame
        for key in (p.K_RETURN, p.K_ESCAPE):
            p.event.post(p.event.Event(p.KEYDOWN, key=key))
        renderer.human_loop()
        self.assertEqual(env.turn_number, 1)
        self.assertEqual(city.population, 2)
        self.assertEqual(city.focus, 'food')
        self.assertIn(position, city.pinned_tiles)
        self.assertTrue(renderer.city_menu)
        self.assertIn('population 2', renderer.city_message)
        self.assertIn('Mining', renderer.research_message)

    def builder_env(self):
        env, renderer = self.production_env()
        builder, reason = env.spawn_unit(env.player_city, 'builder')
        self.assertIsNone(reason)
        env.end_turn()
        cell = next(cell for cell in env.map.grid.values()
                    if cell.owner == constants.PLAYER_OWNER and cell.index != env.player_city.position
                    and env.occupant(cell.index, exclude=builder) is None)
        cell.set_terrain('GRASSLAND')
        builder.x, builder.y = cell.index
        renderer.selected_unit = env.units.index(builder)
        return env, renderer, builder, cell

    def test_production_key_seven_queues_builder_and_shows_next_quoted_cost(self):
        env, renderer = self.production_env()
        p = renderer.pygame
        for key in (p.K_p, p.K_7, p.K_ESCAPE):
            p.event.post(p.event.Event(p.KEYDOWN, key=key))
        renderer.human_loop()
        self.assertEqual([order.unit_type for order in env.player_city.queue], ['warrior', 'builder'])
        self.assertEqual(env.player_city.queue[-1].cost, 50)
        self.assertEqual(env.turn_number, 0)
        with patch.object(renderer, '_text', wraps=renderer._text) as labels:
            renderer.draw()
        self.assertIn('7: Builder (54)', ' '.join(call.args[0] for call in labels.call_args_list))

    def test_builder_panel_builds_farm_spending_charge_without_ticking_world(self):
        env, renderer, builder, cell = self.builder_env()
        before_turn = env.turn_number
        before_progress = [city.queue[0].progress for city in env.cities]
        p = renderer.pygame
        for key in (p.K_c, p.K_i, p.K_1, p.K_ESCAPE):
            p.event.post(p.event.Event(p.KEYDOWN, key=key))
        renderer.human_loop()
        self.assertTrue(renderer.builder_menu)
        self.assertFalse(renderer.city_menu)
        self.assertFalse(renderer.production_menu)
        self.assertFalse(renderer.research_menu)
        self.assertEqual(cell.improvement_type, 'farm')
        self.assertEqual(builder.build_charges, 2)
        self.assertEqual(builder.moves_remaining, 0)
        self.assertEqual(env.turn_number, before_turn)
        self.assertEqual([city.queue[0].progress for city in env.cities], before_progress)
        with patch.object(renderer, '_text', wraps=renderer._text) as labels:
            renderer.draw()
        text = ' '.join(call.args[0] for call in labels.call_args_list)
        self.assertIn('Civilian - Charges 2', text)
        self.assertIn('Improvement: Farm', text)

    def test_unavailable_builder_action_explains_requirement_without_mutation(self):
        env, renderer, builder, _ = self.builder_env()
        before = env.get_observation()
        p = renderer.pygame
        for key in (p.K_i, p.K_2, p.K_ESCAPE):
            p.event.post(p.event.Event(p.KEYDOWN, key=key))
        renderer.human_loop()
        self.assertTrue(renderer.builder_message)
        self.assertEqual(env.get_observation(), before)
        self.assertEqual(builder.build_charges, 3)
        self.assertEqual(builder.moves_remaining, 2)

    def test_hidden_resource_name_yields_and_map_marker_wait_for_its_reveal_technology(self):
        env, renderer = self.production_env()
        cell = next(cell for cell in env.map.grid.values() if env.occupant(cell.index) is None)
        cell.set_terrain('TERRAIN_GRASS_HILLS')
        p = renderer.pygame
        x, y = renderer._position(cell.index)
        area = p.Rect(x, y, renderer.size, renderer.size)
        renderer.draw()
        without_resource = p.image.tostring(renderer.surface.subsurface(area), 'RGB')
        cell.set_resource('RESOURCE_IRON')
        renderer.draw()
        hidden = p.image.tostring(renderer.surface.subsurface(area), 'RGB')
        details = ' '.join(renderer._tile_details(cell))
        self.assertEqual(hidden, without_resource)
        self.assertNotIn('Iron', details)
        self.assertIn('Science 0', details)
        env.player_research.completed.update(('mining', 'bronze_working'))
        renderer.draw()
        self.assertNotEqual(p.image.tostring(renderer.surface.subsurface(area), 'RGB'), hidden)
        details = ' '.join(renderer._tile_details(cell))
        self.assertIn('Resource: Iron', details)
        self.assertIn('Science 1', details)

    def test_research_key_nine_selects_sailing_without_ticking_and_closes_builder_panel(self):
        env, renderer = self.production_env()
        p = renderer.pygame
        for key in (p.K_i, p.K_t, p.K_9, p.K_ESCAPE):
            p.event.post(p.event.Event(p.KEYDOWN, key=key))
        renderer.human_loop()
        self.assertTrue(renderer.research_menu)
        self.assertFalse(renderer.builder_menu)
        self.assertEqual(env.player_research.current, 'sailing')
        self.assertEqual(env.turn_number, 0)
        self.assertEqual(env.player_research.progress['sailing'], 0)

    def test_capture_of_selected_builder_keeps_later_keyboard_input_in_bounds(self):
        env, renderer, builder, _ = self.builder_env()
        env.units[0].x, env.units[0].y = 7, 7
        builder.x, builder.y = 2, 1
        enemy, reason = env.spawn_unit(env.city, 'warrior')
        self.assertIsNone(reason)
        enemy.x, enemy.y = 1, 1
        p = renderer.pygame
        for key in (p.K_RETURN, p.K_d, p.K_ESCAPE):
            p.event.post(p.event.Event(p.KEYDOWN, key=key))
        renderer.human_loop()
        self.assertNotIn(builder, env.units)
        self.assertEqual(builder.owner, constants.DEFENDER_OWNER)
        self.assertEqual(renderer.selected_unit, 0)
        self.assertEqual(len(env.units), 1)


@unittest.skipUnless(importlib.util.find_spec('pygame'), 'optional pygame not installed')
class EmpireRendererTests(unittest.TestCase):
    def setUp(self):
        self.environment = patch.dict(os.environ, {
            'SDL_VIDEODRIVER': 'dummy', 'SDL_AUDIODRIVER': 'dummy', 'PYGAME_HIDE_SUPPORT_PROMPT': '1',
        })
        self.environment.start()
        self.addCleanup(self.environment.stop)

    def test_draws_borders_roads_units_ships_and_both_players_status(self):
        import random
        from empire import EmpireConfig, EmpireGame
        from renderer import PLAYER_COLORS, ROAD_COLOR, EmpireRenderer
        env = EmpireGame(EmpireConfig(map_type='islands', turn_limit=40), seed=3, render=True)
        env.reset(seed=3)
        self.addCleanup(env.close)
        rng = random.Random(3)
        for _ in range(25):
            env.step(env.guided_action(rng))
        self.assertTrue(env.render_frame())
        renderer = env._renderer
        self.assertIsInstance(renderer, EmpireRenderer)
        surface = renderer.surface
        city = env.player_cities(0)[0]
        polygon = renderer._polygon(city.position)
        (x1, y1), (x2, y2) = polygon[3], polygon[4]  # The city's lower-left side carries its owner's outline.
        self.assertEqual(tuple(surface.get_at((round((x1 + x2) / 2), round((y1 + y2) / 2))))[:3], PLAYER_COLORS[0])
        # A road between two non-city tiles is drawn through the middle of their shared side.
        occupied = set(env.city_at) | {u.position for u in env.units}
        first, second = next((p, q) for p in sorted(env.map.grid) for q in env._neighbors(p)
                             if env._land(p) and env._land(q) and not {p, q} & occupied
                             and p not in env.resources and q not in env.resources)
        env.roads |= {first, second}
        renderer.draw()
        (x1, y1), (x2, y2) = renderer._center(first), renderer._center(second)
        self.assertEqual(tuple(surface.get_at((int((x1 + x2) / 2), int((y1 + y2) / 2))))[:3], ROAD_COLOR)
        galley = env._add_unit(1, 'galley', next(p for p in sorted(env.map.grid)
                                                if env.map.grid[p].terrain_type == 'COAST'
                                                and p not in env.military_at))
        renderer.draw()
        cx, cy = renderer._position(galley.position)
        self.assertEqual(tuple(surface.get_at((int(cx + renderer.size * .5), int(cy + renderer.size * .5))))[:3],
                         PLAYER_COLORS[1])
        p = renderer.pygame
        p.event.post(p.event.Event(p.KEYDOWN, key=p.K_ESCAPE))
        self.assertFalse(env.render_frame())
        self.assertTrue(env.quit)
        self.assertIn('Weasels', env.status_text(1))


if __name__ == '__main__':
    unittest.main()
