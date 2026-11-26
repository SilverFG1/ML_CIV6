"""Optional Pygame display and playback controls for the simulation."""

import math
import time

import constants
from class_hex import direction_between, neighbor_positions
from economy import BUILDING_SPECS
from icons import IconSet

TERRITORY_COLORS = {
    constants.DEFENDER_OWNER: (240, 135, 85),
    constants.PLAYER_OWNER: (100, 190, 255),
}

YIELD_STYLES = {
    'food': ('F', (160, 235, 120)),
    'production': ('P', (255, 195, 110)),
    'gold': ('G', (255, 225, 90)),
    'science': ('S', (130, 205, 255)),
    'culture': ('C', (220, 160, 255)),
    'faith': ('Fa', (235, 235, 235)),
}

TERRAIN_COLORS = {
    'GRASS': (107, 137, 78),
    'PLAINS': (158, 149, 85),
    'DESERT': (199, 174, 113),
    'TUNDRA': (124, 133, 116),
    'SNOW': (210, 222, 222),
    'COAST': (68, 137, 164),
    'OCEAN': (37, 79, 121),
}

CITY_FOCUSES = ('balanced', 'food', 'production', 'science')

# The production frame labels units in text; the training view draws an icon badge
# for each unit type (icons.py). Warriors share the plain unit sprite.
UNIT_LABELS = {
    'spearman': ('SPEARMAN', (170, 215, 255)),
    'heavy_chariot': ('CHARIOT', (235, 160, 235)),
    'slinger': ('SLINGER', (255, 190, 130)),
    'archer': ('ARCHER', (255, 235, 140)),
    'battering_ram': ('RAM', (200, 200, 200)),
    'builder': ('BUILDER', (175, 235, 175)),
}
RAIDER_COLOR = (255, 110, 100)
RIVER_COLOR = (64, 140, 225)
# Polygon corner indices (from _polygon) for the side facing each neighbour.
SIDE_CORNERS = {'NE': (0, 1), 'E': (1, 2), 'SE': (2, 3), 'SW': (3, 4), 'W': (4, 5), 'NW': (5, 0)}
LAND_COLORS = {'GRASSLAND': (107, 137, 78), 'PLAINS': (158, 150, 84), 'DESERT': (214, 190, 126),
               'TUNDRA': (122, 128, 106), 'SNOW': (224, 229, 236)}
WATER_COLORS = {'COAST': (80, 140, 192), 'OCEAN': (40, 78, 130)}
MOUNTAIN_COLOR, PEAK_COLOR = (99, 109, 121), (165, 175, 185)
FOREST_COLOR = (42, 89, 56)
YIELD_COLORS = {'food': (104, 200, 88), 'production': (214, 130, 56), 'gold': (240, 206, 72),
                'science': (90, 160, 235), 'culture': (190, 110, 220), 'faith': (236, 236, 236)}
TERRITORY_COLOR, CITIZEN_COLOR = (232, 72, 72), (250, 250, 250)
MONUMENT_COLOR, GRANARY_COLOR, GRANARY_ROOF = (214, 208, 196), (206, 164, 92), (150, 104, 56)
# Horizontal position of each building's icon on the city tile.
BUILDING_SPOTS = {'monument': .24, 'granary': .76}
# District tiles are outlined in their badge colour and labelled under the icon.
DISTRICT_STYLES = {
    'campus': ('CAMPUS', (96, 158, 232)),
    'holy_site': ('HOLY SITE', (228, 168, 58)),
    'encampment': ('ENCAMP', (214, 66, 66)),
}
BLOCKED_COLOR = constants.COLOR_RED
FOUNDED_COLOR = constants.COLOR_PURPLE
STATUS_ICON = 18
WALL_COLOR = (196, 184, 156)
RUINED_WALL_COLOR = (112, 102, 90)
WALL_OUTLINE = (70, 62, 52)


class Renderer:
    def __init__(self, env):
        try:
            import pygame
        except ImportError as exc:
            raise RuntimeError('Rendering requires: python -m pip install -r requirements-render.txt') from exc
        self.pygame = pygame
        self.env = env
        pygame.display.init()
        pygame.font.init()
        self.size = max(20, min(96, int(1180 / (env.config.width + .5)),
                               int(720 / (env.config.height * .75 + .25))))
        self.margin = 24
        self.production_enabled = getattr(env, 'production_enabled', False)
        self.font = pygame.font.SysFont('Segoe UI', 16)
        self.small_font = pygame.font.SysFont('Segoe UI', max(11, min(16, self.size // 5)))
        self.yield_font = pygame.font.SysFont('Segoe UI', max(8, min(14, self.size // 7)), bold=True)
        self.icons = IconSet(pygame)
        self.map_width = max(640, int((env.config.width + .5) * self.size) + 2 * self.margin)
        self.sidebar_width = 344 if self.production_enabled else 0
        self.width = self.map_width + self.sidebar_width
        # Text panel under the map; the economy adds a line or two.
        self.panel_height = self._panel_height()
        self.footer_height = 320 if self.production_enabled else max(264, self.panel_height)
        if not self.production_enabled:
            self.panel_height = self.footer_height
        height = int((env.config.height * .75 + .25) * self.size) + 2 * self.margin + self.footer_height
        if self.production_enabled:
            height = max(720, height)
        self.surface = pygame.display.set_mode((self.width, height))
        pygame.display.set_caption('ML_CIV6 — training and evaluation')
        self.clock = pygame.time.Clock()
        self.paused = False
        self.delay_ms = None
        self._open = True
        self.selected_unit = 0
        self.show_yields = True
        self.show_borders = True
        self.production_menu = False
        self.production_message = ''
        self.research_menu = False
        self.research_message = ''
        self.city_menu = False
        self.city_message = ''
        self.builder_menu = False
        self.builder_message = ''
        self.images = {}
        for name, path in [('unit', 'data/Otter_Warrior.png'), ('city', 'data/Ottertopia.png')]:
            loaded = pygame.image.load(constants.resource_path(path)).convert_alpha()
            self.images[name] = pygame.transform.smoothscale(loaded, (self.size, self.size))

    def _panel_height(self):
        """Room for the status rows, with a spare row once the economy runs, and the controls."""
        width = self.map_width - 2 * self.margin
        rows = self._field_rows(self.status_fields(), width)
        if self.env.economy is not None:
            rows += self._field_rows(self.env.economy.status_fields(), width) + 1
        elif self.env.config.economy:
            rows += 3
        return 118 + 22 * (rows - 1)

    def _icon(self, name, pos, size):
        self.surface.blit(self.icons.get(name, max(1, int(size))), (int(pos[0]), int(pos[1])))

    def _field_layout(self, fields, width):
        """Place (icon, text) fields left to right, wrapping at width: [(row, x, field)]."""
        placed, row, x = [], 0, 0
        for field in fields:
            icon, text = field
            field_width = self.font.size(text)[0] + (STATUS_ICON + 4 if icon else 0)
            if x and x + field_width > width:
                row, x = row + 1, 0
            placed.append((row, x, field))
            x += field_width + self.font.size('   ')[0]
        return placed

    def _field_rows(self, fields, width):
        placed = self._field_layout(fields, width)
        return placed[-1][0] + 1 if placed else 0

    def _draw_fields(self, fields, pos):
        """Draw status fields with their icons; return the number of rows used."""
        placed = self._field_layout(fields, self.surface.get_width() - 2 * self.margin)
        for row, x, (icon, text) in placed:
            x, y = pos[0] + x, pos[1] + 22 * row
            if icon:
                self._icon(icon, (x, y + 1), STATUS_ICON)
                x += STATUS_ICON + 4
            self._text(text, (x, y))
        return placed[-1][0] + 1 if placed else 0

    def _position(self, position):
        x, y = position
        return (int(self.margin + (x + .5 * (y % 2)) * self.size),
                int(self.margin + y * self.size * .75))

    def _polygon(self, position):
        x, y = self._position(position)
        s = self.size
        return [(x + s / 2, y), (x + s, y + s / 4), (x + s, y + 3 * s / 4),
                (x + s / 2, y + s), (x, y + 3 * s / 4), (x, y + s / 4)]

    def _text(self, text, pos, color=(235, 235, 235), small=False):
        font = self.small_font if small else self.font
        self.surface.blit(font.render(text, True, color), pos)

    def _wrapped_text(self, text, pos, width=None):
        width = self.map_width - 2 * self.margin if width is None else width
        lines = ['']
        for word in text.split():
            proposed = (lines[-1] + ' ' + word).strip()
            if lines[-1] and self.font.size(proposed)[0] > width:
                lines.append(word)
            else:
                lines[-1] = proposed
        for index, line in enumerate(lines):
            self._text(line, (pos[0], pos[1] + 22 * index))
        return len(lines)

    def _draw_production_yields(self, cell):
        yields = self.env.tile_yields(cell) if self.production_enabled else cell.yields
        entries = [(f'{amount}{YIELD_STYLES[kind][0]}', YIELD_STYLES[kind][1])
                   for kind, amount in yields.items() if amount]
        if not entries:
            return
        p = self.pygame
        labels = [self.yield_font.render(text, True, color) for text, color in entries]
        gap, padding = 3, 3
        width = sum(label.get_width() for label in labels) + gap * (len(labels) - 1) + 2 * padding
        height = self.yield_font.get_height() + 2
        badge = p.Surface((width, height), p.SRCALPHA)
        p.draw.rect(badge, (20, 31, 25, 230), badge.get_rect(), border_radius=3)
        offset = padding
        for label in labels:
            badge.blit(label, (offset, 1))
            offset += label.get_width() + gap
        # Fit compact maps too; hovering always provides full-size yield text.
        scale = min(1, self.size * .72 / width, self.size * .22 / height)
        if scale < 1:
            badge = p.transform.smoothscale(badge, (max(1, int(width * scale)), max(1, int(height * scale))))
        x, y = self._position(cell.index)
        self.surface.blit(badge, (int(x + (self.size - badge.get_width()) / 2),
                                  int(y + self.size * .78)))

    def _cell_at_pixel(self, position):
        px, py = position
        for cell in self.env.map.grid.values():
            x, y = self._position(cell.index)
            if not (x <= px <= x + self.size and y <= py <= y + self.size):
                continue
            polygon = self._polygon(cell.index)
            if all((end[0] - start[0]) * (py - start[1]) >=
                   (end[1] - start[1]) * (px - start[0])
                   for start, end in zip(polygon, polygon[1:] + polygon[:1])):
                return cell
        return None

    def _owner_label(self, owner):
        if owner is None:
            return 'Unclaimed'
        if owner == constants.DEFENDER_OWNER:
            return self.env.city.name_instance
        return 'You' if owner == constants.PLAYER_OWNER else owner

    def _draw_borders(self):
        p = self.pygame
        width = max(2, self.size // 24)
        for position, direction, owner in self.env.map.border_edges():
            polygon = self._polygon(position)
            edge = constants.DIRECTIONS.index(direction)
            start, end = polygon[edge], polygon[(edge + 1) % 6]
            x, y = self._position(position)
            center = (x + self.size / 2, y + self.size / 2)
            # Inset each owner's stroke so adjoining factions keep both colors.
            inset = [tuple(round(c + (v - c) * .96) for c, v in zip(center, vertex))
                     for vertex in (start, end)]
            p.draw.line(self.surface, (30, 34, 39), inset[0], inset[1], width + 2)
            p.draw.line(self.surface, TERRITORY_COLORS.get(owner, constants.COLOR_WHITE),
                        inset[0], inset[1], width)

    def _terrain_color(self, cell):
        color = TERRAIN_COLORS.get(cell.base_type, (99, 109, 121))
        if cell.is_water and cell.base_type not in ('COAST', 'OCEAN'):
            color = TERRAIN_COLORS['COAST']
        if cell.is_mountain:
            color = tuple((base + rock) // 2 for base, rock in zip(color, (115, 123, 132)))
        feature = cell.feature_type
        if feature == 'FEATURE_FOREST':
            color = (42, 89, 56)
        elif feature == 'FEATURE_JUNGLE':
            color = (47, 117, 69)
        elif feature == 'FEATURE_MARSH':
            color = (91, 134, 119)
        elif feature == 'FEATURE_FLOODPLAINS':
            color = (146, 156, 93)
        elif feature == 'FEATURE_ICE':
            color = (157, 199, 212)
        return color

    def _draw_terrain_details(self, cell):
        """Draw landform and feature markers independently of the base color."""
        p = self.pygame
        x, y = self._position(cell.index)
        s = self.size
        stroke = max(1, s // 32)
        if cell.is_mountain:
            p.draw.polygon(self.surface, (175, 183, 187),
                           [(x + s * .2, y + s * .7), (x + s * .5, y + s * .2),
                            (x + s * .8, y + s * .7)])
            p.draw.polygon(self.surface, (227, 235, 235),
                           [(x + s * .4, y + s * .38), (x + s * .5, y + s * .2),
                            (x + s * .6, y + s * .38)])
        elif cell.is_hills:
            for offset in (.16, .43):
                p.draw.lines(self.surface, (88, 94, 72), False,
                             [(x + s * offset, y + s * .64),
                              (x + s * (offset + .17), y + s * .4),
                              (x + s * (offset + .34), y + s * .64)], stroke)
        feature = cell.feature_type
        if feature in ('FEATURE_FOREST', 'FEATURE_JUNGLE'):
            for offset in (.28, .55):
                px = x + s * offset
                p.draw.line(self.surface, (111, 85, 48), (px, y + s * .58), (px, y + s * .35), stroke)
                if feature == 'FEATURE_FOREST':
                    p.draw.polygon(self.surface, (116, 166, 94),
                                   [(px - s * .13, y + s * .45), (px, y + s * .2),
                                    (px + s * .13, y + s * .45)])
                else:
                    p.draw.circle(self.surface, (117, 187, 91), (round(px), round(y + s * .32)), max(2, round(s * .13)))
        elif feature in ('FEATURE_MARSH', 'FEATURE_FLOODPLAINS'):
            water = (104, 186, 195)
            for row in (.38, .55):
                p.draw.line(self.surface, water, (x + s * .2, y + s * row), (x + s * .75, y + s * row), stroke)
            if feature == 'FEATURE_MARSH':
                for offset in (.3, .5, .65):
                    p.draw.line(self.surface, (193, 199, 127), (x + s * offset, y + s * .59),
                                (x + s * (offset - .04), y + s * .27), stroke)
        elif feature == 'FEATURE_OASIS':
            p.draw.ellipse(self.surface, (73, 164, 183), (x + s * .2, y + s * .39, s * .57, s * .24))
            p.draw.line(self.surface, (132, 100, 57), (x + s * .58, y + s * .5), (x + s * .62, y + s * .23), stroke)
            p.draw.lines(self.surface, (69, 135, 64), False,
                         [(x + s * .43, y + s * .31), (x + s * .62, y + s * .23),
                          (x + s * .8, y + s * .32)], stroke + 1)
        elif feature == 'FEATURE_ICE':
            p.draw.polygon(self.surface, (232, 247, 247),
                           [(x + s * .2, y + s * .43), (x + s * .4, y + s * .24),
                            (x + s * .72, y + s * .34), (x + s * .8, y + s * .59),
                            (x + s * .5, y + s * .66)])
        elif feature is not None:
            # All other base features are natural wonders. Their shared gold
            # marker remains readable at small sizes; hovering names the wonder.
            p.draw.polygon(self.surface, (245, 211, 111),
                           [(x + s * .5, y + s * .18), (x + s * .73, y + s * .42),
                            (x + s * .5, y + s * .66), (x + s * .27, y + s * .42)], stroke + 1)
            if s >= 36:
                self._text('NW', (x + s * .37, y + s * .3), (255, 235, 172), small=True)

    def _tile_details(self, cell):
        if cell is None:
            return ['Hover a tile to inspect its terrain, feature, movement, defense, owner, and yields.']
        access = 'Blocked for land units' if cell.block_path else 'Land passable'
        if self.production_enabled and cell.is_water and not cell.static_impassable:
            if cell.base_type == 'OCEAN':
                access = 'Deep ocean: inaccessible'
            elif 'sailing' in self.env.player_research.completed:
                access = 'Water: Builders can enter'
            else:
                access = 'Water: Builders need Sailing'
        citizen = ''
        if self.production_enabled:
            city = self.env.player_city
            if cell.index == city.position:
                citizen = ' - City center: always worked'
            elif cell.index in city.pinned_tiles:
                citizen = ' - Citizen: pinned'
            elif cell.index in city.worked_tiles:
                citizen = ' - Citizen: working'
            elif cell.owner == constants.PLAYER_OWNER:
                citizen = ' - Citizen: unworked'
        details = [f'Tile {cell.index} - {cell.display_name} - Owner: {self._owner_label(cell.owner)}',
                   f'Move {cell.movement_cost} - Defense {cell.defense_bonus:+g} - {access}{citizen}']
        yields = cell.yields
        if self.production_enabled:
            from land_development import RESOURCE_SPECS, IMPROVEMENT_SPECS
            resource = self.env.visible_resource(cell)
            resource_name = RESOURCE_SPECS[resource]['name'] if resource else 'None visible'
            improvement_name = (IMPROVEMENT_SPECS[cell.improvement_type]['name']
                                if cell.improvement_type else 'None')
            details.append(f'Resource: {resource_name} - Improvement: {improvement_name}')
            yields = self.env.tile_yields(cell)
        details.append('   '.join(f'{kind.title()} {amount}' for kind, amount in yields.items()))
        return details

    def _draw_land_development(self, cell):
        if not self.production_enabled:
            return
        from land_development import RESOURCE_SPECS
        p = self.pygame
        x, y = self._position(cell.index)
        s = self.size
        resource = self.env.visible_resource(cell)
        if resource:
            spec = RESOURCE_SPECS[resource]
            category = spec['resource_class'].upper()
            color = ((225, 155, 135) if category.endswith('STRATEGIC') else
                     (220, 185, 245) if category.endswith('LUXURY') else (235, 225, 155))
            label = self.yield_font.render(spec['name'][:2].upper(), True, color)
            area = p.Rect(round(x + s * .06), round(y + s * .43), label.get_width() + 5, label.get_height() + 2)
            p.draw.rect(self.surface, (28, 35, 39), area, border_radius=3)
            self.surface.blit(label, (area.x + 2, area.y + 1))
        kind = cell.improvement_type
        if not kind:
            return
        center = (round(x + s * .8), round(y + s * .55))
        r = max(3, round(s * .09))
        p.draw.circle(self.surface, (25, 36, 33), center, r + 2)
        color = (245, 207, 126)
        if kind in ('farm', 'plantation'):
            for offset in (-r // 2, 0, r // 2):
                p.draw.line(self.surface, color, (center[0] - r, center[1] + offset),
                            (center[0] + r, center[1] + offset), 1)
        elif kind in ('mine', 'quarry'):
            p.draw.polygon(self.surface, color, [(center[0] - r, center[1] + r),
                                                (center[0], center[1] - r),
                                                (center[0] + r, center[1] + r)], 1)
            if kind == 'quarry':
                p.draw.line(self.surface, color, (center[0] - r, center[1]), (center[0] + r, center[1]), 1)
        elif kind == 'fishing_boats':
            p.draw.line(self.surface, color, (center[0], center[1] - r), (center[0], center[1] + r), 1)
            p.draw.polygon(self.surface, color, [(center[0], center[1] - r),
                                                (center[0] + r, center[1]), (center[0], center[1])], 1)
            p.draw.line(self.surface, color, (center[0] - r, center[1] + r), (center[0] + r, center[1] + r), 1)
        else:
            p.draw.rect(self.surface, color, (center[0] - r, center[1] - r, 2 * r, 2 * r), 1)
            if kind == 'camp':
                p.draw.line(self.surface, color, (center[0] - r, center[1] + r), (center[0], center[1] - r), 1)

    def _clamp_selection(self):
        self.selected_unit = max(0, min(self.selected_unit, max(0, len(self.env.units) - 1)))

    def _draw_builder_menu(self, x, y, width):
        self._clamp_selection()
        self._text('BUILDER ACTIONS', (x, y), (175, 235, 175))
        y += 30
        if not self.env.units or not self.env.units[self.selected_unit].civilian:
            y += self._wrapped_text('Select a builder with Tab. Queue one from production with P, then 7.',
                                    (x, y), width) * 22
        else:
            from land_development import RESOURCE_SPECS, IMPROVEMENT_SPECS
            unit = self.env.units[self.selected_unit]
            cell = self.env.map.grid[unit.position]
            self._text(f'{unit.name_instance}', (x, y))
            y += 24
            self._text(f'Charges {unit.build_charges} - Movement {unit.moves_remaining:g}/{unit.max_moves:g}', (x, y))
            y += 26
            y += self._wrapped_text(cell.display_name, (x, y), width) * 22
            resource = self.env.visible_resource(cell)
            self._text('Resource: ' + (RESOURCE_SPECS[resource]['name'] if resource else 'None visible'), (x, y))
            y += 22
            self._text('Improvement: ' + (IMPROVEMENT_SPECS[cell.improvement_type]['name']
                                        if cell.improvement_type else 'None'), (x, y))
            y += 30
            for index, action in enumerate(self.env.unit_builder_actions(self.selected_unit)):
                color = (235, 235, 235) if action['legal'] else (160, 170, 175)
                status = 'Ready' if action['legal'] else 'Unavailable'
                self._text(f'{index + 1}: {action["name"]} - {status}', (x, y), color)
                y += 26
            y += self._wrapped_text('Choose an unavailable action to see its requirement.', (x, y + 4), width) * 22 + 10
        y += 14
        y += self._wrapped_text('I: close   Tab: unit   P: production   T: research   C: city   Space / Enter: end turn',
                                (x, y), width) * 22 + 10
        if self.builder_message:
            self._wrapped_text(self.builder_message, (x, y), width)

    def _draw_citizens(self):
        if not self.production_enabled or not self.city_menu:
            return
        city = self.env.player_city
        for position in city.worked_tiles:
            x, y = self._position(position)
            pinned = position in city.pinned_tiles
            color = (255, 215, 110) if pinned else (155, 220, 255)
            center = (round(x + self.size * .8), round(y + self.size * .32))
            radius = max(3, round(self.size * .1))
            self.pygame.draw.circle(self.surface, (21, 34, 42), center, radius + 2)
            self.pygame.draw.circle(self.surface, color, center, radius, max(1, self.size // 40))
            if self.size >= 44:
                self._text('P' if pinned else 'W', (center[0] - 4, center[1] - 9), color, small=True)

    @staticmethod
    def _growth_label(city):
        if city.food_surplus < 0:
            turns = city.starvation_turns_remaining
            return f'Starvation in {turns} turn{"s" if turns != 1 else ""}' if turns is not None else 'Food deficit'
        turns = city.growth_turns_remaining
        return f'Growth in {turns} turn{"s" if turns != 1 else ""}' if turns is not None else 'No growth'

    def _draw_city_food(self, city, x, y, width):
        y += self._wrapped_text(f'Food {city.food_per_turn:g} - {city.food_consumption:g} consumed = '
                                f'{city.food_surplus:+g}/turn', (x, y), width) * 22
        y += self._wrapped_text(f'Stored {city.food_stockpile:g}/{city.growth_threshold:g} - '
                                f'{self._growth_label(city)}', (x, y), width) * 22
        return y

    def _draw_city_short(self, x, y):
        for city in self.env.cities:
            self._text(f'{city.name_instance} Pop {city.population} - Food {city.food_surplus:+g} - '
                       f'P {city.production_per_turn:g}', (x, y), TERRITORY_COLORS[city.owner])
            y += 22
        return y

    def _draw_city_menu(self, x, y, width):
        city = self.env.player_city
        self._text('CITY MANAGEMENT', (x, y), (255, 220, 145))
        y += 30
        self._text(f'{city.name_instance} - Population {city.population}', (x, y), TERRITORY_COLORS[city.owner])
        y = self._draw_city_food(city, x, y + 26, width)
        y += self._wrapped_text(f'Production {city.production_per_turn:g}/turn - '
                                f'Science {city.science_per_turn:g}/turn', (x, y), width) * 22
        totals = city.total_yields
        y += self._wrapped_text(f'Gold {totals["gold"]:g} - Culture {totals["culture"]:g} - '
                                f'Faith {totals["faith"]:g}', (x, y), width) * 22 + 12
        self._text(f'Citizens working {len(city.worked_tiles)}/{city.population} - Idle {city.idle_citizens}', (x, y))
        y += 24
        self._text(f'Pinned tiles {len(city.pinned_tiles)} - Focus: {city.focus.title()}', (x, y))
        y += 32
        self._text('Choose a citizen focus:', (x, y))
        y += 26
        for index, focus in enumerate(CITY_FOCUSES):
            selected = ' - Selected' if focus == city.focus else ''
            self._text(f'{index + 1}: {focus.title()}{selected}', (x, y),
                       (150, 210, 255) if focus == city.focus else (235, 235, 235))
            y += 24
        y += 12
        y += self._wrapped_text('Click an owned tile to pin or release a citizen. '
                                'The city center is always worked for free.', (x, y), width) * 22 + 10
        y += self._wrapped_text('Blue W: working   Gold P: pinned   '
                                'C: close   P: production   T: research   I: builder   Space / Enter: end turn', (x, y), width) * 22 + 10
        if self.city_message:
            self._wrapped_text(self.city_message, (x, y), width)

    def _draw_research(self, x, y, width, compact=False):
        from research import TECHNOLOGIES

        self._text('RESEARCH', (x, y), (150, 210, 255))
        y += 28
        for owner in (constants.PLAYER_OWNER, constants.DEFENDER_OWNER):
            state = self.env.research_for(owner)
            rate = self.env.science_per_turn(owner)
            name = 'You' if owner == constants.PLAYER_OWNER else self.env.city.name_instance
            if compact:
                if state.current is None:
                    self._text(f'{name} - All technologies researched', (x, y), TERRITORY_COLORS[owner])
                    label = f'{rate:g} science/turn'
                else:
                    spec = TECHNOLOGIES[state.current]
                    self._text(f'{name}: {spec.name} {state.progress[state.current]:g}/{spec.cost}',
                               (x, y), TERRITORY_COLORS[owner])
                    turns = state.turns_remaining(rate)
                    eta = f'{turns} turn{"s" if turns != 1 else ""}' if turns is not None else 'No science income'
                    label = f'{rate:g} science/turn - {eta}'
                self._text(label, (x, y + 22))
                y += 47
                continue
            self._text(f'{name} - {rate:g} science/turn', (x, y), TERRITORY_COLORS[owner])
            y += 23
            if state.current is None:
                self._text('All technologies researched', (x, y))
                y += 29
                continue
            spec = TECHNOLOGIES[state.current]
            progress = state.progress[state.current]
            self._text(f'{spec.name} - {progress:g}/{spec.cost}', (x, y))
            y += 23
            self.pygame.draw.rect(self.surface, (48, 62, 70), (x, y, width, 8), border_radius=3)
            filled = int(width * min(1, progress / spec.cost))
            if filled:
                self.pygame.draw.rect(self.surface, (130, 205, 255), (x, y, filled, 8), border_radius=3)
            y += 13
            turns = state.turns_remaining(rate)
            eta = f'{turns} turn{"s" if turns != 1 else ""} remaining' if turns is not None else 'No science income'
            self._text(eta, (x, y))
            y += 31
        return y

    def _draw_research_menu(self, x, y, width):
        from research import TECHNOLOGIES

        state = self.env.player_research
        available = state.available_technologies()
        self._text('Choose research (science cost):', (x, y), (150, 210, 255))
        y += 28
        for index, (identifier, spec) in enumerate(TECHNOLOGIES.items()):
            if identifier in state.completed:
                status, color = 'Completed', (155, 205, 150)
            elif identifier == state.current:
                status, color = 'Selected', (130, 205, 255)
            elif identifier in available:
                status, color = 'Available', (235, 235, 235)
            else:
                status, color = 'Locked', (165, 170, 175)
            self._text(f'{index + 1}: {spec.name} ({spec.cost}) - {status}', (x, y), color)
            y += 22
            requirements = ', '.join(TECHNOLOGIES[tech].name for tech in spec.prerequisites) or 'None'
            if spec.prerequisites:
                self._text(f'Requires: {requirements}', (x + 12, y), (175, 185, 195))
                y += 25
            else:
                y += 3
        return y

    def _draw_production(self):
        p = self.pygame
        x, y = self.map_width + 16, self.margin
        width = self.sidebar_width - 32
        p.draw.rect(self.surface, (20, 30, 39), (self.map_width, 0, self.sidebar_width, self.surface.get_height()))
        if self.builder_menu:
            self._draw_builder_menu(x, y, width)
            return
        if self.city_menu:
            self._draw_city_menu(x, y, width)
            return
        if self.research_menu:
            y = self._draw_research(x, y, width, compact=True)
            y = self._draw_city_short(x, y)
            y = self._draw_research_menu(x, y + 4, width)
            y += self._wrapped_text('T: close   P: production   C: city   I: builder   Space / Enter: end turn', (x, y + 6), width) * 22 + 14
            if self.research_message:
                self._wrapped_text(self.research_message, (x, y), width)
            return
        if self.production_menu:
            y = self._draw_research(x, y, width, compact=True)
        self._text('CITY PRODUCTION', (x, y), (255, 220, 145))
        y += 32
        for city in self.env.cities:
            rate = city.production_per_turn
            self._text(f'{city.name_instance} - Pop {city.population} - {rate:g} production/turn',
                       (x, y), TERRITORY_COLORS[city.owner])
            y += 24
            if self.production_menu:
                if city.queue:
                    order = city.queue[0]
                    label = f'{order.unit_type.replace("_", " ").title()} {min(order.progress, order.cost):g}/{order.cost}'
                else:
                    label = city.production_status
                self._text(label, (x, y))
                y += 30
                continue
            y = self._draw_city_food(city, x, y, width)
            if city.queue:
                order = city.queue[0]
                turns = city.turns_remaining
                eta = (f'{turns} turn{"s" if turns != 1 else ""} remaining' if turns
                       else city.production_status if city.production_status.startswith('Ready') else 'Ready next turn')
                self._text(f'{order.unit_type.replace("_", " ").title()} - {min(order.progress, order.cost):g}/{order.cost}', (x, y))
                y += 24
                p.draw.rect(self.surface, (48, 62, 70), (x, y, width, 10), border_radius=3)
                filled = int(width * min(1, order.progress / order.cost))
                if filled:
                    p.draw.rect(self.surface, TERRITORY_COLORS[city.owner], (x, y, filled, 10), border_radius=3)
                y += 17
                y += self._wrapped_text(eta, (x, y), width) * 22
                queued = ', '.join(order.unit_type.replace('_', ' ') for order in city.queue[1:])
                if queued:
                    next_order = city.queue[1].unit_type.replace('_', ' ')
                    extra = f' (+{len(city.queue) - 2} more)' if len(city.queue) > 2 else ''
                    y += self._wrapped_text(f'Next: {next_order}{extra}', (x, y), width) * 22
            else:
                y += self._wrapped_text(city.production_status, (x, y), width) * 22
            y += 24
        if not self.production_menu:
            y = self._draw_research(x, y, width, compact=True)
        if self.env.human:
            instructions = ('P: close   T: research   C: city   I: builder   Backspace: cancel last queued unit' if self.production_menu
                            else 'P: production   T: research   C: city   I: builder   Backspace: cancel last queued unit   '
                                 'Space / Enter: end turn   V: skip unit')
            lines = self._wrapped_text(instructions, (x, y), width)
            y += lines * 22 + 10
            if self.production_menu:
                from game import UNIT_SPECS, PRODUCTION_UNIT_TYPES
                self._text('Choose a unit (production cost):', (x, y))
                y += 24
                for index, kind in enumerate(PRODUCTION_UNIT_TYPES):
                    spec = UNIT_SPECS[kind]
                    unlocked = self.env.unit_unlocked(kind)
                    color = (235, 235, 235) if unlocked else (165, 170, 175)
                    cost = self.env.unit_production_cost(kind)
                    self._text(f'{index + 1}: {kind.replace("_", " ").title()} ({cost})', (x, y), color)
                    y += 22
                    if not unlocked:
                        from research import TECHNOLOGIES
                        self._text(f'Locked: needs {TECHNOLOGIES[spec.prereq_tech].name}', (x + 12, y), color)
                        y += 22
            if self.production_message:
                y += self._wrapped_text(self.production_message, (x, y), width) * 22 + 6
            if self.research_message:
                y += self._wrapped_text(self.research_message, (x, y), width) * 22 + 6
            if self.city_message and not self.production_menu:
                self._wrapped_text(self.city_message, (x, y), width)

    def draw(self):
        if self.production_enabled:
            return self._draw_production_frame()
        p = self.pygame
        self.surface.fill(constants.COLOR_DEFAULT_BG)
        for cell in self.env.map.grid.values():
            self._draw_tile(cell)
        self._draw_rivers()
        if self.show_borders:
            self._draw_borders()
        if self.show_borders and self.env.economy is not None:
            self._draw_territory()
        if self.show_yields:
            for cell in self.env.map.grid.values():
                self._draw_yields(cell)
        economy = self.env.economy
        if economy is not None:
            self._draw_city_systems(economy)
        cities = self.env.cities
        capital = self.env.capital
        towns = cities + ([capital] if capital is not None else [])
        raiders = self.env.living_raiders()
        # Cities first, so a unit standing in a captured city is drawn on top.
        for obj in towns + raiders + self.env.units:
            x, y = self._position(obj.position)
            is_city = obj in towns
            if obj in raiders:
                p.draw.polygon(self.surface, RAIDER_COLOR, self._polygon(obj.position), 3)
            if obj.alive or is_city:
                image = self.images['city' if is_city else 'unit']
                self.surface.blit(image, (x, y - self.size // 6))
                label = None
                if obj in self.env.units:
                    self._icon(f'unit_{obj.unit_type}', (x + self.size * .04, y + self.size * .18), self.size * .3)
                if obj is capital:
                    label = ('CAPITAL', (150, 200, 255)) if obj.alive else ('LOST', RAIDER_COLOR)
                elif obj in raiders:
                    label = ('RAIDER', RAIDER_COLOR)
                elif is_city and not obj.alive:
                    label = ('CAPTURED', (140, 230, 140))
                if label is not None:
                    self._text(label[0], (x + 2, y + 2), label[1], small=True)
            else:
                s = self.size
                p.draw.line(self.surface, constants.COLOR_RED, (x + s / 3, y + s / 3),
                            (x + 2 * s / 3, y + 2 * s / 3), 3)
                p.draw.line(self.surface, constants.COLOR_RED, (x + 2 * s / 3, y + s / 3),
                            (x + s / 3, y + 2 * s / 3), 3)
            if obj in cities:
                self._draw_walls(obj)
                self._draw_buildings(obj)
            self._text(f'{obj.name_instance} {obj.hp:.0f}', (x + 2, y + self.size * .7), small=True)
        if economy is not None and self.env.city.alive:
            # Drawn over units: a white token marks a worked tile, a red one a tile a unit is blocking.
            for positions, color in ((economy.worked_tiles(), CITIZEN_COLOR), (economy.blocked_tiles(), BLOCKED_COLOR)):
                for position in positions:
                    center = self.citizen_marker(position)
                    p.draw.circle(self.surface, color, center, max(3, self.size // 14))
                    p.draw.circle(self.surface, TERRITORY_COLOR if color == CITIZEN_COLOR else (30, 30, 30),
                                  center, max(3, self.size // 14), 2)
        if self.env.human and self.env.units:
            self._clamp_selection()
            unit = self.env.units[self.selected_unit]
            p.draw.polygon(self.surface, (255, 230, 100), self._polygon(unit.position), 3)
        y = self.surface.get_height() - self.panel_height + 9
        y += 22 * self._draw_fields(self.status_fields(), (self.margin, y))
        if self.env.economy is not None:
            y += 22 * self._draw_fields(self.env.economy.status_fields(), (self.margin, y))
        if self.env.human:
            controls = ('Tab: unit   Q/E/A/D/Z/X: move   Space: heal   F: shoot (archer/slinger)   '
                        'Y: yields   B: borders   R: restart   Esc: quit')
        else:
            controls = (f'Space: pause   Right: one turn   +/-: speed   Y: yields   B: borders   Esc: quit   '
                        f'Delay {self.delay_ms or 0}ms')
        control_lines = self._wrapped_text(controls, (self.margin, y + 5))
        if self.paused:
            self._text('PAUSED', (self.margin, y + 9 + 22 * control_lines), (255, 220, 100))
        y += 31 + 22 * control_lines
        for detail in self._tile_details(self._cell_at_pixel(p.mouse.get_pos())):
            y += 22 * self._wrapped_text(detail, (self.margin, y))
        p.display.flip()


    def _draw_production_frame(self):
        p = self.pygame
        self.surface.fill(constants.COLOR_DEFAULT_BG)
        for cell in self.env.map.grid.values():
            polygon = self._polygon(cell.index)
            color = self._terrain_color(cell)
            if self.show_borders and cell.owner is not None:
                tint = TERRITORY_COLORS.get(cell.owner, constants.COLOR_WHITE)
                color = tuple((4 * base + accent) // 5 for base, accent in zip(color, tint))
            p.draw.polygon(self.surface, color, polygon)
            p.draw.polygon(self.surface, (44, 64, 48), polygon, 1)
            self._draw_terrain_details(cell)
        self._draw_rivers()
        for obj in self.env.objects:
            if getattr(obj, 'status', None) == 'expended':
                continue
            x, y = self._position(obj.position)
            if obj.alive:
                cities = self.env.cities if self.production_enabled else [self.env.city]
                image = self.images['city' if obj in cities else 'unit']
                self.surface.blit(image, (x, y - self.size // 6))
                if obj in cities:
                    self._draw_walls(obj)
                    self._draw_buildings(obj)
                label = UNIT_LABELS.get(getattr(obj, 'unit_type', None))
                if label is not None:
                    self._text(label[0], (x + 2, y + 2), label[1], small=True)
            else:
                s = self.size
                p.draw.line(self.surface, constants.COLOR_RED, (x + s / 3, y + s / 3),
                            (x + 2 * s / 3, y + 2 * s / 3), 3)
                p.draw.line(self.surface, constants.COLOR_RED, (x + 2 * s / 3, y + s / 3),
                            (x + s / 3, y + 2 * s / 3), 3)
            color = (TERRITORY_COLORS[obj.owner] if self.production_enabled else (235, 235, 235))
            name = obj.name_instance
            if self.production_enabled and obj not in self.env.cities:
                name = obj.unit_type.replace('_', ' ').title()
            self._text(f'{name} {obj.hp:.0f}', (x + 2, y + self.size * .57), color, small=True)
        if self.show_borders:
            self._draw_borders()
        if self.show_yields:
            for cell in self.env.map.grid.values():
                self._draw_yields(cell)
        for cell in self.env.map.grid.values():
            self._draw_land_development(cell)
        self._draw_citizens()
        if self.env.human and self.env.units:
            self.selected_unit = min(self.selected_unit, len(self.env.units) - 1)
            unit = self.env.units[self.selected_unit]
            p.draw.polygon(self.surface, (255, 230, 100), self._polygon(unit.position), 3)
        y = self.surface.get_height() - self.footer_height + 9
        city = self.env.city
        outcome = self.env.last_info['outcome']
        self._text(f'Turn {self.env.turn_number}   City {city.hp:.0f}/{city.hp_max:.0f}   '
                   f'Walls {city.wall_hp:.0f}   {outcome.upper()}'
                   + ('   PAUSED' if self.paused else ''), (self.margin, y))
        if self.env.human:
            if self.production_enabled:
                if self.env.units:
                    unit = self.env.units[self.selected_unit]
                    status = ('Expended' if unit.status == 'expended' else 'Dead' if not unit.alive
                              else 'Ready' if unit.moves_remaining > 0 else 'Exhausted')
                    attack_status = ('ready' if unit.alive and not unit.support and unit.moves_remaining > 0
                                     and unit.attacks_remaining > 0 else 'unavailable')
                    ability = f'Civilian - Charges {unit.build_charges}' if unit.civilian else f'Attack {attack_status}'
                    selected = (f'Selected {self.selected_unit + 1}/{len(self.env.units)}: {unit.name_instance} - '
                                f'Move {unit.moves_remaining:g}/{unit.max_moves:g} - {ability} - {status}')
                else:
                    selected = 'No units - end your turn to continue city production.'
                status_lines = self._wrapped_text(selected, (self.margin, y + 27))
                y += status_lines * 22
                controls = ('Tab: unit   Q/E/A/D/Z/X: move / attack   F: shoot   '
                            'V: skip unit   Space / Enter: end turn   C: city   T: research   I: builder   R: restart   Y: yields   B: borders   Esc: quit')
            else:
                controls = 'Tab: unit   Q/E/A/D/Z/X: move   Space: heal   F: shoot (archer/slinger)   R: restart   Y: yields   B: borders   Esc: quit'
        else:
            controls = f'Space: pause   Right: one turn   +/-: speed   Y: yields   B: borders   Esc: quit   Delay {self.delay_ms or 0}ms'
        control_lines = self._wrapped_text(controls, (self.margin, y + 27))
        y += 31 + 22 * control_lines
        legend_lines = self._wrapped_text('Tile yields: F Food   P Production   G Gold   S Science   C Culture   Fa Faith. '
                                          'Borders: orange Ottertopia, blue You.',
                                          (self.margin, y))
        cell = self._cell_at_pixel(p.mouse.get_pos())
        detail_y = y + 4 + 22 * legend_lines
        for detail in self._tile_details(cell):
            detail_y += self._wrapped_text(detail, (self.margin, detail_y)) * 22
        if self.production_enabled:
            self._draw_production()
        p.display.flip()

    def _draw_city_systems(self, economy):
        """Farms, cities the settlers founded, districts and their buildings, and civilians."""
        p, s = self.pygame, self.size
        for position in economy.farms:
            x, y = self._position(position)
            self._icon('farm', (x + s * .31, y + s * .42), s * .38)
        for position in economy.founded_cities:
            x, y = self._position(position)
            p.draw.polygon(self.surface, FOUNDED_COLOR, self._polygon(position), 3)
            self._icon('settlement', (x + s * .27, y + s * .14), s * .46)
            self._text('NEW CITY', (x + 2, y + s * .66), (235, 220, 255), small=True)
        for district, position in economy.districts.items():
            label, color = DISTRICT_STYLES[district]
            x, y = self._position(position)
            p.draw.polygon(self.surface, color, self._polygon(position), 4)
            self._icon(f'district_{district}', (x + s * .29, y + s * .1), s * .42)
            self._text(label, (x + 4, y + s * .56), color, small=True)
            buildings = [name for name in self.env.city.buildings if BUILDING_SPECS[name].district == district]
            for index, name in enumerate(buildings):
                self._icon(f'building_{name}', (x + s * (.62 + .2 * index), y + s * .34), s * .22)
        for civilian in self.env.civilians:
            if civilian.alive:
                x, y = self._position(civilian.position)
                self._icon(f'civilian_{civilian.kind}', (x + s * .26, y + s * .16), s * .48)
                charges = f' ({civilian.charges})' if civilian.kind == 'builder' else ''
                self._text(civilian.name_instance + charges, (x + 2, y + s * .7), small=True)

    def status_text(self):
        return '   '.join(text for _, text in self.status_fields())

    def status_fields(self):
        """The game's status line as (icon name or None, text) fields."""
        env = self.env
        city, cities, capital = env.city, env.cities, env.capital
        outcome = env.last_info['outcome']
        if outcome == 'win' and len(cities) > 1:
            outcome = 'DOMINATION VICTORY'
        elif outcome == 'loss' and capital is not None and not capital.alive:
            outcome = 'CAPITAL LOST'
        else:
            outcome = outcome.upper()
        fields = [('turn', f'Turn {env.turn_number}')]
        if len(cities) == 1:
            walls = (f'Ancient walls {city.wall_hp:.0f}/{city.wall_hp_max:.0f}'
                     if city.walls == 'ancient' else f'Walls {city.wall_hp:.0f}')
            fields += [('city_hp', f'City {city.hp:.0f}/{city.hp_max:.0f}'), ('walls', walls)]
        else:
            fields.append(('captured', f'Cities captured {env.cities_captured()}/{len(cities)}'))
        if capital is not None:
            fields.append(('city_hp', f'Capital {capital.hp:.0f}/{capital.hp_max:.0f}'))
        fields.append((None, outcome))
        if city.buildings:
            effects = [f'+{amount:g} {kind}' for kind, amount in city.building_yields.items()]
            if city.building_housing:
                effects.append(f'+{city.building_housing:g} housing')
            names = ', '.join(name.title() for name in city.buildings)
            fields.append((f'building_{city.buildings[0]}', f'{names} ({", ".join(effects)})'))
        if env.civilian_kinds:
            captured = sum(c.status == 'captured' for c in env.civilians)
            fields += [('captured', f'Civilians captured {captured}'),
                       ('settlement', f'Cities founded {len(env.economy.founded_cities)}')]
        return fields

    def citizen_marker(self, position):
        """Where a worked tile shows its citizen marker."""
        x, y = self._position(position)
        return x + self.size / 2, y + self.size * .84

    def _draw_territory(self):
        """Outline the city's territory just inside its edge tiles."""
        territory = self.env.economy.territory
        width = max(2, self.size // 22)
        for position in territory:
            polygon = self._polygon(position)
            cx = sum(x for x, _ in polygon) / 6
            cy = sum(y for _, y in polygon) / 6
            inset = [(cx + (x - cx) * .9, cy + (y - cy) * .9) for x, y in polygon]
            x, y = position
            for direction, (first, second) in SIDE_CORNERS.items():
                dx, dy = constants.movement_delta(direction, y)
                if (x + dx, y + dy) not in territory:
                    self.pygame.draw.line(self.surface, TERRITORY_COLOR, inset[first], inset[second], width)

    def building_spot(self, name, city=None):
        """Centre-bottom point of a building's icon on the city tile."""
        x, y = self._position((city or self.env.city).position)
        return x + self.size * BUILDING_SPOTS[name], y + self.size * .52

    def _draw_buildings(self, city=None):
        p, s = self.pygame, self.size
        outline = (40, 36, 32)
        city = city or self.env.city
        for name in city.buildings:
            if name not in BUILDING_SPOTS:
                continue  # Buildings in a district are drawn on the district's tile.
            cx, base = self.building_spot(name, city)
            if name == 'monument':
                obelisk = [(cx - s * .05, base), (cx - s * .03, base - s * .2), (cx, base - s * .25),
                           (cx + s * .03, base - s * .2), (cx + s * .05, base)]
                p.draw.polygon(self.surface, MONUMENT_COLOR, obelisk)
                p.draw.polygon(self.surface, outline, obelisk, 1)
            elif name == 'granary':
                body = p.Rect(int(cx - s * .07), int(base - s * .11), int(s * .14), int(s * .11))
                p.draw.rect(self.surface, GRANARY_COLOR, body)
                p.draw.rect(self.surface, outline, body, 1)
                roof = [(cx - s * .09, base - s * .11), (cx, base - s * .2), (cx + s * .09, base - s * .11)]
                p.draw.polygon(self.surface, GRANARY_ROOF, roof)
                p.draw.polygon(self.surface, outline, roof, 1)

    def _draw_tile(self, cell):
        p, s = self.pygame, self.size
        polygon = self._polygon(cell.index)
        x, y = self._position(cell.index)
        terrain = cell.spec
        if terrain.water:
            color = WATER_COLORS[cell.terrain_type]
        elif terrain.land_type is None or terrain.elevation == 'MOUNTAIN':
            color = MOUNTAIN_COLOR
        else:
            color = LAND_COLORS[terrain.land_type]
        if cell.feature == 'FOREST':
            color = tuple(round(a * .3 + b * .7) for a, b in zip(color, FOREST_COLOR))
        p.draw.polygon(self.surface, color, polygon)
        p.draw.polygon(self.surface, (44, 64, 48), polygon, 1)
        shade = tuple(round(c * .62) for c in color)
        if terrain.elevation == 'MOUNTAIN':
            p.draw.polygon(self.surface, PEAK_COLOR, [(x + s * .2, y + s * .7), (x + s * .5, y + s * .2),
                                                      (x + s * .8, y + s * .7)])
        elif terrain.elevation == 'HILLS':
            for left in (.16, .48):
                p.draw.arc(self.surface, shade, p.Rect(x + s * left, y + s * .5, s * .36, s * .3),
                           0, math.pi, max(2, s // 24))
        if cell.feature == 'FOREST':
            for tx, ty in ((.3, .42), (.5, .34), (.7, .42)):
                p.draw.polygon(self.surface, shade, [(x + s * (tx - .07), y + s * (ty + .12)),
                                                     (x + s * tx, y + s * (ty - .02)),
                                                     (x + s * (tx + .07), y + s * (ty + .12))])

    def _draw_yields(self, cell):
        if self.production_enabled:
            return self._draw_production_yields(cell)
        """One small dot per yield point near the top of the tile."""
        dots = [YIELD_COLORS[name] for name, amount in cell.yields.items() for _ in range(amount)]
        if not dots:
            return
        x, y = self._position(cell.index)
        radius = max(2, self.size // 19)
        step = 2.5 * radius
        left = x + self.size / 2 - step * (len(dots) - 1) / 2
        for index, color in enumerate(dots):
            center = (left + index * step, y + self.size * .2)
            self.pygame.draw.circle(self.surface, color, center, radius)
            self.pygame.draw.circle(self.surface, (30, 30, 30), center, radius, 1)

    def _draw_rivers(self):
        width = max(3, self.size // 12)
        for edge in sorted(self.env.map.rivers, key=sorted):
            origin, neighbor = sorted(edge)
            polygon = self._polygon(origin)
            start, end = (polygon[i] for i in SIDE_CORNERS[direction_between(origin, neighbor)])
            self.pygame.draw.line(self.surface, RIVER_COLOR, start, end, width)
            for point in (start, end):  # Round the joints between river segments.
                self.pygame.draw.circle(self.surface, RIVER_COLOR, point, width / 2)

    def _wall_ring(self, city=None):
        """Corners of the city's walls, just inside its tile."""
        polygon = self._polygon((city or self.env.city).position)
        cx = sum(x for x, _ in polygon) / 6
        cy = sum(y for _, y in polygon) / 6
        return [(cx + (x - cx) * .9, cy + (y - cy) * .9) for x, y in polygon]

    def _draw_walls(self, city=None):
        """A stone ring with corner towers; broken walls leave only ruined towers."""
        city = city or self.env.city
        if city.wall_hp_max <= 0:
            return
        ring = self._wall_ring(city)
        intact = city.wall_hp > 0
        color = WALL_COLOR if intact else RUINED_WALL_COLOR
        if intact:
            self.pygame.draw.polygon(self.surface, WALL_OUTLINE, ring, max(5, self.size // 10))
            self.pygame.draw.polygon(self.surface, color, ring, max(3, self.size // 14))
        half = max(3, self.size // 16)
        for x, y in ring:
            tower = self.pygame.Rect(int(x - half), int(y - half), 2 * half, 2 * half)
            self.pygame.draw.rect(self.surface, color, tower)
            self.pygame.draw.rect(self.surface, WALL_OUTLINE, tower, 1)

    def _events(self):
        advance = False
        p = self.pygame
        for event in p.event.get():
            if event.type == p.QUIT or (event.type == p.KEYDOWN and event.key == p.K_ESCAPE):
                self._open = False
            elif event.type == p.KEYDOWN:
                if event.key == p.K_SPACE:
                    self.paused = not self.paused
                elif event.key == p.K_y:
                    self.show_yields = not self.show_yields
                elif event.key == p.K_b:
                    self.show_borders = not self.show_borders
                elif event.key == p.K_RIGHT:
                    advance = True
                elif event.key in (p.K_PLUS, p.K_EQUALS, p.K_KP_PLUS):
                    self.delay_ms = max(0, (self.delay_ms or 0) // 2 - 10)
                elif event.key in (p.K_MINUS, p.K_KP_MINUS):
                    self.delay_ms = min(3000, (self.delay_ms or 0) * 2 + 50)
        return advance

    def frame(self, delay_ms=0):
        if self.delay_ms is None:
            self.delay_ms = max(0, delay_ms)
        started = time.monotonic()
        while self._open:
            advance = self._events()
            self.draw()
            if advance or (not self.paused and (time.monotonic() - started) * 1000 >= self.delay_ms):
                break
            self.clock.tick(60)
        return self._open

    def _builder_choice(self, index):
        self._clamp_selection()
        if not self.env.units or not self.env.units[self.selected_unit].civilian:
            self.builder_message = 'Select a builder with Tab first.'
            return
        actions = self.env.unit_builder_actions(self.selected_unit)
        if not 0 <= index < len(actions):
            return
        action = actions[index]
        if not action['legal']:
            self.builder_message = action['reason']
            return
        try:
            self.env.step_unit(self.selected_unit, action['command'])
            if action['name'].startswith('Build '):
                self.builder_message = action['name'].removeprefix('Build ') + ' built.'
            elif action['command'] == 'CLEAR_FEATURE':
                self.builder_message = 'Feature cleared.'
            else:
                self.builder_message = 'Resource harvested.'
        except ValueError as exc:
            self.builder_message = str(exc)
        self._clamp_selection()

    def human_loop(self):
        p = self.pygame
        bindings = {p.K_q: 'NW', p.K_e: 'NE', p.K_a: 'W', p.K_d: 'E',
                    p.K_z: 'SW', p.K_x: 'SE', p.K_SPACE: 'SPACE'}
        while self._open:
            for event in p.event.get():
                self._clamp_selection()
                if event.type == p.QUIT or (event.type == p.KEYDOWN and event.key == p.K_ESCAPE):
                    self._open = False
                elif self.production_enabled and self.city_menu and event.type == p.MOUSEBUTTONDOWN and event.button == 1:
                    cell = self._cell_at_pixel(event.pos)
                    if cell is not None:
                        try:
                            self.env.toggle_worked_tile(cell.index)
                            action = 'Pinned' if cell.index in self.env.player_city.pinned_tiles else 'Released'
                            self.city_message = f'{action} tile {cell.index}.'
                        except ValueError as exc:
                            self.city_message = str(exc)
                elif event.type == p.KEYDOWN:
                    if event.key == p.K_TAB:
                        if self.env.units:
                            self.selected_unit = (self.selected_unit + 1) % len(self.env.units)
                    elif event.key == p.K_y:
                        self.show_yields = not self.show_yields
                    elif event.key == p.K_b:
                        self.show_borders = not self.show_borders
                    elif event.key == p.K_r:
                        self.env.reset()
                        self.selected_unit = 0
                        self.production_message = ''
                        self.research_message = ''
                        self.city_message = ''
                        self.builder_message = ''
                        self.production_menu = self.research_menu = self.city_menu = self.builder_menu = False
                    elif self.production_enabled and event.key == p.K_p:
                        self.production_menu = not self.production_menu
                        self.research_menu = self.city_menu = self.builder_menu = False
                    elif self.production_enabled and event.key == p.K_t:
                        self.research_menu = not self.research_menu
                        self.production_menu = self.city_menu = self.builder_menu = False
                    elif self.production_enabled and event.key == p.K_c:
                        self.city_menu = not self.city_menu
                        self.production_menu = self.research_menu = self.builder_menu = False
                    elif self.production_enabled and event.key == p.K_i:
                        self.builder_menu = not self.builder_menu
                        self.production_menu = self.research_menu = self.city_menu = False
                    elif self.production_enabled and event.key == p.K_BACKSPACE:
                        self.env.player_city.cancel_last()
                        self.production_message = ''
                    elif self.production_enabled and self.city_menu and p.K_1 <= event.key <= p.K_4:
                        focus = CITY_FOCUSES[event.key - p.K_1]
                        try:
                            self.env.set_city_focus(focus)
                            self.city_message = f'{focus.title()} focus selected.'
                        except ValueError as exc:
                            self.city_message = str(exc)
                    elif self.production_enabled and self.builder_menu and p.K_1 <= event.key <= p.K_9:
                        self._builder_choice(event.key - p.K_1)
                    elif self.production_enabled and self.research_menu and p.K_1 <= event.key <= p.K_9:
                        from research import TECHNOLOGIES
                        identifier = tuple(TECHNOLOGIES)[event.key - p.K_1]
                        try:
                            self.env.select_research(identifier)
                            self.research_message = f'Researching {TECHNOLOGIES[identifier].name}.'
                        except ValueError as exc:
                            self.research_message = str(exc)
                    elif self.production_enabled and self.production_menu and p.K_1 <= event.key <= p.K_7:
                        from game import PRODUCTION_UNIT_TYPES
                        kind = PRODUCTION_UNIT_TYPES[event.key - p.K_1]
                        try:
                            self.env.player_city.queue_unit(kind)
                            self.production_message = f'Queued {kind.replace("_", " ")}.'
                        except ValueError as exc:
                            self.production_message = str(exc)
                    elif self.production_enabled and event.key in (p.K_SPACE, p.K_RETURN, p.K_KP_ENTER):
                        completed_before = set(self.env.player_research.completed)
                        self.env.end_turn()
                        self._clamp_selection()
                        completed = self.env.player_research.completed - completed_before
                        if completed:
                            from research import TECHNOLOGIES
                            self.research_message = 'Completed: ' + ', '.join(TECHNOLOGIES[tech].name for tech in sorted(completed)) + '.'
                        for entry in self.env.events:
                            if entry.get('owner') == constants.PLAYER_OWNER and entry['type'] in ('city_grew', 'city_starved'):
                                verb = 'grew' if entry['type'] == 'city_grew' else 'shrank'
                                self.city_message = f'{self.env.player_city.name_instance} {verb} to population {entry["population"]}.'
                    elif self.production_enabled and event.key == p.K_v:
                        if self.env.units:
                            self.env.step_unit(self.selected_unit, 'SPACE')
                            self._clamp_selection()
                    elif event.key in bindings or event.key == p.K_f:
                        direction = 'SHOOT' if event.key == p.K_f else bindings[event.key]
                        if self.production_enabled:
                            if self.env.units:
                                self.env.step_unit(self.selected_unit, direction)
                                self._clamp_selection()
                            continue
                        directions = ['SPACE'] * len(self.env.units)
                        if direction in self.env.unit_directions[self.selected_unit]:
                            directions[self.selected_unit] = direction
                            self.env.step(self.env.encode_action(directions))
            self.draw()
            self.clock.tick(60)

    def close(self):
        self._open = False
        self.pygame.display.quit()
        self.pygame.font.quit()


PLAYER_COLORS = ((70, 150, 235), (225, 80, 70))
ROAD_COLOR = (150, 112, 70)
RESOURCE_COLORS = {'bonus': (240, 240, 240), 'strategic': (235, 120, 110), 'luxury': (205, 150, 245)}
IMPROVEMENT_LABELS = {'farm': 'F', 'mine': 'M', 'quarry': 'Q', 'pasture': 'P', 'plantation': 'Pl',
                      'fishing_boats': 'B'}
EMPIRE_UNIT_LABELS = {'warrior': 'WAR', 'slinger': 'SLG', 'archer': 'ARC', 'spearman': 'SPR',
                      'heavy_chariot': 'CHR', 'horseman': 'HRS', 'swordsman': 'SWD', 'battering_ram': 'RAM',
                      'galley': 'GAL', 'quadrireme': 'QDR', 'settler': 'SET', 'builder': 'BLD', 'trader': 'TRD'}


class EmpireRenderer(Renderer):
    """Draws an EmpireGame: territories, roads, resources, improvements, cities, units and ships."""

    def _panel_height(self):
        return 140

    def draw(self):
        p, env = self.pygame, self.env
        self.surface.fill(constants.COLOR_DEFAULT_BG)
        for cell in env.map.grid.values():
            self._draw_tile(cell)
        self._draw_rivers()
        self._draw_roads()
        self._draw_borders()
        for position in sorted(env.map.grid):
            self._draw_tile_details(position)
        for city in env.cities:
            self._draw_city(city)
        for unit in sorted(env.units, key=lambda u: not u.spec.military):
            self._draw_unit(unit)
        y = self.surface.get_height() - self.panel_height + 9
        outcome = env.last_info['outcome'].upper()
        y += 22 * self._wrapped_text(f'Turn {env.turn_number}/{env.config.turn_limit}   {outcome}', (self.margin, y))
        for player in env.players:
            y += 22 * self._wrapped_text(env.status_text(player.index), (self.margin, y))
        controls = (f'Space: pause   Right: one turn   +/-: speed   Y: yields   Esc: quit   '
                    f'Delay {self.delay_ms or 0}ms')
        lines = self._wrapped_text(controls, (self.margin, y + 5))
        if self.paused:
            self._text('PAUSED', (self.margin, y + 9 + 22 * lines), (255, 220, 100))
        p.display.flip()

    def _center(self, position):
        x, y = self._position(position)
        return x + self.size / 2, y + self.size / 2

    def _draw_roads(self):
        width = max(2, self.size // 16)
        roads = self.env.roads | set(self.env.city_at)
        for position in sorted(roads):
            for neighbor in neighbor_positions(position):
                if neighbor in roads and neighbor > position:
                    self.pygame.draw.line(self.surface, ROAD_COLOR, self._center(position), self._center(neighbor),
                                          width)

    def _draw_borders(self):
        """Outline each civilization's territory in its colour."""
        width = max(2, self.size // 20)
        owners = {position: city.owner for position, city in self.env.tile_owner.items()}
        for position, owner in owners.items():
            polygon = self._polygon(position)
            cx = sum(x for x, _ in polygon) / 6
            cy = sum(y for _, y in polygon) / 6
            inset = [(cx + (x - cx) * .9, cy + (y - cy) * .9) for x, y in polygon]
            x, y = position
            for direction, (first, second) in SIDE_CORNERS.items():
                dx, dy = constants.movement_delta(direction, y)
                if owners.get((x + dx, y + dy)) != owner:
                    self.pygame.draw.line(self.surface, PLAYER_COLORS[owner], inset[first], inset[second], width)

    def _draw_tile_details(self, position):
        env = self.env
        x, y = self._position(position)
        if self.show_yields:
            dots = [YIELD_COLORS[name] for name, amount in env.tile_yields(position).items()
                    for _ in range(int(amount))]
            radius = max(2, self.size // 19)
            step = 2.5 * radius
            left = x + self.size / 2 - step * (len(dots) - 1) / 2
            for index, color in enumerate(dots):
                center = (left + index * step, y + self.size * .2)
                self.pygame.draw.circle(self.surface, color, center, radius)
                self.pygame.draw.circle(self.surface, (30, 30, 30), center, radius, 1)
        resource = env.resources.get(position)
        if resource is not None:
            kind = __import__('empire_rules').RESOURCES[resource].kind
            self._text(resource[:3].upper(), (x + self.size * .12, y + self.size * .62), RESOURCE_COLORS[kind],
                       small=True)
        improvement = env.improvements.get(position)
        if improvement is not None:
            self._text(IMPROVEMENT_LABELS[improvement], (x + self.size * .62, y + self.size * .62),
                       (255, 230, 150), small=True)

    def _draw_city(self, city):
        x, y = self._position(city.position)
        self.surface.blit(self.images['city'], (x, y - self.size // 6))
        color = PLAYER_COLORS[city.owner]
        self.pygame.draw.polygon(self.surface, color, self._polygon(city.position), max(2, self.size // 18))
        if city.wall_hp_max > 0:
            ring = self._polygon(city.position)
            cx, cy = self._center(city.position)
            ring = [(cx + (px - cx) * .8, cy + (py - cy) * .8) for px, py in ring]
            wall = WALL_COLOR if city.wall_hp > 0 else RUINED_WALL_COLOR
            self.pygame.draw.polygon(self.surface, wall, ring, max(2, self.size // 16))
        label = self.small_font.render(f'{city.name} {city.population}', True, color)
        backing = label.get_rect(topleft=(x + 2, y + 2)).inflate(4, 2)
        self.pygame.draw.rect(self.surface, (20, 24, 28), backing)
        self.surface.blit(label, (x + 2, y + 2))
        self._text(f'{city.hp:.0f}', (x + 2, y + self.size * .7), small=True)

    def _draw_unit(self, unit):
        p, s = self.pygame, self.size
        x, y = self._position(unit.position)
        color = PLAYER_COLORS[unit.owner]
        military = unit.spec.military
        cx, cy = x + s * (.5 if military else .3), y + s * (.5 if military else .78)
        radius = max(5, s // (5 if military else 8))
        if unit.spec.domain == 'sea':
            hull = [(cx - radius, cy - radius / 3), (cx + radius, cy - radius / 3), (cx + radius / 2, cy + radius / 2),
                    (cx - radius / 2, cy + radius / 2)]
            p.draw.polygon(self.surface, color, hull)
            p.draw.polygon(self.surface, (20, 20, 20), hull, 1)
        else:
            p.draw.circle(self.surface, color, (cx, cy), radius)
            p.draw.circle(self.surface, (20, 20, 20), (cx, cy), radius, 1)
            if self.env.embarked(unit):
                p.draw.circle(self.surface, (240, 240, 240), (cx, cy), radius + 2, 1)
        label = EMPIRE_UNIT_LABELS[unit.kind]
        self._text(label, (cx - radius, cy - radius - 2), (250, 250, 250), small=True)
        if military and unit.hp < 100:
            self._text(f'{unit.hp:.0f}', (cx - radius, cy + radius - 4), (255, 210, 120), small=True)
