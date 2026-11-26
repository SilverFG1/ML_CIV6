"""Two-city manual skirmish with Civ VI base unit costs and turn-based production.

The fixed-squad Game remains the tabular learning environment. This mode uses
single-unit commands and structured observations so growing armies do not create
an exponentially growing joint-action table.
"""

from dataclasses import dataclass
from copy import copy
import heapq
import math
from numbers import Real

import numpy as np

import constants
from game import C_City, C_Unit, Game, GameConfig, UNIT_SPECS, PRODUCTION_UNIT_TYPES, attack, hex_distance
from research import ResearchState, TECHNOLOGIES
from terrain_generation import generate_base_map
from class_hex import FEATURE_SPECS
from city_economy import (CityEconomy, FOCUSES, FOOD_PER_CITIZEN, SCIENCE_PER_CITIZEN,
                          CAPITAL_PRODUCTION, CAPITAL_SCIENCE, growth_threshold, select_worked_tiles)
from land_development import (RESOURCE_SPECS, IMPROVEMENT_SPECS, FEATURE_CLEARING,
                              resource_allowed, improvement_reason, harvest_reason, visible_resource)


MAX_QUEUE = 5
MAX_ARMY = 8
# Both fixed cities are capitals; other buildings are not modeled yet.
BASE_CITY_SCIENCE = CAPITAL_SCIENCE
ENEMY_RESEARCH_ORDER = ('mining', 'bronze_working', 'the_wheel', 'animal_husbandry', 'archery', 'masonry',
                        'pottery', 'irrigation', 'sailing')
BUILDER_IMPROVEMENTS = ('farm', 'mine', 'quarry', 'pasture', 'camp', 'plantation', 'fishing_boats')
BUILDER_COMMANDS = tuple('BUILD_' + kind.upper() for kind in BUILDER_IMPROVEMENTS) + ('CLEAR_FEATURE', 'HARVEST_RESOURCE')
UNIT_COMMANDS = constants.DIRECTIONS + ('SHOOT',) + BUILDER_COMMANDS
COMMANDS = UNIT_COMMANDS + ('END_TURN',)
STARTER_RESOURCES = tuple('RESOURCE_' + kind for kind in (
    'WHEAT', 'RICE', 'CATTLE', 'SHEEP', 'STONE', 'DEER', 'COPPER', 'SALT',
    'SILK', 'SUGAR', 'BANANAS', 'FISH', 'CRABS', 'HORSES', 'IRON'))


@dataclass
class ProductionOrder:
    unit_type: str
    progress: float = 0
    quoted_cost: int | None = None

    @property
    def cost(self):
        # Standard-speed costs from Base/Assets/Gameplay/Data/Units.xml.
        return self.quoted_cost if self.quoted_cost is not None else UNIT_SPECS[self.unit_type].production_cost


class ProductionCity(C_City):
    def __init__(self, *args, owner, **kwargs):
        super().__init__(*args, **kwargs)
        self.owner = owner
        self.queue = []
        self.overflow = 0.0
        self.production_status = 'Idle'
        self.economy = CityEconomy()

    @property
    def population(self):
        return self.economy.population

    @population.setter
    def population(self, value):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError('Population must be a positive integer')
        self.economy.population = value
        self._reconcile_pins()

    @property
    def food_stockpile(self):
        return self.economy.food_stockpile

    @food_stockpile.setter
    def food_stockpile(self, value):
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value < 0:
            raise ValueError('Stored food must be finite and nonnegative')
        self.economy.food_stockpile = float(value)

    @property
    def focus(self):
        return self.economy.focus

    def _workable_tiles(self):
        if not self.alive:
            return {}
        centers = {city.position for city in self.env.cities}
        return {cell.index: self.env.tile_yields(cell, self.owner) for cell in self.env.map.grid.values()
                if cell.owner == self.owner and cell.index not in centers
                and hex_distance(self.position, cell.index) <= 3 and not cell.static_impassable}

    def _reconcile_pins(self, candidates=None):
        candidates = self._workable_tiles() if candidates is None else candidates
        valid = sorted(self.economy.pinned_tiles.intersection(candidates))[:self.population]
        self.economy.pinned_tiles.intersection_update(valid)

    @property
    def pinned_tiles(self):
        self._reconcile_pins()
        return frozenset(self.economy.pinned_tiles)

    @property
    def center_yields(self):
        if not self.alive:
            return dict.fromkeys(('food', 'production', 'gold', 'science', 'culture', 'faith'), 0)
        yields = self.env.tile_yields(self.env.map.grid[self.position], self.owner)
        yields['food'] = max(2, yields['food'])
        yields['production'] = max(1, yields['production'])
        return yields

    @property
    def worked_tiles(self):
        candidates = self._workable_tiles()
        self._reconcile_pins(candidates)
        return select_worked_tiles(candidates, self.population, self.center_yields['food'],
                                   self.focus, self.economy.pinned_tiles)

    @property
    def idle_citizens(self):
        return max(0, self.population - len(self.worked_tiles)) if self.alive else 0

    @property
    def total_yields(self):
        result = self.center_yields
        if self.alive:
            result['production'] += CAPITAL_PRODUCTION
            result['science'] += BASE_CITY_SCIENCE + SCIENCE_PER_CITIZEN * self.population
            for position in self.worked_tiles:
                for kind, amount in self.env.tile_yields(self.env.map.grid[position], self.owner).items():
                    result[kind] += amount
        return result

    @property
    def food_per_turn(self):
        return self.total_yields['food']

    @property
    def food_consumption(self):
        return FOOD_PER_CITIZEN * self.population if self.alive else 0

    @property
    def food_surplus(self):
        return self.food_per_turn - self.food_consumption

    @property
    def growth_threshold(self):
        return growth_threshold(self.population)

    @property
    def growth_turns_remaining(self):
        return self.economy.turns_to_growth(self.food_surplus) if self.alive else None

    @property
    def starvation_turns_remaining(self):
        return self.economy.turns_to_starvation(self.food_surplus) if self.alive else None

    @property
    def science_per_turn(self):
        return self.total_yields['science']

    def advance_population(self, food_surplus=None):
        if not self.alive or self.env._done:
            return None
        previous = self.population
        change = self.economy.advance(self.food_surplus if food_surplus is None else food_surplus)
        self._reconcile_pins()
        if change:
            self._event('city_grew' if change == 'grew' else 'city_starved', owner=self.owner,
                        previous_population=previous, population=self.population,
                        food_stockpile=self.food_stockpile)
        return change

    @property
    def production_per_turn(self):
        return self.total_yields['production']

    @property
    def turns_remaining(self):
        if not self.queue or not self.alive:
            return None
        order = self.queue[0]
        remaining = max(0, order.cost - order.progress - self.overflow)
        return math.ceil(remaining / self.production_per_turn)

    def queue_unit(self, unit_type):
        if unit_type not in UNIT_SPECS:
            raise ValueError(f'Unknown unit type: {unit_type}')
        if not self.alive or self.env._done:
            raise ValueError('Cannot queue units after the battle has ended')
        if not self.env.unit_unlocked(unit_type, self.owner):
            technology = TECHNOLOGIES[UNIT_SPECS[unit_type].prereq_tech]
            raise ValueError(f'{unit_type.replace("_", " ").title()} requires {technology.name}')
        if len(self.queue) >= MAX_QUEUE:
            raise ValueError(f'The production queue holds at most {MAX_QUEUE} units')
        self.queue.append(ProductionOrder(unit_type, quoted_cost=self.env.unit_production_cost(unit_type, self.owner)))
        if len(self.queue) == 1:
            self.production_status = 'Building'

    def cancel_last(self):
        if self.queue and self.alive and not self.env._done:
            self.queue.pop()
            if not self.queue:
                self.overflow = 0
                self.production_status = 'Idle'

    def produce(self):
        if not self.alive or self.env._done or not self.queue:
            return
        order = self.queue[0]
        if not self.env.unit_unlocked(order.unit_type, self.owner):
            technology = TECHNOLOGIES[UNIT_SPECS[order.unit_type].prereq_tech]
            self.production_status = f'Locked - requires {technology.name}'
            return
        if order.progress < order.cost:
            order.progress += self.overflow + self.production_per_turn
            self.overflow = 0
        if order.progress < order.cost:
            self.production_status = 'Building'
            return
        unit, reason = self.env.spawn_unit(self, order.unit_type)
        if unit is None:
            # Retain completed work and overflow, without banking extra turns.
            self.production_status = reason
            return
        # A completed deployment may have waited while a Builder supplied a
        # fresh bonus. Preserve that bank as well as this build's excess work.
        self.overflow += order.progress - order.cost
        self.queue.pop(0)
        self.production_status = 'Building' if self.queue else 'Idle'
        self._event('unit_produced', unit_type=unit.unit_type, owner=self.owner,
                    position=list(unit.position))

    def death(self):
        if not self.alive:
            return
        self.hp = 0
        self.alive = False
        self.status = 'dead'
        new_owner = (constants.PLAYER_OWNER if self.owner == constants.DEFENDER_OWNER
                     else constants.DEFENDER_OWNER)
        self.env.map.transfer_territory(self.owner, new_owner)
        self.queue.clear()
        self.overflow = 0
        self.production_status = 'Captured'
        self._event('city_captured', owner=self.owner, captured_by=new_owner)


class ProductionGame(Game):
    production_enabled = True

    def __init__(self, *args, config=None, terrain_profile='base', **kwargs):
        if terrain_profile not in ('base', 'legacy'):
            raise ValueError('terrain_profile must be base or legacy')
        self.terrain_profile = terrain_profile
        self.player_city = None
        self.enemy_units = []
        self._spawn_number = 0
        super().__init__(*args, config=config or GameConfig(forest_density=.3, mountain_density=.1), **kwargs)
        self.actions = COMMANDS
        self.action_count = len(COMMANDS)
        self.observation_schema = 'ml_civ6.production.v6'

    @property
    def cities(self):
        return [city for city in (self.player_city, self.city) if city is not None]

    @property
    def objects(self):
        return self.units + self.enemy_units + self.cities

    def reset(self, seed=None):
        self.player_city = None
        self.enemy_units = []
        self._spawn_number = 0
        self.active_owner = constants.PLAYER_OWNER
        self._research = {owner: ResearchState() for owner in (constants.PLAYER_OWNER, constants.DEFENDER_OWNER)}
        self._builders_produced = {owner: 0 for owner in self._research}
        # Reuse seeded terrain, starting units, and scenario validation.
        super().reset(seed)
        if self.terrain_profile == 'base':
            c = self.config
            self.map = generate_base_map(c.width, c.height, self.rng, self.city.position,
                                         c.unit_count, c.mountain_density, c.forest_density)
            starts = sorted(self.map.reachable(self.city.position) - {self.city.position})
            # Natural wonders are reference tiles, not unit/city deployment sites.
            starts = [position for position in starts
                      if not FEATURE_SPECS.get(self.map.grid[position].feature_type, {}).get('natural_wonder', False)]
            for unit, position in zip(self.units, self.rng.sample(starts, c.unit_count)):
                unit.x, unit.y = position
            self.map.claim_territory(self.city.position, constants.DEFENDER_OWNER)
        city = self.city
        self.city = ProductionCity(*city.position, name_instance=city.name_instance,
                                   owner=constants.DEFENDER_OWNER, env=self,
                                   strength=city.strength, wall_hp=city.wall_hp,
                                   strength_ranged=city.strength_ranged,
                                   ranged_combat=city.ranged_combat, heal=city.heal)
        reachable = self.map.reachable(city.position) - {city.position}
        empty = {pos for pos in reachable if self.occupant(pos) is None
                 and not FEATURE_SPECS.get(self.map.grid[pos].feature_type, {}).get('natural_wonder', False)}
        if not empty:
            # Tiny, dense scenarios can fill every reachable land tile with a
            # unit. Open one adjacent tile for the second city in that case.
            empty = {cell.index for pos in reachable
                     for cell in self.map.grid[pos].get_neighbors(self.map.grid) if cell.block_path}
        home = max(empty, key=lambda pos: (self.map.grid[pos].owner is None,
                                                hex_distance(pos, city.position), pos))
        if self.map.grid[home].block_path:
            self.map.grid[home].set_terrain('GRASSLAND')
        if self.terrain_profile == 'base':
            self.map.grid[home].set_feature(None)
        self.player_city = ProductionCity(*home, name_instance='Otterhaven',
                                          owner=constants.PLAYER_OWNER, env=self,
                                          strength=self.config.city_strength, heal=True)
        self.map.grid[home].owner = constants.PLAYER_OWNER
        for cell in self.map.grid[home].get_neighbors(self.map.grid):
            if cell.owner is None:
                cell.owner = constants.PLAYER_OWNER
        if self.terrain_profile == 'base':
            self._seed_resources()
        self.player_city.queue_unit('warrior')
        self.city.queue_unit('warrior')
        self._start_army_turn(constants.PLAYER_OWNER)
        return self.get_observation()

    def army(self, owner):
        return self.units if owner == constants.PLAYER_OWNER else self.enemy_units

    def _seed_resources(self):
        centers = {city.position for city in self.cities}
        cells = [cell for cell in self.map.grid.values() if cell.index not in centers
                 and not cell.static_impassable
                 and not FEATURE_SPECS.get(cell.feature_type, {}).get('natural_wonder', False)]
        for cell in cells:
            if self.rng.random() < .2:
                choices = [kind for kind in STARTER_RESOURCES if resource_allowed(kind, cell.terrain_id, cell.feature_type)]
                if choices:
                    cell.set_resource(self.rng.choice(choices))
        # Give each capital a nearby deposit whenever its existing terrain can
        # host one. Tiny maps with no other owned tiles are left unchanged.
        for city in self.cities:
            owned = [cell for cell in cells if cell.owner == city.owner]
            if any(cell.resource_type is not None for cell in owned):
                continue
            choices = [(cell, kind) for cell in owned for kind in STARTER_RESOURCES
                       if resource_allowed(kind, cell.terrain_id, cell.feature_type)]
            if choices:
                cell, kind = self.rng.choice(choices)
                cell.set_resource(kind)

    def tile_yields(self, cell, owner=constants.PLAYER_OWNER):
        return cell.yields_for(self.research_for(owner).completed)

    def visible_resource(self, cell, owner=constants.PLAYER_OWNER):
        return cell.visible_resource(self.research_for(owner).completed)

    def connected_resources(self, owner=constants.PLAYER_OWNER):
        self.research_for(owner)
        result = {}
        for cell in self.map.grid.values():
            resource = self.visible_resource(cell, owner)
            spec = IMPROVEMENT_SPECS.get(cell.improvement_type, {})
            if cell.owner == owner and resource is not None and resource in spec.get('valid_resources', {}):
                result[resource] = result.get(resource, 0) + 1
        return result

    def unit_production_cost(self, unit_type, owner=constants.PLAYER_OWNER):
        self.research_for(owner)
        if unit_type not in UNIT_SPECS:
            raise ValueError(f'Unknown unit type: {unit_type}')
        cost = UNIT_SPECS[unit_type].production_cost
        if unit_type == 'builder':
            queued = sum(order.unit_type == 'builder' for city in self.cities if city.owner == owner for order in city.queue)
            cost += 4 * (self._builders_produced[owner] + queued)
        return cost

    def research_for(self, owner):
        if owner not in (constants.PLAYER_OWNER, constants.DEFENDER_OWNER):
            raise ValueError('Research owner must be player or defender')
        if not hasattr(self, '_research'):
            raise RuntimeError('Call reset before using research')
        return self._research[owner]

    @property
    def player_research(self):
        return self.research_for(constants.PLAYER_OWNER)

    @property
    def enemy_research(self):
        return self.research_for(constants.DEFENDER_OWNER)

    def science_per_turn(self, owner):
        self.research_for(owner)
        city = self.player_city if owner == constants.PLAYER_OWNER else self.city
        if city is None or not city.alive:
            return 0
        return city.science_per_turn

    def _require_city_management(self):
        if self.player_city is None:
            raise RuntimeError('Call reset before managing citizens')
        if self._done or self._outcome() != 'ongoing':
            raise ValueError('Cannot manage citizens after the battle has ended')
        if self.active_owner != constants.PLAYER_OWNER:
            raise RuntimeError('Citizen management requires an active player turn')

    def set_city_focus(self, focus):
        self._require_city_management()
        if not isinstance(focus, str) or focus not in FOCUSES:
            raise ValueError('Focus must be balanced, food, production, or science')
        self.player_city.economy.focus = focus

    def toggle_worked_tile(self, position):
        self._require_city_management()
        if (not isinstance(position, (tuple, list)) or len(position) != 2 or
                any(isinstance(value, bool) or not isinstance(value, int) for value in position)):
            raise ValueError('Choose a tile using two integer coordinates')
        position = tuple(position)
        city = self.player_city
        pins = city.pinned_tiles
        if position in pins:
            city.economy.pinned_tiles.remove(position)
            return
        if position not in city._workable_tiles():
            raise ValueError('Choose an owned, workable tile within three hexes of your city')
        if len(pins) >= city.population:
            raise ValueError('All citizens are pinned; unpin a tile first')
        city.economy.pinned_tiles.add(position)

    def unit_unlocked(self, unit_type, owner=constants.PLAYER_OWNER):
        state = self.research_for(owner)
        if unit_type not in UNIT_SPECS:
            raise ValueError(f'Unknown unit type: {unit_type}')
        requirement = UNIT_SPECS[unit_type].prereq_tech
        return requirement is None or requirement in state.completed

    def select_research(self, technology):
        if self.player_city is None:
            raise RuntimeError('Call reset before choosing research')
        if self._done or self._outcome() != 'ongoing':
            raise ValueError('Cannot choose research after the battle has ended')
        if self.active_owner != constants.PLAYER_OWNER:
            raise RuntimeError('Research choices require an active player turn')
        self.player_research.select(technology)

    def _advance_research(self, owner):
        state = self.research_for(owner)
        order = ENEMY_RESEARCH_ORDER if owner == constants.DEFENDER_OWNER else tuple(TECHNOLOGIES)

        def choose_next():
            available = state.available_technologies()
            if state.current is None and available:
                state.select(next(technology for technology in order if technology in available))

        choose_next()
        completed = state.advance(self.science_per_turn(owner))
        if completed is not None:
            unlocked = [kind for kind, spec in UNIT_SPECS.items() if spec.prereq_tech == completed]
            self.events.append({'type': 'technology_researched', 'owner': owner,
                                'technology': completed, 'unlocked_units': unlocked})
        choose_next()

    def _enemy_build_choice(self):
        # Keep a ranged contingent once available, with the strongest unlocked
        # melee unit forming the rest of the army.
        living = [unit for unit in self.enemy_units if unit.alive]
        if not any(unit.civilian for unit in living) and self._builder_targets(constants.DEFENDER_OWNER):
            return 'builder'
        if self.unit_unlocked('archer', constants.DEFENDER_OWNER) and sum(unit.ranged for unit in living) < max(1, len(living) // 3):
            return 'archer'
        return next(kind for kind in ('heavy_chariot', 'spearman', 'warrior')
                    if self.unit_unlocked(kind, constants.DEFENDER_OWNER))

    def _start_army_turn(self, owner):
        for unit in self.army(owner):
            spec = UNIT_SPECS[unit.unit_type]
            bonus = spec.flat_start_bonus if self.map.grid[unit.position].is_open_ground else 0
            unit.max_moves = spec.base_moves + bonus
            unit.moves_remaining = unit.max_moves if unit.alive else 0
            unit.attacks_remaining = int(unit.alive and not unit.support and not unit.civilian)
            unit._acted_this_turn = False
            if unit.alive:
                unit.status = 'ready'

    def _finish_army_turn(self, owner):
        for unit in self.army(owner):
            if unit.alive and not unit._acted_this_turn:
                healed = min(10, unit.hp_max - unit.hp)
                if healed > 0:
                    unit.hp += healed
                    unit.status = 'healed'
                    unit._event('unit_healed', amount=healed, owner=owner)
            unit.moves_remaining = 0
            unit.attacks_remaining = 0

    def spawn_unit(self, city, unit_type):
        if not city.alive or self._done:
            return None, 'Battle ended'
        if not self.unit_unlocked(unit_type, city.owner):
            technology = TECHNOLOGIES[UNIT_SPECS[unit_type].prereq_tech]
            return None, f'Locked - requires {technology.name}'
        army = self.army(city.owner)
        if sum(unit.alive for unit in army) >= MAX_ARMY:
            return None, f'Ready - army limit ({MAX_ARMY})'
        candidates = [cell for cell in self.map.grid[city.position].get_neighbors(self.map.grid)
                      if not cell.block_path and self.occupant(cell.index) is None]
        if not candidates:
            return None, 'Ready - clear a neighboring tile'
        target_city = self.city if city.owner == constants.PLAYER_OWNER else self.player_city
        candidates.sort(key=lambda cell: (cell.owner != city.owner,
                                           hex_distance(cell.index, target_city.position), cell.index))
        spec = UNIT_SPECS[unit_type]
        self._spawn_number += 1
        name = f'{"Ally" if city.owner == constants.PLAYER_OWNER else "Enemy"} {unit_type.replace("_", " ").title()} {self._spawn_number}'
        unit = C_Unit(*candidates[0].index, name_instance=name, strength=spec.strength,
                      strength_ranged=spec.ranged_strength, unit_type=unit_type,
                      owner=city.owner, env=self)
        unit.max_moves = spec.base_moves
        unit.moves_remaining = 0
        unit.attacks_remaining = 0
        unit._acted_this_turn = False
        unit.status = 'waiting'
        army.append(unit)
        if unit_type == 'builder':
            self._builders_produced[city.owner] += 1
        return unit, None

    def _outcome(self):
        if not self.city.alive:
            return 'win'
        if self.player_city is not None and not self.player_city.alive:
            return 'loss'
        return 'ongoing'

    def _can_enter(self, unit, cell):
        if cell.static_impassable:
            return False
        if not cell.is_water:
            return True
        return (unit.civilian and 'sailing' in self.research_for(unit.owner).completed
                and cell.terrain_id != 'TERRAIN_OCEAN')

    def _builder_action_error(self, unit, command, cell=None, *, check_budget=True):
        if self._done or self._outcome() != 'ongoing':
            return 'The battle has ended'
        if not unit.alive or unit.unit_type != 'builder':
            return 'Select a living Builder'
        if unit.owner != self.active_owner:
            return 'Wait for this Builder\'s turn'
        if unit.build_charges <= 0:
            return 'The Builder has no charges remaining'
        if check_budget and unit.moves_remaining <= 0:
            return 'The Builder has no movement remaining'
        cell = self.map.grid[unit.position] if cell is None else cell
        if cell.owner != unit.owner:
            return 'Builders can develop only owned tiles'
        if any(cell.index == city.position for city in self.cities):
            return 'City centers cannot be developed by a Builder'
        if not self._can_enter(unit, cell):
            return 'This tile is inaccessible; coastal work requires Sailing'
        completed = self.research_for(unit.owner).completed
        if command.startswith('BUILD_'):
            return improvement_reason(cell, command.removeprefix('BUILD_').lower(), completed)
        if command == 'CLEAR_FEATURE':
            clearing = FEATURE_CLEARING.get(cell.feature_type)
            if clearing is None:
                return 'There is no removable feature here'
            requirement = clearing['prereq_tech']
            if requirement and requirement not in completed:
                return f'Clearing requires {requirement.replace("_", " ").title()}'
            return None
        if command == 'HARVEST_RESOURCE':
            reason = harvest_reason(cell, completed)
            if reason is not None:
                return reason
            resource = self.visible_resource(cell, unit.owner)
            if any(kind not in ('food', 'production') and amount
                   for kind, amount in RESOURCE_SPECS[resource]['harvest']['yields'].items()):
                return 'Only food and production harvests are supported yet'
            return None
        return 'Unknown Builder action'

    def unit_builder_actions(self, unit_index):
        if self.player_city is None:
            raise RuntimeError('Call reset before inspecting Builder actions')
        if isinstance(unit_index, bool) or not isinstance(unit_index, int) or not 0 <= unit_index < len(self.units):
            raise ValueError('Select a valid player unit')
        unit = self.units[unit_index]
        result = []
        for command in BUILDER_COMMANDS:
            if command.startswith('BUILD_'):
                name = 'Build ' + IMPROVEMENT_SPECS[command.removeprefix('BUILD_').lower()]['name']
            else:
                name = 'Clear feature' if command == 'CLEAR_FEATURE' else 'Harvest resource'
            reason = self._builder_action_error(unit, command)
            result.append({'command': command, 'name': name, 'legal': reason is None, 'reason': reason})
        return result

    def _develop_tile(self, unit, command):
        cell = self.map.grid[unit.position]
        bonus = {}
        completed = self.research_for(unit.owner).completed
        if command.startswith('BUILD_'):
            kind = command.removeprefix('BUILD_').lower()
            cell.set_improvement(kind, completed_technologies=completed)
            unit._event('improvement_built', owner=unit.owner, improvement=kind, position=list(unit.position))
        elif command == 'CLEAR_FEATURE':
            feature = cell.feature_type
            bonus = FEATURE_CLEARING[feature]['yields']
            cell.set_feature(None)
            unit._event('feature_cleared', owner=unit.owner, feature=feature, position=list(unit.position))
        else:
            resource = self.visible_resource(cell, unit.owner)
            bonus = RESOURCE_SPECS[resource]['harvest']['yields']
            cell.set_improvement(None)
            cell.set_resource(None)
            unit._event('resource_harvested', owner=unit.owner, resource=resource, position=list(unit.position))
        city = self.player_city if unit.owner == constants.PLAYER_OWNER else self.city
        city.food_stockpile += bonus.get('food', 0)
        city.overflow += bonus.get('production', 0)
        unit.build_charges -= 1
        unit.moves_remaining = unit.attacks_remaining = 0
        unit._acted_this_turn = True
        unit.status = 'worked'
        if unit.build_charges == 0:
            unit.alive = False
            unit.hp = 0
            unit.status = 'expended'
            unit._event('builder_expended', owner=unit.owner)

    def _capture_builder(self, attacker, target):
        old_owner = target.owner
        self.army(old_owner).remove(target)
        target.owner = attacker.owner
        self.army(target.owner).append(target)
        target.moves_remaining = target.attacks_remaining = 0
        target._acted_this_turn = True
        target.status = 'captured'
        # Retain the one-unit-per-hex model: the attacker stays beside the
        # captured civilian instead of stacking two units on its tile.
        attacker._event('builder_captured', owner=attacker.owner, previous_owner=old_owner,
                        position=list(target.position), build_charges=target.build_charges)

    def _combat(self, unit, target, ranged=False):
        if isinstance(target, C_Unit) and target.civilian and not ranged:
            self._capture_builder(unit, target)
            return
        damage_out, damage_taken = attack(unit, target, ranged=ranged)
        unit._event('ranged_attack' if ranged else 'attacked', owner=unit.owner)
        if not ranged:
            unit.take_damage(damage_taken)
        if isinstance(target, ProductionCity):
            multiplier = 1.0
            if not ranged:
                spec = UNIT_SPECS[unit.unit_type]
                ram = any(other.alive and other.support and hex_distance(other.position, target.position) == 1
                          for other in self.army(unit.owner))
                multiplier = 1.0 if spec.unit_class in ('melee', 'anti_cavalry') and ram else .5
            target.take_damage(damage_out, aggressor_alive=unit.alive and not ranged,
                               wall_multiplier=multiplier)
        else:
            target.take_damage(damage_out)
        if not ranged and unit.alive and not target.alive:
            unit.x, unit.y = target.position
            unit._event('advanced', owner=unit.owner, position=list(unit.position))

    def _shoot_targets(self, unit):
        return [obj for obj in self.objects if obj.alive and obj.owner != unit.owner
                and hex_distance(unit.position, obj.position) <= unit.attack_range]

    def _unit_commands(self, unit):
        """Use the same affordability and occupancy rules for masks and orders."""
        if not unit.alive or unit.moves_remaining <= 0:
            return []
        legal = ['SPACE']
        if unit.civilian:
            legal.extend(command for command in BUILDER_COMMANDS if self._builder_action_error(unit, command) is None)
        can_attack = unit.attacks_remaining > 0 and not unit.support and not unit.civilian
        for direction in constants.DIRECTIONS[:-1]:
            dx, dy = constants.movement_delta(direction, unit.y)
            position = unit.x + dx, unit.y + dy
            cell = self.map.grid.get(position)
            if cell is None or not self._can_enter(unit, cell):
                continue
            target = self.occupant(position, exclude=unit)
            if target is not None:
                if target.owner != unit.owner and can_attack:
                    legal.append(direction)
            elif (cell.movement_cost <= unit.moves_remaining or
                  unit.moves_remaining == unit.max_moves and cell.movement_cost > unit.max_moves):
                legal.append(direction)
        if can_attack and unit.ranged and self._shoot_targets(unit):
            legal.append('SHOOT')
        return legal

    def _command(self, unit, direction):
        if self._done or not unit.alive or self._outcome() != 'ongoing':
            return False
        if direction not in self._unit_commands(unit):
            unit._event('invalid_move', command=direction, owner=unit.owner)
            return False
        if direction == 'SPACE':
            unit.moves_remaining = 0
            unit.attacks_remaining = 0
            unit.status = 'skipped'
            unit._event('unit_skipped', owner=unit.owner)
            return True
        if direction in BUILDER_COMMANDS:
            self._develop_tile(unit, direction)
            return True
        enemy_city = self.city if unit.owner == constants.PLAYER_OWNER else self.player_city
        if direction == 'SHOOT':
            target = min(self._shoot_targets(unit),
                         key=lambda obj: (isinstance(obj, ProductionCity), obj.hp, obj.position))
            unit.moves_remaining = 0
            unit.attacks_remaining = 0
            unit._acted_this_turn = True
            unit.status = 'attacked'
            self._combat(unit, target, ranged=True)
            return True
        dx, dy = constants.movement_delta(direction, unit.y)
        destination = unit.x + dx, unit.y + dy
        cell = self.map.grid[destination]
        target = self.occupant(destination, exclude=unit)
        if target is not None:
            unit.moves_remaining = 0
            unit.attacks_remaining = 0
            unit._acted_this_turn = True
            unit.status = 'attacked'
            self._combat(unit, target)
            return True
        before = hex_distance(unit.position, enemy_city.position)
        unit.x, unit.y = destination
        unit.moves_remaining = max(0, unit.moves_remaining - cell.movement_cost)
        unit._acted_this_turn = True
        unit.status = 'moved'
        unit._event('moved', progress=before - hex_distance(destination, enemy_city.position),
                    cost=cell.movement_cost, owner=unit.owner)
        return True

    def move_unit(self, unit, delta):
        """Keep C_Unit.move from bypassing production-mode movement budgets."""
        for direction in constants.DIRECTIONS:
            if constants.movement_delta(direction, unit.y) == tuple(delta):
                if not self._done and unit.owner == self.active_owner:
                    self.events = []
                    self._command(unit, direction)
                    self._result()
                return
        raise ValueError('Movement must target one adjacent hex')

    def shoot(self, unit):
        if not self._done and unit.owner == self.active_owner:
            self.events = []
            self._command(unit, 'SHOOT')
            self._result()

    def _builder_targets(self, owner):
        """Find useful permanent improvements, including sites to clear first."""
        completed = self.research_for(owner).completed
        city = self.player_city if owner == constants.PLAYER_OWNER else self.city
        worked = set(city.worked_tiles)
        result = []
        for cell in self.map.grid.values():
            if (cell.owner != owner or cell.index in {other.position for other in self.cities}
                    or cell.static_impassable or cell.is_water and
                    ('sailing' not in completed or cell.terrain_id == 'TERRAIN_OCEAN')):
                continue
            for kind in BUILDER_IMPROVEMENTS:
                command = 'BUILD_' + kind.upper()
                score = sum(amount * {'food': 2, 'production': 3, 'science': 2}.get(yield_type, .5)
                            for yield_type, amount in IMPROVEMENT_SPECS[kind]['yields'].items())
                if self.visible_resource(cell, owner) is not None:
                    score += 4
                if cell.index in worked:
                    score += 6
                if improvement_reason(cell, kind, completed) is None:
                    result.append((score, cell.index, command))
                elif cell.feature_type in FEATURE_CLEARING and cell.improvement_type is None:
                    clearing = FEATURE_CLEARING[cell.feature_type]
                    if clearing['prereq_tech'] not in completed:
                        continue
                    cleared = copy(cell)
                    cleared.set_feature(None)
                    if improvement_reason(cleared, kind, completed) is None:
                        result.append((score - 1, cell.index, 'CLEAR_FEATURE'))
        return result

    def _enemy_builder_turn(self, unit):
        while unit.alive and unit.moves_remaining > 0 and self._outcome() == 'ongoing':
            targets = self._builder_targets(unit.owner)
            costs = {unit.position: 0}
            previous = {}
            pending = [(0, unit.position)]
            while pending:
                cost, position = heapq.heappop(pending)
                if cost != costs[position]:
                    continue
                for cell in self.map.grid[position].get_neighbors(self.map.grid):
                    occupant = self.occupant(cell.index, exclude=unit)
                    if not self._can_enter(unit, cell) or occupant is not None:
                        continue
                    candidate = cost + cell.movement_cost
                    if candidate < costs.get(cell.index, math.inf):
                        costs[cell.index] = candidate
                        previous[cell.index] = position
                        heapq.heappush(pending, (candidate, cell.index))
            reachable = [target for target in targets if target[1] in costs]
            if not reachable:
                self._command(unit, 'SPACE')
                break
            _, target, action = min(reachable, key=lambda item: (-item[0], costs[item[1]], item[1], item[2]))
            if target == unit.position:
                if self._builder_action_error(unit, action) is None:
                    self._command(unit, action)
                else:
                    self._command(unit, 'SPACE')
                break
            step = target
            while previous[step] != unit.position:
                step = previous[step]
            direction = next(direction for direction in constants.DIRECTIONS[:-1]
                             if tuple(a + b for a, b in zip(unit.position, constants.movement_delta(direction, unit.y))) == step)
            if direction not in self._unit_commands(unit):
                self._command(unit, 'SPACE')
                break
            self._command(unit, direction)

    def _enemy_turn(self):
        # Reverse Dijkstra costs charge the destination's terrain, just as a
        # real order does. Occupancy is resolved again for each individual move.
        costs = {self.player_city.position: 0}
        pending = [(0, self.player_city.position)]
        while pending:
            cost, position = heapq.heappop(pending)
            if cost != costs[position]:
                continue
            for cell in self.map.grid[position].get_neighbors(self.map.grid):
                if cell.block_path or cell.index == self.city.position:
                    continue
                candidate = cost + self.map.grid[position].movement_cost
                if candidate < costs.get(cell.index, math.inf):
                    costs[cell.index] = candidate
                    heapq.heappush(pending, (candidate, cell.index))
        for unit in list(self.enemy_units):
            if unit.civilian:
                self._enemy_builder_turn(unit)
                continue
            while unit.alive and unit.moves_remaining > 0 and self._outcome() == 'ongoing':
                legal = self._unit_commands(unit)
                if 'SHOOT' in legal and any(not isinstance(foe, ProductionCity) or foe.hp > 1 or foe.wall_hp > 0
                                            for foe in self._shoot_targets(unit)):
                    self._command(unit, 'SHOOT')
                    continue
                attacks, moves = [], []
                for direction in legal:
                    if direction not in constants.DIRECTIONS[:-1]:
                        continue
                    dx, dy = constants.movement_delta(direction, unit.y)
                    position = unit.x + dx, unit.y + dy
                    target = self.occupant(position)
                    if target is not None:
                        attacks.append((target.hp, direction))
                    else:
                        # Prefer the cheapest route including this first step.
                        moves.append((self.map.grid[position].movement_cost + costs.get(position, math.inf),
                                      costs.get(position, math.inf), direction))
                if attacks:
                    self._command(unit, min(attacks)[1])
                elif moves and min(moves)[1] < costs.get(unit.position, math.inf):
                    self._command(unit, min(moves)[2])
                else:
                    self._command(unit, 'SPACE')

    def _city_defense_turn(self, city):
        if not city.alive:
            return
        enemies = self.enemy_units if city.owner == constants.PLAYER_OWNER else self.units
        if city.ranged_combat:
            targets = [unit for unit in enemies if unit.alive and hex_distance(unit.position, city.position) <= 2]
            if targets:
                target = min(targets, key=lambda unit: (unit.hp, unit.position))
                damage, _ = attack(city, target, ranged=True)
                target.take_damage(damage)
        if city.heal and sum(unit.alive and not unit.civilian and hex_distance(unit.position, city.position) == 1
                             for unit in enemies) < 3:
            city.hp = min(city.hp_max, city.hp + 10)

    def step_unit(self, unit_index, direction):
        if self.player_city is None:
            raise RuntimeError('Call reset before step_unit')
        if direction not in UNIT_COMMANDS:
            raise ValueError(f'Unknown command: {direction}')
        if isinstance(unit_index, bool) or not isinstance(unit_index, int) or not 0 <= unit_index < max(1, len(self.units)):
            raise ValueError('Select a valid player unit')
        if self._done:
            return self.get_observation(), 0.0, True
        if self.active_owner != constants.PLAYER_OWNER:
            raise RuntimeError('Unit orders require an active player turn')
        self.events = []
        if self.units:
            self._command(self.units[unit_index], direction)
        return self._result()

    def end_turn(self):
        """Resolve one world turn, then open the next player's command phase."""
        if self.player_city is None:
            raise RuntimeError('Call reset before end_turn')
        if self._done:
            return self.get_observation(), 0.0, True
        if self.active_owner != constants.PLAYER_OWNER:
            raise RuntimeError('Only the player can end the player turn')
        self.events = []
        if self._outcome() != 'ongoing':
            return self._result()
        self.turn_number += 1
        self._finish_army_turn(constants.PLAYER_OWNER)
        self.active_owner = constants.DEFENDER_OWNER
        self._start_army_turn(constants.DEFENDER_OWNER)
        if self._outcome() == 'ongoing':
            self._enemy_turn()
        if self._outcome() == 'ongoing':
            self._finish_army_turn(constants.DEFENDER_OWNER)
            for city in self.cities:
                # New citizens contribute starting next turn. All this turn's
                # income and consumption use the population before growth.
                food_surplus = city.food_surplus
                self._city_defense_turn(city)
                self._advance_research(city.owner)
                if city is self.city and not city.queue:
                    city.queue_unit(self._enemy_build_choice())
                city.produce()
                city.advance_population(food_surplus)
        if self._outcome() == 'ongoing':
            self.active_owner = constants.PLAYER_OWNER
            self._start_army_turn(constants.PLAYER_OWNER)
        return self._result()

    def _result(self):
        outcome = self._outcome()
        self._done = outcome != 'ongoing'
        if self._done:
            self.active_owner = None
        for unit in self.units + self.enemy_units:
            if self._done or not unit.alive:
                unit.moves_remaining = 0
                unit.attacks_remaining = 0
        self.last_info = {'outcome': outcome, 'turn': self.turn_number,
                          'events': [event.copy() for event in self.events]}
        return self.get_observation(), (10.0 if outcome == 'win' else -10.0 if outcome == 'loss' else 0.0), self._done

    def step(self, action=COMMANDS.index('END_TURN')):
        if isinstance(action, bool) or not isinstance(action, int) or not 0 <= action < self.action_count:
            raise ValueError('Action must be a single-unit command index')
        if COMMANDS[action] == 'END_TURN':
            return self.end_turn()
        return self.step_unit(0, COMMANDS[action])

    def encode_action(self, directions):
        directions = (directions,) if isinstance(directions, str) else tuple(directions)
        if len(directions) != 1 or directions[0] not in COMMANDS:
            raise ValueError('Production mode accepts one unit command at a time')
        return COMMANDS.index(directions[0])

    def valid_actions(self, unit_index=0):
        if self.player_city is None:
            raise RuntimeError('Call reset before valid_actions')
        if isinstance(unit_index, bool) or not isinstance(unit_index, int) or not 0 <= unit_index < max(1, len(self.units)):
            raise ValueError('Select a valid player unit')
        if self._done or self.active_owner != constants.PLAYER_OWNER:
            return []
        valid = [COMMANDS.index('END_TURN')]
        if self.units:
            valid.extend(COMMANDS.index(command) for command in self._unit_commands(self.units[unit_index]))
        return sorted(valid)

    def action_mask(self, unit_index=0):
        valid = self.valid_actions(unit_index)
        mask = np.zeros(self.action_count, dtype=bool)
        mask[valid] = True
        return mask

    def get_observation(self):
        if self.player_city is None:
            # Game.reset builds the terrain and initial squad before cities.
            return super().get_observation()
        def city_state(city):
            return {'name': city.name_instance, 'owner': city.owner, 'position': list(city.position),
                    'hp': city.hp, 'walls': city.wall_hp, 'production_per_turn': city.production_per_turn,
                    'population': city.population, 'food_stockpile': city.food_stockpile,
                    'food_per_turn': city.food_per_turn, 'food_consumption': city.food_consumption,
                    'food_surplus': city.food_surplus, 'growth_threshold': city.growth_threshold,
                    'growth_turns_remaining': city.growth_turns_remaining,
                    'starvation_turns_remaining': city.starvation_turns_remaining,
                    'science_per_turn': city.science_per_turn, 'focus': city.focus,
                    'worked_tiles': [list(position) for position in city.worked_tiles],
                    'pinned_tiles': [list(position) for position in sorted(city.pinned_tiles)],
                    'idle_citizens': city.idle_citizens, 'total_yields': city.total_yields,
                    'turns_remaining': city.turns_remaining, 'status': city.production_status,
                    'overflow': city.overflow,
                    'queue': [{'unit_type': order.unit_type, 'cost': order.cost, 'progress': order.progress}
                              for order in city.queue]}
        def research_state(owner):
            state = self.research_for(owner)
            spec = TECHNOLOGIES[state.current] if state.current is not None else None
            rate = self.science_per_turn(owner)
            return {'current': state.current, 'current_name': spec.name if spec else None,
                    'progress': state.progress[state.current] if spec else 0,
                    'cost': spec.cost if spec else None, 'progress_by_technology': dict(state.progress),
                    'completed': [technology for technology in TECHNOLOGIES if technology in state.completed],
                    'available': list(state.available_technologies()), 'overflow': state.overflow,
                    'science_per_turn': rate, 'turns_remaining': state.turns_remaining(rate),
                    'unlocked_units': [kind for kind in UNIT_SPECS if self.unit_unlocked(kind, owner)]}
        worked = {position: city.owner for city in self.cities if city.alive
                  for position in (city.position, *city.worked_tiles)}
        pinned = {position for city in self.cities for position in city.pinned_tiles}
        player_technologies = self.player_research.completed
        return {'schema': self.observation_schema, 'turn': self.turn_number,
                'terrain_profile': self.terrain_profile,
                'active_owner': self.active_owner,
                'outcome': self.last_info['outcome'], 'cities': [city_state(city) for city in self.cities],
                'research': {owner: research_state(owner) for owner in self._research},
                'connected_resources': {owner: {resource: count for resource, count in self.connected_resources(owner).items()
                                                 if visible_resource(resource, player_technologies) is not None}
                                        for owner in self._research},
                'tiles': [{'position': list(cell.index), 'terrain_id': cell.terrain_id,
                           'feature_type': cell.feature_type, 'owner': cell.owner,
                           'resource_type': self.visible_resource(cell), 'improvement_type': cell.improvement_type,
                           'movement_cost': cell.movement_cost, 'defense_bonus': cell.defense_bonus,
                           'is_water': cell.is_water, 'is_hills': cell.is_hills,
                           'is_mountain': cell.is_mountain, 'blocked': cell.block_path,
                           'worked_by': worked.get(cell.index), 'pinned': cell.index in pinned,
                           'yields': self.tile_yields(cell)} for cell in self.map.grid.values()],
                'units': [{'name': unit.name_instance, 'owner': unit.owner, 'unit_type': unit.unit_type,
                           'position': list(unit.position), 'hp': unit.hp, 'alive': unit.alive,
                           'max_moves': unit.max_moves, 'moves_remaining': unit.moves_remaining,
                           'attacks_remaining': unit.attacks_remaining, 'civilian': unit.civilian,
                           'build_charges': unit.build_charges}
                          for unit in self.units + self.enemy_units]}
