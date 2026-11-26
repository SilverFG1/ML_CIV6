"""Hex geometry and terrain, independent of the rendering library."""

from collections import deque
from dataclasses import dataclass
import functools
import itertools
import math
import json
from pathlib import Path

from constants import DIRECTIONS, movement_delta, resource_path
from land_development import (RESOURCE_SPECS, IMPROVEMENT_SPECS, normalize_resource,
                              normalize_improvement, resource_allowed,
                              visible_resource, improvement_reason)

YIELD_TYPES = ('food', 'production', 'gold', 'science', 'culture', 'faith')
LAND_TYPES = ('grassland', 'plains', 'desert', 'tundra', 'snow')


@dataclass(frozen=True)
class TerrainSpec:
    """Base-game Civ VI terrain rules (see civ6_bridge/data/terrain_types.json)."""
    civ6_type: str | None
    land_type: str | None = None  # None for water and the map edge
    elevation: str = 'FLAT'       # FLAT, HILLS or MOUNTAIN
    movement_cost: int = 1
    defense: int = 0
    impassable: bool = False
    water: bool = False
    yields: tuple = ()            # (yield type, amount) pairs


@dataclass(frozen=True)
class FeatureSpec:
    """A Civ VI feature that sits on top of a terrain, such as a forest."""
    civ6_type: str
    movement_change: int = 0
    defense: int = 0
    yields: tuple = ()
    land_types: tuple = ()        # land types it can grow on, flat or hills


def _land(civ6_type, land_type, elevation='FLAT', **yields):
    hills = elevation == 'HILLS'
    return TerrainSpec(civ6_type, land_type, elevation, movement_cost=2 if hills else 1,
                       defense=3 if hills else 0, impassable=elevation == 'MOUNTAIN',
                       yields=tuple(yields.items()))


# Hills add one production and +3 defense and cost two moves. Mountains are
# impassable and yield nothing. Land units cannot embark, so water blocks them.
TERRAINS = {
    'GRASSLAND': _land('TERRAIN_GRASS', 'GRASSLAND', food=2),
    'GRASSLAND_HILLS': _land('TERRAIN_GRASS_HILLS', 'GRASSLAND', 'HILLS', food=2, production=1),
    'GRASSLAND_MOUNTAIN': _land('TERRAIN_GRASS_MOUNTAIN', 'GRASSLAND', 'MOUNTAIN'),
    'PLAINS': _land('TERRAIN_PLAINS', 'PLAINS', food=1, production=1),
    'PLAINS_HILLS': _land('TERRAIN_PLAINS_HILLS', 'PLAINS', 'HILLS', food=1, production=2),
    'PLAINS_MOUNTAIN': _land('TERRAIN_PLAINS_MOUNTAIN', 'PLAINS', 'MOUNTAIN'),
    'DESERT': _land('TERRAIN_DESERT', 'DESERT'),
    'DESERT_HILLS': _land('TERRAIN_DESERT_HILLS', 'DESERT', 'HILLS', production=1),
    'DESERT_MOUNTAIN': _land('TERRAIN_DESERT_MOUNTAIN', 'DESERT', 'MOUNTAIN'),
    'TUNDRA': _land('TERRAIN_TUNDRA', 'TUNDRA', food=1),
    'TUNDRA_HILLS': _land('TERRAIN_TUNDRA_HILLS', 'TUNDRA', 'HILLS', food=1, production=1),
    'TUNDRA_MOUNTAIN': _land('TERRAIN_TUNDRA_MOUNTAIN', 'TUNDRA', 'MOUNTAIN'),
    'SNOW': _land('TERRAIN_SNOW', 'SNOW'),
    'SNOW_HILLS': _land('TERRAIN_SNOW_HILLS', 'SNOW', 'HILLS', production=1),
    'SNOW_MOUNTAIN': _land('TERRAIN_SNOW_MOUNTAIN', 'SNOW', 'MOUNTAIN'),
    'COAST': TerrainSpec('TERRAIN_COAST', water=True, yields=(('food', 1), ('gold', 1))),
    'OCEAN': TerrainSpec('TERRAIN_OCEAN', water=True, yields=(('food', 1),)),
    'EDGE': TerrainSpec(None, impassable=True),  # Simulator-only blocker; never generated.
}
FEATURES = {
    'FOREST': FeatureSpec('FEATURE_FOREST', movement_change=1, defense=3, yields=(('production', 1),),
                          land_types=('GRASSLAND', 'PLAINS', 'TUNDRA')),
}
# Earlier names still work: FOREST is forested grassland, MOUNTAIN a grassland mountain.
TERRAIN_ALIASES = {'FOREST': ('GRASSLAND', 'FOREST'), 'MOUNTAIN': ('GRASSLAND_MOUNTAIN', None)}

# Crossing a river uses all of a two-move unit's movement, like entering a forest.
RIVER_CROSSING_COST = 2
# Each river edge is reported once, by the tile on its west/north side.
RIVER_OBSERVATION_DIRECTIONS = ('E', 'SE', 'SW')
# Chance that a growing river takes the branch that best follows its flow.
RIVER_FLOW_BIAS = 0.7


def neighbor_positions(position):
    """All six neighbouring coordinates, including those off the map."""
    x, y = position
    return [(x + dx, y + dy) for dx, dy in (movement_delta(d, y) for d in DIRECTIONS[:-1])]


def hex_coords(position):
    x, y = position
    q = x - (y - y % 2) // 2
    return q, -q - y, y


def hex_distance(first, second):
    return max(abs(a - b) for a, b in zip(hex_coords(first), hex_coords(second)))


def direction_between(origin, destination):
    """Return the direction from origin to an adjacent destination, else None."""
    x, y = origin
    for direction in DIRECTIONS[:-1]:
        dx, dy = movement_delta(direction, y)
        if (x + dx, y + dy) == tuple(destination):
            return direction
    return None


def _center(position):
    x, y = position
    return x + .5 * (y % 2), y * math.sqrt(3) / 2


def _edge_corners(edge):
    """A hex side's two corners, each named by the three tiles that meet there."""
    first, second = sorted(edge)
    shared = set(neighbor_positions(first)) & set(neighbor_positions(second))
    return [frozenset((first, second, third)) for third in sorted(shared)]


def _corner_edges(corner):
    return [frozenset(pair) for pair in itertools.combinations(sorted(corner), 2)]


@functools.lru_cache(maxsize=32)
def _map_edges(num_rows, num_columns):
    """Every side shared by two tiles of a map this size, in a fixed order."""
    tiles = {(x, y) for y in range(num_rows) for x in range(num_columns)}
    edges = {frozenset((p, q)) for p in tiles for q in neighbor_positions(p) if q in tiles}
    return tuple(sorted(edges, key=sorted))


def terrain_code(cell):
    """The original one-value tile code: 0 open, 1 rough (forest or hills), 2 impassable."""
    if cell.block_path:
        return 2
    return 1 if cell.movement_cost > 1 or cell.defense_bonus else 0
# Fixed-squad checkpoint codes; production uses the full definitions below.
TERRAIN_CODES = {'GRASSLAND': 0, 'FOREST': 1, 'MOUNTAIN': 2, 'EDGE': 2}
# Legacy trainer aliases keep their original yields and encoding. Forests
# represent wooded grassland. Keep the order aligned with YIELD_TYPES.
TERRAIN_YIELDS = {
    'GRASSLAND': (2, 0, 0, 0, 0, 0),
    'FOREST': (2, 1, 0, 0, 0, 0),
    'MOUNTAIN': (0, 0, 0, 0, 0, 0),
    'EDGE': (0, 0, 0, 0, 0, 0),
}

# Use the same portable Base XML reference catalog as the live bridge without
# importing the bridge or any of its optional dependencies.
_catalog = json.loads(Path(resource_path('civ6_bridge/data/terrain_types.json')).read_text(encoding='utf-8'))
TERRAIN_SPECS = _catalog['terrains']
FEATURE_SPECS = _catalog['features']
_ORDINARY_FEATURES = {'FEATURE_FOREST', 'FEATURE_JUNGLE', 'FEATURE_MARSH',
                      'FEATURE_FLOODPLAINS', 'FEATURE_OASIS', 'FEATURE_ICE'}
for _identifier, _definition in FEATURE_SPECS.items():
    _definition['natural_wonder'] = _identifier not in _ORDINARY_FEATURES
    _definition['is_lake'] = _identifier in ('FEATURE_CRATER_LAKE', 'FEATURE_DEAD_SEA')
    _definition['adds_fresh_water'] = _identifier in ('FEATURE_OASIS', 'FEATURE_CRATER_LAKE')

# Feature_ValidTerrains from the same base Features.xml. These are local tile
# compatibility rules; wonder footprints and adjacency requirements are not
# represented by this cell model.
FEATURE_VALID_TERRAINS = {
    'FEATURE_FLOODPLAINS': frozenset(('TERRAIN_DESERT',)),
    'FEATURE_ICE': frozenset(('TERRAIN_COAST', 'TERRAIN_OCEAN')),
    'FEATURE_JUNGLE': frozenset(('TERRAIN_GRASS', 'TERRAIN_GRASS_HILLS', 'TERRAIN_PLAINS', 'TERRAIN_PLAINS_HILLS')),
    'FEATURE_FOREST': frozenset(('TERRAIN_GRASS', 'TERRAIN_PLAINS', 'TERRAIN_TUNDRA',
                                'TERRAIN_GRASS_HILLS', 'TERRAIN_PLAINS_HILLS', 'TERRAIN_TUNDRA_HILLS')),
    'FEATURE_OASIS': frozenset(('TERRAIN_DESERT',)),
    'FEATURE_MARSH': frozenset(('TERRAIN_GRASS',)),
    'FEATURE_BARRIER_REEF': frozenset(('TERRAIN_COAST',)),
    'FEATURE_CLIFFS_DOVER': frozenset(('TERRAIN_PLAINS_HILLS', 'TERRAIN_GRASS_HILLS')),
    'FEATURE_CRATER_LAKE': frozenset(('TERRAIN_PLAINS', 'TERRAIN_TUNDRA')),
    'FEATURE_DEAD_SEA': frozenset(('TERRAIN_GRASS', 'TERRAIN_DESERT')),
    'FEATURE_EVEREST': frozenset(f'TERRAIN_{family}_MOUNTAIN' for family in ('GRASS', 'PLAINS', 'DESERT', 'TUNDRA')),
    'FEATURE_GALAPAGOS': frozenset(('TERRAIN_COAST',)),
    'FEATURE_KILIMANJARO': frozenset(f'TERRAIN_{family}_MOUNTAIN' for family in ('GRASS', 'PLAINS', 'DESERT', 'TUNDRA')),
    'FEATURE_PANTANAL': frozenset(('TERRAIN_GRASS', 'TERRAIN_PLAINS')),
    'FEATURE_PIOPIOTAHI': frozenset(('TERRAIN_GRASS', 'TERRAIN_GRASS_HILLS', 'TERRAIN_PLAINS', 'TERRAIN_PLAINS_HILLS')),
    'FEATURE_TORRES_DEL_PAINE': frozenset(f'TERRAIN_{family}{suffix}' for family in ('GRASS', 'PLAINS', 'TUNDRA')
                                        for suffix in ('', '_HILLS')),
    'FEATURE_TSINGY': frozenset(f'TERRAIN_{family}{suffix}' for family in ('GRASS', 'PLAINS', 'TUNDRA')
                               for suffix in ('', '_HILLS')),
    'FEATURE_YOSEMITE': frozenset(('TERRAIN_PLAINS', 'TERRAIN_TUNDRA')),
}

_TERRAIN_ALIASES = {'GRASSLAND': 'TERRAIN_GRASS', 'FOREST': 'TERRAIN_GRASS',
                    'MOUNTAIN': 'TERRAIN_GRASS_MOUNTAIN', 'GRASSLAND_HILLS': 'TERRAIN_GRASS_HILLS',
                    'GRASSLAND_MOUNTAIN': 'TERRAIN_GRASS_MOUNTAIN'}
_FEATURE_NAMES = {'FEATURE_JUNGLE': 'Rainforest', 'FEATURE_BARRIER_REEF': 'Great Barrier Reef',
                  'FEATURE_CLIFFS_DOVER': 'Cliffs of Dover', 'FEATURE_TORRES_DEL_PAINE': 'Torres del Paine'}


def _normalize_identifier(value, kind):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'Unknown {kind}: {value!r}')
    return value.strip().upper().replace(' ', '_')


def _terrain_identifier(value):
    normalized = _normalize_identifier(value, 'terrain')
    if normalized == 'EDGE':
        return normalized, None
    identifier = _TERRAIN_ALIASES.get(normalized, normalized)
    if not identifier.startswith('TERRAIN_'):
        identifier = 'TERRAIN_' + identifier
    if identifier not in TERRAIN_SPECS:
        raise ValueError(f'Unknown terrain: {value!r}')
    return normalized, identifier


def _feature_identifier(value):
    if value is None:
        return None
    identifier = _normalize_identifier(value, 'feature')
    if not identifier.startswith('FEATURE_'):
        identifier = 'FEATURE_' + identifier
    if identifier not in FEATURE_SPECS:
        raise ValueError(f'Unknown feature: {value!r}')
    return identifier


def _validate_feature(terrain_id, feature_id):
    if feature_id is not None and terrain_id not in FEATURE_VALID_TERRAINS[feature_id]:
        raise ValueError(f'{feature_id} cannot be placed on {terrain_id or "EDGE"}')


# Keep the original geometry and empire interfaces alongside the portable catalog.
# Terrain names use GRASSLAND, while catalog identifiers use TERRAIN_GRASS.
_TERRAIN_NAMES = {spec.civ6_type: name for name, spec in TERRAINS.items() if spec.civ6_type}
for _identifier, _definition in FEATURE_SPECS.items():
    _name = _identifier.removeprefix('FEATURE_')
    FEATURES[_name] = FeatureSpec(
        _identifier, movement_change=_definition['movement_change'],
        defense=_definition['defense_modifier'],
        yields=tuple((kind.removeprefix('YIELD_').lower(), amount)
                     for kind, amount in _definition['yields'].items()),
        land_types=tuple(sorted({TERRAINS[_TERRAIN_NAMES[terrain]].land_type
                                for terrain in FEATURE_VALID_TERRAINS[_identifier]
                                if TERRAINS[_TERRAIN_NAMES[terrain]].land_type is not None})))


@dataclass(init=False)
class HexCell:
    index: tuple
    terrain_type: str = 'GRASSLAND'
    owner: str | None = None
    feature_type: str | None = None
    resource_type: str | None = None
    improvement_type: str | None = None
    district: str | None = None
    # A defensible district (an encampment) blocks attacking units like a mountain.
    fortified: bool = False

    def __init__(self, index, terrain_type='GRASSLAND', feature=None, *, owner=None,
                 feature_type=None, resource_type=None, improvement_type=None):
        # The third positional argument remains the original feature argument;
        # production layers and territory are also accepted explicitly by keyword.
        if feature is not None:
            if feature_type is not None and _feature_identifier(feature) != _feature_identifier(feature_type):
                raise ValueError('Conflicting feature and feature_type values')
            feature_type = feature
        self.index, self.owner = index, owner
        # Districts are built later by the city economy (economy.py).
        self.district, self.fortified = None, False
        self.resource_type = self.improvement_type = None
        self.set_terrain(terrain_type, feature_type)
        if resource_type is not None:
            self.set_resource(resource_type)
        if improvement_type is not None:
            self.set_improvement(improvement_type)

    def set_terrain(self, terrain_type, feature_type=None):
        normalized, terrain_id = _terrain_identifier(terrain_type)
        feature_id = _feature_identifier(feature_type)
        if normalized == 'FOREST' and feature_type is None:
            feature_id = 'FEATURE_FOREST'
        _validate_feature(terrain_id, feature_id)
        self._legacy_terrain_type = normalized if normalized in TERRAIN_YIELDS else None
        if normalized == 'FOREST' and feature_id != 'FEATURE_FOREST':
            self._legacy_terrain_type = 'GRASSLAND'
        self.terrain_type = _TERRAIN_NAMES[terrain_id] if terrain_id else 'EDGE'
        self._terrain_id, self.feature_type = terrain_id, feature_id
        self.resource_type = self.improvement_type = None

    def set_feature(self, feature_type):
        feature_id = _feature_identifier(feature_type)
        _validate_feature(self.terrain_id, feature_id)
        if self.resource_type is not None and feature_id is not None and FEATURE_SPECS[feature_id]['natural_wonder']:
            raise ValueError('Natural wonders cannot share a tile with a resource')
        self.feature_type = feature_id
        if self._legacy_terrain_type == 'FOREST' and feature_id != 'FEATURE_FOREST':
            self._legacy_terrain_type = 'GRASSLAND'
        self._reconcile_improvement()

    @property
    def feature(self):
        """The original short feature name used by empire and terrain rendering."""
        return self.feature_type.removeprefix('FEATURE_') if self.feature_type else None

    @feature.setter
    def feature(self, value):
        self.set_feature(value)

    @property
    def spec(self):
        return TERRAINS[self.terrain_type]

    @property
    def feature_spec(self):
        return FEATURES[self.feature] if self.feature is not None else None

    def reshape(self, land_type=None, elevation=None):
        """Change a land tile's family or elevation, retaining valid features."""
        terrain = self.spec
        if terrain.land_type is None:
            return
        land_type = (land_type or terrain.land_type).upper()
        elevation = (elevation or terrain.elevation).upper()
        feature = self.feature_type
        self.set_terrain(land_type if elevation == 'FLAT' else f'{land_type}_{elevation}')
        if feature is not None and self.terrain_id in FEATURE_VALID_TERRAINS[feature]:
            self.set_feature(feature)

    def set_resource(self, resource_type):
        identifier = normalize_resource(resource_type)
        if not resource_allowed(identifier, self.terrain_id, self.feature_type):
            raise ValueError(f'{RESOURCE_SPECS[identifier]["name"]} cannot naturally occur on {self.display_name}')
        self.resource_type = identifier
        self._reconcile_improvement()

    def set_improvement(self, improvement_type, completed_technologies=None):
        kind = normalize_improvement(improvement_type)
        if kind is not None:
            reason = improvement_reason(self, kind, completed_technologies)
            if reason is not None:
                raise ValueError(reason)
        self.improvement_type = kind

    def _reconcile_improvement(self):
        if self.improvement_type is not None and improvement_reason(
                self, self.improvement_type, None, check_existing=False) is not None:
            self.improvement_type = None

    def visible_resource(self, completed_technologies):
        return visible_resource(self.resource_type, completed_technologies)

    @property
    def terrain_id(self):
        return self._terrain_id

    @property
    def rule_key(self):
        return self.terrain_id, self.feature_type, self.resource_type, self.improvement_type

    @property
    def base_type(self):
        return TERRAIN_SPECS[self.terrain_id]['base_type'] if self.terrain_id else 'EDGE'

    @property
    def is_hills(self):
        return bool(self.terrain_id and TERRAIN_SPECS[self.terrain_id]['is_hills'])

    @property
    def is_mountain(self):
        return bool(self.terrain_id and TERRAIN_SPECS[self.terrain_id]['is_mountain'])

    @property
    def is_water(self):
        return bool((self.terrain_id and TERRAIN_SPECS[self.terrain_id]['is_water']) or
                    (self.feature_type and FEATURE_SPECS[self.feature_type]['is_lake']))

    @property
    def static_impassable(self):
        return bool(not self.terrain_id or TERRAIN_SPECS[self.terrain_id]['impassable'] or
                    (self.feature_type and FEATURE_SPECS[self.feature_type]['impassable']))

    @property
    def is_open_ground(self):
        return not self.block_path and not self.is_hills and self.feature_type is None

    @property
    def display_name(self):
        if self.terrain_id is None:
            return 'Edge'
        terrain_name = self.terrain_id.removeprefix('TERRAIN_').replace('GRASS', 'GRASSLAND').replace('_', ' ').title()
        if self.feature_type is None:
            return terrain_name
        feature_name = _FEATURE_NAMES.get(self.feature_type, self.feature_type.removeprefix('FEATURE_').replace('_', ' ').title())
        return f'{terrain_name} / {feature_name}'

    @property
    def movement_cost(self):
        base = TERRAIN_SPECS[self.terrain_id]['movement_cost'] if self.terrain_id else 1
        return base + (FEATURE_SPECS[self.feature_type]['movement_change'] if self.feature_type else 0)

    @property
    def block_path(self):
        # Default land-unit passability; modes with embarking handle water separately.
        # A fortified district (an encampment) also blocks the path.
        return self.static_impassable or self.is_water or self.fortified

    @property
    def defense_bonus(self):
        base = TERRAIN_SPECS[self.terrain_id]['defense_modifier'] if self.terrain_id else 0
        return base + (FEATURE_SPECS[self.feature_type]['defense_modifier'] if self.feature_type else 0)

    @property
    def _terrain_feature_yields(self):
        """Base and feature yields, retaining the legacy trainer overrides."""
        legacy = self._legacy_terrain_type
        legacy_feature = 'FEATURE_FOREST' if legacy == 'FOREST' else None
        if legacy in TERRAIN_YIELDS and self.feature_type == legacy_feature:
            return dict(zip(YIELD_TYPES, TERRAIN_YIELDS[legacy]))
        feature = FEATURE_SPECS[self.feature_type] if self.feature_type else None
        terrain = TERRAIN_SPECS[self.terrain_id] if self.terrain_id else None
        # Base Features.xml defines natural-wonder yields as replacements.
        result = {kind: 0 for kind in YIELD_TYPES}
        if terrain and not (feature and feature['natural_wonder']):
            result.update({kind.removeprefix('YIELD_').lower(): amount for kind, amount in terrain['yields'].items()})
        if feature:
            for kind, amount in feature['yields'].items():
                result[kind.removeprefix('YIELD_').lower()] += amount
        return result

    def yields_for(self, completed_technologies):
        """Tile output using only resources revealed to the supplied player."""
        result = self._terrain_feature_yields
        resource = visible_resource(self.resource_type, completed_technologies)
        if resource is not None:
            for kind, amount in RESOURCE_SPECS[resource]['yields'].items():
                result[kind] += amount
        if self.improvement_type is not None:
            for kind, amount in IMPROVEMENT_SPECS[self.improvement_type]['yields'].items():
                result[kind] += amount
        return result

    @property
    def yields(self):
        """Full potential output; player-facing callers should use yields_for."""
        return self.yields_for(None)

    def get_neighbors(self, grid):
        return [grid[position] for position in neighbor_positions(self.index) if position in grid]


class HexMap:
    def __init__(self, num_rows, num_columns, cell_size=None, cell_offset=None):
        self.num_rows = num_rows
        self.num_columns = num_columns
        self.grid = {(x, y): HexCell((x, y)) for y in range(num_rows)
                     for x in range(num_columns)}
        # Rivers run along hex sides; each is stored as the pair of tiles it separates.
        self.rivers = set()

    def claim_territory(self, origin, owner, radius=1):
        """Claim a hex radius, clipped to the map and independent of terrain."""
        if origin not in self.grid:
            raise ValueError('Territory origin must lie inside the map')
        if not isinstance(owner, str) or not owner.strip():
            raise ValueError('Territory owner must be a nonempty string')
        if isinstance(radius, bool) or not isinstance(radius, int) or radius < 0:
            raise ValueError('Territory radius must be a nonnegative integer')
        claimed = frontier = {origin}
        for _ in range(radius):
            frontier = {neighbor.index for position in frontier
                        for neighbor in self.grid[position].get_neighbors(self.grid)} - claimed
            claimed = claimed | frontier
            if not frontier:
                break
        for position in claimed:
            self.grid[position].owner = owner
        return claimed

    def transfer_territory(self, old_owner, new_owner):
        """Transfer an owner's claimed tiles, preserving all other ownership."""
        for owner in (old_owner, new_owner):
            if not isinstance(owner, str) or not owner.strip():
                raise ValueError('Territory owner must be a nonempty string')
        for cell in self.grid.values():
            if cell.owner == old_owner:
                cell.owner = new_owner

    def border_edges(self):
        """Yield (tile position, outward direction, owner) on territory borders."""
        for cell in self.grid.values():
            if cell.owner is None:
                continue
            x, y = cell.index
            for direction in DIRECTIONS[:-1]:
                dx, dy = movement_delta(direction, y)
                neighbor = self.grid.get((x + dx, y + dy))
                if neighbor is None or neighbor.owner != cell.owner:
                    yield cell.index, direction, cell.owner

    def reachable(self, origin):
        """Return the traversable component containing origin."""
        if origin not in self.grid:
            raise ValueError('Reachability origin must lie inside the map')
        if self.grid[origin].block_path:
            return set()
        visited = {origin}
        pending = [origin]
        while pending:
            for cell in self.grid[pending.pop()].get_neighbors(self.grid):
                if not cell.block_path and cell.index not in visited:
                    visited.add(cell.index)
                    pending.append(cell.index)
        return visited

    def assign_land_types(self, land_types, rng):
        """Split the map into regions of the given land types, keeping each tile's elevation.

        Each tile takes the type of its nearest randomly placed region centre,
        found by flooding outwards from all centres at once. No randomness is
        used for a single land type.
        """
        land_types = tuple(dict.fromkeys(name.upper() for name in land_types))
        if len(land_types) == 1:
            for cell in self.grid.values():
                cell.reshape(land_type=land_types[0])
            return
        positions = sorted(self.grid)
        count = min(len(positions), max(2, round(len(positions) / 12)))
        region = {position: rng.choice(land_types) for position in rng.sample(positions, count)}
        pending = deque(region)
        while pending:
            position = pending.popleft()
            for neighbor in neighbor_positions(position):
                if neighbor in self.grid and neighbor not in region:
                    region[neighbor] = region[position]
                    pending.append(neighbor)
        for position, cell in self.grid.items():
            cell.reshape(land_type=region[position])

    def raise_hills(self, density, rng, keep_flat=()):
        """Turn about `density` of the flat land (not mountains or water) into hills."""
        if density <= 0:
            return
        for position in sorted(self.grid):
            cell = self.grid[position]
            if cell.spec.land_type is None or cell.spec.elevation != 'FLAT' or position in keep_flat:
                continue
            if rng.random() < density:
                cell.reshape(elevation='HILLS')

    def classify_water(self):
        """Water next to land is coast; water further out is ocean."""
        for cell in self.grid.values():
            if cell.is_water:
                near_land = any(n.spec.land_type is not None for n in cell.get_neighbors(self.grid))
                cell.set_terrain('COAST' if near_land else 'OCEAN')

    def _can_hold_river(self, edge):
        return all(position in self.grid and not self.grid[position].is_water for position in edge)

    def add_river(self, first, second):
        """Place a river on the side shared by two adjacent land tiles on the map."""
        first, second = tuple(first), tuple(second)
        edge = frozenset((first, second))
        if len(edge) != 2 or not self._can_hold_river(edge) or direction_between(first, second) is None:
            raise ValueError('A river must lie between two adjacent land tiles on the map')
        self.rivers.add(edge)

    def has_river(self, first, second):
        return frozenset((tuple(first), tuple(second))) in self.rivers

    def river_flags(self, position):
        """River presence on a tile's east, southeast and southwest sides."""
        x, y = position
        return tuple(self.has_river(position, (x + dx, y + dy)) for dx, dy in
                     (movement_delta(d, y) for d in RIVER_OBSERVATION_DIRECTIONS))

    def movement_cost(self, origin, destination):
        """Cost of stepping between adjacent tiles, including any river crossing."""
        cost = self.grid[tuple(destination)].movement_cost
        if self.has_river(origin, destination):
            cost = max(cost, RIVER_CROSSING_COST)
        return cost

    def generate_rivers(self, count, rng):
        """Add up to count rivers that meander across the map along hex sides.

        Each river starts on a random side and grows in both directions,
        usually following a random flow direction, until it leaves the map or
        joins an earlier river. No randomness is used when count is zero.
        """
        if count <= 0:
            return
        map_edges = _map_edges(self.num_rows, self.num_columns)
        existing = {corner for edge in self.rivers for corner in _edge_corners(edge)}
        for _ in range(count):
            candidates = [edge for edge in map_edges if edge not in self.rivers and self._can_hold_river(edge)]
            if not candidates:
                return
            start = rng.choice(candidates)
            angle = rng.uniform(0, 2 * math.pi)
            flow = (math.cos(angle), math.sin(angle))
            self.rivers.add(start)
            corners = sorted(_edge_corners(start), key=lambda c: self._progress(c, flow))
            visited = set(corners)
            limit = self.num_rows + self.num_columns
            # Grow downstream from the leading corner and upstream from the trailing one.
            for corner, direction in ((corners[1], flow), (corners[0], (-flow[0], -flow[1]))):
                self._grow_river(corner, start, direction, rng, visited, existing, limit)
            existing |= visited  # The corners this river passes through.

    def _progress(self, corner, direction):
        points = [_center(position) for position in corner]
        return sum(direction[0] * px + direction[1] * py for px, py in points) / len(points)

    def _grow_river(self, corner, previous, direction, rng, visited, existing, limit):
        for _ in range(limit):
            if corner in existing:
                return  # Joined an earlier river.
            options = []
            for edge in _corner_edges(corner):
                if edge == previous or edge in self.rivers or not self._can_hold_river(edge):
                    continue
                following = next(c for c in _edge_corners(edge) if c != corner)
                if following not in visited:
                    options.append((edge, following))
            if not options:
                return  # Reached the map border.
            if len(options) > 1 and rng.random() < RIVER_FLOW_BIAS:
                edge, following = max(options, key=lambda option: self._progress(option[1], direction))
            else:
                edge, following = rng.choice(options)
            self.rivers.add(edge)
            visited.add(following)
            corner, previous = following, edge
