"""Citizen assignment and food growth for the small production simulator.

The food, science and Palace yields and the growth parameters are taken from
Civ VI's installed Base XML. The growth formula and nearest-integer rounding
below are simulator assumptions: those XML files do not expose the engine's
formula or establish exact parity with its growth rules.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
import math
from numbers import Real


FOOD_PER_CITIZEN = 2
SCIENCE_PER_CITIZEN = 0.7
CAPITAL_PRODUCTION = 2
CAPITAL_SCIENCE = 2
FOCUSES = ('balanced', 'food', 'production', 'science')
YIELD_TYPES = ('food', 'production', 'gold', 'science', 'culture', 'faith')

_FOOD_ORDER = ('food', 'production', 'science', 'gold', 'culture', 'faith')
_PRODUCTION_ORDER = ('production', 'food', 'science', 'gold', 'culture', 'faith')
_SCIENCE_ORDER = ('science', 'food', 'production', 'gold', 'culture', 'faith')


def _population(value):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError('Population must be a positive integer')
    return value


def _number(value, name, *, nonnegative=False):
    try:
        valid = (not isinstance(value, bool) and isinstance(value, Real)
                 and math.isfinite(value) and (not nonnegative or value >= 0))
    except (OverflowError, TypeError, ValueError):
        valid = False
    if not valid:
        qualifier = 'finite, nonnegative' if nonnegative else 'finite'
        raise ValueError(f'{name} must be a {qualifier} number')
    return float(value)


def _focus(value):
    if value not in FOCUSES:
        raise ValueError(f'Focus must be one of {", ".join(FOCUSES)}')
    return value


def _position(value):
    if (not isinstance(value, tuple) or len(value) != 2
            or any(isinstance(item, bool) or not isinstance(item, int) for item in value)):
        raise ValueError('Tile positions must be pairs of integer coordinates')
    return value


def growth_threshold(population):
    """Return a simulator threshold using verified Base growth parameters.

    Formula and rounding are assumptions, rather than verified engine behavior:
    round half upward for 15 + 8*(population-1) + (population-1)**1.5.
    """
    previous = _population(population) - 1
    return math.floor(15 + 8 * previous + previous ** 1.5 + 0.5)


@dataclass
class CityEconomy:
    population: int = 1
    food_stockpile: float = 0.0
    focus: str = 'balanced'
    pinned_tiles: set[tuple[int, int]] = field(default_factory=set)

    def __post_init__(self):
        _population(self.population)
        self.food_stockpile = _number(self.food_stockpile, 'Food stockpile', nonnegative=True)
        _focus(self.focus)
        self.pinned_tiles = {_position(position) for position in self.pinned_tiles}

    def advance(self, food_surplus):
        """Apply one food tick, changing population by at most one citizen."""
        surplus = _number(food_surplus, 'Food surplus')
        total = self.food_stockpile + surplus
        if not math.isfinite(total):
            raise ValueError('Food stockpile must remain finite')
        if total < 0:
            self.food_stockpile = 0.0
            if self.population > 1:
                self.population -= 1
                return 'starved'
            return None
        threshold = growth_threshold(self.population)
        if total >= threshold:
            self.food_stockpile = total - threshold
            self.population += 1
            return 'grew'
        self.food_stockpile = total
        return None

    def turns_to_growth(self, food_surplus):
        surplus = _number(food_surplus, 'Food surplus')
        if surplus <= 0:
            return None
        remaining = max(0.0, growth_threshold(self.population) - self.food_stockpile)
        return max(1, math.ceil(remaining / surplus))

    def turns_to_starvation(self, food_surplus):
        surplus = _number(food_surplus, 'Food surplus')
        if surplus >= 0 or self.population <= 1:
            return None
        return math.floor(self.food_stockpile / -surplus) + 1


def select_worked_tiles(candidates, population, center_food, focus='balanced', pinned_tiles=()):
    """Choose one eligible tile per citizen, preserving explicitly pinned tiles.

    The caller supplies only legal tiles. Balanced allocation first seeks food
    consumption plus a surplus of two, then favors production. Coordinate order
    breaks otherwise equal rankings, independently of dictionary insertion order.
    """
    population = _population(population)
    focus = _focus(focus)
    current_food = _number(center_food, 'City-center food', nonnegative=True)
    if not isinstance(candidates, Mapping):
        raise ValueError('Candidates must map tile positions to yields')
    yields = {}
    for position, values in candidates.items():
        position = _position(position)
        if not isinstance(values, Mapping) or set(values) != set(YIELD_TYPES):
            raise ValueError('Each candidate must provide all six tile yields')
        yields[position] = {kind: _number(values[kind], f'{kind.title()} yield') for kind in YIELD_TYPES}
    pins = tuple(_position(position) for position in pinned_tiles)
    if len(set(pins)) != len(pins):
        raise ValueError('Pinned tiles must be unique')
    if len(pins) > population:
        raise ValueError('Pinned tiles cannot exceed population')
    if any(position not in yields for position in pins):
        raise ValueError('Pinned tiles must be eligible candidates')
    selected = sorted(pins)
    remaining = set(yields) - set(selected)
    current_food += sum(yields[position]['food'] for position in selected)
    while len(selected) < population and remaining:
        if focus == 'food' or (focus == 'balanced' and current_food < FOOD_PER_CITIZEN * population + 2):
            order = _FOOD_ORDER
        elif focus == 'science':
            order = _SCIENCE_ORDER
        else:
            order = _PRODUCTION_ORDER
        position = min(remaining, key=lambda item: tuple(-yields[item][kind] for kind in order) + item)
        selected.append(position)
        remaining.remove(position)
        current_food += yields[position]['food']
    return tuple(selected)
