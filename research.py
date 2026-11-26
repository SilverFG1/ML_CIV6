"""Small base-game technology tree for the production simulator's units.

Costs and prerequisite edges come from Base/Assets/Gameplay/Data/Technologies.xml.
Science income and turn ownership belong to the production game, not this module.
"""

from dataclasses import dataclass, field
import math
from numbers import Real


@dataclass(frozen=True)
class TechnologySpec:
    name: str
    cost: int
    prerequisites: tuple[str, ...] = ()


TECHNOLOGIES = {
    'mining': TechnologySpec('Mining', 25),
    'animal_husbandry': TechnologySpec('Animal Husbandry', 25),
    'archery': TechnologySpec('Archery', 50, ('animal_husbandry',)),
    'bronze_working': TechnologySpec('Bronze Working', 80, ('mining',)),
    'the_wheel': TechnologySpec('The Wheel', 80, ('mining',)),
    'masonry': TechnologySpec('Masonry', 80, ('mining',)),
    'pottery': TechnologySpec('Pottery', 25),
    'irrigation': TechnologySpec('Irrigation', 50, ('pottery',)),
    'sailing': TechnologySpec('Sailing', 50),
}


def _science_amount(value):
    try:
        valid = (not isinstance(value, bool) and isinstance(value, Real)
                 and math.isfinite(value) and value >= 0)
    except (OverflowError, TypeError, ValueError):
        valid = False
    if not valid:
        raise ValueError('Science must be a finite, nonnegative number')
    return float(value)


@dataclass
class ResearchState:
    current: str | None = 'mining'
    completed: set[str] = field(default_factory=set)
    progress: dict[str, float] = field(default_factory=lambda: {key: 0.0 for key in TECHNOLOGIES})
    overflow: float = 0.0

    def available_technologies(self):
        return tuple(key for key, spec in TECHNOLOGIES.items()
                     if key not in self.completed and all(item in self.completed for item in spec.prerequisites))

    def select(self, technology):
        if not isinstance(technology, str) or technology not in TECHNOLOGIES:
            raise ValueError(f'Unknown technology: {technology!r}')
        if technology in self.completed:
            raise ValueError(f'{TECHNOLOGIES[technology].name} is already researched')
        missing = [item for item in TECHNOLOGIES[technology].prerequisites if item not in self.completed]
        if missing:
            names = ', '.join(TECHNOLOGIES[item].name for item in missing)
            raise ValueError(f'{TECHNOLOGIES[technology].name} requires {names}')
        self.current = technology

    def advance(self, science):
        """Invest one turn's science, completing at most one technology."""
        amount = _science_amount(science)
        if self.current is None:
            return None
        technology = self.current
        spec = TECHNOLOGIES[technology]
        total = self.progress[technology] + self.overflow + amount
        if not math.isfinite(total):
            raise ValueError('Research progress must remain finite')
        # Population science is fractional; floating-point noise must not delay
        # a mathematically complete technology by an entire turn.
        if total < spec.cost and not math.isclose(total, spec.cost, rel_tol=0, abs_tol=1e-9):
            self.progress[technology] = total
            self.overflow = 0.0
            return None
        self.progress[technology] = float(spec.cost)
        self.overflow = max(0.0, total - spec.cost)
        self.completed.add(technology)
        self.current = None
        return technology

    def turns_remaining(self, science_per_turn):
        rate = _science_amount(science_per_turn)
        if self.current is None or rate == 0:
            return None
        remaining = max(0.0, TECHNOLOGIES[self.current].cost - self.progress[self.current] - self.overflow)
        # Selection never completes research; even banked overflow is invested
        # only when the next turn's advance is resolved.
        turns = remaining / rate
        nearest = round(turns)
        if math.isclose(turns, nearest, rel_tol=0, abs_tol=1e-10):
            turns = nearest
        return max(1, math.ceil(turns))
