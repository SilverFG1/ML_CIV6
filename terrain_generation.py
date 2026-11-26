"""Seeded base-terrain maps for the land-only production skirmish.

This is a compact biome generator, not Civ VI's continent/river/wonder generator.
Feature placement checks terrain compatibility; wonder shapes and adjacency
abilities remain outside this simulator.
"""

from class_hex import HexMap, FEATURE_SPECS, FEATURE_VALID_TERRAINS


def _family(rng, latitude):
    if latitude > .8:
        return rng.choices(('SNOW', 'TUNDRA', 'PLAINS'), weights=(5, 4, 1))[0]
    if latitude > .5:
        return rng.choices(('TUNDRA', 'PLAINS', 'GRASS'), weights=(4, 3, 3))[0]
    return rng.choices(('GRASS', 'PLAINS', 'DESERT'), weights=(4, 4, 2))[0]


def _feature(cell, identifier):
    if cell.terrain_id not in FEATURE_VALID_TERRAINS[identifier]:
        return False
    cell.set_feature(identifier)
    return True


def generate_base_map(width, height, rng, city_position, unit_count,
                      mountain_density=.1, forest_density=.3):
    """Keep cities and starting armies in one sufficiently large land component."""
    for _ in range(60):
        tile_map = HexMap(height, width)
        for (x, y), cell in tile_map.grid.items():
            latitude = abs(2 * y / (height - 1) - 1)
            coast_edge = x in (0, width - 1)
            if rng.random() < (.35 if coast_edge else .07):
                cell.set_terrain('TERRAIN_COAST')
                continue
            family = _family(rng, latitude)
            if rng.random() < mountain_density:
                suffix = '_MOUNTAIN'
            else:
                suffix = '_HILLS' if rng.random() < .25 else ''
            cell.set_terrain(f'TERRAIN_{family}{suffix}')

        # Water with no land neighbor is ocean; shore water remains coast.
        for cell in tile_map.grid.values():
            if cell.is_water and all(neighbor.is_water for neighbor in cell.get_neighbors(tile_map.grid)):
                cell.set_terrain('TERRAIN_OCEAN')

        for (x, y), cell in tile_map.grid.items():
            latitude = abs(2 * y / (height - 1) - 1)
            if cell.is_water:
                if latitude > .8 and rng.random() < .35:
                    _feature(cell, 'FEATURE_ICE')
            elif not cell.is_mountain:
                if rng.random() < forest_density and _feature(cell, 'FEATURE_FOREST'):
                    continue
                if latitude < .6 and rng.random() < .25 and _feature(cell, 'FEATURE_JUNGLE'):
                    continue
                if rng.random() < .08 and _feature(cell, 'FEATURE_MARSH'):
                    continue
                if rng.random() < .12 and _feature(cell, 'FEATURE_OASIS'):
                    continue
                if rng.random() < .12:
                    _feature(cell, 'FEATURE_FLOODPLAINS')

        # A single reference wonder tile can appear on larger maps. Its native
        # multi-tile geometry and special abilities are deliberately not inferred.
        if width * height >= 36:
            wonders = [identifier for identifier, spec in FEATURE_SPECS.items() if spec['natural_wonder']]
            rng.shuffle(wonders)
            for identifier in wonders:
                candidates = [cell for cell in tile_map.grid.values()
                              if cell.index != city_position and cell.feature_type is None
                              and cell.terrain_id in FEATURE_VALID_TERRAINS[identifier]]
                if candidates:
                    rng.choice(candidates).set_feature(identifier)
                    break

        tile_map.grid[city_position].set_terrain('GRASSLAND')
        component = tile_map.reachable(city_position)
        neighbors = tile_map.grid[city_position].get_neighbors(tile_map.grid)
        if len(component) >= unit_count + 2 and sum(not cell.block_path for cell in neighbors) >= min(unit_count, 3):
            return tile_map

    # Dense/tiny scenarios still get a connected opening without flattening the
    # entire map. Breadth-first expansion also guarantees a separate home site.
    opened = {city_position}
    pending = [city_position]
    while pending and len(opened) < unit_count + 2:
        position = pending.pop(0)
        for cell in tile_map.grid[position].get_neighbors(tile_map.grid):
            if cell.index not in opened:
                cell.set_terrain('GRASSLAND')
                opened.add(cell.index)
                pending.append(cell.index)
                if len(opened) >= unit_count + 2:
                    break
    return tile_map
