"""Portable Base XML resource and early-improvement reference rules.

These local tile rules do not reproduce river/coastal adjacency requirements,
late-game yield upgrades, housing, amenities, strategic stockpiles or game-speed
harvest scaling. Ownership, units, movement and charge spending belong to the
production game. Terrain rows describe bare resource sites; a feature-covered
natural site must explicitly support that feature.
"""

import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

from constants import resource_path


SCHEMA = 'ml_civ6.land_catalog.v1'
IMPROVEMENT_TYPES = ('farm', 'mine', 'quarry', 'pasture', 'camp', 'plantation', 'fishing_boats')
SOURCE_FILES = ('Resources.xml', 'Improvements.xml', 'Features.xml')


def _rows(root, table):
    for row in root.findall(f'{table}/Row'):
        result = dict(row.attrib)
        result.update({child.tag: (child.text or '').strip() for child in row})
        yield result


def _technology(value):
    return value.removeprefix('TECH_').lower() if value else None


def _name(identifier, prefix):
    return identifier.removeprefix(prefix).replace('_', ' ').title()


def import_base_catalog(game_path):
    """Read a Civ VI installation or its Base Gameplay/Data directory."""
    location = Path(game_path)
    options = (location / 'Base/Assets/Gameplay/Data', location)
    folder = next((candidate for candidate in options if (candidate / SOURCE_FILES[0]).is_file()), location)
    roots, hashes = {}, {}
    for filename in SOURCE_FILES:
        content = (folder / filename).read_bytes()
        roots[filename] = ET.fromstring(content)
        hashes[f'Base/Assets/Gameplay/Data/{filename}'] = hashlib.sha256(content).hexdigest()

    resources = {}
    resource_root = roots['Resources.xml']
    for row in _rows(resource_root, 'Resources'):
        identifier = row['ResourceType']
        resources[identifier] = {
            'name': _name(identifier, 'RESOURCE_'),
            'resource_class': row['ResourceClassType'].removeprefix('RESOURCECLASS_').lower(),
            'yields': {}, 'prereq_tech': _technology(row.get('PrereqTech')),
            'prereq_civic': row.get('PrereqCivic', '').removeprefix('CIVIC_').lower() or None,
            'valid_terrains': [], 'valid_features': [], 'harvest': None,
            'frequency': int(row.get('Frequency', 0)), 'sea_frequency': int(row.get('SeaFrequency', 0)),
            'lake_eligible': row.get('LakeEligible', 'true').lower() == 'true',
            'requires_river': row.get('RequiresRiver', 'false').lower() == 'true',
            'no_river': row.get('NoRiver', 'false').lower() == 'true',
        }
    for table, field, target in (('Resource_ValidTerrains', 'TerrainType', 'valid_terrains'),
                                  ('Resource_ValidFeatures', 'FeatureType', 'valid_features')):
        for row in _rows(resource_root, table):
            resources[row['ResourceType']][target].append(row[field])
    for row in _rows(resource_root, 'Resource_YieldChanges'):
        resources[row['ResourceType']]['yields'][row['YieldType'].removeprefix('YIELD_').lower()] = int(row['YieldChange'])
    for row in _rows(resource_root, 'Resource_Harvests'):
        spec = resources[row['ResourceType']]
        if spec['harvest'] is None:
            spec['harvest'] = {'prereq_tech': _technology(row.get('PrereqTech')), 'yields': {}}
        spec['harvest']['yields'][row['YieldType'].removeprefix('YIELD_').lower()] = int(row['Amount'])

    improvements = {}
    improvement_root = roots['Improvements.xml']
    for row in _rows(improvement_root, 'Improvements'):
        identifier = row['ImprovementType'].removeprefix('IMPROVEMENT_').lower()
        if identifier not in IMPROVEMENT_TYPES:
            continue
        improvements[identifier] = {'name': _name(row['ImprovementType'], 'IMPROVEMENT_'),
                                   'prereq_tech': _technology(row.get('PrereqTech')), 'yields': {},
                                   'valid_terrains': [], 'valid_features': [], 'valid_resources': {},
                                   'terrain_requirements': {}}
    for table, field, target in (('Improvement_ValidTerrains', 'TerrainType', 'valid_terrains'),
                                  ('Improvement_ValidFeatures', 'FeatureType', 'valid_features')):
        for row in _rows(improvement_root, table):
            identifier = row['ImprovementType'].removeprefix('IMPROVEMENT_').lower()
            if identifier in improvements:
                improvements[identifier][target].append(row[field])
                if table == 'Improvement_ValidTerrains' and (row.get('PrereqTech') or row.get('PrereqCivic')):
                    improvements[identifier]['terrain_requirements'][row[field]] = {
                        'prereq_tech': _technology(row.get('PrereqTech')),
                        'prereq_civic': row.get('PrereqCivic', '').removeprefix('CIVIC_').lower() or None}
    for row in _rows(improvement_root, 'Improvement_ValidResources'):
        identifier = row['ImprovementType'].removeprefix('IMPROVEMENT_').lower()
        if identifier in improvements:
            improvements[identifier]['valid_resources'][row['ResourceType']] = {
                'must_remove_feature': row.get('MustRemoveFeature', 'true').lower() == 'true'}
    for row in _rows(improvement_root, 'Improvement_YieldChanges'):
        identifier = row['ImprovementType'].removeprefix('IMPROVEMENT_').lower()
        if identifier in improvements:
            improvements[identifier]['yields'][row['YieldType'].removeprefix('YIELD_').lower()] = int(row['YieldChange'])
    improvements = {identifier: improvements[identifier] for identifier in IMPROVEMENT_TYPES}

    clearing = {}
    for row in _rows(roots['Features.xml'], 'Features'):
        if row.get('Removable', 'false').lower() == 'true' and row.get('RemoveTech'):
            clearing[row['FeatureType']] = {'prereq_tech': _technology(row['RemoveTech']), 'yields': {}}
    for row in _rows(roots['Features.xml'], 'Feature_Removes'):
        if row['FeatureType'] in clearing:
            clearing[row['FeatureType']]['yields'][row['YieldType'].removeprefix('YIELD_').lower()] = int(row['Yield'])
    return {'schema': SCHEMA, 'source': {'kind': 'base_game_xml', 'rules_scope': 'base_game_reference',
                                       'files': list(hashes), 'sha256': hashes},
            'resources': resources, 'improvements': improvements, 'feature_clearing': clearing}


def _identifier(value, prefix, definitions):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'Unknown {prefix.lower().rstrip("_")}: {value!r}')
    normalized = value.strip().upper().replace(' ', '_')
    if not normalized.startswith(prefix):
        normalized = prefix + normalized
    if normalized not in definitions:
        raise ValueError(f'Unknown {prefix.lower().rstrip("_")}: {value!r}')
    return normalized


def normalize_resource(value):
    return None if value is None else _identifier(value, 'RESOURCE_', RESOURCE_SPECS)


def normalize_improvement(value):
    if value is None:
        return None
    canonical = _identifier(value, 'IMPROVEMENT_', {'IMPROVEMENT_' + key.upper() for key in IMPROVEMENT_SPECS})
    return canonical.removeprefix('IMPROVEMENT_').lower()


def resource_allowed(resource, terrain, feature=None):
    """Check natural placement, without river or regional map constraints."""
    identifier = normalize_resource(resource)
    if identifier is None:
        return True
    spec = RESOURCE_SPECS[identifier]
    if feature is not None:
        return feature in spec['valid_features']
    return terrain in spec['valid_terrains']


def visible_resource(resource, completed):
    identifier = normalize_resource(resource)
    if identifier is None or completed is None:
        return identifier
    spec = RESOURCE_SPECS[identifier]
    if spec['prereq_tech'] and spec['prereq_tech'] not in completed:
        return None
    # Civics are not implemented; their artifact deposits remain hidden.
    if spec['prereq_civic'] and spec['prereq_civic'] not in completed:
        return None
    return identifier


def improvement_reason(cell, kind, completed, *, check_existing=True):
    """Return a human-readable rejection, or None for a legal local tile."""
    try:
        kind = normalize_improvement(kind)
    except ValueError as error:
        return str(error)
    if kind is None:
        return 'Choose an improvement'
    spec = IMPROVEMENT_SPECS[kind]
    if check_existing and getattr(cell, 'improvement_type', None) == kind:
        return f'{spec["name"]} is already built here'
    if cell.static_impassable:
        return 'Impassable tiles cannot be improved'
    feature = cell.feature_type
    if feature and feature not in ('FEATURE_FOREST', 'FEATURE_JUNGLE', 'FEATURE_MARSH',
                                    'FEATURE_FLOODPLAINS', 'FEATURE_OASIS', 'FEATURE_ICE'):
        return 'Natural wonders cannot be improved'
    if completed is not None and spec['prereq_tech'] and spec['prereq_tech'] not in completed:
        return f'{spec["name"]} requires {spec["prereq_tech"].replace("_", " ").title()}'
    if kind == 'fishing_boats':
        if not cell.is_water or cell.terrain_id != 'TERRAIN_COAST':
            return 'Fishing Boats require a coastal water resource'
    elif cell.is_water:
        return 'This improvement requires land'

    resource = visible_resource(cell.resource_type, completed)
    resource_rule = spec['valid_resources'].get(resource)
    if resource is not None and resource_rule is None:
        return f'{spec["name"]} cannot improve {RESOURCE_SPECS[resource]["name"]}'
    if resource is None:
        if kind not in ('farm', 'mine'):
            return f'{spec["name"]} requires a compatible resource'
        terrain_ok = cell.terrain_id in spec['valid_terrains']
        feature_ok = feature in spec['valid_features']
        if not terrain_ok and not feature_ok:
            return f'{spec["name"]} cannot be built on this terrain'
        requirement = spec['terrain_requirements'].get(cell.terrain_id)
        if requirement:
            # The current simulator has no civics system.
            if completed is not None and requirement['prereq_civic']:
                return f'{spec["name"]} here requires {requirement["prereq_civic"].replace("_", " ").title()}'
            if completed is not None and requirement['prereq_tech'] not in completed:
                return f'{spec["name"]} here requires {requirement["prereq_tech"].replace("_", " ").title()}'
    if feature is not None and feature not in spec['valid_features']:
        if resource_rule is None or resource_rule['must_remove_feature']:
            label = feature.removeprefix('FEATURE_').replace('_', ' ').title()
            return f'Clear {label} before building {spec["name"]}'
    return None


def harvest_reason(cell, completed):
    resource = visible_resource(cell.resource_type, completed)
    if resource is None:
        return 'There is no visible resource to harvest'
    harvest = RESOURCE_SPECS[resource]['harvest']
    if harvest is None:
        return f'{RESOURCE_SPECS[resource]["name"]} cannot be harvested'
    prerequisite = harvest['prereq_tech']
    if completed is not None and prerequisite and prerequisite not in completed:
        return f'Harvesting requires {prerequisite.replace("_", " ").title()}'
    return None


_catalog_path = Path(resource_path('data/land_development.json'))
CATALOG = json.loads(_catalog_path.read_text(encoding='utf-8'))
if CATALOG.get('schema') != SCHEMA:
    raise ValueError('Unsupported land-development catalog schema')
RESOURCE_SPECS = CATALOG['resources']
IMPROVEMENT_SPECS = {kind: CATALOG['improvements'][kind] for kind in IMPROVEMENT_TYPES}
FEATURE_CLEARING = CATALOG['feature_clearing']
