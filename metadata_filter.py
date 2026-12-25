"""Catalog-backed, pre-retrieval legal metadata filtering."""
import json
import re
from pathlib import Path

FIELDS = ('court', 'year', 'case', 'jurisdiction', 'topic')
CATALOG_PATH = Path(__file__).with_name('legal_metadata.json')

def normalize(value):
    return ' '.join(str(value).casefold().split())

def values(value):
    return value if isinstance(value, list) else ([] if value is None else [value])

def load_metadata_catalog():
    return json.loads(CATALOG_PATH.read_text(encoding='utf-8'))

def attach_metadata(documents, catalog):
    for doc in documents:
        name = Path(doc.metadata.get('file_name') or doc.metadata.get('file_path') or '').name
        for field in FIELDS:
            if field in catalog.get(name, {}):
                doc.metadata[field] = catalog[name][field]
        # Keep retrieval text comparable with the baseline; fields remain filterable.
        for attr in ('excluded_embed_metadata_keys', 'excluded_llm_metadata_keys'):
            existing = getattr(doc, attr, [])
            setattr(doc, attr, list(dict.fromkeys([*existing, *FIELDS])))
    return documents

def extract_query_metadata(query, catalog):
    query = normalize(query)
    filters = {}
    # Standalone years only, not years embedded in hyphenated case IDs.
    years = re.findall(r'(?<![\w-])(?:18|19|20|21)\d{2}(?![\w-])', query)
    if years:
        filters['year'] = sorted(set(years))
    for field in ('court', 'case', 'jurisdiction', 'topic'):
        candidates = {normalize(v) for item in catalog.values() for v in values(item.get(field)) if v is not None and str(v).strip()}
        matches = []
        remaining = query
        for value in sorted(candidates, key=lambda x: (-len(x), x)):
            pattern = r'(?<!\w)' + re.escape(value) + r'(?!\w)'
            if re.search(pattern, remaining):
                matches.append(value)
                remaining = re.sub(pattern, ' ', remaining)
        if matches:
            filters[field] = matches
    return filters

def parse_explicit_filters(raw):
    if not raw or not raw.strip():
        return {}
    obj = json.loads(raw)
    if not isinstance(obj, dict) or set(obj) - set(FIELDS):
        raise ValueError('Filters must be a JSON object with court, year, case, jurisdiction or topic keys.')
    for field, value in obj.items():
        if not values(value) or any(type(v) not in (str, int) or not str(v).strip() for v in values(value)):
            raise ValueError(f'Invalid filter value for {field}.')
    return obj

def filter_nodes(nodes, filters):
    return [node for node in nodes if all(
        {normalize(v) for v in values(node.metadata.get(field)) if v is not None}
        & {normalize(v) for v in values(expected)}
        for field, expected in filters.items()
    )]

def select_nodes(base_nodes, all_nodes, filters):
    base = filter_nodes(base_nodes, filters)
    allowed = {node.node_id for node in base}
    return base, [node for node in all_nodes if node.index_id in allowed]
