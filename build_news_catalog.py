"""Build news_catalog.json from the current VTE + VTETradingHub news Defs.

The offline simulator cannot load RimWorld's DefDatabase, so this script snapshots
the metadata the Stage-3 environment needs: event kind, commonality, impact and
delay ranges, and affected thing categories/defs. Native VTE news and the 35
VTETradingHub 1.12.0 events are both included.

Usage:
    python build_news_catalog.py \
        --vte-news "<workshop>/2785616901/1.6/Defs/NewsDefs/News.xml" \
        --hub-news "Defs/News/VTEHub_News.xml"
"""

from __future__ import annotations

import argparse
import json
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_VTE = Path(r"C:\Program Files (x86)\Steam\steamapps\workshop\content\294100\2785616901\1.6\Defs\NewsDefs\News.xml")
DEFAULT_HUB = Path(r"C:\Program Files (x86)\Steam\steamapps\common\RimWorld\Mods\VTETradingHub\Defs\News\VTEHub_News.xml")


def parse_range(text):
    if not text:
        return None
    match = re.match(r'^\s*(-?[\d.]+)\s*~\s*(-?[\d.]+)\s*$', text)
    if not match:
        raise ValueError(f'Unparseable range: {text!r}')
    return float(match.group(1)), float(match.group(2))


def classify_native(def_element):
    parent = def_element.get('ParentName') or ''
    if 'Company' in parent:
        return 'company'
    if 'Faction' in parent:
        return 'goods_faction'
    if 'Settlement' in parent:
        return 'goods_settlement'
    raise ValueError(f'Unknown native news parent: {parent!r} for {def_element.findtext("defName")}')


def classify_worker(worker):
    if 'Company' in worker:
        return 'company'
    if 'Sector' in worker:
        return 'sector'
    if 'Macro' in worker:
        return 'macro'
    if 'GlobalTrade' in worker:
        return 'goods_global'
    if 'Faction' in worker:
        return 'goods_faction'
    if 'Settlement' in worker:
        return 'goods_settlement'
    raise ValueError(f'Unknown news worker: {worker!r}')


def parse_defs(element, source):
    records = []
    for child in element:
        if not child.tag.endswith('NewsDef'):
            continue
        def_name = child.findtext('defName')
        if not def_name:
            continue
        worker = child.findtext('newsWorker')
        if worker:
            kind = classify_worker(worker)
        else:
            kind = classify_native(child)
        impact = parse_range(child.findtext('priceImpactRandomInRange'))
        delay = parse_range(child.findtext('priceImpactTicksDelay'))
        if impact is None:
            raise ValueError(f'{def_name}: missing priceImpactRandomInRange')
        commonality = float(child.findtext('commonality') or 1)
        categories = [li.text for li in child.findall('thingCategories/li') if li.text]
        thing_defs = [li.text for li in child.findall('thingDefs/li') if li.text]
        records.append({
            'def': def_name,
            'source': source,
            'kind': kind,
            'commonality': commonality,
            'impact_min': impact[0],
            'impact_max': impact[1],
            'delay_min_ticks': int(delay[0]) if delay else 0,
            'delay_max_ticks': int(delay[1]) if delay else 0,
            'categories': categories,
            'thing_defs': thing_defs,
        })
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--vte-news', type=Path, default=DEFAULT_VTE)
    parser.add_argument('--hub-news', type=Path, default=DEFAULT_HUB)
    parser.add_argument('--output', type=Path, default=HERE / 'news_catalog.json')
    parser.add_argument('--impact-scale', type=float, default=0.35)
    parser.add_argument('--min-per-day', type=int, default=5)
    parser.add_argument('--max-per-day', type=int, default=10)
    args = parser.parse_args()
    for path in (args.vte_news, args.hub_news):
        if not path.is_file():
            raise FileNotFoundError(path)
    native = parse_defs(ET.parse(args.vte_news).getroot(), 'VTE')
    custom = parse_defs(ET.parse(args.hub_news).getroot(), 'VTEHub')
    records = native + custom
    if len({record['def'] for record in records}) != len(records):
        raise ValueError('Duplicate news defName across VTE and VTEHub')
    payload = {
        'schema_version': 1,
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        'generated_from': {
            'vte_news': str(args.vte_news),
            'hub_news': str(args.hub_news),
        },
        'impact_scale': args.impact_scale,
        'min_per_day': args.min_per_day,
        'max_per_day': args.max_per_day,
        'counts': {
            'total': len(records),
            'native_vte': len(native),
            'vtehub_custom': len(custom),
            'by_kind': {kind: sum(1 for r in records if r['kind'] == kind)
                        for kind in sorted({r['kind'] for r in records})},
        },
        'defs': records,
    }
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f"wrote {args.output}: {len(records)} defs, counts={payload['counts']}")


if __name__ == '__main__':
    main()
