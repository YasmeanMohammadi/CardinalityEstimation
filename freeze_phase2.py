"""Freeze successful SQLite measurements and reproducible template partitions."""
import argparse
import collections
import csv
import hashlib
import json
import math
import sqlite3
from pathlib import Path
from phase2 import split, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('phase2_output'))
    parser.add_argument('--out', type=Path, default=Path('phase2_frozen'))
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit('Frozen destination already exists. Choose a new destination.')
    with sqlite3.connect(f'file:{args.source / "measurements.sqlite"}?mode=ro', uri=True) as db:
        records = [json.loads(row[0]) for row in db.execute('SELECT result FROM measurements ORDER BY query_id')]
    successful = [r for r in records if r['status'] == 'ok']
    for row in successful:
        if not isinstance(row['actual_cardinality'], int) or row['actual_cardinality'] < 0:
            raise ValueError('Invalid exact count')
        if not math.isfinite(row['neo4j_estimate']) or row['neo4j_estimate'] < 0:
            raise ValueError('Invalid estimate')
    if not successful or len({r['query_id'] for r in successful}) != len(successful):
        raise ValueError('Empty or duplicate dataset')
    args.out.mkdir()
    write_json(args.out / 'measured.json', successful)
    generation = json.loads((args.source / 'generation.json').read_text())
    write_json(args.out / 'generation.json', generation)
    split(args)
    assignments = json.loads((args.out / 'splits.json').read_text())['queries']
    summary = {}
    for partition in ['train', 'validation', 'test']:
        subset = [r for r in successful if assignments[r['query_id']] == partition]
        write_json(args.out / f'{partition}.json', subset)
        summary[partition] = {'queries': len(subset), 'templates': len({r['template_id'] for r in subset}), 'zeros': sum(r['actual_cardinality'] == 0 for r in subset), 'families': dict(collections.Counter(r['pattern_family'] for r in subset))}
    with (args.out / 'dataset.csv').open('w', newline='') as stream:
        fields = ['query_id', 'template_id', 'pattern_family', 'actual_cardinality', 'neo4j_estimate', 'partition']
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(dict(r, partition=assignments[r['query_id']]) for r in successful)
    hashes = {name: hashlib.sha256((args.out / name).read_bytes()).hexdigest() for name in ['measured.json', 'generation.json', 'splits.json']}
    audit = {'successful': len(successful), 'excluded_failed': len(records)-len(successful), 'seed': args.seed, 'partitions': summary, 'sha256': hashes}
    write_json(args.out / 'freeze_manifest.json', audit)
    print(json.dumps(audit, indent=2))


if __name__ == '__main__':
    main()
