"""Phase 2 workload generation, resumable collection, and template splits."""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import random
import re
import sqlite3
import time
from dataclasses import asdict
from pathlib import Path

from neo4j import GraphDatabase, Query
from neo4j.exceptions import ServiceUnavailable, SessionExpired
from build_pilot_dataset import Instance, build_workload, extract_pattern_estimate, resolve_credentials


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:20]


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)


def generate(args):
    schema = json.loads(Path(args.schema).read_text())
    domains = json.loads(Path(args.domains).read_text())
    # Extend the existing structural templates, preserving their explicit guards.
    bases = {}
    for instance in build_workload(schema):
        bases.setdefault((instance.match, instance.where), instance)
    rng = random.Random(args.seed)
    candidates = {}
    for base in bases.values():
        movie_vars = re.findall(r'\((\w+):Movie\)', base.match)
        for variable, (prop, values), operator in itertools.product(movie_vars, sorted(domains.items()), ['=', '>=', '<=']):
            if not prop.isidentifier() or not values or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in values):
                raise ValueError('Domains must map numeric Movie property names to finite numeric values')
            match = base.match
            predicate = base.where
            conjunction = ' AND ' if 'WHERE ' in match or predicate else 'WHERE '
            predicate += conjunction + f'{variable}.`{prop}` {operator} $movie_value'
            template_id = identity([match, predicate, base.return_vars])
            ratings = sorted({entry['value'] for entry in schema['rated_value_distribution']})
            impossible_rating = max(ratings) + 1

            parameter_names = sorted(base.params)
            combinations = list(itertools.product(ratings, repeat=len(parameter_names)))
            if parameter_names:
                combinations.append(tuple(impossible_rating for _ in parameter_names))
            for combination, value in itertools.product(combinations, sorted(set(values))):
                parameters = dict(zip(parameter_names, combination))
                if 'lo' in parameters and parameters['lo'] > parameters['hi']:
                    continue
                parameters['movie_value'] = value
                instance = Instance('', template_id, base.pattern_family, match, predicate, base.return_vars, parameters)
                instance.query_id = identity([template_id, parameters])
                record = asdict(instance)
                record['zero_construction'] = bool(parameter_names and all(parameters[k] == impossible_rating for k in parameter_names) and any(op in base.where for op in [' = ', ' >= ', ' > ']))
                candidates[instance.query_id] = record
    # Round-robin sampling retains template diversity even with large domains.
    groups = {}
    for record in candidates.values():
        groups.setdefault(record['template_id'], []).append(record)
    queues = list(groups.values())
    rng.shuffle(queues)
    for queue in queues:
        rng.shuffle(queue)
    selected = []
    while queues and len(selected) < args.size:
        remaining = []
        for queue in queues:
            if len(selected) == args.size:
                break
            selected.append(queue.pop())
            if queue:
                remaining.append(queue)
        queues = remaining
    if len(selected) < args.size:
        raise ValueError(f'Only {len(selected)} unique instances available. Expand observed numeric domains or request a smaller size.')
    workload_path = args.out / 'workload.json'
    if workload_path.exists() and json.loads(workload_path.read_text()) != selected:
        raise ValueError('Existing workload differs. Use a new output directory.')
    write_json(workload_path, selected)
    write_json(args.out / 'generation.json', {'seed': args.seed, 'requested': args.size, 'templates': len({r['template_id'] for r in selected}), 'schema': schema, 'domains': domains})
    print(f'Generated {len(selected)} instances')


def connect(args):
    uri, user, password, database = resolve_credentials(args)
    return GraphDatabase.driver(uri, auth=(user, password)), database


def discover(args):
    driver, database = connect(args)
    with driver, driver.session(database=database, default_access_mode='READ') as session:
        rows = session.run(Query('MATCH (m:Movie) UNWIND keys(m) AS property WITH DISTINCT property RETURN property', timeout=args.timeout)).data()
        domains = {}
        for row in rows:
            prop = row['property']
            if not prop.isidentifier():
                continue
            values = session.run(Query(f'MATCH (m:Movie) RETURN DISTINCT m.`{prop}` AS value ORDER BY value LIMIT 2000', timeout=args.timeout)).value()
            numeric = [v for v in values if isinstance(v, (float, int)) and not isinstance(v, bool) and math.isfinite(v)]
            if numeric:
                domains[prop] = sorted(set(numeric))
        write_json(args.out / 'movie_domains.json', domains)
        print(f'Discovered {len(domains)} numeric Movie properties')


def collect(args):
    workload = json.loads((args.out / 'workload.json').read_text())
    driver, database = connect(args)
    with sqlite3.connect(args.out / 'measurements.sqlite') as db, driver:
        db.execute('CREATE TABLE IF NOT EXISTS measurements (query_id TEXT PRIMARY KEY, status TEXT, result TEXT)')
        processed = 0
        for record in workload:
            previous = db.execute('SELECT status FROM measurements WHERE query_id=?', (record['query_id'],)).fetchone()
            if previous and (previous[0] == 'ok' or not args.retry_failed):
                continue
            if processed >= args.limit:
                break
            instance = Instance(**{k: record[k] for k in Instance.__dataclass_fields__})
            result = dict(record)
            start = time.monotonic()
            connection_failed = False
            try:
                with driver.session(database=database, default_access_mode='READ') as session:
                    summary = session.run(Query('EXPLAIN ' + instance.nonagg_cypher, timeout=args.timeout), instance.params).consume()
                    estimate, operator, ambiguous = extract_pattern_estimate(summary.plan, set(instance.return_vars))
                    result.update(plan=summary.plan, neo4j_estimate=estimate, estimate_operator=operator)
                    if ambiguous or estimate is None or not math.isfinite(estimate) or estimate < 0:
                        raise ValueError('Ambiguous or invalid pattern estimate')
                    actual = session.run(Query(instance.count_cypher, timeout=args.timeout), instance.params).single(strict=True)[0]
                    result.update(actual_cardinality=int(actual), status='ok')
            except Exception as exc:
                code = getattr(exc, 'code', None)
                connection_failed = isinstance(exc, (ServiceUnavailable, SessionExpired)) or code == 'Neo.TransientError.General.DatabaseUnavailable'
                result.update(status='failed', error_type=type(exc).__name__, error_code=code)
            result['collection_seconds'] = time.monotonic() - start
            db.execute('INSERT OR REPLACE INTO measurements VALUES (?, ?, ?)', (instance.query_id, result['status'], json.dumps(result)))
            db.commit()
            processed += 1
            detail = result.get("error_code") or result.get("error_type") or ""
            print(f'{processed}: {instance.query_id} {result["status"]} {detail}', flush=True)
            if connection_failed:
                print("Collection paused after a connection/database availability failure. "
                      "Completed counts are saved. Resume with --retry-failed when connectivity returns.", flush=True)
                break
        workload_ids = {r['query_id'] for r in workload}
        records = []
        for stored in db.execute('SELECT result FROM measurements ORDER BY query_id'):
            result = json.loads(stored[0])
            if result['query_id'] in workload_ids:
                records.append(result)
        write_json(args.out / 'measured.json', records)
        fields = ['query_id', 'template_id', 'pattern_family', 'actual_cardinality', 'neo4j_estimate', 'estimate_operator', 'collection_seconds', 'status']
        with (args.out / 'dataset.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(records)


def split(args):
    rows = json.loads((args.out / 'measured.json').read_text())
    groups = {}
    for row in rows:
        if row['status'] == 'ok':
            groups.setdefault(row['pattern_family'], set()).add(row['template_id'])
    assignment = {}
    rng = random.Random(args.seed)
    for family, templates in sorted(groups.items()):
        templates = sorted(templates)
        if len(templates) < 3:
            raise ValueError(f'{family} needs at least three measured templates')
        rng.shuffle(templates)
        held = max(1, round(len(templates) * .15))
        for index, template in enumerate(templates):
            assignment[template] = 'validation' if index < held else 'test' if index < held * 2 else 'train'
    if not assignment:
        raise ValueError('No successful measurements')
    payload = {'seed': args.seed, 'templates': assignment, 'queries': {r['query_id']: assignment[r['template_id']] for r in rows if r['status'] == 'ok'}}
    path = args.out / 'splits.json'
    if path.exists() and json.loads(path.read_text()) != payload:
        raise ValueError('Existing split differs. Use a new output directory for a new experiment.')
    write_json(path, payload)
    print({part: sum(v == part for v in payload['queries'].values()) for part in ['train', 'validation', 'test']})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['discover', 'generate', 'collect', 'split'])
    parser.add_argument('--out', type=Path, default=Path('phase2_output'))
    parser.add_argument('--schema', default='schema_report.json')
    parser.add_argument('--domains', default='phase2_output/movie_domains.json')
    parser.add_argument('--size', type=int, default=30000)
    parser.add_argument('--limit', type=int, default=300)
    parser.add_argument('--timeout', type=float, default=60)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--retry-failed', action='store_true')
    for name in ['uri', 'user', 'password', 'database']:
        parser.add_argument('--' + name)
    args = parser.parse_args()
    if args.size <= 0 or args.limit <= 0 or args.timeout <= 0:
        parser.error('Size, limit, and timeout must be positive')
    args.out.mkdir(parents=True, exist_ok=True)
    globals()[args.command](args)


if __name__ == '__main__':
    main()
