"""Measure remote EXPLAIN round-trip latency separately from local inference."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
from neo4j import GraphDatabase, Query
from build_pilot_dataset import resolve_credentials
from phase2 import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('phase2_frozen'))
    parser.add_argument('--out', type=Path, default=Path('phase3_output'))
    parser.add_argument('--samples', type=int, default=30)
    args = parser.parse_args()
    if not (args.out/'test_metrics.json').exists():
        parser.error('Run sealed final evaluation first')
    result = {'method':'Remote EXPLAIN round-trip on 30 seeded test queries after 5 warmups. Includes network, planning/cache lookup and summary transfer; excludes connection setup. NOT isolated optimizer CPU latency.',
              'status':'not measured', 'samples':args.samples}
    try:
        uri, user, password, database = resolve_credentials(argparse.Namespace(uri=None,user=None,password=None,database=None))
        rows = json.loads((args.data/'test.json').read_text())
        indices = np.random.default_rng(42).integers(0,len(rows),args.samples)
        with GraphDatabase.driver(uri,auth=(user,password),connection_timeout=5,connection_acquisition_timeout=10) as driver:
            driver.verify_connectivity()
            with driver.session(database=database) as session:
                def explain(index):
                    row = rows[index]
                    cypher = row['match'] + ' ' + row['where'] + ' RETURN ' + ', '.join(row['return_vars'])
                    session.run(Query('EXPLAIN '+cypher,timeout=10),row['params']).consume()
                for index in indices[:5]:
                    explain(index)
                durations = []
                for index in indices:
                    start = time.perf_counter_ns(); explain(index)
                    durations.append((time.perf_counter_ns()-start)/1e6)
        result.update(status='measured', median_ms=float(np.median(durations)),p90_ms=float(np.percentile(durations,90)),durations_ms=durations)
    except (Exception, SystemExit) as error:
        # Do not serialize connection details or credentials from driver messages.
        result.update(error_type=type(error).__name__,reason='Database connection or EXPLAIN failed; rerun from a network-enabled terminal.')
    write_json(args.out/'neo4j_roundtrip_latency.json',result)
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()
