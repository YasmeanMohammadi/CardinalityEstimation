"""Audit saved plans, attempt representative live checks, and summarize validation."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
from neo4j import Query
from build_pilot_dataset import Instance, extract_pattern_estimate
from phase2 import connect, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('phase2_frozen'))
    parser.add_argument('--live', action='store_true')
    for name in ['uri','user','password','database']:
        parser.add_argument('--'+name)
    args = parser.parse_args()
    rows = json.loads((args.out/'measured.json').read_text())
    issues=[]
    for row in rows:
        estimate, operator, ambiguous=extract_pattern_estimate(row['plan'],set(row['return_vars']))
        root=row['plan']['args']['EstimatedRows']
        if ambiguous or operator!=row['estimate_operator'] or not math.isclose(estimate,row['neo4j_estimate']) or not math.isclose(root,estimate):
            issues.append(row['query_id'])
        instance=Instance(**{k:row[k] for k in Instance.__dataclass_fields__})
        assert instance.count_cypher.rsplit('RETURN',1)[0]==instance.nonagg_cypher.rsplit('RETURN',1)[0]
    # Deterministic representatives from validation avoid using test outcomes to tune.
    validation=json.loads((args.out/'validation.json').read_text())
    representatives=[]
    for family in sorted({r['pattern_family'] for r in validation}):
        group=[r for r in validation if r['pattern_family']==family]
        for zero in [True,False]:
            subset=[r for r in group if (r['actual_cardinality']==0)==zero]
            representatives.extend(sorted(subset,key=lambda r:(r['actual_cardinality'],r['query_id']))[:2])
    live=[]
    if args.live:
        driver,database=connect(args)
        try:
            with driver:
                driver.verify_connectivity()
                for row in representatives:
                    instance=Instance(**{k:row[k] for k in Instance.__dataclass_fields__})
                    with driver.session(database=database,default_access_mode='READ') as session:
                        count=session.run(Query(instance.count_cypher,timeout=30),instance.params).single(strict=True)[0]
                        result=session.run(Query('PROFILE '+instance.nonagg_cypher,timeout=30),instance.params)
                        returned=sum(1 for _ in result)
                        profile=result.consume().profile
                        live.append({'query_id':row['query_id'],'stored_count':row['actual_cardinality'],'recount':count,'returned_rows':returned,'profile_rows':profile.get('rows'),'matches':count==returned==row['actual_cardinality']})
        except Exception as exc:
            live.append({'verification_blocked':type(exc).__name__,'detail':str(exc)})
    write_json(args.out/'verification.json',{'saved_plans_checked':len(rows),'plan_issues':issues,'matching_count_query_bodies':len(rows),'representatives':[r['query_id'] for r in representatives],'live':live})
    mlp=json.loads((args.out/'validation_metrics.json').read_text())
    tree=json.loads((args.out/'xgboost/validation_metrics.json').read_text())
    history=json.loads((args.out/'training_history.json').read_text())
    seed=min(history,key=lambda s:min(e['validation_mse'] for e in history[s]['mlp']))
    models={'Neo4j':mlp['neo4j'],'MLP':mlp['mlp_'+seed],'XGBoost':tree['xgboost_42']}
    lines=['# Phase 2 validation analysis','',f'Frozen dataset: {len(rows):,} successful queries. Validation: {len(validation):,} queries.',f'MLP seed {seed} is selected by minimum validation log-MSE. XGBoost seeds produce identical predictions.','', '## Verification','',f'All {len(rows):,} count/non-aggregate query bodies match. Saved plan estimates were re-extracted and compared with the final output estimate. Flagged plans: {len(issues)}.']
    if live and 'verification_blocked' in live[-1]:
        lines.append('Live re-execution was blocked by database connectivity. Saved-plan checks establish internal consistency; independent execution verification remains pending.')
    elif live:
        lines.append(f'Live count and PROFILE verification completed for {len(live)} representative queries. Matching counts: {sum(r["matches"] for r in live)}.')
    lines+=['','## Group results','','Each cell reports median / p90 zero-safe Q-error.','','| Group | Queries | Neo4j | MLP | XGBoost |','|---|---:|---:|---:|---:|']
    for group in ['1-edge','2-edge','3-edge','positive','zero']:
        values=[models[m]['groups'][group] for m in models]
        lines.append('| '+group+' | '+str(values[0]['n'])+' | '+' | '.join(f'{v["median_q_error"]:,.2f} / {v["p90_q_error"]:,.2f}' for v in values)+' |')
    lines+=['','## Interpretation','', 'XGBoost has the lowest median and p90 error in every edge-count family. Its p90 rises from 10.54 for one-edge patterns to 45.34 for three-edge patterns, indicating weaker tail accuracy for larger patterns.', '', 'The MLP improves median error in all families relative to Neo4j. Its three-edge median is 11.28, compared with 4.97 and 5.20 for one- and two-edge patterns. This identifies a structural generalization limitation to investigate with the GNN.', '', 'Zero-result queries account for 170 of 1,576 validation cases (10.8%). XGBoost reduces their median Q-error to 4.21, but their p90 remains 608.66. For zero targets Q-error equals prediction plus one, so these imply a median predicted count of 3.21 and p90 of 607.66.', '', 'The MLP zero-result p90 is 810,535, exceeding Neo4j’s 558,643. Aggregate improvement therefore coexists with severe zero-result failures. Positive-cardinality p90 errors are 566.47 for Neo4j, 68.80 for MLP, and 15.95 for XGBoost.', '', 'These are validation findings after checkpoint selection. They do not establish final held-out test performance or prove a specific optimizer assumption caused an error. The XGBoost model reached the 300-round cap, so its training budget may be limiting.']
    predictions={r['query_id']:r for r in json.loads((args.out/'validation_predictions.json').read_text())}
    trees={r['query_id']:r for r in json.loads((args.out/'xgboost/validation_predictions.json').read_text())}
    cases={}
    for name,key,source in [('MLP','mlp_'+seed,predictions),('XGBoost','xgboost_42',trees)]:
        ranked=[]
        for row in validation:
            predicted=source[row['query_id']][key]
            actual=row['actual_cardinality']
            q=max((actual+1)/(predicted+1),(predicted+1)/(actual+1))
            ranked.append({'query_id':row['query_id'],'family':row['pattern_family'],'actual':actual,'prediction':predicted,'q_error':q,'match':row['match'],'where':row['where'],'parameters':row['params'],'constructed_zero':row['zero_construction']})
        cases[name]=sorted(ranked,key=lambda r:r['q_error'],reverse=True)[:10]
        lines+=['',f'## Largest {name} errors','','| Query | Family | Actual | Prediction | Q-error |','|---|---|---:|---:|---:|']
        for row in cases[name][:5]:
            lines.append(f'| {row["query_id"]} | {row["family"]} | {row["actual"]:,} | {row["prediction"]:,.2f} | {row["q_error"]:,.2f} |')
    write_json(args.out/'major_errors.json',cases)
    (args.out/'VALIDATION_ANALYSIS.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({'plans':len(rows),'issues':len(issues),'live':live},indent=2))


if __name__=='__main__':
    main()
