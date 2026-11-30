"""Train MLP and XGBoost on fixed template partitions; evaluate validation only."""
import argparse
import copy
import json
import pickle
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from phase2 import write_json


def features(row):
    """Encode generated Cypher positions, typed edges, predicates and adjacency."""
    nodes = re.findall(r'\((\w+)(?::(\w+))?\)', row['match'])
    variables = list(dict.fromkeys(variable for variable, _ in nodes))
    positions = {variable: i for i, variable in enumerate(variables)}
    result = {'node_count': len(variables)}
    for variable, label in nodes:
        if label:
            result[f'node_{positions[variable]}_label={label}'] = 1
    edge_pattern = r'\((\w+)(?::\w+)?\)(<-|-)\[(\w*):(\w+)\](->|-)\((\w+)(?::\w+)?\)'
    # Lookahead permits adjacent relationships to share a matched endpoint.
    edges = re.findall('(?=' + edge_pattern + ')', row['match'])
    result['edge_count'] = len(edges)
    edge_positions = {}
    for i, (left, arrow, variable, kind, _, right) in enumerate(edges):
        source, target = (right, left) if arrow == '<-' else (left, right)
        result.update({f'edge_{i}_source': positions[source], f'edge_{i}_target': positions[target], f'edge_{i}_type={kind}': 1, f'adjacency_{positions[source]}_{positions[target]}': 1, f'edge_{i}_present': 1})
        if variable:
            edge_positions[variable] = i
    predicates = re.findall(r'(\w+)\.`?(\w+)`?\s*(>=|<=|=|>|<)\s*\$(\w+)', row['where'])
    for i, (variable, prop, operator, parameter) in enumerate(predicates):
        entity = f'node_{positions[variable]}' if variable in positions else f'edge_{edge_positions[variable]}'
        result[f'predicate_{i}_location={entity}'] = 1
        result[f'predicate_{i}_property={prop}'] = 1
        result[f'predicate_{i}_operator={operator}'] = 1
        result[f'predicate_{i}_value'] = float(row['params'][parameter])
        result[f'predicate_{i}_present'] = 1
    for left, right in re.findall(r'(\w+)\s*<>\s*(\w+)', row['match']):
        result[f'distinct_nodes_{positions[left]}_{positions[right]}'] = 1
    return result


def metrics(actual, predicted):
    q = np.maximum((actual + 1) / (predicted + 1), (predicted + 1) / (actual + 1))
    return {'n': len(q), 'median_q_error': float(np.median(q)), 'p90_q_error': float(np.percentile(q, 90)), 'max_q_error': float(q.max())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('phase2_output'))
    parser.add_argument('--no-adjacency', action='store_true')
    parser.add_argument('--results', type=Path, help='Separate directory for training artifacts')
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    parser.add_argument('--model', choices=['mlp', 'xgboost', 'both'], default='both')
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--patience', type=int, default=20)
    args = parser.parse_args()
    if args.epochs < 1 or args.patience < 1:
        parser.error('Epochs and patience must be positive')
    rows = json.loads((args.out / 'measured.json').read_text())
    splits = json.loads((args.out / 'splits.json').read_text())['queries']
    training = [r for r in rows if splits.get(r['query_id']) == 'train' and r['status'] == 'ok']
    validation = [r for r in rows if splits.get(r['query_id']) == 'validation' and r['status'] == 'ok']
    if not training or not validation:
        raise ValueError('Training and validation rows are required')
    schema = json.loads((args.out / 'generation.json').read_text())['schema']
    statistics = {}
    for block in ['label_frequencies', 'relationship_frequencies', 'degree_summaries']:
        def flatten(prefix, value):
            if isinstance(value, dict):
                for key, child in value.items():
                    flatten(prefix + '_' + key, child)
            elif isinstance(value, (float, int)):
                statistics[prefix] = float(value)
        flatten(block, schema.get(block, {}))
    def encode(row):
        values = features(row) | statistics
        if args.no_adjacency:
            values = {key: value for key, value in values.items() if not key.startswith('adjacency_')}
        return values

    vectorizer = DictVectorizer(sparse=False)
    x_train = vectorizer.fit_transform([encode(r) for r in training])
    x_val = vectorizer.transform([encode(r) for r in validation])
    scaler = StandardScaler().fit(x_train)
    x_train = scaler.transform(x_train)
    x_val = scaler.transform(x_val)
    y_train = np.log1p([r['actual_cardinality'] for r in training])
    actual = np.array([r['actual_cardinality'] for r in validation], dtype=float)
    y_val = np.log1p(actual)
    results = args.results or args.out
    results.mkdir(parents=True, exist_ok=True)
    models = results / 'models'
    models.mkdir(exist_ok=True)
    with (models / 'preprocessing.pkl').open('wb') as stream:
        pickle.dump({'vectorizer': vectorizer, 'scaler': scaler, 'statistics': statistics}, stream)
    write_json(models / 'features.json', vectorizer.get_feature_names_out().tolist())
    predictions = {'neo4j': np.array([r['neo4j_estimate'] for r in validation])}
    histories = {}
    for seed in args.seeds:
        fitted = []
        history = []
        if args.model in ['mlp', 'both']:
            mlp = MLPRegressor(hidden_layer_sizes=(64, 32), learning_rate_init=.001, batch_size=min(128, len(training)), random_state=seed)
            best_loss, best_model, stale = float('inf'), None, 0
            history = []
            for epoch in range(args.epochs):
                mlp.partial_fit(x_train, y_train)
                loss = float(np.mean((mlp.predict(x_val) - y_val) ** 2))
                history.append({'epoch': epoch + 1, 'training_mse': float(np.mean((mlp.predict(x_train) - y_train) ** 2)), 'validation_mse': loss})
                if loss < best_loss:
                    best_loss, best_model, stale = loss, copy.deepcopy(mlp), 0
                else:
                    stale += 1
                if epoch % 10 == 0:
                    print(f"Seed {seed}, epoch {epoch + 1}, validation MSE {loss:.4f}", flush=True)
                if stale >= args.patience:
                    break
            if best_model is None:
                raise ValueError('MLP training produced no finite validation loss')
            fitted = [('mlp', best_model)]
        tree_history = {}
        if args.model in ['xgboost', 'both']:
            from xgboost import XGBRegressor
            tree = XGBRegressor(n_estimators=args.epochs, max_depth=6, learning_rate=.05, objective='reg:squarederror', eval_metric='rmse', early_stopping_rounds=args.patience, random_state=seed, n_jobs=2)
            tree.fit(x_train, y_train, eval_set=[(x_train, y_train), (x_val, y_val)], verbose=False)
            fitted.append(('xgboost', tree))
            tree_history = tree.evals_result()
        for name, model in fitted:
            key = f'{name}_{seed}'
            log_predictions = model.predict(x_val)
            if not np.isfinite(log_predictions).all():
                raise ValueError(f'{key} produced nonfinite predictions')
            predictions[key] = np.expm1(np.clip(log_predictions, 0, 700))
            with (models / f'{key}.pkl').open('wb') as stream:
                pickle.dump(model, stream)
        histories[str(seed)] = {'mlp': history, 'xgboost': tree_history}
        print(f'Seed {seed} finished', flush=True)
        plt.plot([h['validation_mse'] for h in history], label=f'Validation seed {seed}')
        plt.plot([h['training_mse'] for h in history], linestyle='--', label=f'Train seed {seed}')
        if tree_history:
            plt.plot(np.square(tree_history['validation_1']['rmse']), label=f'XGBoost validation seed {seed}')
            plt.plot(np.square(tree_history['validation_0']['rmse']), linestyle='--', label=f'XGBoost train seed {seed}')
    plt.xlabel('Epoch'); plt.ylabel('Log-cardinality MSE'); plt.legend(); plt.tight_layout()
    plt.savefig(results / 'learning_curves.png'); plt.close()
    report = {}
    for name, prediction in predictions.items():
        report[name] = {'overall': metrics(actual, prediction), 'groups': {}}
        masks = {'zero': actual == 0, 'positive': actual > 0}
        for family in sorted({r['pattern_family'] for r in validation}):
            masks[family] = np.array([r['pattern_family'] == family for r in validation])
        for group, mask in masks.items():
            if mask.any():
                report[name]['groups'][group] = metrics(actual[mask], prediction[mask])
    write_json(results / 'validation_metrics.json', report)
    write_json(results / 'training_history.json', histories)
    write_json(results / 'validation_predictions.json', [{'query_id': row['query_id'], 'actual_cardinality': row['actual_cardinality'], **{name: float(prediction[i]) for name, prediction in predictions.items()}} for i, row in enumerate(validation)])
    write_json(results / 'training_config.json', {'no_adjacency': args.no_adjacency, 'model': args.model, 'seeds': args.seeds, 'epochs': args.epochs, 'patience': args.patience, 'mlp_layers': [64, 32], 'split': 'validation', 'training_queries': len(training), 'validation_queries': len(validation)})
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
