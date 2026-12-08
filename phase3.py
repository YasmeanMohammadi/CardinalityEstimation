"""Phase 3: train on train/validation, seal selection, then evaluate reserved test."""
import argparse
import copy
import hashlib
import json
import pickle
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits
from phase2 import write_json
from train_phase2 import features, metrics
from graph_encoding import GraphEncoder, graph_records


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_pickle(path):
    with Path(path).open('rb') as stream:
        return pickle.load(stream)


def save_pickle(path, value):
    with Path(path).open('wb') as stream:
        pickle.dump(value, stream)


def audit(root):
    manifest = read(root / 'freeze_manifest.json')
    for name, expected in manifest['sha256'].items():
        if digest(root / name) != expected:
            raise ValueError(f'Frozen file changed: {name}')
    partitions = {name: read(root / (name + '.json')) for name in ['train', 'validation', 'test']}
    source = {r['query_id']: r for r in read(root / 'measured.json')}
    assignment = read(root / 'splits.json')['queries']
    seen_ids, seen_templates = set(), set()
    for name, rows in partitions.items():
        ids = {r['query_id'] for r in rows}
        templates = {r['template_id'] for r in rows}
        assert len(rows) == manifest['partitions'][name]['queries']
        assert len(ids) == len(rows) and not seen_ids & ids
        assert not seen_templates & templates
        for row in rows:
            assert source[row['query_id']] == row
            assert assignment[row['query_id']] == name and row['status'] == 'ok'
        seen_ids |= ids
        seen_templates |= templates
    assert len(seen_ids) == manifest['successful']
    return manifest


def inverse(values):
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite model predictions')
    return np.expm1(np.clip(np.asarray(values, dtype=np.float64), 0, 700))


def train_gnn(root, out, epochs=300, patience=30):
    import torch
    from gnn_model import QueryGNN, batch_graphs
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    if (out / 'selection.json').exists():
        raise ValueError('Selection is already sealed; use a new output directory for a new experiment')
    directory = out / 'gnn'
    directory.mkdir(parents=True, exist_ok=True)
    training, validation = read(root / 'train.json'), read(root / 'validation.json')
    statistics = load_pickle(root / 'models/preprocessing.pkl')['statistics']
    encoder = GraphEncoder().fit(training, statistics)
    save_pickle(directory / 'encoder.pkl', encoder)
    train_graphs, val_graphs = encoder.transform(training), encoder.transform(validation)
    val_batch = batch_graphs(val_graphs)
    y = torch.tensor(np.log1p([r['actual_cardinality'] for r in training]), dtype=torch.float32)
    val_y = torch.tensor(np.log1p([r['actual_cardinality'] for r in validation]), dtype=torch.float32)
    histories, scores = {}, {}
    for seed in [42, 43, 44]:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = QueryGNN(encoder.dimensions)
        optimizer = torch.optim.Adam(model.parameters(), lr=.001)
        best, stale, history, state = float('inf'), 0, [], None
        for epoch in range(epochs):
            model.train()
            order = rng.permutation(len(training))
            total = 0.
            for start in range(0, len(order), 128):
                indices = order[start:start+128]
                batch = batch_graphs([train_graphs[i] for i in indices])
                optimizer.zero_grad()
                loss = torch.mean((model(batch) - y[indices]) ** 2)
                if not torch.isfinite(loss):
                    raise ValueError('Nonfinite GNN training loss')
                loss.backward()
                optimizer.step()
                total += loss.item() * len(indices)
            model.eval()
            with torch.inference_mode():
                val_loss = torch.mean((model(val_batch) - val_y) ** 2).item()
            history.append({'epoch': epoch+1, 'training_mse': total/len(training), 'validation_mse': val_loss})
            if val_loss < best:
                best, stale, state, best_epoch = val_loss, 0, copy.deepcopy(model.state_dict()), epoch+1
            else:
                stale += 1
            if epoch % 10 == 0:
                print(f'GNN seed={seed} epoch={epoch+1} validation MSE={val_loss:.5f}', flush=True)
            if stale >= patience:
                break
        if state is None:
            raise ValueError('No finite GNN checkpoint')
        torch.save({'state': state, 'dimensions': encoder.dimensions, 'hidden': 64, 'layers': 2}, directory / f'gnn_{seed}.pt')
        model.load_state_dict(state)
        with torch.inference_mode():
            predictions = inverse(model(val_batch).numpy())
        scores[str(seed)] = {'validation_log_mse': best, 'best_epoch': best_epoch, 'epochs_run': len(history),
                             **metrics(np.array([r['actual_cardinality'] for r in validation], dtype=float), predictions)}
        histories[str(seed)] = history
        write_json(directory / 'history.json', histories)
        write_json(directory / 'validation_scores.json', scores)
        print(f'GNN seed={seed} finished: {scores[str(seed)]}', flush=True)
    write_json(directory / 'config.json', {'seeds': [42,43,44], 'epochs': epochs, 'patience': patience,
               'hidden': 64, 'layers': 2, 'batch_size':128, 'learning_rate':.001, 'loss':'log1p MSE',
               'pooling':'sum', 'device':'cpu', 'torch_version':torch.__version__})
    import matplotlib.pyplot as plt
    for seed, history in histories.items():
        plt.plot([v['validation_mse'] for v in history], label=f'Validation {seed}')
        plt.plot([v['training_mse'] for v in history], '--', label=f'Train {seed}')
    plt.xlabel('Epoch'); plt.ylabel('Log-cardinality MSE'); plt.legend(); plt.tight_layout()
    plt.savefig(directory / 'learning_curves.png'); plt.close()


def tabular_inputs(rows, preprocessing):
    return preprocessing['scaler'].transform(preprocessing['vectorizer'].transform(
        [features(r) | preprocessing['statistics'] for r in rows]))


def seal_selection(root, out):
    path = out / 'selection.json'
    if path.exists():
        return read(path)
    rows = read(root / 'validation.json')
    target = np.log1p([r['actual_cardinality'] for r in rows])
    candidates = {'mlp': [], 'xgboost': [], 'gnn': []}
    for family, directories in [('mlp', [root]), ('xgboost', [root/'xgboost', out/'xgboost_extended'])]:
        for directory in directories:
            pre_path = directory / 'models/preprocessing.pkl'
            pre = load_pickle(pre_path)
            matrix = tabular_inputs(rows, pre)
            for seed in [42,43,44]:
                model_path = directory / f'models/{family}_{seed}.pkl'
                model = load_pickle(model_path)
                prediction = model.predict(matrix)
                score = float(np.mean((prediction-target)**2))
                if not np.isfinite(score):
                    raise ValueError('Invalid validation score')
                item = {'seed': seed, 'validation_log_mse': score, 'model': str(model_path), 'preprocessing': str(pre_path)}
                if family == 'xgboost':
                    item['best_round'] = model.best_iteration + 1
                    item['rounds_run'] = len(model.evals_result()['validation_1']['rmse'])
                candidates[family].append(item)
    for seed, score in read(out / 'gnn/validation_scores.json').items():
        candidates['gnn'].append(score | {'seed': int(seed), 'model': str(out/f'gnn/gnn_{seed}.pt'),
                                          'preprocessing': str(out/'gnn/encoder.pkl')})
    assert len(candidates['gnn']) == 3
    selected = {family: min(items, key=lambda x: x['validation_log_mse']) for family, items in candidates.items()}
    hashes = {item[k]: digest(item[k]) for items in candidates.values() for item in items for k in ['model', 'preprocessing']}
    selection = {'criterion':'Minimum validation log-cardinality MSE; test unused for selection',
                 'candidates':candidates, 'selected':selected, 'artifact_sha256':hashes,
                 'frozen_sha256':read(root/'freeze_manifest.json')['sha256']}
    write_json(path, selection)
    return selection


def predictor(family, item):
    preprocessing = load_pickle(item['preprocessing'])
    if family == 'gnn':
        import torch
        from gnn_model import QueryGNN, batch_graphs
        checkpoint = torch.load(item['model'], map_location='cpu', weights_only=True)
        model = QueryGNN(checkpoint['dimensions'], checkpoint['hidden'], checkpoint['layers'])
        model.load_state_dict(checkpoint['state']); model.eval()
        def encode(rows):
            return batch_graphs(preprocessing.transform(rows))
        def predict(encoded):
            with torch.inference_mode():
                return inverse(model(encoded).numpy())
    else:
        model = load_pickle(item['model'])
        def encode(rows):
            return tabular_inputs(rows, preprocessing)
        def predict(encoded):
            return inverse(model.predict(encoded))
    return encode, predict


def evaluate_worker(root, out, family):
    # Isolate native ML runtimes: PyTorch and XGBoost need not share a process.
    if family == 'gnn':
        import torch
        torch.set_num_threads(2)
    rows = read(root/'test.json')
    item = read(out/'selection.json')['selected'][family]
    predictions, latency = {}, {'models': {}}
    indices = np.random.default_rng(42).integers(0, len(rows), 300)
    with threadpool_limits(limits=2):
        encode, predict = predictor(family, item)
        predictions[family] = predict(encode(rows))
        for index in indices[:20]:
            predict(encode([rows[index]]))
        times, total = [], []
        for index in indices:
            encoded = encode([rows[index]])
            start = time.perf_counter_ns(); predict(encoded)
            times.append((time.perf_counter_ns()-start)/1000)
            start = time.perf_counter_ns(); predict(encode([rows[index]]))
            total.append((time.perf_counter_ns()-start)/1000)
        latency['models'][family] = {'prediction_median_us':float(np.median(times)), 'prediction_p90_us':float(np.percentile(times,90)),
                             'end_to_end_median_us':float(np.median(total)), 'end_to_end_p90_us':float(np.percentile(total,90))}
    write_json(out/f'{family}_test_worker.json', {
        'query_ids': [r['query_id'] for r in rows],
        'predictions': predictions[family].tolist(),
        'latency': latency['models'][family]})


def evaluate(root, out):
    selection = read(out/'selection.json')
    for path, expected in selection['artifact_sha256'].items():
        assert digest(path) == expected, f'Selected artifact changed: {path}'
    assert selection['frozen_sha256'] == read(root/'freeze_manifest.json')['sha256']
    if (out/'test_metrics.json').exists():
        raise ValueError('Final test evaluation already exists; do not overwrite it')
    rows = read(root/'test.json')
    actual = np.array([r['actual_cardinality'] for r in rows], dtype=float)
    predictions = {'neo4j': np.array([r['neo4j_estimate'] for r in rows])}
    latency = {'platform':platform.platform(), 'cpu_threads':2,
               'method':'300 warmed single-query CPU calls; prediction includes inverse transform; end-to-end adds encoding; excludes loading and database access',
               'neo4j':{'status':'not measured', 'reason':'Saved plans do not contain optimizer inference timings; remote EXPLAIN round trips are not comparable to local model inference.'}, 'models':{}}
    for family in selection['selected']:
        subprocess.run([sys.executable, '-X', 'faulthandler', str(Path(__file__).resolve()),
                        'worker', '--data', str(root), '--out', str(out), '--family', family], check=True)
        result = read(out/f'{family}_test_worker.json')
        assert result['query_ids'] == [r['query_id'] for r in rows]
        predictions[family] = np.array(result['predictions'])
        latency['models'][family] = result['latency']
    masks = {'zero':actual == 0, 'positive':actual > 0}
    for low, high, label in [(1,100,'cardinality_1_99'), (100,10000,'cardinality_100_9999'),
                              (10000,1000000,'cardinality_10k_999999'), (1000000,float('inf'),'cardinality_1m_plus')]:
        masks[label] = (actual >= low) & (actual < high)
    for family in sorted({r['pattern_family'] for r in rows}):
        masks[family] = np.array([r['pattern_family'] == family for r in rows])
    # Derive structure from relationship endpoints, excluding constraint edges.
    shapes = []
    for row in rows:
        f = features(row)
        degrees = np.zeros(f['node_count'], dtype=int)
        for i in range(f['edge_count']):
            degrees[int(f[f'edge_{i}_source'])] += 1
            degrees[int(f[f'edge_{i}_target'])] += 1
        shapes.append('star' if degrees.max() >= 3 else 'chain')
    for shape in ['star', 'chain']:
        masks[shape] = np.array([s == shape for s in shapes])
    report = {name:{'overall':metrics(actual,pred), 'groups':{g:metrics(actual[m],pred[m]) for g,m in masks.items() if m.any()}}
              for name,pred in predictions.items()}
    write_json(out/'test_metrics.json', report)
    write_json(out/'test_latency.json', latency)
    write_json(out/'test_predictions.json', [{'query_id':r['query_id'], 'template_id':r['template_id'], 'pattern_family':r['pattern_family'],
                                             'actual_cardinality':float(actual[i]), **{k:float(v[i]) for k,v in predictions.items()}} for i,r in enumerate(rows)])
    errors = {}
    for name,pred in predictions.items():
        q = np.maximum((actual+1)/(pred+1), (pred+1)/(actual+1))
        errors[name] = [{'query_id':rows[i]['query_id'], 'template_id':rows[i]['template_id'],
                         'actual':float(actual[i]), 'predicted':float(pred[i]), 'q_error':float(q[i])}
                        for i in np.argsort(q)[-10:][::-1]]
    write_json(out/'major_test_errors.json',errors)
    lines = ['# Phase 3 final test results', '', f'{len(rows)} reserved queries. Model selection used validation log-MSE only.', '',
             '| Model | Median Q-error | p90 Q-error |', '|---|---:|---:|']
    for name,result in report.items():
        m = result['overall']; lines.append(f"| {name} | {m['median_q_error']:.3f} | {m['p90_q_error']:.3f} |")
    lines += ['', 'Q-error uses +1 smoothing. See test_metrics.json for family and zero-result breakdowns.', '',
              'Latency: warmed local CPU measurements for learned models only. Neo4j optimizer latency was not measured.',
              'This evaluates held-out templates on one graph; it does not establish generalization to unseen databases.']
    (out/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['audit','train','select','evaluate','all','worker'])
    parser.add_argument('--family', choices=['mlp','xgboost','gnn'])
    parser.add_argument('--data', type=Path, default=Path('phase2_frozen'))
    parser.add_argument('--out', type=Path, default=Path('phase3_output'))
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--patience', type=int, default=30)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == 'worker':
        if args.family is None:
            parser.error('Worker requires --family')
        evaluate_worker(args.data,args.out,args.family)
        return
    audit(args.data)
    if args.stage in ['train','all']:
        train_gnn(args.data,args.out,args.epochs,args.patience)
    if args.stage in ['select','all']:
        seal_selection(args.data,args.out)
    if args.stage in ['evaluate','all']:
        evaluate(args.data,args.out)
    print(f'Completed {args.stage}', flush=True)


if __name__ == '__main__':
    main()
