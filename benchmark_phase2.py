"""Measure warmed local CPU inference on frozen validation examples."""
import json
import pickle
import platform
import time
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from train_phase2 import features
from phase2 import write_json


def main():
    root = Path('phase2_frozen')
    rows = json.loads((root / 'validation.json').read_text())
    rng = np.random.default_rng(42)
    indices = rng.integers(0, len(rows), size=300)
    output = {'method': 'Warmed CPU, 300 single-query measurements per seed; end-to-end includes feature construction, vectorization, scaling, prediction and inverse log transform. Batch throughput uses 30 full-validation batches. Model loading excluded.', 'platform': platform.platform(), 'cpu_threads': 2, 'results': {}}
    with threadpool_limits(limits=2):
        for family, directory in [('mlp', root), ('xgboost', root / 'xgboost')]:
            with (directory / 'models/preprocessing.pkl').open('rb') as stream:
                preprocessing = pickle.load(stream)
            def encode(selected):
                vectors = [features(row) | preprocessing['statistics'] for row in selected]
                return preprocessing['scaler'].transform(preprocessing['vectorizer'].transform(vectors))
            matrix = encode(rows)
            for seed in [42, 43, 44]:
                with (directory / f'models/{family}_{seed}.pkl').open('rb') as stream:
                    model = pickle.load(stream)
                for index in indices[:20]:
                    model.predict(matrix[index:index+1])
                prediction_times, total_times = [], []
                for index in indices:
                    start = time.perf_counter_ns()
                    prediction = np.expm1(np.clip(model.predict(matrix[index:index+1]), 0, 700))
                    prediction_times.append((time.perf_counter_ns()-start)/1000)
                    start = time.perf_counter_ns()
                    prediction = np.expm1(np.clip(model.predict(encode([rows[index]])), 0, 700))
                    total_times.append((time.perf_counter_ns()-start)/1000)
                batch_times = []
                for _ in range(30):
                    start = time.perf_counter_ns()
                    model.predict(matrix)
                    batch_times.append((time.perf_counter_ns()-start)/1000/len(rows))
                output['results'][f'{family}_{seed}'] = {
                    'prediction_median_us': float(np.median(prediction_times)),
                    'prediction_p90_us': float(np.percentile(prediction_times,90)),
                    'end_to_end_median_us': float(np.median(total_times)),
                    'end_to_end_p90_us': float(np.percentile(total_times,90)),
                    'batch_amortized_median_us_per_query': float(np.median(batch_times))}
    write_json(root / 'latency_results.json', output)
    print(json.dumps(output, indent=2))


if __name__ == '__main__':
    main()
