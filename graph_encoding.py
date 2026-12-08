"""Train-fitted query graph encoder using exactly the Phase 2 feature source."""
import re
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.preprocessing import StandardScaler
from train_phase2 import features


def graph_records(row):
    f = features(row)
    nodes = [{} for _ in range(f['node_count'])]
    edges = [{} for _ in range(f['edge_count'])]
    endpoints = [(int(f[f'edge_{i}_source']), int(f[f'edge_{i}_target']))
                 for i in range(len(edges))]
    for key, value in f.items():
        match = re.fullmatch(r'node_(\d+)_label=(.*)', key)
        if match:
            nodes[int(match[1])]['label=' + match[2]] = value
        match = re.fullmatch(r'edge_(\d+)_type=(.*)', key)
        if match:
            edges[int(match[1])]['type=' + match[2]] = value
        match = re.fullmatch(r'predicate_(\d+)_location=(node|edge)_(\d+)', key)
        if match:
            prefix = 'predicate_' + match[1] + '_'
            entity = (nodes if match[2] == 'node' else edges)[int(match[3])]
            for k, v in f.items():
                if k.startswith(prefix) and '_location=' not in k:
                    entity[k] = v
    # Directed message edges preserve Cypher orientation; inequality edges carry
    # the node-distinctness constraints already present in the MLP input.
    directed, pairs = [], []
    for edge, (source, target) in zip(edges, endpoints):
        directed.extend([edge | {'direction=forward': 1}, edge | {'direction=reverse': 1}])
        pairs.extend([(source, target), (target, source)])
    for key in f:
        match = re.fullmatch(r'distinct_nodes_(\d+)_(\d+)', key)
        if match:
            a, b = int(match[1]), int(match[2])
            pairs.extend([(a, b), (b, a)])
            directed.extend([{'constraint=distinct': 1}, {'constraint=distinct': 1}])
    return nodes, directed, pairs, {'node_count': len(nodes), 'edge_count': len(edges)}


class GraphEncoder:
    def fit(self, rows, statistics):
        self.statistics = statistics
        records = [graph_records(row) for row in rows]
        self.vectorizers, self.scalers = [], []
        for index in range(3):
            values = ([item for record in records for item in record[index]] if index < 2
                      else [record[3] | statistics for record in records])
            vectorizer = DictVectorizer(sparse=False)
            matrix = vectorizer.fit_transform(values)
            self.vectorizers.append(vectorizer)
            self.scalers.append(StandardScaler().fit(matrix))
        self.dimensions = [len(v.get_feature_names_out()) for v in self.vectorizers]
        return self

    def transform(self, rows):
        output = []
        for row in rows:
            nodes, edges, pairs, global_features = graph_records(row)
            arrays = []
            for i, values in enumerate([nodes, edges, [global_features | self.statistics]]):
                arrays.append(self.scalers[i].transform(self.vectorizers[i].transform(values)).astype(np.float32))
            output.append((arrays[0], arrays[1], np.array(pairs, dtype=np.int64).T, arrays[2][0]))
        return output
