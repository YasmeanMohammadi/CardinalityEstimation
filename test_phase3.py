"""Semantic checks for graph encoding and GNN batching/invariance."""
import unittest
import numpy as np
import torch
from graph_encoding import GraphEncoder, graph_records
from gnn_model import QueryGNN, batch_graphs


class GraphTests(unittest.TestCase):
    def setUp(self):
        self.row = {'match':'MATCH (a:User)-[r:RATED]->(m:Movie)<-[s:RATED]-(b:User) WHERE a <> b',
                    'where':'AND r.rating >= $v AND m.year <= $year', 'params':{'v':4.0,'year':2000}}

    def test_predicate_binding_and_constraints(self):
        nodes, edges, pairs, _ = graph_records(self.row)
        self.assertEqual(nodes[1]['predicate_1_value'], 2000)
        self.assertEqual(edges[0]['predicate_0_value'], 4)
        self.assertEqual(edges[1]['predicate_0_value'], 4)
        self.assertNotIn('predicate_0_value', edges[2])
        self.assertEqual(pairs, [(0,1),(1,0),(2,1),(1,2),(0,2),(2,0)])
        self.assertEqual(edges[-1], {'constraint=distinct':1})

    def test_batching_and_node_permutation(self):
        encoder = GraphEncoder().fit([self.row], {})
        graph = encoder.transform([self.row])[0]
        torch.manual_seed(42)
        model = QueryGNN(encoder.dimensions).eval()
        node, edge, index, glob = graph
        permutation = np.array([2,0,1])
        inverse = np.argsort(permutation)
        permuted = (node[permutation], edge, inverse[index], glob)
        with torch.inference_mode():
            one = model(batch_graphs([graph]))
            many = model(batch_graphs([graph,permuted]))
        torch.testing.assert_close(many, one.expand(2), atol=1e-6, rtol=1e-6)


if __name__ == '__main__':
    unittest.main()
