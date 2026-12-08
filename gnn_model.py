"""Small edge-aware GINE regressor, implemented directly with PyTorch."""
import torch
from torch import nn


def batch_graphs(graphs):
    nodes, edges, indices, membership, globals_ = [], [], [], [], []
    offset = 0
    for i, (node, edge, index, global_) in enumerate(graphs):
        nodes.append(torch.from_numpy(node))
        edges.append(torch.from_numpy(edge))
        indices.append(torch.from_numpy(index) + offset)
        membership.append(torch.full((len(node),), i, dtype=torch.long))
        globals_.append(torch.from_numpy(global_))
        offset += len(node)
    return (torch.cat(nodes), torch.cat(edges), torch.cat(indices, dim=1),
            torch.cat(membership), torch.stack(globals_))


class QueryGNN(nn.Module):
    def __init__(self, dimensions, hidden=64, layers=2):
        super().__init__()
        self.node = nn.Linear(dimensions[0], hidden)
        self.edge = nn.ModuleList(nn.Linear(dimensions[1], hidden) for _ in range(layers))
        self.update = nn.ModuleList(nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(),
                                                 nn.Linear(hidden, hidden)) for _ in range(layers))
        self.epsilon = nn.Parameter(torch.zeros(layers))
        self.readout = nn.Sequential(nn.Linear(hidden + dimensions[2], 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, batch):
        node, edge, index, membership, global_ = batch
        h = self.node(node)
        source, target = index
        for i, update in enumerate(self.update):
            message = torch.relu(h[source] + self.edge[i](edge))
            aggregate = torch.zeros_like(h).index_add(0, target, message)
            h = torch.relu(update((1 + self.epsilon[i]) * h + aggregate))
        pooled = h.new_zeros((len(global_), h.shape[1])).index_add(0, membership, h)
        return self.readout(torch.cat([pooled, global_], dim=1)).squeeze(1)
