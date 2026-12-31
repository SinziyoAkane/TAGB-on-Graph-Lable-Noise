# -*- coding: utf-8 -*-
import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from torch_geometric.utils import from_scipy_sparse_matrix
import numpy as np
import scipy.sparse as sp
from torch_geometric.utils import add_self_loops
from collections import Counter, defaultdict
from gnn_noise.arguments import parse_args

args = parse_args()


def adjust_data(features, edge_index, labels=None, idx_train=None, idx_val=None, idx_test=None, device='cpu'):
    edge_index, edge_weight = from_scipy_sparse_matrix(edge_index)
    edge_index, edge_weight = edge_index.to(device), edge_weight.to(torch.float32).to(device)

    if sp.issparse(features):
        features = torch.FloatTensor(features.toarray())
    else:
        features = torch.FloatTensor(np.array(features))
    features = features.to(device)
    if labels is not None:
        labels = torch.LongTensor(labels).to(device)
    if idx_train is not None:
        idx_train = torch.LongTensor(idx_train).to(device)
    if idx_val is not None:
        idx_val = torch.LongTensor(idx_val).to(device)
    if idx_test is not None:
        idx_test = torch.LongTensor(idx_test).to(device)
    if labels is not None:
        return features, edge_index, edge_weight, labels, idx_train, idx_val, idx_test
    else:
        return features, edge_index, edge_weight


def reconstruct_graph(features, edge_index, edge_weight, center_list, threshold=0.3, device='cpu'):
    features = features.to(device)
    edge_index = edge_index.to(device)
    edge_weight = edge_weight.to(device)

    n, m = features.shape
    centers = torch.stack([torch.tensor(c, dtype=features.dtype, device=device) for c in center_list])
    c = centers.size(0)

    new_features = torch.cat([features, centers], dim=0)  # [n+c, m]

    norm_feat = F.normalize(features, dim=1)
    norm_cent = F.normalize(centers, dim=1)
    cos_sim = torch.matmul(norm_feat, norm_cent.T)  # [n, c]

    new_weights = 1 - cos_sim
    mask = (new_weights <= (1 - threshold))

    src_nodes, center_nodes = torch.nonzero(mask, as_tuple=True)
    edge_src = src_nodes
    edge_dst = center_nodes + n
    added_edges = torch.stack([edge_src, edge_dst], dim=0)
    added_weights = new_weights[mask]

    added_edges_sym = torch.cat([added_edges, added_edges.flip(0)], dim=1)
    added_weights_sym = torch.cat([added_weights, added_weights], dim=0)

    new_edge_index = torch.cat([edge_index, added_edges_sym], dim=1)
    new_edge_weight = torch.cat([edge_weight, added_weights_sym], dim=0)

    return new_features, new_edge_index, new_edge_weight


def reconstruct_large_graph(
        features,
        edge_index,
        edge_weight,
        center_list,
        radii_list,
        device="cpu"
):
    features = features.to(device)
    edge_index = edge_index.to(device)
    edge_weight = edge_weight.to(device)

    n, m = features.shape
    centers = torch.stack([torch.tensor(c, dtype=features.dtype, device=device) for c in center_list])
    radii = torch.tensor(radii_list, dtype=features.dtype, device=device)
    c = centers.size(0)

    new_features = torch.cat([features, centers], dim=0)  # [n+c, m]

    norm_feat = F.normalize(features, dim=1)
    norm_cent = F.normalize(centers, dim=1)
    cos_sim = torch.matmul(norm_feat, norm_cent.T)  # [n, c]

    dist = 1 - cos_sim  # [n, c]

    mask = dist <= radii

    src_nodes, center_nodes = torch.nonzero(mask, as_tuple=True)
    edge_src = src_nodes
    edge_dst = center_nodes + n
    added_edges = torch.stack([edge_src, edge_dst], dim=0)

    added_weights = torch.ones(edge_src.size(0), dtype=features.dtype, device=device)

    added_edges_sym = torch.cat([added_edges, added_edges.flip(0)], dim=1)
    added_weights_sym = torch.cat([added_weights, added_weights], dim=0)

    new_edge_index = torch.cat([edge_index, added_edges_sym], dim=1)
    new_edge_weight = torch.cat([edge_weight, added_weights_sym], dim=0)

    return new_features, new_edge_index, new_edge_weight


def compute_ppr_on_weighted_graph(
        features,
        edge_index,
        edge_weight,
        alpha=0.2,
        num_iters=25,
        device=None,
        mode="full",
        sources=None,
        clamp_deg_eps=1e-12,
):
    assert edge_index.dim() == 2 and edge_index.size(0) == 2
    if device is None:
        device = features.device if (features is not None) else torch.device("cpu")

    N = features.size(0)

    edge_index_self, weights_self = add_self_loops(edge_index, edge_attr=edge_weight, fill_value=1.0, num_nodes=N)
    row = edge_index[0].to(device)
    col = edge_index[1].to(device)
    weights = edge_weight.to(device).to(torch.float32)

    deg = torch.zeros(N, device=device, dtype=torch.float32)
    deg = deg.scatter_add_(0, row, weights)

    deg_safe = torch.clamp(deg, min=clamp_deg_eps)

    P_values = weights / deg_safe[row]  # shape [E]
    P = torch.sparse_coo_tensor(torch.stack([row, col], dim=0), P_values, (N, N), device=device)
    P = P.coalesce()

    if mode == "full":
        approx_cost_msg = (
            f"[WARNING] mode='full' will build/iterate dense matrices of size {N}x{N}.\n"
            "This requires O(N^2) memory and O(num_iters * cost(sparse mm dense)) time.\n"
            "If N is large (> ~3000) consider mode='sources-only' with specific sources or top-k."
        )
        if N > 3000:
            print(approx_cost_msg)

    if mode == "full":

        I = torch.eye(N, device=device, dtype=torch.float32)
        S = alpha * I.clone()
        current = alpha * I.clone()
        for it in range(1, num_iters):
            # current <- (1 - alpha) * P @ current
            # P @ current: sparse @ dense (N,N) -> dense (N,N)
            current = (1.0 - alpha) * torch.sparse.mm(P, current)
            S += current
        return S

    elif mode == "sources-only":

        if sources is None:
            raise ValueError("mode='sources-only'")
        if isinstance(sources, (list, tuple)):
            sources_tensor = torch.tensor(sources, dtype=torch.long, device=device)
        else:
            sources_tensor = sources.to(device).long()

        k = sources_tensor.numel()

        S_rows = torch.zeros((k, N), device=device, dtype=torch.float32)

        for idx, s in enumerate(sources_tensor):

            current_vec = torch.zeros(N, device=device, dtype=torch.float32)
            current_vec[s] = alpha  # alpha * e_s
            S_row = current_vec.clone()

            for it in range(1, num_iters):
                # next = (1 - alpha) * P @ current_vec
                # torch.sparse.mm expects 2D dense input (N,1) for sparse @ dense -> dense
                next_vec = (1.0 - alpha) * torch.sparse.mm(P, current_vec.unsqueeze(1)).squeeze(1)
                S_row = S_row + next_vec
                current_vec = next_vec

            S_rows[idx] = S_row

        return sources_tensor, S_rows

    else:
        raise ValueError("mode must be 'full' or 'sources-only'.")


# add/delete edge
def update_edges_by_similarity(S, features, edge_index, edge_weight, t_low, t_high):
    device = features.device
    N = features.size(0)

    existing_edges = set((int(u), int(v)) for u, v in edge_index.t().tolist())

    add_edges, del_edges = [], []

    for i in range(N):
        for j in range(N):
            if i == j:
                continue
            sim = S[i, j]
            if sim < t_low:
                if (i, j) in existing_edges:
                    del_edges.append((i, j))

            elif sim > t_high:
                if (i, j) not in existing_edges:
                    add_edges.append((i, j))

    if del_edges:
        del_set = set(del_edges)
        mask = [(int(u), int(v)) not in del_set for u, v in edge_index.t().tolist()]
        edge_index = edge_index[:, mask]
        edge_weight = edge_weight[mask]

    if add_edges:
        add_idx = torch.tensor(add_edges, device=device).t()
        edge_index = torch.cat([edge_index, add_idx], dim=1)
        edge_weight = torch.cat([edge_weight, torch.ones(len(add_edges), device=device)], dim=0)

    logging.info(f"Totally delete edges: {len(del_edges)}, add edges: {len(add_edges)}")
    return features, edge_index, edge_weight












