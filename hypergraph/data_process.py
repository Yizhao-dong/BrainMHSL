import copy
import torch
import random
import numpy as np


def cnt_node_occurrence(edge_index):
    """
    This function is used to count the occurrence of each node in the edge_index.
    """
    node_occurrence = {}
    for node in edge_index[0]:
        if node.item() not in node_occurrence:
            node_occurrence[node.item()] = 1
        else:
            node_occurrence[node.item()] += 1
    return node_occurrence

def find_first_two_indices(tensor, aug_ratio, node_occurrence, node_indices):
    """
    This function is used to find the first two indices of the tensor that can be removed.
    """
    indices_dict = {}
    result = []
    
    for i, element in enumerate(tensor):
        hyperedge_id = element.item()
        if hyperedge_id not in indices_dict:
            indices_dict[hyperedge_id] = [i]
        else:
            indices_dict[hyperedge_id].append(i)
    
    for indices in indices_dict.values():
        edge_len = len(indices)  
        if edge_len > 2:
            num_to_remove = int(aug_ratio * edge_len)  
            if num_to_remove < 1:
                continue  
            sample_indices = np.random.permutation(indices) 
            removed = 0
            for idx in sample_indices: 
                node_id = node_indices[idx].item()  
                if node_occurrence[node_id] > 1:
                    result.append(idx)  
                    node_occurrence[node_id] -= 1  
                    removed += 1  
                    if removed >= num_to_remove:
                        break
                else:
                    continue 
    return result


def _to_numpy_matrix(matrix, node_num):
    if matrix is None:
        return None
    if torch.is_tensor(matrix):
        matrix = matrix.detach().cpu().numpy()
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2:
        return None
    return np.nan_to_num(matrix[:node_num, :node_num], nan=0.0, posinf=0.0, neginf=0.0)


def _node_importance(importance_matrix, node_num):
    matrix = _to_numpy_matrix(importance_matrix, node_num)
    if matrix is None:
        return np.ones(node_num, dtype=float)
    matrix = np.abs(matrix.copy())
    if matrix.shape[0] == matrix.shape[1]:
        np.fill_diagonal(matrix, 0.0)
    score = matrix.sum(axis=1)
    if score.max() <= score.min():
        return np.ones(node_num, dtype=float)
    score = (score - score.min()) / (score.max() - score.min() + 1e-12)
    return score + 1e-6


def _weighted_sample_without_replacement(candidates, weights, sample_size):
    if sample_size <= 0 or not candidates:
        return []
    sample_size = min(sample_size, len(candidates))
    weights = np.asarray(weights, dtype=float)
    if not np.isfinite(weights).all() or weights.sum() <= 0:
        probs = None
    else:
        probs = weights / weights.sum()
    return np.random.choice(candidates, size=sample_size, replace=False, p=probs).tolist()


def _edge_membership(edge_index):
    indices_dict = {}
    for idx, edge_id in enumerate(edge_index[1]):
        edge_id = int(edge_id.item())
        node_id = int(edge_index[0][idx].item())
        indices_dict.setdefault(edge_id, set()).add(node_id)
    return indices_dict


def _repair_duplicate_edges(indices_dict, node_num, topology_matrix=None, importance=None, mode="random"):
    topology = _to_numpy_matrix(topology_matrix, node_num)
    if importance is None:
        importance = np.ones(node_num, dtype=float)

    existing_node_sets = set()
    repaired = {}
    for edge_id in sorted(indices_dict):
        node_indices = set(indices_dict[edge_id])
        node_set = frozenset(node_indices)
        while node_set in existing_node_sets:
            candidates = [v for v in range(node_num) if v not in node_indices]
            if not candidates:
                break
            if mode == "bio" and topology is not None and node_indices:
                edge_nodes = sorted(node_indices)
                topo_scores = np.abs(topology[np.ix_(candidates, edge_nodes)]).mean(axis=1)
                weights = topo_scores + importance[candidates]
                add = _weighted_sample_without_replacement(candidates, weights, 1)[0]
            else:
                add = int(np.random.choice(candidates, 1).item())
            node_indices.add(add)
            node_set = frozenset(node_indices)
        existing_node_sets.add(node_set)
        repaired[edge_id] = sorted(node_indices)
    return repaired


def find_bio_drop_indices(edge_index, aug_ratio, importance):
    node_occurrence = cnt_node_occurrence(edge_index)
    indices_by_edge = {}
    result = []

    for idx, edge_id in enumerate(edge_index[1]):
        edge_id = int(edge_id.item())
        indices_by_edge.setdefault(edge_id, []).append(idx)

    for edge_id, indices in indices_by_edge.items():
        edge_len = len(indices)
        if edge_len <= 2:
            continue
        num_to_remove = int(aug_ratio * edge_len)
        if num_to_remove < 1:
            continue

        removable = []
        weights = []
        for idx in indices:
            node_id = int(edge_index[0][idx].item())
            if node_id == edge_id:
                continue
            if node_occurrence.get(node_id, 0) <= 1:
                continue
            removable.append(idx)
            weights.append(1.0 / (importance[node_id] + 1e-6))

        for idx in _weighted_sample_without_replacement(removable, weights, num_to_remove):
            node_id = int(edge_index[0][idx].item())
            result.append(idx)
            node_occurrence[node_id] -= 1
    return result


def permute_edges(_sample_idx, index, aug_ratio, mode="random", importance_matrix=None, topology_matrix=None):
    """
    Augment hyperedges.

    mode="random" keeps the original weak augmentation behavior.
    mode="bio" drops low-importance nodes first and repairs duplicate
    hyperedges by sampling topology-related candidate nodes.
    """
    add_e = False
    edge_index = copy.deepcopy(index)
    node_num = int(edge_index[0].max() + 1)

    if mode == "bio":
        importance = _node_importance(importance_matrix, node_num)
        remove_index = find_bio_drop_indices(edge_index, aug_ratio, importance)
    else:
        importance = None
        node_occurrence = cnt_node_occurrence(edge_index)
        remove_index = find_first_two_indices(edge_index[1], aug_ratio, node_occurrence, edge_index[0])
    
    keep_index = [idx for idx in range(len(edge_index[1])) if idx not in remove_index]
    edge_after_remove1 = edge_index[:, keep_index]
    
    if add_e:
        permute_num = int(len(remove_index))
        idx_add_1 = np.random.choice(node_num, permute_num)
        idx_add = np.stack((idx_add_1, edge_index[1][remove_index].cpu()), axis=0)
        edge_index = torch.tensor(np.concatenate((edge_after_remove1.cpu(), idx_add), axis=1))
    else:
        edge_index = edge_after_remove1

    indices_dict = _edge_membership(edge_index)
    return _repair_duplicate_edges(indices_dict, node_num, topology_matrix, importance, mode)
