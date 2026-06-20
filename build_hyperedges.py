from data.getData import get_data_adni
from hypergraph.construction import construct_hyperedges_from_time_series, from_feature_knn
from tqdm import tqdm
import argparse
import json
import numpy as np
import os
import random


ADNI_FAMILY_DATASETS = {"MCINC", "ADMCI", "ADNC", "ADNI"}
EDGE_TYPE_ALIASES = {
    "functional-sparse": "functional-sparse",
    "functional": "functional-sparse",
    "sr": "functional-sparse",
    "structural-adjacency": "structural-adjacency",
    "structural": "structural-adjacency",
    "index": "structural-adjacency",
    "structural-knn": "structural-knn",
    "knn": "structural-knn",
}


def format_lambda_value(lambda_value):
    return f"{lambda_value:.2f}"


def hyperedge_dir(dataset=None):
    path = "./hypergraph/hyperedges" if dataset is None else f"./hypergraph/hyperedges/{dataset}"
    os.makedirs(path, exist_ok=True)
    return path


def functional_sparse_filename(dataset, lambda_value):
    return f"{dataset}_functional_sparse_lambda_{format_lambda_value(lambda_value)}.json"


def structural_adjacency_filename(dataset):
    return f"{dataset}_structural_adjacency.json"


def structural_knn_filename(dataset, k):
    return f"{dataset}_structural_knn_{k}.json"


def build_functional_sparse_hyperedges(dataset, lambda_value: float = 0.2, is_save: bool = False):
    np.random.seed(0)

    _labels, features, timeseries_all, _structural_matrices = get_data_adni(dataset)

    print("Constructing functional sparse hypergraphs...")
    n_data = len(features)
    hyperedges_each_sample = {}

    for sample_idx in tqdm(range(n_data)):
        time_series = timeseries_all[sample_idx]
        hyperedges = construct_hyperedges_from_time_series(time_series, lambda_value, "minmax")
        hyperedges = deduplicate_hyperedges(hyperedges)
        hyperedges_each_sample[sample_idx] = hyperedges

    if is_save:
        filename = functional_sparse_filename(dataset, lambda_value)
        filename = os.path.join(hyperedge_dir(dataset), filename)
        with open(filename, 'w') as f:
            json.dump(hyperedges_each_sample, f, default=default_json_converter)
        print("Saved hyperedges to {}".format(filename))
    return hyperedges_each_sample


def build_structural_adjacency_hyperedges(dataset, is_save: bool = False):
    np.random.seed(0)

    _labels, features_all, _timeseries, structural_matrices = get_data_adni(dataset)
    print("Constructing structural adjacency hypergraphs...")
    n_data = len(features_all)
    hyperedges_each_sample = {}

    for sample_idx in tqdm(range(n_data)):
        structural_matrix = structural_matrices[sample_idx]
        hyperedges = adjacency_to_hyperedges(structural_matrix)
        hyperedges = deduplicate_hyperedges(hyperedges)
        hyperedges_each_sample[sample_idx] = hyperedges

    if is_save:
        filename = structural_adjacency_filename(dataset)
        filename = os.path.join(hyperedge_dir(dataset), filename)
        with open(filename, 'w') as f:
            json.dump(hyperedges_each_sample, f, default=default_json_converter)
        print("Saved hyperedges to {}".format(filename))
    return hyperedges_each_sample


def build_structural_knn_hyperedges(dataset, k: int = 3, is_save: bool = False):
    np.random.seed(0)

    _labels, features_all, _timeseries, structural_matrices = get_data_adni(dataset)

    print("Constructing structural kNN hypergraphs...")
    n_data = len(features_all)
    hyperedges_each_sample = {}

    for sample_idx in tqdm(range(n_data)):
        structural_matrix = structural_matrices[sample_idx]
        hyperedges = from_feature_knn(structural_matrix, k)
        hyperedges_each_sample[sample_idx] = hyperedges

    if is_save:
        filename = structural_knn_filename(dataset, k)
        filename = os.path.join(hyperedge_dir(dataset), filename)
        with open(filename, 'w') as f:
            json.dump(hyperedges_each_sample, f, default=default_json_converter)
        print("Saved hyperedges to {}".format(filename))
    return hyperedges_each_sample


def default_json_converter(obj):
    if isinstance(obj, np.int64):
        return int(obj)
    raise TypeError(f'Object of type {obj.__class__.__name__} is not JSON serializable')


def deduplicate_hyperedges(hyperedges):
    while True:
        seen = set()
        has_duplicates = False
        for i, sub_list in enumerate(hyperedges):
            sorted_tuple = tuple(sorted(sub_list))
            if sorted_tuple in seen:
                has_duplicates = True
                if sub_list:
                    random_index = random.randint(0, len(sub_list) - 1)
                    del sub_list[random_index]
            else:
                seen.add(sorted_tuple)
        if not has_duplicates:
            break
    return hyperedges


def has_duplicate_hyperedges(hyperedges):
    seen = set()
    for sub_list in hyperedges:
        sorted_tuple = tuple(sorted(sub_list))
        if sorted_tuple in seen:
            return True
        seen.add(sorted_tuple)
    return False


def adjacency_to_hyperedges(matrix):
    result = []
    for row_index, row in enumerate(matrix):
        indices = [row_index]
        for col_index, val in enumerate(row):
            if val != 0:
                indices.append(col_index)
        result.append(indices)
    return result


def build_hyperedges(dataset, edge_types, lambda_value, k):
    if dataset not in ADNI_FAMILY_DATASETS:
        raise ValueError(f"Unsupported dataset: {dataset}")
    normalized_edge_types = {EDGE_TYPE_ALIASES[edge_type] for edge_type in edge_types}
    if "functional-sparse" in normalized_edge_types:
        build_functional_sparse_hyperedges(dataset, lambda_value, is_save=True)
    if "structural-adjacency" in normalized_edge_types:
        build_structural_adjacency_hyperedges(dataset, is_save=True)
    if "structural-knn" in normalized_edge_types:
        build_structural_knn_hyperedges(dataset, k, is_save=True)


def parse_args():
    parser = argparse.ArgumentParser(description="Generate BrainMHSL hyperedge files from local datasets.")
    parser.add_argument("--dataset", required=True, choices=sorted(ADNI_FAMILY_DATASETS))
    parser.add_argument(
        "--types",
        nargs="+",
        default=["functional-sparse", "structural-adjacency"],
        choices=sorted(EDGE_TYPE_ALIASES),
    )
    parser.add_argument("--lambda-value", dest="lambda_value", type=float, default=0.01)
    parser.add_argument("--k", type=int, default=6)
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    build_hyperedges(args.dataset, args.types, args.lambda_value, args.k)
