import numpy as np
import scipy
import torch
from dhg import Hypergraph
from sklearn.linear_model import Lasso
from sklearn.preprocessing import MinMaxScaler, StandardScaler


def construct_hyperedges_from_time_series(time_series: np.ndarray, lambda_value: float, scaler=None):
    """
    Construct sparse functional hyperedges from regional time series.
    """
    time_series = time_series.T
    num_regions, _ = time_series.shape
    hyperedges = []

    if scaler is not None:
        if scaler.lower() == "standard":
            bold_scaler = StandardScaler()
        elif scaler.lower() == "minmax":
            bold_scaler = MinMaxScaler()
        else:
            raise ValueError(f"Unsupported scaler: {scaler}")
        time_series = bold_scaler.fit_transform(time_series.T).T

    for region_idx in range(num_regions):
        target_series = time_series[region_idx]
        other_series = np.delete(time_series, region_idx, axis=0)
        lasso = Lasso(alpha=lambda_value, max_iter=5000, tol=1e-4)
        lasso.fit(other_series.T, target_series)

        non_zero_indices = np.where(lasso.coef_ != 0)[0]
        original_indices = [idx if idx < region_idx else idx + 1 for idx in non_zero_indices]
        hyperedges.append([region_idx] + original_indices)

    return hyperedges


def from_feature_knn(features, k: int, device: torch.device = torch.device("cpu")):
    features = torch.tensor(features)
    return Hypergraph._e_list_from_feature_kNN(features, k)


def e_list_from_feature_knn(features: torch.Tensor, k: int):
    features = features.cpu().detach().numpy()
    assert features.ndim == 2, "The feature matrix should be 2-D."
    assert k <= features.shape[0], "The number of nearest neighbors should be less than or equal to the number of vertices."
    tree = scipy.spatial.cKDTree(features)
    _, nbr_array = tree.query(features, k=k)
    return nbr_array.tolist()
