import os

import numpy as np
import pandas as pd
import scipy

from .corr import subject_connectivity


def _data_path(*parts):
    root = os.path.expanduser(os.environ.get("BRAINMHSL_DATA_ROOT", "data"))
    return os.path.join(root, *parts)


def _env_path(env_name, *default_parts):
    default = _data_path(*default_parts)
    return os.path.expanduser(os.environ.get(env_name, default))


def _require_path(path, env_name):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Required path does not exist: {path}. "
            f"Set {env_name} or BRAINMHSL_DATA_ROOT to the dataset location."
        )
    return path


def get_data_adni(dataset):
    adni_root = _env_path("BRAINMHSL_ADNI_ROOT", "ADNI")
    if dataset == "ADNC":
        pos_features = os.path.join(adni_root, "ad")
        neg_features = os.path.join(adni_root, "nc")
        pos_dti = os.path.join(adni_root, "addti")
        neg_dti = os.path.join(adni_root, "ncdti")
    elif dataset == "ADMCI":
        pos_features = os.path.join(adni_root, "ad")
        neg_features = os.path.join(adni_root, "mci")
        pos_dti = os.path.join(adni_root, "addti")
        neg_dti = os.path.join(adni_root, "mcidti")
    elif dataset == "MCINC":
        pos_features = os.path.join(adni_root, "mci")
        neg_features = os.path.join(adni_root, "nc")
        pos_dti = os.path.join(adni_root, "mcidti")
        neg_dti = os.path.join(adni_root, "ncdti")
    elif dataset == "ADNI":
        pos_features = os.path.join(adni_root, "all")
        neg_features = None
        pos_dti = os.path.join(adni_root, "all_dti")
        neg_dti = None
    else:
        raise ValueError(f"Unsupported ADNI-family dataset: {dataset}")

    pos_features = _require_path(pos_features, "BRAINMHSL_ADNI_ROOT")
    pos_dti = _require_path(pos_dti, "BRAINMHSL_ADNI_ROOT")
    neg_features = None if neg_features is None else _require_path(neg_features, "BRAINMHSL_ADNI_ROOT")
    neg_dti = None if neg_dti is None else _require_path(neg_dti, "BRAINMHSL_ADNI_ROOT")

    pos_file_dirs = os.listdir(pos_features)
    neg_file_dirs = [] if neg_features is None else os.listdir(neg_features)

    labels = []
    functional_matrices = []
    all_timeseries = []

    for pos_file_dir in pos_file_dirs:
        timeseries = _load_timeseries(os.path.join(pos_features, pos_file_dir))
        if timeseries is None:
            continue
        functional_matrices.append(subject_connectivity(timeseries, "correlation"))
        all_timeseries.append(timeseries)
        labels.append(1)

    if dataset != "ADNI":
        for neg_file_dir in neg_file_dirs:
            timeseries = _load_timeseries(os.path.join(neg_features, neg_file_dir))
            if timeseries is None:
                continue
            functional_matrices.append(subject_connectivity(timeseries, "correlation"))
            all_timeseries.append(timeseries)
            labels.append(0)

    structural_matrices = []
    for pos_file_dir in pos_file_dirs:
        structure = _load_structure(os.path.join(pos_dti, _matching_structure_name(pos_file_dir)))
        if structure is not None:
            structural_matrices.append(structure)
    if dataset != "ADNI":
        for neg_file_dir in neg_file_dirs:
            structure = _load_structure(os.path.join(neg_dti, _matching_structure_name(neg_file_dir)))
            if structure is not None:
                structural_matrices.append(structure)

    labels = np.array(labels)
    functional_matrices = np.stack(functional_matrices, axis=0)
    structural_matrices = np.stack(structural_matrices, axis=0)
    return labels, functional_matrices, all_timeseries, structural_matrices


def _load_timeseries(path):
    _, ext = os.path.splitext(path)
    if ext == ".mat":
        mat_file = scipy.io.loadmat(path)
        if len(mat_file.keys()) > 10:
            return _process_mat_data(mat_file)
        return mat_file[list(mat_file.keys())[-1]][:, :90]
    if ext == ".txt":
        return np.loadtxt(path)[:, :90]
    if ext == ".csv":
        preview = pd.read_csv(path, nrows=2)
        num_columns = preview.shape[1]
        usecols = range(1, num_columns)
        timeseries = pd.read_csv(path, skiprows=1, usecols=usecols)
        timeseries = timeseries.apply(pd.to_numeric, errors="coerce")
        return timeseries.dropna().values[:, :90]
    return None


def _load_structure(path):
    if not os.path.exists(path):
        return None
    structure = np.loadtxt(path)
    return np.where(structure != 0, 1, 0)


def _matching_structure_name(feature_filename):
    return feature_filename[:-4] + ".txt"


def _process_mat_data(mat_data):
    field_arrays = []
    for field_name in mat_data.keys():
        if field_name != "Time" and not field_name.startswith("__"):
            field_arrays.append(mat_data[field_name].flatten())
    return np.vstack(field_arrays).T
