import sys
import argparse
import logging
import numpy as np
import torch
import math
from torch import optim as optim
from dhg import Hypergraph
from model import PreModel
from data.getData import get_data_adni
from hypergraph.data_process import permute_edges
from transport.wasserstein_dis import cot_numpy
from utils.utils import set_seed
from training.engine import create_optimizer, pretrain_mm, graph_classification_evaluation
from tqdm import tqdm
from sklearn.model_selection import StratifiedKFold
import json
import time
import os

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description='BrainMHSL: multimodal hypergraph self-supervised learning')
    parser.add_argument("--device", type=str, default="cuda:6", help="gpu device")
    parser.add_argument('--sample_num', type=int, default=None, help='Sample size, use None for all data')
    parser.add_argument('--dataset_name', type=str, default='ADNC', help='Name of the dataset: MCINC, ADMCI, ADNC, ADNI')
    parser.add_argument('--k_fold', type=int, default=5, help='Number of folds for cross-validation')
    parser.add_argument('--seed', type=int, default=2020, help='Random seed')
    parser.add_argument('--loss_fn', type=str, default='sce', help='Loss function')
    parser.add_argument('--replace_rate', type=float, default=0.05, help='Replacement rate')
    parser.add_argument('--mask_rate', type=float, default=0.5, help='Masking rate')
    parser.add_argument('--aug_ratio_strong', type=float, default=0.5, help='Node deletion ratio for data augmentation')
    parser.add_argument('--aug_ratio_thin', type=float, default=0.2, help='Node deletion ratio for data augmentation')
    parser.add_argument('--num_hidden', type=int, default=512, help='Dimension of hidden layers')
    parser.add_argument('--lr', type=float, default=0.0001, help='Learning rate of pretraining')
    parser.add_argument('--max_epoch', type=int, default=100, help='Maximum number of pretraining epochs')
    parser.add_argument('--weight_decay', type=float, default=0, help='Weight decay')
    parser.add_argument('--lr_f', type=float, default=0.1, help=' Learning rate for linear evaluation')
    parser.add_argument('--max_epoch_f', type=int, default=300, help='Maximum epochs for linear evaluation')
    parser.add_argument('--weight_decay_f', type=float, default=0.001, help=', Weight decay for linear evaluation')
    parser.add_argument('--encoder_type', type=str, default='hgnnp', help='Type of encoder')
    parser.add_argument('--decoder_type', type=str, default='hgnnp', help='Type of decoder')
    parser.add_argument('--dropout', type=float, default=0.3, help='Dropout rate')
    parser.add_argument('--optim_type', type=str, default='adam', help='Type of optimizer')
    parser.add_argument('--cl', type=float, default=None, help='Weight for contrastive loss')
    parser.add_argument('--attr', type=float, default=1, help='Weight for attribute loss')
    parser.add_argument('--wasserstein_lambda', type=float, default=0.2, help='Lambda parameter for Wasserstein distance')
    parser.add_argument('--edge_construction_lambda', type=float, default=0.01, help='Lambda parameter for hyperedge construction')
    parser.add_argument('--edge_construction_k', type=int, default=6, help='K for hyperedge construction')
    parser.add_argument('--log_dir', type=str, default='logs', help='Directory for log files')
    parser.add_argument('--pretrain', type=str, default='True', help='pretrain or not')
    parser.add_argument('--pre_model', type=str, default=None, help='Path to pretrained model weights')
    parser.add_argument('--comment', type=str, default='', help='Comments for the experiment')
    # Example pretrained model path:
    # logs/<DATASET>/pretrained_<DATASET>_<seed>_<timestamp>.pth
    args = parser.parse_args()

    comment = args.comment
    sample_num = args.sample_num
    dataset_name = args.dataset_name
    k_fold = args.k_fold
    seed = args.seed
    loss_fn = args.loss_fn
    replace_rate = args.replace_rate
    mask_rate = args.mask_rate
    num_hidden = args.num_hidden
    lr = args.lr
    max_epoch = args.max_epoch
    weight_decay = args.weight_decay
    lr_f = args.lr_f
    max_epoch_f = args.max_epoch_f
    weight_decay_f = args.weight_decay_f
    encoder_type = args.encoder_type
    decoder_type = args.decoder_type
    dropout = args.dropout
    optim_type = args.optim_type
    cl = args.cl
    attr = args.attr
    wasserstein_lambda = args.wasserstein_lambda
    aug_ratio_strong = args.aug_ratio_strong
    aug_ratio_thin = args.aug_ratio_thin
    edge_construction_lambda = args.edge_construction_lambda
    edge_construction_k = args.edge_construction_k
    pretrain = True if args.pretrain.lower() == 'true' else False
    pre_model = args.pre_model
    hyperedge_sr_template = './hypergraph/hyperedges/{}/{}_functional_sparse_lambda_{:.2f}.json'
    hyperedge_knn_template = './hypergraph/hyperedges/{}/{}_structural_knn_{}.json'
    hyperedge_index_template = './hypergraph/hyperedges/{}/{}_structural_adjacency.json'
    log_dir = args.log_dir
    device = args.device

    hyperedge_sr_path = hyperedge_sr_template.format(dataset_name, dataset_name, edge_construction_lambda)
    hyperedge_knn_path = hyperedge_knn_template.format(dataset_name, dataset_name, edge_construction_k)
    hyperedge_index_path = hyperedge_index_template.format(dataset_name, dataset_name)
    
    
    available_datasets = ["MCINC", "ADMCI", "ADNC", "ADNI"]
    
    if dataset_name not in available_datasets:
        raise ValueError(f"Invalid dataset name: {dataset_name}. Must be one of {available_datasets}")
    
    log_dir = os.path.join(log_dir, dataset_name)
    if pretrain:
        log = os.path.join(log_dir, "pretrain")
    else:
        log = os.path.join(log_dir, "unpretrain")
    if not os.path.exists(log):
        os.makedirs(log)
    log_filename = os.path.join(log, f"{dataset_name}_date_{time.strftime('%Y-%m-%d-%H-%M-%S')}.log")

    logger = logging.getLogger(__name__)
    logger.setLevel(logging.INFO)

    c_handler = logging.StreamHandler()
    f_handler = logging.FileHandler(log_filename)
    c_handler.setLevel(logging.INFO)
    f_handler.setLevel(logging.INFO)

    c_format = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    f_format = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    c_handler.setFormatter(c_format)
    f_handler.setFormatter(f_format)

    logger.addHandler(c_handler)
    logger.addHandler(f_handler)

    logger.info(f"comment: {comment}")
    logger.info(f"=================================")
    logger.info(f"device: {device}")
    logger.info(f"seed: {seed}")
    logger.info(f"sample_num: {sample_num}")
    logger.info(f"k_fold: {k_fold}")
    logger.info(f"loss_fn: {loss_fn}")
    logger.info(f"replace_rate: {replace_rate}")
    logger.info(f"mask_rate: {mask_rate}")
    logger.info(f"num_hidden: {num_hidden}")
    logger.info(f"lr: {lr}")
    logger.info(f"max_epoch: {max_epoch}")
    logger.info(f"weight_decay: {weight_decay}")
    logger.info(f"lr_f: {lr_f}")
    logger.info(f"max_epoch_f: {max_epoch_f}")
    logger.info(f"weight_decay_f: {weight_decay_f}")
    logger.info(f"encoder_type: {encoder_type}")
    logger.info(f"decoder_type: {decoder_type}")
    logger.info(f"dropout: {dropout}")
    logger.info(f"optim_type: {optim_type}")
    logger.info(f"cl: {cl}")
    logger.info(f"attr: {attr}")
    logger.info(f"wasserstein_lambda: {wasserstein_lambda}")
    logger.info(f"aug_ratio_strong: {aug_ratio_strong}")
    logger.info(f"aug_ratio_thin: {aug_ratio_thin}")
    logger.info(f"edge_construction_lambda: {edge_construction_lambda}")
    logger.info(f"edge_construction_k: {edge_construction_k}")
    logger.info(f"pretrain: {pretrain}")
    logger.info(f"pre_model: {pre_model}")
    logger.info(f"hyperedge_sr_path: {hyperedge_sr_path}")
    logger.info(f"hyperedge_knn_path: {hyperedge_knn_path}")
    logger.info(f"=================================")

    set_seed(seed)
    device = torch.device(args.device) if torch.cuda.is_available() else torch.device("cpu")
    logger.info(f"CUDA available: {torch.cuda.is_available()}")

    logger.info(f"===============================================")
    logger.info(f"Loading dataset: {dataset_name}")
    
    labels, features, timeseries_all, structural_features = None, None, None, None
    if dataset_name == "MCINC":
        labels, features, timeseries_all, structural_features = get_data_adni("MCINC")
    elif dataset_name == "ADMCI":
        labels, features, timeseries_all, structural_features = get_data_adni("ADMCI")
    elif dataset_name == "ADNC":
        labels, features, timeseries_all, structural_features = get_data_adni("ADNC")
    elif dataset_name == "ADNI":
        labels, features, timeseries_all, structural_features = get_data_adni("ADNI")
        
    label_tensor = torch.Tensor(labels)

    feature_dim = features[0].shape[1]
    num_classes = len(np.unique(labels))
    num_nodes = features[0].shape[0]

    logger.info(f"Number of samples: {len(features)}")
    logger.info(f"Number of classes: {num_classes}")
    logger.info(f"Number of nodes: {num_nodes}")
    logger.info(f"Input feature dimension: {feature_dim}")

    # ------- Data preprocessing -------
    logger.info(f"===============================================")
    logger.info("Constructing hypergraphs...")
    n_data = len(features)
    preprocessed_data = []

    functional_hyperedges_by_sample = {}
    with open(hyperedge_sr_path, 'r') as f:
        functional_hyperedges_by_sample = json.load(f)

    structural_hyperedges_by_sample = {}
    with open(hyperedge_index_path, 'r') as f:
        structural_hyperedges_by_sample = json.load(f)

    for i in tqdm(range(n_data)):
        if dataset_name in ["MCINC", "ADMCI", "ADNC", "ADNI"]:
            x_func = torch.tensor(features[i], dtype=torch.float32)
            x_struct = torch.tensor(structural_features[i], dtype=torch.float32)
            func_hypergraph = Hypergraph(num_nodes)
            func_hyperedges = functional_hyperedges_by_sample[str(i)]
            func_hypergraph.add_hyperedges(func_hyperedges)
            graph_func = func_hypergraph.to(device)
            struct_hypergraph = Hypergraph(num_nodes)
            struct_hyperedges = structural_hyperedges_by_sample[str(i)]
            struct_hypergraph.add_hyperedges(struct_hyperedges)
            graph_struct = struct_hypergraph.to(device)
            y = torch.tensor(labels[i], dtype=torch.long)
            preprocessed_data.append((x_func, x_struct, graph_func, graph_struct, y))
        else:
            x_func = torch.tensor(features[i], dtype=torch.float32)
            hypergraph = Hypergraph(num_nodes)
            hyperedges = functional_hyperedges_by_sample[str(i)]
            hypergraph.add_hyperedges(hyperedges)
            graph = hypergraph.to(device)
            y = torch.tensor(labels[i], dtype=torch.long)
            preprocessed_data.append((x_func, graph, y))

    if sample_num is not None:
        logger.info(f"Randomly selecting {sample_num} samples")
        ids = np.random.choice(n_data, sample_num, replace=False)
        preprocessed_data = [preprocessed_data[i] for i in ids]
        n_data = len(preprocessed_data)
        label_tensor = label_tensor[ids]
    else:
        ids = np.arange(n_data)


    # ------- Data augmentation -------
    if pretrain:
        logger.info(f"===============================================")
        logger.info("Data augmentation...")
        augmented_hypergraphs = []
        for i in tqdm(range(n_data)):
            x_func_np = preprocessed_data[i][0].numpy()
            x_struct_np = preprocessed_data[i][1].numpy()
            sorted_index1 = permute_edges(
                i,
                preprocessed_data[i][2].H.coalesce().indices(),
                aug_ratio_strong,
                mode="bio",
                importance_matrix=x_func_np,
                topology_matrix=x_func_np,
            )
            func_aug_strong = Hypergraph(num_nodes, list(sorted_index1.values())).to(device)
            sorted_index2 = permute_edges(
                i,
                preprocessed_data[i][3].H.coalesce().indices(),
                aug_ratio_strong,
                mode="bio",
                importance_matrix=x_func_np,
                topology_matrix=x_struct_np,
            )
            struct_aug_strong = Hypergraph(num_nodes, list(sorted_index2.values())).to(device)

            sorted_index3 = permute_edges(i, preprocessed_data[i][2].H.coalesce().indices(), aug_ratio_thin)
            func_aug_weak = Hypergraph(num_nodes, list(sorted_index3.values())).to(device)
            sorted_index4 = permute_edges(i, preprocessed_data[i][3].H.coalesce().indices(), aug_ratio_thin)
            struct_aug_weak = Hypergraph(num_nodes, list(sorted_index4.values())).to(device)

            augmented_hypergraphs.append((func_aug_strong, struct_aug_strong, func_aug_weak, struct_aug_weak))

        # ------- Wasserstein distance similarity -------
        logger.info(f"===============================================")
        logger.info("Computing Intra-modal Wasserstein distance similarity...")
        topo_sim_all = []
        topo_sim_f = []
        topo_sim_s = []
        topo_sim_sf = []
        topo_sim_fs = []
        for sample_idx in tqdm(range(n_data)):
            similarity_values = []
            func_aug_strong, struct_aug_strong, func_aug_weak, struct_aug_weak = augmented_hypergraphs[sample_idx]
            for edge_idx, edge_nodes in enumerate(func_aug_strong.e[0]):
                source_degrees = np.zeros((len(edge_nodes), 1))
                for node_idx, node_id in enumerate(edge_nodes):
                    source_degrees[node_idx] = func_aug_strong.deg_v[node_id]

                target_degrees = np.zeros((len(func_aug_weak.e[0][edge_idx]), 1))
                for node_idx, node_id in enumerate(func_aug_weak.e[0][edge_idx]):
                    target_degrees[node_idx] = func_aug_weak.deg_v[node_id]
                _, _, cost = cot_numpy(source_degrees, target_degrees)
                similarity_values.append(math.exp(-wasserstein_lambda * cost) + 1e-15)
            topo_sim = torch.tensor(similarity_values).to(device)
            topo_sim_f.append(topo_sim)

        for sample_idx in tqdm(range(n_data)):
            similarity_values = []
            func_aug_strong, struct_aug_strong, func_aug_weak, struct_aug_weak = augmented_hypergraphs[sample_idx]
            for edge_idx, edge_nodes in enumerate(struct_aug_strong.e[0]):
                source_degrees = np.zeros((len(edge_nodes), 1))
                for node_idx, node_id in enumerate(edge_nodes):
                    source_degrees[node_idx] = struct_aug_strong.deg_v[node_id]

                target_degrees = np.zeros((len(struct_aug_weak.e[0][edge_idx]), 1))
                for node_idx, node_id in enumerate(struct_aug_weak.e[0][edge_idx]):
                    target_degrees[node_idx] = struct_aug_weak.deg_v[node_id]
                _, _, cost = cot_numpy(source_degrees, target_degrees)
                similarity_values.append(math.exp(-wasserstein_lambda * cost) + 1e-15)
            topo_sim = torch.tensor(similarity_values).to(device)
            topo_sim_s.append(topo_sim)

        logger.info("Computing Cross-modal Wasserstein distance similarity...")

        for sample_idx in tqdm(range(n_data)):
            similarity_values = []
            func_aug_strong, struct_aug_strong, func_aug_weak, struct_aug_weak = augmented_hypergraphs[sample_idx]
            for edge_idx, edge_nodes in enumerate(func_aug_strong.e[0]):
                source_degrees = np.zeros((len(edge_nodes), 1))
                for node_idx, node_id in enumerate(edge_nodes):
                    source_degrees[node_idx] = func_aug_strong.deg_v[node_id]

                target_degrees = np.zeros((len(struct_aug_weak.e[0][edge_idx]), 1))
                for node_idx, node_id in enumerate(struct_aug_weak.e[0][edge_idx]):
                    target_degrees[node_idx] = struct_aug_weak.deg_v[node_id]
                _, _, cost = cot_numpy(source_degrees, target_degrees)
                similarity_values.append(math.exp(-wasserstein_lambda * cost) + 1e-15)
            topo_sim = torch.tensor(similarity_values).to(device)
            topo_sim_sf.append(topo_sim)

        for sample_idx in tqdm(range(n_data)):
            similarity_values = []
            func_aug_strong, struct_aug_strong, func_aug_weak, struct_aug_weak = augmented_hypergraphs[sample_idx]
            for edge_idx, edge_nodes in enumerate(func_aug_weak.e[0]):
                source_degrees = np.zeros((len(edge_nodes), 1))
                for node_idx, node_id in enumerate(edge_nodes):
                    source_degrees[node_idx] = func_aug_weak.deg_v[node_id]

                target_degrees = np.zeros((len(struct_aug_strong.e[0][edge_idx]), 1))
                for node_idx, node_id in enumerate(struct_aug_strong.e[0][edge_idx]):
                    target_degrees[node_idx] = struct_aug_strong.deg_v[node_id]
                _, _, cost = cot_numpy(source_degrees, target_degrees)
                similarity_values.append(math.exp(-wasserstein_lambda * cost) + 1e-15)
            topo_sim = torch.tensor(similarity_values).to(device)
            topo_sim_fs.append(topo_sim)

    # ------- Model Pretraining -------
    logger.info(f"===============================================")
    edge_dim = len(preprocessed_data[0][2].e[0]) if dataset_name in ["MCINC", "ADMCI", "ADNC", "ADNI"] else len(preprocessed_data[0][1].e[0])

    model = PreModel(
            in_dim=feature_dim,
            hid_dim=num_hidden,
            edge_dim=edge_dim,
            feat_drop=dropout,
            use_bn=True,
            mask_rate=mask_rate,
            encoder_type=encoder_type,
            decoder_type=decoder_type,
            loss_fn=loss_fn,
            replace_rate=replace_rate,
        )
    if pretrain:
        logger.info(f"Starting pretraining with seed {seed}")

        model.to(device)
        optimizer = create_optimizer(optim_type, model, lr, weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, max_epoch, eta_min=1e-5)

        model, _ = pretrain_mm(
            model, preprocessed_data, augmented_hypergraphs, optimizer, scheduler, max_epoch, device, topo_sim_f, topo_sim_s, topo_sim_sf, topo_sim_fs, cl, attr, use_sim=True, logger=logger
        )
        save_path = os.path.join(log_dir, f"pretrained_{dataset_name}_{seed}_{time.strftime('%Y-%m-%d-%H-%M-%S')}.pth")
        torch.save(model.state_dict(), save_path)
        # check
        if dataset_name == "ADNI":
            logger.info("dataname is adni. Terminating the process...")
            sys.exit(0)
        
    else:
        model.to(device)
        if pre_model is not None:
            logger.info(f"Loading pretrained model from {pre_model}")
            model.load_state_dict(torch.load(pre_model))


    # ------- Tuning -------
    logger.info(f"===============================================")
    logger.info("Starting tuning...")
    
    acc_list = []
    recall_list = []
    precision_list = []
    f1_list = []
    auc_list = []
    specificity_list = []
    
    model = model.to(device)

    skf=None
    if dataset_name == "MCINC":
        skf = StratifiedKFold(n_splits=k_fold, shuffle=True, random_state=2020)
    elif dataset_name == "ADMCI":
        skf = StratifiedKFold(n_splits=k_fold, shuffle=True, random_state=44)
    elif dataset_name == "ADNC":
        skf = StratifiedKFold(n_splits=k_fold, shuffle=True, random_state=2020)
    else:
        skf = StratifiedKFold(n_splits=k_fold, shuffle=True, random_state=2020)
    y_labels = label_tensor.numpy()
    
    for fold, (train_index, test_index) in enumerate(skf.split(np.zeros(n_data), y_labels)):
        logger.info(f"############################ Fold {fold + 1}/{k_fold} #####################")
        
        train_mask = torch.zeros(n_data, dtype=torch.bool)
        test_mask = torch.zeros(n_data, dtype=torch.bool)

        train_mask[train_index] = True
        test_mask[test_index] = True

        train_mask = train_mask.to(device)
        test_mask = test_mask.to(device)

        metric_dict = graph_classification_evaluation(fold,
            model, preprocessed_data, num_classes,
            lr_f, weight_decay_f, max_epoch_f, device,
            train_mask, test_mask, label_tensor, logger=logger, linear_prob=True
        )

        acc_list.append(100 * metric_dict["test_acc"])
        recall_list.append(100 * metric_dict["test_recall"])
        precision_list.append(100 * metric_dict["test_precision"])
        f1_list.append(100 * metric_dict["test_f1"])
        auc_list.append(100 * metric_dict["test_auc"])
        specificity_list.append(100 * metric_dict["test_specificity"])

    logger.info(f"===============================================")
    logger.info("Training completed.")
    final_acc, final_acc_std = np.mean(acc_list), np.std(acc_list)
    final_recall, final_recall_std = np.mean(recall_list), np.std(recall_list)
    final_precision, final_precision_std = np.mean(precision_list), np.std(precision_list)
    final_f1, final_f1_std = np.mean(f1_list), np.std(f1_list)
    final_auc, final_auc_std = np.mean(auc_list), np.std(auc_list)
    final_specificity, final_specificity_std = np.mean(specificity_list), np.std(specificity_list)

    logger.info(f"# final_acc: {final_acc:.2f} +/- {final_acc_std:.2f}")
    logger.info(f"# final_recall: {final_recall:.2f} +/- {final_recall_std:.2f}")
    logger.info(f"# final_precision: {final_precision:.2f} +/- {final_precision_std:.2f}")
    logger.info(f"# final_f1: {final_f1:.2f} +/- {final_f1_std:.2f}")
    logger.info(f"# final_auc: {final_auc:.2f} +/- {final_auc_std:.2f}")
    logger.info(f"# final_specificity: {final_specificity:.2f} +/- {final_specificity_std:.2f}")

