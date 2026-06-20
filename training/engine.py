import torch
import logging
from tqdm import tqdm
from copy import deepcopy
import torch.nn.functional as F
from torch import optim as optim
from model import MLPClassifier
from sklearn.metrics import accuracy_score, recall_score, precision_score, f1_score, roc_auc_score, confusion_matrix


def pretrain_mm(model, preprocessed_data, augmented_hypergraphs, optimizer, scheduler, max_epoch, device, topo_sim_f_all, topo_sim_s_all, topo_sim_sf_all, topo_sim_fs_all, cl, attr, use_sim, logger):
    """
    input:
        model: model
        preprocessed_data: data list
        augmented_hypergraphs: list of augmented hypergraph tuples
        optimizer: optimizer
        scheduler: learning rate scheduler
        max_epoch: int
        device: torch.device
        topo_sim_: list of topo_sim
        cl: bool
        attr: bool
        use_sim: bool
        
    """
    if not cl:
        logger.info("Without Contrastive Learning")
    if not attr:
        logger.info("Without Attribute Learning")
    
    preprocessed_data = preprocessed_data
    augmented_hypergraphs = [
        (
            func_aug_strong.to(device),
            struct_aug_strong.to(device),
            func_aug_weak.to(device),
            struct_aug_weak.to(device),
        )
        for func_aug_strong, struct_aug_strong, func_aug_weak, struct_aug_weak in augmented_hypergraphs
    ]
    
    epoch_iter = range(max_epoch)
    best_loss = 1000    
    best_model = None
    last_model = None
    for epoch in epoch_iter:
        logger.info(f"---- Epoch {epoch+1}/{max_epoch} ----")
        
        losses = []
        for i, (func_aug_strong, struct_aug_strong, func_aug_weak, struct_aug_weak) in enumerate(tqdm(augmented_hypergraphs)):
            model.train()
            x_sem, x_tpo, hg_sem, hg_tpo, y = preprocessed_data[i]
            topo_sim_f = topo_sim_f_all[i]
            topo_sim_s = topo_sim_s_all[i]
            topo_sim_fs = topo_sim_fs_all[i]
            topo_sim_sf = topo_sim_sf_all[i]
            x_sem = x_sem.to(device)
            x_tpo = x_tpo.to(device)
            hg_sem = hg_sem.to(device)
            y = y.to(device)
            func_aug_strong = func_aug_strong.to(device)
            struct_aug_strong = struct_aug_strong.to(device)
            func_aug_weak = func_aug_weak.to(device)
            struct_aug_weak = struct_aug_weak.to(device)
            topo_sim_f = topo_sim_f.to(device)
            topo_sim_s = topo_sim_s.to(device)
            topo_sim_fs = topo_sim_fs.to(device)
            topo_sim_sf = topo_sim_sf.to(device)
            if cl:
                loss_cl_f = model.forward_cl(x_sem, func_aug_strong, func_aug_weak, topo_sim_f, use_sim)
                loss_cl_s = model.forward_cl(x_tpo, struct_aug_strong, struct_aug_weak, topo_sim_s, use_sim)
                loss_cl_sf = model.forward_cl(x_sem, func_aug_strong, struct_aug_weak, topo_sim_fs, use_sim, x2=x_tpo)
                loss_cl_fs = model.forward_cl(x_sem, func_aug_weak, struct_aug_strong, topo_sim_sf, use_sim, x2=x_tpo)
                loss_cl = (loss_cl_f*0.2+loss_cl_s*0.2+loss_cl_sf*0.3+loss_cl_fs*0.3)
                weight_cl = cl
            else:
                loss_cl = 0
                weight_cl = 0
            if attr:
                loss_attr_sem, _ = model.forward_attr(x_sem, hg_sem)
                loss_attr_tpo, _ = model.forward_attr(x_tpo, hg_tpo)
                loss_attr = (loss_attr_sem + loss_attr_tpo)/2
                weight_attr = attr
            else:
                loss_attr = 0
                weight_attr = 0
            loss = loss_attr * weight_attr + loss_cl * weight_cl
            losses.append(loss.item())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        scheduler.step()
        loss_epoch = sum(losses) / len(losses)
        logger.info(f"# Epoch {epoch+1}: train_loss: {loss_epoch:.4f}")
        if loss_epoch < best_loss:
            best_loss = loss_epoch
            best_model = deepcopy(model)
        last_model = deepcopy(model)
        
    return best_model, last_model



def compute_specificity(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    specificity = tn / (tn + fp)
    return specificity



def graph_classification_evaluation(_fold_index, model, preprocessed_data, num_classes,
                                    lr_f, weight_decay_f, max_epoch_f, device,
                                    train_mask, val_mask, label_tensor, logger, linear_prob=True):
    model = model.to(device)
    model.eval()
    hg_emb_list = []

    with torch.no_grad():
        for i, (x_sem, x_tpo, hg_sem, hg_tpo, y) in enumerate(preprocessed_data):
            x_sem = x_sem.to(device)
            hg_sem = hg_sem.to(device)
            x_tpo = x_tpo.to(device)
            hg_tpo = hg_tpo.to(device)
            node_embs_sem = model.embed(x_sem, hg_sem)
            node_embs_tpo = model.embed(x_tpo, hg_tpo)
            graph_feature = torch.cat((node_embs_sem, node_embs_tpo), dim=1)
            graph_emb = graph_feature.view(-1)
            graph_emb = graph_emb.unsqueeze(0)
            hg_emb_list.append(graph_emb)

        all_hg_emb = torch.cat(hg_emb_list, dim=0)

    labels = label_tensor.to(device)
    train_mask = train_mask.to(device)
    val_mask = val_mask.to(device)

    metric_dict = mlp_tune(
        all_hg_emb, max_epoch_f, num_classes, lr_f, weight_decay_f,
        device, train_mask, val_mask, labels, logger
    )
    return metric_dict


def mlp_tune(
        all_hg_emb, max_epoch, num_classes, lr_f, weight_decay_f,
        device, train_mask, val_mask, labels, logger):

    all_hg_emb = all_hg_emb.to(device)
    labels = labels.to(device)
    labels = labels.long()
    train_mask = train_mask.to(device)
    val_mask = val_mask.to(device)

    best_val_acc = 0
    best_val_epoch = 0
    best_model = None
    best_val_recall = 0
    best_val_precision = 0
    best_val_f1 = 0
    best_val_auc = 0
    best_val_specificity = 0



    classifier = MLPClassifier(all_hg_emb.shape[1], num_classes)
    num_finetune_params = [p.numel() for p in classifier.parameters() if p.requires_grad]
    logger.info(f"num parameters for fine tuning: {sum(num_finetune_params)}")

    classifier.to(device)
    optimizer_f = create_optimizer("adam", classifier, lr_f, weight_decay_f)

    epoch_iter = tqdm(range(max_epoch))
    for epoch in epoch_iter:
        classifier.train()
        out = classifier(all_hg_emb[train_mask], None)
        loss = F.cross_entropy(out, labels[train_mask])
        optimizer_f.zero_grad()
        loss.backward()
        optimizer_f.step()

        with torch.no_grad():
            classifier.eval()
            pred = classifier(all_hg_emb, None)
            pred_labels = pred.argmax(dim=1)

            val_pred = pred[val_mask]
            val_true = labels[val_mask]
            val_pred_labels = val_pred.argmax(dim=1)

            val_acc = accuracy_score(val_true.cpu(), val_pred_labels.cpu())
            val_loss = F.cross_entropy(val_pred, val_true)
            val_recall = recall_score(val_true.cpu(), val_pred_labels.cpu(), average='macro', zero_division=0)
            val_precision = precision_score(val_true.cpu(), val_pred_labels.cpu(), average='macro', zero_division=0)
            val_f1 = f1_score(val_true.cpu(), val_pred_labels.cpu(), average='macro', zero_division=0)
            try:
                val_auc = roc_auc_score(val_true.cpu(), F.softmax(val_pred, dim=1)[:, 1].cpu(), multi_class='ovr')
            except ValueError:
                val_auc = 0.0
            val_specificity = compute_specificity(val_true.cpu(), val_pred_labels.cpu())


        epoch_iter.set_description(
            f"# Epoch: {epoch}, train_loss:{loss.item(): .4f}, val_loss:{val_loss.item(): .4f}, "
            f"val_acc:{val_acc:.4f}, val_recall:{val_recall:.4f}, val_precision:{val_precision:.4f}, "
            f"val_f1:{val_f1:.4f}, val_auc:{val_auc:.4f}"
        )

        # Set accuracy as the main metric to select the best model. Also can use other metrics like F1, AUC, etc. as the main metric.
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_val_epoch = epoch
            best_model = deepcopy(classifier)
            best_val_recall = val_recall
            best_val_precision = val_precision
            best_val_f1 = val_f1
            best_val_auc = val_auc
            best_val_specificity = val_specificity
        elif val_acc == best_val_acc:
            best_val_recall = max(val_recall, best_val_recall)
            best_val_precision = max(val_precision, best_val_precision)
            best_val_f1 = max(val_f1, best_val_f1)
            best_val_auc = max(val_auc, best_val_auc)
            best_val_specificity = max(val_specificity, best_val_specificity)


    logger.info(f"--- Best Val Results ---")
    logger.info(f"Val Accuracy: {best_val_acc:.4f}")
    logger.info(f"Val Recall (Sensitivity): {best_val_recall:.4f}")
    logger.info(f"Val Specificity: {best_val_specificity:.4f}")
    logger.info(f"Val Precision: {best_val_precision:.4f}")
    logger.info(f"Val F1 Score: {best_val_f1:.4f}")
    logger.info(f"Val AUC: {best_val_auc:.4f}")
    logger.info(f"Best epoch {best_val_epoch}")

    return {
        "test_acc": best_val_acc,
        "test_recall": best_val_recall,
        "test_precision": best_val_precision,
        "test_f1": best_val_f1,
        "test_auc": best_val_auc,
        "test_specificity": best_val_specificity,
        "best_val_acc": best_val_acc,
        "best_val_epoch": best_val_epoch

    }


def create_optimizer(opt, model, lr, weight_decay, get_num_layer=None, get_layer_scale=None):
    opt_lower = opt.lower()
    parameters = model.parameters()
    opt_args = dict(lr=lr, weight_decay=weight_decay)
    opt_split = opt_lower.split("_")
    opt_lower = opt_split[-1]
    if opt_lower == "adam":
        optimizer = optim.Adam(parameters, **opt_args)
    elif opt_lower == "adamw":
        optimizer = optim.AdamW(parameters, **opt_args)
    elif opt_lower == "adadelta":
        optimizer = optim.Adadelta(parameters, **opt_args)
    elif opt_lower == "radam":
        optimizer = optim.RAdam(parameters, **opt_args)
    elif opt_lower == "sgd":
        opt_args["momentum"] = 0.9
        return optim.SGD(parameters, **opt_args)
    else:
        assert False and "Invalid optimizer"

    return optimizer
