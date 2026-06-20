#!/usr/bin/env bash
set -euo pipefail

export BRAINMHSL_DATA_ROOT="${BRAINMHSL_DATA_ROOT:-./data}"

if [[ ! -f "hypergraph/hyperedges/ADMCI/ADMCI_functional_sparse_lambda_0.01.json" || ! -f "hypergraph/hyperedges/ADMCI/ADMCI_structural_adjacency.json" ]]; then
  python build_hyperedges.py --dataset ADMCI --types functional-sparse structural-adjacency --lambda-value 0.01
fi

python train.py \
  --dataset_name ADMCI \
  --device "${DEVICE:-cuda:0}" \
  --k_fold 5 \
  --loss_fn sce \
  --replace_rate 0.05 \
  --mask_rate 0.5 \
  --num_hidden 512 \
  --lr 0.0001 \
  --max_epoch 150 \
  --weight_decay 0 \
  --lr_f 0.1 \
  --max_epoch_f 1000 \
  --weight_decay_f 0.01 \
  --encoder_type hgnnp \
  --decoder_type hgnnp \
  --dropout 0.3 \
  --optim_type adam \
  --cl 1 \
  --attr 2 \
  --wasserstein_lambda 0.2 \
  --aug_ratio_strong 0.5 \
  --aug_ratio_thin 0.2 \
  --edge_construction_lambda 0.01 \
  --edge_construction_k 6 \
  --log_dir logs \
  --comment brainmhsl_admci
