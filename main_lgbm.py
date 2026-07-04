"""
main_lgbm.py
------------
Treinamento de LightGBM como baseline para comparação com modelos de grafos, MLP, RF, SVM e XGBoost.
Mesmo protocolo: 5 repetições × KFold (k=5).
Salva data_to_Mconf_LGBM_treino_{N}.pt em work_dir/ no mesmo formato dos demais modelos
— o tabela_resultados.py já o inclui automaticamente na tabela comparativa.

Pré-requisito: rodar preprocess.py antes para gerar work_dir/dataset_mlp.pt
Instalação:    pip install lightgbm
"""

import torch
import numpy as np
import os
import time
import pickle
import random
import argparse
from datetime import datetime
import lightgbm as lgb
from sklearn.model_selection import KFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

start_time = time.time()

# ── Reprodutibilidade ─────────────────────────────────────────────────────────
random.seed(42)
np.random.seed(42)

now     = datetime.now()
d_print = now.strftime('%d%m_%H%M')
print(d_print)
print(f'LightGBM version: {lgb.__version__}')

# ── Argumentos ────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description='LightGBM baseline')
parser.add_argument('--k',              type=int,   default=5,    help='Número de folds')
parser.add_argument('--n_estimators',   type=int,   default=300,  help='Número de árvores (boosting rounds)')
parser.add_argument('--num_leaves',     type=int,   default=31,   help='Número máximo de folhas por árvore')
parser.add_argument('--learning_rate',  type=float, default=0.05, help='Taxa de aprendizado')
parser.add_argument('--max_depth',      type=int,   default=-1,   help='Profundidade máxima (-1=ilimitada)')
parser.add_argument('--n_jobs',         type=int,   default=-1,   help='CPUs paralelas (-1=todos)')
args = parser.parse_args()

# ── Paths ─────────────────────────────────────────────────────────────────────
absolutepath  = os.path.abspath(__file__)
fileDirectory = os.path.dirname(absolutepath)
folderPath    = os.path.join(fileDirectory, 'work_dir')
folderPath2   = os.path.join(fileDirectory, 'work_dir2')
os.makedirs(folderPath2, exist_ok=True)
os.makedirs(os.path.join(fileDirectory, 'results'), exist_ok=True)

# ── Carrega dataset (gerado pelo preprocess.py) ───────────────────────────────
dataset_path = os.path.join(folderPath, 'dataset_mlp.pt')
print(f'Carregando: {dataset_path}')
saved       = torch.load(dataset_path, weights_only=False)
dataset     = saved['dataset']
num_classes = saved['num_classes']

# Extrai tensores como arrays numpy
X_all = dataset.tensors[0].numpy()   # (N, 19) float32
Y_all = dataset.tensors[1].numpy()   # (N,)    int64

print(f'Amostras: {X_all.shape[0]}  |  Features: {X_all.shape[1]}  |  Classes: {num_classes}')
print(f'Configuração LGBM: n_estimators={args.n_estimators}, num_leaves={args.num_leaves}, '
      f'lr={args.learning_rate}, max_depth={args.max_depth}')

MODEL_NAME = 'LGBM'

# ── Treinamento principal: 5 repetições ──────────────────────────────────────
NUM_TREINOS = 5
k           = args.k

for treino_num in range(1, NUM_TREINOS + 1):
    print(f'\n========== TREINAMENTO {treino_num}/{NUM_TREINOS} ==========')

    splits     = KFold(n_splits=k, shuffle=True, random_state=treino_num * 10)
    RESULT     = {'results': []}
    foldperf   = {}
    folderconf = {}

    for fold, (train_idx, val_idx) in enumerate(splits.split(np.arange(len(X_all)))):

        X_train, Y_train = X_all[train_idx], Y_all[train_idx]
        X_val,   Y_val   = X_all[val_idx],   Y_all[val_idx]

        # ── Treinamento ───────────────────────────────────────────────────────
        model = lgb.LGBMClassifier(
            n_estimators  = args.n_estimators,
            num_leaves     = args.num_leaves,
            learning_rate  = args.learning_rate,
            max_depth      = args.max_depth,
            objective      = 'multiclass',
            num_class      = num_classes,
            random_state   = treino_num * 10 + fold,
            n_jobs         = args.n_jobs,
            verbose        = -1,          # silencia logs internos do LightGBM
        )
        model.fit(
            X_train, Y_train,
            eval_set        = [(X_val, Y_val)],
            callbacks       = [lgb.early_stopping(stopping_rounds=30, verbose=False),
                               lgb.log_evaluation(period=-1)],  # sem output por epoch
        )

        # ── Predições ─────────────────────────────────────────────────────────
        train_pred  = model.predict(X_train).tolist()
        train_label = Y_train.tolist()
        val_pred    = model.predict(X_val).tolist()
        val_label   = Y_val.tolist()

        # ── Métricas do fold ──────────────────────────────────────────────────
        tr_acc = accuracy_score(train_label, train_pred)
        vl_acc = accuracy_score(val_label,   val_pred)

        best_iter = model.best_iteration_ if model.best_iteration_ else args.n_estimators
        print(f'  [Treino {treino_num} | Fold {fold+1}/{k}] '
              f'Train Acc: {tr_acc*100:.2f}%  Val Acc: {vl_acc*100:.2f}%  '
              f'(melhor iteração: {best_iter}/{args.n_estimators})')

        # ── Salva no formato compatível com tabela_resultados.py ──────────────
        # A lista tem apenas 1 elemento (sem epochs), mas [-1] continua funcionando
        history = {
            'train_loss': [0.0],  # LGBM não expõe loss por fold diretamente
            'val_loss':   [0.0],
            'train_acc':  [tr_acc * 100],
            'val_acc':    [vl_acc * 100],
        }
        data_conf = {
            'train_pred': [train_pred],
            'train_corr': [train_label],
            'val_pred':   [val_pred],
            'val_corr':   [val_label],
        }

        foldperf[f'fold{fold+1}']   = history
        folderconf[f'fold{fold+1}'] = data_conf

    # ── Salva folderconf (mesmo formato dos outros modelos) ───────────────────
    torch.save(folderconf,
               os.path.join(folderPath, f'data_to_Mconf_{MODEL_NAME}_treino_{treino_num}.pt'))

    # ── Métricas finais ───────────────────────────────────────────────────────
    final_pred, final_label = [], []
    for f in range(1, k + 1):
        final_pred.extend (folderconf[f'fold{f}']['val_pred'][-1])
        final_label.extend(folderconf[f'fold{f}']['val_corr'][-1])

    final_pred  = np.array(final_pred,  dtype=int)
    final_label = np.array(final_label, dtype=int)

    acc  = accuracy_score (final_label, final_pred)
    prec = precision_score(final_label, final_pred, average='macro', zero_division=0)
    rec  = recall_score   (final_label, final_pred, average='macro', zero_division=0)
    f1   = f1_score       (final_label, final_pred, average='macro', zero_division=0)

    print(f'\nMÉTRICAS FINAIS — Treino {treino_num}:')
    print(f'  Acurácia:  {acc*100:.2f}%')
    print(f'  Precisão:  {prec*100:.2f}%')
    print(f'  Recall:    {rec*100:.2f}%')
    print(f'  F1-Score:  {f1*100:.2f}%')

    RESULT['results'].append(foldperf)

    pkl_path = os.path.join(fileDirectory, 'results',
                            f'file_{MODEL_NAME}_treino_{treino_num}.pkl')
    with open(pkl_path, 'wb') as fp:
        pickle.dump(RESULT, fp)
    print(f'Resultado salvo em: {pkl_path}')

print('\nFINISH !!!')
print(f'Tempo total: {time.time() - start_time:.2f} s')
