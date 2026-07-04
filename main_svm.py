"""
main_svm.py
-----------
Treinamento de SVM como baseline para comparação com modelos de grafos.
Mesmo protocolo: 5 repetições × KFold (k=5).
Salva data_to_Mconf_SVM_treino_{N}.pt em work_dir/ no mesmo formato dos demais
— o tabela_resultados.py já o inclui automaticamente na tabela comparativa.

ATENÇÃO: SVM com kernel RBF pode ser LENTO em datasets grandes (>50k amostras).
Se demorar demais, reduza o dataset com --max_samples ou use kernel='linear'.

Pré-requisito: rodar preprocess_mlp.py antes para gerar work_dir/dataset_mlp.pt
"""

import torch
import numpy as np
import os
import time
import pickle
import random
import argparse
from datetime import datetime
from sklearn.svm import SVC
from sklearn.model_selection import KFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

start_time = time.time()

# ── Reprodutibilidade ─────────────────────────────────────────────────────────
random.seed(42)
np.random.seed(42)

now     = datetime.now()
d_print = now.strftime('%d%m_%H%M')
print(d_print)

# ── Argumentos ────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description='SVM baseline')
parser.add_argument('--k',           type=int,   default=5,      help='Número de folds')
parser.add_argument('--kernel',      type=str,   default='rbf',  help='Kernel SVM: rbf | linear | poly')
parser.add_argument('--C',           type=float, default=1.0,    help='Regularização C')
parser.add_argument('--max_samples', type=int,   default=50000,
                    help='Máx amostras por fold para limitar tempo (0=sem limite)')
args = parser.parse_args()

# ── Paths ─────────────────────────────────────────────────────────────────────
absolutepath  = os.path.abspath(__file__)
fileDirectory = os.path.dirname(absolutepath)
folderPath    = os.path.join(fileDirectory, 'work_dir')
folderPath2   = os.path.join(fileDirectory, 'work_dir2')
os.makedirs(folderPath2, exist_ok=True)
os.makedirs(os.path.join(fileDirectory, 'results'), exist_ok=True)

# ── Carrega dataset ───────────────────────────────────────────────────────────
dataset_path = os.path.join(folderPath, 'dataset_mlp.pt')
print(f'Carregando: {dataset_path}')
saved       = torch.load(dataset_path, weights_only=False)
dataset     = saved['dataset']
num_classes = saved['num_classes']

X_all = dataset.tensors[0].numpy()   # (N, 19) float32
Y_all = dataset.tensors[1].numpy()   # (N,)    int64

print(f'Amostras totais: {X_all.shape[0]}  |  Features: {X_all.shape[1]}  |  Classes: {num_classes}')
if args.max_samples > 0:
    print(f'Limitando a {args.max_samples} amostras por fold de treino (SVM é O(n²))')

MODEL_NAME = 'SVM'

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

        X_train_full, Y_train_full = X_all[train_idx], Y_all[train_idx]
        X_val,        Y_val        = X_all[val_idx],   Y_all[val_idx]

        # Subsampling de treino para viabilizar o SVM em datasets grandes
        if args.max_samples > 0 and len(X_train_full) > args.max_samples:
            rng  = np.random.default_rng(treino_num * 100 + fold)
            idx  = rng.choice(len(X_train_full), size=args.max_samples, replace=False)
            X_train = X_train_full[idx]
            Y_train = Y_train_full[idx]
        else:
            X_train = X_train_full
            Y_train = Y_train_full

        print(f'  [Treino {treino_num} | Fold {fold+1}/{k}] '
              f'Treinando SVM (kernel={args.kernel}, C={args.C}) '
              f'em {len(X_train)} amostras...', flush=True)

        t0  = time.time()
        svm = SVC(kernel=args.kernel, C=args.C, decision_function_shape='ovr',
                  random_state=treino_num * 10 + fold)
        svm.fit(X_train, Y_train)
        elapsed = time.time() - t0

        # ── Predições ─────────────────────────────────────────────────────────
        train_pred  = svm.predict(X_train).tolist()
        train_label = Y_train.tolist()
        val_pred    = svm.predict(X_val).tolist()
        val_label   = Y_val.tolist()

        # ── Métricas do fold ──────────────────────────────────────────────────
        tr_acc = accuracy_score(train_label, train_pred)
        vl_acc = accuracy_score(val_label,   val_pred)

        print(f'  → Concluído em {elapsed:.1f}s | '
              f'Train Acc: {tr_acc*100:.2f}%  Val Acc: {vl_acc*100:.2f}%')

        # ── Salva no formato compatível com tabela_resultados.py ──────────────
        history = {
            'train_loss': [0.0],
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

    # ── Salva folderconf ──────────────────────────────────────────────────────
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
