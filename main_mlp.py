"""
main_mlp.py
-----------
Treinamento de MLP baseline para comparação com modelos de grafos.
Mesmo protocolo do main0523rev1.py: 5 repetições × KFold (k=5).
Salva data_to_Mconf_MLP_treino_{N}.pt em work_dir/ no mesmo formato
dos demais modelos — o tabela_resultados.py já o inclui automaticamente.
"""

import torch
import torch.nn as nn
import numpy as np
import os
import time
import pickle
import random
import argparse
from datetime import datetime
from sklearn.model_selection import KFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from torch.utils.data import DataLoader, SubsetRandomSampler

print(torch.__version__)
start_time = time.time()

# ── Reprodutibilidade ─────────────────────────────────────────────────────────
random.seed(42)
torch.manual_seed(42)
np.random.seed(42)
torch.backends.cudnn.deterministic = True

now     = datetime.now()
d_print = now.strftime('%d%m_%H%M')
print(d_print)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'device: {device}')

# ── Argumentos ────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description='MLP baseline')
parser.add_argument('--n_epochs',   type=int, default=50,  help='Épocas')
parser.add_argument('--batch_size', type=int, default=300, help='Batch size')
parser.add_argument('--k',          type=int, default=5,   help='Folds')
parser.add_argument('--hidden',     type=int, default=256, help='Neurônios camada oculta')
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
print(f'Amostras: {len(dataset)}  |  Classes: {num_classes}')

MODEL_NAME = 'MLP'

# ── Arquitetura MLP ───────────────────────────────────────────────────────────
class MLPModel(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, num_classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def forward(self, x):
        return self.net(x.float())

def create_model():
    return MLPModel(input_dim=19, hidden_dim=args.hidden, num_classes=num_classes).to(device)

model = create_model()
print('Modelo MLP:')
print(model)

# ── Funções de treino / validação ─────────────────────────────────────────────
def train_epoch(model, loader, loss_fn, optimizer):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    all_pred, all_label = [], []
    num_batches = 0

    for X, label in loader:
        X, label = X.to(device), label.to(device)
        Y = model(X)
        loss = loss_fn(Y, label)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        preds = Y.argmax(-1)
        total_loss += loss.item()
        correct    += (preds == label).sum().item()
        total      += len(label)
        num_batches += 1
        all_pred.extend(preds.cpu().tolist())
        all_label.extend(label.cpu().tolist())

    avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
    acc      = correct / total if total > 0 else 0.0
    return avg_loss, acc, all_pred, all_label


def val_epoch(model, loader, loss_fn):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_pred, all_label = [], []
    num_batches = 0

    with torch.no_grad():
        for X, label in loader:
            X, label = X.to(device), label.to(device)
            Y = model(X)
            loss = loss_fn(Y, label)

            preds = Y.argmax(-1)
            total_loss += loss.item()
            correct    += (preds == label).sum().item()
            total      += len(label)
            num_batches += 1
            all_pred.extend(preds.cpu().tolist())
            all_label.extend(label.cpu().tolist())

    avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
    acc      = correct / total if total > 0 else 0.0
    return avg_loss, acc, all_pred, all_label

# ── Treinamento principal: 5 repetições ──────────────────────────────────────
if __name__ == '__main__':
    NUM_TREINOS = 5
    k           = args.k
    num_epochs  = args.n_epochs
    batch_size  = args.batch_size

    for treino_num in range(1, NUM_TREINOS + 1):
        print(f'\n========== TREINAMENTO {treino_num}/{NUM_TREINOS} ==========')

        splits     = KFold(n_splits=k, shuffle=True, random_state=treino_num * 10)
        RESULT     = {'results': []}
        foldperf   = {}
        folderconf = {}

        for fold, (train_idx, val_idx) in enumerate(splits.split(np.arange(len(dataset)))):

            train_loader = DataLoader(dataset, batch_size=batch_size,
                                      sampler=SubsetRandomSampler(train_idx))
            val_loader   = DataLoader(dataset, batch_size=batch_size,
                                      sampler=SubsetRandomSampler(val_idx))

            model     = create_model()
            criterion = nn.CrossEntropyLoss()
            optimizer = torch.optim.Adam(model.parameters())

            best_val_acc   = -1.0
            best_model_st  = None
            best_optim_st  = None
            best_epoch     = 0

            history   = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
            data_conf = {'train_pred': [], 'train_corr': [], 'val_pred': [], 'val_corr': []}

            for epoch in range(num_epochs):
                tr_loss, tr_acc, tr_pred, tr_label = train_epoch(model, train_loader, criterion, optimizer)
                vl_loss, vl_acc, vl_pred, vl_label = val_epoch  (model, val_loader,   criterion)

                history['train_loss'].append(tr_loss)
                history['val_loss'].append(vl_loss)
                history['train_acc'].append(tr_acc * 100)
                history['val_acc'].append(vl_acc   * 100)

                data_conf['train_pred'].append(tr_pred)
                data_conf['train_corr'].append(tr_label)
                data_conf['val_pred'].append(vl_pred)
                data_conf['val_corr'].append(vl_label)

                if vl_acc > best_val_acc:
                    best_val_acc  = vl_acc
                    best_model_st = {k_: v.cpu().clone() for k_, v in model.state_dict().items()}
                    best_optim_st = optimizer.state_dict()
                    best_epoch    = epoch + 1

                if (epoch + 1) % 10 == 0 or epoch == 0:
                    print(f'  [Treino {treino_num} | Fold {fold+1}/{k} | Epoch {epoch+1:>3}/{num_epochs}] '
                          f'Train Loss: {tr_loss:.4f}  Val Loss: {vl_loss:.4f}  '
                          f'Train Acc: {tr_acc*100:.2f}%  Val Acc: {vl_acc*100:.2f}%')

            foldperf[f'fold{fold+1}']   = history
            folderconf[f'fold{fold+1}'] = data_conf

            print(f'  >> Fold {fold+1}/{k} concluído — '
                  f'Val Acc: {vl_acc*100:.2f}%  (melhor: {best_val_acc*100:.2f}% @ epoch {best_epoch})')

        # ── Checkpoint ───────────────────────────────────────────────────────
        checkpoint = {
            'epoch':        best_epoch,
            'model_state':  best_model_st,
            'optim_state':  best_optim_st,
            'best_val_acc': best_val_acc,
        }
        torch.save(checkpoint,
                   os.path.join(folderPath2, f'checkpoint_{MODEL_NAME}_treino_{treino_num}.pth'))

        # ── Salva folderconf (mesmo formato dos outros modelos) ───────────────
        torch.save(folderconf,
                   os.path.join(folderPath, f'data_to_Mconf_{MODEL_NAME}_treino_{treino_num}.pt'))

        # ── Métricas finais (último epoch de cada fold) ───────────────────────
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

    # Pesos do modelo (último treino)
    pth_path = os.path.join(folderPath2, f'modelo_{MODEL_NAME}_final.pth')
    torch.save(model.state_dict(), pth_path)
    print(f'Pesos salvos em: {pth_path}')

    print(f'Tempo total: {time.time() - start_time:.2f} s')
