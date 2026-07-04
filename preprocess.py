"""
preprocess_mlp.py
-----------------
Pré-processamento dos dados para o MLP baseline.
Mesma lógica de features/rótulos do preprocess_stacked.py,
mas gera um tensor 2D flat (N_amostras, 19_features) — sem estrutura de grafo.
Saída: work_dir/dataset_mlp.pt
"""

import numpy as np
import pandas as pd
import torch
import natsort
import os
import sys
import time
import errno
from torch.utils.data import TensorDataset
from sklearn import preprocessing

torch.manual_seed(101)
np.random.seed(101)

start_time = time.time()

# ── Normalização Min-Max ─────────────────────────────────────────────────────
def Norm(Data):
    x = Data.values
    scaler = preprocessing.MinMaxScaler()
    x_scaled = scaler.fit_transform(x)
    return pd.DataFrame(x_scaled)

# ── Paths ─────────────────────────────────────────────────────────────────────
absolutepath  = os.path.abspath(__file__)
fileDirectory = os.path.dirname(absolutepath)
newPath       = os.path.join(fileDirectory, 'Original_Data')
folderPath    = os.path.join(fileDirectory, 'work_dir')

print(f'fileDirectory = {fileDirectory}')
print(f'Original_Data = {newPath}')
print(f'work_dir      = {folderPath}')

if not os.path.exists(newPath):
    print(f'Erro: diretório não encontrado: {newPath}')
    sys.exit(1)

os.makedirs(folderPath, exist_ok=True)

# ── Lista de arquivos CSV ─────────────────────────────────────────────────────
namelist = sorted([n for n in os.listdir(newPath) if n.startswith('csv-')])
namelist = natsort.natsorted(namelist)
print(f'Arquivos encontrados: {namelist}')

# ── Listas para acumular dados ────────────────────────────────────────────────
all_X = []
all_Y = []

Header_p  = ['P2','P3','P4','P5','P6','P7','P8','P9','P10',
             'P11','P12','P13','P14','P15','P16','P17','P18','P19','P20']
Header_Lb = ['Lb_21','Lb_22','Lb_23','Lb_24','Lb_25','Lb_26','Lb_27',
             'Lb_28','Lb_29','Lb_30','Lb_31','Lb_32','Lb_33','Lb_34',
             'Lb_35','Lb_36','Lb_37','Lb_38']
Header    = Header_p + Header_Lb

# Colunas a selecionar (mesmas do preprocess_stacked.py)
pa, pb = 20, 39
la, lb = 115, 133

for filename in namelist:
    csvPath = os.path.join(newPath, filename)
    print(f'\nProcessando: {filename}')

    try:
        df = pd.read_csv(csvPath, header=None, index_col=None).iloc[:, np.r_[pa:pb, la:lb]]
    except Exception as e:
        print(f'  Erro ao ler {filename}: {e}')
        continue

    data = df.copy()
    data.columns = Header

    # ── Diferenças relativas ao nó P2 (mesma lógica do preprocess_stacked.py) ──
    for col in ['P3','P4','P5','P6','P7','P8','P9','P10',
                'P11','P12','P13','P14','P15','P16','P17','P18','P19','P20']:
        data[col] = data[col] - data['P2']

    # ── Normalização ──────────────────────────────────────────────────────────
    data_norm = Norm(data[Header_p])
    data_norm.columns = Header_p

    # ── Rótulos (mesma codificação do preprocess_stacked.py) ──────────────────
    label_map = {
        'Lb_21': 1,  'Lb_22': 2,  'Lb_23': 3,  'Lb_24': 8,
        'Lb_25': 9,  'Lb_26': 4,  'Lb_27': 10, 'Lb_28': 11,
        'Lb_29': 12, 'Lb_30': 5,  'Lb_31': 13, 'Lb_32': 14,
        'Lb_33': 6,  'Lb_34': 18, 'Lb_35': 17, 'Lb_36': 7,
        'Lb_37': 16, 'Lb_38': 5,
    }
    labels = pd.Series(0, index=data.index)
    for col, val in label_map.items():
        labels[data[col] == 1] = val
    # Amostras sem nenhum rótulo ativo → classe 0
    no_label = (data[Header_Lb].values.sum(axis=1) == 0)
    labels[no_label] = 0

    # ── Monta feature matrix flat: (N, 19) ────────────────────────────────────
    # Ordem dos nós idêntica ao preprocess_stacked.py
    node_cols = ['P2','P14','P15','P16','P17','P18','P19','P20',
                 'P3','P4','P5','P6','P7','P8','P9','P10','P11','P12','P13']
    X = data_norm[node_cols].to_numpy(dtype=np.float32)   # (N, 19)
    Y = labels.to_numpy(dtype=np.int64)                   # (N,)

    all_X.append(X)
    all_Y.append(Y)
    print(f'  → {X.shape[0]} amostras, {X.shape[1]} features')

# ── Concatena e salva ─────────────────────────────────────────────────────────
if not all_X:
    print('Nenhum dado processado. Verifique os arquivos CSV.')
    sys.exit(1)

X_all = np.vstack(all_X)                          # (N_total, 19)
Y_all = np.concatenate(all_Y)                     # (N_total,)

# Remapeia rótulos para intervalo contínuo [0, num_classes-1]
classes     = sorted(np.unique(Y_all).tolist())
class_map   = {c: i for i, c in enumerate(classes)}
Y_remapped  = np.array([class_map[y] for y in Y_all], dtype=np.int64)
num_classes = len(classes)

print(f'\nTotal de amostras : {X_all.shape[0]}')
print(f'Features por amostra: {X_all.shape[1]}')
print(f'Classes originais : {classes}')
print(f'Num classes (remapeadas): {num_classes}')

X_tensor = torch.from_numpy(X_all)                        # float32
Y_tensor = torch.from_numpy(Y_remapped)                   # int64 (LongTensor)

dataset = TensorDataset(X_tensor, Y_tensor)

save_path = os.path.join(folderPath, 'dataset_mlp.pt')
torch.save({'dataset': dataset, 'num_classes': num_classes, 'class_map': class_map},
           save_path)

print(f'\nDataset MLP salvo em: {save_path}')
print(f'Tempo total: {round(time.time() - start_time, 2)} s')
