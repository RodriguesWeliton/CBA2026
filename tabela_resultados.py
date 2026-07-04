"""
tabela_resultados.py
--------------------
Lê todos os arquivos data_to_Mconf_<MODELO>_treino_<N>.pt em work_dir,
calcula as métricas de cada treino (média dos folds, último epoch),
e exibe uma tabela com Média ± Desvio Padrão por modelo.
"""

import os
import glob
import re
import torch
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# ── Configuração ────────────────────────────────────────────────────────────
base_dir = os.path.dirname(os.path.abspath(__file__))
work_dir = os.path.join(base_dir, 'work_dir')

# ── Descoberta automática dos arquivos disponíveis ───────────────────────────
pattern = os.path.join(work_dir, 'data_to_Mconf_*_treino_*.pt')
arquivos = sorted(glob.glob(pattern))

if not arquivos:
    raise FileNotFoundError(f'Nenhum arquivo encontrado em: {work_dir}')

# Agrupamento: { 'GraphSAGE_lstm': { 1: path, 2: path, ... }, ... }
modelos: dict[str, dict[int, str]] = {}
for path in arquivos:
    nome = os.path.basename(path)                      # data_to_Mconf_GraphSAGE_lstm_treino_1.pt
    m = re.match(r'data_to_Mconf_(.+)_treino_(\d+)\.pt', nome)
    if m:
        modelo, num = m.group(1), int(m.group(2))
        modelos.setdefault(modelo, {})[num] = path

# ── Função: métricas de um único treino (média dos folds) ───────────────────
def metricas_treino(path: str) -> dict:
    """Retorna dict com acuracia, precisao, recall, f1 (média dos folds)."""
    data_conf = torch.load(path, weights_only=False)

    acuracias, precisoes, recalls, f1_scores = [], [], [], []
    for fold_key in sorted(data_conf.keys()):
        fold      = data_conf[fold_key]
        val_pred  = np.array(fold['val_pred'][-1],  dtype=int)
        val_label = np.array(fold['val_corr'][-1], dtype=int)

        acuracias.append(accuracy_score(val_label, val_pred))
        precisoes.append(precision_score(val_label, val_pred, average='macro', zero_division=1))
        recalls.append(  recall_score  (val_label, val_pred, average='macro', zero_division=1))
        f1_scores.append(f1_score      (val_label, val_pred, average='macro', zero_division=1))

    return {
        'acuracia': np.mean(acuracias),
        'precisao': np.mean(precisoes),
        'recall':   np.mean(recalls),
        'f1':       np.mean(f1_scores),
    }

# ── Coleta de resultados por modelo ─────────────────────────────────────────
resultados: dict[str, dict[str, list]] = {}

for modelo, treinos in modelos.items():
    print(f'\nProcessando modelo: {modelo}')
    listas: dict[str, list] = {'acuracia': [], 'precisao': [], 'recall': [], 'f1': []}

    for num, path in sorted(treinos.items()):
        m = metricas_treino(path)
        print(f'  Treino {num}: Acurácia={m["acuracia"]*100:.2f}%  Precisão={m["precisao"]*100:.2f}%'
              f'  Recall={m["recall"]*100:.2f}%  F1={m["f1"]*100:.2f}%')
        for key in listas:
            listas[key].append(m[key])

    resultados[modelo] = listas

# ── Impressão da tabela ───────────────────────────────────────────────────────
col_w   = 22
metrics = ['acuracia', 'precisao', 'recall', 'f1']
headers = ['Acurácia', 'Precisão', 'Recall', 'F1-Score']

linha_sep = '+' + '+'.join(['-' * col_w] * (len(metrics) + 1)) + '+'

print('\n\n' + '=' * 80)
print(' TABELA DE RESULTADOS — Média ± Desvio Padrão (5 treinos × k folds)')
print('=' * 80)
print(linha_sep)
print('|' + 'Modelo'.center(col_w) + '|' +
      '|'.join(h.center(col_w) for h in headers) + '|')
print(linha_sep)

for modelo, listas in resultados.items():
    celulas = []
    for key in metrics:
        media = np.mean(listas[key])
        std   = np.std(listas[key])
        celulas.append(f'{media*100:.2f}% ± {std*100:.2f}%'.center(col_w))
    print('|' + modelo.center(col_w) + '|' + '|'.join(celulas) + '|')
    print(linha_sep)

# ── Exportação para CSV ───────────────────────────────────────────────────────
csv_path = os.path.join(base_dir, 'resultados_tabela.csv')
with open(csv_path, 'w', encoding='utf-8') as f:
    f.write('Modelo,Acuracia_media(%),Acuracia_std(%),Precisao_media(%),Precisao_std(%),'
            'Recall_media(%),Recall_std(%),F1_media(%),F1_std(%)\n')
    for modelo, listas in resultados.items():
        linha = [modelo]
        for key in metrics:
            linha += [f'{np.mean(listas[key])*100:.4f}', f'{np.std(listas[key])*100:.4f}']
        f.write(','.join(linha) + '\n')

print(f'\nResultados salvos em: {csv_path}')
