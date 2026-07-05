# Estudo Comparativo de Modelos Clássicos de Aprendizado de Máquina para Localização de Vazamentos em Redes de Distribuição de Água

Repositório de código e dados do artigo submetido ao **CBA 2026** (Congresso Brasileiro de Automática), que avalia seis modelos clássicos de aprendizado de máquina — **SVM, MLP, KNN, Random Forest, XGBoost e LightGBM** — para detecção e localização de vazamentos em Redes de Distribuição de Água (RDAs), usando dados simulados no **EPANET**.

📄 Artigo completo: [`Artigo_CBA_2026.pdf`](./Artigo_CBA_2026.pdf)

## Autores

| Autor | Instituição | E-mail |
|---|---|---|
| Weliton C. Rodrigues | UNESP – Instituto de Ciência e Tecnologia, Sorocaba, SP | weliton.rodrigues@unesp.br |
| Marcelo A. H. de Oliveira | UNESP – Instituto de Ciência e Tecnologia, Sorocaba, SP | marcelo.huber@unesp.br |
| Rodrigo P. Rolle | UNESP – Instituto de Ciência e Engenharia, Itapeva, SP | rodrigo.rolle@unesp.br |
| Eduardo P. Godoy | UNESP – Instituto de Ciência e Tecnologia, Sorocaba, SP | eduardo.godoy@unesp.br |

## Resumo do trabalho

A RDA estudada é um complexo residencial hipotético com 11 unidades consumidoras, modelado no EPANET, com 18 nós de vazamento possíveis (N21–N38) mais a classe "sem vazamento", totalizando **19 classes**. Cada modelo foi avaliado com validação cruzada *k*-fold (k=5) repetida 5 vezes (25 avaliações por modelo).

### Resultados obtidos (Acurácia média ± desvio padrão)

| Modelo | Acurácia (%) | Precisão (%) | Recall (%) | F1-Score (%) |
|---|---|---|---|---|
| **RF** | 95,73 ± 0,02 | 95,78 ± 0,02 | 95,75 ± 0,01 | 95,76 ± 0,02 |
| **KNN** | 95,07 ± 0,02 | 95,23 ± 0,02 | 95,10 ± 0,02 | 95,13 ± 0,02 |
| **LGBM** | 85,25 ± 0,04 | 85,87 ± 0,04 | 85,63 ± 0,03 | 85,55 ± 0,03 |
| **XGBoost** | 83,32 ± 0,03 | 84,12 ± 0,04 | 83,66 ± 0,03 | 83,63 ± 0,04 |
| **SVM** | 69,25 ± 0,08 | 75,33 ± 0,15 | 68,42 ± 0,14 | 69,82 ± 0,24 |
| **MLP** | 68,95 ± 0,38 | 72,64 ± 0,43 | 68,90 ± 0,36 | 68,43 ± 0,46 |

## Estrutura do repositório

```
CBA2026/
├── Artigo_CBA_2026.pdf              # Artigo completo (PDF)
├── Metricas.xlsx                     # Planilha de apoio com as métricas
├── Original_Data/                    # Dados brutos das simulações EPANET (rastreados via Git LFS)
│   ├── Mat-adj-com-junc-cena2.csv    # Matriz de adjacência da RDA simulada
│   └── csv-cena2-dist-x1-seed10-1900d-10min.csv   # Séries de pressão/vazamento (1900 dias simulados)
├── preprocess.py                     # Pré-processamento: gera work_dir/dataset_mlp.pt a partir do CSV bruto
├── main_svm.py                       # Treinamento/avaliação do SVM
├── main_knn.py                       # Treinamento/avaliação do KNN
├── main_rf.py                        # Treinamento/avaliação da Random Forest
├── main_xgb.py                       # Treinamento/avaliação do XGBoost
├── main_lgbm.py                      # Treinamento/avaliação do LightGBM
├── main_mlp.py                       # Treinamento/avaliação do MLP (PyTorch)
├── tabela_resultados.py              # Agrega os resultados de todos os modelos numa tabela final
├── resultados_tabela.csv             # Saída gerada pelo tabela_resultados.py
├── work_dir/                         # Tensores intermediários (dataset processado + métricas por treino/fold, rastreados via Git LFS)
├── work_dir2/                        # Checkpoints e pesos finais do MLP (.pth)
└── results/                          # Resultados brutos (.pkl) de cada treino, por modelo
```

## Requisitos

- **Python 3.10+** (testado com 3.12)
- **Git LFS** instalado (o repositório usa Git LFS para os arquivos `.csv` e `.pt`/`.pdf` grandes — sem ele, você vai baixar apenas *ponteiros* de texto no lugar dos dados reais)

### Instalando o Git LFS

```bash
# Windows (com winget) ou baixe em https://git-lfs.com
winget install GitHub.GitLFS

# Linux (Debian/Ubuntu)
sudo apt install git-lfs

# macOS
brew install git-lfs
```

Depois, uma única vez por máquina:

```bash
git lfs install
```

### Dependências Python

Crie um `requirements.txt` (ou use o fornecido neste repositório) com:

```
numpy
pandas
torch
scikit-learn
natsort
xgboost
lightgbm
```

Instale com:

```bash
pip install -r requirements.txt
```

> Se você tiver GPU NVIDIA e quiser acelerar o treinamento do MLP, instale a versão do PyTorch com suporte a CUDA seguindo as instruções em [pytorch.org/get-started](https://pytorch.org/get-started/locally/) antes de instalar os demais pacotes.

## Como executar

### 1. Clone o repositório (com Git LFS)

```bash
git clone https://github.com/RodriguesWeliton/CBA2026.git
cd CBA2026
```

Se você já tinha clonado sem o Git LFS instalado, rode `git lfs pull` dentro da pasta do repositório para baixar os arquivos reais no lugar dos ponteiros.

### 2. Instale as dependências

```bash
pip install -r requirements.txt
```

### 3. Pré-processe os dados

Gera o tensor `work_dir/dataset_mlp.pt` a partir dos CSVs brutos em `Original_Data/`:

```bash
python preprocess.py
```

### 4. Treine e avalie cada modelo

Cada script roda 5 repetições de validação cruzada *k*-fold (k=5) e salva os resultados em `work_dir/` e `results/`. Pode ser executado na ordem que preferir:

```bash
python main_svm.py
python main_knn.py
python main_rf.py
python main_xgb.py
python main_lgbm.py
python main_mlp.py
```

Todos aceitam parâmetros via linha de comando para ajustar hiperparâmetros. Os principais:

| Script | Parâmetros disponíveis (padrão) |
|---|---|
| `main_svm.py` | `--k` (5), `--kernel` (rbf), `--C` (1.0), `--max_samples` (50000) |
| `main_knn.py` | `--k` (5), `--n_neighbors` (5), `--weights` (distance), `--metric` (euclidean), `--n_jobs` (-1) |
| `main_rf.py` | `--k` (5), `--n_trees` (300), `--max_depth` (None), `--n_jobs` (-1) |
| `main_xgb.py` | `--k` (5), `--n_estimators` (300), `--max_depth` (6), `--lr` (0.1), `--n_jobs` (-1) |
| `main_lgbm.py` | `--k` (5), `--n_estimators` (300), `--num_leaves` (31), `--learning_rate` (0.05), `--max_depth` (-1), `--n_jobs` (-1) |
| `main_mlp.py` | `--n_epochs` (50), `--batch_size` (300), `--k` (5), `--hidden` (256) |

Exemplo, para rodar o SVM com kernel linear e mais amostras:

```bash
python main_svm.py --kernel linear --max_samples 100000
```

> **Nota sobre o SVM:** o kernel RBF pode ser lento em datasets grandes (>50 mil amostras). Se o treino demorar demais, reduza `--max_samples` ou use `--kernel linear`.

### 5. Gere a tabela comparativa final

Depois de rodar todos os modelos, agregue os resultados (lê tudo que estiver em `work_dir/`):

```bash
python tabela_resultados.py
```

Isso imprime no terminal a tabela de Média ± Desvio Padrão por modelo (a mesma exibida no artigo) e salva o resultado em `resultados_tabela.csv`.

## Reprodutibilidade

Todos os scripts fixam sementes aleatórias (`seed=42` ou `101`, conforme o script) para `numpy`, `random` e `torch`, garantindo resultados reprodutíveis entre execuções na mesma máquina/ambiente.

## Dados

Os dados brutos (`Original_Data/`) foram gerados via simulações hidráulicas no **EPANET**, usando o [EPANET-MATLAB Toolkit](https://github.com/OpenWaterAnalytics/EPANET-Matlab-Toolkit), seguindo o protocolo:

- 100 simulações sem vazamento;
- 100 simulações com vazamento contínuo em cada um dos 18 nós de vazamento (N21 a N38);
- Total: 1900 dias simulados, com medições a cada 10 minutos ao longo de 24h por dia.

## Citação

Se este trabalho for útil para sua pesquisa, por favor cite:

```bibtex
@inproceedings{rodrigues2026cba,
  author    = {Rodrigues, Weliton C. and Oliveira, Marcelo A. H. de and Rolle, Rodrigo P. and Godoy, Eduardo P.},
  title     = {Estudo Comparativo de Modelos Clássicos de Aprendizado de Máquina para Localização de Vazamentos em Redes de Distribuição de Água},
  booktitle = {Congresso Brasileiro de Automática (CBA)},
  year      = {2026}
}
```

## Trabalhos relacionados dos autores

- Rodrigues, Rolle e Godoy, "Detecção de vazamentos em redes hidráulicas utilizando Redes Neurais de Grafos", CBA 2022.
- Rolle, Rodrigues e Godoy, "Leveraging graph-based leak localization in water distribution networks", IEEE Metrology for Industry 4.0 & IoT, 2024.
