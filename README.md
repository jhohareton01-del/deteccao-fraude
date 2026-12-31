# Detecção de fraude em cartão de crédito

Treino e comparo modelos em Python para detectar fraude em transações reais de cartão de crédito, numa base em que só **0,17%** das transações são fraude. O projeto inteiro está no notebook [`deteccao_fraude.ipynb`](deteccao_fraude.ipynb), com as saídas salvas: tabelas, curvas e gráficos do SHAP.

**Resultado final (no teste, nunca usado nas escolhas):** Random Forest com `class_weight='balanced'` e limiar de decisão 0,3. Ele encontrou **70 das 95 fraudes**, com recall de **73,7%**, precisão de **93,3%** e F1 de **0,824**. O baseline (regressão logística) encontrou 56, com recall de 58,9%, precisão de 86,2% e F1 de 0,700.

## 1. O problema e por que o desbalanceamento muda a avaliação

A base tem 284.807 transações de cartões europeus, feitas em dois dias, com 492 fraudes. Ela é lida direto pelo link, sem baixar o arquivo:
`https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv`

| Coluna | Significado |
|---|---|
| `Time` | segundos desde a primeira transação |
| `V1` a `V28` | variáveis transformadas por PCA para proteger a privacidade |
| `Amount` | valor da transação |
| `Class` | 1 = fraude, 0 = normal |

**A acurácia engana.** Um "modelo" que responde "não é fraude" para tudo, sem aprender nada, tem **99,83% de acurácia e 0% de recall**: não encontra nenhuma fraude. Por isso, avalio só a classe fraude:

- **Recall:** das fraudes reais, quantas o modelo encontrou. Cada fraude perdida é prejuízo.
- **Precisão:** das transações marcadas como fraude, quantas eram mesmo fraude. Cada alarme falso é um cliente com a compra bloqueada.
- **F1:** equilibra as duas e só fica alto se ambas forem boas.

**A curva ROC também engana.** Na validação, a regressão logística balanceada teve a **maior** ROC-AUC (0,980), mesmo gerando **1.521 alarmes falsos**, porque eles são só 2,7% das 56 mil transações normais. A curva de precisão e recall mostra o problema, por isso é a que uso para comparar.

![Curva de precisão e recall](docs/curva_precisao_recall.png)

## 2. Preparação dos dados

1. **Duplicados:** removi 1.081 linhas idênticas, 19 delas fraudes, e restaram 473 fraudes. Sem isso, a mesma transação poderia cair no treino e no teste.
2. **Log do valor:** o `Amount` vai de 0 a 25.691, com mediana 22. Troquei a coluna por `Amount_log = np.log1p(Amount)`. Usei `log1p` porque ele funciona com valor 0, que existe na base.
3. **Divisão com `stratify`:** separei treino (60%), validação (20%) e teste (20%), todos com cerca de 0,167% de fraude:

   | Parte | Linhas | Fraudes |
   |---|---|---|
   | Treino | 170.235 | 284 |
   | Validação | 56.745 | 94 |
   | Teste | 56.746 | 95 |

4. **`StandardScaler`:** ajustado só no treino. A partir do passo 5, ele fica dentro de um `Pipeline` junto com o modelo, para não vazar informação na validação cruzada.
5. **Desbalanceamento:** tratei com peso na classe fraude (`class_weight='balanced'`, e `scale_pos_weight=598` no XGBoost). Também comparei undersampling, oversampling e SMOTE (seção 3).

## 3. Comparação entre os modelos

Métricas da classe fraude na **validação**, com o limiar padrão de 0,5:

| Modelo | Recall | Precisão | F1 | Fraudes pegas (de 94) | Alarmes falsos | Acurácia |
|---|---|---|---|---|---|---|
| Regressão logística (baseline) | 69,1% | 87,8% | 0,774 | 65 | 9 | 99,933% |
| Regressão logística (balanced) | 90,4% | 5,3% | 0,100 | 85 | 1.521 | 97,304% |
| Random Forest (balanced) | 80,9% | 95,0% | 0,874 | 76 | 4 | 99,961% |
| XGBoost (`scale_pos_weight`) | 85,1% | 88,9% | 0,870 | 80 | 10 | 99,958% |

A acurácia dos três melhores modelos fica entre 99,93% e 99,96%, mas o recall vai de 69% a 85%.

**`GridSearchCV` escolhendo pelo recall** (validação cruzada em 3 partes no treino):

- **Regressão logística:** a busca escolheu `class_weight='balanced'`, com 89,4% de recall e **5,4% de precisão**. O peso `{0: 1, 1: 10}` perde cerca de 10 pontos de recall e ganha cerca de 70 de precisão. Escolher só pelo recall leva a um modelo que acusa quase tudo.
- **XGBoost:** testei `max_depth` (3 e 5) e `scale_pos_weight` (1, 10 e 598). O peso total dá o maior recall, e aqui a perda de precisão é menor (83,8% de recall com 79,6% de precisão).

**Peso contra amostragem** (XGBoost, validação, limiar 0,5):

| Estratégia | Recall | Precisão | Alarmes falsos |
|---|---|---|---|
| Peso (`scale_pos_weight`) | 85,1% | 88,9% | 10 |
| Undersampling | 91,5% | 3,4% | 2.472 |
| Oversampling | 85,1% | 90,9% | 8 |
| SMOTE | 87,2% | 60,7% | 53 |

Mantive o peso. Ele dá praticamente o mesmo resultado do oversampling, sem aumentar a base nem criar dados artificiais.

## 4. Limiar de decisão e o que o SHAP mostrou

### Limiar: 0,3

O Random Forest é o modelo que mais ganha ao baixar o limiar: várias fraudes reais ficam com probabilidade entre 0,3 e 0,5, porque a fraude precisa da maioria dos votos das árvores para passar de 0,5. Na **validação**:

| Limiar | Recall | Precisão | F1 | Fraudes pegas | Alarmes falsos |
|---|---|---|---|---|---|
| 0,5 | 80,9% | 95,0% | 0,874 | 76 | 4 |
| **0,3** | **86,2%** | **94,2%** | **0,900** | **81** | **5** |
| 0,1 | 87,2% | 80,4% | 0,837 | 82 | 20 |

Descer de 0,5 para 0,3 pega **5 fraudes a mais por 1 alarme falso a mais**. Descer de 0,3 para 0,1 pega só 1 fraude a mais e gera 15 alarmes falsos a mais. O 0,3 teve o maior F1 entre todas as opções testadas.

![Precisão e recall por limiar](docs/limiar_random_forest.png)

### Resultado no teste

| | Baseline (RL, 0,5) | Final (RF, 0,3) |
|---|---|---|
| Fraudes pegas (de 95) | 56 | **70** |
| Recall | 58,9% | **73,7%** |
| Precisão | 86,2% | **93,3%** |
| F1 | 0,700 | **0,824** |
| Alarmes falsos (em 56.651 normais) | 9 | **5** |

O recall caiu de 86,2% na validação para 73,7% no teste. Isso é esperado: o modelo e o limiar foram escolhidos pela validação, e com 95 fraudes cada uma vale cerca de 1 ponto de recall. O teste ficou guardado justamente para dar essa estimativa honesta.

![Matriz de confusão no teste](docs/matriz_confusao_teste.png)

### SHAP

- **As variáveis que mais pesam:** V14, V12, V4, V3, V11, V10 e V17. É o mesmo grupo da importância do Random Forest, agora com a direção de cada uma:
  - **valores baixos** de V14, V12, V3, V10 e V17 empurram para fraude;
  - **valores altos** de V4 e V11 empurram para fraude.
- **A diferença nas médias:** nas fraudes, V14 fica em média em -6,0; nas normais, em 0,06.
- **O que quase não pesa:** `Time` e `Amount_log`.

![SHAP geral](docs/shap_geral.png)

**Uma fraude não detectada.** A probabilidade prevista foi 0,00: V14 e V12 estavam em cerca de 0,98, valores típicos de transação normal. São fraudes "camufladas", que nenhum limiar separa sem acusar muitas transações legítimas. Para pegá-las, seria preciso outra informação, como o comportamento do cartão ao longo do tempo.

| Fraude detectada | Fraude não detectada |
|---|---|
| ![](docs/shap_fraude_detectada.png) | ![](docs/shap_fraude_perdida.png) |

**Limitação:** como V1 a V28 vêm de PCA, dá para dizer quais variáveis pesam e em que direção, mas não o que elas significam no negócio.

## 5. O que mudei em relação à Expert

| O que mudei | Por quê |
|---|---|
| Removi as 1.081 linhas duplicadas antes de dividir | Evita que a mesma transação apareça no treino e no teste, o que inflaria o recall. |
| Dividi em treino, validação e teste (60/20/20), em vez de só treino e teste | O limiar e o modelo foram escolhidos na validação. O teste foi usado uma única vez, no fim. |
| Escolhi o limiar 0,3 pela varredura na validação | O valor da Expert, agora justificado pelo custo de cada fraude a mais. |
| Mostrei a precisão e os alarmes falsos ao lado do recall | O `GridSearchCV` pelo recall escolheu um modelo com 5% de precisão. |
| Levei o Random Forest para o Pipeline com ajuste de limiar (ideia sugerida) | Foi o modelo que mais ganhou com o limiar e virou o modelo final. |
| Comparei undersampling, oversampling e SMOTE com o peso (ideia sugerida) | A regra da Expert é testar. O peso empatou com o oversampling e é mais simples. |
| Ampliei o `GridSearchCV` para o XGBoost (ideia sugerida) | Mostra o efeito de `max_depth` e `scale_pos_weight`. |
| Incluí a regressão logística balanceada e a ROC lado a lado com a precisão e recall | Mostra, com números, por que a ROC engana neste problema. |
| Usei o SHAP também numa fraude **não** detectada | Explica o limite do modelo, não só os acertos. |

## Como rodar

**Opção 1: Google Colab (sem instalar nada).** Abra
[o notebook no Colab](https://colab.research.google.com/github/jhohareton01-del/deteccao-fraude/blob/main/deteccao_fraude.ipynb)
e use **Ambiente de execução → Executar tudo**. Se faltar algum pacote, rode antes numa célula: `!pip install xgboost shap imbalanced-learn`.

**Opção 2: no seu computador** (Python 3.10 ou mais novo):

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
jupyter notebook deteccao_fraude.ipynb
```

No Jupyter, use **Kernel → Restart Kernel and Run All Cells**. A execução completa leva cerca de 3 minutos e precisa de internet para ler a base.

## Estrutura

```
deteccao-fraude/
├── deteccao_fraude.ipynb        # notebook completo, com as saídas salvas
├── docs/                        # gráficos exportados do notebook, usados neste README
│   ├── curva_precisao_recall.png
│   ├── curva_roc.png
│   ├── limiar_random_forest.png
│   ├── matriz_confusao_teste.png
│   ├── shap_geral.png
│   ├── shap_fraude_detectada.png
│   └── shap_fraude_perdida.png
├── requirements.txt
├── .gitignore                   # inclui *.csv: o dataset não vai para o repositório
└── README.md
```

O dataset **não** está no repositório. Ele é lido pelo link, porque o arquivo passa do limite de 100 MB do GitHub.
