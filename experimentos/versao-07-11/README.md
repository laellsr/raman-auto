# Versão arquivada em 2026-11-09

Notebooks 01–12 **com as saídas** e a pasta `saidas/` tal como estavam antes da reestruturação
(ver `../README.md`; cópia da proposta de refatoração em `PROPOSTA_REFATORACAO.md`, nesta pasta). Os módulos `.py` são cópias da época.

**Atenção:** esses resultados usam os lotes antigos (Controle `dia16`/`dia5132` trocados; ver `../README.md`, seção 3.1).
Servem como registro e para citar o comparativo de pré-processamento (`03-Preprocessamento-Comparativo.ipynb`).
Para reexecutar algum, copie-o de volta para `experimentos/` (os caminhos `../dados_espectros` são relativos a essa pasta).

# Experimentos — fluxo do experimento

> **Status (2026-11-07):** reorganização **concluída**. Os notebooks `01` a `12` seguem este documento e foram executados em ordem, do zero, **com as saídas e os gráficos salvos** em cada `.ipynb` (não é preciso rodar de novo para ver os resultados). Os notebooks anteriores (`1-` a `9-`) e suas saídas estão em `_versao_anterior/` (não apagados).
>
> **Como os notebooks são gerados:** `scratch/reorganizar.py` monta 01–09 e 11 (a partir de `_versao_anterior/`), `scratch/make_nb10_reanalise.py` monta o 10, `scratch/make_nb11_sintese.py` monta o 12 e `scratch/conclusoes_v2.py` preenche as conclusões. Editar o notebook diretamente também é possível; nesse caso, não regenere sem levar a edição para esses scripts. Para executar salvando as saídas: `python -m jupyter nbconvert --to notebook --execute --inplace <notebook>.ipynb` (regenerar um notebook apaga as saídas salvas).

## 1. A história do experimento

O trabalho de referência (Jonas, 2026) concluiu que o acetato de fenilmercúrio altera o espectro Raman de eritrócitos, mais no FM1 do que no FM2, com base em 99 espectros selecionados manualmente e validação por espectro.

**Pergunta principal:** existe diferença espectral entre eritrócitos saudáveis (Controle) e eritrócitos expostos ao fenilmercúrio (FM1 e FM2)? Se existe, ela é clara do ponto de vista estatístico?

O experimento responde a isso em quatro partes, cada uma dependendo da anterior:

| Parte | Pergunta | Por que vem nesta ordem |
|---|---|---|
| **A. Referência** | O que o trabalho de referência fez e conseguimos reproduzir? | É o ponto de partida e a base de comparação. |
| **B. Dados** | Que dados temos, como estão organizados e como tratá-los? | Nenhuma análise vale sem saber de onde vem cada espectro e como foi processado. |
| **C. Existe diferença?** | Controle × FM1 e Controle × FM2 diferem, respeitando a estrutura de lotes? | É a **pergunta principal**, respondida com estatística. Depende de saber qual é a unidade independente (o lote), e não de modelos. |
| **D. Dá para classificar?** | Um modelo reconhece o grupo de um espectro de uma **sessão nova**? Em que bandas se apoia? | Pergunta complementar: transforma a diferença (se houver) em algo utilizável e mostra onde ela está. |
| **E. Síntese** | Por que nossos resultados diferem da referência? O que o trabalho pode afirmar? | Fecha a história: separa os efeitos (Etapa 7) e reúne as respostas. |

## 2. As etapas do orientador: pergunta, onde é respondida e entrega

Fonte: `documentos/ETAPAS ATIVIDADES - LAEL.docx`. Cada notebook abre com um quadro **"📌 Etapa X — o que o orientador pergunta"** e fecha, nas Conclusões, com **"✅ Resposta à Etapa X"**, para que o momento de cada resposta fique explícito no texto.

| Etapa | O que o orientador pede ou questiona | Onde é respondida | Entrega esperada → onde fica |
|---|---|---|---|
| **1. Organizar a base** | Levantar todos os espectros; identificar Controle, FM1, FM2; verificar registros de doadores, células e aquisições; identificar o subconjunto usado por Jonas. | 02 | Planilha dos arquivos com metadados e contagem por grupo → `saidas/inventario.csv` + tabela no 02. Doadores: **não há registro** nos dados recebidos (pendência, seção 8). Subconjunto do Jonas: 75 de 99 encontrados nos brutos (47 pelo nome, 28 renomeados); faltam os 24 FM1 de dia01. |
| **2. As exclusões de Jonas** | Jonas reduziu o conjunto porque alguns espectros prejudicavam a separação no PCA. Mas o PCA privilegia as **maiores fontes de variação**, que nem sempre são as diferenças provocadas pela exposição. | 01 (leitura crítica), **05** (resposta) | Sem entrega formal. Resposta em duas partes: (a) **qual é a maior fonte de variação** — o lote/sessão, não o grupo (variância explicada por lote × por grupo nas primeiras componentes; previsibilidade do lote); (b) **teste do viés de seleção** — nos lotes em que há espectros usados e não usados por Jonas, os usados separam mais os grupos do que os não usados? |
| **3. Reproduzir a referência** | Recuperar procedimento e código; executar o PCA-LDA no mesmo subconjunto; comparar e explicar diferenças. | 01 | Código executável e matriz de confusão de referência → reprodução **exata** (80,4% / 89,3% / 48,0%). |
| **4. Automatizar o processamento** | Importação, QC, pré-processamento e organização dos resultados; registrar parâmetros e exclusões. | 02, 03, 04 | Programa que processa toda a base e informa aproveitados/excluídos com justificativa → `raman_prep.py` + `saidas/qc_registro.csv` + `preprocessamento_params.json`. |
| **5. Definir o protocolo** | Divisões treino/teste **conforme os metadados disponíveis**; métricas e ajuste dos modelos; mesmo protocolo para todos. | **05** (declaração formal, ao final) | Protocolo definido **antes** da comparação final → seção "Protocolo experimental" no fim do 05, usada sem alteração por 06–08. |
| **6. Comparar lineares × não lineares** | PCA-LDA como referência; SVM-RBF, Random Forest e uma rede neural com arquitetura definida na metodologia. | 07, 08, 09 | Tabela de desempenho e matrizes de confusão, **destacando os erros entre Controle e FM2** → 07 e 08 (seção própria sobre Controle × FM2). |
| **7. Ampliação da base e ganho operacional** | Comparar subconjunto de Jonas × base ampliada aprovada pelo QC; medir tempo e intervenção manual. | 11 | Avaliação **separada** do efeito do modelo, do aproveitamento de mais espectros e da automação → tabela de efeitos isolados + tempos. |
| **8. Escrita e programa** | Metodologia, resultados, discussão e limitações; código organizado e instruções de uso. | 12 + este README | Monografia e programa documentado **com exemplo de execução** → seção "Como executar" deste README + figuras e tabelas finais do 11. |

**Pergunta do usuário (além das etapas):** existe diferença estatística clara (ou não) entre Controle e fenilmercúrio? → **06**, com a resposta retomada no 12. **Pergunta do orientador:** a análise de Jonas estava correta? → **01** (execução) e **10** (método).

## 3. O fluxo de notebooks proposto

Cada notebook lê os arquivos produzidos pelos anteriores em `saidas/` e termina com uma seção **Conclusões**. Todos começam com a instalação e a configuração de dispositivo (GPU primeiro).

### Parte A — Referência
| Nº | Notebook | Conteúdo | Etapa do orientador |
|---|---|---|---|
| 01 | `01-Referencia-Jonas` | Reprodução do PCA do Apêndice A **e** do PCA-LDA com *leave-one-out* (matriz de confusão idêntica à da dissertação); leitura crítica dos resultados e das ressalvas (seleção manual, validação por espectro, possível efeito de lote). | 2 e 3 |

### Parte B — Dados
| Nº | Notebook | Conteúdo | Etapa |
|---|---|---|---|
| 02 | `02-Inventario-e-Lotes` | Inventário dos 469 arquivos brutos, integridade, definição dos lotes pelos nomes dos arquivos (aproximação declarada), exclusão do `ERY 1_`. **Proveniência:** quais dos 99 espectros da referência existem nos nossos brutos (75 de 99, pelo nome ou pelo conteúdo) e correção da sessão das séries sem sufixo (Controle-A e FM2-A = dia04; Controle-B = dia01; 9 lotes). | 1 |
| 03 | `03-Preprocessamento-Comparativo` | Verificação de raios cósmicos; as 16 combinações de pré-processamento (recorte, airPLS × EMSC, suavização, normalização); critérios definidos antes; tabela de decisão. | 4 |
| 04 | `04-Preprocessamento-e-QC` | Aplicação do pipeline escolhido (airPLS + área), controle de qualidade com critérios objetivos (QC-1/2/3), exportação do conjunto final (460 espectros) com metadados. | 4 |

### Parte C — Existe diferença? (pergunta principal)
| Nº | Notebook | Conteúdo | Etapa |
|---|---|---|---|
| 05 | `05-Fontes-de-Variacao-e-Protocolo` | **Responde à Etapa 2:** qual é a maior fonte de variação (lote × grupo nas primeiras componentes do PCA; previsibilidade do lote) e **teste do viés de seleção** das exclusões de Jonas (usados × não usados nos mesmos lotes). Mostra por que a unidade estatística é o lote (validação por espectro × por lote; a diferença média se repete entre lotes?). **Fecha com o protocolo experimental formal (Etapa 5)**, usado sem alteração por 06–08. | 2 e 5 |
| 06 | `06-Diferenca-Estatistica` | **Novo** (era o "notebook 10"). Desfechos definidos antes dos testes (razões de oxigenação, bandas do Cap. 2, nível de fluorescência); modelos de efeitos mistos (`desfecho ~ grupo + (1 \| lote)`); PERMANOVA com permutação dentro do lote; tamanhos de efeito por lote com IC; teste de equivalência quando não houver diferença; **análise de poder** (o que é demonstrável com 3 pares e com 6). | 5 e 7 |

### Parte D — Dá para classificar?
| Nº | Notebook | Conteúdo | Etapa |
|---|---|---|---|
| 07 | `07-Modelos-Classicos` | Protocolo único (lote de fora, validação aninhada, pesos iguais); PCA-LDA, PLS-DA, SVM-RBF, Random Forest, MLP; tarefas 3 classes, Controle × FM2 e transferência entre lotes; **seção própria sobre os erros Controle × FM2** (entrega da Etapa 6); **teste de permutação** da acurácia (evidência multivariada de diferença). | 6 |
| 08 | `08-Redes-Profundas` | Deep CNN, SANet, RamanNet (RS-MLP desativado); dados pré-processados e brutos para todos os não lineares; GPU. | 6 |
| 09 | `09-Interpretacao` | VIP e padrões de ativação do PLS-DA; estabilidade; comparação das bandas do grupo com as bandas do lote. | 6 |

### Parte E — Síntese
| Nº | Notebook | Conteúdo | Etapa |
|---|---|---|---|
| 10 | `10-Reanalise-da-Referencia` | **A análise de Jonas estava correta?** Os mesmos 99 espectros, pré-processamento e seleção de Jonas, avaliados com o nosso protocolo: fontes de variação, validação por espectro × por sessão, **todos os modelos** (lineares, não lineares e redes profundas) nas tarefas 3 classes, Controle × FM1 e Controle × FM2, permutação por preparação, testes por sessão e estabilidade das bandas destacadas por ele. | 2, 3 |
| 11 | `11-Efeitos-e-Automacao` | Separação dos efeitos de protocolo, base, modelo, pesos e recorte (referência × ampliada); tempo e intervenção manual da automação. | 7 |
| 12 | `12-Sintese` | Reúne as respostas das partes A–E em tabelas e figuras finais para a monografia (sem novas análises). | 8 |

### Sobre o "notebook 10" (testes estatísticos)
Fica como **um único notebook (06)**, na Parte C, porque responde a **uma** pergunta — existe diferença? — e as análises se apoiam umas nas outras (desfechos → testes → tamanho de efeito → poder). Dividir em dois fragmentaria a resposta. A única parte estatística que fica fora dele é o **teste de permutação da acurácia**, que vai no 07, porque depende dos modelos.

Ordem: **estatística (06) antes dos modelos (07–09)**. A pergunta principal não precisa de classificadores; os modelos entram depois como evidência complementar e para localizar a diferença.

## 4. Arquivos de apoio

| Arquivo | Conteúdo |
|---|---|
| `raman_prep.py` | Leitura, recorte, airPLS, EMSC, normalização, detecção de raios cósmicos, métricas sem rótulos, validação por lote. |
| `modelos.py` | PCA-LDA, PLS-DA, SVM, RF, MLP; validação aninhada por lote; bootstrap por lote. |
| `redes.py` | Deep CNN, SANet, RamanNet (RS-MLP comentado); treino em GPU com teto de 90% da memória. |
| `estatistica.py` | Desfechos espectrais, testes no nível de lote (sinais exato, t pareado), efeitos mistos, PERMANOVA estratificada e por preparação, teste do viés de seleção, η² por fator, poder. |
| `saidas/` | Tudo o que os notebooks produzem (inventário, conjunto pré-processado, resultados). Nada em `dados_espectros/` é alterado. |

## 5. Decisões já tomadas (valem para todo o fluxo)

- Experimento **próprio**, independente do pipeline da referência; a referência serve de comparação.
- Grupos: Controle = saudável; **FM1 e FM2 são dois métodos de exposição** (mesma dose, 1 µmol), não duas concentrações.
- Lote = sufixo `diaXX` ou série sem sufixo (aproximação). Sem planilha arquivo → voluntário/data, a validação é por **sessão**, não garantidamente por voluntário.
- Pré-processamento: faixa completa → airPLS (λ = 10⁵) → normalização por área; sem correção de raios cósmicos e sem suavização.
- Exclusões só no código, com motivo registrado e reversíveis.
- Avaliação: lote inteiro de fora; hiperparâmetros por validação aninhada agrupada; pesos iguais entre classes.

## 6. Reorganização realizada (de → para)

| Atual | Vai para | O que muda |
|---|---|---|
| `1-Jonas` | `01-Referencia-Jonas` | Recebe a reprodução do PCA-LDA (hoje na seção 2 do `8-`). |
| `2-Inventario` | `02-Inventario-e-Lotes` | Recebe a verificação de proveniência dos 99 espectros (hoje feita fora dos notebooks). |
| `3-Comparativo-Preprocessamento` | `03-Preprocessamento-Comparativo` | Sai a seção 6 (peso do lote), que vai para o 05. |
| `4-Preprocessamento` | `04-Preprocessamento-e-QC` | Sem mudança de conteúdo. |
| `5-Diagnostico-Lote` | `05-Fontes-de-Variacao-e-Protocolo` | Recebe a seção 6 do `3-`; ganha a análise da Etapa 2 (fontes de variação + teste do viés de seleção) e a declaração formal do protocolo; o ponto 1 (pesos das classes) vai para o 07. |
| — | `06-Diferenca-Estatistica` | **Novo.** Recebe as razões de oxigenação (hoje na seção 5 do `7-`). |
| `6-Protocolo-Modelos` | `07-Modelos-Classicos` | Recebe o ponto 1 do `5-` (pesos das classes) e o teste de permutação. |
| `9-Redes-Profundas` | `08-Redes-Profundas` | Sem mudança de conteúdo. |
| `7-Interpretacao-PLSDA` | `09-Interpretacao` | Sai a seção de razões de oxigenação (vai para o 06). |
| `8-Etapa7-Efeitos` | `11-Efeitos-e-Automacao` | Sai a reprodução do PCA-LDA (vai para o 01). |
| — | `10-Reanalise-da-Referencia` | **Novo** (pedido após a reorganização): base de Jonas com o nosso protocolo. |
| — | `12-Sintese` | **Novo.** |

- Os notebooks atuais **não são apagados**: vão para `experimentos/_versao_anterior/`, para rastreabilidade.
- Depois de reorganizar, todos os notebooks são executados em ordem (01 → 12) para garantir que o fluxo roda do zero, e as conclusões de cada um são revisadas.

## 7. Como executar (Etapa 8)

1. **Ambiente:** Python 3.12 com `numpy pandas scipy scikit-learn matplotlib` (cada notebook instala o que falta na primeira célula). Para as redes (08), PyTorch com CUDA: `pip install torch --index-url https://download.pytorch.org/whl/cu121`. Sem GPU, tudo roda na CPU, mais devagar.
2. **Dados:** `dados_espectros/bruto/{Controle,Fenilmercúrio1,Fenilmercúrio2}/*.txt` (duas colunas: deslocamento Raman, intensidade) e, para o 01, o 06, o 10 e o 11, `dados_espectros/usado_pelo_jonas/`.
3. **Ordem:** abrir a pasta `experimentos/` no Jupyter e executar os notebooks de **01 a 12, em ordem**; cada um lê o que os anteriores gravaram em `saidas/`.
4. **Exemplo mínimo (processar toda a base sem notebooks):**
   ```python
   import raman_prep as rp
   inv, X, wn = rp.carregar_base("../dados_espectros/bruto", "saidas/inventario.csv")
   Xc, base = rp.corrigir_airpls(X, lam=1e5)          # linha de base
   ok = base.mean(1) >= 0                              # QC-1
   Xn = rp.normalizar_area(Xc[ok], wn)                 # normalização por área
   ```
5. **Tempos de referência** (notebook com RTX 3060): pré-processamento + QC ≈ 1–2 s; modelos clássicos (07) ≈ 1–2 min; redes (08) ≈ 7 min.

## 8. Pendências que podem mudar a história

1. **Planilha arquivo → voluntário/data** (laboratório ou Jonas): permitiria validação por voluntário.
2. **Brutos do FM1 da sessão dia01** (série `ERY Fenilmercurio_…`, 24 espectros): é o único trecho da base de Jonas que não está em `dados_espectros/bruto/` (os outros 75 dos 99 estão, 28 deles renomeados — notebook 02). Esses 24 espectros existem só na versão tratada e sustentam a separação do FM1 na reanálise (notebook 10).
