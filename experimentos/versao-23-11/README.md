# Experimentos — ciclo atual (19/11/2026)

> **Ciclo atual (19/11/2026):** fluxo consolidado sobre a **base A2** (`dados_espectros/bruto_rotulado_pelo_jonas/`), com o pré-processamento padrão do TCC (**suavização Savitzky-Golay 5/2**, idêntico ao de `automacao/raman_auto`). Os notebooks `01` a `07` foram executados em ordem e estão salvos com saídas, gráficos e conclusões.
>
> **Links rápidos:** [CONCLUSOES.md](CONCLUSOES.md) · [HISTORIA.md](HISTORIA.md) · [versao-18-11/LEIA-ME.md](versao-18-11/LEIA-ME.md) · [versao-09-11/](versao-09-11/)

- **Base A2:** 475 espectros brutos rotulados por Lima (2026) — 244 Controle, 145 FM1 e 86 FM2, em 446 canais (302,8–1797,1 cm⁻¹), de 6 doadores (`dia01`, `dia04`, `dia09`, `dia11`, `dia16`, `dia18`; `1 dia = 1 doador`).
- **Pré-processamento do TCC (`a2.preprocessar`):** remoção de raios cósmicos ($z > 7$) → linha de base airPLS ($\lambda = 10^5$, 2ª ordem) + envelope inferior → **suavização Savitzky-Golay (janela 5, grau 2)** → normalização por área = 1,0. Controle de qualidade sem rótulos aprova **475 / 475** espectros.
- **Filtro a partir do notebook 02:** o doador `dia01` é retirado da modelagem padrão (não tem FM2 e tem `FM1 − Controle` invertido, $r = -0{,}214$). Restam **394 espectros de 5 doadores completos** (`dia04`, `dia09`, `dia11`, `dia16`, `dia18`; `dia09` registrado como ponto de atenção, $r = -0{,}276$).
- **Validação:** aninhada com o **doador inteiro de fora** (`LeaveOneGroupOut` externo, 5 dobras; `StratifiedGroupKFold(3)` interno). Métrica principal: acurácia balanceada (*bacc*) com IC 95% por bootstrap de doadores (2.000 repetições).

---

## 1. Notebooks do ciclo atual (01–07)

Fonte dos resultados: [CONCLUSOES.md](CONCLUSOES.md).

| Nº | Notebook | Pergunta | Resultado principal |
|---|---|---|---|
| 01 | `01-Dados-A2.ipynb` | Como ficam os dados da A2 com o pré-processamento do TCC (com SG 5/2)? Por que o `dia01` sai? | **475/475** espectros passam no QC (0 raios cósmicos; área = 1,0); variação global dominada pelos doadores (PC1+PC2 = 52,0%). O `dia01` sai por não ter FM2, derrubar a generalização e ter `FM1 − Controle` invertido ($r = -0{,}214$); restam **394 espectros** de 5 doadores (`dia09` em atenção, $r = -0{,}276$). |
| 02 | `02-Lineares.ipynb` | Sem o `dia01`, os modelos lineares (LDA, PCA-LDA, PLS-DA) reconhecem a classe de um doador novo nas três tarefas? | **Controle × FM1:** **PCA-LDA 0,87** (IC 95% 0,80–0,95; 5/5 doadores, $p = 0{,}031$), PLS-DA 0,82 e LDA 0,81. **Controle × FM2:** sinal fraco (**0,48–0,64**, PLS-DA 0,64). **3 classes:** **0,46–0,52** (PCA-LDA 0,52; acerto de FM2 de 21% a 30%). |
| 03 | `03-Nao-Lineares.ipynb` | Não lineares clássicos (SVM-RBF, RF, MLP) e redes profundas (Deep CNN, SANet, RamanNet) superam os lineares? | **Não.** Em Controle × FM1, o melhor não linear é **SVM-RBF (0,78)** e a melhor rede é **RamanNet (0,67)** (Deep CNN 0,64; RF 0,63; SANet 0,58; MLP 0,57; variação de 0,034–0,086 entre sementes). Em Controle × FM2 ficam no acaso (**0,40–0,50**) e nas 3 classes em **0,28–0,48**. |
| 04 | `04-PCA-Combinacoes.ipynb` | PCA + LDA é a melhor combinação com PCA? | **Sim em Controle × FM1 (PCA-LDA 0,87)**, à frente de PCA-RegLog (0,86) e PCA-SVM (0,84), e empata no topo nas 3 classes (0,52 vs. 0,53 do PCA-SVM-RBF) e em Controle × FM2 (0,60; máx. 0,64). Ampliar a grade além de 80 componentes não melhora Controle × FM1 (0,87 → 0,85). |
| 05 | `05-PLS-Combinacoes.ipynb` | PLS-DA é a melhor forma de usar o PLS? | **Praticamente empata no topo do PLS:** 6 das 7 combinações ficam em **0,80–0,83** em Controle × FM1 (PLS-QDA 0,83; PLS-RegLog 0,82; PLS-DA 0,82), todas abaixo do PCA-LDA (0,87). No VIP descritivo, 22,4% dos canais têm $\text{VIP} \ge 1$, concentrados em **1525–1654 cm⁻¹** (pico em 1575,3 cm⁻¹, VIP = 3,425). |
| 06 | `06-Cortes.ipynb` | Em Controle × FM1, algum corte (inclusive `1500–1660` cm⁻¹) melhora os 9 modelos? | **Não para os melhores modelos:** PCA-LDA no completo (**0,872**) não é superado de forma clara (máx. 0,879 em $\ge 900$); escolher o corte no treino o **piora (0,843)**; usar só `1500–1660` cm⁻¹ derruba os lineares (**0,658–0,705**). Cortes $\ge 900$–$1200$ melhoram apenas modelos mais fracos (RamanNet até 0,757; MLP até 0,715; Deep CNN até 0,712). |
| 07 | `07-Biomarcador.ipynb` | Existe biomarcador espectral sustentado de Controle × FM1 por doador? | **Sim, uma banda:** **`1553 cm⁻¹ ↓`** cumpre os 5 critérios (C1–C5) e é **`biomarcador sustentado`** de grupo (−6,85%, 5/5 doadores, Holm $p = 0{,}0265$, 3/5 rodadas sem viés, efeito 2,17× o DP, $\eta^2_{\text{classe}} = 13{,}7\%$, 6/6 tratamentos, AUC interna 0,76). Os 3 picos de VIP (`1575,3`, `1629,0`, `1591,1 cm⁻¹`) invertem no `dia09` e não se sustentam. |
| 09 | `09-Explicabilidade.ipynb` | Em que regiões do espectro os modelos se apoiam (Controle × FM1, oclusão no doador de fora)? | **Em 1530–1660 cm⁻¹** (ν11, ν37, ν10 da hemoglobina) para PCA-LDA, PLS-DA e SVM-RBF; 1553 cm⁻¹ entre as 4% janelas mais importantes; explicação fiel nos lineares (apagar as regiões indicadas: queda da AUC 0,29 × 0,05 ao acaso no PCA-LDA). Pico exato depende do valor de substituição (≈1541 × ≈1626 cm⁻¹). RamanNet sem explicação estável. |
| 11 | `11-ROAR-Lineares.ipynb` | As regiões apontadas pela explicabilidade são necessárias e suficientes para os lineares (ROAR/KAR, retreino, sem dia01)? | **Sim em Controle × FM1:** sem as 20% regiões apontadas, PCA-LDA 0,66 contra 0,83 ao acaso (0/20 sorteios); só com elas, 0,88 (= espectro inteiro) contra 0,69. Sem a faixa de 1530–1660 cm⁻¹, 0,80 contra 0,85 ao acaso (1/20): a região mais necessária, não a única. FM2 descritivo. |
| 10 | `10-Abaixo-do-acaso.ipynb` | Por que modelos ficam abaixo do acaso em Controle × FM2 (base completa)? | **Não é efeito do protocolo**: com os rótulos embaralhados dentro de cada doador, PCA-LDA, PLS-DA, SVM-RBF e Deep CNN ficam centrados em 0,50. O SVM-RBF (0,45–0,50) é compatível com o acaso: dá a mesma classe a quase todos os espectros de um doador. A Deep CNN inverte a predição de forma sistemática (0,27–0,48 nos 5 doadores; 0 de 50 repetições sem sinal fazem isso), com causa não identificada. Os piores casos são o dia09 e o dia18, em que a diferença FM2 − Controle vai no sentido oposto (r = −0,20 e −0,26). |

---

## 2. Como executar e arquivos de apoio

- **Execução dos notebooks:** rodar a partir de `experimentos/`, na ordem `01` → `07`:
  ```bash
  python -m jupyter nbconvert --to notebook --execute --inplace NN-….ipynb
  ```
  Para notebooks mais longos (`03`, `06`), acrescente `--ExecutePreprocessor.timeout=-1`.
- **Geradores (`scratch/v4/`):** um script por notebook (`gen_01.py` … `gen_07.py`), com utilidades em `scratch/v4/comum.py`, textos explicativos em `scratch/v4/textos_NN.py` e conclusões em `scratch/v4/conclusoes/NN.md`. Regenerar um notebook apaga as saídas dele.
- **Utilidades (`experimentos/a2.py`):** importa diretamente de `automacao/raman_auto` (pré-processamento, QC, catálogo de modelos, grades, validação aninhada, redes profundas com 3 sementes e voto, métricas e gráficos). Garante que os notebooks e a automação usem exatamente o mesmo código.
- **Artefatos da monografia (`experimentos/artefatos_tcc.py`):** rodar da raiz do projeto (`python experimentos/artefatos_tcc.py`). Gera as tabelas citadas no texto do TCC que não saem diretamente da automação (sensibilidade à suavização, bandas nos 6 doadores, verificação com normalização pelo pico e efeito da suavização na altura das bandas).
- **Paridade com a automação:** em `saidas/comparacao_automacao.csv`, os 6 modelos do scikit-learn produzem resultados **idênticos** (`diferença = 0,0000`) entre `automacao/executar.py` e os notebooks `02`–`03`; as 3 redes profundas variam até `0,0471` por não determinismo em GPU.

---

## 3. Arquivos de `saidas/`

| Arquivo | Gerado por | Conteúdo |
|---|---|---|
| `dados_a2_suavizado.csv` | `01-Dados-A2.ipynb` | Os 475 espectros da base A2 pré-processados (SG 5/2, área = 1) com metadados e QC (entrada de `02`–`07`) |
| `02_lineares_resultados.csv` | `02-Lineares.ipynb` | Métricas (bacc, IC 95%, F1, MCC, acerto por classe) de LDA, PCA-LDA e PLS-DA nas 3 tarefas |
| `02_lineares_predicoes.csv` | `02-Lineares.ipynb` | Predições espectro a espectro (doador de fora) dos 3 modelos lineares nas 3 tarefas |
| `03_nao_lineares_resultados.csv` | `03-Nao-Lineares.ipynb` | Métricas de SVM-RBF, Random Forest, MLP, Deep CNN, SANet e RamanNet nas 3 tarefas |
| `03_nao_lineares_predicoes.csv` | `03-Nao-Lineares.ipynb` | Predições espectro a espectro dos 6 modelos não lineares e redes nas 3 tarefas |
| `04_pca_resultados.csv` | `04-PCA-Combinacoes.ipynb` | Métricas das 8 combinações sobre componentes do PCA nas 3 tarefas |
| `04_pca_predicoes.csv` | `04-PCA-Combinacoes.ipynb` | Predições espectro a espectro das 8 combinações com PCA nas 3 tarefas |
| `05_pls_resultados.csv` | `05-PLS-Combinacoes.ipynb` | Métricas das 7 combinações sobre variáveis latentes do PLS nas 3 tarefas |
| `05_pls_predicoes.csv` | `05-PLS-Combinacoes.ipynb` | Predições espectro a espectro das 7 combinações com PLS nas 3 tarefas |
| `05_pls_vip.csv` | `05-PLS-Combinacoes.ipynb` | Perfil completo de VIP do PLS-DA descritivo em Controle × FM1 (446 canais) |
| `06_cortes_resultados.csv` | `06-Cortes.ipynb` | Métricas dos 9 modelos nos 8 cortes espectrais em Controle × FM1 |
| `06_cortes_diferencas.csv` | `06-Cortes.ipynb` | 63 comparações pareadas (bootstrap de doadores) de cada corte contra o espectro completo |
| `06_cortes_predicoes.csv` | `06-Cortes.ipynb` | Predições espectro a espectro por modelo e corte (inclui a seleção interna de corte nos lineares) |
| `09_oclusao_perfis.csv` | `09-Explicabilidade.ipynb` | Queda média da AUC por janela (oclusão pela média do treino) e nº de dobras com queda > 0, 4 modelos |
| `09_oclusao_regioes.csv` | `09-Explicabilidade.ipynb` | Até 6 regiões mais importantes por modelo, com atribuição aproximada |
| `09_fidelidade.csv`, `09_fidelidade_interp.csv` | `09-Explicabilidade.ipynb` | Teste de fidelidade (regiões indicadas × 200 sorteios), substituição pela média e por interpolação |
| `09_normalizacao.csv` | `09-Explicabilidade.ipynb` | Explicabilidade dos 3 modelos clássicos com 4 normalizações (área, pico, SNV, L2): bacc, pico, massa em 1530–1660 cm⁻¹, posição de 1553 cm⁻¹, fidelidade |
| `11_roar_resultados.csv`, `11_kar_resultados.csv`, `11_roar_faixa_1530_1660.csv` | `11-ROAR-Lineares.ipynb` | ROAR (remover e retreinar), KAR (manter e retreinar) e remoção da faixa de 1530–1660 cm⁻¹, contra 20 sorteios, nos 3 lineares e nas 2 tarefas binárias |
| `10_permutacoes_FM2.csv`, `10_permutacoes_FM2_deepcnn.csv` | `10-Abaixo-do-acaso.ipynb` | Permutações dos rótulos dentro de cada doador (200 × PCA-LDA, PLS-DA e SVM-RBF; 50 × Deep CNN): acurácia balanceada por doador (Controle × FM2, base completa) |
| `07_biomarcador_bandas.csv` | `07-Biomarcador.ipynb` | Métricas completas por banda (testes pareados, ANOVA, robustez em 6 tratamentos, classificação univariada) |
| `07_biomarcador_veredito.csv` | `07-Biomarcador.ipynb` | Tabela final dos 5 critérios objetivos (C1–C5) e veredito por banda |
| `comparacao_automacao.csv` | Comparação `automacao/executar.py` × `02`/`03` | Conferência da acurácia balanceada entre a automação e os notebooks `02`–`03` (sem `dia01`) |
| `sensibilidade_suavizacao_automacao.csv` | `artefatos_tcc.py` | Automação sem suavização (`commit 9c68ab7`) × com suavização SG 5/2 por base, cenário, tarefa e modelo |
| `bandas_tcc.csv` | `artefatos_tcc.py` | Tabela de bandas do capítulo de resultados (`tab:bandas`) nos 6 doadores da A2 suavizada (1553, 1375, 1640 cm⁻¹) |
| `bandas_tcc_normalizacao_pico.csv` | `artefatos_tcc.py` | Checagem das mesmas bandas com normalização pelo pico |
| `suavizacao_altura_bandas.csv` | `artefatos_tcc.py` | Efeito da suavização SG 5/2 na altura média das bandas 1375, 1553, 1585 e 1640 cm⁻¹ |

---

## 4. Documentos e ciclos arquivados

- [CONCLUSOES.md](CONCLUSOES.md): perguntas, respostas, justificativas, ranking dos modelos e conferência com a automação do ciclo atual.
- [HISTORIA.md](HISTORIA.md): linha do tempo completa (dos 12 notebooks de `versao-09-11/` aos 29 de `versao-18-11/` e aos 7 atuais) e as 8 viradas metodológicas.
- [versao-18-11/LEIA-ME.md](versao-18-11/LEIA-ME.md): ciclo de 09–19/11/2026 (notebooks `01`–`29`, `CONCLUSOES.md` da época e `versao-18-11/saidas/`; geradores em `scratch/v3/`).
- [versao-09-11/](versao-09-11/): primeiro ciclo (07–08/11/2026, notebooks `01`–`12`), arquivado por usar lotes brutos com duas séries de Controle trocadas.

---

## 5. Ciclos anteriores

> **Aviso:** esta seção preserva as informações, números e decisões registradas nos ciclos anteriores (notebooks `01`–`29` arquivados em `versao-18-11/` e notebooks `01`–`12` em `versao-09-11/`). **Todos os caminhos `saidas/…` citados nesta seção agora estão em `versao-18-11/saidas/`.** Os módulos daquele ciclo (`proveniencia.py`, `raman_prep.py`, `bases.py`, `variacao.py`, `estatistica.py`, `modelos.py`, `redes.py`) seguem em `experimentos/` para eventual reexecução.

### 5.1 O trabalho, a referência e as 8 etapas do orientador

**O TCC.** Espectros Raman de eritrócitos humanos em plataforma opto-acustofluídica (12 s × 10 acumulações por célula), em três grupos:
- **Controle:** eritrócitos de sangue saudável.
- **FM1:** eritrócitos incubados com acetato de fenilmercúrio (1 µmol) em microtubo, fora do chip, e depois injetados.
- **FM2:** eritrócitos expostos ao fenilmercúrio (1 µmol) dentro do chip.

**Trabalho de referência (dissertação do Jonas, Lima 2026):** 6 voluntários, 99 espectros selecionados à mão (46 Controle / 28 FM1 / 25 FM2), PCA-LDA com 10 componentes e *leave-one-out* por espectro. Acurácia balanceada de **0,73**: FM1 com 89,3% de acerto; FM2 com 48% (52% classificados como Controle).

**Perguntas centrais:** (1) existe diferença estatística clara entre Controle e fenilmercúrio? (2) a análise do Jonas estava correta?

**As 8 etapas do orientador** (`documentos/ETAPAS ATIVIDADES - LAEL.docx`, respondidas nos notebooks de `versao-18-11/`):

| Etapa | O que o orientador pede | Onde foi respondida (`versao-18-11/`) |
|---|---|---|
| 1. Organizar a base | Levantar espectros, grupos, metadados e subconjunto do Jonas | **01, 02, 03** |
| 2. As exclusões do Jonas | PCA privilegia maiores fontes de variação, nem sempre da exposição | **01–03** (variação, linha de base) e **05** (viés de seleção) |
| 3. Reproduzir a referência | PCA-LDA no mesmo subconjunto; comparar e explicar diferenças | **04** |
| 4. Automatizar o processamento | Importação, QC, pré-processamento; registrar parâmetros e exclusões | **01–03** (CSV + JSON de cada base) |
| 5. Definir o protocolo | Treino/teste conforme metadados; métricas; protocolo único | **05** |
| 6. Lineares × não lineares | PCA-LDA, SVM-RBF, RF e rede neural; erros Controle × FM2 | **07, 08, 09** |
| 7. Ampliação e automação | Separar efeito do modelo, da base ampliada e da automação | **10** |
| 8. Escrita e programa | Metodologia, resultados, limitações e código documentado | **11** + README |

### 5.2 Bases anteriores (A, B e J), proveniência e sessões

| Base | Pasta (`dados_espectros/`) | Conteúdo | Planilha em `versao-18-11/saidas/` |
|---|---|---|---|
| **A** | `bruto/` | 469 arquivos (Controle 278, FM1 105, FM2 86; 446 pontos, 302,8–1797,1 cm⁻¹). Sufixos errados em duas séries de Controle | `dados_bruto.csv` (460 após QC) |
| **B** | `baseline_pelo_jonas/` | 370 espectros (189/111/70), linha de base do Jonas (não toca o zero) e área = 100. Sufixos de sessão consistentes | `dados_baseline.csv` (370) |
| **J** | `usado_pelo_jonas/` | 99 espectros do Jonas; LabSpec (polinômio grau 7 + SG + área); recorte 849–1701 cm⁻¹ (261 pontos) | `dados_selecionados.csv` (J-original, J-B, J-A) |

- **Casamento entre pastas (`proveniencia.py`):** exige ao mesmo tempo mesmo grupo, mesmo número de aquisição no nome, correlação da 1ª derivada (SG 7/2) ≥ 0,99 (≥ 0,995 para J) e vizinho mais próximo mútuo.
- **Coberturas:** 338/370 da base B tinham bruto (os 32 FM1 de `dia01` só existiam tratados antes da chegada da base A2); 130/468 brutos incluídos não estavam em B (34 de `Ery001` e 96 espalhados); dos 99 de J, 75 estavam em A (44 mesmo nome, 31 renomeados), 92 em B e 4 FM1 de `dia01` só em J.
- **Correção das sessões na base A (pela base B):** Controle `dia16` (41) → **`dia09`**; Controle `dia5132` (40, inclui 7 `ERY2_`) → **`dia16`**; `Controle-A` (41), `FM1-A` (20), `FM2-A` (21) → **`dia04`**; `Controle-B` (40) → **`dia01`**; `Controle-Ery001` (34; 26 após QC) → **desconhecida** (fora das análises pareadas). Isso gerou 5 pares Controle × FM1 e 5 Controle × FM2 na base A (6 para FM1 em B) e invalidou os notebooks com lotes de `versao-09-11/`.

### 5.3 Descobertas e resultados registrados em `versao-18-11/`

- **Linha de base e envelope inferior:** 368/370 espectros de B ficavam abaixo de −1% do máximo (mediana −1,8%, pior caso −4% em 1200–1300 cm⁻¹) e 385/468 brutos com airPLS puro ($\lambda = 10^5$) ficavam abaixo de −2% em 1200–1500 cm⁻¹. Subtrair o **envelope inferior** (estimado sobre SG 21/2) zera o piso mantendo $r \ge 0{,}997$. Pipeline daquela fase: airPLS ($\lambda = 10^5$) → envelope inferior → área = 1 (sem suavização final).
- **Tratamento uniforme (T1 × T2):** T1 (envelope + área sobre B) concorda com T2 (reprocessado do bruto) em $r \ge 0{,}997$, mas um classificador separa T1 de T2 nos mesmos 338 espectros com **97,6%** de acerto. Regra mantida: nunca misturar tratamentos numa mesma base.
- **Fontes de variação (notebooks 01–03):**

| Medida | A (brutos, 460) | B (baseline, 370) | J-original (99) |
|---|---|---|---|
| Variância das 10 PCs explicada pelo **grupo** | 3,9% | 5,1% | 17,5% |
| … pela **sessão** dentro do grupo | 34,5% | 44,4% | 30,4% |
| FM1 − Controle se repete entre sessões ($p$) | **0,014** (5 sessões) | 0,11 (6) | 0,14 (2) |
| FM2 − Controle se repete entre sessões ($p$) | 0,15 | 0,61 | 0,75 |
| Controle × FM dentro / entre sessões | 0,85–0,87 / 0,54–0,63 | 0,90 / 0,54 | — |

- **Resultados principais dos notebooks 04–11 (10/11/2026, sem suavização):**
  - **Diferença estatística (06, base A, teste *t* pareado):** localizada em **1553 cm⁻¹** no FM1 (−7%, 5/5 ↓, FDR 0,039) e em **1375 cm⁻¹** (+2%, 5/5 ↑, FDR 0,006) e **1640 cm⁻¹** (+5%, 5/5 ↑, FDR 0,034) no FM2. PERMANOVA global não significativa ($p = 0{,}19$ e $0{,}38$); razões de oxigenação com $p \approx 0{,}06$; fluorescência deixa de ser consistente. Na base B, `dia01` vai no sentido oposto.
  - **Classificação (07–08, sessão de fora):** Controle × FM1 na base A atinge **0,78** (PCA-LDA) e **0,75** (PLS-DA), permutação exata $p = 0{,}006$–$0{,}010$ (só sessões pareadas: 0,77–0,78, $p = 0{,}02$, 5/5 sessões). Controle × FM2 fica em 0,64 ($p = 0{,}14$, 3/5). Nenhum não linear ou rede (Deep CNN, SANet, RamanNet, RS-MLP) supera o PCA-LDA.
  - **Interpretação (09):** VIP do PLS-DA destaca 1531–1654 e 1375 cm⁻¹, mas correlaciona com o VIP de sessão ($r = 0{,}83$).
  - **Análise do Jonas (04, 05, 10):** reprodução exata de **0,73** no LOO por espectro (80,4% / 89,3% / 48,0%); com sessão de fora cai para **0,47** (17/18 Controles de `dia01` viram FM2). A seleção manual favoreceu Controle × FM2 na base A (Fisher $p = 0{,}043$), mas não FM1.
  - **Etapa 7 (10, 3 classes):** só **protocolo de validação** (−0,15 a −0,41) e **seleção manual** (−0,11 a −0,17) superam a oscilação das bases pequenas (~0,10); recorte (−0,04 a +0,09), processamento (−0,01 a +0,10), modelo (−0,09 a +0,06) e base B → A (−0,07 a +0,06) ficam dentro do ruído.

### 5.4 Notebooks arquivados em `versao-18-11/`

Todos os caminhos `saidas/…` abaixo correspondem a `versao-18-11/saidas/`. Os geradores estão em `scratch/v3/` (`gen_01.py` … `gen_29.py`).

| Nº | Notebook | Resumo e resultado registrado |
|---|---|---|
| 01–03 | `01-Dados-Bruto`, `02-Dados-Baseline`, `03-Dados-Selecionados` | Inventário, sessões, proveniência, pré-processamento, QC e fontes de variação nas bases A (460), B (370) e J (99). |
| 04–05 | `04-Referencia-Jonas`, `05-Bases-e-Protocolo` | Reprodução exata do Jonas (0,73 LOO → 0,47 sessão de fora), viés de seleção (Fisher $p = 0{,}043$ em FM2) e protocolo da Etapa 5. |
| 06 | `06-Diferenca-Estatistica` | Testes pareados por sessão, efeitos mistos, PERMANOVA e poder em A (principal), B e J. |
| 07–08 | `07-Modelos-Classicos`, `08-Redes-Profundas` | Clássicos e redes (Deep CNN, SANet, RamanNet, RS-MLP; bruto × pré-processado) nas bases A, B e J. |
| 09–11 | `09-Interpretacao`, `10-Efeitos-e-Automacao`, `11-Sintese` | VIP do PLS-DA, decomposição da Etapa 7 e figura-resumo (`saidas/figura_resumo.png`). |
| 12 | `12-Projecoes-LDA` | Resubstituição × por espectro × sessão de fora e rótulos embaralhados (`saidas/lda_*.png`). |
| 13–14 | `13-Variacoes`, `14-Cortes` | Sem FM2 e cortes $\ge 600$–$1300$ cm⁻¹ (e corte como hiperparâmetro) em A, B e J (`saidas/variacoes_*`, `saidas/cortes_*`). |
| 15 | `15-Heterogeneidade` | Hipótese de mistura bimodal no FM1: rejeitada (exceto `dia09`); o efeito desloca a distribuição inteira (`saidas/heterogeneidade_*`). |
| 16 | `16-Peso-dia01` | Sem `dia01`, B (0,78) iguala A (0,78); `dia01` separa por dentro em sentido oposto e não transfere (`saidas/dia01_*`). |
| 17 | `17-Cortes-sem-dia01` | Cortes sem `dia01` em A e B: lineares ~0,78; B melhora +0,06 sem `dia01`; $\ge 1000$–$1100$ ajuda PLS-DA e SVM-RBF (`saidas/cortes_sem_dia01_*`). |
| 18 | `18-Controle-FM2-sem-dia01` | Sem `dia01`, nenhum modelo distingue FM2 (melhor PCA-LDA 0,55–0,58, $p \ge 0{,}10$; `saidas/fm2_*`). |
| 19 | `19-PCA-LDA-J-para-B` | PCA-LDA treinado em J não generaliza para B sem `dia01`: 0,47–0,49 no FM1 ($p \ge 0{,}54$) e 0,50–0,57 no FM2 (`saidas/j_para_b_*`). |
| 20 | `20-Uma-Classe-Controle` | Detectores só com Controles: FM1 detectado na A (AUC 0,62–0,70, 5/5 sessões, $p = 0{,}031$, bacc 0,53–0,56); FM2 não (`saidas/uma_classe_*`). |
| 21–24 | `21-Brutos-Rotulados-Jonas` … `24-Nao-Lineares-A2` | Criação da base A2 (475 brutos, 6 doadores, 40 FM1 do `dia01`), ampliação de grades (PCA-LDA 0,721 com / 0,803 sem `dia01`) e não lineares na A2. |
| 25 | `25-Biomarcador-Espectral` | Biomarcador na A2 sem suavização: **1375 cm⁻¹** (FM2) sustentado (5/5, 4/5 sem viés, 1,9× DP); 1553 (FM1, 6/6) e 1640 (FM2) candidatos fortes (`saidas/biomarcador_*`). |
| 26 | `26-Externo-Controle-Central` | Uma-classe (Controles de A2/B sem `dia01`) em Controles externos (Controle × Aquecidas): aceitam 95% dos internos, rejeitam quase todos os externos (`saidas/externo_*`). |
| 27–29 | `27-PCA-LDA-Corte-1520-1660`, `28-PCA-LDA-Reprocessado-Suavizado`, `29-Cortes-sem-dia01-Suavizado` | Faixa 1520–1660 cm⁻¹ (0,68–0,70); descoberta do ganho da suavização SG 5/2 nos lineares (+0,05; PCA-LDA até 0,87 na A2 e 0,85 na B) sem ganho nas redes. Originaram o ciclo atual. |

### 5.5 Decisões, módulos de apoio e cuidados técnicos do ciclo anterior

- **Módulos de apoio (ainda em `experimentos/`):** `proveniencia.py`, `raman_prep.py`, `bases.py`, `variacao.py`, `estatistica.py`, `modelos.py`, `redes.py`.
- **Decisões preservadas:** unidade estatística = sessão/doador; validação aninhada com o doador inteiro de fora (`StratifiedGroupKFold(3)` interno); pesos iguais entre classes; ampliação de grade apenas quando a validação interna bate na borda (PCA-LDA: até 40 → depois 80; SVM-RBF: $\gamma$ ganhou $10^{-4}$ e $C$ ganhou 1000); redes com 3 sementes e voto (RS-MLP usado só com 1 semente no ciclo anterior); exclusões só no código e reversíveis.
- **Ambiente e cuidados técnicos:** Python 3.12, `numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`, `statsmodels`, `nbconvert`, `ipykernel` e PyTorch com CUDA (RTX 3060). Paralelismo limitado a 4 processos (`TCC_N_JOBS`) no Windows; usar strings *raw* (`r'''…'''`) nos geradores; conferir sintaxe com `ast.parse`; avisos `KeyError: joblib_memmapping_folder…` ao final são apenas limpeza de temporários do joblib no Windows.
- **Pendências históricas com o laboratório (parcialmente resolvidas na chegada da base A2 em 16/11):** (1) confirmação de `1 dia = 1 doador` e rótulos de sessão — **resolvido** no notebook 21; (2) brutos de FM1 do `dia01` e origem da série piloto `Ery001` — **resolvido** no notebook 21; (3) seguem em aberto apenas o critério exato de seleção dos 99 espectros a partir dos 370 e os parâmetros exatos da linha de base da pasta `baseline_pelo_jonas`.


---

## 6. Descrição caderno por caderno (transferida do Apêndice A da monografia)

Os cadernos do ciclo de experimentos utilizam o módulo compartilhado `experimentos/a2.py` (que importa o pré-processamento, os modelos e a avaliação de `raman_auto`) sobre a base de dados:

- `experimentos/01-Dados-A2.ipynb`: aplica o pré-processamento e o controle de qualidade aos 475 espectros, analisa as fontes de variação e a correlação do espectro-diferença por doador (incluindo os doadores 1 e 3) e grava `experimentos/saidas/dados_a2_suavizado.csv`;
- `experimentos/02-Lineares.ipynb`: avalia os modelos lineares (LDA, PCA-LDA e PLS-DA) nas três tarefas sem o doador 1 e grava `experimentos/saidas/02_lineares_resultados.csv` e `experimentos/saidas/02_lineares_predicoes.csv`;
- `experimentos/03-Nao-Lineares.ipynb`: avalia os modelos não lineares clássicos (SVM-RBF, Random Forest e MLP) e as três redes profundas (Deep CNN, SANet e RamanNet) nas três tarefas sem o doador 1 e grava `experimentos/saidas/03_nao_lineares_resultados.csv` e `experimentos/saidas/03_nao_lineares_predicoes.csv` (comparados com a automação em `experimentos/saidas/comparacao_automacao.csv`);
- `experimentos/04-PCA-Combinacoes.ipynb`: compara oito classificadores acoplados aos componentes da PCA nas três tarefas sem o doador 1 e grava `experimentos/saidas/04_pca_resultados.csv` e `experimentos/saidas/04_pca_predicoes.csv`;
- `experimentos/05-PLS-Combinacoes.ipynb`: compara sete classificadores acoplados às variáveis latentes do PLS nas três tarefas sem o doador 1, calcula o perfil de VIP do PLS-DA e grava `experimentos/saidas/05_pls_resultados.csv`, `experimentos/saidas/05_pls_predicoes.csv` e `experimentos/saidas/05_pls_vip.csv`;
- `experimentos/06-Cortes.ipynb`: avalia recortes espectrais ($\ge 600$ a $\ge 1300$ cm$^{-1}$ e a faixa de 1500 a 1660 cm$^{-1}$) nos nove modelos e, nos modelos lineares, a escolha do recorte na validação interna, na tarefa Controle $\times$ FM1 sem o doador 1, gravando `experimentos/saidas/06_cortes_resultados.csv`, `experimentos/saidas/06_cortes_diferencas.csv` e `experimentos/saidas/06_cortes_predicoes.csv`;
- `experimentos/09-Explicabilidade.ipynb`: protótipo da análise de explicabilidade e, como análise complementar fora da automação (Seção 8 do caderno), sensibilidade da explicabilidade à normalização (área, pico, SNV e $L_2$) nos modelos clássicos da tarefa Controle $\times$ FM1 sem o doador 1, gravando `experimentos/saidas/09_normalizacao.csv`.
