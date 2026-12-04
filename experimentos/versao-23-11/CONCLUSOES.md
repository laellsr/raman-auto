# CONCLUSÕES — perguntas, respostas e justificativas dos experimentos

> Ciclo de 19/11/2026 — base A2, pré-processamento do TCC com suavização SG 5/2, sem o dia01. O ciclo anterior está em `versao-18-11/CONCLUSOES.md`.
>
> Documento de síntese dos notebooks `01` a `09` do ciclo de 19/11/2026 (`01-Dados-A2` a `09-Explicabilidade`; o `09` foi acrescentado em 21/11/2026). Todos os números vêm das saídas salvas nos `.ipynb` e nas planilhas de `experimentos/saidas/`.

## 0. Como ler os números

| Item | Definição |
|---|---|
| **Base A2** | 475 espectros brutos rotulados pelo Jonas (`dados_espectros/bruto_rotulado_pelo_jonas/`), com 244 Controle, 145 FM1 e 86 FM2, em 446 canais de 302,8 a 1797,1 cm⁻¹, de 6 doadores (`dia01`, `dia04`, `dia09`, `dia11`, `dia16`, `dia18`). Sem o `dia01`, restam **394 espectros de 5 doadores** (203 Controle, 105 FM1 e 86 FM2; o `dia18` tem 5 FM2) |
| **Pré-processamento** | Pipeline do TCC (`a2.preprocessar`): remoção de raios cósmicos ($z > 7$) → linha de base airPLS ($\lambda = 10^5$, 2ª ordem) + envelope inferior → **suavização Savitzky-Golay (janela 5, grau 2)** → normalização por área = 1,0. Controle de qualidade sem uso dos rótulos (QC-1 e QC-2 excluem; QC-3 apenas sinaliza) |
| **Unidade estatística** | O **doador** (`1 dia = 1 doador`, confirmado por Lima, 2026). Sem o `dia01`, todas as análises usam $n = 5$ doadores pareados (`dia04`, `dia09`, `dia11`, `dia16`, `dia18`) |
| **Métrica** | Acurácia balanceada (*bacc*). Acaso: **0,50** nas tarefas binárias e **0,33** em 3 classes. Intervalo de confiança de 95% (IC 95%) por reamostragem (*bootstrap*, 2.000 repetições) de doadores inteiros |
| **Validação** | **Doador inteiro de fora** (`LeaveOneGroupOut`, 5 dobras), com hiperparâmetros escolhidos por validação aninhada agrupada por doador (`StratifiedGroupKFold(3)` nos 4 doadores de treino). Em cada tarefa, o modelo é treinado do zero apenas com as classes da tarefa |
| **Corte** | Mantém os números de onda $\ge X$ cm⁻¹ (ou apenas a faixa `1500–1660` cm⁻¹), aplicado **depois** do pré-processamento, sem renormalizar |

---

## 1. Perguntas, respostas e justificativas

### Q1. Como ficam os dados da A2 com o pré-processamento do TCC (com suavização)? Por que o `dia01` sai?
**Resposta:** todos os **475 espectros** passam no controle de qualidade, ficam sem rampa de fluorescência e na mesma escala (**área = 1,0**), com diferenças médias pequenas e localizadas entre as classes (sobretudo em **1530–1650 cm⁻¹**) e variação global dominada pelos doadores. O **`dia01`** sai das análises padrão porque não tem **FM2**, derrubava a generalização nos testes por doador no ciclo anterior e apresenta diferença `FM1 − Controle` em sentido oposto (**$r = -0{,}214$**), ficando o **`dia09` ($r = -0{,}276$)** registrado como ponto de atenção entre os 5 doadores mantidos.
**Justificativa (01):**
- **Leitura, QC e pré-processamento:** nos 475 espectros da base A2 (6 doadores; 446 canais de 302,8 a 1797,1 cm⁻¹), nenhum raio cósmico foi detectado (0 pontos corrigidos) e **nenhum espectro foi excluído** no controle de qualidade (**475 / 475 incluídos**; 14 sinalizados no QC-3 como atípicos e mantidos). A rotina identificou fundo de fluorescência (28,3% do pico), aplicou airPLS + envelope inferior + suavização Savitzky-Golay (5/2) e normalizou para área = 1,0, salvando `saidas/dados_a2_suavizado.csv`.
- **Diferença média e variação global:** os espectros médios de Controle, FM1 e FM2 têm faixas de $\pm 1$ desvio-padrão sobrepostas. As diferenças contra o Controle aparecem de forma localizada sobretudo em **1530–1650 cm⁻¹** (queda do FM1 perto de 1550 cm⁻¹ e picos positivos perto de 1585 e 1640 cm⁻¹, mais nítidos sem o `dia01`). No PCA (52,0% da variância em PC1 + PC2), a variação entre doadores predomina sobre a classe; mesmo na projeção descritiva PCA(10)-LDA sem o `dia01` (otimista, ajustada em todos os dados), há sobreposição relevante, com o FM2 entre Controle e FM1.
- **Três motivos para retirar o `dia01` da modelagem padrão:** (i) é o único doador **sem FM2** (41 Controle, 40 FM1, 0 FM2); (ii) no ciclo anterior (`versao-18-11/`, notebooks 16, 17 e 22; P14 e P21), testar no `dia01` derrubava o acerto ($\le 0{,}52$ nele; na A2 sem suavização o PCA-LDA subia de 0,72 para 0,80 sem ele) e o padrão aprendido nele não transferia para os demais doadores; (iii) sua diferença média `FM1 − Controle` tem correlação negativa com a média dos outros doadores (**$r = -0{,}214$**).
- **Ponto de atenção (`dia09`):** na comparação por doador da diferença `FM1 − Controle`, o `dia01` não é o único com correlação negativa: o **`dia09`** também vai em sentido oposto (**$r = -0{,}276$**), enquanto `dia04` (0,630), `dia11` (0,534), `dia16` (0,434) e `dia18` (0,768) concordam entre si. Como o `dia09` possui as três classes completas (41 Controle, 24 FM1, 20 FM2), ele é mantido nos **394 espectros** de 5 doadores e registrado como ponto de atenção.

### Q2. Os modelos lineares reconhecem a classe de um doador novo nas três tarefas?
**Resposta:** **parcialmente.** Reconhecem bem em **Controle × FM1** (melhor: **PCA-LDA com 0,87**, IC 95% 0,80–0,95, acima do acaso nos 5/5 doadores), mas têm sinal fraco ou nulo em **Controle × FM2** (0,48 a 0,64), o que limita a tarefa de **3 classes** a valores pouco acima do acaso (**0,46 a 0,52**).
**Justificativa (02):**

| Tarefa (acaso) | LDA | PCA-LDA | PLS-DA |
|---|---|---|---|
| **3 classes** (0,33) | 0,49 (0,42–0,58) | **0,52** (0,48–0,57) | 0,46 (0,41–0,56) |
| **Controle × FM1** (0,50) | 0,81 (0,73–0,90) | **0,87** (0,80–0,95) | 0,82 (0,76–0,88) |
| **Controle × FM2** (0,50) | 0,48 (0,39–0,58) | 0,60 (0,49–0,67) | **0,64** (0,52–0,74) |

- **Controle × FM1 (308 espectros, 5 doadores):** o **PCA-LDA** atinge **0,872** (IC 95% 0,800–0,951; F1 macro 0,871; MCC 0,741), acertando **90,6%** dos Controles e **83,8%** dos FM1. O **PLS-DA** marca **0,822** (71,9% Controle, 92,4% FM1) e o **LDA** marca **0,812** (87,2% Controle, 75,2% FM1). Os três modelos superam 0,50 nos **5/5 doadores** ($p = 0{,}0312$).
- **Controle × FM2 (289 espectros, 5 doadores):** o **PLS-DA** chega a **0,635** (IC 95% 0,521–0,743; 4/5 doadores acima de 0,50, $p = 0{,}1875$), o **PCA-LDA** fica em **0,603** (IC 95% 0,494–0,670, tocando o acaso; 3/5 doadores) e o **LDA** fica no acaso (**0,481**; IC 95% 0,392–0,576; 1/5 doador). O `dia16` fica abaixo de 0,50 nos três modelos.
- **3 classes (394 espectros, 5 doadores):** embora superem 0,33 nos 5/5 doadores ($p = 0{,}0312$), os três modelos ficam entre **0,461 e 0,522** porque o **FM2 só é acertado em 20,9% a 30,2% das vezes** (abaixo do acaso de 33,3%), sendo classificado como Controle em 43% a 49% dos casos.

### Q3. Não lineares e redes superam os lineares?
**Resposta:** **não.** Em nenhuma das três tarefas os modelos não lineares clássicos (SVM-RBF, Random Forest, MLP) ou as redes profundas (Deep CNN, SANet, RamanNet) superam o melhor modelo linear do notebook 02.
**Justificativa (03):**

| Tarefa (acaso) | Melhor linear (02) | SVM-RBF | Random Forest | MLP | Deep CNN | SANet | RamanNet |
|---|---|---|---|---|---|---|---|
| **3 classes** (0,33) | **PCA-LDA 0,52** | 0,48 (0,42–0,55) | 0,37 (0,30–0,44) | 0,30 (0,23–0,37) | 0,31 (0,26–0,35) | 0,28 (0,24–0,34) | 0,42 (0,35–0,48) |
| **Controle × FM1** (0,50) | **PCA-LDA 0,87** | 0,78 (0,71–0,87) | 0,63 (0,54–0,73) | 0,57 (0,45–0,70) | 0,64 (0,54–0,73) | 0,58 (0,52–0,64) | 0,67 (0,56–0,76) |
| **Controle × FM2** (0,50) | **PLS-DA 0,64** | 0,48 (0,41–0,52) | 0,50 (0,42–0,58) | 0,45 (0,35–0,57) | 0,44 (0,34–0,54) | 0,40 (0,33–0,47) | 0,48 (0,39–0,60) |

- **Controle × FM1:** o melhor não linear é o **SVM-RBF** com **0,781** (IC 95% 0,705–0,868; 85,7% Controle e 70,5% FM1; 5/5 doadores acima de 0,50), ficando 9 pontos percentuais abaixo do **PCA-LDA (0,872)** e também atrás de PLS-DA (0,822) e LDA (0,812). Random Forest (0,634), MLP (0,569) e as três redes (**RamanNet 0,666**, **Deep CNN 0,638**, **SANet 0,583**) ficam ainda mais abaixo e falham no `dia16` (4/5 doadores, $p = 0{,}1875$).
- **Controle × FM2 e 3 classes:** em Controle × FM2, todos os 6 modelos ficam no acaso ou abaixo (**0,399 a 0,499**), classificando de 51% a 87% dos FM2 como Controle. Nas 3 classes, o SVM-RBF marca **0,478** e a RamanNet **0,421** (acertando só 5,8% dos FM2), enquanto Deep CNN (0,305), MLP (0,302) e SANet (0,281) ficam abaixo do acaso (0,333).
- **Oscilação entre sementes nas redes:** entre as 3 sementes (0, 1 e 2), a acurácia balanceada varia de **0,034 a 0,086** (5,9 a 6,9 pontos percentuais em Controle × FM1; até 8,6 pontos na Deep CNN em 3 classes), refletindo sensibilidade à inicialização com poucos doadores.

### Q4. PCA + LDA é a melhor combinação com PCA?
**Resposta:** **sim onde há sinal consistente (Controle × FM1, com 0,87), e empata tecnicamente no topo nas demais tarefas.** Trocar o LDA por outro classificador após o PCA não melhora a separação nem resolve a confusão do FM2. Ampliar a grade de componentes além de 80 também não traz ganho.
**Justificativa (04, `LOOP-2026-11-19.md`):**

| Combinação | 3 classes (acaso 0,33) | Controle × FM1 (acaso 0,50) | Controle × FM2 (acaso 0,50) |
|---|---|---|---|
| **PCA-LDA** | 0,52 (0,48–0,57) | **0,87** (0,80–0,95) | 0,60 (0,49–0,67) |
| **PCA-RegLog** | 0,49 (0,46–0,55) | 0,86 (0,78–0,94) | **0,64** (0,50–0,74) |
| **PCA-SVM-RBF** | **0,53** (0,48–0,62) | 0,84 (0,74–0,92) | 0,62 (0,49–0,74) |
| **PCA-SVM linear** | 0,52 (0,46–0,61) | 0,84 (0,77–0,91) | **0,64** (0,52–0,74) |
| **PCA-RF** | 0,46 (0,42–0,51) | 0,78 (0,71–0,86) | 0,52 (0,47–0,57) |
| **PCA-QDA** | 0,36 (0,28–0,48) | 0,75 (0,65–0,83) | 0,59 (0,49–0,71) |
| **PCA-NB** | 0,34 (0,27–0,47) | 0,69 (0,63–0,76) | 0,54 (0,47–0,63) |
| **PCA-kNN** | 0,40 (0,31–0,50) | 0,59 (0,49–0,70) | 0,55 (0,50–0,61) |

- **Desempenho por tarefa:** no PCA descritivo sem o `dia01`, são necessários **35 componentes** para 90% da variância e **78** para 95%. Em **Controle × FM1**, o **PCA-LDA (0,872)** lidera à frente de PCA-RegLog (0,855), PCA-SVM-RBF (0,838) e PCA-SVM linear (0,836), com ICs sobrepostos, e abre folga sobre PCA-RF (0,777), PCA-QDA (0,747), PCA-NB (0,692) e PCA-kNN (0,594). Nas **3 classes**, PCA-SVM-RBF (0,528), PCA-LDA (0,522) e PCA-SVM linear (0,516) empatam no topo, todos limitados pelo FM2 (24% a 30% de acerto). Em **Controle × FM2**, as 8 combinações ficam entre **0,521 e 0,638**, com ICs amplos encostando em 0,50.
- **Correção técnica da QDA:** o scikit-learn 1.9 recusa QDA sem regularização quando o número de componentes supera o número de espectros da menor classe, e a tolerância da QDA é absoluta frente a escores do PCA na escala de $\sim 10^{-4}$. A correção adotada padroniza os escores antes da QDA e usa covariância com encolhimento (`solver="eigen"`, `shrinkage` $\in \{0{,}1;\; 0{,}5;\; 0{,}9\}$), aplicada igualmente ao PCA-QDA (04) e ao PLS-QDA (05).
- **Teste da borda da grade (grade ampliada não melhora):** como o PCA-LDA escolheu o teto da grade do TCC (80 componentes) em 3 de 5 dobras nas 3 classes e em Controle × FM1 (02, 04), foi testada a ampliação da grade para `{..., 80, 100, 120, 150, 200}` (`LOOP-2026-11-19.md`). Com a grade ampliada, as **3 classes** passam de **0,52 para 0,54** (escolhendo 120) e **Controle × FM1** vai de **0,87 para 0,85** (escolhendo 80–100). Como a conclusão não muda e não há melhora em Controle × FM1, mantém-se a grade do TCC até 80 componentes.

### Q5. PLS-DA é a melhor forma de usar o PLS?
**Resposta:** **o PLS-DA já entrega praticamente o mesmo desempenho dos melhores classificadores sobre as variáveis latentes do PLS, com diferenças mínimas entre as 7 combinações (exceto pela queda do PLS-kNN), mas todas ficam abaixo do PCA-LDA em Controle × FM1.**
**Justificativa (05):**

| Tarefa (acaso) | Faixa das 7 combinações com PLS | PLS-DA | Melhor combinação com PLS | Melhor com PCA (04) |
|---|---|---|---|---|
| **3 classes** (0,33) | 0,46 (PLS-DA) a 0,52 (PLS-SVM-RBF) | 0,46 (0,41–0,56) | **PLS-SVM-RBF:** 0,52 (0,48–0,56) | **PCA-SVM-RBF:** 0,53 (0,48–0,62) |
| **Controle × FM1** (0,50) | 0,72 (PLS-kNN) a 0,83 (PLS-QDA) | 0,82 (0,76–0,88) | **PLS-QDA:** 0,83 (0,78–0,88) | **PCA-LDA:** **0,87** (0,80–0,95) |
| **Controle × FM2** (0,50) | 0,51 (PLS-kNN) a 0,64 (PLS-SVM-RBF) | 0,64 (0,52–0,74) | **PLS-SVM-RBF:** 0,64 (0,51–0,75) | **PCA-SVM linear:** 0,64 (0,52–0,74) |

- **Controle × FM1:** seis das sete combinações ficam entre **0,798 e 0,826** — **PLS-QDA (0,826)**, **PLS-RegLog (0,824)**, **PLS-DA (0,822)**, **PLS-SVM linear (0,817)**, **PLS-LDA (0,817)** e **PLS-SVM-RBF (0,798)**, escolhendo 10 variáveis latentes na maioria das dobras —, enquanto o **PLS-kNN** marca **0,724**. Trocar o PLS-DA (71,9% Controle / 92,4% FM1, F1 macro 0,783) por PLS-QDA (85,2% / 80,0%, F1 macro 0,819) ou PLS-RegLog (85,7% / 79,0%) apenas equilibra a sensibilidade entre as duas classes, sem alcançar o **PCA-LDA (0,872)**.
- **Controle × FM2 e 3 classes:** em Controle × FM2, as combinações vão de **0,510 (PLS-kNN)** a **0,641 (PLS-SVM-RBF)**, com PLS-RegLog (0,636), PLS-DA (0,635), PLS-LDA (0,631) e PLS-SVM linear (0,627) empatados com 3 variáveis latentes. Nas 3 classes, vão de **0,461 (PLS-DA)** a **0,517 (PLS-SVM-RBF)** (PLS-QDA 0,507; PLS-SVM linear 0,499), todas limitadas pelo baixo acerto de FM2 (19,8% a 27,9%).
- **Regiões de VIP alto em Controle × FM1 (análise descritiva, 10 variáveis latentes):** **22,4% do espectro (100/446 canais)** têm $\text{VIP} \ge 1$, concentrados em **1525–1654 cm⁻¹** (7 dos 10 maiores picos: **1575,3 cm⁻¹** com VIP 3,425; **1546,8 cm⁻¹** com 3,009; **1629,0 cm⁻¹** com 2,983; **1591,1 cm⁻¹** com 2,767; **1644,7 cm⁻¹** com 2,470; **1613,2 cm⁻¹** com 2,332; **1530,9 cm⁻¹** com 1,530), além de **1305–1344 cm⁻¹** (1331,3 e 1315,0 cm⁻¹) e **1438–1467 cm⁻¹** (1441,3 cm⁻¹).

### Q6. Algum corte (inclusive `1500–1660` cm⁻¹) melhora Controle × FM1?
**Resposta:** **não para os melhores modelos, mas sim para os modelos mais fracos.** O **PCA-LDA** no espectro completo (**0,872**) não é superado de forma clara por nenhum corte, e escolher o corte na validação interna chega a **piorá-lo (0,843)**. Usar apenas a faixa **`1500–1660` cm⁻¹** piora claramente todos os modelos lineares (**0,658 a 0,705**).
**Justificativa (06):**
- **Lineares e SVM-RBF não melhoram com cortes:** no espectro completo, o **PCA-LDA** marca **0,872**; o maior valor em cortes fixos é **0,879** em `≥ 900` ($\Delta = +0{,}007$, IC 95% `[-0,007, +0,029]`, sem diferença clara), e cortes maiores chegam a piorá-lo (`≥ 1100`: **0,855**, $\Delta = -0{,}018$; `≥ 1200`: **0,838**, $\Delta = -0{,}034$). **PLS-DA** (0,822 no completo → 0,776 a 0,819 nos cortes), **LDA** (0,812 → máx. 0,834 em `≥ 1300`, sem diferença clara) e **SVM-RBF** (0,781 → máx. 0,805 em `≥ 1100`, sem diferença clara) também não têm ganho significativo.
- **Corte escolhido na validação interna:** tratando o corte como hiperparâmetro nos 4 doadores de treino, o **PCA-LDA cai de 0,872 para 0,843** ($\Delta = -0{,}029$, IC 95% `[-0,057, -0,007]`, **piora**), o **PLS-DA** vai a **0,807** ($\Delta = -0{,}014$) e o **LDA** a **0,817** ($\Delta = +0{,}004$).
- **Melhoras restritas aos modelos mais fracos:** das 63 comparações (9 modelos × 7 cortes), há **43 sem diferença clara**, **6 pioras** (todas em lineares) e **14 melhoras** (todas em não lineares mais fracos e redes): **RamanNet** sobe de 0,666 para **0,749–0,757** (`≥ 1000` a `≥ 1200`) e 0,724 (`≥ 1300`); **MLP** de 0,569 para **0,715** (`≥ 900`), 0,672 (`≥ 1000`) e 0,622 (`≥ 600`); **Deep CNN** de 0,638 para **0,665–0,712** (`≥ 900` a `≥ 1200`); **Random Forest** de 0,634 para **0,658–0,668** (`≥ 1200` e `≥ 1300`); **SANet** de 0,583 para **0,661** em `1500–1660`. Mesmo no melhor corte, nenhum passa de **0,757**, ficando mais de 11 pontos abaixo do PCA-LDA no espectro completo (**0,872**).
- **Faixa `1500–1660` cm⁻¹ sozinha (50 canais):** reduz claramente os três lineares — **PCA-LDA** (**0,872 → 0,696**, $\Delta = -0{,}177$), **PLS-DA** (**0,822 → 0,658**, $\Delta = -0{,}164$) e **LDA** (**0,812 → 0,705**, $\Delta = -0{,}107$) — e baixa o **SVM-RBF** para **0,658**, além de reduzir a silhueta em LD1 de **0,193** para **0,111**.

### Q7. Existe biomarcador espectral de Controle × FM1?
**Resposta:** **sim, para uma única banda.** A banda *a priori* em **`1553 cm⁻¹`** (queda média de **−6,85%** no FM1, associada à hemoglobina) cumpre todos os 5 critérios objetivos (C1 a C5) e é classificada como **`biomarcador sustentado`** de grupo (com a ressalva de $n = 5$ doadores e de ter sido formulada no ciclo anterior sobre parte dos mesmos espectros). Já as três bandas sugeridas pelos maiores picos de VIP do PLS-DA (**`1575,3`**, **`1629,0`** e **`1591,1 cm⁻¹`**) refletem variação de doador ou interação doador × classe e **não se sustentam**.
**Justificativa (07):**

| Hipótese (origem) | Banda (cm⁻¹) | Δ médio (%) | Doadores no sentido | *p* *t* pareado (Holm) | Sem viés (top 3 / 5) | Efeito / DP doadores | $\eta^2$ classe vs. interação | Robusta ($\ge 4/5$ doadores) | Sozinha: bacc (bruta/centr.) e AUC interna | Veredito |
|---|---|---|---|---|---|---|---|---|---|---|
| **H1 (*a priori*, P19)** | **1553,0** | **−6,85%** | **5/5** (*p* = 0,031) | **0,0265** (**C1 ✓**) | **3/5** (**C2 ✓**) | **2,17** (perc. 95,3%) | **0,137 vs. 0,021** (**C3 ✓**) | **6/6** (5/6 com 5/5) (**C4 ✓**) | **0,68 / 0,67** · **AUC 0,76** (**C5 ✓**) | **`biomarcador sustentado`** |
| H2 (VIP #1, dados) | 1575,3 | +2,76% | 4/5 (*p* = 0,188) | 0,7768 (C1 ✗) | 0/5 (C2 ✗) | 0,24 (perc. 23,6%) | 0,008 vs. 0,137 (C3 ✗) | 5/6 (0/6 com 5/5) (**C4 ✓**) | 0,45 / 0,49 · AUC 0,56 (C5 ✗) | `ressalva` |
| H3 (VIP #2, dados) | 1629,0 | +3,96% | 4/5 (*p* = 0,188) | 0,7768 (C1 ✗) | 0/5 (C2 ✗) | 0,42 (perc. 43,6%) | 0,023 vs. 0,118 (C3 ✗) | 4/6 (0/6 com 5/5) (C4 ✗) | 0,61 / 0,60 · AUC 0,59 (C5 ✗) | `não sustentado` |
| H4 (VIP #3, dados) | 1591,1 | +5,03% | 3/5 (*p* = 0,500) | 0,6521 (C1 ✗) | 0/5 (C2 ✗) | 1,96 (perc. 93,1%) | 0,088 vs. 0,184 (C3 ✗) | 0/6 (0/6 com 5/5) (C4 ✗) | 0,66 / 0,64 · **AUC 0,83** (**C5 ✓**) | `não sustentado` |

- **Evidência da banda `1553 cm⁻¹ ↓` (H1):** cai nos **5/5 doadores** (−6,83% no `dia04`, −4,34% no `dia09`, −8,99% no `dia11`, −3,87% no `dia16` e −10,23% no `dia18`; média **−6,85%**, de 4,013‰ para 3,736‰), com $t = -5{,}173$, $p = 0{,}0066$ e **Holm $p = 0{,}0265$**. Na busca sem viés deixando um doador de fora, sua vizinhança ($\pm 10\text{ cm}^{-1}$) entra no top 3 em **3/5 rodadas**. O efeito da exposição é **2,17×** o desvio-padrão entre doadores no Controle, a variância explicada pela classe ($\eta^2 = 13{,}7\%$) supera o doador ($5{,}8\%$) e a interação ($2{,}1\%$), e o sinal se mantém nas **6/6 variações de pré-processamento** (5/6 com 5/5 doadores). O ajuste lorentziano/gaussiano ($R^2 \ge 0{,}993$) mostra queda de intensidade (−25,46% na amplitude local), sem deslocamento do centro ($\Delta = +0{,}04\text{ cm}^{-1}$, $p = 0{,}9463$) nem mudança de largura FWHM ($+3{,}73\%$, $p = 0{,}6320$). Sozinha, atinge **AUC mediana dentro do doador de 0,76** e acurácia balanceada de **0,680** (bruta) / **0,669** (centrada), abaixo do espectro completo (**0,872**).
- **Falha das bandas do VIP (`1575,3`, `1629,0` e `1591,1 cm⁻¹`):** todas invertem de sinal no `dia09` (−10,57%, −7,17% e −4,77%) e `1591,1 cm⁻¹` também cai no `dia16` (−1,16%), levando a Holm $p \ge 0{,}6521$, **0/5 rodadas** na busca sem viés e predomínio do doador ($\eta^2 = 38{,}5\%$ e $31{,}6\%$) ou da interação ($18{,}4\%$) sobre a classe ($0{,}8\%$ a $8{,}8\%$).

### Q8. O `dia09` deve sair das análises?
**Resposta:** **não.** O `dia09` quase não muda a média das classes (correlação com × sem $\ge 0{,}9998$; maior desvio de 3,1% no Controle) e não inverte o efeito `FM1 − Controle`: segue o formato dos outros doadores, com amplitude maior e a oscilação de 1560–1600 cm⁻¹ deslocada (por isso o $r = -0{,}28$ do notebook 01).
**Justificativa (08):** sem o `dia09`, o PCA-LDA vai de **0,87 para 0,84** em Controle × FM1 (FM1 84% → 73%), fica igual nas 3 classes (0,52) e sobe de 0,60 para 0,64 em Controle × FM2, ganho dentro da variação esperada ao trocar um doador (com 4 doadores, o teste de sinais não chega a $p < 0{,}05$).

### Q9. Em que regiões do espectro os modelos se apoiam? Isso se liga ao biomarcador?
**Resposta:** **os modelos que acertam olham para 1530–1660 cm⁻¹**, a região das bandas ν11, ν37 e ν10 da hemoglobina (marcadores de estado de spin e de oxigenação). A região é a mesma em PCA-LDA, PLS-DA e SVM-RBF, coincide com o VIP e **contém o biomarcador `1553 cm⁻¹ ↓`** do notebook 07, que está entre as 4% janelas mais importantes dos três modelos clássicos. A explicação dos lineares é **fiel** e se transfere entre doadores. A RamanNet **não** tem explicação estável. Até 21/11 a explicabilidade era opcional; a partir daí passou a ser uma **etapa** do trabalho.
**Justificativa (09):** oclusão de janelas de 7 canais (≈ 24 cm⁻¹) no doador de fora, medindo a queda da AUC (Controle × FM1, sem o `dia01`):

| Modelo | bacc | Pico da oclusão (média do treino / interpolação) | Janela de 1553 cm⁻¹ (posição de 440) | Fidelidade: queda indicadas × ao acaso (percentil médio; doadores ≥ p95) |
|---|---|---|---|---|
| **PCA-LDA** | 0,87 | 1544 / 1626 cm⁻¹ | 16ª (p96; 4/5 doadores) | **0,29 × 0,05** (85; 3/5) |
| PLS-DA | 0,82 | 1540 / 1626 cm⁻¹ | 15ª (p97; 4/5) | 0,17 × 0,04 (87; 2/5) |
| SVM-RBF | 0,78 | 1547 / 1309 cm⁻¹ | 7ª (p98; 4/5) | 0,06 × 0,02 (78; 1/5) |
| RamanNet | 0,69 | 925 / 1305 cm⁻¹ | 188ª (p57; 3/5) | −0,07 × 0,00 (7; 0/5) |

- **Três caminhos, a mesma região:** a oclusão, a contribuição dos pesos do PCA-LDA (os 12 canais que mais contribuem estão em 1537–1645 cm⁻¹, com o mesmo sinal nas 5/5 dobras; correlação entre dobras de 0,78–0,79) e o VIP. PCA-LDA e PLS-DA compartilham 75% das 10% janelas mais importantes (acaso = 10%).
- **O pico exato depende de como a janela é apagada** (≈ 1541 cm⁻¹ com a média do treino; ≈ 1626 cm⁻¹ com interpolação entre as bordas, como recomenda o Spec-ReX), mas a faixa não muda (Spearman 0,58–0,60 entre os dois modos). A conclusão é sobre a **região**, não sobre um número de onda único.
- **A explicação não depende da normalização:** com área, pico, SNV e L2, o pico do PCA-LDA fica sempre em 1543,6 cm⁻¹, 55% a 61% da importância cai em 1530–1660 cm⁻¹, a janela de 1553 cm⁻¹ fica entre as 2,5% mais importantes, e a fidelidade se mantém (pico: 0,42 × 0,05 ao acaso). Logo, a região não é um artefato do denominador, que era o risco a testar: área e pico dependem das próprias bandas da hemoglobina, e Butler et al. (2016) alertam contra normalizar pela banda da molécula estudada. A altura isolada de 1553 cm⁻¹ não resistia ao pico, mas a região apontada pelos modelos resiste; atribuir isso ao formato da região é hipótese (`09_normalizacao.csv`).
- **Ligação com o biomarcador e a bioquímica:** a queda em 1553 cm⁻¹ (ν11) e a região ν10/ν37 são sensíveis ao spin e à oxigenação do ferro do heme. Rocha et al. (2023) usam $I_{1588}/I_{1553}$ como indicador da afinidade da hemoglobina pelo oxigênio, e Sales et al. (2022) mostraram que o timerosal (organomercurial) se liga à hemoglobina por cisteínas e reduz a captação de oxigênio. Para o fenilmercúrio, isso é **hipótese compatível**, não mecanismo demonstrado (5 doadores; nenhuma medida independente de oxigenação).
- **Base na literatura do método:** oclusão (Zeiler e Fergus, 2014); avaliação por perturbação contra uma ordem aleatória (Samek et al., 2017); linha de base aleatória e o alerta sobre o valor de substituição (Hooker et al., 2019); intervalos espectrais e substituição por interpolação (Blake et al., 2026, Spec-ReX); pesos crus de modelos lineares não interpretáveis (Haufe et al., 2014).

### Q11. As regiões apontadas são mesmo necessárias quando o modelo é retreinado (ROAR)?
**Resposta:** **sim, para os lineares em Controle × FM1.** Removendo as regiões apontadas (ordem vinda dos outros doadores) e retreinando, o desempenho cai mais do que com qualquer um de 20 sorteios. Retreinando só com elas, o PCA-LDA mantém o desempenho do espectro inteiro. A faixa de 1530–1660 cm⁻¹ é a mais necessária, mas não a única.
**Justificativa (11):** sem as 20% regiões apontadas, PCA-LDA 0,66 × 0,83 ao acaso (pior sorteio 0,78); LDA e PLS-DA 0,67 × 0,78–0,79; 0/20 sorteios em 11 de 12 casos. Só com as 20% apontadas (KAR): PCA-LDA 0,88 (espectro inteiro 0,87) × 0,69 ao acaso. Sem a faixa de 1530–1660 cm⁻¹ (41 canais): PCA-LDA 0,80 × 0,85 ao acaso (1/20); LDA e PLS-DA 0/20. No FM2 (descritivo), remover as regiões apontadas leva ao acaso, e manter só elas dá 0,61–0,70. Como há retreino, o resultado não depende do modo de substituição que mudava o pico da oclusão (Hooker et al., 2019).

---

## 2. Síntese das conclusões

1. **Base A2 limpa e completa (01):** os 475 espectros brutos rotulados pelo Jonas passam 100% no controle de qualidade após o pré-processamento do TCC com suavização SG (janela 5, grau 2). Sem o `dia01` (sem FM2 e com diferença `FM1 − Controle` invertida, $r = -0{,}214$), o conjunto padrão de modelagem tem **394 espectros de 5 doadores** (registrando o `dia09`, $r = -0{,}276$, como ponto de atenção).
2. **Controle × FM1 é a tarefa com separação consistente em doador novo (02–05):** o **PCA-LDA** atinge **0,87** (IC 95% 0,80–0,95; 91% Controle e 84% FM1; 5/5 doadores acima do acaso), seguido de perto por PCA-RegLog (0,86), PCA-SVM (0,84), PLS-QDA (0,83), PLS-DA (0,82) e LDA (0,81).
3. **Controle × FM2 permanece fraco e limita as 3 classes (02–05):** em Controle × FM2, nenhum modelo passa de **0,64** (PLS-DA, PCA-SVM linear, PCA-RegLog e PLS-SVM-RBF, com ICs largos que tocam ou se aproximam de 0,50), e os não lineares puros ficam no acaso (0,40–0,50). Por isso, nas **3 classes**, a acurácia balanceada fica entre **0,28 e 0,53**, com o FM2 acertado em apenas 20% a 30% nos melhores modelos.
4. **Modelos não lineares e redes profundas não superam os lineares (03, 06):** no espectro completo em Controle × FM1, o melhor não linear é o **SVM-RBF (0,78)** e a melhor rede é a **RamanNet (0,67)** (com oscilação de 0,034 a 0,086 entre sementes nas redes). A suavização SG 5/2 beneficiou os lineares (+0,05 no ciclo anterior, notebooks 28–29), mas não as redes nem a MLP.
5. **Trocar o classificador após o PCA ou o PLS não supera o PCA-LDA (04, 05):** sobre o PCA, o PCA-LDA (0,87) lidera em Controle × FM1 e ampliar a grade além de 80 componentes não melhora (0,85 em Controle × FM1; 0,54 em 3 classes). Sobre o PLS, o PLS-DA (0,82) empata na prática com PLS-QDA (0,83) e PLS-RegLog (0,82).
6. **O espectro completo é preferível a recortes para os melhores modelos (06):** nenhum corte supera de forma clara o PCA-LDA no espectro completo (0,872; máx. 0,879 em `≥ 900`), escolher o corte no treino o reduz para **0,843**, e usar só a faixa **`1500–1660` cm⁻¹** derruba os lineares para **0,658–0,705**. Os cortes `≥ 900` a `≥ 1200` cm⁻¹ ajudam apenas modelos mais fracos (RamanNet até 0,757; MLP até 0,715; Deep CNN até 0,712).
7. **A banda `1553 cm⁻¹ ↓` é um biomarcador espectral sustentado de grupo em Controle × FM1 (07):** cai nos 5/5 doadores (−6,85%, Holm $p = 0{,}0265$), reaparece em 3/5 rodadas sem viés, supera a variação entre doadores (2,17× o DP; $\eta^2_{\text{classe}} = 13{,}7\%$), resiste às 6/6 variações de pré-processamento e tem AUC interna de 0,76 (bacc 0,68 sozinha), enquanto os picos de VIP do PLS-DA (`1575,3`, `1629,0` e `1591,1 cm⁻¹`) não se sustentam por inversão no `dia09`.
8. **O `dia09` permanece (08):** quase não muda as médias e sua retirada reduz Controle × FM1 (0,87 → 0,84).
9. **Os modelos que acertam se apoiam na região do biomarcador (09):** PCA-LDA, PLS-DA e SVM-RBF usam 1530–1660 cm⁻¹ (bandas ν11, ν37 e ν10 da hemoglobina), com a janela de 1553 cm⁻¹ entre as 4% mais importantes. A explicação dos lineares passa no teste de fidelidade (apagar as regiões indicadas derruba a AUC do PCA-LDA em 0,29, contra 0,05 ao acaso). A RamanNet não tem explicação estável. A explicabilidade passa a ser etapa do TCC (21/11).
10. **As regiões apontadas são necessárias e suficientes com retreino (11):** no ROAR, remover as 20% regiões apontadas derruba o PCA-LDA para 0,66 (contra 0,83 ao acaso); no KAR, só com elas, ele mantém 0,88. A faixa de 1530–1660 cm⁻¹ é a mais necessária do espectro, mas sem ela o PCA-LDA ainda fica em 0,80.

---

## 3. Quais modelos usar na monografia

| Modelo | Papel na monografia | Por quê |
|---|---|---|
| **PCA-LDA** | **Principal e referência** | Melhor modelo em **Controle × FM1** (**0,87**; IC 95% 0,80–0,95; 5/5 doadores) e líder entre os 9 modelos do catálogo nas **3 classes** (**0,52**, empatado em 0,53 com PCA-SVM-RBF do notebook 04). Permite comparação direta com Lima (2026) |
| **PLS-DA** | **Segundo linear e interpretação** | Melhor modelo do catálogo em **Controle × FM2** (**0,64**; IC 95% 0,52–0,74), forte em **Controle × FM1** (**0,82**) e fornece os escores VIP para localizar as regiões espectrais avaliadas no notebook 07 |
| **LDA** | Linha de base linear sem redução de dimensão | Mostra o desempenho linear direto nos 446 canais (regularização Ledoit-Wolf): **0,81** em Controle × FM1, **0,49** em 3 classes e **0,48** em Controle × FM2 |
| **SVM-RBF** | **Representante não linear clássico** | Melhor não linear em **Controle × FM1** (**0,78**; IC 95% 0,71–0,87; 5/5 doadores) e nas **3 classes** (**0,48**) |
| **RamanNet** | **Representante das redes profundas** | Melhor rede profunda nas três tarefas (**0,67** em Controle × FM1, subindo a **0,76** no corte `≥ 1200`; **0,42** em 3 classes; **0,48** em Controle × FM2) |
| **Random Forest, MLP, Deep CNN, SANet** | Tabela comparativa completa | Completam o catálogo de 9 modelos da automação e demonstram que classificadores de maior capacidade ou baseados em árvores não superam os lineares com 5 doadores |

---

## 4. Ranking das melhores acurácias balanceadas por tarefa (com IC 95%)

Todos os resultados abaixo usam a **base A2 com suavização SG 5/2, sem o `dia01`** (5 doadores), validação aninhada com **doador inteiro de fora** e **espectro completo** (302,8–1797,1 cm⁻¹; 446 canais). No corte `≥ 900` cm⁻¹ (notebook 06, olhando os cortes fixos em Controle × FM1), o PCA-LDA chega a **0,879** `[0,803; 0,956]`, sem diferença estatística clara para o espectro completo (**0,872**).

### 4.1 Controle × FM1 (308 espectros, 5 doadores, acaso = 0,50)

| # | Modelo | Família / Extrator | bacc | IC 95% | F1 macro | MCC | Acerto Controle / FM1 | Notebook |
|---|---|---|---|---|---|---|---|---|
| 1 | **PCA-LDA** | Linear (PCA) | **0,872** | [0,800; 0,951] | 0,871 | 0,741 | 90,6% / 83,8% | 02, 04, 06 |
| 2 | **PCA-RegLog** | Linear (PCA) | **0,855** | [0,776; 0,941] | 0,850 | 0,701 | 88,2% / 82,9% | 04 |
| 3 | **PCA-SVM-RBF** | Não linear (PCA) | **0,838** | [0,736; 0,924] | 0,835 | 0,671 | 87,7% / 80,0% | 04 |
| 4 | **PCA-SVM linear** | Linear (PCA) | **0,836** | [0,769; 0,906] | 0,832 | 0,665 | 87,2% / 80,0% | 04 |
| 5 | **PLS-QDA** | Quadrático (PLS) | **0,826** | [0,776; 0,884] | 0,819 | 0,640 | 85,2% / 80,0% | 05 |
| 6 | **PLS-RegLog** | Linear (PLS) | **0,824** | [0,762; 0,891] | 0,819 | 0,638 | 85,7% / 79,0% | 05 |
| 7 | **PLS-DA** | Linear (PLS) | **0,822** | [0,760; 0,882] | 0,783 | 0,610 | 71,9% / 92,4% | 02, 05, 06 |
| 8 | **PLS-SVM linear** | Linear (PLS) | **0,817** | [0,754; 0,886] | 0,814 | 0,628 | 86,2% / 77,1% | 05 |
| 9 | **PLS-LDA** | Linear (PLS) | **0,817** | [0,759; 0,879] | 0,811 | 0,624 | 85,2% / 78,1% | 05 |
| 10 | **LDA** | Linear (direto) | **0,812** | [0,733; 0,897] | 0,812 | 0,624 | 87,2% / 75,2% | 02, 06 |
| 11 | **PLS-SVM-RBF** | Não linear (PLS) | **0,798** | [0,695; 0,894] | 0,798 | 0,595 | 86,2% / 73,3% | 05 |
| 12 | **SVM-RBF** | Não linear (direto) | **0,781** | [0,705; 0,868] | 0,782 | 0,565 | 85,7% / 70,5% | 03, 06 |
| 13 | **PCA-RF** | Árvores (PCA) | **0,777** | [0,713; 0,856] | 0,786 | 0,577 | 89,7% / 65,7% | 04 |
| 14 | **PCA-QDA** | Quadrático (PCA) | **0,747** | [0,651; 0,834] | 0,745 | 0,491 | 81,8% / 67,6% | 04 |
| 15 | **RamanNet** | Rede profunda (direto) | **0,666** | [0,565; 0,755] | 0,652 | 0,317 | 67,5% / 65,7% | 03, 06 |

### 4.2 3 classes — Controle × FM1 × FM2 (394 espectros, 5 doadores, acaso = 0,33)

| # | Modelo | Família / Extrator | bacc | IC 95% | F1 macro | MCC | Acerto C / FM1 / FM2 | Notebook |
|---|---|---|---|---|---|---|---|---|
| 1 | **PCA-SVM-RBF** | Não linear (PCA) | **0,528** | [0,476; 0,616] | 0,533 | 0,318 | 68,0% / 63,8% / 26,7% | 04 |
| 2 | **PCA-LDA** | Linear (PCA) | **0,522** | [0,482; 0,570] | 0,526 | 0,305 | 60,6% / 65,7% / 30,2% | 02, 04 |
| 3 | **PLS-SVM-RBF** | Não linear (PLS) | **0,517** | [0,483; 0,556] | 0,516 | 0,301 | 64,0% / 71,4% / 19,8% | 05 |
| 4 | **PCA-SVM linear** | Linear (PCA) | **0,516** | [0,456; 0,611] | 0,520 | 0,304 | 67,5% / 62,9% / 24,4% | 04 |
| 5 | **PLS-QDA** | Quadrático (PLS) | **0,507** | [0,452; 0,588] | 0,497 | 0,278 | 57,6% / 66,7% / 27,9% | 05 |
| 6 | **PLS-SVM linear** | Linear (PLS) | **0,499** | [0,449; 0,558] | 0,497 | 0,266 | 59,6% / 65,7% / 24,4% | 05 |
| 7 | **PLS-RegLog** | Linear (PLS) | **0,496** | [0,442; 0,561] | 0,487 | 0,260 | 56,2% / 69,5% / 23,3% | 05 |
| 8 | **PCA-RegLog** | Linear (PCA) | **0,493** | [0,457; 0,546] | 0,498 | 0,261 | 59,1% / 66,7% / 22,1% | 04 |
| 9 | **LDA** | Linear (direto) | **0,493** | [0,420; 0,579] | 0,491 | 0,252 | 59,1% / 61,9% / 26,7% | 02 |
| 10 | **PLS-LDA** | Linear (PLS) | **0,488** | [0,433; 0,594] | 0,487 | 0,256 | 60,1% / 61,9% / 24,4% | 05 |
| 11 | **SVM-RBF** | Não linear (direto) | **0,478** | [0,421; 0,555] | 0,480 | 0,241 | 65,5% / 58,1% / 19,8% | 03 |
| 12 | **PLS-DA** | Linear (PLS) | **0,461** | [0,409; 0,557] | 0,450 | 0,212 | 50,7% / 66,7% / 20,9% | 02, 05 |

### 4.3 Controle × FM2 (289 espectros, 5 doadores, acaso = 0,50)

| # | Modelo | Família / Extrator | bacc | IC 95% | F1 macro | MCC | Acerto Controle / FM2 | Notebook |
|---|---|---|---|---|---|---|---|---|
| 1 | **PLS-SVM-RBF** | Não linear (PLS) | **0,641** | [0,513; 0,749] | 0,620 | 0,261 | 66,5% / 61,6% | 05 |
| 2 | **PCA-SVM linear** | Linear (PCA) | **0,638** | [0,517; 0,742] | 0,611 | 0,253 | 63,5% / 64,0% | 04 |
| 3 | **PCA-RegLog** | Linear (PCA) | **0,636** | [0,505; 0,737] | 0,614 | 0,251 | 65,5% / 61,6% | 04 |
| 4 | **PLS-RegLog** | Linear (PLS) | **0,636** | [0,508; 0,744] | 0,621 | 0,254 | 69,0% / 58,1% | 05 |
| 5 | **PLS-DA** | Linear (PLS) | **0,635** | [0,521; 0,743] | 0,592 | 0,248 | 56,2% / 70,9% | 02, 05 |
| 6 | **PLS-LDA** | Linear (PLS) | **0,631** | [0,494; 0,745] | 0,615 | 0,244 | 68,0% / 58,1% | 05 |
| 7 | **PLS-SVM linear** | Linear (PLS) | **0,627** | [0,510; 0,731] | 0,607 | 0,236 | 65,0% / 60,5% | 05 |
| 8 | **PCA-SVM-RBF** | Não linear (PCA) | **0,624** | [0,489; 0,742] | 0,598 | 0,228 | 62,1% / 62,8% | 04 |
| 9 | **PCA-LDA** | Linear (PCA) | **0,603** | [0,494; 0,670] | 0,584 | 0,190 | 63,5% / 57,0% | 02, 04 |

---

## 5. Experimentos × automação

A tabela abaixo compara a acurácia balanceada da execução completa da automação (`automacao/executar.py`, recorte sem o `dia01`) com a dos notebooks `02` e `03` (`experimentos/saidas/comparacao_automacao.csv`). **Todos os 6 modelos do scikit-learn (LDA, PCA-LDA, PLS-DA, SVM-RBF, Random Forest e MLP) dão resultados idênticos (diferença = 0,0000)** nas três tarefas. **As 3 redes profundas (Deep CNN, SANet e RamanNet) diferem em até 0,05** (máximo de 0,0471 na SANet em Controle × FM2 e 0,0255 em 3 classes) por causa do não determinismo das operações em GPU no PyTorch.

| Tarefa | Modelo | Automação | Notebooks 02–03 | Diferença |
|---|---|---|---|---|
| **3 classes** | LDA | 0,4925 | 0,4925 | 0,0000 |
| **3 classes** | PCA-LDA | 0,5218 | 0,5218 | 0,0000 |
| **3 classes** | PLS-DA | 0,4611 | 0,4611 | 0,0000 |
| **3 classes** | SVM-RBF | 0,4779 | 0,4779 | 0,0000 |
| **3 classes** | Random Forest | 0,3669 | 0,3669 | 0,0000 |
| **3 classes** | MLP | 0,3023 | 0,3023 | 0,0000 |
| **3 classes** | Deep CNN | 0,3061 | 0,3051 | +0,0011 |
| **3 classes** | SANet | 0,3066 | 0,2811 | +0,0255 |
| **3 classes** | RamanNet | 0,4215 | 0,4215 | 0,0000 |
| **Controle × FM1** | LDA | 0,8122 | 0,8122 | 0,0000 |
| **Controle × FM1** | PCA-LDA | 0,8722 | 0,8722 | 0,0000 |
| **Controle × FM1** | PLS-DA | 0,8215 | 0,8215 | 0,0000 |
| **Controle × FM1** | SVM-RBF | 0,7810 | 0,7810 | 0,0000 |
| **Controle × FM1** | Random Forest | 0,6337 | 0,6337 | 0,0000 |
| **Controle × FM1** | MLP | 0,5693 | 0,5693 | 0,0000 |
| **Controle × FM1** | Deep CNN | 0,6376 | 0,6376 | 0,0000 |
| **Controle × FM1** | SANet | 0,5943 | 0,5826 | +0,0117 |
| **Controle × FM1** | RamanNet | 0,6685 | 0,6660 | +0,0025 |
| **Controle × FM2** | LDA | 0,4814 | 0,4814 | 0,0000 |
| **Controle × FM2** | PCA-LDA | 0,6026 | 0,6026 | 0,0000 |
| **Controle × FM2** | PLS-DA | 0,6354 | 0,6354 | 0,0000 |
| **Controle × FM2** | SVM-RBF | 0,4794 | 0,4794 | 0,0000 |
| **Controle × FM2** | Random Forest | 0,4985 | 0,4985 | 0,0000 |
| **Controle × FM2** | MLP | 0,4474 | 0,4474 | 0,0000 |
| **Controle × FM2** | Deep CNN | 0,4388 | 0,4412 | −0,0025 |
| **Controle × FM2** | SANet | 0,4460 | 0,3989 | +0,0471 |
| **Controle × FM2** | RamanNet | 0,4794 | 0,4794 | 0,0000 |
