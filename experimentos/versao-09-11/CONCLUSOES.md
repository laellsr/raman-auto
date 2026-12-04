# CONCLUSÕES — perguntas, respostas e justificativas dos experimentos

> Atualizado em 19/11/2026 (notebooks 26–29). Arquivado em `versao-18-11/` junto com os 29 notebooks.
>
> Documento de síntese dos notebooks `01` a `29` (base até `25` de 2026-11-16; acrescido de `26`–`29` em 2026-11-19). Os notebooks `21`–`29` usam a base **A2** (brutos rotulados pelo Jonas, 6 doadores). Cada resposta aponta o notebook e o número que a sustenta. Os números vêm das saídas salvas nos `.ipynb` e nas planilhas de `saidas/`. Os resultados de `versao-09-11/` (lotes errados) **não** são usados.

## 0. Como ler os números

| Item | Definição |
|---|---|
| **Métrica** | Acurácia balanceada (*bacc*). Acaso: **0,50** nas tarefas binárias e **0,33** em 3 classes |
| **Validação** | **Sessão inteira de fora**, com hiperparâmetros escolhidos por validação aninhada agrupada por sessão (`StratifiedGroupKFold(3)`). Exceções estão marcadas como "otimista" |
| **Unidade estatística** | A **sessão = doador**: dia01, dia04, dia09, dia11, dia16, dia18 = doadores 1 a 6 (**confirmado pelo Jonas** em 16/11/2026) |
| **Base A** | 460 espectros brutos, pré-processados por nós: airPLS (λ = 10⁵) + envelope inferior + área. Faixa 302–1797 cm⁻¹. O dia01 só tem Controles |
| **Base B** | 370 espectros com a linha de base feita pelo Jonas, mais envelope inferior + área (T1). Única base com FM1 de dia01 (32) |
| **Base A2** | 475 brutos **rotulados pelo Jonas** (`bruto_rotulado_pelo_jonas/`), mesmo pré-processamento da A. Controle 244 · FM1 145 · FM2 86. **Única base com FM1 bruto nos 6 doadores** (inclui 40 FM1 do dia01). Notebooks 21–25 |
| **Base J** | Os 99 espectros selecionados à mão pelo Jonas, tratados por ele no LabSpec (polinômio grau 7 + Savitzky-Golay + área), 849–1701 cm⁻¹. 42 dos 99 são de dia01, incluindo 24 dos 28 FM1 |
| **Corte** | Mantém só os números de onda ≥ X cm⁻¹, aplicado **depois** do pré-processamento, sem renormalizar |

---

## 1. Fluxo de perguntas, respostas e conclusões

### P1. Os dados estão organizados e as sessões estão certas?
**Resposta:** sim, depois de uma correção. Os sufixos de sessão de duas séries de Controle dos brutos estavam trocados.
**Justificativa (01–03):**
- A pasta da baseline do Jonas tem sufixo de sessão consistente em todos os 370 espectros. Casando cada bruto com ela (mesmo grupo, mesmo número de aquisição e correlação da 1ª derivada ≥ 0,99), cada série bruta cai inteira numa única sessão.
- Correções: Controle "dia16" → **dia09**; Controle "dia5132" → **dia16**; séries "-A" → **dia04**; Controle-B → **dia01**.
- Resultado: 6 sessões; **5 pares** Controle × FM1 e 5 pares Controle × FM2 na base A, e **6 pares** para FM1 na base B (com dia01).

- **Confirmação (21):** em 16/11/2026 o Jonas enviou os brutos já rotulados por dia. Em 434 dos 435 arquivos que já existiam em `bruto/`, o dia dele é o mesmo que deduzimos; o 435º (`ERY 1_.txt`) estava sem sessão e é Controle do dia01. Ele confirmou também que **cada dia é um doador**.

**Conclusão:** toda análise por sessão feita antes da correção (`versao-09-11/`) é inválida. Com os pares corretos, os testes por sessão passam a ter poder para chegar a p < 0,05.

### P2. O que domina a variação dos espectros: o grupo ou a sessão?
**Resposta:** a sessão, com folga.
**Justificativa (01–03):** variância das 10 primeiras PCs explicada pelo grupo × pela sessão dentro do grupo:

| Base | Grupo | Sessão |
|---|---|---|
| A | 3,9% | 34,5% |
| B | 5,1% | 44,4% |
| J | 17,5% | 30,4% |

Dentro de uma sessão, Controle × FM separa bem (0,85–0,90). Entre sessões, cai para 0,54–0,63.

**Conclusão:** qualquer validação que deixe espectros da mesma sessão no treino e no teste mede, em boa parte, a sessão. Por isso o protocolo correto é **deixar a sessão inteira de fora** (Etapa 5). A seleção do Jonas concentrou o efeito de grupo (17,5%), mas em grande parte por causa do dia01.

### P3. A linha de base do Jonas está correta?
**Resposta:** não completamente. Ela não toca o zero, como o orientador apontou. Mas o defeito é pequeno e não muda as conclusões.
**Justificativa (02, 03):**
- 368 dos 370 espectros ficam abaixo de −1% do máximo (mínimo mediano −1,8%; pior −4%), sobretudo em 1200–1300 cm⁻¹.
- O envelope inferior corrige isso. A versão corrigida (T1) concorda com a refeita do bruto (T2): correlação ≥ 0,997.
- Com ou sem a correção, as fontes de variação quase não mudam (grupo 5,2% e sessão 46,6% sem correção).
- **T1 e T2 não podem ser misturados:** um classificador distingue os dois tratamentos nos mesmos espectros com 97,6% de acerto. Por isso, cada base tem um único tratamento.

**Conclusão:** corrigir com o envelope inferior e nunca misturar tratamentos numa mesma base.

### P4. A análise do Jonas é reproduzível?
**Resposta:** sim, de forma exata.
**Justificativa (04):** PCA (PC1 43,61% / PC2 20,51%) e PCA-LDA com *leave-one-out* por espectro (Controle 80,4%, FM1 89,3%, FM2 48,0%; bacc **0,73**) iguais aos da dissertação.

**Conclusão:** a execução do Jonas está correta (Etapa 3). As diferenças entre os resultados dele e os nossos vêm do protocolo e da seleção, não de erro de código.

### P5. O 0,73 do Jonas mede a capacidade de reconhecer a exposição em pessoas novas?
**Resposta:** não. Ele é otimista.
**Justificativa (04, 05, 10, 12):**

| Tarefa (base J, PCA-LDA) | *Leave-one-out* por espectro | Sessão de fora | Queda |
|---|---|---|---|
| 3 classes | 0,73 | 0,47 | −0,26 |
| Controle × FM1 | 0,95 | 0,79 | −0,17 |
| Controle × FM2 | 0,67 | 0,31 | −0,37 |

- Em todas as bases, a validação por espectro superestima em ~0,2 (05).
- O gráfico LD1 × LD2 do experimento antigo separa os grupos quase perfeitamente, mas **separa igualmente rótulos sorteados ao acaso** (silhueta 0,87 em A com rótulos aleatórios). É efeito de ajustar e plotar o LDA nos mesmos espectros com muitas variáveis (12).

**Conclusão:** para a monografia, só valem números com a sessão de fora. O gráfico LDA correto é o da sessão de fora (`saidas/lda_projecoes.png`), acompanhado do painel com rótulos embaralhados.

### P6. A seleção manual dos 99 espectros favoreceu a separação?
**Resposta:** no FM2, sim, em parte das sessões. No FM1, não.
**Justificativa (05, 10):**
- Comparando os escolhidos com subconjuntos sorteados da mesma sessão e com o mesmo tratamento: Controle × FM2 na base A dá p combinado = **0,043** (dia09 p = 0,046; dia16 p = 0,023). Controle × FM1: p = 0,30.
- Efeito da seleção na bacc de 3 classes, com o mesmo tratamento: **−0,11 a −0,17** quando se passa dos 92 selecionados para os 370 (10).

**Conclusão:** a exclusão por separação no PCA, criticada pelo orientador (Etapa 2), inflou o resultado. O FM1 não depende da seleção.

### P7. Existe diferença estatística entre Controle e fenilmercúrio? *(pergunta principal)*
**Resposta:** existe, mas é **localizada e modesta**: aparece em bandas da hemoglobina, não no espectro inteiro.
**Justificativa (06, base A, teste t pareado por sessão, correção FDR):**

| Exposição | Banda | Mudança | Sessões | FDR |
|---|---|---|---|---|
| FM1 | 1553 cm⁻¹ | −7,3% | 5 de 5 ↓ | 0,039 |
| FM2 | 1375 cm⁻¹ (oxi-Hb) | +2,4% | 5 de 5 ↑ | 0,006 |
| FM2 | 1640 cm⁻¹ (ν10 heme) | +5,1% | 5 de 5 ↑ | 0,034 |

- O que **não** é demonstrado: o espectro inteiro (PERMANOVA p = 0,19 e 0,38) e as razões de oxigenação, que eram os desfechos primários (↑ em 4 de 5 sessões; p ≈ 0,06). A fluorescência deixa de ser consistente com as sessões corretas.
- Na base B sem dia01, as mesmas bandas se repetem. **O dia01 vai no sentido oposto** às outras sessões.
- Tratando os espectros como independentes, quase tudo daria p < 0,001. Esse é o erro que a estrutura de sessões impede.

**Conclusão:** há um indício consistente e localizado, mas não uma diferença global. Ressalvas: 5 sessões; as bandas são desfechos secundários; com 5 pares, o teste exato de sinais não passa de p = 0,0625.

### P8. Dá para reconhecer a exposição em sessões novas?
**Resposta:** o **FM1, sim**. O **FM2, não foi demonstrado**. Em 3 classes, o desempenho fica perto do acaso.
**Justificativa (07):**

| Tarefa (base A, sessão de fora) | Melhor modelo | bacc | Significância |
|---|---|---|---|
| Controle × FM1 | PCA-LDA | **0,78** [0,63; 0,90] | permutação exata (792 arranjos) p = **0,006** |
| Controle × FM1, só sessões pareadas | PCA-LDA / PLS-DA | 0,77–0,78, acima de 0,5 nas 5 sessões | p = 0,016–0,024 |
| Controle × FM2, só sessões pareadas | PCA-LDA | 0,64, acima de 0,5 em só 3 de 5 | p = 0,14 |
| 3 classes | PLS-DA | 0,44 | p = 0,04–0,10 (no limite) |

- O sinal do FM1 está em componentes de **baixa variância**: com 5 componentes, 0,50; com 20 a 40, 0,77–0,79.
- Em 3 classes, 45–73% dos FM2 viram Controle. É o mesmo padrão do Jonas (52%).

**Conclusão:** a conclusão do Jonas sobre o FM1 se sustenta em sessões novas e sem seleção manual. A conclusão de que o FM2 fica perto do Controle também se confirma.

### P9. Modelos não lineares ou redes profundas superam o PCA-LDA?
**Resposta:** não, em nenhuma tarefa nem base.
**Justificativa (07, 08, 13, 14, 17), Controle × FM1, base A, espectro completo:**

| Família | Modelos | bacc |
|---|---|---|
| Lineares | PCA-LDA, PLS-DA | 0,78 / 0,75 |
| Não lineares clássicos | SVM-RBF, RF, MLP | 0,70 / 0,61 / 0,63 |
| Redes profundas (voto de 3 sementes) | Deep CNN, SANet, RamanNet, RS-MLP (1 semente) | 0,58 / 0,54 / 0,59 / 0,48 |

- Na base A, o pior resultado dos lineares fica acima da melhor semente das redes (08).
- Com cortes, o SVM-RBF (≥ 1100: 0,80) e a RamanNet sem dia01 (≥ 900: 0,77) **empatam** com os lineares, mas não os passam (14, 17).
- Com 5–7 sessões, o bootstrap não sustenta "significativamente pior". A formulação correta é "**não superam**".

- **Base A2 (22–24):** mesma resposta. Com todos os doadores, SVM-RBF e Deep CNN (0,71) **empatam** com o PCA-LDA (0,72); sem o dia01, nenhum passa de 0,73, contra 0,80 do PCA-LDA (P21).

**Conclusão:** com ~20 células por grupo e sessão, e um sinal pequeno em poucas bandas, modelos com mais parâmetros não têm de onde tirar vantagem. Isso responde à Etapa 6.

### P10. Usar o espectro bruto, sem pré-processamento, ajuda?
**Resposta:** não de forma consistente.
**Justificativa (08, 13-T4):**
- Nas redes, a RamanNet no bruto é a melhor rede em 3 classes (0,46) e em FM1 (0,63), mas a média das sementes dela em 3 classes é 0,39. O ganho vem do voto, não do dado bruto.
- Nos lineares, o bruto chega a 0,51–0,56 em 3 classes (PLS-DA bruto completo 0,56; PCA-LDA bruto com corte ≥ 900, 0,53), contra 0,40–0,44 no pré-processado. Nenhuma dessas diferenças é significativa, e os não lineares e as redes no bruto ficam no acaso (0,31–0,46).
- No bruto restam diferenças de intensidade e de fluorescência que podem vir da forma de aquisição (o FM2 é exposto dentro do chip), não da bioquímica.

**Conclusão:** manter o pré-processamento (airPLS + envelope inferior + área).

### P11. Onde está o sinal no espectro?
**Resposta:** em 1300–1800 cm⁻¹, nas bandas da hemoglobina.
**Justificativa (09, 14, 17):**
- O VIP do PLS-DA é estável (correlação 0,94 entre folds) e se concentra em **1531–1654 cm⁻¹** (inclui 1553, 1588 e 1640), em 1308–1416 cm⁻¹ e em 752–756 cm⁻¹. As bandas do notebook 06 aparecem com o mesmo sentido (1553: VIP 1,96; 1640: 2,21; 1375: 1,37).
- Só com ≥ 1300 cm⁻¹, os lineares mantêm a acurácia do espectro completo (A 0,78–0,80; B sem dia01 0,73–0,80).
- **Ressalva:** as mesmas bandas também separam sessões (VIP grupo × VIP sessão: r = 0,83). A 1375 cm⁻¹ é a mais específica do grupo.

**Conclusão:** a interpretação é bioquimicamente plausível. Mas o que sustenta o efeito é a **consistência dentro das sessões pareadas** (06), não a localização das bandas.

**Candidatos a biomarcadores espectrais (06 + 09):**

| Exposição | Banda | Mudança | Sessões | FDR | VIP do PLS-DA |
|---|---|---|---|---|---|
| FM1 | 1553 cm⁻¹ | −7,3% | 5 de 5 ↓ | 0,039 | 1,96 |
| FM2 | 1375 cm⁻¹ (oxi-Hb) | +2,4% | 5 de 5 ↑ | 0,006 | 1,37 |
| FM2 | 1640 cm⁻¹ (ν10 heme) | +5,1% | 5 de 5 ↑ | 0,034 | 2,21 |

Ressalvas que valiam antes do notebook 25:
- as mesmas bandas também separam sessões (r = 0,83);
- havia só 5 sessões pareadas;
- o dia01 ia no sentido oposto (na base B);
- o modelo não generaliza de J para B (19).

### P19. Essas bandas são biomarcadores? *(notebook 25, base A2)*
**Resposta:** a **1375 cm⁻¹ (oxi-Hb) no FM2** é um biomarcador sustentado. A **1553 cm⁻¹ (FM1)** e a **1640 cm⁻¹ (FM2)** são candidatos fortes. São marcadores **de grupo**.
**Justificativa (25):** o doador é a unidade de análise. As hipóteses foram fixadas antes, a busca foi feita deixando um doador de fora e a robustez foi testada em 10 tratamentos.

| Exposição | Banda | Δ médio | Doadores no sentido | Sem viés | Efeito / variação entre pessoas | Robustez | AUC dentro do doador | Veredito |
|---|---|---|---|---|---|---|---|---|
| FM2 | **1375 cm⁻¹** (oxi-Hb) | +2,4% | 5/5 | 4 de 5 folds | **1,9** | 9/10 | 0,63 | **biomarcador sustentado** |
| FM2 | 1640 cm⁻¹ (ν10 heme) | +5,1% | 5/5 | 1 de 5 | 1,3 | 10/10 | 0,74 | candidato forte |
| FM1 | 1553 cm⁻¹ | −6,7% | **6/6** | 1 de 6 | 1,1 | 9/10 | 0,73 | candidato forte |
| FM1 | 887 cm⁻¹ (pós-hoc) | +15% | 6/6 | 4 de 6 | 0,95 | 9/10 | 0,60 | ressalva (efeito do preparo?) |

- Com o FM1 do doador 1 (dado novo da A2), a **1553 cai nos 6 doadores** (p sinais = 0,031, o menor possível). O t pareado com Holm é significativo nas três candidatas (0,001–0,009).
- Cada banda é específica da sua exposição. O que muda é a **intensidade**, não a posição do pico.
- **No FM2, a 1640 sozinha (0,67) classifica melhor que o PLS-DA no espectro inteiro (0,57).**
- A banda **887 cm⁻¹** sobe no FM1, mas desce no FM2 em todos os doadores. Ela é fraca e muda com a linha de base, então provavelmente reflete o preparo e não o mercúrio.

**Conclusão:** há biomarcadores de grupo, coerentes com a hemoglobina. Limites: 5–6 doadores, nenhum ponto passa na FDR do espectro inteiro e a maior parte da variação está entre células (72–88%). Ainda é preciso confirmar em doadores novos.

### P12. Cortar o início do espectro melhora a classificação?
**Resposta:** não melhora o melhor modelo. Ajuda um pouco os modelos mais fracos.
**Justificativa (13, 14, 17):**
- Corte ≥ 900 (13): das 24 comparações com o completo, 5 melhoram pouco (+0,02 a +0,09), e tudo continua perto do acaso em 3 classes.
- Controle × FM1 com cortes de 600 a 1300 (14): o PCA-LDA muda no máximo ±0,02. Escolhendo o corte só no treino, a diferença fica entre −0,04 e +0,03, e a única significativa é uma **piora** (B, −0,04).
- Sem dia01 (17): escolhendo o corte no treino, há ganho pequeno, com IC acima de zero, no PLS-DA de A (+0,03) e no PCA-LDA de B (+0,02; chega a **0,81**). Os cortes de 1000 a 1100 ajudam o PLS-DA e o SVM-RBF (+0,03 a +0,06).

**Conclusão:** usar o **espectro completo**, ou ≥ 900 cm⁻¹, que é equivalente. O corte ≥ 1000–1100 cm⁻¹ entra como análise de sensibilidade para o PLS-DA e o SVM-RBF, não como escolha principal.

### P13. O FM1 fica perto do Controle porque é uma mistura de células expostas e intactas? *(hipótese do orientador)*
**Resposta:** os dados não sustentam essa hipótese.
**Justificativa (15):**
- O FM1 não é mais disperso que o Controle em 1553 cm⁻¹ (razão de DP 0,86 em A e 0,81 em B) nem no espectro inteiro.
- O deslocamento atinge a distribuição inteira, e é até maior na cauda superior.
- Dois grupos de células aparecem só no dia09, e não se confirmam na base B.
- A hipótese de que as células mais afetadas não são medidas (seleção na aquisição) continua possível, mas não é testável sem registros do laboratório.

**Conclusão:** na monografia, entra como limitação e trabalho futuro, não como resultado.

### P14. Qual é o papel da sessão dia01?
**Resposta:** o dia01 é atípico. O efeito do FM1 **não depende** dele, e ele **atrapalha** quando entra na avaliação.
**Justificativa (04, 06, 16, 17):**

| Controle × FM1, PCA-LDA / PLS-DA | Todas as sessões | Avaliado só no dia01 | Avaliado sem o dia01 |
|---|---|---|---|
| J | 0,88 / 0,83 | 0,92 / 0,64 | 0,73 / 0,95 (só 4 FM1) |
| B (com dia01) | 0,71 / 0,69 | **0,48 / 0,43** | 0,79 / 0,77 |
| B sem dia01 (fora de tudo) | **0,78 / 0,75** | — | — |
| A (dia01 só com Controles) | 0,78 / 0,75 | — | 0,79 / 0,75 |

- Modelos treinados nas outras 5 sessões acertam só 16–34% dos FM1 do dia01. No sentido inverso, treinando só no dia01, reconhecem 11–15% dos FM1 das outras sessões.
- Dentro do próprio dia01, a separação é a mais fácil (0,97–0,98), mas a diferença FM1 − Controle vai no **sentido oposto** à das outras sessões (correlação −0,31 em B). Isso é o padrão de um efeito de aquisição ou de lote.
- Sem o dia01, as bases A e B passam a concordar (~0,78), e as redes melhoram na base A (Deep CNN e RamanNet: 0,59 → 0,73).

- **Reavaliação do notebook 02 (seções 10 e 11):** na base B com as 6 sessões, a diferença FM1 − Controle parecia não se repetir entre as sessões (p = 0,11). Sem o dia01, ela se repete (**p = 0,014**), igual à base A. Tirando uma sessão de cada vez, só a retirada do dia01 leva a esse valor. O dia09 também destoa, de forma mais fraca.

- **Base A2 (21–24), com os brutos do FM1 do doador 1:** testando no doador 1, todos os modelos ficam ≤ 0,52 (só a Deep CNN chega a 0,64). Nos doadores 2–6, **tirá-lo do treino não muda** os lineares e os não lineares clássicos (nenhum Δ significativo com as grades ampliadas). Nas redes, piora a Deep CNN (−0,11) e a RamanNet (−0,05). A diferença FM1 − Controle do doador 1 tem correlação −0,21 com a dos outros: cai pouco em 1553 cm⁻¹ e vai no sentido oposto em 1585 e 1640 cm⁻¹ (bandas sensíveis à oxigenação). O dia09 também destoa (−0,27). **A causa não é erro de dados** (rótulos e arquivos confirmados); hipóteses: manipulação/oxigenação da amostra naquele dia ou a biologia do doador. Pergunta pendente ao Jonas: ordem e intervalo entre as medidas de Controle e FM1 no dia01.

**Conclusão:** o 0,88 da base J é, na prática, um resultado do dia01. O efeito que generaliza para outras sessões é **~0,78**. Todo resultado que dependa do dia01 deve ser mostrado com e sem ele.

### P15. Qual fator explica a diferença entre o 0,73 do Jonas e o nosso ~0,40 em 3 classes?
**Resposta:** o protocolo de validação e a seleção manual. O resto é ruído.
**Justificativa (10):**

| Fator | Δ na bacc (3 classes) |
|---|---|
| **Protocolo de validação** (por espectro → sessão de fora) | **−0,15 a −0,41** |
| **Seleção manual** (mesmo tratamento) | **−0,11 a −0,17** |
| Recorte → faixa completa | −0,04 a +0,09 |
| Processamento do Jonas → nosso | −0,01 a +0,10 |
| Modelo (PCA-LDA → PLS-DA) | −0,09 a +0,06 |
| Base B → A | −0,07 a +0,06 |

Só protocolo e seleção superam a oscilação das bases pequenas (~0,1). A automação processa os 469 brutos em ~3 s, sem intervenção manual e com toda exclusão registrada.

**Conclusão:** responde à Etapa 7. Mais espectros não pioram nem melhoram o resultado quando a avaliação é correta.

### P16. Sem o dia01, dá para distinguir o FM2 do Controle?
**Resposta:** não. Nenhum modelo, linear ou não linear, distingue o FM2 do Controle em sessões novas, em nenhuma das três bases.
**Justificativa (18), Controle × FM2, sessão de fora:**

| Modelo | A sem dia01 | A com dia01 | B sem dia01 | B com dia01 | J sem dia01 | J com dia01 |
|---|---|---|---|---|---|---|
| PCA-LDA | **0,58** | 0,58 | **0,55** | 0,47 | 0,56 | 0,32 |
| PLS-DA | 0,50 | 0,48 | 0,48 | 0,53 | 0,55 | 0,35 |
| SVM-RBF | 0,49 | 0,49 | 0,46 | 0,45 | 0,44 | 0,34 |
| Random Forest | 0,52 | 0,47 | 0,45 | 0,47 | 0,48 | 0,25 |
| MLP | 0,49 | 0,50 | 0,44 | 0,54 | 0,63 | 0,46 |

- Em nenhuma base há FM2 de dia01. Tirar o dia01 é tirar só Controles (40 na A, 28 na B, 18 na J).
- **Nada é significativo:** na permutação exata, o menor p é 0,10 sem dia01 e 0,16 com dia01. Todos os ICs incluem 0,50 ou ficam abaixo.
- O melhor é o PCA-LDA nas bases A e B (0,55–0,58), acima de 0,5 em 4 das 5 sessões pareadas, mas por pouco. Os não lineares ficam entre 0,44 e 0,52 e tendem a chamar tudo de Controle (o Random Forest reconhece 14–20% dos FM2).
- O 0,63 da MLP na base J não é um resultado: acima de 0,5 em só 1 de 5 sessões, p = 0,16, 53 espectros.
- As sessões não concordam: o FM2 é reconhecido em dia11 (0,71 a 1,00) e não em dia16 (0,39 a 0,45).
- **Efeito do dia01:** nenhum nas bases A e B. Na base J, com o dia01 todos os modelos ficam abaixo do acaso, porque 94–100% dos Controles de dia01 são classificados como FM2 (18 dos 46 Controles da J são de dia01).

- **Base A2 (22–24):** igual. Completo: 0,41–0,51 em todos os modelos. Sem o dia01, o "melhor" muda conforme a grade (PCA-LDA 0,64 com a grade original; PLS-DA 0,64 [0,54–0,72] com a ampliada, quando o PCA-LDA cai para 0,60). Essa instabilidade indica sinal fraco ou ausente.

**Conclusão:** o dia01 não escondia um efeito do FM2. Tirá-lo só leva a base J ao nível das outras, que é o acaso. A conclusão do Jonas de que o FM2 fica próximo do Controle vale com e sem o dia01.

### P17. Um modelo treinado nos dados do Jonas funciona nos espectros que ele não usou?
**Resposta:** não. O PCA-LDA treinado na base J fica no acaso na base B sem dia01.
**Justificativa (19), validação externa: treino em J inteira, avaliação em B sem dia01, com o mesmo tratamento nas duas (envelope inferior + área em 849–1701 cm⁻¹):**

| Tarefa | Avaliado em | bacc | IC 95% | Sessões > 0,5 | p (permutação exata) |
|---|---|---|---|---|---|
| Controle × FM1 | todo B sem dia01 | 0,49 | [0,40; 0,58] | 1 de 5 | 0,54 |
| Controle × FM1 | só os não usados pelo Jonas | 0,47 | [0,39; 0,55] | 1 de 5 | 0,62 |
| Controle × FM2 | todo B sem dia01 | 0,57 | [0,41; 0,69] | 4 de 5 | 0,22 |
| Controle × FM2 | só os não usados pelo Jonas | 0,50 | [0,32; 0,64] | 3 de 5 | 0,49 |

- **FM1:** o modelo reconhece só 15% dos FM1. Na base J, 24 dos 28 FM1 são de dia01: o modelo aprende "FM1 = dia01", e o dia01 não está na avaliação.
- **FM2:** a pequena vantagem em "todo B" vem dos 52 espectros que estão nas duas bases. Nos espectros independentes, 0,50.
- Com tratamentos diferentes nas duas bases, uma versão anterior deste teste chegava a 0,63 no FM2 (p = 0,03). Com o tratamento igualado, o resultado desaparece: ele vinha da sobreposição e do tratamento.

**Conclusão:** o modelo do Jonas não generaliza para espectros novos. Isso não contradiz a P8: o FM1 **é** reconhecível em sessões novas (0,78), mas só quando o treino tem FM1 de várias sessões (bases A e B). Com o FM1 quase todo de uma sessão atípica, o modelo aprende a sessão.

### P18. Um modelo que só conhece o Controle percebe os expostos como diferentes?
**Resposta:** sim para o FM1, com sinal fraco. Para o FM2, não.
**Justificativa (20), detecção de uma classe:** os detectores são treinados só com Controles, com a sessão inteira de fora. Foram 4 detectores com parâmetros fixos: PCA-T² e PCA-Q (10 PCs), One-Class SVM e Isolation Forest (PCA 20). A métrica é a AUC média dentro da sessão (acaso = 0,50).

| Base | Controle × FM1 | Sessões > 0,5 | p (troca de sinais) | Controle × FM2 |
|---|---|---|---|---|
| **A** | **0,62–0,67** | 4–5 de 5 | **0,031** (3 de 4 detectores) | 0,39–0,47 |
| **A sem dia01** | **0,62–0,70** | **5 de 5** | **0,031** (4 de 4) | 0,38–0,50 |
| B (com dia01) | 0,64–0,67 | 4–5 de 6 | 0,05–0,09 | 0,36–0,41 |
| B sem dia01 | 0,61–0,63 | 3–4 de 5 | 0,13–0,19 | 0,35–0,39 |
| J | 0,66–0,96 | 2–3 de 3 | ≥ 0,125 (só 3 sessões) | 0,43–0,55 |

- **FM1:** na base A sem dia01, os 4 detectores dão AUC > 0,5 nas 5 sessões (p = 0,031, o menor possível com 5 sessões). É uma evidência sem rótulos de exposição no treino de que o efeito existe, e ela não depende do dia01.
- **O sinal é fraco:** a AUC fica em ~0,65, contra 0,78 de acurácia balanceada no PCA-LDA supervisionado. Aceitando ~3–6% de alarme falso, só 10–15% dos FM1 são marcados (bacc 0,53–0,56). Sem rótulos, a variação entre sessões fica por cima das poucas bandas que mudam.
- **FM2:** parece até mais "normal" que o Controle (AUC 0,35–0,50). Isso é coerente com P16. AUC < 0,5 não prova efeito inverso, porque as sessões discordam (dia04 ~0,8; dia09 ~0,25).
- **B e J:** com o dia01, o FM1 é puxado por ele. Sem o dia01, a B fica em 0,60–0,63, não significativo. Na J, os valores altos vêm do dia01 (0,95–0,98).
- O nº de PCs (5–40) muda pouco o resultado em A e B.

**Conclusão:** o teste de uma classe é uma **evidência complementar** de que a diferença do FM1 existe sem que o modelo seja "ensinado" a procurá-la. Para reconhecer a exposição na prática, o modelo supervisionado continua necessário.

### P20. O que muda com os brutos rotulados pelo Jonas (base A2)? *(notebook 21)*
**Resposta:** os rótulos usados até agora estavam certos, e a base bruta fica completa: FM1 nos 6 doadores.
**Justificativa (21):**
- Fontes: 2 áudios do Jonas (transcritos em `dados_espectros/informacoes_sobre_os_dados_jonas/`), 2 `.txt` com as contagens por dia e a pasta `bruto_rotulado_pelo_jonas/` (475 arquivos).
- **1 dia = 1 doador.** As contagens dos `.txt` batem com a pasta.
- **40 FM1 do dia01 em bruto**, que não existiam em `bruto/`. Os 32 FM1 do dia01 da baseline do Jonas são 32 deles (correlação da 1ª derivada 0,992–0,998, pares mútuos).
- **Série ERY 001 (34 Controles "desconhecida")** = dia-piloto de 24/11/2025, descartada pelo Jonas e também por nós. Os arquivos chamados só `ERY_…` são os Controles normais e foram mantidos.
- Linha de base: airPLS + envelope + área → 0 de 475 abaixo de −2% do pico (só com airPLS: 396). QC: nenhum excluído (12 sinalizados).
- Fontes de variação: sessão 34% × grupo 5%. Diferença FM1 − Controle **se repete nos 6 doadores** (p = 0,038); a do FM2 não (p = 0,14). Dentro do doador 0,86–0,88; entre doadores 0,54–0,57.

**Conclusão:** a **A2** (`saidas/dados_bruto_jonas.csv`) é a base bruta mais completa e mais bem rotulada. Ela substitui a A quando se quer usar todos os doadores.

### P21. Na base A2, com e sem o dia01, qual modelo reconhece a exposição? *(notebooks 22–24)*
**Resposta:** o **FM1 é reconhecido** em doador novo; o **FM2 não**. O melhor é o **PCA-LDA**; nenhum não linear ou rede o supera.
**Justificativa (22, 23, 24), doador de fora, validação aninhada, grades ampliadas pela regra da borda (23–24):**

| Controle × FM1 | Completo | Sem dia01 |
|---|---|---|
| **PCA-LDA** | 0,72 [0,60–0,84] | **0,80 [0,70–0,90]** |
| PLS-DA | 0,71 [0,54–0,88] | 0,78 [0,70–0,85] |
| SVM-RBF | 0,71 [0,61–0,80] | 0,73 [0,61–0,87] |
| Random Forest / MLP | 0,58 / 0,58 | 0,63 / 0,61 |
| Deep CNN / SANet / RamanNet (voto de 3 sementes) | 0,71 / 0,58 / 0,67 | 0,63 / 0,63 / 0,68 |
| **Controle × FM2** (todos os modelos) | 0,41–0,58 | 0,43–0,64 (nenhum estável) |

- Ao tirar o dia01 saem **41 Controles e 40 FM1** (tarefa FM1) e **41 Controles e 0 FM2** (tarefa FM2).
- **Grades (23, 24):** na grade original, a escolha caiu na borda em 59–68% dos folds (PCA-LDA, PLS-DA, γ do SVM). Ampliadas, caem para 18–27%, e o SVM e o RF ficam no interior da grade. O ganho é pequeno: só o PCA-LDA muda (+0,04 no completo, significativo; +0,03 sem dia01). O α da MLP é irrelevante (predições idênticas).
- A "melhora sem o dia01" vem de **não testar** no doador 1, não de ele atrapalhar o treino (P14).
- Não lineares e redes classificam a maioria dos FM2 como Controle (RF: 84–91%; SANet sem dia01: 94%).

**Conclusão:** com os 6 doadores em bruto, o resultado da base A se confirma (~0,72 com todos; ~0,80 sem o doador 1). Coerente com a orientação de 14/11: com poucos dados o linear vence, e os não lineares (SVM, Deep CNN) chegam perto só com mais dados (base completa).

### P22. Modelos treinados só com Controles reconhecem os Controles de outro experimento? *(notebook 26)*
**Resposta:** não (exceto, em parte, o PCA-Q com o corte 900–1800 cm⁻¹ nos espectros centrais).
**Justificativa (26), dados externos (Controle × Aquecidas, central e periferia):**
- 83 espectros externos rotulados da faixa 300–2000 cm⁻¹ foram levados ao eixo de A2/B (302–1797 cm⁻¹) e tratados como a base B (envelope inferior + área); 77 passaram no QC (`dados_espectros/externo_controle_aquecidas/externo_302-1797.csv`). A faixa 2450–3400 cm⁻¹ e as pastas sem rótulo de grupo não são usadas.
- Os 4 detectores de uma classe foram treinados só com os nossos Controles sem dia01 (A2: 203; B: 161; FM1 e FM2 não entram) e testados em todos os Controles externos (15 centrais e 12 da periferia). Controles externos aceitos (treino em A2 / treino em B):

| Detector | Central (de 15) | Periferia (de 12) | Central, corte 900–1800 | Periferia, corte 900–1800 |
|---|---|---|---|---|
| PCA-T² | 0 / 0 (0,00 / 0,00) | 0 / 0 (0,00 / 0,00) | 0 / 0 (0,00 / 0,00) | 0 / 0 (0,00 / 0,00) |
| PCA-Q | 2 / 9 (0,13 / 0,60) | 0 / 3 (0,00 / 0,25) | 8 / 11 (0,53 / 0,73) | 0 / 3 (0,00 / 0,25) |
| One-Class SVM | 0 / 0 (0,00 / 0,00) | 0 / 0 (0,00 / 0,00) | 0 / 0 (0,00 / 0,00) | 0 / 0 (0,00 / 0,00) |
| Isolation Forest | 0 / 0 (0,00 / 0,00) | 0 / 2 (0,00 / 0,17) | 0 / 0 (0,00 / 0,00) | 0 / 0 (0,00 / 0,00) |

- Os mesmos modelos aceitam **95%** (0,95) dos nossos Controles de doador novo. A rejeição dos externos vem da diferença entre experimentos (picos de 1585 e 1640 cm⁻¹ cerca de 35% mais altos), não de serem células alteradas. O corte 900–1800 cm⁻¹ só ajuda o PCA-Q nos centrais, porque a diferença está nas bandas principais, que continuam dentro do corte.

**Conclusão:** responde à Etapa 6. Um detector treinado só nos nossos Controles não reconhece como Controle as hemácias controle de outro experimento. Para usar dados de outra origem seria preciso calibrar com amostras dessa origem. Com 15 + 12 espectros de um único dia, o resultado é indicativo.

### P23. A região 1520–1660 cm⁻¹ sozinha separa Controle × FM1 em um doador novo? *(notebook 27)*
**Resposta:** sim, de forma parcial, sem o dia01: acurácia balanceada de **0,68** na A2 e **0,70** na B (acaso = 0,50).
**Justificativa (27), PCA-LDA, doador de fora, sem dia01 (5 doadores):**
- No recorte 1520–1660 cm⁻¹ (44 pontos), **com a linha de base refeita dentro do corte** (para o espectro tocar o zero): bacc **0,68** na A2 (acerta 70% dos Controles e 66% dos FM1) e **0,70** na B (68% dos Controles e 72% dos FM1).
- Sem refazer a linha de base dentro do corte, os valores eram 0,69 (A2) e 0,65 (B): a correção quase não muda a A2 e aproxima a B dela.
- Em versões anteriores (corte 1500–1650 cm⁻¹), com o dia01 em tudo a bacc foi 0,50 (A2) e 0,46 (B); com o dia01 só no teste, 0,59 e 0,55. O que derruba o desempenho é **testar no dia01**.
- Na borda direita (~1650–1660 cm⁻¹) o espectro fica levemente abaixo de zero, efeito da suavização auxiliar usada para achar o envelope.

**Conclusão:** sem o dia01, a região 1520–1660 cm⁻¹ sozinha carrega parte do sinal de Controle × FM1 (~0,68–0,70 nas duas bases, doadores 2–6), mas fica abaixo do espectro completo.

### P24. Com o pré-processamento do TCC com suavização, o PCA-LDA separa as 3 classes, Controle × FM2 e Controle × FM1, com e sem o dia01? *(notebook 28)*
**Resposta:** separa bem **Controle × FM1** (**0,87** na A2 e **0,85** na B sem dia01; **0,76** com dia01). **Controle × FM2** não passa do acaso com dia01 (0,50) e chega no máximo a 0,60 sem dia01 (só na A2); por isso, as **3 classes** ficam pouco acima do acaso (0,45–0,52).
**Justificativa (28), PCA-LDA, doador de fora:**
- Pré-processamento do TCC (remoção de raios cósmicos com z > 7, linha de base e normalização por área) com a **suavização Savitzky-Golay (janela 5, grau 2) ligada** depois da linha de base e antes da área. Nenhum raio cósmico foi encontrado e nenhum espectro foi excluído (A2 = 475, B = 370).
- **Nas tarefas de 2 classes, o modelo é treinado do zero só com os dados das duas classes.**

| Cenário | A2 | B | Acaso |
|---|---|---|---|
| 1. 3 classes, com dia01 | 0,47 | 0,45 | 0,33 |
| 2. Controle × FM2, com dia01 | 0,50 | 0,50 | 0,50 |
| 3. 3 classes, sem dia01 | 0,52 | 0,49 | 0,33 |
| 4. Controle × FM2, sem dia01 | 0,60 | 0,48 | 0,50 |
| 5. Controle × FM1, com dia01 | 0,76 | 0,76 | 0,50 |
| 6. Controle × FM1, sem dia01 | **0,87** | **0,85** | 0,50 |

- Nas 3 classes, o FM2 fica entre 26% e 30% de acerto (abaixo do acaso de 0,33), e a maior parte dele (48% a 58%) é classificada como Controle.
- **Controle × FM1 é a comparação que funciona:** 0,76 com dia01 e 0,85–0,87 sem dia01, acima do notebook 16 sem suavização (B: 0,71 com dia01 e 0,78 sem dia01).
- Tirar o dia01 melhora as 3 classes nas duas bases, sobretudo no FM1. Em Controle × FM2, a melhora só aparece na A2 (0,60 vs. 0,48 na B).
- Nas 3 classes, o nº de componentes escolhido bate no teto da grade da automação (80) em 11 das 22 escolhas (e em 8 das 22 em Controle × FM1).

**Conclusão:** com suavização, o PCA-LDA melhora em Controle × FM1 nas duas bases, enquanto Controle × FM2 e 3 classes mantêm o mesmo diagnóstico anterior.

### P25. Repetindo o notebook 17 com suavização e com a faixa 1500–1660 cm⁻¹, o que muda? *(notebook 29)*
**Resposta:** a suavização **melhora os modelos lineares** (~+0,05 nas duas bases; o PCA-LDA no espectro completo vai a **0,82** na A2 e **0,84** na B), mas **não ajuda as redes profundas nem a MLP**, que **pioram na A2**. A faixa 1500–1660 cm⁻¹ sozinha é pior que o espectro completo, e escolher o corte no treino não traz ganho claro.
**Justificativa (29), Controle × FM1 sem o dia01 (5 doadores; A2 = 308, B = 240; mesmos modelos e grades do notebook 17):**

| Base | Modelo | Completo: 17 → 29 | Melhor corte (29) | 1500–1660 |
|---|---|---|---|---|
| A2 | PCA-LDA | 0,77 → **0,82** | 0,86 (≥ 1300) | 0,70 |
| A2 | PLS-DA | 0,74 → **0,82** | 0,82 (completo) | 0,67 |
| A2 | SVM-RBF | 0,71 → 0,78 | 0,81 (≥ 1100) | 0,64 |
| A2 | Random Forest | 0,62 → 0,61 | 0,66 (≥ 1300) | 0,63 |
| A2 | MLP | 0,66 → 0,57 | 0,72 (≥ 900) | 0,57 |
| A2 | Deep CNN | 0,73 → 0,64 | 0,71 (≥ 1200) | 0,65 |
| A2 | RamanNet | 0,73 → 0,67 | 0,76 (≥ 1200) | 0,65 |
| B | PCA-LDA | 0,78 → **0,84** | 0,86 (≥ 1100) | 0,70 |
| B | PLS-DA | 0,75 → **0,80** | 0,81 (≥ 900) | 0,65 |
| B | SVM-RBF | 0,71 → 0,75 | 0,81 (≥ 1100) | 0,61 |
| B | Random Forest | 0,62 → 0,63 | 0,65 (≥ 1000 / ≥ 1300) | 0,66 |
| B | MLP | 0,56 → 0,54 | 0,68 (≥ 900) | 0,64 |
| B | Deep CNN | 0,62 → 0,64 | 0,72 (≥ 1000) | 0,67 |
| B | RamanNet | 0,70 → 0,69 | 0,79 (≥ 1100) | 0,69 |

- **A suavização melhora os lineares nas duas bases:** +0,05 a +0,06 em média sobre todos os cortes, com ganho maior no FM1 (+0,07 a +0,08) do que no Controle (+0,03). O PCA-LDA no espectro completo passa de 0,77–0,78 para **0,82–0,84**, e o PLS-DA de 0,74–0,75 para **0,80–0,82**.
- **Não ajuda as redes profundas nem a MLP:** no espectro completo da A2, pioram a Deep CNN (0,73 → 0,64), a RamanNet (0,73 → 0,67) e a MLP (0,66 → 0,57); na B ficam praticamente iguais (RamanNet 0,70 → 0,69; MLP 0,56 → 0,54; Deep CNN 0,62 → 0,64). O SVM-RBF melhora no completo (+0,04 a +0,07). Em média sobre todos os cortes, os não lineares variam entre −0,00 e +0,02 e as redes entre −0,02 e +0,01. Por isso, não se deve dizer que a suavização melhora os modelos de forma geral.
- **Cortes ≥ 900 a ≥ 1300 cm⁻¹:** das 112 comparações com o completo, 29 melhoram e 7 pioram (contra ~6 esperadas por acaso). As melhoras se concentram em modelos abaixo dos lineares (RamanNet 8, Deep CNN 7, Random Forest 7, MLP 4). **Escolhendo o corte só com o treino, não há ganho claro:** os intervalos de confiança do Δ contêm o zero nos 4 casos (de −0,03 a +0,04).
- **Faixa 1500–1660 cm⁻¹ sozinha:** é pior que o espectro completo para os lineares (0,65–0,70) e piora em 4 das 16 comparações (a exceção é a SANet na B, 0,73). A silhueta de PCA(10)-LDA fica em 0,16–0,19 (A2) e 0,23–0,26 (B) nos cortes amplos, mas cai para ~0,11 em 1500–1660 cm⁻¹.
- **Limitação da comparação 17 × 29:** na B os espectros são exatamente os mesmos; na A2 (rótulos do Jonas, sem a série piloto ERY 001) há pequena diferença de composição em relação à base A do notebook 17.

**Conclusão e decisão de pré-processamento (19/11/2026):** os lineares continuam os melhores, agora com mais folga (0,82–0,84 no completo com a grade dos notebooks; 0,85–0,87 com a grade da automação no notebook 28), e o espectro completo segue preferível a recortes. **Decisão:** **a partir de 19/11, o pré-processamento do TCC e da automação inclui a suavização Savitzky-Golay (janela 5, grau 2)** aplicada depois da correção de linha de base e antes da normalização por área, pelo ganho consistente nos modelos lineares em Controle × FM1 nas duas bases (notebooks 28–29).

### Síntese das conclusões
1. **A análise do Jonas foi executada corretamente**, mas o 0,73 é otimista (protocolo e seleção). A conclusão sobre o FM1 se sustenta; a conclusão sobre o FM2 se confirma.
2. **Existe diferença, localizada:** 1553 cm⁻¹ no FM1; 1375 e 1640 cm⁻¹ no FM2. Ela é reprodutível nas 5 sessões pareadas, mas não aparece no espectro inteiro.
3. **O FM1 é reconhecível em pessoas/sessões novas** (~0,78; p = 0,006). **O FM2 não é**, com ou sem o dia01, em nenhuma base e com nenhum modelo (0,44–0,58; p ≥ 0,10).
4. **Modelos lineares são os melhores.** Nenhum não linear ou rede os supera.
5. **O dia01 é atípico** e não sustenta o resultado; o efeito existe sem ele. Um modelo treinado só na base J, onde o FM1 é quase todo de dia01, fica no acaso em espectros novos (0,47–0,50).
6. **Sem rótulos, o FM1 ainda aparece como diferente** (detecção de uma classe, base A, 5 de 5 sessões, p = 0,031), mas com sinal fraco (AUC ~0,65). O FM2 não aparece.
7. **Os rótulos estão confirmados (A2):** cada sessão é um doador, e o FM1 agora existe em bruto nos 6 doadores. Com eles, o FM1 continua reconhecível (PCA-LDA 0,72 com todos; 0,80 sem o doador 1) e o FM2 não. O doador 1 é atípico por resposta biológica ou de preparo, não por erro de dados.
8. **Ampliar as grades pela regra da borda não muda as conclusões** (Δ ≤ 0,04).
9. **Limitação geral:** os mesmos 5–6 doadores serviram para todas as decisões de método. Não existe um conjunto de teste intocado.
10. **Detectores de uma classe não transferem entre experimentos (P22):** treinados só nos nossos Controles (aceitam 95% de doador novo), rejeitam quase todos os Controles externos (0 de 15 centrais e 0 de 12 da periferia no PCA-T² e no One-Class SVM; só o PCA-Q aceita parte dos centrais, 8/15 e 11/15 com corte 900–1800 cm⁻¹), por diferença de intensidade nas bandas principais entre experimentos.
11. **A faixa 1520–1660 cm⁻¹ (ou 1500–1660 cm⁻¹) carrega parte do sinal, mas não todo (P23, P25):** sozinha, separa Controle × FM1 sem dia01 com 0,68 (A2) e 0,70 (B) no PCA-LDA, abaixo do espectro completo.
12. **A suavização Savitzky-Golay (janela 5, grau 2) melhora os lineares, mas não as redes nem a MLP (P24, P25):** em Controle × FM1 sem dia01, o PCA-LDA sobe ~+0,05 no espectro completo (0,77 → 0,82 na A2 e 0,78 → 0,84 na B com a grade do notebook 17; 0,87 na A2 e 0,85 na B com a grade da automação, e 0,76 com dia01). Já as redes profundas e a MLP não melhoram e pioram na A2 (Deep CNN 0,73 → 0,64; RamanNet 0,73 → 0,67; MLP 0,66 → 0,57). Controle × FM2 continua no acaso (0,48–0,60).
13. **Decisão de pré-processamento (19/11/2026):** a partir de 19/11, o pipeline do TCC e da automação inclui a suavização SG (janela 5, grau 2) depois da linha de base e antes da normalização por área.

---

## 2. Quais modelos usar na monografia

> **Nota (19/11/2026):** os números desta seção e das tabelas do item 3 são **sem suavização** (notebooks 01–24). Com a suavização SG (janela 5, grau 2) adotada a partir de 19/11, o PCA-LDA em Controle × FM1 sem dia01 no espectro completo vai a **0,82** (A2) e **0,84** (B) com as grades dos notebooks (P25), e a **0,87** (A2) e **0,85** (B) com a grade da automação (P24).

**Recomendação:** usar **PCA-LDA** como modelo principal, **PLS-DA** como segundo linear e para a interpretação, **SVM-RBF** como representante não linear, e **RamanNet** como representante das redes profundas. RF, MLP e Deep CNN entram na tabela comparativa; SANet e RS-MLP podem ir para um apêndice.

| Modelo | Papel na monografia | Por quê |
|---|---|---|
| **PCA-LDA** | **Principal e referência** | Melhor ou empatado em todas as tarefas e bases (A 0,78; B sem dia01 0,78–0,81). É o modelo do Jonas, o que permite a reprodução exata (Etapa 3) e a comparação direta. Componentes de 5 a 40 escolhidos por validação aninhada |
| **PLS-DA** | Segundo linear e **interpretação** | Empata com o PCA-LDA (0,75; 0,77–0,79 com corte ≥ 1000–1100). O VIP é estável e mostra as bandas do notebook 06 (Etapa 6 e parte de interpretação) |
| **SVM-RBF** | Representante não linear clássico | Pedido pelo orientador. É o melhor não linear (0,70 no completo; 0,80 em A com ≥ 1100; 0,77 em B sem dia01; **A2: 0,71 / 0,73**) e acerta acima de 0,5 nas 5 sessões |
| Random Forest | Tabela comparativa | Pedido pelo orientador. Fica abaixo (0,61), acima de 0,5 em só 3 de 5 sessões |
| MLP | Tabela comparativa ("rede neural" simples) | Pedido pelo orientador. Fica abaixo (0,63) |
| **RamanNet** | Representante das redes profundas | A rede mais estável e com melhores resultados (0,59 → 0,73 sem dia01; 0,77 com ≥ 900 sem dia01) |
| Deep CNN | Tabela comparativa | Segunda melhor rede (0,73 sem dia01 na base A), mas varia mais entre sementes. **Na A2 com todos os doadores é a melhor rede (0,71)** e a única que acerta o doador 1 (0,64) |
| SANet, RS-MLP | Apêndice ou só uma menção | SANet prevê tudo como Controle em vários cenários. RS-MLP fica no acaso, é lento e tem só 1 semente |

**Como apresentar:**
- **Base principal: A2** (brutos rotulados pelo Jonas, 6 doadores, 100% reprocessável). A **A** fica como versão anterior (sem FM1 do dia01). **B** como confirmação, com e sem dia01. **J** só para a reprodução do Jonas e para mostrar o efeito do protocolo e da seleção.
- **Pré-processamento:** airPLS + envelope inferior + área, no **espectro completo** (a partir de 19/11, inclui também a **suavização Savitzky-Golay com janela 5 e grau 2** depois da linha de base e antes da área; ver P24 e P25). O corte ≥ 1000–1100 cm⁻¹ entra como análise de sensibilidade.
- **Tarefas:** reportar as três (3 classes, Controle × FM1, Controle × FM2). O resultado central é **Controle × FM1**.
- **Número a citar:** PCA-LDA, base **A2**, Controle × FM1 (grade ampliada, notebook 23, **sem suavização**): **0,72** [0,60; 0,84] com os 6 doadores e **0,80** [0,70; 0,90] sem o doador 1. Na base A: 0,78 [0,63; 0,90], permutação exata p = 0,006; na B sem dia01: 0,78. (**Com suavização**, sem dia01: **0,82** na A2 e **0,84** na B com as grades dos notebooks, P25; **0,87** na A2 e **0,85** na B com a grade da automação, e **0,76** com dia01, P24.)
- **Formulação:** "os modelos não lineares e as redes **não superam** o PCA-LDA", e não "são significativamente piores".

**Entrada de cada modelo: espectro direto ou componentes do PCA** (verificado no código em 2026-11-16). Nenhum modelo recebe um PCA calculado antes da validação. Todos partem do espectro pré-processado completo. Quando há PCA, ele está **dentro do pipeline** e é reajustado em cada dobra só com o treino, então a sessão de teste nunca entra nas componentes (sem vazamento).

| Modelo | O classificador recebe | Código |
|---|---|---|
| PCA-LDA | **componentes do PCA** (5–40, escolhidos na validação interna) | `modelos.py` (`definir_modelos`) |
| PLS-DA | espectro direto (as variáveis latentes do PLS usam os rótulos, então não é PCA) | `modelos.py` (`PLSDA`) |
| SVM-RBF | espectro direto, padronizado | `modelos.py` |
| Random Forest | espectro direto | `modelos.py` |
| MLP | **componentes**: padronização → PCA(30) → MLP | `modelos.py` |
| Deep CNN, SANet, RamanNet | espectro direto, padronizado com a média e o desvio do treino interno | `redes.py` (`avaliar_lolo_rede`) |
| Detectores de uma classe (20) | **componentes**: PCA(10) no T²/Q; PCA(20) no One-Class SVM e no Isolation Forest, ajustado só nos Controles do treino | notebook 20 |
| Projeções LD1 × LD2 (12, 13) | componentes de PCA(K)-LDA. A exceção é o gráfico que reproduz o `.old`, com LDA sem PCA | notebooks 12, 13 |

Na monografia, deixar explícito que só o PCA-LDA, o MLP e os detectores de uma classe trabalham com componentes. Os demais usam o espectro completo.

---

## 3. Ranking das 15 melhores acurácias balanceadas

> **Nota (19/11/2026):** os números dos rankings abaixo (3.1, 3.2 e 3.3) são **sem suavização** (exceto a base J, tratada pelo Jonas). Com a suavização Savitzky-Golay (janela 5, grau 2), o PCA-LDA em Controle × FM1 sem dia01 no espectro completo vai a **0,82** (A2) e **0,84** (B) com as grades dos notebooks (P25), e a **0,87** (A2) e **0,85** (B) com a grade da automação (P24).

Todos os valores abaixo são de **sessão inteira de fora**. Não entram no ranking os números otimistas, que não medem generalização: *leave-one-out* por espectro (J 0,95), resubstituição do LDA (1,00) e separação dentro da sessão (dia01 0,97–0,98).

Todos os resultados do ranking são da tarefa **Controle × FM1** (sem FM2). O melhor valor de 3 classes é 0,56 (PLS-DA no espectro **bruto, sem pré-processamento**, base A, notebook 13-T4; ver a ressalva em P10). Com pré-processamento, é 0,44 (PLS-DA, base A). O melhor de Controle × FM2 é 0,64 (PCA-LDA, só sessões pareadas, base A).

Os notebooks 18 (Controle × FM2) e 19 (treino em J, avaliação em B) não entram no ranking: os melhores valores deles são 0,63 e 0,57, sem significância (P16 e P17).

Quando o mesmo resultado aparece em mais de um notebook, ele é listado uma vez, com todos os notebooks.

**Legenda do pré-processamento:**
- **A:** sim, nosso pipeline a partir dos brutos (airPLS + envelope inferior + área).
- **B:** sim, linha de base do Jonas + envelope inferior + área (T1).
- **J:** sim, tratamento do Jonas no LabSpec (polinômio grau 7 + SG + área), 849–1701 cm⁻¹.

### 3.1 Ranking geral (todas as bases)

| # | Modelo | bacc | Base | Pré-processado | Corte | dia01 | Notebook | Confiabilidade |
|---|---|---|---|---|---|---|---|---|
| 1 | PLS-DA | **0,946** | J | Sim (Jonas) | completo (849–1701) | no treino; **fora da avaliação** | 16 | ⚠️ Baixa: só 4 FM1 avaliados |
| 2 | PCA-LDA | **0,917** | J | Sim (Jonas) | completo | **fora do treino; avaliado só no dia01** | 16 | ⚠️ Baixa: mede só o dia01; na base B o mesmo teste dá 0,48 |
| 3 | PCA-LDA | **0,911** | J | Sim (Jonas) | **escolhido no treino** (≥ 1000 a completo) | com dia01 | 14 | ⚠️ Média-baixa: 42 de 74 espectros do dia01 |
| 4 | PCA-LDA | **0,900** | J | Sim (Jonas) | ≥ 1100 (escolhido olhando o teste) | com dia01 | 14 | ⚠️ Baixa: corte otimista; J oscila de 0,70 a 0,90 entre cortes |
| 5 | Deep CNN (3 sementes) | **0,884** | J | Sim (Jonas) | ≥ 1000 | com dia01 | 14 | ⚠️ Baixa: redes instáveis na J |
| 6 | PCA-LDA | **0,882** | J | Sim (Jonas) | completo | com dia01 | 07, 13 (T1), 14, 16 | ⚠️ Média-baixa: é, na prática, o dia01 |
| 7 | PLS-DA | **0,873** | J | Sim (Jonas) | ≥ 1000 | com dia01 | 14 | ⚠️ Baixa |
| 8 | RamanNet (3 sementes) | **0,873** | J | Sim (Jonas) | ≥ 1000 | com dia01 | 14 | ⚠️ Baixa |
| 9 | PCA-LDA | **0,853** | J | Sim (Jonas) | ≥ 900 | com dia01 | 13 (T3), 14 | ⚠️ Baixa |
| 10 | PLS-DA | **0,837** | J | Sim (Jonas) | ≥ 1200 | com dia01 | 14 | ⚠️ Baixa |
| 11 | Deep CNN (3 sementes) | **0,834** | J | Sim (Jonas) | ≥ 1200 | com dia01 | 14 | ⚠️ Baixa |
| 12 | RamanNet (3 sementes) | **0,827** | J | Sim (Jonas) | completo | com dia01 | 13 (T1), 14, 16 | ⚠️ Baixa: varia de 0,54 a 0,81 entre sementes sem dia01 |
| 13 | PLS-DA | **0,826** | J | Sim (Jonas) | completo | com dia01 | 07, 13 (T1), 14, 16 | ⚠️ Média-baixa |
| 14 | PLS-DA | **0,823** | J | Sim (Jonas) | ≥ 1100 | com dia01 | 14 | ⚠️ Baixa |
| 15 | RamanNet (3 sementes) | **0,821** | J | Sim (Jonas) | completo | no treino; **fora da avaliação** | 16 | ⚠️ Baixa: só 4 FM1 avaliados |

**Leitura:** os 15 primeiros são todos da base J. Isso **não** indica que a base J é melhor: 24 dos 28 FM1 dela são do dia01, que separa muito bem por dentro mas não generaliza (P14). Com 74 espectros e 6 sessões, os valores oscilam até ~0,2 entre cortes vizinhos. O primeiro resultado fora da J é o 20º (B, PCA-LDA, corte escolhido no treino, sem dia01, 0,805).

### 3.2 Ranking das bases A e B (os resultados que generalizam; para a monografia, usar junto com a 3.3, base A2)

| # | Modelo | bacc | Base | Pré-processado | Corte | dia01 | Notebook | Observação |
|---|---|---|---|---|---|---|---|---|
| 1 | PCA-LDA | **0,805** | B | Sim (Jonas + T1) | **escolhido no treino** (≥ 900 a ≥ 1300) | **sem dia01** (fora do treino, da validação e da avaliação) | 17 | Estimativa honesta: corte escolhido sem olhar o teste; +0,02 sobre o completo, IC > 0 |
| 2 | SVM-RBF | **0,804** | A | Sim (nosso) | ≥ 1100 (olhando o teste) | com dia01 (só Controles) | 14 | Otimista; +0,10 sobre o completo do SVM |
| 3 | PCA-LDA | **0,802** | A | Sim (nosso) | ≥ 1100 (olhando o teste) | com dia01 (só Controles) | 14 | Otimista; +0,02 sem diferença clara |
| 4 | PCA-LDA | **0,799** | B | Sim (Jonas + T1) | ≥ 1300 | sem dia01 | 17 | Só a região 1300–1800 cm⁻¹ |
| 5 | PCA-LDA | **0,796** | B | Sim (Jonas + T1) | ≥ 1100 | sem dia01 | 17 | — |
| 6 | PLS-DA | **0,796** | A | Sim (nosso) | ≥ 1300 | com dia01 (só Controles) | 14 | Só a região 1300–1800 cm⁻¹ |
| 7 | PCA-LDA | **0,795** | B | Sim (Jonas + T1) | ≥ 600 | sem dia01 | 17 | +0,01 sobre o completo, IC > 0 |
| 8 | PCA-LDA | **0,793** | A | Sim (nosso) | completo | no treino (só Controles); **fora da avaliação** | 16 | 105 FM1 avaliados |
| 9 | PLS-DA | **0,791** | A | Sim (nosso) | ≥ 1100 | sem dia01 | 17 | +0,06 sobre o completo, IC > 0 |
| 10 | PCA-LDA | **0,789** | B | Sim (Jonas + T1) | ≥ 1000 | sem dia01 | 17 | — |
| 11 | PCA-LDA | **0,789** | A | Sim (nosso) | ≥ 900 | com dia01 (só Controles) | 13 (T3), 14 | — |
| 12 | PCA-LDA | **0,787** | A | Sim (nosso) | ≥ 1000 | com dia01 (só Controles) | 14 | — |
| 13 | PCA-LDA | **0,786** | B | Sim (Jonas + T1) | completo | no treino; **fora da avaliação** | 16 | 79 FM1 avaliados |
| 14 | PCA-LDA | **0,786** | B | Sim (Jonas + T1) | ≥ 900 | sem dia01 | 17 | — |
| 15 | PCA-LDA | **0,784** | A | Sim (nosso) | ≥ 1300 | com dia01 (só Controles) | 14 | — |

Logo abaixo, com 0,783, ficam os dois resultados de referência no **espectro completo**: PCA-LDA na base **A** com dia01 (07, 13-T1, 14; permutação exata p = 0,006) e na base **B sem dia01** (16, 17).

**Leitura do ranking A/B:**
- **12 dos 15 são PCA-LDA**, e os outros três são PLS-DA (2) e SVM-RBF (1). Nenhuma rede profunda entra; a melhor fica em 0,772 (RamanNet, A, ≥ 900, sem dia01).
- Os 15 valores ficam entre **0,78 e 0,81**: a diferença entre o 1º e o 15º (0,02) é menor que a incerteza (IC 95% do PCA-LDA em A: [0,63; 0,90]). Na prática, **todos empatam com o PCA-LDA no espectro completo (0,78)**.
- Os cortes escolhidos olhando o teste (#2, #3 e os demais cortes fixos) são otimistas. As estimativas honestas de "escolher um corte" são a #1 (0,805) e as linhas com "escolhido no treino" do notebook 14 (A 0,78; B 0,68).

### 3.3 Base A2 (brutos rotulados pelo Jonas, 6 doadores) — notebooks 22–24

Controle × FM1, espectro completo, doador inteiro de fora. Grades ampliadas (23, 24) para os clássicos; redes com voto de 3 sementes.

| # | Modelo | bacc | IC 95% | dia01 | Notebook |
|---|---|---|---|---|---|
| 1 | **PCA-LDA** | **0,803** | [0,70; 0,90] | sem dia01 | 23, 24 |
| 2 | PLS-DA | 0,776 | [0,70; 0,85] | sem dia01 | 22, 23 |
| 3 | SVM-RBF | 0,733 | [0,61; 0,87] | sem dia01 | 23, 24 |
| 4 | PCA-LDA | 0,721 | [0,60; 0,84] | com dia01 | 23, 24 |
| 5 | PLS-DA | 0,714 | [0,54; 0,88] | com dia01 | 22, 23 |
| 6 | SVM-RBF | 0,706 | [0,61; 0,80] | com dia01 | 23, 24 |
| 7 | Deep CNN | 0,705 | [0,64; 0,78] | com dia01 | 22, 24 |
| 8 | RamanNet | 0,681 | [0,62; 0,74] | sem dia01 | 22, 24 |

**Leitura:** com os 6 doadores, quatro modelos (PCA-LDA, PLS-DA, SVM-RBF, Deep CNN) empatam em ~0,71–0,72. Sem o doador 1, os lineares se destacam (0,78–0,80). Os valores "sem dia01" e "com dia01" não testam os mesmos espectros; nos mesmos doadores 2–6, a diferença entre os cenários não é significativa nos modelos clássicos (P14, P21).
