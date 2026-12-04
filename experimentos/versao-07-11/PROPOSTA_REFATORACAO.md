# Proposta de refatoração dos experimentos — sessões corretas pela `baseline_pelo_jonas`

> **Data:** 2026-11-08 (seção 3.7, tratamento da baseline e **seção 0 — nova estrutura** acrescentados em 2026-11-09). **Status:** proposta, **não aplicada**. Nada foi reexecutado desde a descoberta descrita aqui.
> **Para quem retomar em um novo chat:** este documento reúne todo o contexto necessário. Leia também `experimentos/README.md` (fluxo dos notebooks) e a memória do projeto.


> ⚠️ **Atualização de 2026-11-09 — nova estrutura de notebooks (seção 0).** O usuário pediu uma reorganização: os notebooks antigos vão para `experimentos/versao-09-11/` (com saídas) e são criados notebooks novos, começando por **um notebook de dados para cada pasta** (bruto, baseline, selecionados). A **seção 0 abaixo prevalece** sobre o mapeamento por notebook das seções 4.2–4.4. As descobertas (seção 3), as decisões D1–D7 e o tratamento da baseline continuam valendo; só mudam o lugar e a ordem em que são executados.

## 0. Nova estrutura (pedido do usuário em 2026-11-09)

### 0.1 O pedido do usuário (resumido)
- Um notebook novo de **análise e tratamento (pré-processamento)** para cada uma das 3 pastas de dados: **01 = bruto, 02 = baseline, 03 = selecionados** (`usado_pelo_jonas`).
- Cada um **gera uma planilha CSV** com o nome da referência: `dados_bruto.csv`, `dados_baseline.csv`, `dados_selecionados.csv`.
- Junto de cada notebook de dados ficam as análises ligadas aos dados: **inventário, QC e fontes de variação**.
- O pré-processamento usa **direto** o que ficou melhor no comparativo (notebook 03 antigo), **sem repetir o comparativo**.
- Os demais notebooks mudam para trabalhar com **as três ramificações de dados** e com tudo o que foi descoberto (sessões corretas, linha de base que não toca o zero).
- Notebooks atuais (com saídas) vão para a pasta **`versao-09-11`**; os novos reusam o que for útil.
- O usuário pediu para ser avisado **antes de avançar** se o Claude discordar ou tiver um método melhor (ver 0.6).

### 0.2 Arquivamento
- Criar `experimentos/versao-09-11/` e **mover** para lá: os 12 `.ipynb` atuais (com saídas), a pasta `saidas/` inteira e **uma cópia** de `raman_prep.py`, `modelos.py`, `redes.py`, `estatistica.py` e `README.md` (para os notebooks arquivados continuarem executáveis e consistentes com as saídas). Não apagar nada. `_versao_anterior/` (se existir) fica como está.
- Os geradores antigos ficam em `scratch/` (não apagar); os novos vão para `scratch/v3/` (um gerador por notebook, para regenerar um sem apagar as saídas dos outros).

### 0.3 Pré-processamento fixo (decidido no comparativo antigo; não repetir)
- **Brutos:** faixa completa 302,8–1797,1 cm⁻¹ → **airPLS (λ = 1e5, ordem 2)** → **normalização por área**; sem suavização; raios cósmicos não corrigidos (nenhum detectado). Fonte: `versao-09-11/saidas/preprocessamento_params.json` e notebook 03 arquivado (citar no markdown).
- **QC:** QC-1 (exclui espectro sem fundo de fluorescência: linha de base média < 0) e QC-3 (atípicos com z < −5 apenas sinalizados).
- **Baseline (370):** a técnica é a **mesma airPLS λ = 1e5 + área**: T2 (refazer do bruto) nos 336 com bruto; T1 (mesma airPLS aplicada ao arquivo do Jonas, para trazer o piso ao zero) nos 34 sem bruto. Nenhuma técnica nova é escolhida — só a aplicação da já decidida.
- **Selecionados (99):** duas versões (ver 0.4, notebook 03).

### 0.4 Notebooks de dados (01–03)
Mesma estrutura nos três: 📌 Etapa(s) → configuração/GPU → **inventário** → integridade → **sessões** → **pré-processamento** → **QC** → **fontes de variação** → exportação do CSV → ✅ conclusões.

**Formato comum dos CSVs** (em `experimentos/saidas/`), uma linha por espectro:
`arquivo, pasta, grupo (Controle/FM1/FM2), sessao (dia01…dia18 ou "desconhecida"), lote_original, fonte_da_sessao, numero_aquisicao, na_bruto, na_baseline, usado_por_jonas, versao/tratamento, qc_status, qc_motivo, qc3_atipico` + **uma coluna por número de onda** (valores já pré-processados; nome da coluna = número de onda com 3 casas). Espectros excluídos pelo QC ficam no CSV com `qc_status = "excluido"` (rastreabilidade); as análises filtram. Junto de cada CSV, um `.json` com parâmetros e contagens.

**01 — Dados-Bruto** (`dados_espectros/bruto/`, 469 arquivos) → `dados_bruto.csv`
- Inventário, integridade e lotes (reusa o 02 antigo).
- **Sessões corretas:** casamento com a baseline por conteúdo **e** mesmo número de aquisição (função de módulo, ver 0.5), relabelando séries inteiras: Controle `dia16`→dia09, `dia5132`→dia16, FM1-A→dia04, Controle-A/FM2-A→dia04, Controle-B→dia01, Ery001→desconhecida. Critérios de aceite da seção 4.4 (contagens por sessão).
- Pré-processamento fixo + QC (reusa o 04 antigo; esperado 460 após QC).
- Fontes de variação (reusa o 05 antigo, seções 2, 6, 7, 8): PCA sessão × grupo (R²), sessão previsível pelo espectro, diferença FM − Controle por sessão, classificação dentro de cada sessão, transferência entre sessões.

**02 — Dados-Baseline** (`dados_espectros/baseline_pelo_jonas/`, 370) → `dados_baseline.csv` (+ `dados_baseline_original.csv` com T0, só para sensibilidade)
- Inventário (sessão pelo nome; atenção ao sufixo duplicado `dia04dia04`), cobertura em relação aos brutos e aos 99.
- **Diagnóstico "não toca o zero"** (seção 3.7; formulação do orientador): piso por janela, fração negativa, posição do mínimo, figuras.
- Tratamento T2 (336) e T1 (34); **validação T1 × T2 nos 336** (correlação ≥ 0,99; piso entre −0,2% e +0,5% do máximo). Se T1 falhar, os 34 ficam com `uso = "sensibilidade"`.
- QC (mesmas regras) e fontes de variação (mesmas análises do 01, agora com 6 sessões pareadas, incluindo dia01 FM1).

**03 — Dados-Selecionados** (`dados_espectros/usado_pelo_jonas/`, 99) → `dados_selecionados.csv`
- Inventário 46/28/25, proveniência (75 nos brutos, 91 na baseline), sessões (FM1 sem sufixo = dia01).
- **Duas versões na coluna `versao`:** **J-original** = arquivos do Jonas como estão (LabSpec: polinômio grau 7 + SG + área, 849–1701 cm⁻¹), para reproduzir o trabalho dele; **J-refeito** = os mesmos 99 com o nosso tratamento (do bruto quando existir; senão da baseline tratada; dia01 FM1 via T1), na faixa completa — para comparar de forma justa com as outras bases.
- Diagnóstico da linha de base também aqui (os 99 tocam o zero?), QC e fontes de variação (reusa o 10 antigo, seção 2).

### 0.5 Módulos
- `raman_prep.py`: `carregar_pasta(pasta)` genérica, `numero_aquisicao(nome)`, `sessao_do_nome(nome)`, `diagnosticar_linha_base(X, x)`, `retratar_baseline(X, x)`, `salvar_dados_csv(meta, X, x, caminho)` e `carregar_dados_csv(nome)` (metadados + matriz, filtrando QC por padrão).
- Novo `proveniencia.py`: `casar_espectros(A, B)` (correlação da derivada ≥ 0,99, recíproco, mesmo grupo, mesmo número de aquisição) e `mapa_sessoes()` — lê brutos e baseline **direto dos arquivos**, então o 01 não depende de executar o 02 antes.
- `estatistica.py`, `modelos.py`, `redes.py`: "lote" → "sessão" na interface onde fizer sentido (manter aliases); aceitar o CSV de qualquer base.

### 0.6 Ajustes sugeridos pelo Claude (confirmar com o usuário antes de executar)
1. **Análises que cruzam bases** (teste do viés de seleção 99 × 370, explicação "por que validar por sessão", protocolo da Etapa 5) não pertencem a uma pasta só → um notebook **05 — Bases-e-Protocolo** depois dos de dados.
2. **Selecionados em duas versões** (J-original e J-refeito): sem isso não dá para separar "efeito da seleção" de "efeito do processamento do Jonas".
3. **A reprodução exata do Jonas** (01 antigo) vira o **04**, lendo J-original — logo depois dos dados que usa.
4. **O 10 antigo (reanálise da referência) deixa de ser notebook separado:** a base J entra em 06–09 como uma das três ramificações; "protocolo do Jonas × nosso" vai para o 04 e a estabilidade das bandas do Jonas para o 09.
5. **O comparativo de pré-processamento** fica só no arquivo (`versao-09-11/03-…`), citado pelo 01. Ressalva: o critério 4 dele usou os lotes antigos (errados em dia09/dia16); os critérios 1–3 não usam rótulos e as 16 combinações ficaram entre 0,35 e 0,38, então a decisão se mantém — registrar a ressalva no 01.
6. **Base principal para "existe diferença?":** A (brutos), por ser a única 100% reprocessável; B (baseline tratada) como confirmação com 6 pares; J (99) como a base da referência.

### 0.7 Nova numeração
| Novo | Nome | Origem (reuso) | Bases |
|---|---|---|---|
| 01 | Dados-Bruto | 02 + 04 + 05 (seções 2, 6–8) antigos | A |
| 02 | Dados-Baseline | novo (seção 3.7 + tratamento) | B |
| 03 | Dados-Selecionados | 02 (proveniência) + 10 (seção 2) antigos | J-original, J-refeito |
| 04 | Referencia-Jonas | 01 antigo + 10 (seção 3) | J-original |
| 05 | Bases-e-Protocolo | 05 antigo (seções 3, 4, 5, 9) + teste de seleção na baseline | A, B, J |
| 06 | Diferenca-Estatistica | 06 antigo; "ampliação" substituída por B | A (principal), B, J |
| 07 | Modelos-Classicos | 07 + 10 (seções 4, 5) antigos | A, B, J |
| 08 | Redes-Profundas | 08 antigo | A (bruto × pré-processado), B |
| 09 | Interpretacao | 09 + 10 (seção 7) antigos | A, B, J |
| 10 | Efeitos-e-Automacao (Etapa 7) | 11 antigo | J-original → J-refeito → B → A |
| 11 | Sintese | 12 antigo | todas |

**Etapa 7 limpa:** J-original → J-refeito = efeito do processamento do Jonas; J-refeito → B = efeito da seleção manual (mesmo processamento); B → A = efeito da triagem/base ampliada; mais o efeito do modelo e do protocolo de validação.

### 0.8 Ordem de execução e tempo estimado
1. Arquivar (0.2) e conferir que nada sumiu (contagem de arquivos antes/depois).
2. Módulos (0.5) + testes rápidos dos casamentos (contagens da seção 3.3).
3. Gerar e executar **01 → 02 → 03** (≈ 2–5 min cada) e **parar para o aval do usuário** com as contagens, o diagnóstico da baseline e a validação T1 × T2.
4. Depois do aval: 04 → 11 (≈ 40–60 min no total; 07 e 08 rodam 2–3 bases, então ficam ≈ 2–3× mais lentos).
5. Conclusões com os números novos; README; memória.

---

## 1. Resumo em 5 linhas

1. A pasta `dados_espectros/baseline_pelo_jonas/` (370 espectros, já com linha de base corrigida pelo Jonas) tem **rótulos de sessão consistentes**: 6 sessões (dia01, dia04, dia09, dia11, dia16, dia18), cada uma com Controle e fenilmercúrio — o desenho de 6 voluntários da dissertação.
2. Comparando arquivo por arquivo, **os sufixos de sessão dos Controles nos nossos brutos estão trocados**: o que os brutos chamam de `dia16` é **dia09**, e o que chamam de `dia5132` é **dia16**. A série FM1-A é **dia04**.
3. Portanto, **os lotes usados nos notebooks 02–12 estão errados para dia09, dia16 e dia5132**; as análises que comparam Controle e FM "da mesma sessão" pareavam sessões diferentes em dia16.
4. Com as sessões corretas, há **5 pares Controle × FM1 e 5 pares Controle × FM2 nos brutos (+ dia01 para FM1 na baseline = 6)**: o teste exato passa a poder atingir p < 0,05 (antes era impossível).
5. Proposta: usar a baseline como **fonte de verdade das sessões**, corrigir os lotes no notebook 02, incluir a baseline como base de comparação (99 selecionados × 370 disponíveis) e **reexecutar 02 → 12**.
6. **Atenção (2026-11-09):** os espectros da `baseline_pelo_jonas` têm **linha de base sobrecorrigida** (todos com valores negativos, piso ≈ −1% do máximo, pior em 1100–1300 cm⁻¹) e **não têm o mesmo processamento dos 99**. Os **rótulos de sessão** podem ser usados já; os **espectros** só depois do tratamento da seção 4.2 (refazer do bruto os 336 que têm bruto; re-linha-de-base leve nos 34 restantes).

---

## 2. Contexto do projeto (o que é preciso lembrar)

### 2.1 O TCC
- Espectros Raman de eritrócitos humanos (plataforma opto-acustofluídica), grupos **Controle**, **FM1** e **FM2**.
- **FM1 e FM2 são dois métodos de exposição** ao acetato de fenilmercúrio, ambos a 1 µmol — **não são concentrações**. FM1: incubação externa em microtubo e depois injeção no chip. FM2: exposição dentro do chip.
- Trabalho de referência: dissertação do Jonas (`documentos/[Dissertação Base] …pdf`): 6 voluntários, PCA-LDA com 10 PCs e *leave-one-out* por espectro, 99 espectros selecionados manualmente (46/28/25), acurácia balanceada 0,73; FM1 89,3%, FM2 48% (52% → Controle).

### 2.2 As perguntas que o experimento responde
- **Do usuário (principal):** existe diferença estatística clara (ou não) entre Controle e fenilmercúrio?
- **Do orientador:** a análise do Jonas estava correta?
- **8 etapas do orientador** (`documentos/ETAPAS ATIVIDADES - LAEL.docx`): 1 organizar a base; 2 criticar as exclusões do Jonas (o PCA privilegia as maiores fontes de variação); 3 reproduzir o PCA-LDA; 4 automatizar o processamento; 5 definir o protocolo conforme os metadados; 6 comparar PCA-LDA com SVM-RBF, RF e rede neural, destacando Controle × FM2; 7 separar efeito do modelo, da base ampliada e da automação; 8 escrever o TCC e documentar o programa.

### 2.3 Estado atual dos experimentos (`experimentos/`)
| Nº | Notebook | Conteúdo |
|---|---|---|
| 01 | Referencia-Jonas | Reprodução **exata** do PCA (Apêndice A) e do PCA-LDA LOO do Jonas |
| 02 | Inventario-e-Lotes | Inventário dos brutos, lotes, proveniência dos 99 do Jonas |
| 03 | Preprocessamento-Comparativo | 16 combinações; decisão: faixa completa → airPLS (λ=1e5) → área |
| 04 | Preprocessamento-e-QC | 460 espectros finais; QC-1 exclui 8 (Ery001 sem fundo) |
| 05 | Fontes-de-Variacao-e-Protocolo | Sessão × grupo no PCA; teste do viés de seleção; explicação das validações (seção 4); protocolo |
| 06 | Diferenca-Estatistica | Pergunta principal: testes por sessão, efeitos mistos, PERMANOVA, poder |
| 07 | Modelos-Classicos | PCA-LDA, PLS-DA, SVM, RF, MLP; sessão de fora; permutação por preparação |
| 08 | Redes-Profundas | Deep CNN, SANet, RamanNet (RS-MLP desativado); bruto × pré-processado; GPU |
| 09 | Interpretacao | VIP do PLS-DA; bandas do grupo × da sessão |
| 10 | Reanalise-da-Referencia | Base do Jonas (99) com o nosso protocolo e todos os modelos |
| 11 | Efeitos-e-Automacao | Etapa 7: protocolo × base × modelo; tempo |
| 12 | Sintese | Tabelas e respostas finais |

- Módulos: `raman_prep.py` (leitura, airPLS, EMSC, normalização, QC), `modelos.py` (modelos, validação aninhada por lote, bootstrap; `PCASegura`, `MLPBalanceado`), `redes.py` (redes em GPU, teto de 90% da memória), `estatistica.py` (testes por sessão, efeitos mistos, PERMANOVA, `lotes_pareados`, teste de seleção).
- Geradores (em `scratch/`): `reorganizar.py` (01–09 e 11), `make_nb10_reanalise.py` (10), `make_nb11_sintese.py` (12), `conclusoes_v2.py` (conclusões; textos de 01 e 03 em `_c_01.txt`, `_c_03.txt`), `add_explicacao_validacao.py` (já incorporado ao gerador).
- **Regenerar um notebook apaga as saídas salvas.** Depois de regenerar, executar com `python -m jupyter nbconvert --to notebook --execute --inplace <nb>.ipynb` (de dentro de `experimentos/`). Tempos: 07 ≈ 7 min; 08 ≈ 10 min; 10 ≈ 5 min; demais < 2 min.
- Notebooks antigos: `experimentos/_versao_anterior/` (não usar como base).

### 2.4 Pastas de dados (`dados_espectros/`)
| Pasta | Conteúdo | Observação |
|---|---|---|
| `bruto/` | 469 arquivos (Controle 278, FM1 105, FM2 86); 446 pontos, 302,8–1797,1 cm⁻¹; contagens brutas | Sufixos de sessão **inconsistentes** nos Controles (ver seção 3) |
| `usado_pelo_jonas/` (antes `tratado_pelo_jonas`) | Os 99 espectros que o Jonas usou; recorte 849–1701 cm⁻¹ (261 pontos); tratados no LabSpec (polinômio grau 7 + SG + área) | Renomeada pelo usuário em 2026-11-08; referências já atualizadas nos notebooks e scripts (sem reexecutar) |
| `baseline_pelo_jonas/` (nova; vinha de `.old/Experimento/Anexos/DadosTotaisBaseline`) | 370 espectros (Controle 189, FM1 111, FM2 70); faixa completa, mesma grade dos brutos; linha de base corrigida pelo Jonas (**método desconhecido, sobrecorrigida** — seção 3.7) e normalizada por área (= 100); máximo ~0,7–0,9 | **Todos os arquivos têm sufixo de sessão consistente.** Rótulos: confiáveis. Espectros: **tratar antes de usar** |

---

## 3. O que descobrimos hoje (2026-11-07/08)

### 3.1 Lotes já corrigidos antes da baseline (estão no notebook 02 atual)
- Controle-A (série sem sufixo) = **dia04**; FM2-A = **dia04**; Controle-B = **dia01**. Descoberto comparando os brutos com `usado_pelo_jonas` (mesmo conteúdo, correlação da 1ª derivada ≥ 0,995, mais parecido recíproco, mesmo grupo **e mesmo número de aquisição** no nome — a correlação sozinha não basta: espectros diferentes da mesma sessão chegam a ~0,998).
- 75 dos 99 espectros do Jonas foram encontrados nos brutos (47 pelo nome, 28 renomeados).

### 3.2 A baseline revela o desenho real: 6 sessões
| Sessão (baseline) | Controle | FM1 | FM2 |
|---|---|---|---|
| dia01 | 28 | 32 | — |
| dia04 | 37 | 18 | 17 |
| dia09 | 34 | 19 | 16 |
| dia11 | 33 | 12 | 17 |
| dia16 | 30 | 15 | 15 |
| dia18 | 27 | 15 | 5 |
| **Total** | **189** | **111** | **70** |

Bate com a dissertação: 6 voluntários, "6 grupos controle e 6 com fenilmercúrio". **Hipótese forte (a confirmar com o Jonas): cada sessão = 1 voluntário.**

### 3.3 Correspondência brutos → baseline (mesmo conteúdo + mesmo número de aquisição)
| Grupo | Lote atual (nosso) | Espectros nos brutos | Encontrados na baseline | Sessão na baseline | Correção |
|---|---|---|---|---|---|
| Controle | dia01 | 40 | 28 | dia01 | — |
| Controle | dia04 | 41 | 36 | dia04 | — |
| Controle | dia11 | 41 | 33 | dia11 | — |
| Controle | **dia16** | 41 | 34 | **dia09** | **dia16 → dia09** |
| Controle | dia18 | 40 | 27 | dia18 | — |
| Controle | **dia5132** | 40 | 29 | **dia16** | **dia5132 → dia16** |
| Controle | Controle-Ery001 | 34 | 0 | — | sessão desconhecida |
| FM1 | **FM1-A** | 20 | 18 | **dia04** | **FM1-A → dia04** |
| FM1 | dia09 | 24 | 19 | dia09 | — |
| FM1 | dia11 | 21 | 12 | dia11 | — |
| FM1 | dia16 | 20 | 15 | dia16 | — |
| FM1 | dia18 | 20 | 15 | dia18 | — |
| FM2 | dia04 | 21 | 17 | dia04 | — |
| FM2 | dia09 | 20 | 16 | dia09 | — |
| FM2 | dia11 | 20 | 17 | dia11 | — |
| FM2 | dia16 | 20 | 15 | dia16 | — |
| FM2 | dia18 | 5 | 5 | dia18 | — |

- Cada lote nosso cai inteiro em **uma única** sessão da baseline → a correção é por série inteira, sem ambiguidade.
- Os "2 arquivos com sufixo divergente (dia16 × dia09)" registrados no notebook 02 eram, na verdade, **a série inteira** de Controles `dia16` dos brutos, que é dia09.
- `dia5132` nos brutos é um rótulo errado de **dia16**.
- **Controle-Ery001** (34 espectros, 26 após QC) não aparece na baseline: sessão desconhecida. Fica como lote próprio (ou é excluída da análise pareada).

### 3.4 Coberturas
- **Baseline × brutos:** 336 dos 370 da baseline estão nos brutos; faltam **32 FM1 de dia01** (série `ERY Fenilmercurio_…`, só existe tratada) e 2 Controles.
- **Brutos × baseline:** 132 dos 468 brutos incluídos **não** estão na baseline (34 Ery001 + 98 espalhados nas sessões: 5–13 por lote). Provável interpretação: a baseline é uma primeira triagem do Jonas (espectros que ele processou), e os 99 são uma segunda seleção.
- **Usados (99) × baseline:** 91 estão na baseline. Os 8 restantes: 5 FM1 da série sem sufixo/variações de nome, 1 Controle dia01 (`…_33dia01`), 1 Controle dia04 (nome com sufixo duplicado `dia04dia04` na baseline — mesmo arquivo), 1 FM2 dia16.
- **FM1 de dia01:** os 24 usados pelo Jonas (série `ERY Fenilmercurio_…`, aquisições 4–37; os 9 "sem sufixo" são a mesma série) e os 32 da baseline **não existem em versão bruta** em nenhum lugar do projeto (busca feita em todas as pastas, por nome e por conteúdo).

### 3.5 Outras descobertas do dia (já incorporadas)
- **Pré-processamento quase não importa** para a classificação (16 combinações entre 0,35 e 0,38).
- **Sessão domina a variação:** no PCA da nossa base, sessão ≈ 34% × grupo ≈ 3,5% (com os lotes atuais; recalcular).
- **Validação por espectro superestima** todos os modelos em 0,15–0,28; explicação didática no notebook 05, seção 4 (texto, tabela e figura).
- **Seleção do Jonas dentro das sessões verificáveis não favoreceu a separação** (teste com subconjuntos sorteados; recalcular com sessões corretas e com a baseline).
- **Reanálise da base do Jonas (notebook 10):** PCA-LDA cai de 0,73 (LOO) para 0,47 (sessão de fora, p = 0,12); **Controle × FM1 se mantém 0,89 (p = 0,03)**, vindo quase todo de dia01; FM2 ≈ acaso.
- **Fluorescência relativa** sobe no FM1 e cai no FM2 em todas as sessões pareadas (indício mais consistente; sentidos opostos sugerem efeito do método de exposição).
- Problemas técnicos resolvidos: `PCASegura` (limita componentes em bases pequenas), `MLPBalanceado` desliga *early stopping* com classe < 3, redes com validação interna por espectro como *fallback*, MLP com `PCA(30)`.

### 3.6 Resultados atuais que **ficam suspeitos** (dependem dos lotes errados)
Tudo o que usa `lote` na nossa base: notebooks **05** (fontes de variação, seleção, reprodutibilidade, transferência), **06** (pares por sessão, efeitos mistos, PERMANOVA, poder), **07** (validação por sessão, permutação, transferência), **08** (validação por sessão), **09** (VIP de sessão), **11** (base ampliada) e **12**. Os notebooks **01, 03, 04** não dependem disso; o **10** usa os rótulos da pasta do Jonas (consistentes com a baseline, exceto pelo FM1 sem sufixo, já tratado como dia01).

### 3.7 A `baseline_pelo_jonas` tem problemas de linha de base — **tratar antes de usar** (diagnóstico de 2026-11-09)
**Pedido do usuário:** essa pasta pode ter linha de base mal corrigida e não deve ser usada sem tratamento. O diagnóstico rápido (scripts descartáveis, sem alterar dados) confirmou:

| Verificação | Resultado | Leitura |
|---|---|---|
| Formato | 370 arquivos, 446 pontos, 302,8–1797,1 cm⁻¹ (mesma grade dos brutos) | ok |
| Normalização | **área = 100 em todos** (integral trapezoidal em cm⁻¹); máximo ≈ 0,70–0,93 | normalizada por área **depois** da correção de linha de base, ou seja, a área inclui as partes negativas |
| Valores negativos | **100% dos espectros** têm valores negativos; mediana de 6% dos pontos < −1% do máximo; mínimo até −6,6% do máximo; 50 espectros com mínimo < −5% do máximo | **sobrecorreção**: a linha de base estimada passa acima do piso de ruído |
| Piso residual por janela (p5, relativo ao máximo) | ≈ **−1%** de forma quase constante em 300–1800 cm⁻¹; pior em **1100–1300 cm⁻¹** (−1,5%; p5 −3%) | deslocamento negativo sistemático + leve afundamento sob a região densa de bandas (amida III / 1100–1300) |
| Posição do mínimo | 222 de 370 entre 1100–1400 cm⁻¹ | a curva de base "corta" entre bandas sobrepostas — típico de polinômio/ajuste à média, não ao envelope inferior |
| Curvatura residual | variação do piso entre janelas ≈ 1,1% do máximo (máx. 2,7%) | sem fluorescência residual grande; o problema é **deslocamento + sobrecorreção local**, não fundo mal removido |
| Comparação com os 99 usados (86 pares com mesmo nome, recortados em 849–1701) | correlação mediana 0,998 (mín. 0,990); resíduo após ajuste afim ≈ 1,2% da amplitude (máx. 2,8%); **ruído dos usados ≈ metade** (2ª diferença) | a baseline é um **estágio intermediário** do Jonas: sem suavização SG e com linha de base diferente da versão final do LabSpec. **Não é o mesmo pré-processamento dos 99.** |

**Consequências:**
1. A premissa de D4/D5 ("mesmo pré-processamento do Jonas, usar como está") **é falsa**: a base B não isola sozinha o efeito da seleção — a diferença J × B mistura seleção + SG + linha de base diferente.
2. A sobrecorreção é pequena (~1–3% do máximo), mas **varia entre espectros e regiões**; como a sessão domina a variação e o efeito de grupo é pequeno (≈ 3,5% da variância), um artefato dessa ordem pode criar ou apagar diferenças. Não usar sem tratar.
3. **O método de linha de base usado pelo Jonas nesta pasta é desconhecido** (perguntar; ver seção 7).
4. 336 dos 370 têm bruto correspondente → podem ser **refeitos do zero** com o nosso pipeline; só **34** (32 FM1 dia01 + 2 Controles) dependem desta pasta.

---

## 4. O que precisa mudar

### 4.1 Decisões (já recomendadas; confirmar com o usuário)
| # | Decisão | Recomendação |
|---|---|---|
| D1 | Fonte de verdade das sessões | **`baseline_pelo_jonas`**, por série inteira (todas as séries caem em uma só sessão). Registrar `lote_original` e o motivo. |
| D2 | Espectros brutos que não estão na baseline (98 nas sessões + 34 Ery001) | Manter na análise com a sessão da sua série; Ery001 como lote próprio "sessão desconhecida" (fora das análises pareadas). |
| D3 | FM1 de dia01 (só tratado) | Não entra na base "bruta"; entra nas análises que usam dados tratados (06 ampliação, 10, nova base B). |
| D4 | Nova base para Etapas 2 e 7 | **B = os 370 da baseline, re-tratados** (ver D5 e D7). Para isolar o efeito da seleção, comparar 99 × 370 **com o mesmo tratamento aplicado aos dois conjuntos** (não usar os arquivos da pasta `usado_pelo_jonas` contra os da `baseline_pelo_jonas`, que têm processamentos diferentes — seção 3.7). |
| D5 | Pré-processamento da baseline (**revisado em 2026-11-09**) | **Não usar como está.** Tratamento obrigatório antes de qualquer análise (seção 4.2, "Tratamento da baseline"). Recomendação: **B-bruto** = os 336 com bruto refeitos com o nosso pipeline (faixa completa → airPLS λ=1e5 → área, igual ao notebook 03/04); **B-trat** = os 34 sem bruto corrigidos pela re-linha-de-base leve (T1). Testar também o recorte 849–1701. |
| D7 | Uso da versão do Jonas da linha de base | Manter os arquivos originais **intactos** em `dados_espectros/baseline_pelo_jonas/`; o tratamento é feito em memória (ou salvo em pasta nova, p. ex. `dados_espectros/baseline_retratada/`, com o script que a gerou). Comparar sempre "original × retratada" para mostrar o efeito do tratamento. |
| D6 | Unidade estatística | Sessão (provável voluntário). Se o Jonas confirmar sessão = voluntário, renomear no texto para "voluntário". |

### 4.2 Mudanças por arquivo
**`scratch/reorganizar.py` → notebook 02**
- Ler `baseline_pelo_jonas/` (370) e casar cada bruto pelo mesmo critério usado hoje (correlação da derivada ≥ 0,99–0,995, recíproco, mesmo grupo, **mesmo número de aquisição**; atenção ao nome com sufixo duplicado `dia04dia04`).
- Para cada série/lote, se os casados têm uma única sessão na baseline, **relabelar o lote inteiro** (inclusive lotes que já têm sufixo: `dia16` → `dia09`, `dia5132` → `dia16`, `FM1-A` → `dia04`). Manter Controle-A/FM2-A → dia04 e Controle-B → dia01.
- Novas colunas no inventário: `lote_original`, `sessao_baseline`, `na_baseline`, `usado_por_jonas`, `fonte_do_lote` ("baseline", "usado_pelo_jonas", "sufixo bruto", "desconhecida").
- Tabela de proveniência das três pastas (bruto × usado × baseline) e a tabela 3.3 deste documento.
- Remover a nota dos "2 arquivos divergentes" (era a série inteira).
- Atualizar texto da seção 6.1 e conclusões.

**`raman_prep.py`**: função para ler a baseline (`carregar_baseline`) com sessão a partir do nome; nada muda no pré-processamento dos brutos. Acrescentar `diagnosticar_linha_base(X, x)` e `retratar_baseline(X, x, metodo)` (abaixo).

**Tratamento da baseline (NOVO — fazer antes de qualquer uso da pasta; entra no notebook 04 como seção nova, acrescentada sem apagar nada)**
1. **Diagnóstico por espectro** (`diagnosticar_linha_base`): fração de pontos < −1% do máximo, mínimo/máximo, piso p5 por janela de 100 cm⁻¹, posição do mínimo, curvatura residual (variação do piso entre janelas), área. Tabela + figura (média ± faixa por grupo e por sessão, com zero marcado; destaque 1100–1300 cm⁻¹). Reproduz os números da seção 3.7.
2. **Comparação com os brutos** (336 casados pelo notebook 02): aplicar o nosso pipeline ao bruto correspondente e comparar com a versão do Jonas (diferença média por região, correlação). Tentar identificar o método do Jonas (ajuste polinomial de grau 3–9 ao bruto, por mínimos quadrados, e ver qual reproduz melhor) — se identificado, documentar; se não, registrar "método desconhecido".
3. **Opções de tratamento** (`retratar_baseline`), testadas lado a lado:
   - **T0 — original** (só para referência; não usar nas conclusões).
   - **T1 — re-linha-de-base leve sobre a versão do Jonas:** airPLS com λ alto (1e6–1e7, só para remover deslocamento/inclinação, sem achatar bandas) ou subtração do piso p1–p5 por espectro; depois renormalizar por área **somente com a parte ≥ 0 / na mesma faixa usada nas análises**. Serve para os 34 sem bruto.
   - **T2 — refazer do bruto** com o nosso pipeline (airPLS λ=1e5 → área). Preferido para os 336 com bruto.
4. **Critérios de aceite do tratamento:** após T1/T2, mediana do piso p5 por janela entre −0,2% e +0,5% do máximo em todas as janelas; nenhum espectro com mínimo < −2% do máximo; para os 336, T1 aplicado ao arquivo do Jonas × T2 do bruto com correlação ≥ 0,99 (se T1 não concordar com T2, T1 não é confiável e os 34 sem bruto ficam só como análise de sensibilidade).
5. **QC:** aplicar a mesma regra QC-1 do notebook 04 (e o critério de fundo de fluorescência) à base retratada; registrar exclusões com motivo.
6. **Sensibilidade:** rodar o teste de seleção (notebook 05) e a análise pareada (notebook 06) com T0, T1 e T2; se as conclusões mudarem entre T0 e T1/T2, isso é um achado para a Etapa 2 (a linha de base do Jonas influencia o resultado) e vai para a monografia.
7. **Dia01 FM1 (32, só tratados):** como não há bruto, todo resultado que depende de dia01 deve ser reportado **com e sem** dia01 e com aviso de que o tratamento é T1.

**`estatistica.py`**: `lotes_pareados` já é automático; conferir que com 5–6 pares o `teste_pareado_lotes` e `permanova_preparacoes` funcionam (2^6 = 64 arranjos — ok).

**Notebook 05**
- Fontes de variação, teste de seleção, reprodutibilidade, dentro/entre sessões: só reexecutar (usam o inventário).
- **Novo:** teste do viés de seleção na baseline (**base retratada**, T2/T1; com T0 só como sensibilidade): para cada sessão, os 99 escolhidos separam Controle × FM mais que subconjuntos sorteados dos 370? Inclui **dia01 FM1**, que antes era intestável.
- Explicação das validações (seção 4): o exemplo usa "um FM2 de dia11" — continua válido.

**Notebook 06**
- Reexecutar: pares passam a ser ~5 (FM1) e 5 (FM2) nos brutos; atualizar texto do poder ("3 pares" etc. está parametrizado no código, mas conferir o markdown das hipóteses e as conclusões).
- Ampliação com dados tratados: incluir dia01 (FM1) a partir da baseline (32 espectros) em vez de só os 24 usados; revisar a regra "uma fonte por sessão".
- Revisar a nota sobre "Controle de dia09 na base do Jonas correspondem a arquivos dia16 dos brutos" — agora explicada (os brutos estavam errados).

**Notebook 07, 08, 09**: só reexecutar (lotes vêm do inventário). Conferir textos com "9 lotes" e listas de sessões nas conclusões.

**Notebook 10**: nada estrutural; opcionalmente acrescentar a base **B (370)** com o nosso protocolo para comparar com os 99 (mesmo pré-processamento) — ou deixar isso no 11.

**Notebook 11 (Etapa 7)**: acrescentar a base **B** aos cenários. Como a pasta da baseline **não** tem o mesmo processamento dos 99 (seção 3.7), separar com o **mesmo tratamento** em todos: J' (os 99, refeitos do bruto com o nosso pipeline; dia01 FM1 via T1) × B (370 retratados) × A (460, nosso processamento). **Efeito da seleção** = J' → B; **efeito da base/triagem** = B → A; **efeito do processamento do Jonas** = J (arquivos originais) → J'.

**Notebook 12, README, conclusões (`conclusoes_v2.py`)**: reescrever com os números novos; README: atualizar a seção de dados (três pastas), a tabela de lotes e as pendências.

### 4.3 Ordem de execução
1. Editar geradores (`reorganizar.py`, `make_nb10_reanalise.py`, `make_nb11_sintese.py`) e módulos (incluindo `diagnosticar_linha_base` e `retratar_baseline`).
2. Gerar notebooks: `python scratch/reorganizar.py`, `python scratch/make_nb10_reanalise.py`, `python scratch/make_nb11_sintese.py`, `python scratch/conclusoes_v2.py`.
3. Executar **02 primeiro** e conferir a tabela de lotes contra a tabela 3.3 (critério de aceite abaixo).
3b. Executar **04** (com a nova seção de tratamento da baseline) e conferir os critérios de aceite do tratamento **antes** de rodar 05–12. Se T1 não concordar com T2, parar e conversar com o usuário.
4. Executar 01, 03–12 com `nbconvert` (≈ 35 min; 07, 08 e 10 são os lentos).
5. Reescrever as conclusões com os números novos e aplicar com `conclusoes_v2.py` (não regenerar depois disso, ou as saídas somem).
6. Atualizar README e memória.

### 4.4 Critérios de aceite
- Inventário: Controle dia09 = 41 (ex-dia16), Controle dia16 = 40 (ex-dia5132), FM1 dia04 = 20 (ex-FM1-A), Controle-Ery001 isolado; nenhuma série com sessão ambígua.
- 6 sessões com Controle; pares nos brutos: FM1 em dia04, dia09, dia11, dia16, dia18; FM2 em dia04, dia09, dia11, dia16, dia18.
- Notebook 06 mostra "p mínimo possível" = 0,0625 com 5 pares e 0,03125 com 6 (com dia01 da baseline).
- Tratamento da baseline: critérios do item 4 de "Tratamento da baseline" atendidos; tabela original × retratada salva no notebook 04; nenhuma análise de 05–12 usa a versão T0 exceto como sensibilidade declarada.
- Todos os 12 notebooks executam sem erro, com saídas salvas.

---

## 5. Cuidados técnicos (lições do dia)
- **Escapes nos geradores:** código de notebook dentro de strings Python (`code('''…''')`) não é *raw*: `\n` e `\d` precisam ser escritos como `\\n` e `\\d`. Ao editar os geradores por script, usar `chr(92)` para a barra invertida. Sempre conferir com `python -W error::SyntaxWarning -c "import ast; ast.parse(open(arquivo).read())"`.
- **Regenerar apaga saídas** → editar células de texto diretamente no `.ipynb` quando não for preciso reexecutar.
- **Correlação de espectros:** para dizer que dois arquivos são o mesmo, exigir **também** o mesmo número de aquisição.
- **Bases pequenas:** usar `PCASegura` e `MLPBalanceado` (já em `modelos.py`).
- **Executor:** `nbconvert` com o kernel Python 3.12 do usuário; `matplotlib`, `statsmodels`, `nbconvert`, `ipykernel` instalados; PyTorch 2.5.1+cu121 com RTX 3060.

## 6. Preferências do usuário (seguir sempre)
- Respostas **concisas e simples**; não complicar o óbvio; resposta curta primeiro.
- Não começar etapa nova sem aval; perguntar quando houver divergência.
- Notebooks: GPU primeiro; acrescentar sem apagar; quadro "📌 Etapa X" no início e "✅ Resposta à Etapa X" nas conclusões; **salvar as saídas** para o usuário não precisar rodar de novo.
- Experimentos: Claude constrói e executa diretamente; monografia: Claude revisa (Gemini executa), salvo pedido explícito.

## 7. Pendências com o laboratório / Jonas
1. Confirmar que **cada sessão (dia01, 04, 09, 11, 16, 18) = um voluntário**.
2. Confirmar os rótulos: Controles `dia16` dos brutos = dia09; `dia5132` = dia16.
3. Brutos do **FM1 de dia01** (série `ERY Fenilmercurio_…`).
4. Origem da série **Controle-Ery001** (34 espectros, 8 sem fundo de fluorescência).
5. Critério que levou dos 370 da baseline aos 99 usados.
6. **Como foi feita a linha de base da pasta `baseline_pelo_jonas`** (software, método, grau do polinômio/parâmetros, normalização) e se ele sabia dos valores negativos; e por que os 99 finais têm linha de base e suavização diferentes dessa pasta.
