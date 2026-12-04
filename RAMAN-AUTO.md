# raman-auto — processamento e classificação de espectros Raman

Este programa lê uma pasta de espectros Raman, faz o pré-processamento e o controle de qualidade, treina e avalia modelos **lineares**, **não lineares** e **redes profundas** e gera um relatório completo com estatísticas, matrizes de confusão e gráficos. Nenhuma etapa é manual.

---

## Começo rápido

Abra o terminal na pasta `raman-auto/` e execute:

```bash
# 1) Instalar as dependências (apenas na primeira vez)
pip install -r requirements.txt

# 2) Rodar na base do TCC (com todos os modelos, incluindo redes profundas)
python executar.py --config cfgs/fenilmercurio.yaml

# 3) Rodar sem redes profundas (termina em poucos minutos em vez de ~1 h)
python executar.py --config cfgs/fenilmercurio.yaml --sem-redes

# 4) Rodar diretamente em qualquer outra pasta de dados
python executar.py --dados caminho/para/a/base
```

Ao terminar, abra o arquivo **`saidas/<base>/relatorio.html`** no navegador (ex.: `saidas/brutos/relatorio.html`).

### Interface de terminal (Raman Studio)

Há também uma CLI/TUI em Go que usa este mesmo núcleo; uso e compilação em [RAMAN-STUDIO.md](RAMAN-STUDIO.md).

### Tempo esperado e GPU

- **Sem redes (`--sem-redes`):** poucos minutos em CPU comum (modelos lineares e não lineares).
- **Com redes profundas:** cerca de **66 minutos** na base completa do TCC com todas as etapas ligadas (cerca de 49 sem `retreino.oclusao_aninhada`) usando GPU (referência: NVIDIA RTX 3060, Windows 11, Python 3.12). Sem GPU dedicada (em CPU), as redes também funcionam, porém bem mais devagar — nesses casos, recomenda-se testar primeiro com `--sem-redes`.

---

## Como ler o relatório (`relatorio.html`)

O relatório abre com um **alerta** (quando não há grupos identificados ou há menos de 3 grupos), um **Resumo executivo** (melhor modelo de cada família, acurácia balanceada, IC 95% e quantos doadores ficaram acima do acaso) e um **Guia de leitura**. Em seguida, organiza os resultados em seis seções: dados lidos, pré-processamento/controle de qualidade, estatísticas descritivas (espectros médios, PCA, diferenças pareadas), classificação, hiperparâmetros escolhidos/escolhas na borda e tempos por modelo/reprodutibilidade. Na seção de classificação, os principais indicadores são:

- **Acurácia balanceada:** média da taxa de acerto por classe. É a métrica principal porque evita que classes maiores mascarem erros nas classes menores. O **acaso** (chute aleatório) equivale a **`1 / número de classes`** (por exemplo, `0,500` em 2 classes e `0,333` em 3 classes).
- **Intervalo de confiança 95% (IC 95%):** calculado por **reamostragem de doadores** (*bootstrap* por grupo). Mostra a faixa de variação esperada caso outros doadores/sessões fossem amostrados. Se o limite inferior estiver abaixo do acaso, o resultado é incerto naquele tamanho amostral.
- **Matriz de confusão:** mostra quantos espectros de cada classe verdadeira (linhas) foram previstos em cada classe (colunas). A diagonal principal concentra os acertos; fora dela estão os erros e quais classes mais se confundem entre si.
- **Acurácia por doador (`resultados_por_grupo.csv` e gráfico por grupo):** exibe a acurácia balanceada obtida separadamente em cada doador/sessão quando ele ficou integralmente fora do treino. Ajuda a verificar se o desempenho é consistente ou se depende de um único doador.
- **"Acima do acaso em *k* de *n* doadores":** indica em quantos dos *n* doadores avaliados o modelo superou o acaso, acompanhado do valor-*p* do teste de sinais unilateral.

---

## Usar em uma base nova (ex.: Controle × pré-aquecido)

### 1. Estrutura de pastas

Organize os espectros colocando **uma subpasta por classe** (o nome da subpasta será o nome da classe). Cada arquivo deve conter um espectro com duas colunas: número de onda e intensidade (separador e cabeçalho são detectados automaticamente).

```text
minha_base/
├── Controle/
│   ├── amostra1_dia01.txt
│   └── amostra2_dia04.txt
└── Pre_aquecido/
    ├── amostra1_dia01.txt
    └── amostra2_dia04.txt
```

Para rodar direto sem criar arquivo de configuração:

```bash
python executar.py --dados caminho/para/minha_base
```

### 2. Como identificar o doador/sessão no nome do arquivo (`grupo.regex`)

Para evitar vazamento de dados, espectros do mesmo doador/sessão nunca devem ser misturados entre treino e teste. Por padrão, o programa procura `dia\d+` no nome do arquivo (ou uma subpasta dentro da classe).

Se a sua base usa outro padrão no nome do arquivo (por exemplo, `doador01`, `pac_3` ou `S02`), crie um arquivo YAML (como `cfgs/minha_base.yaml`) definindo `dados.grupo.regex`:

```yaml
dados:
  grupo:
    regex: '(doador\d+)'   # exemplo: extrai "doador01" do nome do arquivo

bases:
  - nome: minha_base
    pasta: caminho/para/minha_base
```

E execute com:

```bash
python executar.py --config cfgs/minha_base.yaml
```

### 3. E se não houver identificação de doador?

Se nenhum grupo for encontrado no nome do arquivo nem em subpastas, o programa **ainda executa normalmente**, usando validação cruzada estratificada por espectro, e **exibe um aviso no relatório** informando que a estimativa pode estar otimista (já que espectros de um mesmo doador podem aparecer tanto no treino quanto no teste).

---

## O que o programa decide sozinho

| Decisão | Como é tomada |
|---|---|
| Classes e classe de referência | Subpastas; referência = nome que lembra "controle", senão a mais numerosa |
| Doador/sessão | Regex no nome do arquivo → subpasta → nenhum |
| Faixa e número de canais | Lidos dos arquivos; grades diferentes são interpoladas para a faixa comum |
| Separador e cabeçalho dos arquivos | Detectados (espaço, tabulação, `;`, vírgula decimal) |
| Linha de base | Fundo mediano > 5% do máximo → espectros brutos → airPLS + envelope inferior; senão, só o envelope |
| Tarefas | Todas as classes juntas + referência × cada outra classe |
| Validação | ≤ 12 grupos: um grupo de fora por vez; mais: k dobras agrupadas; sem grupos: estratificada por espectro (com aviso) |
| Limites dos modelos | Nº de componentes limitado ao tamanho do treino; redes dimensionadas pelo nº de canais |
| Grades de hiperparâmetros | Contagem de escolhas na borda; ampliação automática opcional (`ampliar_grade_na_borda`) |

Tudo pode ser ajustado no YAML (ver `core/config.py`, dicionário `PADRAO`, que lista todas as chaves).

---

## Etapas da automação

1. **Leitura** (`dados.py`) — inventário de arquivos, classes, grupos.
2. **Pré-processamento** (`preprocessamento.py`) — raios cósmicos (Whitaker e Hayes, 2018), linha de base airPLS (Zhang et al., 2010) + envelope inferior, suavização Savitzky-Golay (janela 5, grau 2), normalização por área. Por espectro, sem rótulos.
3. **Controle de qualidade** — QC-1 (sem fundo) e QC-2 (área ≤ 0) excluem; QC-3 (atípico) só sinaliza. Toda exclusão é registrada com o motivo.
4. **Estatísticas descritivas** — espectros médios, PCA exploratória, partição da variação entre classe e doador, espectros-diferença dentro do doador.
5. **Modelos** (`modelos.py`, `redes.py`)
   - lineares: LDA (encolhimento), PCA-LDA, PLS-DA;
   - não lineares: SVM-RBF, Random Forest, MLP;
   - tabulares pré-treinados (opcionais, desligados por padrão): TabPFN e PCA-TabPFN, com os pesos abertos do TabPFN v2 (Hollmann et al., 2025), sob a Prior Labs License (Apache 2.0 com exigência de atribuição); entram em `modelos.nao_lineares` e exigem `pip install tabpfn`;
   - redes profundas: Deep CNN, SANet, RamanNet (PyTorch; GPU se houver; voto de 3 sementes).
6. **Avaliação** (`avaliacao.py`) — doador inteiro de fora; hiperparâmetros por validação interna agrupada (aninhada); acurácia balanceada, F1 macro, MCC; IC 95% por reamostragem de doadores; teste de sinais por doador.
7. **Explicabilidade** (`explicabilidade.py`) — executada após os modelos, apenas em tarefas **binárias**, reaproveitando os estimadores já ajustados em cada dobra (sem retreinar). Calcula perfis de oclusão por janela (modos `media` e `interp`), picos principais com atribuição aproximada de bandas Raman (±8 cm⁻¹), importância nas bandas de interesse, teste de fidelidade fora da amostra (regiões indicadas pelos outros doadores vs. sorteios ao acaso) e pesos/contribuições do PCA-LDA por dobra.
8. **Retreino (ROAR/KAR)** (`explicabilidade.py`, opcional) — executada após a explicabilidade, apenas em tarefas **binárias** e nos modelos lineares configurados (`retreino.ativo: true`). Reaproveita o perfil de oclusão no modo `media` (ou calcula para modelos ausentes da etapa anterior, como o LDA) e retreina cada modelo do zero com a mesma validação interna e grade final: no **ROAR** remove frações crescentes de janelas apontadas (vs. sorteios ao acaso), no **KAR** mantém apenas essas janelas e, opcionalmente, testa a remoção de uma faixa espectral fixa contra blocos contíguos sorteados fora dela.
9. **Relatório** (`relatorio.py`, `graficos.py`).

### Limitações da etapa de explicabilidade

- **Oclusão sem retreino:** os espectros perturbados são avaliados nos modelos já ajustados na dobra, o que mede sensibilidade do classificador treinado (e não o desempenho de um modelo retreinado sem a banda).
- **Dependência do modo de substituição:** o pico exato pode variar entre substituir a janela pela média do treino (`media`) ou por interpolação linear entre as bordas (`interp`); por isso ambos os modos são salvos e comparados.
- **Somente tarefas binárias:** a oclusão por queda da AUC binária não é aplicada a tarefas multiclasse (ex.: 3 classes), situação registrada no log durante a execução.

### Etapa de retreino (ROAR/KAR): configuração, custo e limitação

A etapa de retreino (Hooker et al., 2019) é desligada por padrão em `core/config.py` (`retreino.ativo: false`), ligada em `cfgs/fenilmercurio.yaml` (`ativo: true`) e desligada em `cfgs/fenilmercurio_sem_suavizacao.yaml` (`ativo: false`):

```yaml
retreino:                       # ROAR/KAR (Hooker et al., 2019); só tarefas binárias
  ativo: true
  modelos: [LDA, PCA-LDA, PLS-DA]
  fracoes: [0.05, 0.10, 0.20, 0.30]
  sorteios: 20
  kar: true
  faixa_cm1: [1530, 1660]       # null para não testar faixa fixa (em config.PADRAO: null)
```

- **Custo computacional:** nos modelos lineares sem o doador 1 (`sem_dia01`), levou cerca de **8 min** no notebook de referência; no cenário `completo`, o PCA-LDA é cerca de **8× mais lento**. A estimativa é de **30 a 40 min adicionais** por execução com as duas tarefas binárias e os dois cenários. O tempo é registrado em `tempos_modelos.csv` sob o modelo `retreino`.
- **Limitação metodológica:** a ordem das regiões e a faixa padrão (`1530–1660 cm⁻¹` em `fenilmercurio.yaml`) vêm da explicabilidade desta mesma base; o teste verifica se a região é necessária para o modelo, não a confirma em doadores novos.

### Opções de treino das redes e do MLP

Duas opções corrigem assimetrias de protocolo apontadas na revisão externa. O padrão continua sendo o usado no TCC, então os resultados publicados não mudam:

```yaml
modelos:
  redes_retreino_final: nenhum   # nenhum (TCC) | todos | ensemble
  mlp_parada_antecipada: true    # true (TCC) | false
  grades:
    MLP: {clf__alpha: [1.0e-5, 1.0e-4, 1.0e-3, 1.0e-2, 1.0e-1], pca__n_components: [10, 20, 30, 50, 80]}   # opcional
```

- **`redes_retreino_final`**
  - `nenhum`: a rede testada é a treinada sem os 2 doadores de validação interna, ou seja, com 3 dos 5 doadores de treino.
  - `todos`: escolhe a taxa de aprendizado e a época na validação interna e **retreina com todos os doadores de treino** por esse número de épocas.
  - `ensemble`: faz a média das probabilidades de até 3 redes treinadas com doadores de validação diferentes, em rodízio.
  - Custo: `todos` leva cerca de 1,3× o tempo das redes e `ensemble` cerca de 3×.
- **`mlp_parada_antecipada: false`**: desliga a parada antecipada do scikit-learn, que separa 10% dos espectros **por espectro**. A regularização (`alpha`) passa a ser escolhida só pela validação interna agrupada por doador.
- **Componentes da PCA do MLP:** podem ir para a grade (`pca__n_components`), como no exemplo acima. Sem essa chave, ficam fixos em 30.
- **Efeito medido (análises complementares, Controle × FM1, base completa):**
  - as redes passaram de 0,64–0,70 para 0,61–0,68;
  - o MLP subiu de 0,64 para 0,70;
  - todos continuaram abaixo dos lineares (0,79);
  - fonte: `google_deepmind/relatorio_1/experimentos/E06` e `E07`.

### Opções de protocolo e de diagnóstico (análises complementares E02–E13)

Todas as opções abaixo valem o comportamento do TCC por padrão (`core/config.py`), então `resultados.csv`, `resultados_por_grupo.csv`, `retreino_*.csv` e `explic_*.csv` não mudam. As de **protocolo** alteram o que é calculado e só devem ser usadas para reproduzir as análises complementares (`cfgs/fenilmercurio_protocolo_alternativo.yaml`); as de **diagnóstico** apenas acrescentam colunas ou arquivos (ligadas em `cfgs/fenilmercurio.yaml`).

| Opção (YAML) | Padrão | O que muda | Experimento de origem |
|---|---|---|---|
| `preprocessamento.linha_de_base.pedestal_estimador` | `min` | Estimador do fundo na decisão automática da linha de base: `min`, `p1` ou `p5` (percentil do espectro suavizado). Protocolo. | E10 |
| `modelos.plsda_regra` | `centrado` | Regra de decisão do PLS-DA: `centrado` (TCC), `bruto`, `balanceado` ou `lda`. O VIP continua com o PLS-DA centrado. Protocolo. | E05 |
| `modelos.pca_limite` | `n-1` | Limite de componentes da PCA do PCA-LDA: `n-1` = min(n, p) − 1 (TCC) ou `n-C` = min(n − C, p). Protocolo. | E08 |
| `avaliacao.metricas_por_doador` | `false` | Acrescenta a `resultados.csv` as colunas `AB média por doador` e `AB (só doadores completos)`. Diagnóstico. | E02 |
| `estatisticas.concordancia_doadores` | `false` | Grava `concordancia_doadores_<cenário>_<tarefa>.csv`: cosseno do espectro-diferença de cada doador com a média dos demais (espectro todo e, se `retreino.faixa_cm1` existir, na faixa) e norma relativa. Só tarefas binárias. Diagnóstico. | E03 |
| `avaliacao.teste_sinais` | `estrito` | `sem_empates` retira de n os doadores com AB = 1/C e acrescenta a coluna `empates` a `resultados.csv`. Protocolo do teste de sinais. | E04 (parte a) |
| `retreino.oclusao_aninhada` | `false` | Além do ROAR/KAR atual, repete com a ordem das regiões calculada só com doadores de treino (oclusão em validação interna): `retreino_roar_aninhado_*.csv` e `retreino_kar_aninhado_*.csv`. O tempo entra em `tempos_modelos.csv` como `retreino aninhado` (e é descontado de `retreino`). Custo alto. Diagnóstico. | E13 |
| `modelos.nao_lineares` + `modelos.tabpfn` | sem TabPFN | Incluir `TabPFN` e/ou `PCA-TabPFN` na lista de não lineares. `modelos.tabpfn.pesos`: checkpoint v2 (`repositório:arquivo` do Hugging Face, baixado uma vez e guardado no cache, ou caminho local); `dispositivo`: `auto`/`cuda`/`cpu`; `pca_componentes`: k do PCA-TabPFN (100). Sem hiperparâmetros ajustados; a busca roda em um processo só. Os pesos 2.5+ têm licença não comercial e não são usados. Verificação: `cfgs/fenilmercurio_tabpfn.yaml` reproduz o E11 em Controle × FM1 (diferença de até 0,004 nas demais tarefas). Protocolo. | E11 |
| `modelos.mlp_parada_antecipada`, `modelos.redes_retreino_final`, `modelos.grades.MLP` | ver acima | Protocolo do MLP e das redes. | E06, E07 |

O relatório ganha, quando as opções de diagnóstico estão ligadas, uma subseção "Diagnóstico" na seção de classificação e, no resumo do retreino, as colunas `ROAR abaixo de todos os sorteios` e `KAR acima de todos os sorteios` (E01). Não implementados (trabalho futuro, por dependências pesadas e custo): QC-3 por dobra (E09) e os modelos extras LightGBM e MiniROCKET (E11), que ficaram abaixo dos lineares; o TabPFN foi implementado como opção (ver `modelos.tabpfn`).

Testes: `pytest raman-auto/testes/test_ramos.py` gera bases sintéticas (`exemplos/gerar_bases_de_teste.py`) e confere as decisões automáticas em `registro.json` (cerca de 1 min, sem redes, sem explicabilidade e sem retreino; E12).

## Salvar os modelos e validar dados externos

A validação cruzada por doador estima o desempenho em doadores novos **da mesma origem**. Para usar os modelos já
treinados em dados que chegam depois, a automação salva um **pacote de modelos** e o recarrega numa validação externa.

### 1. Salvar

```bash
python executar.py --config cfgs/fenilmercurio.yaml --salvar-modelos          # em modelos/
python executar.py --dados <pasta> --salvar-modelos D:/meus_modelos           # outra pasta
```

ou no YAML:

```yaml
salvar_modelos:
  ativo: true
  pasta: modelos        # relativa à pasta do raman-auto, ou absoluta
  modelos: todos        # ou uma lista, ex.: [PLS-DA, SVM-RBF]
```

Depois da validação cruzada de cada modelo, ele é **ajustado de novo com todos os espectros** (hiperparâmetros
escolhidos pela mesma busca agrupada por doador; redes: uma por semente, com a mesma validação interna) e salvo. Os
números do relatório continuam sendo os da CV: o ajuste final não entra nas métricas e não altera nenhum resultado.
Cada execução cria `modelos/<base>_DD-MM-AAAA_HHhMM/`:

| Arquivo | Conteúdo |
|---|---|
| `manifesto.json` | Leitura, pré-processamento com as decisões automáticas **congeladas** (ex.: `linha_de_base: auto` vira o método escolhido), QC, classes, tarefas, cenários, hiperparâmetros e acurácia da CV de cada modelo, versões das bibliotecas, SHA-256 dos dados de treino |
| `grade_bruta.npy` | Grade espectral (cm⁻¹) dos dados de treino, antes do recorte |
| `referencia_treino.npz` | Espectro mediano e médias por classe do treino processado (detecção de dados fora do domínio) |
| `<cenário>/<tarefa>/<modelo>.joblib` | Modelos do scikit-learn (Pipeline já ajustado) |
| `<cenário>/<tarefa>/<rede>.pt` | Redes: pesos de cada semente + média/desvio da padronização |

Tamanho: os clássicos ocupam poucos MB; a **Deep CNN** ocupa cerca de 29 MB por semente (camada densa grande), ou ~87 MB por cenário × tarefa com 3 sementes. Na base do TCC com 2 cenários, o pacote completo tem ~590 MB, dos quais 521 MB são da Deep CNN. Para um pacote leve, use `salvar_modelos.modelos: [PLS-DA, SVM-RBF, ...]`.

### 2. Validar

```bash
python validar.py --listar                                         # pacotes em modelos/
python validar.py --modelos modelos/<pacote> --dados <pasta>
python validar.py --modelos modelos/<pacote> --dados <pasta> --modelos-usar PLS-DA SVM-RBF --cenarios completo
```

- **Com rótulos:** se alguma subpasta tem o nome de uma classe do treino (depois de `dados.rotulos`), as subpastas são
  as classes. O relatório traz acurácia balanceada, IC 95% por doador, matrizes de confusão, acerto por doador e a
  comparação **CV do treino × dados externos**. Classes que não existem no treino entram só nas predições.
- **Sem rótulos:** sem essas subpastas, todos os arquivos são lidos sem rótulo e o relatório traz a fração prevista de
  cada classe por modelo.
- Cada espectro é **interpolado para a grade do treino**; quem não cobre a faixa usada no treino é excluído (sem extrapolar).
- O pré-processamento e o QC são **os do treino**, com as decisões automáticas congeladas.

O relatório avisa quando: as versões das bibliotecas diferem das do treino; o fundo dos espectros indica uma linha de
base diferente da do treino (ex.: treino com espectros brutos e dados novos já corrigidos); mais de 20% dos espectros
têm correlação com o espectro mediano do treino abaixo do 1º percentil do próprio treino (dados de outra origem);
uma classe da tarefa não aparece nos dados externos; há menos de 3 doadores externos (IC instável).

Saída em `saidas/validacao_<pasta dos dados>_DD-MM-AAAA_HHhMM/`: `relatorio.html`/`.md`, `metricas.csv`,
`metricas_por_grupo.csv`, `predicoes.csv`, `inventario.csv` (com `fora_do_dominio`), `exclusoes.csv`, `registro.json`
e `figuras/`. O passo a passo com a base do TCC está em `notebook/validacao-externa.ipynb`.

Testes: `pytest raman-auto/testes/test_persistencia.py` (salvar não muda os resultados, recarregar dá as mesmas
predições, modos com e sem rótulos, alerta de domínio, faixa insuficiente; cerca de 1 min).

## Saídas (`saidas/<base>/`)

| Arquivo | Conteúdo |
|---|---|
| `relatorio.html` / `relatorio.md` | Relatório completo com figuras |
| `resultados.csv` | Uma linha por cenário × tarefa × modelo (métricas, IC, família) |
| `resultados_por_grupo.csv` | Acurácia balanceada em cada doador de teste |
| `predicoes.csv` | Classe verdadeira e prevista de cada espectro, por modelo |
| `hiperparametros_escolhidos.csv`, `grades_bordas.csv` | Escolhas da validação interna e contagem de bordas |
| `redes_registros.csv` | Hiperparâmetros (`lr`, `epoca`), `bacc_validacao`, tipo de validação e tempo por dobra/semente das redes |
| `explic_oclusao_<cen>_<tarefa>.csv` | Perfil de oclusão (queda média da AUC e nº de dobras com queda > 0) por modelo × modo |
| `explic_regioes_<cen>_<tarefa>.csv` | Regiões principais (picos separados por `separacao_regioes_cm1`) e atribuição aproximada (±8 cm⁻¹) |
| `explic_bandas_<cen>_<tarefa>.csv` | Queda média da AUC, dobras com queda > 0, posição e percentil em cada banda de interesse |
| `explic_fidelidade_<cen>_<tarefa>.csv` | Teste de fidelidade por modelo, modo e doador de teste (regiões indicadas vs. sorteios ao acaso) |
| `explic_pesos_pca_lda_<cen>_<tarefa>.csv` | Pesos normalizados `w = P·a` e contribuições `w × diferença das médias` do PCA-LDA por canal |
| `retreino_roar_<cen>_<tarefa>.csv` | ROAR (remover e retreinar) por modelo e fração: apontadas vs. sorteios ao acaso (quando `retreino.ativo: true`) |
| `retreino_kar_<cen>_<tarefa>.csv` | KAR (manter e retreinar) por modelo e fração: só apontadas vs. sorteios ao acaso (quando `kar: true`) |
| `concordancia_doadores_<cen>_<tarefa>.csv` | Cosseno do espectro-diferença de cada doador com a média dos demais (quando `estatisticas.concordancia_doadores: true`) |
| `retreino_roar_aninhado_<cen>_<tarefa>.csv`, `retreino_kar_aninhado_<cen>_<tarefa>.csv` | ROAR/KAR com a ordem das regiões vinda só de doadores de treino (quando `retreino.oclusao_aninhada: true`) |
| `retreino_faixa_<cen>_<tarefa>.csv` | Remoção da faixa fixa `faixa_cm1` vs. blocos contíguos sorteados fora dela (quando `faixa_cm1` não é `null`) |
| `inventario.csv`, `exclusoes.csv` | Todos os arquivos lidos, QC e motivo de cada exclusão |
| `espectros_processados.csv` | Espectros após o pré-processamento |
| `registro.json` | Parâmetros efetivos, decisões automáticas, versões, semente, tempos, SHA-256 dos dados |
| `figuras/` | Pré-processamento, QC, espectros médios, PCA, diferenças, desempenho, matrizes de confusão, acurácia por doador, VIP, perfis de oclusão, pesos/contribuições do PCA-LDA e curvas ROAR (`retreino_<cen>_<tarefa>.png`) |

Com mais de uma base: `saidas/resumo_geral.csv` e `saidas/comparacao_bases.png`.

## Cenários

Um cenário repete a análise com um recorte da base, por exemplo sem um doador:

```yaml
cenarios:
  - nome: completo
  - nome: sem_dia01
    excluir_grupos: [dia01]
```

## Garantias contra vazamento de dados

- O pré-processamento age em cada espectro isoladamente e não usa rótulos.
- Padronização, PCA e PLS ficam dentro do pipeline de cada modelo e são reajustados só com o treino de cada dobra.
- Hiperparâmetros (inclusive a época de parada das redes) são escolhidos só dentro do treino.
- Nenhum espectro do doador de teste participa de qualquer ajuste.

## Reprodutibilidade

Semente fixa; versões e parâmetros em `registro.json`; o SHA-256 dos arquivos lidos identifica a base usada.

## Ferramentas auxiliares (`ferramentas/`, `exemplos/`)

- `ferramentas/exportar_latex.py`: utilitário do autor para exportar tabelas LaTeX e figuras para a monografia (não usado pelo programa principal).
- `ferramentas/figuras_tcc.py` e `ferramentas/regerar_matrizes.py`: figuras e matrizes de confusão da monografia a partir de `saidas/`.
- `exemplos/gerar_base_sintetica.py`: gera uma base sintética para testar o programa.
- `exemplos/gerar_bases_de_teste.py`: gera as bases sintéticas que acionam os ramos de decisão (usada por `testes/test_ramos.py`).
