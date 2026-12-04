# Notebooks da automação

- `notebook/fluxo-da-automacao.ipynb`: o fluxo da automação, etapa por etapa (abaixo).
- `notebook/validacao-externa.ipynb`: salvar os modelos e usá-los em dados novos (seção no fim desta página).

## Fluxo da automação

`notebook/fluxo-da-automacao.ipynb` percorre, etapa por etapa, o mesmo caminho do `executar.py`, chamando as mesmas funções do `core/` (`pipeline.executar_base`). Em cada etapa, mostra o que entrou, o que saiu e por quê.

### Etapas

| Seção | Etapa | Módulo |
|---|---|---|
| 0 | Configuração e parâmetros | `config.py` |
| 1 | Leitura (classes, doadores, grade espectral) | `dados.py` |
| 2–3 | Pré-processamento e controle de qualidade | `preprocessamento.py` |
| 4 | Estatísticas descritivas (médias, PCA, diferenças por doador) | `avaliacao.py`, `graficos.py` |
| 5 | Tarefas, cenário e validação por doador | `avaliacao.py` |
| 6–7 | Modelos lineares, não lineares e redes profundas | `modelos.py`, `redes.py` |
| 8–9 | Métricas, IC 95%, teste por doador e VIP | `avaliacao.py` |
| 10 | Explicabilidade por oclusão e fidelidade | `explicabilidade.py` |
| 11 | Retreino ROAR/KAR e faixa fixa | `explicabilidade.py` |
| 12 | Automação completa e relatório (opcional) | `pipeline.py`, `relatorio.py` |

As seções 5–11 mostram **um cenário e uma tarefa**. A automação faz o mesmo para todos; a seção 12 roda tudo e gera o `relatorio.html`.

### Parâmetros (célula da seção 0)

| Parâmetro | Padrão | Efeito |
|---|---|---|
| `CONFIG` | `cfgs/fenilmercurio.yaml` | Configuração usada (ou `None` com `PASTA_DADOS`) |
| `PASTA_DADOS` | `None` | Pasta com uma subpasta por classe, dispensando o YAML |
| `CENARIO` | `"completo"` | Cenário mostrado nas seções 5–11 |
| `TAREFA` | `None` | `None` = primeira tarefa binária (ex.: Controle × FM1) |
| `USAR_REDES` | `None` | `None` = só com GPU; `True`/`False` força |
| `RODAR_EXPLICABILIDADE` | `True` | Liga a seção 10 |
| `RODAR_RETREINO` | `True` | Liga a seção 11 (a mais cara) |
| `RODAR_PIPELINE_COMPLETO` | `False` | Liga a seção 12 (~1 h com redes e GPU) |

### Como rodar

Abra o notebook a partir da pasta `notebook/` (Jupyter ou VS Code) e execute as células em ordem. Para rodar sem abrir e salvar as saídas no próprio arquivo:

```bash
cd notebook
python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 fluxo-da-automacao.ipynb
```

Figuras e tabelas vão para `notebook/saidas/` (não versionada).

## Validação externa

`notebook/validacao-externa.ipynb` mostra, com a base do TCC, o caminho completo da validação externa: separa dois
doadores (dia16 e dia18) como "dados novos", treina e **salva o pacote de modelos** com os outros quatro, recarrega e
confere que as predições não mudam, valida os doadores separados (com e sem rótulos) e, por fim, aplica os modelos a
dados de outra origem (Controle e hemácias aquecidas, já pré-processados) para mostrar os alertas da ferramenta.

| Parâmetro | Padrão | Efeito |
|---|---|---|
| `DOADORES_EXTERNOS` | `["dia16", "dia18"]` | Doadores que ficam fora do treino |
| `USAR_REDES` | `True` | Treina e salva também as redes profundas (17 min com a RTX 3060; o pacote fica com ~590 MB, quase tudo da Deep CNN) |
| `TRABALHO` | `notebook/saidas_validacao/` | Onde ficam os dados copiados, o pacote e os relatórios (apagada a cada execução; não versionada) |

```bash
cd notebook
python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 validacao-externa.ipynb
```
