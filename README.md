<div align="center">

# raman-auto

**Da pasta de espectros Raman ao relatório completo, em um comando e sem nenhuma etapa manual.**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Go](https://img.shields.io/badge/Go-1.26-00ADD8?logo=go&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-GPU%20opcional-EE4C2C?logo=pytorch&logoColor=white)
![Plataformas](https://img.shields.io/badge/Windows%20%7C%20Linux%20%7C%20macOS-suportado-555)

</div>

---

Você tem espectros Raman separados por classe e quer saber **se as classes são distinguíveis, com qual modelo e por quais bandas**. O raman-auto lê a pasta, pré-processa, faz o controle de qualidade, compara nove classificadores com validação por doador, explica as decisões dos modelos e entrega um relatório HTML pronto para ler.

```bash
python executar.py --dados minha_base/
```

## Por que usar

- **Zero configuração para começar.** Classes, doadores, separador, cabeçalho, faixa espectral, linha de base e esquema de validação são deduzidos dos próprios arquivos. Um YAML só é necessário para o que fugir do padrão.
- **Resultados honestos, sem vazamento de dados.** Um doador inteiro fica de fora em cada teste, os hiperparâmetros são escolhidos em validação aninhada só com o treino, e os intervalos de confiança reamostram doadores, não espectros.
- **Nove modelos lado a lado.** Lineares (LDA, PCA-LDA, PLS-DA), não lineares (SVM-RBF, Random Forest, MLP) e redes profundas (Deep CNN, SANet, RamanNet, com GPU quando houver); opcionais, desligados por padrão: TabPFN e PCA-TabPFN (`pip install tabpfn`).
- **Explicabilidade de verdade.** Oclusão por janela com atribuição de bandas Raman, teste de fidelidade fora da amostra e retreino ROAR/KAR para checar se a região apontada é realmente necessária.
- **Relatório pronto.** Resumo executivo, guia de leitura, matrizes de confusão, acurácia por doador, VIP, perfis de oclusão e todos os CSVs por trás de cada figura.
- **Modelos reaproveitáveis.** `--salvar-modelos` guarda os modelos treinados numa pasta com data e hora; `validar.py` (ou `raman validate`) os recarrega para classificar dados novos, com o mesmo pré-processamento do treino, e gera um relatório comparando com a validação cruzada.
- **Reprodutível.** Semente fixa, versões das bibliotecas, parâmetros efetivos e SHA-256 dos dados gravados em `registro.json`.

## Três formas de usar

| | Para quem | Como | Documentação |
|---|---|---|---|
| **Script Python** | Quem quer o resultado direto | `python executar.py --config cfgs/fenilmercurio.yaml` | [RAMAN-AUTO.md](RAMAN-AUTO.md) |
| **Raman Studio** | Quem prefere uma interface | `./raman` abre a TUI: assistente, painel em tempo real, gráficos no terminal, editor de configurações | [RAMAN-STUDIO.md](RAMAN-STUDIO.md) |
| **Notebook** | Quem quer entender cada etapa | `notebook/fluxo-da-automacao.ipynb` percorre o fluxo com as mesmas funções do núcleo | [RAMAN-NOTEBOOK.md](RAMAN-NOTEBOOK.md) |

Os três usam o mesmo núcleo (`core/`), então os números são os mesmos.

## Começo rápido

```bash
pip install -r requirements.txt

# sua base: uma subpasta por classe
python executar.py --dados caminho/para/minha_base --sem-redes

# abra o relatório
saidas/minha_base/relatorio.html
```

Sem redes profundas, termina em poucos minutos em CPU comum. Com elas, cerca de 66 minutos na base do TCC com GPU (RTX 3060) e todas as etapas ligadas (cerca de 49 sem `retreino.oclusao_aninhada`).

Validação externa com os modelos salvos:

```bash
python executar.py --dados minha_base/ --salvar-modelos     # cria modelos/minha_base_DD-MM-AAAA_HHhMM/
python validar.py --modelos modelos/<pacote> --dados dados_novos/
```

## Como funciona

```text
pasta de espectros
  → leitura (classes, doadores, grade comum)
  → pré-processamento (raios cósmicos, airPLS, Savitzky-Golay, normalização)
  → controle de qualidade (exclusões registradas com o motivo)
  → estatísticas descritivas (médias, PCA, diferenças dentro do doador)
  → 9 modelos com validação aninhada por doador
  → métricas, IC 95% e teste de sinais por doador
  → explicabilidade (oclusão, fidelidade, ROAR/KAR)
  → relatorio.html + CSVs + registro.json
```

## Estrutura

| Pasta | Conteúdo |
|---|---|
| `core/` | Pipeline: dados, pré-processamento, modelos, redes, avaliação, explicabilidade, relatório |
| `cli/` | Código-fonte do Raman Studio (Go) |
| `notebook/` | Notebooks do fluxo da automação e da validação externa |
| `cfgs/` | Arquivos YAML de configuração (base do TCC, sem suavização e protocolo alternativo para as análises complementares) |
| `ferramentas/` | Utilitários do autor (exportação para a monografia) |
| `exemplos/` | Geradores de bases sintéticas para teste |
| `testes/` | Testes dos ramos de decisão em bases sintéticas (`pytest testes/test_ramos.py`) |
| `saidas/` | Resultados das execuções e das validações externas (não versionado) |
| `modelos/` | Pacotes de modelos salvos (não versionado) |

## Origem

Desenvolvido no Trabalho de Conclusão de Curso em Ciência da Computação (Instituto de Computação, UFAL) para classificar espectros Raman de eritrócitos expostos ao acetato de fenilmercúrio.
