# Experimentos do Relatório 1 (T21)

Notebooks gerados por `_gerador/gerar.py`. Regenerar apaga as saídas. Utilidades em `comum.py`. Saídas em `saidas/`.
Partem da execução da automação de 23/11 (`raman-auto/saidas/brutos/`), sem alterar a automação.

| Notebook | Motivação | Tempo estimado | Estado |
|---|---|---|---|
| E01 ROAR/KAR base completa | Motivado por estender a verificação por retreino (ROAR/KAR) à base completa, com os 6 doadores, e por ver como a confirmação da região de 1530–1660 cm⁻¹ varia com a fração de canais removidos ou mantidos (5% a 30%). | segundos | ✅ executado — critério atendido |
| E02 Doador 1 em FM2 (T15, T16) | Motivado por o doador 1 não ter amostras FM2: separar quanto da diferença entre os cenários vem de tirá-lo do teste e quanto vem de tirá-lo do treino, e comparar a AB agregada com a média das AB por doador. | 3 min | ✅ |
| E03 Anti-aprendizado FM2 (T19) | Motivado por entender o desempenho abaixo do acaso em Controle × FM2: medir se a direção FM2 − Controle de cada doador concorda com a dos demais doadores e se isso acompanha a AB de cada um. | segundos | ✅ |
| E04 Teste do sinal (T07) | Motivado por conferir as premissas do teste do sinal por doador: como os empates (AB = 1/C) são contados e se P(AB_d > 1/C) fica perto de 1/2 sob a hipótese nula, sobretudo em doadores desbalanceados. | 5 min | ✅ |
| E05 PLS-DA variantes (T05) | Motivado por detalhar a regra de decisão do PLS-DA e testar o efeito de dar peso igual às classes (ponderação 1/n_c e LDA com priors uniformes sobre os escores). | 1 min | ✅ (ver P1) |
| E06 Redes com todos os doadores (T09) | Motivado por dar às redes as mesmas condições das clássicas: retreinar com 100% dos doadores de treino (ou combinar várias divisões internas) em vez de usar só parte deles. | 64 min GPU | ✅ (só com suavização) |
| E07 MLP justo (T09) | Motivado por avaliar o MLP com validação interna agrupada por doador, sem parada antecipada por espectro e com o número de componentes da PCA escolhido na grade. | 7 min | ✅ |
| E08 Grade PCA-LDA (T06) | Motivado por o número de componentes do PCA-LDA cair com frequência no topo da grade: ampliar a grade e aplicar o limite min(n_interno − C, p) em cada dobra interna. | 3 min | ✅ |
| E09 QC-3 por dobra (T10) | Motivado por preparar a automação para bases em que a exclusão pelo QC-3 esteja ligada: comparar a referência (mediana e MAD) global com a estimada só nos doadores de treino. | 11 min | ✅ |
| E10 Linha de base percentil (T11) | Motivado por tornar a escolha automática da linha de base robusta a pixels mortos ou quedas na borda, trocando o mínimo por um percentil baixo. | segundos | ✅ |
| E11 LightGBM/MiniROCKET/TabPFN (T02) | Motivado por ampliar a comparação com paradigmas pensados para amostras pequenas (*boosting* regularizado, MiniROCKET e TabPFN), além dos não lineares clássicos e das redes. | 20 min | ✅ inclusive TabPFN v2 (pesos abertos) — empate com os lineares, ver P5 |
| E12 Ramos da automação (T12) | Motivado por exercitar os ramos automáticos que a base A2 não aciona (só envelope, interpolação, despike, exclusões QC-1/QC-2, aviso de grupo) em bases sintética e externa. | 1 min | ✅ |
| E13 ROAR aninhado (T18) | Motivado por obter as regiões do ROAR com modelos que nunca viram o doador de teste (oclusão aninhada) e conferir se a região e a queda coincidem com as do E01. | 6 min | ✅ |

Executar: `python -m jupyter nbconvert --to notebook --execute --inplace <nb>.ipynb` (os longos, destacados com Start-Process).
