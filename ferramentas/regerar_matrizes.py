"""Regera as matrizes de confusão de uma execução já feita, a partir de predicoes.csv.

Não treina nenhum modelo: lê as predições salvas, recalcula as matrizes e a acurácia
balanceada de cada modelo (mostrada no título de cada matriz) e sobrescreve as figuras
confusao_*.png da pasta de figuras da execução.

Uso: python ferramentas/regerar_matrizes.py saidas/brutos [saidas/linha_de_base_na_origem ...]
"""

import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import balanced_accuracy_score, confusion_matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import graficos as gr  # noqa: E402


def regerar(pasta: Path) -> None:
    pred = pd.read_csv(pasta / "predicoes.csv")
    for (cnome, tnome), d in pred.groupby(["cenário", "tarefa"], sort=False):
        classes = sorted(d["verdadeira"].unique())
        cms, bacc = {}, {}
        for nome, dm in d.groupby("modelo", sort=False):
            cms[nome] = confusion_matrix(dm["verdadeira"], dm["prevista"], labels=classes)
            bacc[nome] = balanced_accuracy_score(dm["verdadeira"], dm["prevista"])
        caminho = pasta / "figuras" / gr.nome_arquivo("confusao", cnome, tnome)
        gr.matrizes_confusao(cms, classes, f"{tnome} — matrizes de confusão (cenário: {cnome})", caminho, bacc=bacc)
        print(caminho)


if __name__ == "__main__":
    for p in sys.argv[1:]:
        regerar(Path(p))
