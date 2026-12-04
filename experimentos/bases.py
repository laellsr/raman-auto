"""Acesso às bases produzidas pelos notebooks de dados (01–03).

| Nome         | Planilha                         | Conteúdo                                                       |
|--------------|----------------------------------|----------------------------------------------------------------|
| A            | dados_bruto.csv                  | 460 brutos, airPLS + envelope + área (base principal)          |
| B            | dados_baseline.csv               | 370 da baseline do Jonas, envelope + área (T1)                 |
| B-original   | dados_baseline_original.csv      | os mesmos 370 como estão nos arquivos do Jonas (sensibilidade) |
| J            | dados_selecionados.csv           | os 99 do Jonas como ele os deixou (J-original, 849–1701 cm^-1) |
| J-B          | dados_selecionados.csv           | os 92 selecionados presentes na baseline, tratamento da base B |
| J-A          | dados_selecionados.csv           | os 75 selecionados presentes nos brutos, tratamento da base A  |

Regra: cada base tem um único tratamento; nunca misturar bases num mesmo modelo.
A coluna ``sessao`` é a unidade estatística (dia01…dia18; "desconhecida" = série Ery001).
"""
from pathlib import Path

import numpy as np

import raman_prep as rp

SAIDAS = Path(__file__).resolve().parent / "saidas"
FONTES = {
    "A": ("dados_bruto.csv", {}),
    "B": ("dados_baseline.csv", {"uso": "principal"}),
    "B-original": ("dados_baseline_original.csv", {"uso": "principal"}),
    "J": ("dados_selecionados.csv", {"versao": "J-original"}),
    "J-B": ("dados_selecionados.csv", {"versao": "J-B"}),
    "J-A": ("dados_selecionados.csv", {"versao": "J-A"}),
}
DESCRICAO = {
    "A": "A — brutos (460; airPLS + envelope + área)",
    "B": "B — baseline do Jonas (370; envelope + área)",
    "B-original": "B-original — baseline do Jonas sem correção (370)",
    "J": "J — 99 selecionados, como o Jonas deixou (849–1701 cm⁻¹)",
    "J-B": "J-B — selecionados com o tratamento de B (92)",
    "J-A": "J-A — selecionados com o tratamento de A (75)",
}


def carregar(nome, sem_desconhecida=False, faixa=None):
    """Retorna (meta, X, wn, y, sessao) da base ``nome``.

    ``sem_desconhecida``: remove os espectros de sessão desconhecida (Ery001).
    ``faixa``: (inicio, fim) para recortar e renormalizar por área (ex.: (849, 1701)).
    """
    arquivo, filtros = FONTES[nome]
    meta, X, wn = rp.carregar_dados_csv(SAIDAS / arquivo, **filtros)
    if sem_desconhecida:
        m = (meta["sessao"] != "desconhecida").to_numpy()
        meta, X = meta[m].reset_index(drop=True), X[m]
    if faixa is not None:
        X, wn = rp.recortar(X, wn, faixa[0] - 0.01, faixa[1] + 0.01)
        X = rp.normalizar_area(X, wn)
    return meta, X, wn, meta["grupo"].to_numpy(), meta["sessao"].to_numpy()


def resumo(nome, sessao, y):
    import pandas as pd
    return pd.crosstab(pd.Series(sessao, name=f"sessão ({nome})"), pd.Series(y, name="grupo"),
                       margins=True, margins_name="Total")
