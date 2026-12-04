"""Gera bases sintéticas que acionam os ramos de decisão da automação (origem: caderno E12).

Uso: `python exemplos/gerar_bases_de_teste.py <pasta_de_saida>`; ou `gerar(pasta)` a partir de `testes/test_ramos.py`.
Cada base tem duas classes (Controle, Doente), 4 doadores (dia01..dia04) e 12 espectros por doador e classe.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PICOS = ((1.0, 1000, 8), (0.8, 1375, 10), (1.2, 1585, 12), (0.6, 1640, 9), (0.5, 750, 10))

# O que a automação deve decidir em cada base (verificado em testes/test_ramos.py)
ESPERADO = {
    "B1_brutos_cosmicos": "airPLS; raios cósmicos corrigidos > 0",
    "B2_pre_corrigida": "só envelope (fundo ≈ 0)",
    "B3_grades_diferentes": "interpolação para grade comum",
    "B4_espectros_ruins": "3 exclusões (QC-1/QC-2)",
    "B5_pixel_morto": "airPLS (a heurística pelo mínimo pode errar; ver E10)",
    "B6_sem_doador": "sem grupo: validação por espectro, com aviso",
    "B7_externo_aquecidas": "só envelope (já processado); sem doador",
}


def espectro(wn, desloc, fundo, rng):
    picos = [(a + (desloc if c == 1375 else 0), c, w) for a, c, w in PICOS]
    s = sum(a * np.exp(-0.5 * ((wn - c) / w) ** 2) for a, c, w in picos)
    return 500 * s * rng.uniform(0.8, 1.2) + fundo * (1 + 0.3 * (wn - wn[0]) / (wn[-1] - wn[0])) + rng.normal(0, 8, len(wn))


def gravar(raiz, nome, casos):
    """casos: lista de (classe, arquivo, wn, intensidade); grava raiz/nome/classe/arquivo (duas colunas, tabulação)."""
    for classe, arq, wn, I in casos:
        d = Path(raiz) / nome / classe
        d.mkdir(parents=True, exist_ok=True)
        (d / arq).write_text("\n".join(f"{a:.3f}\t{b:.8g}" for a, b in zip(wn, I)), encoding="utf-8")


def base(raiz, nome, rng, fundo=2000, grades=1, cosmicos=0, ruins=0, sem_doador=False, pixel_morto=False):
    casos = []
    for classe, desloc in (("Controle", 0.0), ("Doente", 0.3)):
        for d in range(4):
            for i in range(12):
                wn = np.linspace(600, 1800, 360 if (grades == 1 or i % 2 == 0) else 343)
                I = espectro(wn, desloc, fundo, rng)
                if cosmicos and i < cosmicos:
                    I[rng.integers(20, len(wn) - 20)] += 30 * I.max()
                if pixel_morto:
                    I[150] = 0
                    I[-3:] = 0
                arq = f"cel{i:02d}.txt" if sem_doador else f"cel{i:02d}_dia{d + 1:02d}.txt"
                casos.append((classe, arq, wn, I))
    for r in range(ruins):                       # QC-1 (fundo negativo) e QC-2 (área ≤ 0)
        wn = np.linspace(600, 1800, 360)
        casos.append(("Controle", f"ruim_neg{r}_dia01.txt", wn, -np.abs(espectro(wn, 0, fundo, rng))))
    gravar(raiz, nome, casos)


def gerar(raiz, externo_csv=None):
    """Grava B1..B6 (e B7, se `externo_csv` existir) em `raiz`. Retorna a lista de nomes gerados."""
    rng = np.random.default_rng(0)
    base(raiz, "B1_brutos_cosmicos", rng, cosmicos=3)
    base(raiz, "B2_pre_corrigida", rng, fundo=0)
    base(raiz, "B3_grades_diferentes", rng, grades=2)
    base(raiz, "B4_espectros_ruins", rng, ruins=3)
    base(raiz, "B5_pixel_morto", rng, pixel_morto=True)
    base(raiz, "B6_sem_doador", rng, sem_doador=True)
    nomes = ["B1_brutos_cosmicos", "B2_pre_corrigida", "B3_grades_diferentes", "B4_espectros_ruins", "B5_pixel_morto", "B6_sem_doador"]
    if externo_csv is not None and Path(externo_csv).exists():
        ext = pd.read_csv(externo_csv)
        wn_ext = ext.columns[10:].astype(float).to_numpy()
        gravar(raiz, "B7_externo_aquecidas", [(r["grupo"], f"esp{i:03d}.txt", wn_ext, r.iloc[10:].to_numpy(float)) for i, r in ext.iterrows()])
        nomes.append("B7_externo_aquecidas")
    return nomes


if __name__ == "__main__":
    destino = Path(sys.argv[1] if len(sys.argv) > 1 else "bases_de_teste")
    ext = Path(__file__).resolve().parents[2] / "dados_espectros" / "externo_controle_aquecidas" / "externo_302-1797.csv"
    print(gerar(destino, ext))
