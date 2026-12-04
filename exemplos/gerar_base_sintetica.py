"""Base sintética para testar a automação: 2 classes, CSV com ';' e vírgula decimal, cabeçalho,
grades diferentes entre arquivos, sem identificação de grupo no nome."""
import sys
from pathlib import Path

import numpy as np

raiz = Path(sys.argv[1])
rng = np.random.default_rng(0)
for classe, desloc in (("Saudavel", 0.0), ("Doente", 0.25)):
    d = raiz / classe
    d.mkdir(parents=True, exist_ok=True)
    for i in range(40):
        n = 300 if i % 2 else 320                       # grades diferentes
        wn = np.linspace(600 + (i % 3), 1700, n)
        y = sum(a * np.exp(-0.5 * ((wn - c) / w) ** 2) for a, c, w in
                ((1.0, 1000, 8), (0.8 + desloc, 1375, 10), (1.2, 1585, 12), (0.6, 1640, 9)))
        y = 500 * y * rng.uniform(0.7, 1.3) + 2000 + 0.5 * (wn - 600) + rng.normal(0, 12, n)
        linhas = ["Raman shift;Intensity"] + [f"{a:.3f};{b:.2f}".replace(".", ",") for a, b in zip(wn, y)]
        (d / f"cel_{i:02d}.csv").write_text("\n".join(linhas), encoding="utf-8")
print("ok")
