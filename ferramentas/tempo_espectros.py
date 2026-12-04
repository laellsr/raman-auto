# Ferramenta auxiliar do autor. NÃO é usada pelo programa principal (executar.py / core).
"""Tempo da automação em função do número de espectros. Grava em saidas_complementares/.
(1) leitura + pré-processamento + QC: subconjuntos da base e, acima de 475, os mesmos arquivos repetidos;
(2) os nove modelos, na tarefa de três classes: subconjuntos estratificados por doador e classe."""
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
SAIDA = RAIZ / "saidas_complementares"
sys.path.insert(0, str(RAIZ))
from core import avaliacao as av, config, dados, modelos as md, preprocessamento as pp, redes as rd  # noqa: E402

if __name__ == "__main__":
    SAIDA.mkdir(exist_ok=True)
    cfg = config.carregar(RAIZ / "cfgs/fenilmercurio.yaml")
    cfg = config.da_base(cfg, cfg["bases"][0])
    meta, X0, wn0, info = dados.ler_base(cfg["pasta"], cfg["dados"])
    rng = np.random.default_rng(0)

    def amostra(frac):
        if frac >= 1:
            return np.arange(len(meta))
        idx = []
        for _, i in meta.groupby(["grupo", "classe"]).groups.items():
            i = np.array(i)
            idx += list(rng.choice(i, max(1, round(frac * len(i))), replace=False))
        return np.sort(idx)

    # ---- (1) leitura, pré-processamento e QC
    pasta, L = Path(cfg["pasta"]), []
    with tempfile.TemporaryDirectory() as tmp:
        for rep in (0.25, 0.5, 1, 2, 4):
            d = Path(tmp) / str(rep)
            idx = amostra(min(rep, 1))
            for c in range(max(1, int(rep))):
                for j in idx:
                    f = pasta / meta["caminho"][j]
                    dest = d / f.parent.name / f"r{c}_{f.name}"
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(f.read_bytes())
            for k in range(6):                     # a 1ª repetição aquece o cache e é descartada
                t0 = time.perf_counter()
                m, X, wn, _ = dados.ler_base(d, cfg["dados"])
                Xp, _, extras, _ = pp.preprocessar(X, wn, cfg["preprocessamento"])
                pp.controle_qualidade(Xp, extras, cfg["qualidade"])
                if k:
                    L.append({"n": len(m), "repeticao": k, "tempo_s": time.perf_counter() - t0})
            print(L[-1], flush=True)
    pd.DataFrame(L).to_csv(SAIDA / "tempo_preparo.csv", index=False)

    # ---- (2) modelos
    Xp, wn, _, _ = pp.preprocessar(X0, wn0, cfg["preprocessamento"])
    y, g = meta["classe"].to_numpy(), meta["grupo"].to_numpy()
    cat, a, L = md.catalogo(cfg), cfg["avaliacao"], []
    av.avaliar_aninhado(cat["PCA-LDA"]["pipeline"], cat["PCA-LDA"]["grade"], Xp, y, g,
                        av.divisoes_externas(y, g, a, 0)[0][:1], a, 0, 4)     # abre os processos paralelos
    for frac in (0.25, 0.5, 0.75, 1):
        i = amostra(frac)
        X, yy, gg = Xp[i], y[i], g[i]
        divs = av.divisoes_externas(yy, gg, a, 0)[0]
        for nome, mo in cat.items():
            t0 = time.perf_counter()
            av.avaliar_aninhado(mo["pipeline"], mo["grade"], X, yy, gg, divs, a, 0, mo["n_jobs"])
            L.append({"n": len(i), "modelo": nome, "familia": mo["familia"], "tempo_s": time.perf_counter() - t0})
        for nome in cfg["modelos"]["redes_profundas"]:
            t0 = time.perf_counter()
            for s in cfg["modelos"]["sementes_redes"]:
                rd.avaliar_rede(nome, X, yy, gg, info["classes"], divs, semente=s, semente_divisao=0)
            L.append({"n": len(i), "modelo": nome, "familia": "rede profunda", "tempo_s": time.perf_counter() - t0})
        pd.DataFrame(L).to_csv(SAIDA / "tempo_modelos.csv", index=False)
        print(len(i), round(sum(r["tempo_s"] for r in L if r["n"] == len(i))), "s", flush=True)
