"""Utilidades comuns aos notebooks E01–E13 (Relatório 1, tarefa T21).

Os notebooks partem da execução da automação de 23/11 (`raman-auto/saidas/brutos/`), que é a fonte
dos números do TCC. Nada aqui altera a automação: as variantes são implementadas nos notebooks.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parents[1]                    # .../TCC
AUTO = RAIZ / "raman-auto"
if str(AUTO) not in sys.path:
    sys.path.insert(0, str(AUTO))

from core import avaliacao as av              # noqa: E402
from core import config as cf                 # noqa: E402
from core import modelos as md                # noqa: E402

BRUTOS = AUTO / "saidas" / "brutos"                       # execução de 23/11 (números do TCC)
BRUTOS_SEM_SG = AUTO / "saidas_sem_suavizacao" / "brutos"  # mesma execução sem a suavização SG
SAIDA = AQUI / "saidas"
SAIDA.mkdir(exist_ok=True)

CFG = cf.mesclar(cf.PADRAO, yaml.safe_load((AUTO / "cfgs" / "fenilmercurio.yaml").read_text(encoding="utf-8")))
PASTA_BRUTOS = (AUTO / "cfgs" / CFG["bases"][0]["pasta"]).resolve()
SEMENTE = CFG["semente"]

TAREFAS = {"3 classes": ["Controle", "FM1", "FM2"],
           "Controle × FM1": ["Controle", "FM1"],
           "Controle × FM2": ["Controle", "FM2"]}
CENARIOS = {"completo": [], "sem_dia01": ["dia01"]}
LINEARES = ["LDA", "PCA-LDA", "PLS-DA"]


def carregar(suavizado=True):
    """Espectros já pré-processados pela automação (475 × 446). Retorna X, y, g, wn, meta."""
    df = pd.read_csv((BRUTOS if suavizado else BRUTOS_SEM_SG) / "espectros_processados.csv")
    cols = [c for c in df.columns if c not in ("caminho", "classe", "grupo")]
    return (df[cols].to_numpy(float), df["classe"].to_numpy(), df["grupo"].to_numpy(),
            np.array(cols, float), df[["caminho", "classe", "grupo"]])


def recortar(X, y, g, tarefa, cenario):
    """Subconjunto de uma tarefa num cenário (mesma regra da automação)."""
    m = np.isin(y, TAREFAS[tarefa]) & ~np.isin(g, CENARIOS[cenario])
    return X[m], y[m], g[m]


def divisoes(y, g):
    return av.divisoes_externas(y, g, CFG["avaliacao"], SEMENTE)[0]


def resumir(y, pred, g, classes, **extra):
    """Métricas no formato da automação: AB, F1, MCC, acertos, IC por bootstrap de doadores e sinais."""
    pred = np.asarray(pred, dtype=object)
    lo, hi = av.bootstrap_grupos(y, pred, g, CFG["avaliacao"]["bootstrap"], SEMENTE)
    vals, sinais = av.por_grupo(y, pred, g, classes)
    out = {**extra, "n": len(y), **av.metricas(y, pred, classes), "IC95% inf": lo, "IC95% sup": hi}
    if sinais:
        out["doadores acima do acaso"] = f"{sinais['acima do acaso']}/{sinais['grupos completos']}"
        out["média por doador"] = float(np.mean(list(vals.values())))
    return out


def aninhado(pipeline, grade, X, y, g, n_jobs=4, guardar=False):
    """Validação aninhada idêntica à da automação (LODO externo, StratifiedGroupKFold(3) interno)."""
    return av.avaliar_aninhado(pipeline, grade, X, y, g, divisoes(y, g), CFG["avaliacao"], SEMENTE,
                               n_jobs, guardar_modelos=guardar)


def referencia():
    """Resultados do TCC (execução de 23/11)."""
    return pd.read_csv(BRUTOS / "resultados.csv")


def cronometro():
    t0 = time.time()
    return lambda: f"{(time.time() - t0) / 60:.1f} min"


def fmt(df, casas=2):
    return df.round(casas)
