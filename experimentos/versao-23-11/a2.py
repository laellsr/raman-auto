"""Utilidades do ciclo de experimentos de 19/11/2026 (base A2, pré-processamento do TCC com suavização).

Tudo o que é metodológico vem da automação (`raman-auto/core`): pré-processamento, controle de
qualidade, catálogo de modelos e grades, validação aninhada com o doador de fora, redes profundas e
métricas. Assim os notebooks e a automação ficam comparáveis.

Uso nos notebooks (rodando de dentro de `experimentos/`):
    import a2
    meta, X, wn = a2.carregar()                       # dados pré-processados salvos pelo notebook 01
    X, y, g = a2.tarefa(meta, X, "Controle × FM1")    # sem dia01 por padrão; só as classes da tarefa
    pred, esc = a2.avaliar(pipeline, grade, X, y, g)  # validação aninhada, doador de fora
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent / "raman-auto"))

from core import avaliacao as av          # noqa: E402
from core import config as cfg_auto       # noqa: E402
from core import modelos as mdl           # noqa: E402
from core import preprocessamento as pp   # noqa: E402

PASTA_BRUTOS = AQUI.parent / "dados_espectros" / "bruto_rotulado_pelo_jonas"
PASTAS = {"Controle": "Controle", "Fenilmercurio1": "FM1", "Fenilmercurio2": "FM2"}
DOADOR = {"dia01": 1, "dia04": 2, "dia09": 3, "dia11": 4, "dia16": 5, "dia18": 6}
CLASSES = ["Controle", "FM1", "FM2"]
CORES = {"Controle": "black", "FM1": "tab:red", "FM2": "tab:blue"}
TAREFAS = {"3 classes": ["Controle", "FM1", "FM2"],
           "Controle × FM1": ["Controle", "FM1"],
           "Controle × FM2": ["Controle", "FM2"]}
SAIDAS = AQUI / "saidas"
CSV_DADOS = SAIDAS / "dados_a2_suavizado.csv"
SEMENTE = 0
SEMENTES_REDES = [0, 1, 2]

# configuração do TCC = padrão da automação (a suavização SG 5/2 está ligada por padrão desde 19/11)
CFG = cfg_auto.mesclar(cfg_auto.PADRAO, {"semente": SEMENTE})
assert CFG["preprocessamento"]["suavizacao"]["ativo"], "a suavização deve estar ligada (decisão de 19/11)"


# ------------------------------------------------------------------------------- dados
def ler_brutos():
    """Lê os 475 espectros brutos da A2. Retorna (meta, X_bruto, wn); meta: arquivo, grupo, sessao, doador."""
    import re
    linhas, esp, wn = [], [], None
    for pasta, g in PASTAS.items():
        for f in sorted((PASTA_BRUTOS / pasta).glob("*.txt")):
            d = np.loadtxt(f)
            wn = d[:, 0] if wn is None else wn
            assert np.allclose(d[:, 0], wn), f
            s = re.findall(r"(dia\d+)", f.stem)[-1]
            linhas.append(dict(arquivo=f.name, grupo=g, sessao=s, doador=DOADOR[s]))
            esp.append(d[:, 1])
    return pd.DataFrame(linhas), np.vstack(esp), wn


def preprocessar(X_bruto, wn):
    """Pré-processamento do TCC (automação). Retorna (X_proc, wn, extras, registro, qc)."""
    Xp, wp, extras, reg = pp.preprocessar(X_bruto, wn, CFG["preprocessamento"])
    qc = pp.controle_qualidade(Xp, extras, CFG["qualidade"])
    return Xp, wp, extras, reg, qc


def salvar(meta, X, wn, caminho=CSV_DADOS):
    caminho.parent.mkdir(exist_ok=True)
    cols = [f"{w:.3f}" for w in wn]
    pd.concat([meta.reset_index(drop=True), pd.DataFrame(X, columns=cols)], axis=1).to_csv(caminho, index=False)


def carregar(caminho=CSV_DADOS, somente_incluidos=True):
    """Lê o CSV salvo pelo notebook 01. Retorna (meta, X, wn)."""
    d = pd.read_csv(caminho)
    num = [c for c in d.columns if _e_numero(c)]
    meta = d.drop(columns=num)
    X, wn = d[num].to_numpy(float), np.array([float(c) for c in num])
    if somente_incluidos and "qc_status" in meta:
        m = (meta.qc_status == "incluido").to_numpy()
        meta, X = meta[m].reset_index(drop=True), X[m]
    return meta, X, wn


def _e_numero(c):
    try:
        float(c)
        return True
    except ValueError:
        return False


def tarefa(meta, X, nome, sem_dia01=True):
    """Filtra a tarefa ANTES de tudo: só as classes da tarefa (o modelo é treinado do zero com elas) e,
    por padrão, sem o doador dia01. Retorna (X, y, grupos)."""
    m = meta.grupo.isin(TAREFAS[nome]).to_numpy()
    if sem_dia01:
        m = m & (meta.sessao != "dia01").to_numpy()
    return X[m], meta.grupo.to_numpy()[m], meta.sessao.to_numpy()[m]


def recortar(X, wn, corte):
    """corte: 0 = completo; int = mantém wn >= corte; tupla (a, b) = só a faixa [a, b]."""
    wn = np.asarray(wn)
    if isinstance(corte, tuple):
        m = (wn >= corte[0] - 0.01) & (wn <= corte[1] + 0.01)
    else:
        m = wn >= corte
    return X[:, m], wn[m]


# ---------------------------------------------------------------------------- modelos
def catalogo():
    """Modelos e grades do TCC (automação): {nome: {"familia", "pipeline", "grade"}}."""
    return mdl.catalogo(CFG)


def divisoes(y, g):
    """Laço externo: um doador de fora por vez."""
    return av.divisoes_externas(y, g, CFG["avaliacao"], SEMENTE)[0]


def avaliar(pipeline, grade, X, y, g, n_jobs=4):
    """Validação aninhada (externa: doador de fora; interna: StratifiedGroupKFold nos doadores de treino).
    Retorna (predições, hiperparâmetros escolhidos por dobra)."""
    return av.avaliar_aninhado(pipeline, grade, X, y, g, divisoes(y, g), CFG["avaliacao"], SEMENTE, n_jobs=n_jobs)


def avaliar_rede(nome, X, y, g, classes, sementes=SEMENTES_REDES):
    """Rede profunda da automação, 3 sementes e voto. Retorna (predição por voto, bacc por semente)."""
    from sklearn.metrics import balanced_accuracy_score
    from core import redes as rd
    divs = divisoes(y, g)
    ps = [rd.avaliar_rede(nome, X, y, g, classes, divs, semente=s, semente_divisao=SEMENTE)[0] for s in sementes]
    return av.voto(ps), [balanced_accuracy_score(y, p) for p in ps]


def resumo(y, pred, g, classes):
    """Métricas + IC 95% por reamostragem de doadores + acaso."""
    out = av.metricas(y, pred, classes)
    out["IC95% inf"], out["IC95% sup"] = av.bootstrap_grupos(y, pred, g, n=2000, semente=SEMENTE)
    out["acaso"] = 1 / len(classes)
    return out


def matriz(y, pred, classes):
    from sklearn.metrics import confusion_matrix
    return pd.DataFrame(confusion_matrix(y, pred, labels=classes, normalize="true") * 100, index=classes, columns=classes)


def plotar_matrizes(mats, titulo=None, ncol=3, tamanho=4.2):
    """mats: {rótulo: (DataFrame % por linha, acurácia balanceada)}. Desenha uma grade de matrizes."""
    import matplotlib.pyplot as plt
    n = len(mats)
    nl = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nl, min(ncol, n), figsize=(tamanho * min(ncol, n), tamanho * nl), squeeze=False)
    for ax, (rot, (M, ab)) in zip(axes.ravel(), mats.items()):
        k = len(M)
        ax.imshow(M.values, cmap="Blues", vmin=0, vmax=100)
        for i in range(k):
            for j in range(k):
                ax.text(j, i, f"{M.values[i, j]:.0f}%", ha="center", va="center", fontsize=11,
                        color="white" if M.values[i, j] > 55 else "black")
        ax.set_xticks(range(k), M.columns); ax.set_yticks(range(k), M.index)
        ax.set_xlabel("Previsto"); ax.set_ylabel("Verdadeiro")
        ax.set_title(f"{rot}\nacurácia balanceada {ab:.2f}", fontsize=10)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    if titulo:
        fig.suptitle(titulo, fontweight="bold")
    plt.tight_layout()
    return fig
