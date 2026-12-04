# Ferramenta auxiliar do autor para as figuras complementares do Capítulo 5 da monografia.
# NÃO é usada pelo programa principal (executar.py / core).
"""Escores do PCA-LDA, razão I1588/I1553, tempo por número de espectros e base nova. Reajusta apenas o PCA-LDA,
com os componentes já escolhidos pela validação interna, e confere as predições com as da automação.

Uso:  python ferramentas/figuras_complementares.py [pasta de saída da base] [pasta das figuras]
Requer saidas_complementares/ (tempo_espectros.py e a execução da base de células aquecidas)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import orthogonal_procrustes
from sklearn.pipeline import Pipeline

RAIZ = Path(__file__).resolve().parent.parent
COMPL = RAIZ / "saidas_complementares"
sys.path.insert(0, str(RAIZ))
import figuras_texto as ft  # noqa: E402
from core import modelos as md  # noqa: E402

gr, plt, BASE, CLASSES, CORES, DOADORES = ft.gr, ft.plt, ft.BASE, ft.CLASSES, ft.CORES, ft.DOADORES
HP = pd.read_csv(BASE / "hiperparametros_escolhidos.csv")
HP = HP[(HP["cenário"] == "completo") & (HP["modelo"] == "PCA-LDA")]
PRED = pd.read_csv(BASE / "predicoes.csv")
PRED = PRED[(PRED["cenário"] == "completo") & (PRED["modelo"] == "PCA-LDA")]


def modelo(k):
    return Pipeline([("pca", md.PCASegura(n_components=int(k))), ("clf", md.LDAPriorisIguais())])


def fora_da_amostra(X, y, g, cam, tarefa, classes, ref=None):
    """Escores de cada célula num PCA-LDA que não viu o doador dela (unidade: desvio-padrão dentro da classe, no treino)."""
    m = np.isin(y, classes)
    X, y, g, cam = X[m], y[m], g[m], cam[m]
    ks = HP[HP["tarefa"] == tarefa].set_index("dobra")["n_components"]
    T, P = np.empty((len(y), len(classes) - 1)), np.empty(len(y), object)
    for i, d in enumerate(sorted(set(g))):
        tr, te = g != d, g == d
        est = modelo(ks[i]).fit(X[tr], y[tr])
        P[te] = est.predict(X[te])
        Z, Zt = est.transform(X[tr]), est.transform(X[te])
        if len(classes) == 2:                                  # sentido: positivo = classe exposta; corte em 0
            s = np.sign(Z[y[tr] == classes[1]].mean() - Z[y[tr] == classes[0]].mean())
            T[te] = s * Zt
            assert ((T[te, 0] > 0) == (P[te] == classes[1])).all()
        else:                                                  # gira/espelha os eixos para casar as dobras
            C = np.array([Z[y[tr] == c].mean(0) for c in classes])
            R, _ = orthogonal_procrustes(C, ref)
            T[te] = Zt @ R
    salvo = PRED[PRED["tarefa"] == tarefa].set_index("caminho")["prevista"].loc[cam].to_numpy()
    print(tarefa, "| predições iguais às da automação:", f"{(P == salvo).sum()}/{len(P)}")
    return T, y, g, P


def espaco_discriminante(X, y, g, cam):
    k = int(HP[HP["tarefa"] == "3 classes"]["n_components"].mode()[0])
    est = modelo(k).fit(X, y)
    A = est.transform(X)
    C = np.array([A[y == c].mean(0) for c in CLASSES])
    B, _, _, P = fora_da_amostra(X, y, g, cam, "3 classes", CLASSES, C)
    ab = [np.mean([(p[y == c] == c).mean() for c in CLASSES]) for p in (est.predict(X), P)]
    print("k exploratório:", k, "| acurácia balanceada (ajuste, fora):", np.round(ab, 3))
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.9), sharex=True, sharey=True)
    ordem = np.random.default_rng(0).permutation(len(y))
    for ax, T, t in zip(axs, (A, B), ("(a) Exploratória", "(b) Validada")):
        ax.scatter(*T[ordem].T, c=[CORES[v] for v in y[ordem]], s=13, alpha=0.65, edgecolor="white", lw=0.3)
        for c, mk in zip(CLASSES, "osD"):
            ax.scatter(*T[y == c].mean(0), color=CORES[c], marker=mk, s=95, edgecolor=gr.TINTA, lw=1.3, zorder=5, label=f"{c} (média)")
        ax.set(title=t, xlabel="Eixo discriminante 1")
        ft.virgula(ax, "xy")
    axs[0].set_ylabel("Eixo discriminante 2")
    fig.tight_layout()
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncol=3, bbox_to_anchor=(0.53, 0.02))
    ft.salvar(fig, "texto_discriminante.png")


def escores_1d(X, y, g, cam):
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.9), sharex=True, gridspec_kw={"width_ratios": [1, 1.05], "hspace": 0.3, "wspace": 0.28})
    for (a, b), k, (l1, l2) in zip(axs, CLASSES[1:], ("ab", "cd")):
        T, yy, gg, _ = fora_da_amostra(X, y, g, cam, f"Controle × {k}", ["Controle", k])
        T = T[:, 0]
        faixas = np.arange(-7, 7.01, 0.5)
        print("fora do eixo:", (np.abs(T) > 7).sum())
        for c, ls in (("Controle", "-"), (k, "--")):
            v = T[yy == c]
            p = np.full(len(v), 100 / len(v))
            a.hist(v, faixas, weights=p, color=CORES[c], alpha=0.22)
            a.hist(v, faixas, weights=p, color=CORES[c], histtype="step", lw=1.4, ls=ls)
            a.plot([], [], color=CORES[c], ls=ls, lw=1.6, label=f"{c} (n = {len(v)})")
        a.set(title=f"({l1}) Controle × {k}: todas as células", ylabel="% das células do grupo")
        a.set_ylim(0, a.get_ylim()[1] * 1.28)
        a.legend(loc="upper left", fontsize=7, frameon=True, facecolor="white", edgecolor="none", framealpha=1, borderpad=0.2)
        rng = np.random.default_rng(0)
        for dia, n in DOADORES.items():
            for c, dy in (("Controle", -0.19), (k, 0.19)):
                v = T[(yy == c) & (gg == dia)]
                if len(v):
                    b.scatter(v, n + dy + rng.uniform(-0.11, 0.11, len(v)), s=6, color=CORES[c], alpha=0.45, lw=0)
                    b.plot([np.median(v)] * 2, [n + dy - 0.17, n + dy + 0.17], color=gr.TINTA, lw=2, solid_capstyle="butt")
        b.set(title=f"({l2}) Controle × {k}: por doador", ylabel="Doador de teste", yticks=range(1, 7), ylim=(6.6, 0.4), xlim=(-7, 7), xticks=[-6, -3, 0, 3, 6])
        for ax in (a, b):
            ax.axvline(0, color=gr.SERIE[7], lw=1, ls="--")
            ft.virgula(ax, "x")
    for ax in axs[1]:
        ax.set_xlabel("Escore discriminante")
    ft.salvar(fig, "texto_escores.png")


def razao(X, wn, y, g):
    def media(a, b):
        return X[:, (wn >= a) & (wn <= b)].mean(1)
    canal = lambda v: X[:, np.argmin(abs(wn - v))]                                          # noqa: E731
    defs = {"canal mais próximo": canal(1588) / canal(1553), "média de ±8 cm-1": media(1580, 1596) / media(1545, 1561),
            "máximo de ±8 cm-1": X[:, (wn >= 1580) & (wn <= 1596)].max(1) / X[:, (wn >= 1545) & (wn <= 1561)].max(1)}
    for nome, r in defs.items():
        t = pd.DataFrame({"r": r, "c": y, "d": [DOADORES[v] for v in g]})
        p = t.pivot_table(index="d", columns="c", values="r", aggfunc="median")
        print(f"\n{nome}: mediana por grupo", t.groupby("c")["r"].median().round(2).to_dict(), "\n", p.assign(d1=p.FM1 - p.Controle, d2=p.FM2 - p.Controle).round(2).to_string())
    R = defs["canal mais próximo"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=True, gridspec_kw={"width_ratios": [1, 2.1], "wspace": 0.06})
    doad = np.array([DOADORES[v] for v in g])

    def caixa(ax, v, x, c, larg):
        r = ax.boxplot(v, positions=[x], widths=larg, patch_artist=True, showfliers=False, manage_ticks=False,
                       medianprops={"color": gr.TINTA, "lw": 1.5}, whiskerprops={"color": gr.TINTA2, "lw": 0.8}, capprops={"lw": 0},
                       boxprops={"facecolor": CORES[c], "edgecolor": "white", "alpha": 0.85})
        return r["boxes"][0]
    h = []
    for i, c in enumerate(CLASSES):
        h.append(caixa(a, R[y == c], i, c, 0.6))
        for n in range(1, 7):
            v = R[(y == c) & (doad == n)]
            if len(v):
                x = n + (i - 1) * 0.26
                if len(v) >= 10:
                    caixa(b, v, x, c, 0.23)
                else:                                          # poucas células: mostra cada uma
                    b.scatter(np.full(len(v), x), v, s=12, color=CORES[c], zorder=3)
    a.set(title="(a) Por grupo", xticks=range(3), xticklabels=CLASSES, ylabel="$I_{1588}/I_{1553}$", xlim=(-0.6, 2.6))
    b.set(title="(b) Por doador", xticks=range(1, 7), xlabel="Doador")
    for ax in (a, b):
        ax.grid(axis="x", visible=False)
        ft.virgula(ax)
    b.legend(h, CLASSES, loc="upper center", ncol=3, fontsize=7.5)
    b.set_ylim(top=b.get_ylim()[1] * 1.08)
    ft.salvar(fig, "texto_razao.png")


def tempo():
    p = pd.read_csv(COMPL / "tempo_preparo.csv").groupby("n")["tempo_s"].median()
    t = pd.read_csv(COMPL / "tempo_modelos.csv")
    t["grupo"] = t["familia"].map({"linear": "lineares (3)", "não linear": "não lineares (3)", "rede profunda": "redes profundas (3)"})
    s = t.groupby(["grupo", "n"])["tempo_s"].sum().unstack(0) / 60
    print(p.round(2).to_dict(), "\n", s.round(2).to_string(), "\n", t.pivot(index="n", columns="modelo", values="tempo_s").round(1).to_string())
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw={"wspace": 0.28})
    a.plot(p.index, p, color=gr.TINTA2, marker="o", lw=1.8, ms=5)
    a.annotate(f"base deste trabalho\n({p[475]:.1f} s)".replace(".", ","), (475, p[475]), xytext=(9, 0), textcoords="offset points", fontsize=7.5, va="top")
    a.set(title="(a) Leitura, pré-processamento e QC", ylabel="Tempo (s)")
    for (nome, v), cor, mk in zip(s.items(), gr.SERIE, "os^"):
        b.plot(v.index, v, color=cor, marker=mk, lw=1.8, ms=5, label=nome)
    b.set(title="(b) Modelos, tarefa de três classes", ylabel="Tempo (min)")
    b.legend(loc="upper left", fontsize=7.5)
    for ax in (a, b):
        ax.set(xlabel="Número de espectros", xlim=(0, None), ylim=(0, None))
        ft.virgula(ax)
    ft.salvar(fig, "texto_tempo.png")


def base_nova():
    gr.desempenho(pd.read_csv(COMPL / "aquecidas/resultados.csv"), "", ft.DESTINO / "texto_base_nova.png")


if __name__ == "__main__":
    t = pd.read_csv(BASE / "espectros_processados.csv")
    can = list(t.columns[3:])
    X, wn, y, g = t[can].to_numpy(), np.array(can, float), t["classe"].to_numpy(), t["grupo"].to_numpy()
    espaco_discriminante(X, y, g, t["caminho"].to_numpy())
    escores_1d(X, y, g, t["caminho"].to_numpy())
    razao(X, wn, y, g)
    tempo()
    base_nova()
