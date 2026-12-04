# Ferramenta auxiliar do autor para as figuras compostas do Capítulo 5 da monografia.
# NÃO é usada pelo programa principal (executar.py / core) e não treina nenhum modelo.
"""Monta as figuras compostas do texto a partir dos arquivos gravados pela automação.

Uso:  python ferramentas/figuras_texto.py [pasta de saída da base] [pasta das figuras]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from sklearn.decomposition import PCA

AQUI = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(AQUI))
from core import avaliacao as av  # noqa: E402
from core import graficos as gr  # noqa: E402

plt = gr.plt
BASE = Path(sys.argv[1]) if len(sys.argv) > 1 else AQUI / "saidas" / "brutos"
DESTINO = Path(sys.argv[2]) if len(sys.argv) > 2 else AQUI.parent / "monografia_v2" / "Figuras"
CLASSES = ["Controle", "FM1", "FM2"]
CORES = gr.cor_classe(CLASSES)
# Regiões da Tabela tab:regioes e bandas de interesse (posição de referência na literatura)
REGIOES = [(600, 1200, "I"), (1200, 1300, "II"), (1300, 1400, "III"), (1500, 1650, "IV")]
BANDAS = [752, 1003, 1172, 1375, 1553, 1588, 1640]
DOADORES = {"dia01": 1, "dia04": 2, "dia09": 3, "dia11": 4, "dia16": 5, "dia18": 6}
CORES_DOADOR = ["#0b0b0b", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
MARCAS = ["o", "s", "^", "D", "v", "P"]
MIL = 1e3
plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9, "axes.titlelocation": "left", "legend.fontsize": 8})


def virgula(ax, eixos="y"):
    f = plt.FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",").replace("-", "−"))
    for e in eixos:
        getattr(ax, e + "axis").set_major_formatter(f)


def bandas(ax, so=None, rotulo=False, giro=90):
    for b in BANDAS:
        if so and not so[0] <= b <= so[1]:
            continue
        ax.axvline(b, color=gr.TINTA2, lw=0.6, ls=":", zorder=0.5)
        if rotulo:
            ax.annotate(str(b), (b, 1), xycoords=("data", "axes fraction"), xytext=(0, -1), textcoords="offset points",
                        rotation=giro, ha="right" if giro else "center", va="top", fontsize=7, color=gr.TINTA2)


def salvar(fig, nome):
    print(gr._salvar(fig, DESTINO / nome))


def espectros(X, wn, y, g):
    fig = plt.figure(figsize=(7.2, 8.9))
    gs = fig.add_gridspec(4, 2, height_ratios=[1.25, 1.15, 1.15, 1], hspace=0.52, wspace=0.08)
    a, b, c = (fig.add_subplot(gs[i, :]) for i in range(3))
    d = [fig.add_subplot(gs[3, 0])]
    d.append(fig.add_subplot(gs[3, 1], sharey=d[0]))
    passo = 2.0
    for i, k in enumerate(CLASSES):
        m, s = MIL * X[y == k].mean(0), MIL * X[y == k].std(0)
        rot = f"{k} (n = {(y == k).sum()})"
        for ax in (a, c):
            ax.fill_between(wn, m - s, m + s, color=CORES[k], alpha=0.28, lw=0)
            ax.plot(wn, m + s, color=CORES[k], lw=0.4, alpha=0.8)
            ax.plot(wn, m - s, color=CORES[k], lw=0.4, alpha=0.8)
            ax.plot(wn, m, color=CORES[k], lw=1.2, ls=gr.ESTILOS_LINHA[i], label=rot)
        z = passo * (len(CLASSES) - 1 - i)
        b.fill_between(wn, m - s + z, m + s + z, color=CORES[k], alpha=0.35, lw=0)
        b.plot(wn, m + z, color=CORES[k], lw=1.2)
        b.text(310, z + 0.45, k + f"  (+{z:g})", color=CORES[k], fontsize=8, fontweight="bold")
    a.set_ylim(-0.3, 10.8)
    a.set_yticks([0, 2, 4, 6])
    for x0, x1, nome in REGIOES:
        a.fill_between([x0 + 3, x1 - 3], 9.9, 10.8, color=gr.GRADE, lw=0)
        a.text((x0 + x1) / 2, 10.3, nome, ha="center", va="center", fontsize=7, fontweight="bold")
    for v in BANDAS:
        a.plot([v, v], [-0.3, 7.6], color=gr.TINTA2, lw=0.6, ls=":", zorder=0.5)
        a.text(v + {1553: -10, 1640: 8}.get(v, 0), 7.8, str(v), rotation=90, ha="center", va="bottom", fontsize=6.5, color=gr.TINTA2)
    a.legend(loc="upper left", bbox_to_anchor=(0, 0.92))
    a.set(title="(a) Espectros médios sobrepostos; faixa = ± 1 desvio-padrão entre células", ylabel="Intensidade (×10$^{-3}$)")
    bandas(b)
    b.set_yticks(range(0, 12, 2))
    b.set(title="(b) Os mesmos espectros, deslocados na vertical", ylabel="Intensidade (×10$^{-3}$)\n+ deslocamento")
    c.set_yticks([0, 2, 4, 6])
    m = (wn >= 1300) & (wn <= 1700)
    c.set(xlim=(1300, 1700), ylim=(-0.2, MIL * max((X[y == k].mean(0) + X[y == k].std(0))[m].max() for k in CLASSES) * 1.22),
          title="(c) Ampliação de 1300–1700 cm$^{-1}$, com a mesma escala para os três grupos", ylabel="Intensidade (×10$^{-3}$)")
    bandas(c, (1300, 1700), True)
    for ax, k, letra in zip(d, CLASSES[1:], "de"):
        D, nomes = av.diferenca_pareada(X, y, g, "Controle", k)
        for v in D:
            ax.plot(wn, MIL * v, color=gr.TINTA2, lw=0.5, alpha=0.55)
        ax.plot([], [], color=gr.TINTA2, lw=0.6, label=f"cada doador ({len(nomes)})")
        ax.plot(wn, MIL * D.mean(0), color=CORES[k], lw=1.5, label="média")
        ax.axhline(0, color=gr.TINTA, lw=0.7)
        bandas(ax)
        ax.set(title=f"({letra}) Diferença {k} − Controle", xlabel=gr.EIXO_X)
        ax.legend(loc="lower left", fontsize=7)
        ax.set_xticks([400, 800, 1200, 1600])
        virgula(ax)
    d[0].set_ylabel("Diferença (×10$^{-3}$)")
    d[1].tick_params(labelleft=False)
    for ax in (a, b):
        ax.set_xlim(290, 1810)
        virgula(ax)
    virgula(c)
    salvar(fig, "texto_espectros_medios.png")


def pca(X, wn, y, g):
    fontes, T, var = av.fontes_de_variacao(X, y, g)
    L = PCA(len(var)).fit(X).components_
    fig = plt.figure(figsize=(7.2, 6.3))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.25, 1], hspace=0.36)
    cima, baixo = gs[0].subgridspec(1, 2, wspace=0.08), gs[1].subgridspec(1, 2, width_ratios=[3.3, 1], wspace=0.3)
    a = fig.add_subplot(cima[0]); b = fig.add_subplot(cima[1], sharey=a)
    ordem = np.random.default_rng(0).permutation(len(X))        # ordem aleatória: nenhum grupo cobre os outros
    doad = np.array([DOADORES[v] for v in g])
    a.scatter(MIL * T[ordem, 0], MIL * T[ordem, 1], c=[CORES[v] for v in y[ordem]], s=13, alpha=0.75, edgecolor="white", lw=0.3)
    for i, k in enumerate(CLASSES):
        a.scatter([], [], color=CORES[k], s=18, label=k)
    for j in range(1, 7):
        m = doad == j
        b.scatter(MIL * T[m, 0], MIL * T[m, 1], color=CORES_DOADOR[j - 1], marker=MARCAS[j - 1], s=14, alpha=0.75, edgecolor="white", lw=0.3, label=f"doador {j}")
    a.set(title="(a) Escores por grupo experimental", ylabel=f"CP2 ({100 * var[1]:.0f}%), ×10$^{{-3}}$", ylim=(-5.2, 6.4))
    b.set(title="(b) Escores por doador")
    for ax, n in ((a, 3), (b, 3)):
        ax.set_xlabel(f"CP1 ({100 * var[0]:.0f}%), ×10$^{{-3}}$")
        ax.legend(ncol=n, loc="upper center", fontsize=7, handletextpad=0.1, columnspacing=0.8)
        virgula(ax, "xy")
    b.tick_params(labelleft=False)
    c = fig.add_subplot(baixo[0])
    for i, (cor, ls) in enumerate([(gr.SERIE[6], "-"), (gr.SERIE[3], "--")]):
        c.plot(wn, L[i], color=cor, ls=ls, lw=1.2, label=f"CP{i + 1}")
    c.axhline(0, color=gr.TINTA, lw=0.7)
    for v in BANDAS:
        c.axvline(v, color=gr.TINTA2, lw=0.6, ls=":", zorder=0.5)
        c.text(v + {1553: -14, 1640: 8}.get(v, 0), 0.39, str(v), rotation=90, ha="center", va="bottom", fontsize=6.5, color=gr.TINTA2)
    c.set(title="(c) Pesos (loadings) de cada canal", xlabel=gr.EIXO_X, ylabel="Peso", ylim=(-0.3, 0.5), yticks=[-0.2, 0, 0.2])
    c.legend(loc="lower left", ncol=2)
    virgula(c)
    e = fig.add_subplot(baixo[1])
    v = [fontes["classe_%"], fontes["grupo_dentro_da_classe_%"]]
    r = e.bar(["grupo", "doador"], v, color=[gr.SERIE[0], gr.TINTA2], width=0.55)
    e.bar_label(r, [f"{x:.0f}%" for x in v], padding=2, fontsize=8)
    e.set(title="(d) Variância", ylabel="% das dez primeiras CPs", ylim=(0, 42))
    e.grid(axis="x", visible=False)
    salvar(fig, "texto_pca.png")
    m = (wn >= 1530) & (wn <= 1660)
    print("fração do peso ao quadrado em 1530–1660:", [(L[i, m] ** 2).sum().round(2) for i in range(2)], fontes)


def por_doador(X, wn, y, g):
    fig = plt.figure(figsize=(7.2, 5.6))
    gs = fig.add_gridspec(2, 3, hspace=0.27, wspace=0.08)
    ref = None
    for i, (dia, n) in enumerate(DOADORES.items()):
        sub = gs[i // 3, i % 3].subgridspec(2, 1, height_ratios=[1.3, 1], hspace=0.1)
        a = fig.add_subplot(sub[0], sharey=ref and ref[0]); b = fig.add_subplot(sub[1], sharey=ref and ref[1], sharex=a)
        ref = ref or (a, b)
        M = {}
        for k, ls in (("Controle", "-"), ("FM1", "--")):
            m = (y == k) & (g == dia)
            M[k] = MIL * X[m].mean(0)
            a.plot(wn, M[k], color=CORES[k], lw=1.1, ls=ls, label=k)
        dif = M["FM1"] - M["Controle"]
        b.fill_between(wn, 0, dif, color=gr.SERIE[7] if n == 1 else gr.TINTA2, alpha=0.25, lw=0)
        b.plot(wn, dif, color=gr.SERIE[7] if n == 1 else gr.TINTA2, lw=0.9)
        b.axhline(0, color=gr.TINTA, lw=0.7)
        for v in (1375, 1553, 1588, 1640):
            for ax in (a, b):
                ax.axvline(v, color=gr.TINTA2, lw=0.5, ls=":", zorder=0.5)
        a.set(title=f"Doador {n}", xlim=(1200, 1700)); a.tick_params(labelbottom=False)
        if i == 0:
            a.legend(loc="upper left", fontsize=7)
        if i % 3 == 0:
            a.set_ylabel("Intensidade (×10$^{-3}$)"); b.set_ylabel("Diferença")
        else:
            a.tick_params(labelleft=False); b.tick_params(labelleft=False)
        if i >= 3:
            b.set_xlabel(gr.EIXO_X)
        b.set_xticks([1300, 1400, 1500, 1600])
        virgula(a); virgula(b)
    salvar(fig, "texto_por_doador.png")


def deslocamento(a, b, wn, faixa=(400, 1750)):
    """Deslocamento s (cm-1) que melhor ajusta b(wn) = k·a(wn − s) + c, por mínimos quadrados."""
    m, f = (wn >= faixa[0]) & (wn <= faixa[1]), CubicSpline(wn, a)
    grade, erro = np.linspace(-8, 8, 161), []
    for s in grade:
        A = np.c_[f(wn[m] - s), np.ones(m.sum())]
        erro.append(((A @ np.linalg.lstsq(A, b[m], rcond=None)[0] - b[m]) ** 2).sum())
    return grade[int(np.argmin(erro))]


def tabela_deslocamento(X, wn, y, g):
    """FM − Controle dentro de cada doador, no espectro todo e em faixas separadas (todas as bandas andam juntas?)."""
    faixas = {"todo": (400, 1750), "650–850": (650, 850), "1080–1260": (1080, 1260), "1290–1410": (1290, 1410), "1500–1660": (1500, 1660)}
    L = []
    for k in CLASSES[1:]:
        for dia, n in DOADORES.items():
            A, B = X[(g == dia) & (y == "Controle")], X[(g == dia) & (y == k)]
            if len(B):
                L.append({"classe": k, "doador": n, **{f: round(float(deslocamento(A.mean(0), B.mean(0), wn, v)), 1) for f, v in faixas.items()}})
    print(pd.DataFrame(L).to_string(index=False))


def desempenho():
    r = pd.read_csv(BASE / "resultados.csv")
    r = r[r["cenário"] == "completo"]
    tarefas = list(dict.fromkeys(r["tarefa"]))
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 3.5), sharey=True)
    for ax, t in zip(axs, tarefas):
        d = r[r["tarefa"] == t].iloc[::-1]
        for i, (_, l) in enumerate(d.iterrows()):
            cor = gr.FAMILIA[l["família"]]
            ax.plot([l["IC95% inf"], l["IC95% sup"]], [i, i], color=cor, lw=2, alpha=0.45, solid_capstyle="butt")
            ax.scatter(l["acurácia balanceada"], i, color=cor, s=26, zorder=3)
            ax.text(1.09, i, f"{l['acurácia balanceada']:.2f}".replace(".", ","), va="center", ha="right", fontsize=7.5)
        ax.axvline(d["acaso"].iloc[0], color=gr.SERIE[7], lw=1, ls="--")
        ax.set(yticks=range(len(d)), yticklabels=d["modelo"], xlim=(0.2, 1.1), xticks=[0.2, 0.4, 0.6, 0.8], title=t, xlabel="Acurácia balanceada")
        ax.grid(axis="y", visible=False)
        virgula(ax, "x")
    L = plt.Line2D
    nomes = {"linear": "lineares", "não linear": "não lineares", "rede profunda": "redes profundas"}
    marcas = [L([0], [0], color=c, marker="o", lw=2) for c in gr.FAMILIA.values()] + [L([0], [0], color=gr.SERIE[7], lw=1, ls="--")]
    fig.tight_layout()
    fig.legend(marcas, list(nomes.values()) + ["acaso"], loc="upper center", ncol=4, bbox_to_anchor=(0.55, 0.02))
    salvar(fig, "texto_desempenho.png")


if __name__ == "__main__":
    t = pd.read_csv(BASE / "espectros_processados.csv")
    canais = list(t.columns[3:])
    X, wn, y, g = t[canais].to_numpy(), np.array(canais, float), t["classe"].to_numpy(), t["grupo"].to_numpy()
    espectros(X, wn, y, g)
    pca(X, wn, y, g)
    por_doador(X, wn, y, g)
    tabela_deslocamento(X, wn, y, g)
    desempenho()
