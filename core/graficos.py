"""Figuras do relatório (matplotlib). Cores fixas por entidade: classe e família de modelo."""
import re
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

SERIE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
FAMILIA = {"linear": SERIE[0], "não linear": SERIE[1], "rede profunda": SERIE[2]}
TINTA, TINTA2, GRADE = "#0b0b0b", "#52514e", "#dddcd6"
SEQ = LinearSegmentedColormap.from_list("seq", ["#fcfcfb", "#cde2fb", "#6da7ec", "#256abf", "#0d366b"])
DIV = LinearSegmentedColormap.from_list("div", ["#eb6834", "#f0efec", "#2a78d6"])

plt.rcParams.update({"font.size": 9, "axes.edgecolor": TINTA2, "axes.labelcolor": TINTA, "text.color": TINTA,
                     "xtick.color": TINTA2, "ytick.color": TINTA2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRADE, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "figure.facecolor": "white", "axes.facecolor": "white", "savefig.dpi": 200,
                     "savefig.bbox": "tight", "legend.frameon": False, "axes.titlesize": 10, "axes.titleweight": "bold"})
EIXO_X = "Deslocamento Raman (cm$^{-1}$)"


def nome_arquivo(*partes):
    s = "_".join(str(p) for p in partes)
    s = s.replace("×", "x").replace("ã", "a").replace("á", "a").replace("é", "e").replace("í", "i").replace("ç", "c").replace("ú", "u").replace("ó", "o").replace("ê", "e")
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", s).strip("-") + ".png"


ESTILOS_LINHA = ["-", "--", "-.", ":"]


def cor_classe(classes):
    return {c: SERIE[i % len(SERIE)] for i, c in enumerate(classes)}


def _salvar(fig, caminho):
    fig.savefig(caminho)
    plt.close(fig)
    return caminho.name


def exemplo_preprocessamento(wn_bruto, x_bruto, base, wn, x_proc, titulo, caminho):
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.2))
    ax[0].plot(wn_bruto, x_bruto, color=TINTA2, lw=1.2, label="espectro lido")
    if base is not None:
        ax[0].plot(wn, base, color=SERIE[1], lw=1.6, label="linha de base estimada")
    ax[0].set(title="Antes", xlabel=EIXO_X, ylabel="Intensidade (u.a.)"); ax[0].legend()
    ax[1].plot(wn, x_proc, color=SERIE[0], lw=1.2)
    ax[1].axhline(0, color=TINTA2, lw=0.8)
    ax[1].set(title="Depois do pré-processamento", xlabel=EIXO_X, ylabel="Intensidade normalizada")
    fig.suptitle(titulo, fontsize=9, color=TINTA2)
    fig.tight_layout()
    return _salvar(fig, caminho)


def espectros_medios(X, wn, y, classes, caminho):
    cores = cor_classe(classes)
    fig, ax = plt.subplots(figsize=(9.5, 3.6))
    for i, c in enumerate(classes):
        m, s = X[y == c].mean(0), X[y == c].std(0)
        ax.fill_between(wn, m - s, m + s, color=cores[c], alpha=0.15, lw=0)
        ax.plot(wn, m, color=cores[c], lw=1.6, ls=ESTILOS_LINHA[i % len(ESTILOS_LINHA)], label=f"{c} (n = {(y == c).sum()})")   # estilos distintos: legível em P&B
    ax.set(xlabel=EIXO_X, ylabel="Intensidade normalizada", title="Espectro médio por grupo experimental (faixa = ± 1 desvio-padrão)")
    ax.legend(ncol=len(classes))
    return _salvar(fig, caminho)


def qualidade(qc, caminho):
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    inc = (qc["qc_status"] == "incluido").to_numpy()
    sinal = qc["QC3_atipico"].to_numpy() & inc
    ax.scatter(qc["corr_mediano"][inc & ~sinal], qc["snr"][inc & ~sinal], s=14, color=SERIE[0], alpha=0.6, lw=0, label=f"incluído ({(inc & ~sinal).sum()})")
    if sinal.any():
        ax.scatter(qc["corr_mediano"][sinal], qc["snr"][sinal], s=34, marker="s", color=SERIE[3], edgecolor="white", lw=0.8, label=f"incluído, sinalizado ({sinal.sum()})")
    if (~inc).any():
        ax.scatter(qc["corr_mediano"][~inc], qc["snr"][~inc], s=40, marker="X", color=SERIE[7], edgecolor="white", lw=0.8, label=f"excluído ({(~inc).sum()})")
    ax.set(yscale="log", xlabel="Correlação com o espectro mediano", ylabel="Relação sinal-ruído", title="Controle de qualidade (sem rótulos)")
    ax.legend(loc="lower left")
    return _salvar(fig, caminho)


def pca_e_variacao(T, var, y, grupos, classes, fontes, caminho):
    cores = cor_classe(classes)
    marcas = ["o", "s", "^", "D", "v", "P", "X", "*", "<", ">", "h", "p"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [1.5, 1]})
    gs = [None] if grupos is None else list(np.unique(grupos))
    for c in classes:
        for k, g in enumerate(gs):
            m = (y == c) if g is None else (y == c) & (grupos == g)
            ax[0].scatter(T[m, 0], T[m, 1], s=16, color=cores[c], marker=marcas[k % len(marcas)], alpha=0.7, edgecolor="white", lw=0.3)
    for c in classes:
        ax[0].scatter([], [], color=cores[c], s=22, label=c)
    if grupos is not None and len(gs) <= len(marcas):
        for k, g in enumerate(gs):
            ax[0].scatter([], [], color=TINTA2, marker=marcas[k], s=22, label=str(g))
    ax[0].legend(ncol=2, fontsize=7.5)
    ax[0].set(xlabel=f"CP1 ({100 * var[0]:.1f}%)", ylabel=f"CP2 ({100 * var[1]:.1f}%)", title="Escores da PCA (exploratória, sem rótulos)")
    nomes, vals = ["grupo\nexperimental"], [fontes["classe_%"]]
    if "grupo_dentro_da_classe_%" in fontes:
        nomes.append("doador\n(dentro do grupo)"); vals.append(fontes["grupo_dentro_da_classe_%"])
    b = ax[1].bar(nomes, vals, color=[SERIE[0], TINTA2][:len(vals)], width=0.5)
    ax[1].bar_label(b, fmt="%.1f%%", padding=2)
    ax[1].set(ylabel=f"% da variância das {len(var)} primeiras CPs", title="O que explica a variação?", ylim=(0, max(vals) * 1.25 + 1))
    ax[1].grid(axis="x", visible=False)
    fig.tight_layout()
    return _salvar(fig, caminho)


def diferenca(D, nomes, wn, ref, outra, caminho):
    fig, ax = plt.subplots(figsize=(9.5, 3.4))
    for d, g in zip(D, nomes):
        ax.plot(wn, d, color=TINTA2, lw=0.7, alpha=0.45)
    ax.plot([], [], color=TINTA2, lw=0.7, alpha=0.6, label=f"cada doador ({len(nomes)})")
    ax.plot(wn, D.mean(0), color=SERIE[1], lw=1.8, label="média dos doadores")
    ax.axhline(0, color=TINTA, lw=0.8)
    ax.set(xlabel=EIXO_X, ylabel="Diferença de intensidade", title=f"Espectro-diferença dentro do doador: {outra} − {ref}")
    ax.legend(ncol=2)
    return _salvar(fig, caminho)


def desempenho(tab, titulo, caminho):
    """tab: DataFrame com tarefa, modelo, família, acurácia balanceada, IC95% inf/sup, acaso."""
    tarefas = list(dict.fromkeys(tab["tarefa"]))
    fig, axs = plt.subplots(1, len(tarefas), figsize=(4.2 * len(tarefas), 0.34 * tab["modelo"].nunique() + 1.6), sharey=True, squeeze=False)
    for ax, t in zip(axs[0], tarefas):
        d = tab[tab["tarefa"] == t].iloc[::-1]
        yv = np.arange(len(d))
        v = d["acurácia balanceada"].to_numpy()
        ax.barh(yv, v, color=[FAMILIA[f] for f in d["família"]], height=0.62)
        lo, hi = d["IC95% inf"].to_numpy(), d["IC95% sup"].to_numpy()
        ok = np.isfinite(lo)
        ax.errorbar(v[ok], yv[ok], xerr=[np.clip(v[ok] - lo[ok], 0, None), np.clip(hi[ok] - v[ok], 0, None)], fmt="none", ecolor=TINTA, elinewidth=1, capsize=2)
        for yi, vi, h in zip(yv, v, np.where(ok, hi, v)):
            ax.text(max(vi, h) + 0.015, yi, f"{vi:.2f}".replace(".", ","), va="center", fontsize=8)
        acaso = d["acaso"].iloc[0]
        ax.axvline(acaso, color=SERIE[7], lw=1, ls="--")
        ax.set(yticks=yv, yticklabels=d["modelo"], xlim=(0, 1.08), title=t, xlabel="Acurácia balanceada")
        ax.grid(axis="y", visible=False)
    presentes = list(dict.fromkeys(tab["família"]))
    marcas = [plt.Rectangle((0, 0), 1, 1, color=FAMILIA[f]) for f in presentes] + [plt.Line2D([0], [0], color=SERIE[7], lw=1, ls="--")]
    fig.legend(marcas, presentes + ["acaso"], loc="lower center", ncol=len(presentes) + 1, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle(titulo, fontsize=10, y=1.0)
    fig.tight_layout()
    return _salvar(fig, caminho)


def matrizes_confusao(cms, classes, titulo, caminho, ncol=3, bacc=None):
    """cms: {modelo: matriz de contagens}. Em cada casa: contagem e % da classe verdadeira.
    bacc: {modelo: acurácia balanceada}, opcional; quando dado, vai no título de cada matriz."""
    bacc = bacc or {}
    n = len(cms)
    ncol = min(ncol, n)
    nlin = int(np.ceil(n / ncol))
    lado = 1.05 * len(classes) + 1.3
    fig, axs = plt.subplots(nlin, ncol, figsize=(lado * ncol, lado * nlin), squeeze=False)
    for ax in axs.ravel()[n:]:
        ax.axis("off")
    for ax, (nome, cm) in zip(axs.ravel(), cms.items()):
        pct = 100 * cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(pct, cmap=SEQ, vmin=0, vmax=100)
        for i in range(len(classes)):
            for j in range(len(classes)):
                ax.text(j, i, f"{cm[i, j]}\n{pct[i, j]:.0f}%", ha="center", va="center", fontsize=8.5,
                        color="white" if pct[i, j] > 55 else TINTA)
        ax.set(xticks=range(len(classes)), yticks=range(len(classes)), xticklabels=classes, yticklabels=classes,
               title=f"{nome} (AB = {bacc[nome]:.2f})".replace(".", ",") if nome in bacc else nome)
        ax.set_xlabel("Classe prevista"); ax.set_ylabel("Classe verdadeira")
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.suptitle(titulo, fontsize=10)
    fig.tight_layout()
    return _salvar(fig, caminho)


def por_grupo(tab, acaso, titulo, caminho):
    """tab: DataFrame modelos × grupos com a acurácia balanceada em cada grupo de teste."""
    fig, ax = plt.subplots(figsize=(1.0 * tab.shape[1] + 2.6, 0.36 * tab.shape[0] + 1.3))
    im = ax.imshow(tab.to_numpy(float), cmap=DIV, norm=TwoSlopeNorm(vmin=0, vcenter=acaso, vmax=1), aspect="auto")
    for i in range(tab.shape[0]):
        for j in range(tab.shape[1]):
            v = tab.iat[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.2f}".replace(".", ","), ha="center", va="center", fontsize=8, color="white" if abs(v - acaso) > 0.33 else TINTA)
    ax.set(xticks=range(tab.shape[1]), xticklabels=tab.columns, yticks=range(tab.shape[0]), yticklabels=tab.index,
           xlabel="Doador deixado de fora (teste)", title=titulo)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label(f"Acurácia balanceada (acaso = {acaso:.2f})".replace(".", ","))
    cb.outline.set_visible(False)
    return _salvar(fig, caminho)


def vip(wn, v, titulo, caminho):
    fig, ax = plt.subplots(figsize=(9.5, 3.0))
    ax.plot(wn, v, color=SERIE[0], lw=1.3)
    ax.fill_between(wn, 1, v, where=v > 1, color=SERIE[0], alpha=0.2, lw=0)
    ax.axhline(1, color=TINTA2, lw=0.8, ls="--")
    ax.set(xlabel=EIXO_X, ylabel="VIP", title=titulo)
    return _salvar(fig, caminho)


def explic_oclusao(wc, perfis_por_modelo, doadores, wn, vip_vals, dif_mat, ref, outra,
                   bandas_interesse, titulo, caminho, perfis_comp=None, rotulo_modo="media", rotulo_comp=None):
    """Perfis de oclusão por modelo (linhas finas = doadores, grossa = média) + VIP e espectro-diferença."""
    n_mod = len(perfis_por_modelo)
    extras = int(vip_vals is not None) + int(dif_mat is not None)
    n_tot = n_mod + extras
    fig, axes = plt.subplots(n_tot, 1, figsize=(12.5, 2.2 * n_tot), sharex=True, squeeze=False)
    axes = axes.ravel()
    bandas_vis = [b for b in (bandas_interesse or []) if wn.min() <= b <= wn.max()]

    for idx_m, (ax, (nome, M)) in enumerate(zip(axes[:n_mod], perfis_por_modelo.items())):
        for k, d in enumerate(doadores):
            ax.plot(wc, M[k], lw=0.6, alpha=0.45, color=SERIE[k % len(SERIE)], label=str(d))
        ax.plot(wc, np.nanmean(M, axis=0), color=TINTA, lw=1.6, label=f"média ({rotulo_modo})")
        if perfis_comp and nome in perfis_comp:
            ax.plot(wc, np.nanmean(perfis_comp[nome], axis=0), color=SERIE[1], lw=1.1, ls="--",
                    label=f"média ({rotulo_comp})")
        ax.axhline(0, color=TINTA2, lw=0.6)
        ax.set_ylabel("queda da AUC")
        ax.set_title(nome, loc="left", fontweight="bold")
        if idx_m == 0:
            ax.legend(ncol=min(len(doadores) + 2, 8), fontsize=7, loc="upper left")

    pos = n_mod
    if vip_vals is not None:
        ax = axes[pos]
        ax.plot(wn, vip_vals, color=SERIE[2], lw=1.2)
        ax.axhline(1, color=TINTA2, ls=":", lw=0.8)
        ax.set_ylabel("VIP")
        ax.set_title("VIP do PLS-DA (descritivo)", loc="left", fontweight="bold")
        pos += 1
    if dif_mat is not None:
        ax = axes[pos]
        dif_mil = dif_mat * 1000.0
        for k in range(dif_mil.shape[0]):
            ax.plot(wn, dif_mil[k], lw=0.7, alpha=0.55, color=SERIE[k % len(SERIE)])
        ax.plot(wn, dif_mil.mean(0), color=SERIE[7], lw=1.6)
        ax.axhline(0, color=TINTA2, lw=0.6)
        ax.set_ylabel(f"{outra} − {ref} (‰)")
        ax.set_title(f"Diferença {outra} − {ref} por doador (vermelho = média)", loc="left", fontweight="bold")

    for ax in axes:
        for b in bandas_vis:
            ax.axvline(b, color=SERIE[6], ls="--", lw=0.9, alpha=0.8)
    if bandas_vis:
        ytop = axes[0].get_ylim()[1]
        for b in bandas_vis:
            axes[0].text(b, ytop, f" {int(round(b))}", color=SERIE[6], fontsize=7, va="top", ha="left")
    axes[-1].set_xlabel(EIXO_X)
    fig.suptitle(titulo, fontsize=10, y=1.0)
    fig.tight_layout()
    return _salvar(fig, caminho)


def explic_pca_lda(wn, W, CONTR, doadores, bandas_interesse, titulo, caminho):
    """Pesos normalizados w e contribuição (w × diferença das médias) do PCA-LDA por dobra."""
    fig, axes = plt.subplots(2, 1, figsize=(12.5, 5.4), sharex=True)
    bandas_vis = [b for b in (bandas_interesse or []) if wn.min() <= b <= wn.max()]
    for k, d in enumerate(doadores):
        cor = SERIE[k % len(SERIE)]
        axes[0].plot(wn, W[k], lw=0.8, color=cor, label=f"sem {d}")
        axes[1].plot(wn, CONTR[k] * 100.0, lw=0.8, color=cor)
    axes[0].set_ylabel("peso (normalizado)")
    axes[0].legend(ncol=min(len(doadores), 6), fontsize=7.5)
    axes[0].set_title("Vetor de pesos w do PCA-LDA em cada dobra", loc="left", fontweight="bold")
    axes[1].set_ylabel("contribuição (%)")
    axes[1].set_xlabel(EIXO_X)
    axes[1].set_title("Contribuição de cada canal para separar as médias (w × diferença das médias)",
                      loc="left", fontweight="bold")
    for ax in axes:
        ax.axhline(0, color=TINTA2, lw=0.6)
        for b in bandas_vis:
            ax.axvline(b, color=SERIE[6], ls="--", lw=0.9, alpha=0.8)
    fig.suptitle(titulo, fontsize=10, y=1.0)
    fig.tight_layout()
    return _salvar(fig, caminho)


def retreino_roar(df_roar, ref_bacc, acaso, titulo, caminho):
    """Curva ROAR por modelo: regiões apontadas removidas × faixa dos sorteios (mín.–média) e referências."""
    modelos = list(dict.fromkeys(df_roar["modelo"]))
    n_mod = len(modelos)
    fig, axes = plt.subplots(1, n_mod, figsize=(4.6 * n_mod, 3.8), sharey=True, squeeze=False)
    for j, nome in enumerate(modelos):
        ax = axes[0, j]
        d = df_roar[df_roar["modelo"] == nome].sort_values("fração removida")
        x = 100.0 * d["fração removida"].to_numpy(float)
        y_med = d["bacc (acaso, média)"].to_numpy(float)
        y_min = d["bacc (acaso, mín.)"].to_numpy(float)
        y_top = d["bacc (apontadas)"].to_numpy(float)
        ax.fill_between(x, y_min, y_med, color=TINTA2, alpha=0.22, label="acaso (mín.–média)")
        ax.plot(x, y_med, color=TINTA2, marker="o", lw=1.2)
        ax.plot(x, y_top, color=SERIE[7], marker="s", lw=1.8, label="regiões apontadas removidas")
        if nome in ref_bacc:
            ax.axhline(ref_bacc[nome], color=TINTA, ls="--", lw=1.0, label="todos os canais")
        ax.axhline(acaso, color=TINTA2, ls=":", lw=0.9, label="acaso")
        ax.set(title=nome, xlabel="% dos canais removidos")
        ax.grid(ls=":", alpha=0.45)
    axes[0, 0].set_ylabel("Acurácia balanceada (retreinado)")
    axes[0, 0].legend(fontsize=7.5)
    fig.suptitle(titulo, fontsize=10, y=1.02)
    fig.tight_layout()
    return _salvar(fig, caminho)


def comparacao_bases(tab, caminho):
    """Melhor modelo de cada família, por base e tarefa (cenário 'completo')."""
    chaves = list(dict.fromkeys(zip(tab["base"], tab["tarefa"])))
    fams = [f for f in FAMILIA if f in set(tab["família"])]
    acasos = {(b, t): float(tab[(tab["base"] == b) & (tab["tarefa"] == t)]["acaso"].iloc[0]) for b, t in chaves}
    fig, ax = plt.subplots(figsize=(max(6, 2.1 * len(chaves) + 1.5), 4.4))
    larg = 0.8 / len(fams)
    max_y = 0.0
    for k, f in enumerate(fams):
        xs, vs, nomes, yrefs = [], [], [], []
        for i, (b, t) in enumerate(chaves):
            d = tab[(tab["base"] == b) & (tab["tarefa"] == t) & (tab["família"] == f)]
            if len(d):
                r = d.loc[d["acurácia balanceada"].idxmax()]
                v = float(r["acurácia balanceada"])
                xs.append(i + (k - (len(fams) - 1) / 2) * larg); vs.append(v); nomes.append(r["modelo"])
                yrefs.append(max(v, acasos[(b, t)]))
        ax.bar(xs, vs, width=larg - 0.03, color=FAMILIA[f], label=f"melhor {f}")
        for x, v, n, yr in zip(xs, vs, nomes, yrefs):
            max_y = max(max_y, yr)
            ax.text(x, yr + 0.018, f"{v:.2f}".replace(".", ",") + f"\n{n}", ha="center", va="bottom", fontsize=6.5, clip_on=False)
    for i, (b, t) in enumerate(chaves):
        a = acasos[(b, t)]
        ax.plot([i - 0.45, i + 0.45], [a, a], color=SERIE[7], lw=1, ls="--")
    ax.plot([], [], color=SERIE[7], lw=1, ls="--", label="acaso")
    ax.set(xticks=range(len(chaves)), xticklabels=[textwrap.fill(str(b).replace("_", " "), 16) + f"\n{t}" for b, t in chaves],
           ylim=(0, max(1.18, max_y + 0.18)), ylabel="Acurácia balanceada",
           title="Melhor modelo de cada família, por base e tarefa")
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=len(fams) + 1, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    return _salvar(fig, caminho)


def cv_vs_externo(tab, titulo, caminho):
    """Validação externa: acurácia balanceada na CV do treino × nos dados externos, com IC 95%.
    tab: tarefa, modelo, AB CV, IC CV inf/sup, AB externa, IC externa inf/sup, acaso."""
    tarefas = list(dict.fromkeys(tab["tarefa"]))
    nm = tab.groupby("tarefa")["modelo"].nunique().max()
    fig, axs = plt.subplots(1, len(tarefas), figsize=(4.4 * len(tarefas), 0.5 * nm + 1.8), sharey=False, squeeze=False)
    for ax, t in zip(axs[0], tarefas):
        d = tab[tab["tarefa"] == t].iloc[::-1]
        yv = np.arange(len(d))
        for desl, col, rot, cor in ((0.18, "AB CV", "CV (treino)", "#9a9893"),
                                    (-0.18, "AB externa", "externa", SERIE[0])):
            v = d[col].to_numpy(float)
            lo, hi = d[col.replace("AB", "IC") + " inf"].to_numpy(float), d[col.replace("AB", "IC") + " sup"].to_numpy(float)
            ax.barh(yv + desl, v, height=0.34, color=cor, label=rot)
            ok = np.isfinite(lo) & np.isfinite(v)
            ax.errorbar(v[ok], yv[ok] + desl, xerr=[np.clip(v[ok] - lo[ok], 0, None), np.clip(hi[ok] - v[ok], 0, None)],
                        fmt="none", ecolor=TINTA, elinewidth=1, capsize=2)
            for yi, vi, h in zip(yv + desl, v, np.where(ok, hi, v)):
                if np.isfinite(vi):
                    ax.text(max(vi, h) + 0.015, yi, f"{vi:.2f}".replace(".", ","), va="center", fontsize=7.5)
        ax.axvline(d["acaso"].iloc[0], color=TINTA2, lw=1, ls="--")
        ax.set(yticks=yv, yticklabels=d["modelo"], xlim=(0, 1.12), title=t, xlabel="Acurácia balanceada")
        ax.grid(axis="y", visible=False)
    h, l = axs[0][0].get_legend_handles_labels()
    fig.legend(h[::-1], l[::-1], loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle(titulo, fontsize=10, y=1.0)
    fig.tight_layout()
    return _salvar(fig, caminho)


def proporcao_predicoes(tab, classes, titulo, caminho):
    """Dados sem rótulo: fração dos espectros atribuída a cada classe, por modelo. tab: modelos × classes (frações)."""
    fig, ax = plt.subplots(figsize=(7, 0.42 * len(tab) + 1.4))
    cores = cor_classe(classes)
    esq = np.zeros(len(tab))
    yv = np.arange(len(tab))[::-1]
    for c in classes:
        v = tab[c].to_numpy(float) if c in tab else np.zeros(len(tab))
        ax.barh(yv, v, left=esq, color=cores[c], label=c, height=0.62)
        for yi, e, vi in zip(yv, esq, v):
            if vi >= 0.08:
                ax.text(e + vi / 2, yi, f"{100 * vi:.0f}%", ha="center", va="center", fontsize=8, color="white")
        esq += v
    ax.set(yticks=yv, yticklabels=tab.index, xlim=(0, 1), xlabel="Fração dos espectros", title=titulo)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower center", ncol=len(classes), bbox_to_anchor=(0.5, -0.45 if len(tab) < 4 else -0.25), frameon=False)
    fig.tight_layout()
    return _salvar(fig, caminho)
