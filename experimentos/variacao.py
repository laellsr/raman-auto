"""Fontes de variação de uma base (notebooks de dados 01–03).

Mesmas análises para as três bases, para que os números sejam comparáveis:
1. PCA(10): fração da variância explicada pelo GRUPO e pela SESSÃO dentro do grupo (Etapa 2);
2. a sessão é previsível a partir do espectro?
3. a diferença média FM − Controle se repete entre sessões? (permutação dentro das sessões);
4. classificação Controle × FM dentro de cada sessão (limite superior otimista);
5. transferência: treina numa sessão, testa em outra.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline

import estatistica as es

CORES = {"Controle": "black", "FM1": "tab:red", "FM2": "tab:blue"}
CLASSES = ["Controle", "FM1", "FM2"]


def _pca_lda(n, priors=None):
    return make_pipeline(PCA(n_components=n), LinearDiscriminantAnalysis(priors=priors))


def fontes_pca(X, y, sessao, n_comp=10):
    """η² do grupo e da sessão dentro do grupo em cada componente. Retorna (tabela, resumo, S, ev)."""
    n_comp = min(n_comp, X.shape[0] - 1, X.shape[1])
    pca = PCA(n_components=n_comp).fit(X)
    S, ev = pca.transform(X), pca.explained_variance_ratio_
    eta_g = es.variancia_por_fator(S, y)
    eta_s = es.variancia_por_fator(S, np.char.add(np.char.add(np.asarray(sessao, str), "|"), np.asarray(y, str))) - eta_g
    tab = pd.DataFrame({"componente": [f"PC{k + 1}" for k in range(n_comp)], "variância (%)": 100 * ev,
                        "η² grupo": eta_g, "η² sessão (dentro do grupo)": eta_s})
    resumo = {"variancia_10pc_%": 100 * ev.sum(),
              "grupo_%": 100 * (ev * eta_g).sum() / ev.sum(),
              "sessao_dentro_grupo_%": 100 * (ev * eta_s).sum() / ev.sum()}
    return tab, resumo, S, ev


def figura_fontes(tab, S, ev, y, sessao, titulo=""):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    pos = np.arange(len(tab))
    axes[0].bar(pos - 0.2, tab["η² grupo"], 0.4, label="grupo", color="tab:green")
    axes[0].bar(pos + 0.2, tab["η² sessão (dentro do grupo)"], 0.4, label="sessão dentro do grupo", color="tab:orange")
    axes[0].set_xticks(pos, tab["componente"]); axes[0].set_ylabel("η²"); axes[0].legend()
    axes[0].set_title("Fração de cada componente explicada")
    for g, cor in CORES.items():
        m = np.asarray(y) == g
        axes[1].scatter(S[m, 0], S[m, 1], s=10, color=cor, alpha=0.6, label=g)
    axes[1].set_title("PC1 × PC2 — cores = grupo"); axes[1].legend()
    for s in np.unique(sessao):
        m = np.asarray(sessao) == s
        axes[2].scatter(S[m, 0], S[m, 1], s=10, alpha=0.6, label=s)
    axes[2].set_title("PC1 × PC2 — cores = sessão"); axes[2].legend(fontsize=7)
    for ax in axes[1:]:
        ax.set_xlabel(f"PC1 ({100 * ev[0]:.1f}%)"); ax.set_ylabel(f"PC2 ({100 * ev[1]:.1f}%)")
    fig.suptitle(titulo)
    plt.tight_layout(); plt.show()


def sessao_previsivel(X, y, sessao, semente=0):
    """Dentro de cada grupo, PCA(10)-LDA tenta adivinhar a sessão (5-fold estratificado)."""
    linhas = []
    y, sessao = np.asarray(y), np.asarray(sessao)
    for g in CLASSES:
        m = y == g
        ss, cont = np.unique(sessao[m], return_counts=True)
        ok = np.isin(sessao, ss[cont >= 5]) & m
        n_s = len(np.unique(sessao[ok]))
        if n_s < 2:
            continue
        k = int(min(5, pd.Series(sessao[ok]).value_counts().min()))
        p = cross_val_predict(_pca_lda(min(10, ok.sum() - n_s - 1)), X[ok], sessao[ok],
                              cv=StratifiedKFold(k, shuffle=True, random_state=semente))
        linhas.append({"grupo": g, "sessões": n_s, "acurácia balanceada": balanced_accuracy_score(sessao[ok], p),
                       "acaso": 1 / n_s})
    return pd.DataFrame(linhas)


def repeticao_diferenca(X, y, sessao, n_perm=2000, semente=0):
    """Correlação média, entre sessões pareadas, dos espectros de diferença FM − Controle, com
    valor-p por permutação dos rótulos dentro de cada sessão."""
    y, sessao = np.asarray(y), np.asarray(sessao)
    rng = np.random.default_rng(semente)
    res, difs_obs = {}, {}

    def difs(fm, r, pares):
        out = {}
        for s in pares:
            m = (sessao == s) & np.isin(y, ["Controle", fm])
            out[s] = X[m][r[m] == fm].mean(0) - X[m][r[m] == "Controle"].mean(0)
        return out

    def corr_media(d):
        ks = list(d)
        return float(np.mean([np.corrcoef(d[a], d[b])[0, 1] for i, a in enumerate(ks) for b in ks[i + 1:]]))

    linhas = []
    for fm in ("FM1", "FM2"):
        pares = es.lotes_pareados(y, sessao, fm)
        if len(pares) < 2:
            continue
        difs_obs[fm] = difs(fm, y, pares)
        obs = corr_media(difs_obs[fm])
        nulas = np.empty(n_perm)
        for k in range(n_perm):
            r = y.copy()
            for s in pares:
                idx = np.where((sessao == s) & np.isin(y, ["Controle", fm]))[0]
                r[idx] = rng.permutation(r[idx])
            nulas[k] = corr_media(difs(fm, r, pares))
        p = (np.sum(nulas >= obs) + 1) / (n_perm + 1)
        res[fm] = dict(obs=obs, nulas=nulas, p=p)
        linhas.append({"comparação": f"{fm} − Controle", "sessões pareadas": ", ".join(pares),
                       "correlação média observada": obs, "nula: média": nulas.mean(),
                       "nula: percentil 95": np.percentile(nulas, 95), "p": p})
    return pd.DataFrame(linhas), res, difs_obs


def figura_repeticao(wn, difs_obs, res, y, sessao):
    fms = list(difs_obs)
    if not fms:
        return
    fig, axes = plt.subplots(len(fms), 2, figsize=(15, 4 * len(fms)), gridspec_kw={"width_ratios": [3, 1]},
                             squeeze=False)
    for i, fm in enumerate(fms):
        for s, d in difs_obs[fm].items():
            n = int(((np.asarray(sessao) == s) & (np.asarray(y) == fm)).sum())
            axes[i, 0].plot(wn, d, linewidth=1, label=f"{s} (n {fm} = {n})")
        axes[i, 0].axhline(0, color="black", linewidth=0.6)
        axes[i, 0].set_title(f"{fm} − Controle, por sessão"); axes[i, 0].legend(fontsize=8)
        axes[i, 0].grid(True, linestyle=":", alpha=0.6)
        axes[i, 1].hist(res[fm]["nulas"], bins=40, color="gray")
        axes[i, 1].axvline(res[fm]["obs"], color=CORES[fm], linewidth=2, label=f"observado (p={res[fm]['p']:.3f})")
        axes[i, 1].set_title("Correlação média entre sessões\n(permutação)"); axes[i, 1].legend(fontsize=8)
    axes[-1, 0].set_xlabel("Deslocamento Raman (cm$^{-1}$)")
    plt.tight_layout(); plt.show()


def dentro_e_entre_sessoes(X, y, sessao, semente=0, minimo_transf=5):
    """Controle × FM dentro de cada sessão (5-fold) e transferência entre sessões pareadas."""
    y, sessao = np.asarray(y), np.asarray(sessao)
    dentro, transf = [], []
    for fm in ("FM1", "FM2"):
        pares = es.lotes_pareados(y, sessao, fm)
        for s in pares:
            m = (sessao == s) & np.isin(y, ["Controle", fm])
            k = int(min(5, (y[m] == "Controle").sum(), (y[m] == fm).sum()))
            if k < 2:
                continue
            n_comp = int(max(1, min(10, m.sum() * (k - 1) // k - 2)))
            p = cross_val_predict(_pca_lda(n_comp, [0.5, 0.5]), X[m], y[m],
                                  cv=StratifiedKFold(k, shuffle=True, random_state=semente))
            dentro.append({"comparação": f"Controle × {fm}", "sessão": s, "n Controle": int((y[m] == "Controle").sum()),
                           "n FM": int((y[m] == fm).sum()), "acurácia balanceada": balanced_accuracy_score(y[m], p)})
        ok = [s for s in pares if ((sessao == s) & (y == fm)).sum() >= minimo_transf]
        for a in ok:
            mtr = (sessao == a) & np.isin(y, ["Controle", fm])
            clf = _pca_lda(int(min(10, mtr.sum() - 2)), [0.5, 0.5]).fit(X[mtr], y[mtr])
            for b in ok:
                if a == b:
                    continue
                mte = (sessao == b) & np.isin(y, ["Controle", fm])
                p = clf.predict(X[mte])
                transf.append({"comparação": f"Controle × {fm}", "treino": a, "teste": b,
                               "acurácia balanceada": balanced_accuracy_score(y[mte], p)})
    dentro, transf = pd.DataFrame(dentro), pd.DataFrame(transf)
    resumo = pd.DataFrame({
        "dentro da sessão": dentro.groupby("comparação")["acurácia balanceada"].mean() if len(dentro) else None,
        "entre sessões (transferência)": transf.groupby("comparação")["acurácia balanceada"].mean() if len(transf) else None,
    })
    return dentro, transf, resumo


def figura_medias(wn, X, y, sessao, titulo=""):
    """Média ± DP por grupo, diferenças em relação ao Controle e médias por sessão."""
    y, sessao = np.asarray(y), np.asarray(sessao)
    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
    for g, cor in CORES.items():
        m = y == g
        if not m.any():
            continue
        mu, sd = X[m].mean(0), X[m].std(0)
        axes[0].plot(wn, mu, color=cor, linewidth=1.3, label=f"{g} (n={m.sum()})")
        axes[0].fill_between(wn, mu - sd, mu + sd, color=cor, alpha=0.12)
    mc = X[y == "Controle"].mean(0)
    for g in ("FM1", "FM2"):
        if (y == g).any():
            axes[1].plot(wn, X[y == g].mean(0) - mc, color=CORES[g], label=f"{g} − Controle")
    for ax in axes:
        ax.axhline(0, color="black", linewidth=0.6); ax.legend(); ax.grid(True, linestyle=":", alpha=0.6)
    axes[0].set_title(f"{titulo} — média ± 1 DP por grupo"); axes[1].set_title("Média do grupo − média do Controle")
    axes[1].set_xlabel("Deslocamento Raman (cm$^{-1}$)")
    plt.tight_layout(); plt.show()

    grupos = [g for g in CLASSES if (y == g).any()]
    fig, axes = plt.subplots(len(grupos), 1, figsize=(13, 3.6 * len(grupos)), sharex=True, squeeze=False)
    for ax, g in zip(axes[:, 0], grupos):
        for s in np.unique(sessao[y == g]):
            m = (y == g) & (sessao == s)
            ax.plot(wn, X[m].mean(0), linewidth=1.1, label=f"{s} (n={m.sum()})")
        ax.axhline(0, color="black", linewidth=0.6)
        ax.set_title(f"{g} — média por sessão"); ax.legend(fontsize=8); ax.grid(True, linestyle=":", alpha=0.6)
    axes[-1, 0].set_xlabel("Deslocamento Raman (cm$^{-1}$)")
    plt.tight_layout(); plt.show()


def figura_piso(wn, versoes, titulo="O espectro toca o zero?"):
    """``versoes``: dict nome -> X. Mostra a média e a faixa 5–95% de cada versão com o zero marcado,
    e o detalhe de 1100–1550 cm^-1 (onde a sobrecorreção aparece)."""
    fig, axes = plt.subplots(1, 2, figsize=(17, 4.8), gridspec_kw={"width_ratios": [2, 1]})
    for nome, X in versoes.items():
        Xn = X / X.max(1, keepdims=True)
        mu = Xn.mean(0)
        for ax in axes:
            l, = ax.plot(wn, mu, linewidth=1.1, label=nome)
            ax.fill_between(wn, np.percentile(Xn, 5, 0), np.percentile(Xn, 95, 0), color=l.get_color(), alpha=0.12)
    for ax in axes:
        ax.axhline(0, color="red", linewidth=1, linestyle="--")
        ax.grid(True, linestyle=":", alpha=0.6); ax.set_xlabel("Deslocamento Raman (cm$^{-1}$)")
    axes[0].set_ylabel("intensidade / máximo"); axes[0].legend(); axes[0].set_title(titulo)
    axes[1].set_xlim(1100, 1550); axes[1].set_ylim(-0.08, 0.35); axes[1].set_title("Detalhe 1100–1550 cm$^{-1}$")
    plt.tight_layout(); plt.show()


def resumo_piso(diag, rotulo):
    """Linha-resumo do diagnóstico (``raman_prep.diagnosticar_linha_base``)."""
    jan = [c for c in diag if c.startswith("piso_") and c.count("_") == 2]
    pior = min(jan, key=lambda c: diag[c].median())
    return {"versão": rotulo, "n": len(diag),
            "mínimo/máximo (mediana)": diag["min_rel"].median(),
            "mínimo/máximo (pior)": diag["min_rel"].min(),
            "espectros com mínimo < −2%": int((diag["min_rel"] < -0.02).sum()),
            "pior janela (mediana)": f"{pior[5:].replace('_', '–')}: {diag[pior].median():+.4f}"}
