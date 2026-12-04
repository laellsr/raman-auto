"""Testes estatísticos que respeitam a estrutura de lotes (notebooks 05 e 06).

Princípio: a unidade independente é a PREPARAÇÃO (lote × grupo), não o espectro. Espectros da mesma
preparação são réplicas técnicas/celulares e não podem ser tratados como observações independentes.
"""
from itertools import product

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA


# ------------------------------------------------------------------ desfechos espectrais
def intensidade_banda(X, wn, centro, meia_largura=5.0):
    """Máximo da intensidade em [centro ± meia_largura] cm^-1."""
    m = np.abs(wn - centro) <= meia_largura
    return X[:, m].max(axis=1)


# --------------------------------------------------------------- nível de preparação
def lotes_pareados(grupos, lotes, fm, minimo=2, ref="Controle"):
    """Lotes (sessões) com pelo menos `minimo` espectros de `ref` E de `fm` — os pares usados nos testes."""
    grupos, lotes = np.asarray(grupos), np.asarray(lotes)
    return sorted(l for l in np.unique(lotes)
                  if ((lotes == l) & (grupos == ref)).sum() >= minimo and ((lotes == l) & (grupos == fm)).sum() >= minimo)



def medias_por_preparacao(df, desfecho, grupos=("Controle", "FM1")):
    """Média do desfecho por (lote, grupo) nos lotes que têm todos os `grupos`. Retorna tabela larga."""
    sub = df[df["grupo"].isin(grupos)]
    t = sub.groupby(["lote", "grupo"])[desfecho].mean().unstack()
    return t.dropna(subset=list(grupos))


def teste_pareado_lotes(t, fm, ref="Controle"):
    """Diferenças FM − Controle por lote pareado: média, IC 95% (t, df = n−1),
    teste t pareado e teste exato de inversão de sinais (permutação exata)."""
    d = (t[fm] - t[ref]).to_numpy()
    n = len(d)
    media = d.mean()
    if n > 1:
        ep = d.std(ddof=1) / np.sqrt(n)
        tcrit = stats.t.ppf(0.975, n - 1)
        ic = (media - tcrit * ep, media + tcrit * ep)
        p_t = stats.ttest_1samp(d, 0).pvalue
    else:
        ic, p_t = (np.nan, np.nan), np.nan
    sinais = np.array(list(product([-1, 1], repeat=n)))
    nulas = np.abs((sinais * d).mean(axis=1))
    p_exato = float(np.mean(nulas >= abs(media) - 1e-12))
    return {"n_lotes": n, "diferenças por lote": np.round(d, 4).tolist(), "média": media,
            "IC95% inf": ic[0], "IC95% sup": ic[1], "p (t pareado)": p_t,
            "p (sinais, exato)": p_exato, "mesmo sinal em todos": bool(np.all(d > 0) or np.all(d < 0))}


def menor_p_possivel(n_pares):
    """Menor valor-p bilateral atingível pelo teste exato de inversão de sinais com n pares."""
    return min(1.0, 2 / 2 ** n_pares)


# ------------------------------------------------------------------- efeitos mistos
def modelo_misto(df, desfecho, fm, ref="Controle"):
    """desfecho ~ grupo, com intercepto aleatório por lote e componente de variância por
    preparação (lote × grupo). O erro-padrão do efeito do grupo passa a refletir a variação
    entre preparações, e não só entre espectros."""
    import statsmodels.formula.api as smf
    sub = df[df["grupo"].isin([ref, fm])].copy()
    sub["FM"] = (sub["grupo"] == fm).astype(float)
    sub["prep"] = sub["lote"] + "|" + sub["grupo"]
    sub["y"] = sub[desfecho]
    mod = smf.mixedlm("y ~ FM", sub, groups=sub["lote"], re_formula="1",
                      vc_formula={"prep": "0 + C(prep)"})
    try:
        r = mod.fit(reml=True, method=["lbfgs", "powell"])
        ic = r.conf_int().loc["FM"]
        return {"efeito (FM − Controle)": r.params["FM"], "EP": r.bse["FM"],
                "IC95% inf": ic[0], "IC95% sup": ic[1], "p (Wald)": r.pvalues["FM"],
                "convergiu": bool(r.converged)}
    except Exception as e:  # pragma: no cover
        return {"efeito (FM − Controle)": np.nan, "EP": np.nan, "IC95% inf": np.nan,
                "IC95% sup": np.nan, "p (Wald)": np.nan, "convergiu": False, "erro": str(e)}


def modelo_ingenuo(df, desfecho, fm, ref="Controle"):
    """Teste t de Welch tratando espectros como independentes — SÓ para mostrar o contraste."""
    a = df.loc[df["grupo"] == fm, desfecho]
    b = df.loc[df["grupo"] == ref, desfecho]
    return {"efeito": a.mean() - b.mean(), "p (Welch, espectros independentes)": stats.ttest_ind(a, b, equal_var=False).pvalue}


def hedges_g(a, b):
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * np.var(a, ddof=1) + (nb - 1) * np.var(b, ddof=1)) / (na + nb - 2))
    j = 1 - 3 / (4 * (na + nb) - 9)
    return j * (np.mean(a) - np.mean(b)) / sp


# ------------------------------------------------------------------------ PERMANOVA
def _pseudo_f(D2, rotulos):
    """Pseudo-F de Anderson (2001) a partir da matriz de distâncias ao quadrado."""
    n = len(rotulos)
    grupos = np.unique(rotulos)
    sst = D2[np.triu_indices(n, 1)].sum() / n
    ssw = 0.0
    for g in grupos:
        idx = np.where(rotulos == g)[0]
        sub = D2[np.ix_(idx, idx)]
        ssw += sub[np.triu_indices(len(idx), 1)].sum() / len(idx)
    ssa = sst - ssw
    a = len(grupos)
    return (ssa / (a - 1)) / (ssw / (n - a)), ssa / sst


def permanova_estratificada(X, rotulos, estratos, n_perm=999, semente=0):
    """PERMANOVA (distância euclidiana) com rótulos permutados SÓ dentro de cada estrato (lote).
    Testa diferença entre grupos dentro dos lotes; não separa grupo de preparação."""
    rng = np.random.default_rng(semente)
    G = X @ X.T
    sq = np.diag(G)
    D2 = sq[:, None] + sq[None, :] - 2 * G
    f_obs, r2 = _pseudo_f(D2, rotulos)
    cont = 0
    idx_estrato = [np.where(estratos == e)[0] for e in np.unique(estratos)]
    for _ in range(n_perm):
        r = rotulos.copy()
        for idx in idx_estrato:
            r[idx] = rng.permutation(r[idx])
        cont += _pseudo_f(D2, r)[0] >= f_obs
    return {"pseudo-F": f_obs, "R²": r2, "p (permutação dentro do lote)": (cont + 1) / (n_perm + 1)}


def permanova_preparacoes(M, rotulos, estratos):
    """PERMANOVA sobre os espectros MÉDIOS de cada preparação, com todas as trocas de rótulo
    dentro dos lotes enumeradas (teste exato). Com 3 lotes pareados, há 2^3 = 8 arranjos."""
    G = M @ M.T
    sq = np.diag(G)
    D2 = sq[:, None] + sq[None, :] - 2 * G
    f_obs, r2 = _pseudo_f(D2, rotulos)
    lotes_u = np.unique(estratos)
    fs = []
    for trocas in product([False, True], repeat=len(lotes_u)):
        r = rotulos.copy()
        for troca, l in zip(trocas, lotes_u):
            if troca:
                idx = np.where(estratos == l)[0]
                r[idx] = r[idx][::-1]
        fs.append(_pseudo_f(D2, r)[0])
    fs = np.array(fs)
    return {"pseudo-F": f_obs, "R²": r2, "p (exato, preparações)": float(np.mean(fs >= f_obs - 1e-12)),
            "n arranjos": len(fs)}


# ------------------------------------------------------- separação no PCA (Etapa 2)
def separacao_pca(X, rotulos, a, b, n_comp=2):
    """Distância entre os centróides de a e b nas primeiras componentes do PCA (ajustado nos
    dados fornecidos), dividida pelo desvio-padrão combinado dentro dos grupos."""
    S = PCA(n_components=n_comp).fit_transform(X - X.mean(0))
    A, B = S[rotulos == a], S[rotulos == b]
    dist = np.linalg.norm(A.mean(0) - B.mean(0))
    dp = np.sqrt((((A - A.mean(0)) ** 2).sum() + ((B - B.mean(0)) ** 2).sum()) / (len(A) + len(B) - 2))
    return dist / dp


def teste_selecao(X, grupo, usado, a, b, n_sorteios=2000, semente=0):
    """O subconjunto `usado` separa a de b no PCA mais do que subconjuntos sorteados com os mesmos
    tamanhos, dentro do mesmo lote? Retorna separação observada, distribuição nula e valor-p unilateral."""
    rng = np.random.default_rng(semente)
    ia, ib = np.where(grupo == a)[0], np.where(grupo == b)[0]
    ua, ub = ia[usado[ia]], ib[usado[ib]]
    sel = np.r_[ua, ub]
    obs = separacao_pca(X[sel], grupo[sel], a, b)
    nulas = np.empty(n_sorteios)
    for k in range(n_sorteios):
        s = np.r_[rng.choice(ia, len(ua), replace=False), rng.choice(ib, len(ub), replace=False)]
        nulas[k] = separacao_pca(X[s], grupo[s], a, b)
    return obs, nulas, (np.sum(nulas >= obs) + 1) / (n_sorteios + 1)


def variancia_por_fator(scores, fator):
    """Fração da variância de cada componente explicada por um fator categórico (eta²)."""
    fator = np.asarray(fator)
    eta = []
    for k in range(scores.shape[1]):
        s = scores[:, k]
        sst = ((s - s.mean()) ** 2).sum()
        ssb = sum(len(s[fator == f]) * (s[fator == f].mean() - s.mean()) ** 2 for f in np.unique(fator))
        eta.append(ssb / sst)
    return np.array(eta)
