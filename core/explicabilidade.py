"""Explicabilidade pós-treino fora da amostra (oclusão por janela, fidelidade, pesos do PCA-LDA e retreino ROAR/KAR).

Todas as funções são puras: as de oclusão, fidelidade e pesos operam sobre modelos já ajustados nas dobras
da validação externa (sem retreinar), enquanto as de ROAR/KAR e faixa fixa retreinam do zero com a mesma
validação interna, sem usar o doador de teste para escolher regiões ou hiperparâmetros.
"""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GridSearchCV

from . import avaliacao as av

# Atribuições aproximadas da literatura de espectroscopia Raman de hemácias (ver Cap. 2).
BANDAS = {
    752: "ν15 heme (respiração do pirrol)",
    1003: "fenilalanina (globina)",
    1125: "ν22 heme",
    1172: "ν30 heme",
    1224: "ν13 heme / amida III",
    1248: "ν42 heme / amida III",
    1340: "ν41 heme",
    1375: "ν4 heme (estado de oxidação)",
    1450: "δ(CH₂) lipídios e proteínas",
    1547: "ν11 heme (desoxi-Hb)",
    1553: "ν11 heme (spin / oxigenação)",
    1565: "ν2 heme",
    1585: "ν37 heme (oxi/desoxi)",
    1605: "ν(C=C) heme",
    1621: "ν(C=C) vinil heme",
    1638: "ν10 heme (spin / oxigenação)",
    1660: "amida I",
}


def atribuicao(w, tol=8):
    """Retorna a atribuição aproximada da banda mais próxima dentro de `tol` cm⁻¹."""
    k = min(BANDAS, key=lambda b: abs(b - w))
    return f"{k} — {BANDAS[k]}" if abs(k - w) <= tol else "—"


def largura_em_canais(wn, largura_cm1):
    """Converte a largura da janela em cm⁻¹ no número ímpar de canais mais próximo."""
    wn = np.asarray(wn, dtype=float)
    passo = float(np.abs(np.diff(wn)).mean())
    n = max(1, int(round(largura_cm1 / passo)))
    if n % 2 == 0:
        n += 1 if (largura_cm1 / passo) >= n else -1
    max_impar = len(wn) if len(wn) % 2 == 1 else len(wn) - 1
    return max(1, min(n, max_impar))


def centros_janela(n_canais, L):
    """Retorna os índices de canal válidos para o centro de uma janela de largura `L`."""
    return np.arange(L // 2, n_canais - L // 2)


def pontuacao(est, classe_pos=None):
    """Cria uma função de pontuação contínua para a classe positiva a partir de um estimador scikit-learn.

    Usa `decision_function`; se a saída for 2D, retorna coluna 1 − coluna 0.
    Caso o estimador não tenha `decision_function`, recorre a `predict_proba` (coluna 1).
    """
    inverter = (
        classe_pos is not None
        and hasattr(est, "classes_")
        and len(est.classes_) == 2
        and est.classes_[0] == classe_pos
    )

    def f(Z):
        if hasattr(est, "decision_function"):
            d = est.decision_function(Z)
            s = d[:, 1] - d[:, 0] if np.ndim(d) == 2 else d
            return -s if inverter else s
        p = est.predict_proba(Z)
        return p[:, 0] if inverter else p[:, 1]

    return f


def substituir(Z, mu, c, L, modo="media"):
    """Apaga (in-place em `Z`) a janela de largura `L` centrada no canal `c`.

    Com `modo="media"`, substitui a janela pela média do treino (`mu`);
    com `modo="interp"`, substitui por uma reta entre as bordas no próprio espectro.
    """
    a, b = max(c - L // 2, 0), min(c + L // 2 + 1, Z.shape[1])
    if modo == "media":
        Z[:, a:b] = mu[a:b]
    elif modo == "interp":
        e, d = Z[:, max(a - 1, 0)], Z[:, min(b, Z.shape[1] - 1)]
        t = (np.arange(a, b) - (a - 1)) / (b - (a - 1))
        Z[:, a:b] = e[:, None] + (d - e)[:, None] * t[None, :]
    else:
        raise ValueError(f"modo de substituição desconhecido: {modo!r} (use 'media' ou 'interp')")
    return Z


def oclusao(f, Xtr, Xte, yte_pos, L, modo="media"):
    """Calcula a queda da AUC ao ocluir cada janela de largura `L` no conjunto de teste, em lote."""
    centros = centros_janela(Xte.shape[1], L)
    yte_pos = np.asarray(yte_pos, dtype=bool)
    if len(np.unique(yte_pos)) < 2:
        return np.full(len(centros), np.nan)
    mu = Xtr.mean(0)
    base = roc_auc_score(yte_pos, f(Xte))
    lote = np.repeat(Xte[None], len(centros), axis=0)
    for i, c in enumerate(centros):
        substituir(lote[i], mu, int(c), L, modo)
    s = f(lote.reshape(-1, Xte.shape[1])).reshape(len(centros), len(Xte))
    return base - np.array([roc_auc_score(yte_pos, si) for si in s])


def picos(perfil, wn, k=6, sep_cm1=15):
    """Retorna os índices das até `k` regiões principais (queda > 0), separadas por `sep_cm1` cm⁻¹."""
    perfil = np.asarray(perfil, dtype=float)
    wn = np.asarray(wn, dtype=float)
    ordem = np.argsort(np.where(np.isfinite(perfil), perfil, -np.inf))[::-1]
    esc = []
    for i in ordem:
        if not np.isfinite(perfil[i]) or perfil[i] <= 0 or len(esc) == k:
            break
        if all(abs(wn[i] - wn[j]) >= sep_cm1 for j in esc):
            esc.append(int(i))
    return esc


def importancia_bandas(perfis, wn, bandas, tol_cm1=5):
    """Resume a importância de cada banda de interesse: queda média, dobras > 0, posição e percentil."""
    perfis = np.asarray(perfis, dtype=float)
    wn = np.asarray(wn, dtype=float)
    pm = np.nanmean(perfis, axis=0)
    n_dobras = int(perfis.shape[0])
    total = int(len(wn))
    linhas = []
    for b in bandas:
        idx = int(np.argmin(np.abs(wn - b)))
        if abs(float(wn[idx]) - float(b)) > tol_cm1:
            continue
        queda = float(pm[idx])
        dobras_pos = int(np.sum(perfis[:, idx] > 0))
        pos = int(np.sum(pm > queda)) + 1
        perc = float(100.0 * np.mean(pm < queda))
        linhas.append({
            "banda (cm⁻¹)": float(b),
            "centro (cm⁻¹)": round(float(wn[idx]), 1),
            "queda média da AUC": queda,
            "dobras com queda > 0": f"{dobras_pos}/{n_dobras}",
            "posição": pos,
            "total de janelas": total,
            "percentil": perc,
        })
    return pd.DataFrame(linhas)


def _top_janelas(perfil, L, k):
    """Seleciona as `k` janelas de maior queda média sem sobreposição (distância >= `L` canais)."""
    ordem = np.argsort(np.where(np.isfinite(perfil), perfil, -np.inf))[::-1]
    esc = []
    for i in ordem:
        if all(abs(int(i) - j) >= L for j in esc):
            esc.append(int(i))
        if len(esc) == k:
            break
    return esc


def _sortear_janelas(rng, n_centros, L, k):
    """Sorteia `k` janelas sem sobreposição (distância >= `L` canais)."""
    while True:
        s = rng.choice(n_centros, k, replace=False)
        if all(abs(int(a) - int(b)) >= L for a in s for b in s if a != b):
            return s


def _apagar_janelas(Xte, mu, centros, janelas, L, modo):
    """Aplica `substituir` em todas as janelas indicadas sobre uma cópia de `Xte`."""
    Z = Xte.copy()
    for i in janelas:
        substituir(Z, mu, int(centros[i]), L, modo)
    return Z


def fidelidade(funcoes, perfis, X, y_pos, divisoes, doadores, L, k=6, n_sorteios=200,
               modo="media", semente=0, rng=None):
    """Teste de fidelidade fora da amostra: apaga as `k` regiões indicadas pelos outros doadores
    e compara a queda da AUC com `n_sorteios` conjuntos ao acaso de `k` janelas sem sobreposição.
    """
    if rng is None:
        rng = np.random.default_rng(semente)
    perfis = np.asarray(perfis, dtype=float)
    y_pos = np.asarray(y_pos, dtype=bool)
    centros = centros_janela(X.shape[1], L)
    k_ef = min(k, max(1, len(centros) // max(L, 1)))
    linhas = []
    for idx_d, ((tr, te), d) in enumerate(zip(divisoes, doadores)):
        f, mu = funcoes[idx_d], X[tr].mean(0)
        if len(np.unique(y_pos[te])) < 2:
            linhas.append({
                "doador de fora": d,
                "AUC original": np.nan,
                "queda (regiões indicadas)": np.nan,
                "queda média (ao acaso)": np.nan,
                "percentil": np.nan,
            })
            continue
        outros = np.nanmean(np.delete(perfis, idx_d, axis=0), axis=0) if len(perfis) > 1 else perfis[idx_d]
        base = roc_auc_score(y_pos[te], f(X[te]))
        q_top = base - roc_auc_score(
            y_pos[te], f(_apagar_janelas(X[te], mu, centros, _top_janelas(outros, L, k_ef), L, modo))
        )
        lote = np.vstack([
            _apagar_janelas(X[te], mu, centros, _sortear_janelas(rng, len(centros), L, k_ef), L, modo)
            for _ in range(n_sorteios)
        ])
        s = f(lote).reshape(n_sorteios, len(te))
        q_rand = base - np.array([roc_auc_score(y_pos[te], si) for si in s])
        linhas.append({
            "doador de fora": d,
            "AUC original": float(base),
            "queda (regiões indicadas)": float(q_top),
            "queda média (ao acaso)": float(q_rand.mean()),
            "percentil": float(100.0 * np.mean(q_rand < q_top)),
        })
    return pd.DataFrame(linhas)


def contribuicao_pca_lda(est, Xtr, ytr, classe_pos=None):
    """Devolve o vetor de pesos `w = P·a` e a contribuição `w × (média positiva − média referência)`,
    ambos normalizados (peso pelo máximo absoluto; contribuição pela soma absoluta).
    """
    ytr = np.asarray(ytr)
    if ytr.dtype == bool:
        pos = ytr
    elif classe_pos is not None:
        pos = ytr == classe_pos
    else:
        pos = ytr == est.classes_[1]
    w = est.named_steps["pca"].components_.T @ est.named_steps["clf"].coef_.ravel()
    if (
        classe_pos is not None
        and hasattr(est, "classes_")
        and len(est.classes_) == 2
        and est.classes_[0] == classe_pos
    ):
        w = -w
    d = Xtr[pos].mean(0) - Xtr[~pos].mean(0)
    w_max = float(np.abs(w).max())
    w_norm = w / w_max if w_max > 0 else w.copy()
    c = w * d
    c_soma = float(np.abs(c).sum())
    c_norm = c / c_soma if c_soma > 0 else c.copy()
    return w_norm, c_norm


# ------------------------------------------------------------ retreino (ROAR/KAR)
def canais_das_janelas(centros, janelas, L, n_canais):
    """Devolve uma máscara booleana de comprimento `n_canais` marcando os canais cobertos pelas `janelas`."""
    m = np.zeros(n_canais, dtype=bool)
    for i in janelas:
        c = int(centros[int(i)])
        a, b = max(c - L // 2, 0), min(c + L // 2 + 1, n_canais)
        m[a:b] = True
    return m


def janelas_por_ordem(perfil, n_jan, L):
    """Retorna os índices das `n_jan` janelas de maior importância, sem sobreposição (distância >= `L` canais)."""
    return _top_janelas(perfil, L, n_jan)


def janelas_sorteadas(rng, n_centros, n_jan, L):
    """Sorteia `n_jan` janelas ao acaso sem sobreposição (sorteio sequencial excluindo os vizinhos)."""
    livres = np.ones(n_centros, dtype=bool)
    esc = []
    while len(esc) < n_jan:
        cand = np.flatnonzero(livres)
        if len(cand) == 0:
            break
        i = int(rng.choice(cand))
        esc.append(i)
        livres[max(0, i - L + 1): i + L] = False
    return esc


def n_janelas(frac, n_canais, L):
    """Converte uma fração dos canais no número de janelas de largura `L` (mínimo 1)."""
    return max(1, int(round(frac * n_canais / L)))


def avaliar_mascaras(pipeline, grade, X, y, g, divisoes, manter, cfg_aval, semente, classe_pos, n_jobs=4):
    """Em cada dobra, retreina do zero só com os canais `manter[k]` (máscara booleana por canal),
    usando a mesma validação interna de `avaliacao.avaliar_aninhado`, e avalia no doador de fora.

    Retorna `(acurácia balanceada das predições juntas, AUC média por dobra)`.
    """
    y = np.asarray(y)
    pos = (y == classe_pos)
    pred = np.empty(len(y), dtype=object)
    aucs = []
    for k, (tr, te) in enumerate(divisoes):
        m = manter[k]
        Xtr, Xte = X[tr][:, m], X[te][:, m]
        g_tr = None if g is None else g[tr]
        if grade:
            cv = av._cv_interna(y[tr], g_tr, cfg_aval, semente)
            busca = GridSearchCV(
                clone(pipeline), grade, cv=cv, scoring="balanced_accuracy",
                n_jobs=n_jobs, error_score="raise",
            )
            busca.fit(Xtr, y[tr], groups=g_tr)
            est = busca.best_estimator_
        else:
            est = clone(pipeline).fit(Xtr, y[tr])
        pred[te] = est.predict(Xte)
        if len(np.unique(pos[te])) == 2:
            aucs.append(float(roc_auc_score(pos[te], pontuacao(est, classe_pos=classe_pos)(Xte))))
    auc_media = float(np.mean(aucs)) if aucs else np.nan
    return float(balanced_accuracy_score(y, pred)), auc_media


def perfil_aninhado(pipeline, grade, X, y, g, L, classe_pos, cfg_aval, semente, n_jobs=4):
    """Perfil de oclusão calculado só com o conjunto dado (E13; opção `retreino.oclusao_aninhada`).

    Em `X, y, g` (os doadores de TREINO de uma dobra externa) faz uma validação interna de um grupo de fora por
    vez, ajusta a grade em cada dobra interna, mede a oclusão (modo média) no doador interno de fora e devolve a
    média dos perfis. Assim a ordem das regiões de uma dobra externa não depende do doador de teste dela nem
    de modelos treinados com ele."""
    y = np.asarray(y)
    perfis = []
    for tr, te in av.divisoes_externas(y, g, cfg_aval, semente)[0]:
        if len(np.unique(y[te])) < 2:
            continue
        g_tr = None if g is None else g[tr]
        if grade:
            busca = GridSearchCV(clone(pipeline), grade, cv=av._cv_interna(y[tr], g_tr, cfg_aval, semente),
                                 scoring="balanced_accuracy", n_jobs=n_jobs, error_score="raise")
            busca.fit(X[tr], y[tr], groups=g_tr)
            est = busca.best_estimator_
        else:
            est = clone(pipeline).fit(X[tr], y[tr])
        perfis.append(oclusao(pontuacao(est, classe_pos), X[tr], X[te], y[te] == classe_pos, L, "media"))
    if not perfis:
        return np.full(len(centros_janela(X.shape[1], L)), np.nan)
    return np.nanmean(perfis, axis=0)


def roar_kar(
    pipeline, grade, perfis, X, y, g, divisoes, L, fracoes, n_sorteios,
    cfg_aval, semente, classe_pos, n_jobs=4, kar=True,
    rng_roar=None, rng_kar=None, tarefa=None, modelo=None, outros=None,
):
    """Executa ROAR (remover as regiões apontadas e retreinar) e, se `kar=True`, KAR (manter só as regiões
    apontadas e retreinar), comparando cada fração com `n_sorteios` conjuntos de janelas ao acaso.

    Para o doador de teste `k`, a ordem das regiões vem da média dos perfis das outras dobras.
    Se `outros` (lista com um perfil por dobra, de `perfil_aninhado`) for dado, ele substitui essa média
    (ordem calculada só com doadores de treino; E13).
    Retorna `(df_roar, df_kar)` (com `df_kar` vazio se `kar=False`).
    """
    perfis = np.asarray(perfis, dtype=float)
    n_canais = X.shape[1]
    centros = centros_janela(n_canais, L)
    n_centros = len(centros)
    if rng_roar is None:
        rng_roar = np.random.default_rng(semente)
    if rng_kar is None:
        rng_kar = np.random.default_rng(semente)

    if outros is not None:
        outros_por_dobra = [np.asarray(o, dtype=float) for o in outros]
    else:
        outros_por_dobra = [
            np.nanmean(np.delete(perfis, k, axis=0), axis=0) if len(perfis) > 1 else perfis[k]
            for k in range(len(divisoes))
        ]

    lin_roar, lin_kar = [], []
    for frac in fracoes:
        nj = n_janelas(frac, n_canais, L)
        mascaras_top = [
            canais_das_janelas(centros, janelas_por_ordem(outros_por_dobra[k], nj, L), L, n_canais)
            for k in range(len(divisoes))
        ]

        # ROAR: remove as janelas apontadas e compara com remoções ao acaso
        manter_roar = [~m for m in mascaras_top]
        b_top, a_top = avaliar_mascaras(
            pipeline, grade, X, y, g, divisoes, manter_roar, cfg_aval, semente, classe_pos, n_jobs=n_jobs,
        )
        sorte_roar = [
            avaliar_mascaras(
                pipeline, grade, X, y, g, divisoes,
                [~canais_das_janelas(centros, janelas_sorteadas(rng_roar, n_centros, nj, L), L, n_canais) for _ in divisoes],
                cfg_aval, semente, classe_pos, n_jobs=n_jobs,
            )
            for _ in range(n_sorteios)
        ]
        b_r = np.array([s[0] for s in sorte_roar], dtype=float)
        a_r = np.array([s[1] for s in sorte_roar], dtype=float)
        row_r = {}
        if tarefa is not None:
            row_r["tarefa"] = tarefa
        if modelo is not None:
            row_r["modelo"] = modelo
        row_r.update({
            "fração removida": float(frac),
            "canais removidos": int((~manter_roar[0]).sum()),
            "bacc (apontadas)": b_top,
            "bacc (acaso, média)": float(b_r.mean()) if len(b_r) else np.nan,
            "bacc (acaso, mín.)": float(b_r.min()) if len(b_r) else np.nan,
            "AUC (apontadas)": a_top,
            "AUC (acaso, média)": float(np.nanmean(a_r)) if len(a_r) and np.any(np.isfinite(a_r)) else np.nan,
            "sorteios com bacc ≤ apontadas": f"{int((b_r <= b_top).sum())}/{len(b_r)}",
        })
        lin_roar.append(row_r)

        # KAR: mantém só as janelas apontadas e compara com manutenções ao acaso
        if kar:
            b_k, a_k = avaliar_mascaras(
                pipeline, grade, X, y, g, divisoes, mascaras_top, cfg_aval, semente, classe_pos, n_jobs=n_jobs,
            )
            sorte_kar = [
                avaliar_mascaras(
                    pipeline, grade, X, y, g, divisoes,
                    [canais_das_janelas(centros, janelas_sorteadas(rng_kar, n_centros, nj, L), L, n_canais) for _ in divisoes],
                    cfg_aval, semente, classe_pos, n_jobs=n_jobs,
                )
                for _ in range(n_sorteios)
            ]
            b_rk = np.array([s[0] for s in sorte_kar], dtype=float)
            row_k = {}
            if tarefa is not None:
                row_k["tarefa"] = tarefa
            if modelo is not None:
                row_k["modelo"] = modelo
            row_k.update({
                "fração mantida": float(frac),
                "canais mantidos": int(mascaras_top[0].sum()),
                "bacc (só apontadas)": b_k,
                "bacc (acaso, média)": float(b_rk.mean()) if len(b_rk) else np.nan,
                "bacc (acaso, máx.)": float(b_rk.max()) if len(b_rk) else np.nan,
                "AUC (só apontadas)": a_k,
                "sorteios com bacc ≥ apontadas": f"{int((b_rk >= b_k).sum())}/{len(b_rk)}",
            })
            lin_kar.append(row_k)

    return pd.DataFrame(lin_roar), pd.DataFrame(lin_kar)


def faixa_fixa(
    pipeline, grade, wn, faixa_cm1, X, y, g, divisoes, n_sorteios,
    cfg_aval, semente, classe_pos, n_jobs=4, rng=None, tarefa=None, modelo=None,
):
    """Remove a faixa espectral fixa `faixa_cm1 = (início, fim)` em todas as dobras, retreina do zero
    e compara com `n_sorteios` blocos contíguos da mesma largura sorteados fora da faixa.
    """
    wn = np.asarray(wn, dtype=float)
    faixa = (wn >= float(faixa_cm1[0])) & (wn <= float(faixa_cm1[1]))
    idx_f = np.flatnonzero(faixa)
    if len(idx_f) == 0:
        return pd.DataFrame()
    larg = int(faixa.sum())
    i0, i1 = int(idx_f[0]), int(idx_f[-1]) + 1
    inicios = [s for s in range(0, len(wn) - larg + 1) if s + larg <= i0 or s >= i1]
    if rng is None:
        rng = np.random.default_rng(semente)

    b_f, a_f = avaliar_mascaras(
        pipeline, grade, X, y, g, divisoes, [~faixa for _ in divisoes],
        cfg_aval, semente, classe_pos, n_jobs=n_jobs,
    )
    n_eff = min(int(n_sorteios), len(inicios))
    sorte = []
    if n_eff > 0:
        for s in rng.choice(inicios, n_eff, replace=False):
            si = int(s)
            m = np.ones(len(wn), dtype=bool)
            m[si: si + larg] = False
            b_s, a_s = avaliar_mascaras(
                pipeline, grade, X, y, g, divisoes, [m for _ in divisoes],
                cfg_aval, semente, classe_pos, n_jobs=n_jobs,
            )
            sorte.append((float(wn[si]), b_s, a_s))

    b_r = np.array([s[1] for s in sorte], dtype=float)
    faixa_rot = f"{float(faixa_cm1[0]):g}–{float(faixa_cm1[1]):g}"
    row = {}
    if tarefa is not None:
        row["tarefa"] = tarefa
    if modelo is not None:
        row["modelo"] = modelo
    row.update({
        "faixa (cm⁻¹)": faixa_rot,
        "canais removidos": larg,
        "bacc (sem a faixa)": b_f,
        "bacc (bloco ao acaso, média)": float(b_r.mean()) if len(b_r) else np.nan,
        "bacc (bloco ao acaso, mín.)": float(b_r.min()) if len(b_r) else np.nan,
        "bloco que mais derruba (início, cm⁻¹)": round(sorte[int(np.argmin(b_r))][0], 0) if len(b_r) else np.nan,
        "AUC (sem a faixa)": a_f,
        "blocos com bacc ≤ faixa": f"{int((b_r <= b_f).sum())}/{len(b_r)}",
    })
    return pd.DataFrame([row])
