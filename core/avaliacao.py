"""Protocolo de avaliação: validação aninhada e agrupada, métricas, intervalos e estatísticas.

Regra central: espectros do mesmo grupo (doador/sessão) nunca ficam no treino e no teste ao mesmo
tempo. Se a base não tiver grupos, a validação é estratificada por espectro e o relatório avisa
que a estimativa é otimista.
"""
from math import comb

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, matthews_corrcoef
from sklearn.model_selection import GridSearchCV, LeaveOneGroupOut, StratifiedGroupKFold, StratifiedKFold


# ------------------------------------------------------------------------- tarefas
def definir_tarefas(classes, pedido="auto"):
    """auto: todas as classes juntas (se houver mais de 2) + referência × cada outra classe."""
    if pedido != "auto":
        return {" × ".join(t): list(t) for t in pedido}
    ref, outras = classes[0], classes[1:]
    tarefas = {}
    if len(classes) > 2:
        tarefas[f"{len(classes)} classes"] = list(classes)
    for c in outras:
        tarefas[f"{ref} × {c}"] = [ref, c]
    return tarefas


# ------------------------------------------------------------------------ divisões
def divisoes_externas(y, grupos, cfg, semente):
    """Retorna (lista de (treino, teste), descrição, agrupada?)."""
    if grupos is not None and len(np.unique(grupos)) >= 2:
        n = len(np.unique(grupos))
        if n <= cfg["max_grupos_logo"]:
            return list(LeaveOneGroupOut().split(y, y, grupos)), f"um grupo de fora por vez ({n} grupos)", True
        k = min(cfg["k_externo"], n)
        return (list(StratifiedGroupKFold(k, shuffle=True, random_state=semente).split(y, y, grupos)),
                f"{k} dobras agrupadas e estratificadas ({n} grupos)", True)
    k = max(2, min(cfg["k_externo"], int(pd.Series(y).value_counts().min())))
    return (list(StratifiedKFold(k, shuffle=True, random_state=semente).split(y, y)),
            f"{k} dobras estratificadas POR ESPECTRO (sem grupos: estimativa otimista)", False)


def _cv_interna(y, grupos, cfg, semente):
    if grupos is not None and len(np.unique(grupos)) >= 2:
        return StratifiedGroupKFold(min(cfg["k_interno"], len(np.unique(grupos))))
    k = max(2, min(cfg["k_interno"], int(pd.Series(y).value_counts().min())))
    return StratifiedKFold(k, shuffle=True, random_state=semente)


# ------------------------------------------------------------------ validação aninhada
def avaliar_aninhado(pipeline, grade, X, y, grupos, divisoes, cfg, semente, n_jobs=4, guardar_modelos=False):
    """Laço externo = `divisoes`; laço interno = busca em grade agrupada, só com o treino.
    Retorna (predições, hiperparâmetros escolhidos por dobra) ou, com `guardar_modelos=True`,
    (predições, hiperparâmetros escolhidos por dobra, estimadores ajustados por dobra)."""
    y = np.asarray(y)
    pred = np.empty(len(y), dtype=object)
    escolhas = []
    modelos = []
    for tr, te in divisoes:
        g_tr = None if grupos is None else grupos[tr]
        if grade:
            busca = GridSearchCV(clone(pipeline), grade, cv=_cv_interna(y[tr], g_tr, cfg, semente),
                                 scoring="balanced_accuracy", n_jobs=n_jobs, error_score="raise")
            busca.fit(X[tr], y[tr], groups=g_tr)
            pred[te] = busca.predict(X[te])
            escolhas.append(busca.best_params_)
            if guardar_modelos:
                modelos.append(busca.best_estimator_)
        else:
            est = clone(pipeline).fit(X[tr], y[tr])
            pred[te] = est.predict(X[te])
            escolhas.append({})
            if guardar_modelos:
                modelos.append(est)
    if guardar_modelos:
        return pred, escolhas, modelos
    return pred, escolhas


def ajustar_final(pipeline, grade, X, y, grupos, cfg, semente, n_jobs=4):
    """Modelo final para salvar: a mesma busca em grade agrupada da validação interna, agora com TODOS os
    espectros, e reajuste do melhor ponto em tudo. Não entra nas métricas (a estimativa honesta é a CV
    aninhada). Retorna (estimador ajustado, hiperparâmetros escolhidos)."""
    y = np.asarray(y)
    if grade:
        busca = GridSearchCV(clone(pipeline), grade, cv=_cv_interna(y, grupos, cfg, semente),
                             scoring="balanced_accuracy", n_jobs=n_jobs, error_score="raise")
        busca.fit(X, y, groups=grupos)
        return busca.best_estimator_, busca.best_params_
    return clone(pipeline).fit(X, y), {}


def bordas(grade, escolhas):
    """Para cada hiperparâmetro numérico: em quantas dobras a escolha caiu no menor ou no maior valor da grade."""
    linhas = []
    for par, vals in grade.items():
        num = [v for v in vals if isinstance(v, (int, float))]
        if len(num) < 2:
            continue
        esc = [e[par] for e in escolhas]
        linhas.append({"parâmetro": par.split("__")[-1], "grade": str(vals), "dobras": len(esc),
                       "no piso": sum(e == min(num) for e in esc), "no teto": sum(e == max(num) for e in esc),
                       "_par": par})
    return linhas


def ampliar_grade(grade, linhas_borda, limite=0.5):
    """Regra da borda: amplia a grade só na direção em que a escolha interna bateu na borda em mais de
    `limite` das dobras. Usa apenas a validação interna (nunca o teste). Retorna (grade nova, mudou?)."""
    nova, mudou = {k: list(v) for k, v in grade.items()}, False
    for l in linhas_borda:
        par = l["_par"]
        num = sorted(v for v in nova[par] if isinstance(v, (int, float)))
        inteiro = all(isinstance(v, int) for v in num)
        razao = num[-1] / num[-2] if num[-2] > 0 else 2
        if l["no teto"] / l["dobras"] > limite:
            v = num[-1] * razao
            v = int(round(v)) if inteiro else float(v)
            if not (0 < num[-1] <= 1 and v > 1) and v not in nova[par]:   # frações (ex.: max_features) não passam de 1
                nova[par].append(v); mudou = True
        if l["no piso"] / l["dobras"] > limite:
            v = num[0] / (num[1] / num[0]) if num[0] > 0 else None
            if v is not None:
                v = max(1, int(round(v))) if inteiro else float(v)
                if v not in nova[par]:
                    nova[par].insert(0, v); mudou = True
    return nova, mudou


# ------------------------------------------------------------------------- métricas
def metricas(y, pred, classes):
    rec = confusion_matrix(y, pred, labels=classes, normalize="true").diagonal()
    out = {"acurácia balanceada": balanced_accuracy_score(y, pred),
           "F1 macro": f1_score(y, pred, labels=classes, average="macro", zero_division=0),
           "MCC": matthews_corrcoef(y, pred)}
    out.update({f"acerto {c}": r for c, r in zip(classes, rec)})
    return out


def bootstrap_grupos(y, pred, grupos, n=2000, semente=0):
    """IC 95% da acurácia balanceada reamostrando GRUPOS inteiros (ou espectros, se não houver grupos)."""
    rng = np.random.default_rng(semente)
    y, pred = np.asarray(y), np.asarray(pred)
    nomes = np.arange(len(y)) if grupos is None else np.unique(grupos)
    blocos = {g: (np.array([g]) if grupos is None else np.where(grupos == g)[0]) for g in nomes}
    k, vals = len(np.unique(y)), []
    for _ in range(n):
        idx = np.concatenate([blocos[g] for g in rng.choice(nomes, size=len(nomes), replace=True)])
        if len(np.unique(y[idx])) < k:
            continue
        vals.append(balanced_accuracy_score(y[idx], pred[idx]))
    if len(vals) < 50:
        return np.nan, np.nan
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def por_grupo(y, pred, grupos, classes, teste_sinais="estrito"):
    """Acurácia balanceada em cada grupo de teste que contém todas as classes da tarefa, e teste exato
    de sinais (unilateral): quantos grupos ficam acima do acaso?

    `teste_sinais`: "estrito" (padrão, o do TCC: empate com o acaso conta como "não acima" e entra em n) ou
    "sem_empates" (retira os empates AB = 1/C de n antes do teste e acrescenta a contagem `empates`; E04)."""
    if teste_sinais not in ("estrito", "sem_empates"):
        raise ValueError(f"teste_sinais desconhecido: {teste_sinais}; use 'estrito' ou 'sem_empates'")
    if grupos is None:
        return {}, None
    acaso, vals = 1 / len(classes), {}
    for g in np.unique(grupos):
        m = grupos == g
        if len(np.unique(y[m])) == len(classes):
            vals[str(g)] = float(balanced_accuracy_score(y[m], pred[m]))
    n = len(vals)
    if n == 0:
        return vals, None
    if teste_sinais == "sem_empates":
        empates = sum(bool(np.isclose(v, acaso)) for v in vals.values())
        k = sum(v > acaso and not np.isclose(v, acaso) for v in vals.values())
        m = n - empates
        p = sum(comb(m, i) for i in range(k, m + 1)) / 2 ** m
        return vals, {"grupos completos": n, "acima do acaso": k, "empates": empates,
                      "p (sinais, unilateral)": p, "menor p possível": 1 / 2 ** m}
    k = sum(v > acaso for v in vals.values())
    p = sum(comb(n, i) for i in range(k, n + 1)) / 2 ** n
    return vals, {"grupos completos": n, "acima do acaso": k, "p (sinais, unilateral)": p, "menor p possível": 1 / 2 ** n}


def metricas_doadores(y, pred, grupos, classes):
    """Opção `avaliacao.metricas_por_doador` (E02): média da acurácia balanceada por doador e a acurácia
    balanceada agregada só com os doadores que têm todas as classes da tarefa (a agregada usual inclui os
    espectros de doadores sem uma das classes). Retorna {} se não houver grupos ou doadores completos."""
    vals, _ = por_grupo(y, pred, grupos, classes)
    if not vals:
        return {}
    m = np.isin(np.asarray(grupos).astype(str), list(vals))
    return {"AB média por doador": float(np.mean(list(vals.values()))),
            "AB (só doadores completos)": float(balanced_accuracy_score(np.asarray(y)[m], np.asarray(pred)[m]))}


def voto(preds):
    """Predição mais votada entre execuções (sementes); empate -> primeira execução."""
    P = np.vstack(preds)
    out = P[0].copy()
    for j in range(P.shape[1]):
        v, c = np.unique(P[:, j], return_counts=True)
        if (c == c.max()).sum() == 1:
            out[j] = v[c.argmax()]
    return out


# ------------------------------------------------------------- estatísticas descritivas
def fontes_de_variacao(X, classe, grupo, n_pc=10):
    """Quanto da variância das primeiras componentes principais é explicado pela classe e pelo grupo
    dentro da classe (eta² ponderado pela variância de cada componente). PCA sem rótulos, só descritiva."""
    n_pc = min(n_pc, min(X.shape) - 1)
    pca = PCA(n_pc).fit(X)
    T = pca.transform(X)
    peso = pca.explained_variance_ratio_ / pca.explained_variance_ratio_.sum()

    def eta2(t, fator):
        tot = ((t - t.mean()) ** 2).sum()
        ent = sum(len(t[fator == f]) * (t[fator == f].mean() - t.mean()) ** 2 for f in np.unique(fator))
        return ent / tot if tot > 0 else 0.0

    out = {"variancia_das_PCs_%": float(100 * pca.explained_variance_ratio_.sum()),
           "classe_%": float(100 * sum(w * eta2(T[:, a], classe) for a, w in enumerate(peso)))}
    if grupo is not None:
        prep = np.array([f"{c}|{g}" for c, g in zip(classe, grupo)])
        tot_prep = sum(w * eta2(T[:, a], prep) for a, w in enumerate(peso))
        out["grupo_dentro_da_classe_%"] = float(100 * tot_prep) - out["classe_%"]
    return out, T, pca.explained_variance_ratio_


def diferenca_pareada(X, classe, grupo, ref, outra):
    """Espectro-diferença (outra − referência) dentro de cada grupo que tem as duas classes.
    Retorna (matriz grupos × canais, nomes dos grupos) ou (None, []) se não houver pares."""
    if grupo is None:
        return None, []
    D, nomes = [], []
    for g in np.unique(grupo):
        a, b = (grupo == g) & (classe == ref), (grupo == g) & (classe == outra)
        if a.sum() >= 2 and b.sum() >= 2:
            D.append(X[b].mean(0) - X[a].mean(0)); nomes.append(str(g))
    return (np.vstack(D), nomes) if D else (None, [])


def concordancia_direcao(D, nomes, wn, faixa=None):
    """Opção `estatisticas.concordancia_doadores` (E03): para cada doador, cosseno do espectro-diferença com a
    média dos espectros-diferença dos demais doadores (espectro todo e, se `faixa=[ini, fim]` em cm⁻¹, só na
    faixa) e a norma relativa. `D`: matriz doadores × canais de `diferenca_pareada`. Retorna DataFrame ou None."""
    if D is None or len(D) < 2:
        return None

    def cos(u, v):
        return float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))

    mf = None if not faixa else (wn >= faixa[0]) & (wn <= faixa[1])
    linhas = []
    for i, nome in enumerate(nomes):
        outros = np.delete(D, i, axis=0).mean(0)
        lin = {"doador": nome, "cos (espectro todo)": cos(D[i], outros)}
        if mf is not None and mf.any():
            lin[f"cos ({faixa[0]}–{faixa[1]})"] = cos(D[i][mf], outros[mf])
        lin["norma relativa"] = float(np.linalg.norm(D[i]) / np.linalg.norm(outros))
        linhas.append(lin)
    return pd.DataFrame(linhas)

