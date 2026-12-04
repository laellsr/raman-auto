"""Pré-processamento por espectro e controle de qualidade sem rótulos.

Todas as etapas operam em cada espectro isoladamente (não aprendem nada do conjunto), então
podem ser aplicadas antes da validação cruzada sem vazamento. O que aprende do conjunto
(padronização, PCA, PLS) fica dentro do pipeline de cada modelo.
"""
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.signal import savgol_filter
from scipy.sparse.linalg import spsolve


# --------------------------------------------------------------------- raios cósmicos
def remover_raios_cosmicos(X, limiar=7.0):
    """Whitaker & Hayes (2018): z-score modificado das primeiras diferenças; os pontos marcados
    são substituídos por interpolação linear dos vizinhos não marcados. Retorna (X, nº de pontos por espectro)."""
    X = np.array(X, dtype=float)
    dX = np.diff(X, axis=1)
    med = np.median(dX, axis=1, keepdims=True)
    mad = np.median(np.abs(dX - med), axis=1, keepdims=True)
    z = 0.6745 * (dX - med) / np.where(mad == 0, 1e-12, mad)
    # um raio cósmico é estreito: subida e descida fortes em sequência (|z| alto com sinais opostos)
    forte = np.abs(z) > limiar
    pico = np.zeros(X.shape, dtype=bool)
    pico[:, 1:-1] = forte[:, :-1] & forte[:, 1:] & (np.sign(z[:, :-1]) > 0) & (np.sign(z[:, 1:]) < 0)
    n = pico.sum(1)
    idx = np.arange(X.shape[1])
    for i in np.where(n > 0)[0]:
        m = pico[i] | np.roll(pico[i], 1) | np.roll(pico[i], -1)
        X[i, m] = np.interp(idx[m], idx[~m], X[i, ~m])
    return X, n


# ---------------------------------------------------------------------- linha de base
def airpls(y, lam=1e5, ordem=2, itermax=15):
    """airPLS (Zhang, Chen & Liang, 2010): mínimos quadrados penalizados com pesos reajustados
    iterativamente. Retorna a linha de base estimada."""
    y = np.asarray(y, dtype=float)
    m = len(y)
    D = sparse.eye(m, format="csc")
    for _ in range(ordem):
        D = D[1:] - D[:-1]
    H = lam * (D.T @ D)
    w = np.ones(m)
    z = y
    for i in range(1, itermax + 1):
        W = sparse.diags(w, 0, shape=(m, m))
        z = spsolve(sparse.csc_matrix(W + H), w * y)
        d = y - z
        neg = d[d < 0]
        dssn = np.abs(neg.sum())
        if neg.size == 0 or dssn < 0.001 * np.abs(y).sum():
            break
        w[d >= 0] = 0
        w[d < 0] = np.exp(i * np.abs(d[d < 0]) / dssn)
        w[0] = w[-1] = np.exp(i * neg.max() / dssn)
    return z


def envelope_inferior(y, wn, janela=21):
    """Envelope inferior convexo, estimado numa cópia suavizada do espectro (SG de janela 21, só para achar o envelope;
    a suavização SG 5/2 do pré-processamento é outra etapa, em `preprocessar`)."""
    janela = min(janela, len(y) - (1 - len(y) % 2))
    s = savgol_filter(y, janela, 2) if janela >= 5 else y
    lo = []
    for p in zip(wn, s):
        while len(lo) >= 2 and ((lo[-1][0] - lo[-2][0]) * (p[1] - lo[-2][1])
                                - (lo[-1][1] - lo[-2][1]) * (p[0] - lo[-2][0])) <= 0:
            lo.pop()
        lo.append(p)
    lo = np.array(lo)
    return np.interp(wn, lo[:, 0], lo[:, 1])


def pedestal_relativo(X, estimador="min"):
    """Fundo de cada espectro em relação ao seu máximo (mínimo do espectro suavizado / máximo).
    Espectros brutos têm fundo alto (fluorescência + offset do detector); os já corrigidos, ~0.
    `estimador`: "min" (padrão, o do TCC) ou "p1"/"p5" (percentil 1 ou 5; mais robusto a pixel morto; E10)."""
    j = min(21, X.shape[1] - (1 - X.shape[1] % 2))
    S = savgol_filter(X, j, 2, axis=1)
    if estimador in (None, "min"):
        fundo = S.min(1)
    elif isinstance(estimador, str) and estimador.startswith("p") and estimador[1:].replace(".", "", 1).isdigit():
        fundo = np.percentile(S, float(estimador[1:]), axis=1)
    else:
        raise ValueError(f"pedestal_estimador desconhecido: {estimador}; use 'min', 'p1' ou 'p5'")
    return fundo / np.where(S.max(1) != 0, S.max(1), 1.0)


# ----------------------------------------------------------------------- normalização
def normalizar(X, wn, metodo):
    if metodo == "area":
        a = np.trapezoid(X, wn, axis=1)
        return X / np.where(a > 0, a, 1.0)[:, None], a
    if metodo == "l2":
        a = np.linalg.norm(X, axis=1)
    elif metodo == "max":
        a = X.max(1)
    elif metodo == "snv":
        return (X - X.mean(1, keepdims=True)) / X.std(1, keepdims=True), np.trapezoid(X, wn, axis=1)
    elif metodo in ("nenhuma", None):
        return X, np.trapezoid(X, wn, axis=1)
    else:
        raise ValueError(f"normalização desconhecida: {metodo}")
    return X / np.where(a > 0, a, 1.0)[:, None], np.trapezoid(X, wn, axis=1)


# --------------------------------------------------------------------------- pipeline
def preprocessar(X, wn, cfg):
    """Aplica as etapas configuradas. Retorna (X_proc, wn, extras, registro).

    extras: linha de base estimada (ou None) e área antes da normalização — usados pelo QC.
    registro: parâmetros efetivamente aplicados, incluindo as decisões automáticas."""
    X = np.asarray(X, dtype=float)
    reg = {}
    if cfg.get("recorte"):
        a, b = cfg["recorte"]
        m = (wn >= a) & (wn <= b)
        X, wn = X[:, m], wn[m]
    reg["recorte_cm-1"] = cfg.get("recorte") or "faixa inteira"

    rc = cfg["raios_cosmicos"]
    if rc["ativo"]:
        X, n = remover_raios_cosmicos(X, rc["limiar"])
        reg["raios_cosmicos"] = {"limiar_z": rc["limiar"], "espectros_corrigidos": int((n > 0).sum()),
                                 "pontos_corrigidos": int(n.sum())}
    else:
        reg["raios_cosmicos"] = "desativado"

    lb = cfg["linha_de_base"]
    metodo = lb["metodo"]
    estimador_ped = lb.get("pedestal_estimador", "min")
    ped = float(np.median(pedestal_relativo(X, estimador_ped)))
    if metodo == "auto":
        metodo = "airpls" if ped > lb["limiar_pedestal"] else "nenhuma"
        reg["linha_de_base_decisao"] = (f"fundo mediano = {ped:.1%} do máximo -> "
                                        + ("espectros brutos: airPLS" if metodo == "airpls"
                                           else "linha de base já removida na origem: só o envelope"))
    B = None
    if metodo == "airpls":
        B = np.vstack([airpls(x, lb["lambda"], lb["ordem"]) for x in X])
        X = X - B
    if lb["envelope"]:
        X = np.vstack([x - envelope_inferior(x, wn) for x in X])
    reg["linha_de_base"] = {"metodo": metodo, "lambda": lb["lambda"] if metodo == "airpls" else None,
                            "ordem": lb["ordem"] if metodo == "airpls" else None, "envelope_inferior": lb["envelope"]}
    if estimador_ped != "min":
        reg["linha_de_base"]["pedestal_estimador"] = estimador_ped   # só registrado quando difere do TCC

    sv = cfg["suavizacao"]
    if sv["ativo"]:
        X = savgol_filter(X, sv["janela"], sv["grau"], axis=1)
    reg["suavizacao"] = {"janela": sv["janela"], "grau": sv["grau"]} if sv["ativo"] else "desativada"

    X, area = normalizar(X, wn, cfg["normalizacao"])
    reg["normalizacao"] = cfg["normalizacao"]
    return X, wn, {"linha_base": B, "area": area}, reg


# --------------------------------------------------------------- controle de qualidade
def _z_robusto(v):
    v = np.asarray(v, dtype=float)
    m = np.median(v)
    s = 1.4826 * np.median(np.abs(v - m))
    return (v - m) / (s if s > 0 else 1e-12)


def controle_qualidade(X, extras, cfg):
    """Critérios fixos e independentes dos rótulos.

    QC-1: linha de base média < 0 (espectro sem fundo: aquisição vazia) -> exclui (só para brutos).
    QC-2: área <= 0 antes da normalização -> exclui.
    QC-3: correlação com o espectro mediano ou log(SNR) com z robusto < limiar -> sinaliza
          (ou exclui, se `excluir_atipicos`)."""
    B, area = extras["linha_base"], extras["area"]
    qc = pd.DataFrame(index=range(len(X)))
    qc["QC1_sem_fundo"] = (B.mean(1) < 0) if B is not None else False
    qc["QC2_area_invalida"] = np.asarray(area) <= 0
    j = min(11, X.shape[1] - (1 - X.shape[1] % 2))
    ruido = np.std(X - savgol_filter(X, j, 3, axis=1), axis=1)
    qc["snr"] = X.max(1) / np.where(ruido > 0, ruido, 1e-12)
    ok = ~(qc["QC1_sem_fundo"] | qc["QC2_area_invalida"]).to_numpy()
    mediano = np.median(X[ok], axis=0)
    qc["corr_mediano"] = [np.corrcoef(x, mediano)[0, 1] for x in X]
    lim = cfg["limiar_z"]
    qc["QC3_atipico"] = (_z_robusto(qc["corr_mediano"]) < lim) | (_z_robusto(np.log(qc["snr"].clip(lower=1e-12))) < lim)
    motivos = []
    for r in qc.itertuples():
        m = []
        if r.QC1_sem_fundo:
            m.append("QC-1: sem fundo (linha de base média < 0)")
        if r.QC2_area_invalida:
            m.append("QC-2: área <= 0")
        if r.QC3_atipico and cfg["excluir_atipicos"]:
            m.append("QC-3: atípico (correlação com o mediano ou SNR)")
        motivos.append("; ".join(m))
    qc["qc_motivo"] = motivos
    qc["qc_status"] = np.where(qc["qc_motivo"] == "", "incluido", "excluido")
    return qc
