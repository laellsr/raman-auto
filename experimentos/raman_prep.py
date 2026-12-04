"""Funções de pré-processamento, controle de qualidade e avaliação para os espectros Raman.

Todas as etapas "por espectro" (recorte, airPLS, Savitzky-Golay, normalização) não usam
informação de outros espectros e podem ser aplicadas antes da validação cruzada.
Etapas que aprendem algo do conjunto de dados (EMSC, PCA, LDA) são transformadores do
scikit-learn e devem ficar dentro de um ``Pipeline`` avaliado por validação cruzada.
"""
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.signal import savgol_filter
from scipy.sparse.linalg import spsolve
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import LeaveOneGroupOut

CLASSES = ["Controle", "FM1", "FM2"]


# --------------------------------------------------------------------------- dados
def carregar_base(raw_dir, inventario_csv, somente_incluidos=True):
    """Lê o inventário e os espectros brutos. Retorna (inv, X, wn), com X na ordem de inv."""
    raw_dir = Path(raw_dir)
    inv = pd.read_csv(inventario_csv)
    if somente_incluidos:
        inv = inv[inv["incluido"]].reset_index(drop=True)
    dados = [np.loadtxt(raw_dir / Path(c.replace("\\", "/"))) for c in inv["caminho"]]
    wn = dados[0][:, 0]
    X = np.vstack([d[:, 1] for d in dados])
    return inv, X, wn


def recortar(X, wn, inicio, fim):
    """Mantém apenas os pontos com inicio <= wn <= fim."""
    m = (wn >= inicio) & (wn <= fim)
    return X[:, m], wn[m]


# --------------------------------------------------------------------- linha de base
def airpls(y, lam=1e5, diff_order=2, itermax=15):
    """airPLS (Zhang, Chen & Liang, Analyst 135:1138, 2010). Retorna a linha de base estimada.

    Suavizador de Whittaker com pesos reajustados iterativamente: pontos acima da linha
    de base (picos) recebem peso zero; pontos abaixo recebem peso exponencialmente maior.
    """
    y = np.asarray(y, dtype=float)
    m = len(y)
    D = sparse.eye(m, format="csc")
    for _ in range(diff_order):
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


def corrigir_airpls(X, lam=1e5, diff_order=2):
    """Aplica airPLS a cada espectro. Retorna (X_corrigido, linhas_de_base)."""
    B = np.vstack([airpls(x, lam=lam, diff_order=diff_order) for x in X])
    return X - B, B


class EMSC(BaseEstimator, TransformerMixin):
    """Extended Multiplicative Signal Correction (Martens & Stark, 1991; Afseth & Kohler, 2012).

    Modelo: x = a·1 + d1·v + ... + dk·v^k + b·r, com r = espectro de referência
    (média dos espectros vistos no ``fit``) e v = deslocamento Raman reescalado para [-1, 1].
    Correção: x_corr = (x - polinômio) / b. Remove linha de base polinomial e variação de escala.
    A referência é aprendida no ``fit`` -> usar SEMPRE dentro do Pipeline (só dados de treino).
    """

    def __init__(self, wn, ordem_polinomio=4):
        self.wn = wn
        self.ordem_polinomio = ordem_polinomio

    def _polinomios(self):
        wn = np.asarray(self.wn, dtype=float)
        v = 2 * (wn - wn.min()) / (wn.max() - wn.min()) - 1
        return np.vstack([v ** k for k in range(self.ordem_polinomio + 1)]).T

    def fit(self, X, y=None):
        self.referencia_ = np.asarray(X, dtype=float).mean(axis=0)
        self.P_ = self._polinomios()
        self.A_ = np.column_stack([self.P_, self.referencia_])
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        coef, *_ = np.linalg.lstsq(self.A_, X.T, rcond=None)   # (k+2, n)
        poly = (self.P_ @ coef[:-1]).T
        b = coef[-1][:, None]
        b = np.where(np.abs(b) < 1e-12, 1.0, b)
        self.b_ultimo_ = b.ravel()
        return (X - poly) / b


# --------------------------------------------------------- suavização e normalização
def suavizar_sg(X, janela=5, grau=2):
    return savgol_filter(X, window_length=janela, polyorder=grau, axis=1)


def normalizar_area(X, wn):
    """Divide cada espectro pela sua área (regra do trapézio)."""
    area = np.trapezoid(X, wn, axis=1)[:, None]
    if np.any(area <= 0):
        raise ValueError(f"{int((area <= 0).sum())} espectro(s) com área <= 0")
    return X / area


def normalizar_l2(X):
    return X / np.linalg.norm(X, axis=1, keepdims=True)


class PorEspectro(BaseEstimator, TransformerMixin):
    """Envolve uma função por espectro (sem estado) para uso dentro de um Pipeline."""

    def __init__(self, func, kwargs=None):
        self.func = func
        self.kwargs = kwargs

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return self.func(np.asarray(X, dtype=float), **(self.kwargs or {}))


# --------------------------------------------------------------- controle de qualidade
def detectar_spikes(X, limiar=7.0):
    """Detecção de raios cósmicos por z-score modificado das primeiras diferenças
    (Whitaker & Hayes, Chemom. Intell. Lab. Syst. 179:82, 2018). Só detecta, não corrige.
    Retorna máscara booleana (n_espectros, n_pontos - 1)."""
    dX = np.diff(X, axis=1)
    med = np.median(dX, axis=1, keepdims=True)
    mad = np.median(np.abs(dX - med), axis=1, keepdims=True)
    z = 0.6745 * (dX - med) / np.where(mad == 0, 1e-12, mad)
    return np.abs(z) > limiar


# ----------------------------------------------------------------------- métricas
def r2_lote(X, grupo, lote):
    """Fração da variância, dentro de cada grupo, explicada pelo lote (0 = sem efeito de lote)."""
    grupo, lote = np.asarray(grupo), np.asarray(lote)
    ss_tot = ss_ent = 0.0
    for g in np.unique(grupo):
        Xg, lg = X[grupo == g], lote[grupo == g]
        mg = Xg.mean(0)
        ss_tot += ((Xg - mg) ** 2).sum()
        for l in np.unique(lg):
            Xl = Xg[lg == l]
            ss_ent += len(Xl) * ((Xl.mean(0) - mg) ** 2).sum()
    return ss_ent / ss_tot


def consistencia(X, grupo, lote):
    """Correlação média de Pearson entre cada espectro e a média do seu (grupo, lote)."""
    chave = pd.Series(np.asarray(grupo)).astype(str) + "|" + pd.Series(np.asarray(lote)).astype(str)
    cors = []
    for k in chave.unique():
        Xk = X[(chave == k).to_numpy()]
        mk = Xk.mean(0)
        cors += [np.corrcoef(x, mk)[0, 1] for x in Xk]
    return float(np.mean(cors))


def fracao_negativa(X):
    """Fração de pontos negativos (indício de linha de base subtraída em excesso)."""
    return float((X < 0).mean())


def ruido_relativo(X):
    """Desvio-padrão do resíduo de alta frequência (x - SG(11,3)) dividido pelo desvio do espectro."""
    res = X - savgol_filter(X, 11, 3, axis=1)
    return float(np.median(res.std(axis=1) / X.std(axis=1)))


def avaliar_lolo(pipeline, X, y, lotes):
    """Validação deixando um lote inteiro de fora. Junta as predições de todos os folds."""
    y = np.asarray(y)
    pred = np.empty_like(y)
    for tr, te in LeaveOneGroupOut().split(X, y, lotes):
        pipeline.fit(X[tr], y[tr])
        pred[te] = pipeline.predict(X[te])
    cm = confusion_matrix(y, pred, labels=CLASSES, normalize="true")
    return balanced_accuracy_score(y, pred), pd.DataFrame(cm, index=CLASSES, columns=CLASSES), pred


# ------------------------------------------------- pipeline fixo, diagnóstico e CSVs (v3, 2026-11-09)
# Linha de base: airPLS λ=1e5 (escolhida no comparativo, versao-09-11/03) + ENVELOPE INFERIOR.
# Motivo do envelope (testes de 2026-11-09): só com airPLS os espectros ficam ~2% do pico abaixo de
# zero sob as bandas de 1200–1500 cm^-1 (nenhum λ entre 1e4 e 1e7 resolve) — o mesmo defeito
# ("não toca o zero") que o orientador apontou na baseline do Jonas. O envelope inferior convexo do
# espectro suavizado (SG 21/2, usado SÓ para estimar o envelope) é subtraído do espectro não suavizado:
# o piso passa a tocar o zero e o espectro muda pouco (correlação >= 0,997).
PIPELINE = {"recorte_cm-1": None, "linha_de_base": "airPLS + envelope inferior", "airpls_lambda": 1e5,
            "airpls_diff_order": 2, "envelope_janela_sg": 21, "suavizacao": None,
            "normalizacao": "area (= 1)", "raios_cosmicos": "nao corrigidos (nenhum detectado)"}
QC_LIMIAR_Z = -5.0


def envelope_inferior(y, wn, janela=PIPELINE["envelope_janela_sg"]):
    """Envelope inferior convexo (cadeia monótona) do espectro suavizado por Savitzky-Golay."""
    s = savgol_filter(y, janela, 2)
    lo = []
    for p in zip(wn, s):
        while len(lo) >= 2 and ((lo[-1][0] - lo[-2][0]) * (p[1] - lo[-2][1])
                                - (lo[-1][1] - lo[-2][1]) * (p[0] - lo[-2][0])) <= 0:
            lo.pop()
        lo.append(p)
    lo = np.array(lo)
    return np.interp(wn, lo[:, 0], lo[:, 1])


def _area(X, wn):
    a = np.trapezoid(X, wn, axis=1)
    return X / np.where(a > 0, a, 1.0)[:, None], a


def preprocessar(X, wn, lam=PIPELINE["airpls_lambda"], diff_order=PIPELINE["airpls_diff_order"], envelope=True):
    """Pipeline fixo para BRUTOS: airPLS -> envelope inferior -> área.
    Retorna (X_proc, linha_de_base_airpls, area_antes_da_normalizacao)."""
    Xc, B = corrigir_airpls(X, lam=lam, diff_order=diff_order)
    if envelope:
        Xc = np.vstack([x - envelope_inferior(x, wn) for x in Xc])
    Xn, area = _area(Xc, wn)
    return Xn, B, area


def retratar_baseline(X, wn):
    """Para espectros cuja linha de base JÁ foi removida por outra pessoa (arquivos do Jonas):
    só o envelope inferior + área (o fundo de fluorescência já não existe; a airPLS seria redundante).
    Validado contra a versão refeita do bruto nos espectros que têm bruto (notebook 02)."""
    Xc = np.vstack([x - envelope_inferior(x, wn) for x in X])
    Xn, area = _area(Xc, wn)
    return Xn, area


def z_robusto(v):
    v = np.asarray(v, dtype=float)
    m = np.median(v)
    s = 1.4826 * np.median(np.abs(v - m))
    return (v - m) / (s if s > 0 else 1e-12)


def controle_qualidade(X_proc, area, linha_base=None, limiar_z=QC_LIMIAR_Z):
    """QC-1 (só quando há linha de base estimada de um BRUTO): linha de base média < 0 = espectro sem
    o fundo de fluorescência -> exclui. QC-2: área <= 0 -> exclui. QC-3: correlação com o espectro
    mediano global ou log(SNR) com z robusto < limiar -> só sinaliza. Não usa rótulos."""
    qc = pd.DataFrame(index=range(len(X_proc)))
    qc["QC1_sem_fundo"] = (linha_base.mean(1) < 0) if linha_base is not None else False
    qc["QC2_area_invalida"] = np.asarray(area) <= 0
    ruido = np.std(X_proc - savgol_filter(X_proc, 11, 3, axis=1), axis=1)
    qc["snr"] = X_proc.max(1) / np.where(ruido > 0, ruido, 1e-12)
    ok = ~(qc["QC1_sem_fundo"] | qc["QC2_area_invalida"]).to_numpy()
    mediano = np.median(X_proc[ok], axis=0)
    qc["corr_mediano"] = [np.corrcoef(x, mediano)[0, 1] for x in X_proc]
    qc["QC3_atipico"] = (z_robusto(qc["corr_mediano"]) < limiar_z) | (z_robusto(np.log(qc["snr"])) < limiar_z)
    mot = []
    for r in qc.itertuples():
        m = []
        if r.QC1_sem_fundo:
            m.append("QC-1: sem fundo de fluorescência (linha de base média < 0)")
        if r.QC2_area_invalida:
            m.append("QC-2: área <= 0")
        mot.append("; ".join(m))
    qc["qc_motivo"] = mot
    qc["qc_status"] = np.where(qc["qc_motivo"] == "", "incluido", "excluido")
    return qc


JANELAS_DIAG = list(range(300, 1801, 100))


def diagnosticar_linha_base(X, wn, janelas=JANELAS_DIAG):
    """O espectro 'toca o zero'? Mede o piso em janelas de 100 cm^-1 no espectro SUAVIZADO (SG 21/2,
    para o ruído não criar negativos falsos), relativo ao máximo. Piso ~ 0: correto; piso < 0:
    linha de base sobrecorrigida; piso > 0 em janela sem bandas: fundo residual."""
    S = savgol_filter(X, 21, 2, axis=1)
    mx = S.max(1)
    lin = {"max": mx, "min_rel": S.min(1) / mx, "frac_neg_1pct": (S < -0.01 * mx[:, None]).mean(1),
           "pos_min": wn[S.argmin(1)]}
    pisos = []
    for a, b in zip(janelas[:-1], janelas[1:]):
        m = (wn >= a) & (wn < b)
        if m.sum() < 3:
            continue
        p = S[:, m].min(1) / mx
        lin[f"piso_{a}_{b}"] = p
        pisos.append(p)
    P = np.vstack(pisos).T
    lin["piso_mediano"] = np.median(P, 1)
    lin["piso_min"] = P.min(1)
    return pd.DataFrame(lin)


def salvar_dados_csv(meta, X, wn, caminho):
    """Uma linha por espectro: metadados + uma coluna por número de onda (3 casas)."""
    cols = [f"{w:.3f}" for w in wn]
    df = pd.concat([meta.reset_index(drop=True), pd.DataFrame(X, columns=cols)], axis=1)
    df.to_csv(caminho, index=False, encoding="utf-8")
    return df


def carregar_dados_csv(caminho, somente_incluidos=True, **filtros):
    """Lê um CSV salvo por ``salvar_dados_csv``. Retorna (meta, X, wn). ``filtros``: coluna=valor
    (ou lista de valores), p. ex. ``versao="J-refeito"``. Colunas de número de onda vazias (bases
    com faixa menor no mesmo CSV) são descartadas."""
    df = pd.read_csv(caminho, encoding="utf-8")
    if somente_incluidos and "qc_status" in df:
        df = df[df["qc_status"] == "incluido"]
    for k, v in filtros.items():
        df = df[df[k].isin(v if isinstance(v, (list, tuple, set)) else [v])]
    df = df.reset_index(drop=True)
    cols = [c for c in df.columns if re.fullmatch(r"\d+\.\d{3}", c)]
    usar = [c for c in cols if df[c].notna().all()]
    return df.drop(columns=cols), df[usar].to_numpy(float), np.array([float(c) for c in usar])
