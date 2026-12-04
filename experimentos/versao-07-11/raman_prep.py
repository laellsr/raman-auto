"""Funções de pré-processamento, controle de qualidade e avaliação para os espectros Raman.

Todas as etapas "por espectro" (recorte, airPLS, Savitzky-Golay, normalização) não usam
informação de outros espectros e podem ser aplicadas antes da validação cruzada.
Etapas que aprendem algo do conjunto de dados (EMSC, PCA, LDA) são transformadores do
scikit-learn e devem ficar dentro de um ``Pipeline`` avaliado por validação cruzada.
"""
from pathlib import Path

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
