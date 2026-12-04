"""Catálogo de modelos, separados por família: lineares e não lineares (clássicos).

Cada modelo é um Pipeline do scikit-learn: tudo que aprende do conjunto (padronização, PCA,
variáveis latentes) é reajustado só com o treino de cada dobra. As redes profundas ficam em `redes.py`.
"""
from pathlib import Path

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight


class PCASegura(PCA):
    """PCA que limita o nº de componentes a min(n_amostras, n_variáveis) − 1 (treinos pequenos)."""

    def _limitar(self, X):
        lim = min(np.asarray(X).shape) - 1
        if isinstance(self.n_components, (int, np.integer)) and self.n_components > lim:
            self.n_components = lim

    def fit(self, X, y=None):
        self._limitar(X)
        return super().fit(X, y)

    def fit_transform(self, X, y=None):
        self._limitar(X)
        return super().fit_transform(X, y)


class PCALimiteNC(PCA):
    """PCA que limita k a min(n − C, p), com C = nº de classes do treino (opção `modelos.pca_limite: "n-C"`; E08).
    O padrão do TCC é `PCASegura` (min(n, p) − 1). Como `PCASegura`, reescreve `n_components` dentro de `fit`;
    o `GridSearchCV` clona o estimador a cada ajuste, então o valor pedido na grade não é perdido."""

    def _limitar(self, X, y):
        n, p = np.asarray(X).shape
        C = len(np.unique(y)) if y is not None else 1
        lim = max(1, min(n - C, p))
        if isinstance(self.n_components, (int, np.integer)) and self.n_components > lim:
            self.n_components = lim

    def fit(self, X, y=None):
        self._limitar(X, y)
        return super().fit(X, y)

    def fit_transform(self, X, y=None):
        self._limitar(X, y)
        return super().fit_transform(X, y)


class LDAPriorisIguais(LinearDiscriminantAnalysis):
    """LDA com probabilidades a priori iguais para todas as classes do treino."""

    def fit(self, X, y):
        k = len(np.unique(y))
        self.priors = np.full(k, 1 / k)
        return super().fit(X, y)


class PLSDA(ClassifierMixin, BaseEstimator):
    """PLS-DA: regressão PLS sobre a matriz indicadora das classes; decisão por argmax de
    (Ŷ − ȳ_treino), o que dá o mesmo peso a todas as classes.

    `regra` (opção `modelos.plsda_regra`; E05): "centrado" (padrão, o do TCC) | "bruto" (argmax de Ŷ, com
    intercepto) | "balanceado" (reamostra o treino até classes de mesmo tamanho) | "lda" (LDA de priors
    iguais sobre os escores PLS). O VIP não depende da regra."""

    def __init__(self, n_components=10, regra="centrado"):
        self.n_components = n_components
        self.regra = regra

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        if self.regra not in ("centrado", "bruto", "balanceado", "lda"):
            raise ValueError(f"plsda_regra desconhecida: {self.regra}")
        self.classes_ = np.unique(y)
        if self.regra == "balanceado":
            rng = np.random.default_rng(0)
            nmax = max((y == c).sum() for c in self.classes_)
            idx = np.concatenate([np.r_[np.flatnonzero(y == c), rng.choice(np.flatnonzero(y == c), nmax - (y == c).sum())]
                                  for c in self.classes_])
            X, y = X[idx], y[idx]
        Y = (y[:, None] == self.classes_[None, :]).astype(float)
        self.media_y_ = Y.mean(axis=0)
        n = min(self.n_components, min(X.shape) - 1)
        self.pls_ = PLSRegression(n_components=n, scale=False).fit(X, Y)
        if self.regra == "lda":
            k = len(self.classes_)
            self.lda_ = LinearDiscriminantAnalysis(priors=np.full(k, 1 / k)).fit(self.pls_.transform(X), y)
        return self

    def decision_function(self, X):
        if self.regra == "lda":
            return self.lda_.decision_function(self.pls_.transform(X))
        P = self.pls_.predict(X)
        return P if self.regra == "bruto" else P - self.media_y_

    def predict(self, X):
        if self.regra == "lda":
            return self.lda_.predict(self.pls_.transform(X))
        return self.classes_[np.argmax(self.decision_function(X), axis=1)]

    def vip(self):
        """Importância da variável na projeção (VIP) de cada canal."""
        t, w, q = self.pls_.x_scores_, self.pls_.x_weights_, self.pls_.y_loadings_
        ss = (t ** 2).sum(0) * (q ** 2).sum(0)
        wn = (w / np.linalg.norm(w, axis=0)) ** 2
        return np.sqrt(w.shape[0] * (wn @ ss) / ss.sum())


class MLPBalanceado(MLPClassifier):
    """MLP com o mesmo peso total para cada classe."""

    def fit(self, X, y, sample_weight=None):
        if self.early_stopping and np.unique(y, return_counts=True)[1].min() < 3:
            self.early_stopping = False
        return super().fit(X, y, sample_weight=compute_sample_weight("balanced", y))


def _tabpfn(semente, tcfg):
    """TabPFN v2 (Hollmann et al., 2025) com os pesos abertos do Hugging Face (E11).

    As versões 2.5+ dos pesos exigem licença (TABPFN_TOKEN); por isso o checkpoint v2 é passado
    explicitamente em `model_path`. `tcfg` = opção `modelos.tabpfn`: {"pesos": caminho local ou
    "repositório:arquivo" do Hugging Face, "dispositivo": auto | cuda | cpu}. Importa só quando usado."""
    try:
        from tabpfn import TabPFNClassifier
    except ImportError as e:
        raise ImportError("TabPFN pedido na configuração, mas o pacote não está instalado: "
                          "pip install tabpfn (ver requirements.txt)") from e
    pesos = str(tcfg.get("pesos", "Prior-Labs/TabPFN-v2-clf:tabpfn-v2-classifier.ckpt"))
    if not Path(pesos).exists():
        from huggingface_hub import hf_hub_download
        repo, _, arq = pesos.partition(":")
        pesos = hf_hub_download(repo, arq)   # baixa uma vez; depois usa o cache local
    disp = tcfg.get("dispositivo", "auto")
    if disp == "auto":
        import torch
        disp = "cuda" if torch.cuda.is_available() else "cpu"
    return TabPFNClassifier(model_path=pesos, device=disp, random_state=semente)


def _construtores(semente, mlp_parada_antecipada=True, plsda_regra="centrado", pca_limite="n-1", tabpfn_cfg=None):
    if pca_limite not in ("n-1", "n-C"):
        raise ValueError(f"pca_limite desconhecido: {pca_limite}; use 'n-1' ou 'n-C'")
    PCA_ = PCASegura if pca_limite == "n-1" else PCALimiteNC   # só o PCA-LDA usa a opção; o MLP mantém o do TCC
    tcfg = tabpfn_cfg or {}
    return {
        # ---------------------------------------------------------------- lineares
        "LDA": ("linear", lambda: Pipeline([
            ("clf", LDAPriorisIguais(solver="lsqr", shrinkage="auto"))])),   # encolhimento de Ledoit-Wolf
        "PCA-LDA": ("linear", lambda: Pipeline([("pca", PCA_()), ("clf", LDAPriorisIguais())])),
        "PLS-DA": ("linear", lambda: Pipeline([("clf", PLSDA(regra=plsda_regra))])),
        # ------------------------------------------------------------ não lineares
        "SVM-RBF": ("não linear", lambda: Pipeline([
            ("esc", StandardScaler()), ("clf", SVC(kernel="rbf", class_weight="balanced"))])),
        "Random Forest": ("não linear", lambda: Pipeline([
            ("clf", RandomForestClassifier(n_estimators=300, class_weight="balanced", n_jobs=1, random_state=semente))])),
        "MLP": ("não linear", lambda: Pipeline([
            ("esc", StandardScaler()), ("pca", PCASegura(n_components=30)),
            ("clf", MLPBalanceado(hidden_layer_sizes=(64,), max_iter=2000, early_stopping=mlp_parada_antecipada,
                                         random_state=semente))])),
        # ------------------------------------- tabulares pré-treinados (opcionais; E11)
        "TabPFN": ("não linear", lambda: Pipeline([("clf", _tabpfn(semente, tcfg))])),
        "PCA-TabPFN": ("não linear", lambda: Pipeline([
            ("pca", PCASegura(n_components=int(tcfg.get("pca_componentes", 100)))), ("clf", _tabpfn(semente, tcfg))])),
    }

# modelos que usam a GPU ou carregam pesos grandes: a busca em grade roda em um processo só
SEQUENCIAIS = {"TabPFN", "PCA-TabPFN"}


def catalogo(cfg):
    """Retorna {nome: {"familia", "pipeline", "grade"}} para os modelos pedidos na configuração."""
    m = cfg["modelos"]
    cons = _construtores(cfg["semente"], bool(m.get("mlp_parada_antecipada", True)),
                         m.get("plsda_regra", "centrado"), m.get("pca_limite", "n-1"), m.get("tabpfn", {}))
    out = {}
    for nome in list(m["lineares"]) + list(m["nao_lineares"]):
        if nome not in cons:
            raise ValueError(f"modelo desconhecido: {nome}; disponíveis: {list(cons)}")
        familia, fazer = cons[nome]
        out[nome] = {"familia": familia, "pipeline": fazer(), "grade": dict(m["grades"].get(nome, {})),
                     "n_jobs": 1 if nome in SEQUENCIAIS else m["n_jobs"]}
    return out
