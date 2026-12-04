"""Modelos, grades de hiperparâmetros e protocolo de avaliação do experimento.

Protocolo (decidido em 2026-11-07, notebooks 3 e 5):
- validação externa deixando um lote inteiro de fora (LeaveOneGroupOut por lote);
- ajuste de hiperparâmetros por validação interna também agrupada por lote (StratifiedGroupKFold desde 2026-11-10;
  antes GroupKFold),
  usando só os lotes de treino de cada fold externo (validação cruzada aninhada);
- todas as classes com o mesmo peso (prioris iguais / class_weight="balanced");
- métrica principal: acurácia balanceada.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, GroupKFold, LeaveOneGroupOut, StratifiedGroupKFold, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight

SEMENTE = 0


class PCASegura(PCA):
    """PCA que limita o nº de componentes a min(n_amostras, n_variáveis) − 1 quando o treino é pequeno
    (bases com poucas amostras por fold). Com dados suficientes, é idêntica ao PCA do scikit-learn."""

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


class LDAPriorisIguais(LinearDiscriminantAnalysis):
    """LDA com probabilidades a priori iguais para todas as classes vistas no treino."""

    def fit(self, X, y):
        self.priors = np.full(len(np.unique(y)), 1 / len(np.unique(y)))
        return super().fit(X, y)


class PLSDA(ClassifierMixin, BaseEstimator):
    """PLS-DA: regressão PLS sobre a codificação one-hot das classes.

    Decisão por argmax de (Ŷ − ȳ_treino): subtrair a média de cada coluna de Y remove o
    termo que favorece as classes mais frequentes (equivalente a prioris iguais).
    """

    def __init__(self, n_components=10):
        self.n_components = n_components

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        Y = (np.asarray(y)[:, None] == self.classes_[None, :]).astype(float)
        self.media_y_ = Y.mean(axis=0)
        # mesmo limite da PCASegura: em folds internos pequenos (base J), n_componentes < nº de amostras
        n = min(self.n_components, min(np.asarray(X).shape) - 1)
        self.pls_ = PLSRegression(n_components=n, scale=False).fit(X, Y)
        return self

    def decision_function(self, X):
        return self.pls_.predict(X) - self.media_y_

    def predict(self, X):
        return self.classes_[np.argmax(self.decision_function(X), axis=1)]


class MLPBalanceado(MLPClassifier):
    """MLPClassifier que pondera as amostras para dar o mesmo peso total a cada classe."""

    def fit(self, X, y, sample_weight=None):
        # A parada antecipada separa 10% do treino de forma estratificada; com uma classe de 1–2
        # amostras (bases pequenas) isso é impossível, então ela é desligada só nesse caso.
        if self.early_stopping and np.unique(y, return_counts=True)[1].min() < 3:
            self.early_stopping = False
        return super().fit(X, y, sample_weight=compute_sample_weight("balanced", y))


# Processos paralelos da busca de hiperparâmetros. Limitado a 4 (não "-1" = todos os núcleos) para não
# esgotar a memória do Windows quando há muitos programas abertos; não altera os resultados.
N_JOBS = int(__import__("os").environ.get("TCC_N_JOBS", "4"))


def definir_modelos():
    """Retorna {nome: (pipeline, grade_de_hiperparâmetros)}. Grades pequenas e fixadas a priori."""
    return {
        "PCA-LDA": (
            Pipeline([("pca", PCASegura()), ("clf", LDAPriorisIguais())]),
            # 30 e 40 acrescentados em 2026-11-10: a grade {5, 10, 20} escolhia sempre o teto (20).
            # Mesma regra: ampliar só quando a escolha da validação interna cai na borda.
            {"pca__n_components": [5, 10, 20, 30, 40]},
        ),
        "PLS-DA": (
            Pipeline([("clf", PLSDA())]),
            {"clf__n_components": [5, 10, 20]},
        ),
        "SVM-RBF": (
            Pipeline([("esc", StandardScaler()), ("clf", SVC(kernel="rbf", class_weight="balanced"))]),
            # γ = 1e-4 e C = 1000 acrescentados em 2026-11-10: a busca escolhia a borda (γ mínimo em 6 de 7
            # rodadas; C máximo em 4 de 7). Regra: a grade só é ampliada quando a escolha da validação
            # interna cai na borda — nunca olhando o desempenho no teste.
            {"clf__C": [1, 10, 100, 1000], "clf__gamma": [1e-4, 5e-4, 2e-3, 1e-2]},
        ),
        "Random Forest": (
            Pipeline([("clf", RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                                     n_jobs=1, random_state=SEMENTE))]),
            {"clf__max_features": ["sqrt", 0.1], "clf__min_samples_leaf": [1, 5]},
        ),
        "Rede neural (MLP)": (
            Pipeline([("esc", StandardScaler()), ("pca", PCASegura(n_components=30)),
                      ("clf", MLPBalanceado(hidden_layer_sizes=(64,), max_iter=2000,
                                            early_stopping=True, random_state=SEMENTE))]),
            {"clf__alpha": [1e-3, 1e-2, 1e-1]},
        ),
    }


def _ajustar(pipeline, grade, X, y, cv_interna, grupos=None):
    busca = GridSearchCV(clone(pipeline), grade, cv=cv_interna, scoring="balanced_accuracy",
                         n_jobs=N_JOBS, error_score="raise")
    busca.fit(X, y, groups=grupos)
    return busca


def avaliar_aninhado(pipeline, grade, X, y, lotes, por_lote=True, n_interno=3):
    """Validação aninhada. por_lote=True: externa deixa um lote de fora e interna é StratifiedGroupKFold
    por lote. por_lote=False: referência otimista, externa e interna estratificadas por espectro.
    Retorna (predições, lista de hiperparâmetros escolhidos por fold)."""
    y = np.asarray(y)
    pred = np.empty_like(y)
    escolhas = []
    if por_lote:
        divisoes = LeaveOneGroupOut().split(X, y, lotes)
    else:
        divisoes = StratifiedKFold(5, shuffle=True, random_state=SEMENTE).split(X, y)
    for tr, te in divisoes:
        if por_lote:
            n_int = min(n_interno, len(np.unique(lotes[tr])))
            # StratifiedGroupKFold: sessões inteiras em cada dobra, mantendo as classes sempre que possível
            # (com GroupKFold, na base J até 8 de 18 dobras internas ficavam sem alguma classe)
            busca = _ajustar(pipeline, grade, X[tr], y[tr], StratifiedGroupKFold(n_int), lotes[tr])
        else:
            busca = _ajustar(pipeline, grade, X[tr], y[tr],
                             StratifiedKFold(n_interno, shuffle=True, random_state=SEMENTE))
        pred[te] = busca.predict(X[te])
        escolhas.append(busca.best_params_)
    return pred, escolhas


def metricas(y, pred, classes):
    rec = confusion_matrix(y, pred, labels=classes, normalize="true").diagonal()
    out = {"acurácia balanceada": balanced_accuracy_score(y, pred),
           "F1 macro": f1_score(y, pred, labels=classes, average="macro")}
    out.update({f"acerto {c}": r for c, r in zip(classes, rec)})
    return out


def matriz_confusao(y, pred, classes):
    return pd.DataFrame(confusion_matrix(y, pred, labels=classes, normalize="true") * 100,
                        index=classes, columns=classes).round(1)


def bootstrap_lotes(y, preds, lotes, referencia, n=2000, semente=SEMENTE):
    """Bootstrap por lote (reamostra lotes inteiros com reposição).

    preds: {modelo: predições}. Retorna IC 95% da acurácia balanceada de cada modelo e da
    diferença para o modelo de referência. Lotes são a unidade independente, não os espectros.
    """
    rng = np.random.default_rng(semente)
    lotes_u = np.unique(lotes)
    idx_lote = {l: np.where(lotes == l)[0] for l in lotes_u}
    nomes = list(preds)
    amostras = {m: [] for m in nomes}
    difs = {m: [] for m in nomes if m != referencia}
    for _ in range(n):
        sorteio = rng.choice(lotes_u, size=len(lotes_u), replace=True)
        idx = np.concatenate([idx_lote[l] for l in sorteio])
        if len(np.unique(y[idx])) < len(np.unique(y)):
            continue  # reamostra sem alguma classe: acurácia balanceada indefinida
        ba = {m: balanced_accuracy_score(y[idx], preds[m][idx]) for m in nomes}
        for m in nomes:
            amostras[m].append(ba[m])
        for m in difs:
            difs[m].append(ba[m] - ba[referencia])
    linhas = []
    for m in nomes:
        a = np.array(amostras[m])
        linha = {"modelo": m, "acurácia balanceada": balanced_accuracy_score(y, preds[m]),
                 "IC95% inf": np.percentile(a, 2.5), "IC95% sup": np.percentile(a, 97.5)}
        if m in difs:
            d = np.array(difs[m])
            linha.update({f"Δ vs {referencia}": linha["acurácia balanceada"] - balanced_accuracy_score(y, preds[referencia]),
                          "Δ IC95% inf": np.percentile(d, 2.5), "Δ IC95% sup": np.percentile(d, 97.5)})
        linhas.append(linha)
    return pd.DataFrame(linhas), len(amostras[nomes[0]])
