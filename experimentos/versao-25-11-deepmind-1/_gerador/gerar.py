"""Gera os notebooks E01–E13 da tarefa T21 (Relatório 1). Regenerar apaga as saídas dos notebooks gerados.

Uso: python gerar.py [E01 E02 ...]   (sem argumentos: todos)
"""
import sys
from pathlib import Path

import nbformat as nbf

DEST = Path(__file__).resolve().parents[1]
A_PREENCHER = "_A preencher após a execução._"


def md(t):
    return nbf.v4.new_markdown_cell(t.strip("\n"))


def code(t):
    return nbf.v4.new_code_cell(t.strip("\n"))


def leitura(como_ler):
    return [md(f"**Como ler:** {como_ler}"), md(f"**O que o resultado mostra (em palavras simples):** {A_PREENCHER}")]


def cabecalho(eid, titulo, tarefas, pergunta, decisao, tempo):
    return md(f"""
# {eid} — {titulo}

**Plano:** `tarefas/21-experimentos.md` · **Alimenta:** {tarefas} · **Tempo estimado:** {tempo}

📌 **Pergunta:** {pergunta}

**Decisão fixada antes de rodar:** {decisao}
""")


SETUP = r'''
%matplotlib inline
import warnings
warnings.filterwarnings("ignore")
from comum import *
import matplotlib.pyplot as plt
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 40)
relogio = cronometro()
'''

GPU = r'''
# GPU primeiro (CUDA se disponível)
import torch
from core import redes as rd
print(rd.descricao_dispositivo())
'''

FIM = [md(f"## Conclusões\n\n{A_PREENCHER}\n\n✅ **Resposta:** {A_PREENCHER}"), code('print("tempo total:", relogio())')]

NB = {}

# ============================================================================ E01
NB["E01-ROAR-KAR-base-completa"] = [
    cabecalho("E01", "ROAR/KAR na base completa e curva de frações", "T17, T18",
              "O retreino (ROAR/KAR) confirma a região 1530–1660 cm⁻¹ também com os seis doadores? Como a confirmação varia com o orçamento de canais?",
              "se, nos três lineares do cenário completo a 20%, o ROAR ficar abaixo de todos os sorteios e o KAR acima de todos, o texto passa a dizer que o retreino confirma a região nos dois cenários.",
              "segundos (só leitura dos CSVs da automação)"),
    code(SETUP),
    md("## 1. Como as frações viram canais e onde entra `separacao_regioes_cm1` (conferência de código)"),
    code(r'''
import inspect
from core import explicabilidade as exp
X, y, g, wn, meta = carregar()
L = exp.largura_em_canais(wn, CFG["explicabilidade"]["largura_janela_cm1"])
print("canais:", X.shape[1], "| largura da janela L =", L, "canais")
orc = pd.DataFrame([{"fração": f, "janelas": exp.n_janelas(f, X.shape[1], L),
                     "canais": exp.n_janelas(f, X.shape[1], L) * L,
                     "% do espectro": 100 * exp.n_janelas(f, X.shape[1], L) * L / X.shape[1]}
                    for f in CFG["retreino"]["fracoes"]])
display(orc.round({"fração": 2, "% do espectro": 1}))
for nome in ["picos", "_top_janelas", "janelas_sorteadas", "_sortear_janelas", "roar_kar", "fidelidade"]:
    src = inspect.getsource(getattr(exp, nome))
    print(f"{nome:18s} usa sep_cm1? {'sep_cm1' in src or 'separacao' in src} | exige distância >= L entre centros? {'>= L' in src or 'L + 1' in src}")
'''),
    *leitura("a tabela converte cada fração em janelas de L canais sem sobreposição; a lista mostra quais funções usam a separação em cm⁻¹ (só a lista de regiões do relatório) e quais usam a separação de L canais (fidelidade, ROAR/KAR e sorteios)."),
    md("## 2. Tabela a 20% nos dois cenários (Tab. B.7)"),
    code(r'''
ARQ = {"Controle × FM1": "Controle-x-FM1", "Controle × FM2": "Controle-x-FM2"}
ref = referencia()
def ler(tipo, cen, tar):
    return pd.read_csv(BRUTOS / f"retreino_{tipo}_{cen}_{ARQ[tar]}.csv")
linhas = []
for tar in ARQ:
    for cen in CENARIOS:
        r, k, f = ler("roar", cen, tar), ler("kar", cen, tar), ler("faixa", cen, tar)
        r20, k20 = r[np.isclose(r["fração removida"], 0.2)], k[np.isclose(k["fração mantida"], 0.2)]
        for m in LINEARES:
            a, b, c = r20[r20.modelo == m].iloc[0], k20[k20.modelo == m].iloc[0], f[f.modelo == m].iloc[0]
            rf = ref[(ref["cenário"] == cen) & (ref.tarefa == tar) & (ref.modelo == m)]["acurácia balanceada"].iloc[0]
            linhas.append({"tarefa": tar, "cenário": cen, "modelo": m, "referência": rf,
                           "ROAR": a["bacc (apontadas)"], "ROAR acaso": a["bacc (acaso, média)"], "ROAR acaso mín": a["bacc (acaso, mín.)"],
                           "ROAR sorteios ≤": a["sorteios com bacc ≤ apontadas"],
                           "KAR": b["bacc (só apontadas)"], "KAR acaso": b["bacc (acaso, média)"], "KAR acaso máx": b["bacc (acaso, máx.)"],
                           "KAR sorteios ≥": b["sorteios com bacc ≥ apontadas"],
                           "sem faixa": c["bacc (sem a faixa)"], "faixa acaso": c["bacc (bloco ao acaso, média)"],
                           "blocos ≤": c["blocos com bacc ≤ faixa"]})
tab20 = pd.DataFrame(linhas)
tab20.to_csv(SAIDA / "E01_roar_kar_20.csv", index=False, encoding="utf-8")
display(fmt(tab20))
'''),
    *leitura("cada linha é um modelo linear num cenário. ROAR baixo e com 0/20 sorteios abaixo dele indica que as regiões apontadas são necessárias. KAR alto e com 0/20 sorteios acima indica que são suficientes. 'sem faixa' é a remoção só de 1530–1660 cm⁻¹."),
    md("## 3. Critério de decisão"),
    code(r'''
fm1 = tab20[tab20.tarefa == "Controle × FM1"].copy()
fm1["ROAR < todos os sorteios"] = fm1["ROAR"] < fm1["ROAR acaso mín"]
fm1["KAR > todos os sorteios"] = fm1["KAR"] > fm1["KAR acaso máx"]
display(fm1[["cenário", "modelo", "ROAR < todos os sorteios", "KAR > todos os sorteios"]])
ok = fm1[fm1["cenário"] == "completo"][["ROAR < todos os sorteios", "KAR > todos os sorteios"]].all().all()
print("Critério atendido no cenário completo (3 lineares):", ok)
'''),
    *leitura("verdadeiro nas duas colunas significa que as regiões apontadas são, ao mesmo tempo, as mais necessárias e suficientes, melhor que qualquer um dos 20 sorteios."),
    md("## 4. Curva por fração"),
    code(r'''
for tar in ARQ:
    fig, ax = plt.subplots(2, 2, figsize=(12, 7), sharey=True)
    for j, cen in enumerate(CENARIOS):
        r, k = ler("roar", cen, tar), ler("kar", cen, tar)
        for m, cor in zip(LINEARES, ["C0", "C1", "C2"]):
            a, b = r[r.modelo == m], k[k.modelo == m]
            ax[0, j].plot(100 * a["fração removida"], a["bacc (apontadas)"], "o-", color=cor, label=f"{m}: apontadas")
            ax[0, j].plot(100 * a["fração removida"], a["bacc (acaso, média)"], "s--", color=cor, alpha=.6, label=f"{m}: acaso (média)")
            ax[1, j].plot(100 * b["fração mantida"], b["bacc (só apontadas)"], "o-", color=cor)
            ax[1, j].plot(100 * b["fração mantida"], b["bacc (acaso, média)"], "s--", color=cor, alpha=.6)
        ax[0, j].set_title(f"ROAR — {cen}"); ax[1, j].set_title(f"KAR — {cen}")
        ax[1, j].set_xlabel("% dos canais removidos (ROAR) / mantidos (KAR)")
    ax[0, 0].set_ylabel("acurácia balanceada"); ax[1, 0].set_ylabel("acurácia balanceada")
    ax[0, 0].legend(fontsize=7, ncol=2)
    fig.suptitle(tar); fig.tight_layout()
    fig.savefig(SAIDA / f"E01_curva_{ARQ[tar]}.png", dpi=150); plt.show()
'''),
    *leitura("linhas cheias = regiões apontadas pela oclusão; tracejadas = média dos sorteios. No ROAR, a linha cheia abaixo da tracejada indica regiões necessárias; no KAR, acima indica regiões suficientes."),
    *FIM,
]

# ============================================================================ E02
NB["E02-Doador1-FM2-agregacao"] = [
    cabecalho("E02", "Doador 1 em FM2 e 3 classes: efeito do teste × efeito do treino; AB agregada × média por doador",
              "T15, T16",
              "Quanto da mudança entre as Tabs. B.2 e B.3 vem de tirar as predições do dia01 do teste (bloco incompleto) e quanto vem de tirá-lo do treino?",
              "se a maior parte do ganho de B.2 para B.3 vier do efeito do teste (A→B), a frase da 5.5 sobre o 'doador de pior desempenho' é corrigida para FM2 como 'bloco incompleto'.",
              "segundos (sem retreino; usa `predicoes.csv`)"),
    code(SETUP),
    md("""## 1. Decomposição em três estados
- **A** — cenário completo, todas as predições (Tab. B.2);
- **B** — cenário completo **sem as predições de teste do dia01** (o modelo de cada outro doador ainda foi treinado com o dia01);
- **C** — cenário sem o dia01 (fora do teste e do treino; Tab. B.3).

Efeito do teste = B − A; efeito do treino = C − B."""),
    code(r'''
pr = pd.read_csv(BRUTOS / "predicoes.csv")
linhas = []
for tar in ["Controle × FM2", "3 classes", "Controle × FM1"]:
    cls = TAREFAS[tar]
    for mod in pr.modelo.unique():
        a = pr[(pr["cenário"] == "completo") & (pr.tarefa == tar) & (pr.modelo == mod)]
        estados = {"A": a, "B": a[a.grupo != "dia01"],
                   "C": pr[(pr["cenário"] == "sem_dia01") & (pr.tarefa == tar) & (pr.modelo == mod)]}
        for e, d in estados.items():
            linhas.append(resumir(d.verdadeira.to_numpy(), d.prevista.to_numpy(), d.grupo.to_numpy(), cls,
                                  tarefa=tar, modelo=mod, estado=e))
dec = pd.DataFrame(linhas)
dec.to_csv(SAIDA / "E02_decomposicao.csv", index=False, encoding="utf-8")
piv = dec.pivot_table(index=["tarefa", "modelo"], columns="estado", values="acurácia balanceada", sort=False)
piv["efeito do teste (B−A)"] = piv["B"] - piv["A"]
piv["efeito do treino (C−B)"] = piv["C"] - piv["B"]
display(fmt(piv))
'''),
    *leitura("em Controle × FM2 e 3 classes, o dia01 não tem FM2, então B tira do teste um bloco incompleto. Em Controle × FM1 (contraste) o dia01 é um doador completo, e B o tira do teste."),
    code(r'''
cols = ["tarefa", "modelo", "estado", "acurácia balanceada", "MCC", "acerto FM2", "doadores acima do acaso"]
display(fmt(dec[dec.tarefa == "Controle × FM2"][cols]))
'''),
    *leitura("acerto FM2 é o mesmo conjunto de 86 espectros em A, B e C. A muda para B só pelo lado do Controle (o dia01 tem 41 Controle e nenhum FM2)."),
    md("## 2. AB agregada × média simples por doador (T16)"),
    code(r'''
ref = referencia()
pg = pd.read_csv(BRUTOS / "resultados_por_grupo.csv")
media = pg.groupby(["cenário", "tarefa", "modelo"])["acurácia balanceada"].mean().rename("média por doador")
comp = ref.set_index(["cenário", "tarefa", "modelo"])[["acurácia balanceada"]].join(media)
comp["diferença (média − agregada)"] = comp["média por doador"] - comp["acurácia balanceada"]
comp.to_csv(SAIDA / "E02_agregada_vs_media.csv", encoding="utf-8")
display(fmt(comp.loc["completo"].loc["Controle × FM1"]))
display(fmt(comp.groupby(level=[0, 1])["diferença (média − agregada)"].describe()[["mean", "min", "max"]]))
display(pd.read_csv(BRUTOS / "contagem_grupo_classe.csv", index_col=0))
'''),
    *leitura("a AB agregada junta todos os espectros e dá mais peso aos doadores com mais espectros; a média por doador dá o mesmo peso a cada doador. A tabela de contagem mostra o desbalanceamento (dia01 com 40 FM1; dia18 com 5 FM2)."),
    *FIM,
]

# ============================================================================ E03
NB["E03-Anti-aprendizado-FM2"] = [
    cabecalho("E03", "Diagnóstico do anti-aprendizado em Controle × FM2", "T19",
              "O desempenho abaixo do acaso em FM2 vem de doadores cuja diferença FM2 − Controle aponta na direção oposta à dos demais?",
              "se os doadores 3 e 6 (dia09 e dia18) tiverem cosseno negativo com a média dos outros e as menores AB, a redação da T19 fica sustentada por números.",
              "segundos"),
    code(SETUP),
    code(r'''
X, y, g, wn, meta = carregar()
FAIXA = (wn >= 1530) & (wn <= 1660)
def deltas(outra, excl=()):
    D = {}
    for d in sorted(set(g)):
        a, b = (g == d) & (y == "Controle"), (g == d) & (y == outra)
        if d not in excl and a.sum() and b.sum():
            D[d] = X[b].mean(0) - X[a].mean(0)
    return D
def cos(u, v):
    return float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))
linhas = []
for tar, outra in [("Controle × FM2", "FM2"), ("Controle × FM1", "FM1")]:
    D = deltas(outra)
    for d in D:
        outros = np.mean([D[e] for e in D if e != d], axis=0)
        linhas.append({"tarefa": tar, "doador": d, "n Controle": int(((g == d) & (y == "Controle")).sum()),
                       f"n outra": int(((g == d) & (y == outra)).sum()),
                       "cos (espectro todo)": cos(D[d], outros), "cos (1530–1660)": cos(D[d][FAIXA], outros[FAIXA]),
                       "norma relativa": float(np.linalg.norm(D[d]) / np.linalg.norm(outros))})
cs = pd.DataFrame(linhas)
cs.to_csv(SAIDA / "E03_cossenos.csv", index=False, encoding="utf-8")
display(fmt(cs))
'''),
    *leitura("cosseno perto de +1 = o doador muda na mesma direção que a média dos outros (o que o modelo aprende sem ele); perto de −1 = direção oposta. Um modelo treinado nos outros tende a errar sistematicamente num doador de cosseno negativo."),
    code(r'''
pg = pd.read_csv(BRUTOS / "resultados_por_grupo.csv")
pg = pg[pg["cenário"] == "completo"].rename(columns={"grupo": "doador"})
M = cs.merge(pg, on=["tarefa", "doador"])
from scipy.stats import spearmanr
res = []
for (tar, mod), d in M.groupby(["tarefa", "modelo"]):
    rho, p = spearmanr(d["cos (espectro todo)"], d["acurácia balanceada"])
    res.append({"tarefa": tar, "modelo": mod, "doadores": len(d), "Spearman ρ": rho, "p": p})
display(fmt(pd.DataFrame(res)))
fig, ax = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
for a, tar in zip(ax, ["Controle × FM2", "Controle × FM1"]):
    for mod in ["PCA-LDA", "PLS-DA", "SVM-RBF", "Deep CNN", "RamanNet"]:
        d = M[(M.tarefa == tar) & (M.modelo == mod)]
        a.plot(d["cos (espectro todo)"], d["acurácia balanceada"], "o", label=mod)
    for _, r in cs[cs.tarefa == tar].iterrows():
        a.annotate(r["doador"], (r["cos (espectro todo)"], 0.05), fontsize=8, ha="center")
    a.axhline(0.5, color="k", lw=.8, ls=":"); a.axvline(0, color="k", lw=.8, ls=":")
    a.set_title(tar); a.set_xlabel("cosseno com a média dos outros doadores")
ax[0].set_ylabel("AB no doador de teste"); ax[0].legend(fontsize=8)
fig.tight_layout(); fig.savefig(SAIDA / "E03_cosseno_vs_ab.png", dpi=150); plt.show()
'''),
    *leitura("cada ponto é um doador de teste para um modelo. Se a correlação for positiva, os doadores que mudam na direção oposta à dos outros são os que ficam abaixo do acaso: anti-aprendizado por heterogeneidade entre doadores, não um defeito da validação."),
    *FIM,
]

# ============================================================================ E04
NB["E04-Teste-do-sinal"] = [
    cabecalho("E04", "Teste do sinal: empates e distribuição nula por doador", "T07",
              "Como os empates AB_d = 1/C são tratados? Sob a hipótese nula, P(AB_d > 1/C) fica perto de 1/2 em cada doador?",
              "se P empírica ≤ 1/2 em todos os doadores, basta a ressalva 'aproximação conservadora'; se algum doador tiver P > 1/2, isso é registrado na 2.6.4.",
              "≈ 5–10 min (embaralhamentos com hiperparâmetros fixos)"),
    code(SETUP),
    md("## 1. Regra do código e empates observados"),
    code(r'''
import inspect
src = inspect.getsource(av.por_grupo)
print([l.strip() for l in src.splitlines() if "acaso" in l and ">" in l])
pg = pd.read_csv(BRUTOS / "resultados_por_grupo.csv")
pg["acaso"] = pg.tarefa.map(lambda t: 1 / len(TAREFAS[t]))
pg["empate"] = np.isclose(pg["acurácia balanceada"], pg["acaso"])
emp = pg[pg.empate]
print(f"empates exatos AB_d = 1/C: {len(emp)} de {len(pg)} pares (cenário × tarefa × modelo × doador)")
display(emp)
'''),
    *leitura("a linha do código mostra se o empate conta como acima do acaso (`>`) ou não. A tabela lista os casos em que um modelo teve AB exatamente igual ao acaso num doador (em geral, quando previu uma única classe)."),
    md("## 2. Distribuição nula por embaralhamento dentro do doador"),
    code(r'''
from sklearn.base import clone
from sklearn.metrics import balanced_accuracy_score
N_PERM = 200
hp = pd.read_csv(BRUTOS / "hiperparametros_escolhidos.csv")
cons = md._construtores(SEMENTE)
def estimador(nome, cen, tar):
    est = cons[nome][1]()
    h = hp[(hp["cenário"] == cen) & (hp.tarefa == tar) & (hp.modelo == nome)]
    if nome == "PCA-LDA":
        est.set_params(pca__n_components=int(h.n_components.mode()[0]))
    if nome == "PLS-DA":
        est.set_params(clf__n_components=int(h.n_components.mode()[0]))
    return est
X, y, g, wn, meta = carregar()
rng = np.random.default_rng(SEMENTE)
linhas = []
for tar in ["Controle × FM1", "Controle × FM2"]:
    Xt, yt, gt = recortar(X, y, g, tar, "completo")
    divs, acaso = divisoes(yt, gt), 1 / len(TAREFAS[tar])
    for nome in LINEARES:
        est = estimador(nome, "completo", tar)
        for p in range(N_PERM):
            yp = yt.copy()
            for d in np.unique(gt):
                m = gt == d
                yp[m] = rng.permutation(yp[m])
            for tr, te in divs:
                if len(np.unique(yp[te])) < 2:
                    continue
                pr = clone(est).fit(Xt[tr], yp[tr]).predict(Xt[te])
                linhas.append({"tarefa": tar, "modelo": nome, "perm": p, "doador": gt[te][0],
                               "AB": balanced_accuracy_score(yp[te], pr), "acaso": acaso})
    print(tar, relogio())
nul = pd.DataFrame(linhas)
nul.to_csv(SAIDA / "E04_nula.csv", index=False, encoding="utf-8")
res = nul.assign(acima=nul.AB > nul.acaso + 1e-12, empate=np.isclose(nul.AB, nul.acaso), abaixo=nul.AB < nul.acaso - 1e-12) \
    .groupby(["tarefa", "modelo", "doador"])[["acima", "empate", "abaixo"]].mean()
display(fmt(res, 3))
print("doadores com P(AB_d > 1/C) > 0,5 sob H0:")
display(res[res.acima > 0.5])
'''),
    *leitura("em cada embaralhamento os rótulos são trocados dentro de cada doador, então não há sinal real. A coluna 'acima' estima P(AB_d > 1/C) sob H0, que o teste do sinal supõe ser 1/2. Valores abaixo de 0,5 tornam o teste conservador; acima de 0,5, otimista."),
    *FIM,
]

# ============================================================================ E05
NB["E05-PLSDA-regra-e-ponderacao"] = [
    cabecalho("E05", "PLS-DA: regra de decisão e ponderação das classes", "T05",
              "A regra de decisão (Ŷ − ȳ) e a falta de ponderação por classe mudam o resultado do PLS-DA?",
              "se a AB mudar ≤ 0,01 entre as variantes, o texto só esclarece a regra; se mudar mais, discutir na 4.5 e considerar a variante como padrão numa versão futura.",
              "≈ 2–5 min"),
    code(SETUP),
    code(r'''
import inspect
print(inspect.getsource(md.PLSDA))
'''),
    *leitura("o código mostra a regra atual: argmax de (Ŷ − ȳ_treino), e o VIP calculado com `x_weights_` (pesos de norma unitária)."),
    code(r'''
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.cross_decomposition import PLSRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import Pipeline

class PLSDAVar(ClassifierMixin, BaseEstimator):
    """modo: centrado (= automação) | bruto (argmax de Ŷ com intercepto) |
    balanceado (reamostra até classes de mesmo tamanho) | lda (LDA de priors iguais sobre os escores PLS)."""
    def __init__(self, n_components=10, modo="centrado"):
        self.n_components, self.modo = n_components, modo
    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        self.classes_ = np.unique(y)
        if self.modo == "balanceado":
            rng = np.random.default_rng(0)
            nmax = max((y == c).sum() for c in self.classes_)
            idx = np.concatenate([np.r_[np.flatnonzero(y == c), rng.choice(np.flatnonzero(y == c), nmax - (y == c).sum())]
                                  for c in self.classes_])
            X, y = X[idx], y[idx]
        Y = (y[:, None] == self.classes_[None]).astype(float)
        self.media_y_ = Y.mean(0)
        self.pls_ = PLSRegression(min(self.n_components, min(X.shape) - 1), scale=False).fit(X, Y)
        if self.modo == "lda":
            k = len(self.classes_)
            self.lda_ = LinearDiscriminantAnalysis(priors=np.full(k, 1 / k)).fit(self.pls_.transform(X), y)
        return self
    def decision_function(self, X):
        if self.modo == "lda":
            return self.lda_.decision_function(self.pls_.transform(X))
        P = self.pls_.predict(X)
        return P if self.modo == "bruto" else P - self.media_y_
    def predict(self, X):
        if self.modo == "lda":
            return self.lda_.predict(self.pls_.transform(X))
        return self.classes_[np.argmax(self.decision_function(X), axis=1)]

X, y, g, wn, meta = carregar()
grade = {"clf__n_components": CFG["modelos"]["grades"]["PLS-DA"]["clf__n_components"]}
linhas = []
for cen in CENARIOS:
    for tar, cls in TAREFAS.items():
        Xt, yt, gt = recortar(X, y, g, tar, cen)
        for modo in ["centrado", "bruto", "balanceado", "lda"]:
            pred, esc = aninhado(Pipeline([("clf", PLSDAVar(modo=modo))]), grade, Xt, yt, gt)
            linhas.append(resumir(yt, pred, gt, cls, cenário=cen, tarefa=tar, modo=modo,
                                  componentes=str([e["clf__n_components"] for e in esc])))
    print(cen, relogio())
res = pd.DataFrame(linhas)
res.to_csv(SAIDA / "E05_plsda_variantes.csv", index=False, encoding="utf-8")
ref = referencia()
ref = ref[ref.modelo == "PLS-DA"].set_index(["cenário", "tarefa"])["acurácia balanceada"].rename("TCC")
piv = res.pivot_table(index=["cenário", "tarefa"], columns="modo", values="acurácia balanceada", sort=False).join(ref)
piv["máx |Δ| vs centrado"] = piv[["bruto", "balanceado", "lda"]].sub(piv["centrado"], axis=0).abs().max(axis=1)
display(fmt(piv, 3))
print("Conferência: 'centrado' reproduz o TCC?", np.allclose(piv["centrado"], piv["TCC"], atol=1e-9))
'''),
    *leitura("'centrado' é a regra da automação e precisa reproduzir exatamente a coluna TCC (conferência). As outras colunas mostram quanto a AB muda com a regra com intercepto, com classes reamostradas para o mesmo tamanho e com uma LDA de priors iguais sobre os escores."),
    *FIM,
]

# ============================================================================ E06
NB["E06-Redes-todos-os-doadores"] = [
    cabecalho("E06", "Redes treinadas com todos os doadores de treino", "T09 (e T02)",
              "As redes ficam atrás dos lineares porque treinam com 3 dos 5 doadores? Retreinar com todos (ou usar um conjunto de redes) muda a conclusão?",
              "se alguma rede ficar a ≤ 0,02 do melhor linear em Controle × FM1 **e** com tantos doadores acima do acaso quanto ele, a conclusão vira 'empate técnico com as redes treinadas com todos os doadores'; caso contrário, mantém-se.",
              "≈ 2–3 h na GPU (2 modos × 3 redes × 3 sementes × 3 tarefas × 2 cenários); salva a cada combinação e retoma de onde parou"),
    code(SETUP),
    code(GPU),
    md("""## Variantes
- **nenhum** (automação, referência): taxa de aprendizado e época escolhidas com 2 doadores de validação; a rede testada é a treinada com os outros 3.
- **todos**: escolhe a taxa e a época ê do mesmo modo e **retreina com todos os doadores de treino por ê épocas**.
- **ensemble**: treina em 3 divisões internas diferentes (rodízio dos doadores de validação) e faz a média das probabilidades."""),
    code(r'''
from sklearn.model_selection import GroupShuffleSplit
import torch.nn as nn
import torch.nn.functional as F

MODOS = ["todos", "ensemble"]
REDES = ["Deep CNN", "SANet", "RamanNet"]
PREPROC = {"com SG": True}   # só a configuração do TCC (o autor dispensou a análise sem suavização)
SEMENTES = CFG["modelos"]["sementes_redes"]
ARQ_RES = SAIDA / "E06_redes.csv"

def treinar_fixo(arq, Xtr, ytr, n_classes, lr, epocas, semente):
    """Igual a rd._treinar, mas sem validação: treina exatamente `epocas` épocas."""
    rd._semente(semente)
    modelo = arq(Xtr.shape[1], n_classes).to(rd.DISPOSITIVO)
    cont = np.bincount(ytr, minlength=n_classes)
    pesos = torch.as_tensor(len(ytr) / (n_classes * np.maximum(cont, 1)), dtype=torch.float32, device=rd.DISPOSITIVO)
    ce = nn.CrossEntropyLoss(weight=pesos)
    opt = torch.optim.Adam(modelo.parameters(), lr=lr, weight_decay=1e-4)
    Xt, yt = rd._tensor(Xtr), torch.as_tensor(ytr, device=rd.DISPOSITIVO)
    gen = torch.Generator(device="cpu").manual_seed(semente)
    for ep in range(epocas):
        modelo.train()
        ordem = torch.randperm(len(yt), generator=gen)
        for i in range(0, len(ordem), rd.LOTE_TREINO):
            idx = ordem[i:i + rd.LOTE_TREINO]
            if len(idx) < 2:
                continue
            opt.zero_grad()
            if getattr(modelo, "usa_triplet", False):
                logits, emb = modelo(Xt[idx], com_embedding=True)
                perda = ce(logits, yt[idx]) + 0.5 * rd._triplet(emb, yt[idx])
            else:
                perda = ce(modelo(Xt[idx]), yt[idx])
            perda.backward(); opt.step()
    return modelo

@torch.no_grad()
def probs(modelo, Z, lote=256):
    modelo.eval()
    return np.concatenate([F.softmax(modelo(rd._tensor(Z[i:i + lote])), 1).cpu().numpy() for i in range(0, len(Z), lote)])

def melhor_lr(arq, Z, yi, tr_in, va_in, C, semente):
    melhor = (-1, None, None, None)
    for lr in rd.GRADE_LR:
        m, b, ep = rd._treinar(arq, Z[tr_in], yi[tr_in], Z[va_in], yi[va_in], C, lr, semente)
        if b > melhor[0]:
            melhor = (b, m, lr, ep)
    return melhor

def validacoes_distintas(yi, gr, C, n=3):
    """Até n divisões internas por doador com conjuntos de validação diferentes e todas as classes dos dois lados."""
    vistos, out = set(), []
    for s in range(500):
        tr, va = next(GroupShuffleSplit(1, test_size=0.25, random_state=s).split(yi, yi, gr))
        chave = tuple(sorted(set(gr[va])))
        if chave in vistos or len(np.unique(yi[tr])) < C or len(np.unique(yi[va])) < C:
            continue
        vistos.add(chave); out.append((tr, va))
        if len(out) == n:
            break
    return out

def avaliar_variante(nome, X, y, gr, classes, divs, semente, modo):
    arq, C = rd.ARQUITETURAS[nome], len(classes)
    mapa = {c: i for i, c in enumerate(classes)}
    yi = np.array([mapa[c] for c in y])
    pred = np.empty(len(y), dtype=object)
    for tr, te in divs:
        if modo == "todos":
            itr, iva, _ = rd._validacao_interna(yi[tr], gr[tr], C, SEMENTE)
            tr_in, va_in = tr[itr], tr[iva]
            mu, dp = X[tr_in].mean(0), X[tr_in].std(0) + 1e-8
            _, m, lr, ep = melhor_lr(arq, (X - mu) / dp, yi, tr_in, va_in, C, semente)
            del m
            mu, dp = X[tr].mean(0), X[tr].std(0) + 1e-8
            Z = (X - mu) / dp
            m = treinar_fixo(arq, Z[tr], yi[tr], C, lr, ep, semente)
            P = probs(m, Z[te])
        else:  # ensemble
            P = 0
            for itr, iva in validacoes_distintas(yi[tr], gr[tr], C):
                tr_in, va_in = tr[itr], tr[iva]
                mu, dp = X[tr_in].mean(0), X[tr_in].std(0) + 1e-8
                Z = (X - mu) / dp
                _, m, lr, ep = melhor_lr(arq, Z, yi, tr_in, va_in, C, semente)
                P = P + probs(m, Z[te])
        pred[te] = np.array(classes, dtype=object)[np.argmax(P, 1)]
        del m
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
    return pred
'''),
    md("## Execução (retoma de onde parou)"),
    code(r'''
feitos = pd.read_csv(ARQ_RES) if ARQ_RES.exists() else pd.DataFrame()
chaves = set(map(tuple, feitos[["pré-proc.", "cenário", "tarefa", "modelo", "modo"]].values)) if len(feitos) else set()
for pp_nome, suav in PREPROC.items():
    X, y, g, wn, meta = carregar(suavizado=suav)
    for cen in CENARIOS:
        for tar, cls in TAREFAS.items():
            Xt, yt, gt = recortar(X, y, g, tar, cen)
            divs = divisoes(yt, gt)
            for nome in REDES:
                for modo in MODOS:
                    if (pp_nome, cen, tar, nome, modo) in chaves:
                        continue
                    ps = [avaliar_variante(nome, Xt, yt, gt, cls, divs, s, modo) for s in SEMENTES]
                    lin = resumir(yt, av.voto(ps), gt, cls, **{"pré-proc.": pp_nome}, cenário=cen, tarefa=tar, modelo=nome, modo=modo)
                    feitos = pd.concat([feitos, pd.DataFrame([lin])], ignore_index=True)
                    feitos.to_csv(ARQ_RES, index=False, encoding="utf-8")
                    print(f"{pp_nome} | {cen} | {tar} | {nome} | {modo}: AB = {lin['acurácia balanceada']:.3f} ({relogio()})")
'''),
    md("## Comparação com a automação (modo 'nenhum') e com o melhor linear"),
    code(r'''
res = pd.read_csv(ARQ_RES)
refs = []
for pp_nome, pasta in {"com SG": BRUTOS}.items():
    pr = pd.read_csv(pasta / "predicoes.csv")
    for (cen, tar, mod), d in pr.groupby(["cenário", "tarefa", "modelo"]):
        refs.append(resumir(d.verdadeira.to_numpy(), d.prevista.to_numpy(), d.grupo.to_numpy(), TAREFAS[tar],
                            **{"pré-proc.": pp_nome}, cenário=cen, tarefa=tar, modelo=mod, modo="nenhum (automação)"))
refs = pd.DataFrame(refs)
tudo = pd.concat([refs[refs.modelo.isin(REDES)], res], ignore_index=True)
piv = tudo.pivot_table(index=["pré-proc.", "cenário", "tarefa", "modelo"], columns="modo", values="acurácia balanceada", sort=False)
lin = refs[refs.modelo.isin(LINEARES)].sort_values("acurácia balanceada").groupby(["pré-proc.", "cenário", "tarefa"]).tail(1) \
    .set_index(["pré-proc.", "cenário", "tarefa"])[["modelo", "acurácia balanceada", "doadores acima do acaso"]]
lin.columns = ["melhor linear", "AB melhor linear", "doadores (linear)"]
display(fmt(piv.join(lin, on=["pré-proc.", "cenário", "tarefa"])))
display(tudo.pivot_table(index=["pré-proc.", "cenário", "tarefa", "modelo"], columns="modo", values="doadores acima do acaso", aggfunc="first", sort=False))
'''),
    *leitura("cada linha é uma rede numa tarefa. Compare as colunas 'todos' e 'ensemble' com 'nenhum (automação)' e com o melhor linear da mesma linha (critério: distância ≤ 0,02 e tantos doadores acima do acaso quanto o linear)."),
    *FIM,
]

# ============================================================================ E07
NB["E07-MLP-protocolo-justo"] = [
    cabecalho("E07", "MLP com protocolo justo", "T09 (e T02)",
              "O MLP fica fraco por causa da parada antecipada por espectro e dos 30 componentes fixos da PCA?",
              "a mesma do E06: se o MLP ficar a ≤ 0,02 do melhor linear em Controle × FM1 e com tantos doadores acima do acaso quanto ele, a conclusão muda; senão, mantém-se sem a ressalva.",
              "≈ 20–40 min (variante D, opcional, multiplica por 3)"),
    code(SETUP),
    md("""## Variantes
- **A — automação** (referência): parada antecipada com 10% dos espectros, PCA = 30, grade de `alpha`.
- **B**: sem parada antecipada, PCA = 30, grade de `alpha`.
- **C**: sem parada antecipada, grade de PCA ∈ {10, 20, 30, 50, 80} × `alpha`.
- **D** (opcional, `RODAR_D = True`): C + camada oculta ∈ {32, 64, 128}."""),
    code(r'''
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
RODAR_D = False
ALPHAS = CFG["modelos"]["grades"]["MLP"]["clf__alpha"]
def mlp(parada):
    return Pipeline([("esc", StandardScaler()), ("pca", md.PCASegura(n_components=30)),
                     ("clf", md.MLPBalanceado(hidden_layer_sizes=(64,), max_iter=2000, early_stopping=parada, random_state=SEMENTE))])
VARIANTES = {"B": (mlp(False), {"clf__alpha": ALPHAS}),
             "C": (mlp(False), {"clf__alpha": ALPHAS, "pca__n_components": [10, 20, 30, 50, 80]})}
if RODAR_D:
    VARIANTES["D"] = (mlp(False), {"clf__alpha": ALPHAS, "pca__n_components": [10, 20, 30, 50, 80],
                                   "clf__hidden_layer_sizes": [(32,), (64,), (128,)]})
X, y, g, wn, meta = carregar()
linhas, escolhas = [], []
for cen in CENARIOS:
    for tar, cls in TAREFAS.items():
        Xt, yt, gt = recortar(X, y, g, tar, cen)
        for v, (pipe, grade) in VARIANTES.items():
            pred, esc = aninhado(pipe, grade, Xt, yt, gt)
            linhas.append(resumir(yt, pred, gt, cls, cenário=cen, tarefa=tar, variante=v))
            escolhas += [{"cenário": cen, "tarefa": tar, "variante": v, "dobra": k, **{p.split("__")[-1]: str(x) for p, x in e.items()}}
                         for k, e in enumerate(esc)]
            print(cen, tar, v, f"AB = {linhas[-1]['acurácia balanceada']:.3f}", relogio())
res = pd.DataFrame(linhas); res.to_csv(SAIDA / "E07_mlp.csv", index=False, encoding="utf-8")
esc = pd.DataFrame(escolhas); esc.to_csv(SAIDA / "E07_mlp_escolhas.csv", index=False, encoding="utf-8")
'''),
    code(r'''
ref = referencia()
a = ref[ref.modelo == "MLP"].assign(variante="A")
tudo = pd.concat([a, res], ignore_index=True)
piv = tudo.pivot_table(index=["cenário", "tarefa"], columns="variante", values="acurácia balanceada", sort=False)
mel = ref[ref.modelo.isin(LINEARES)].sort_values("acurácia balanceada").groupby(["cenário", "tarefa"]).tail(1) \
    .set_index(["cenário", "tarefa"])[["modelo", "acurácia balanceada"]].rename(columns={"modelo": "melhor linear", "acurácia balanceada": "AB linear"})
display(fmt(piv.join(mel)))
display(res[["cenário", "tarefa", "variante", "doadores acima do acaso"]])
display(esc.groupby(["cenário", "tarefa", "variante"]).agg(lambda s: ", ".join(map(str, s))))
'''),
    *leitura("A é o resultado do TCC; B isola o efeito da parada antecipada; C acrescenta a escolha do número de componentes. A última tabela mostra o que a validação interna escolheu em cada dobra (componentes no teto, 80, indicam que a grade poderia subir)."),
    *FIM,
]

# ============================================================================ E08
NB["E08-Grade-PCA-LDA"] = [
    cabecalho("E08", "Grade do PCA-LDA e limite do número de componentes", "T06",
              "A grade do PCA-LDA parando em 80 trunca a escolha? Limitar k a min(n − C, p) muda algo?",
              "se a AB mudar ≤ 0,01 e k deixar de ficar no teto, apenas se documenta; se a AB subir, avaliar mudar a grade padrão (escolha sempre pela validação interna).",
              "≈ 5–15 min"),
    code(SETUP),
    code(r'''
import inspect
print(inspect.getsource(md.PCASegura._limitar))
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline

class PCALimiteNC(PCA):
    """PCA que limita k a min(n − C, p), com C = nº de classes do treino (condição necessária da 2.4.2)."""
    def _limitar(self, X, y):
        n, p = np.asarray(X).shape
        C = len(np.unique(y)) if y is not None else 1
        lim = max(1, min(n - C, p))
        if isinstance(self.n_components, (int, np.integer)) and self.n_components > lim:
            self.n_components = lim
    def fit(self, X, y=None):
        self._limitar(X, y); return super().fit(X, y)
    def fit_transform(self, X, y=None):
        self._limitar(X, y); return super().fit_transform(X, y)

G0 = CFG["modelos"]["grades"]["PCA-LDA"]["pca__n_components"]
GE = G0 + [100, 120, 150]
VAR = {"atual (conferência)": (Pipeline([("pca", md.PCASegura()), ("clf", md.LDAPriorisIguais())]), G0, False),
       "grade estendida": (Pipeline([("pca", md.PCASegura()), ("clf", md.LDAPriorisIguais())]), GE, False),
       "estendida + limite n−C": (Pipeline([("pca", PCALimiteNC()), ("clf", md.LDAPriorisIguais())]), GE, False),
       "atual + ampliação na borda": (Pipeline([("pca", md.PCASegura()), ("clf", md.LDAPriorisIguais())]), G0, True)}
'''),
    code(r'''
X, y, g, wn, meta = carregar()
linhas, escolhas = [], []
for cen in CENARIOS:
    for tar, cls in TAREFAS.items():
        Xt, yt, gt = recortar(X, y, g, tar, cen)
        for v, (pipe, gr, ampliar) in VAR.items():
            grade = {"pca__n_components": list(gr)}
            pred, esc = aninhado(pipe, grade, Xt, yt, gt)
            rod = 0
            while ampliar and rod < CFG["avaliacao"]["max_ampliacoes"]:
                nova, mudou = av.ampliar_grade(grade, av.bordas(grade, esc))
                if not mudou:
                    break
                grade, rod = nova, rod + 1
                pred, esc = aninhado(pipe, grade, Xt, yt, gt)
            ks = [e["pca__n_components"] for e in esc]
            linhas.append(resumir(yt, pred, gt, cls, cenário=cen, tarefa=tar, variante=v,
                                  k=str(ks), **{"no teto": f"{sum(k == max(grade['pca__n_components']) for k in ks)}/{len(ks)}",
                                                "grade final": str(grade["pca__n_components"])}))
        print(cen, tar, relogio())
res = pd.DataFrame(linhas); res.to_csv(SAIDA / "E08_pca_lda.csv", index=False, encoding="utf-8")
ref = referencia(); ref = ref[ref.modelo == "PCA-LDA"].set_index(["cenário", "tarefa"])["acurácia balanceada"].rename("TCC")
piv = res.pivot_table(index=["cenário", "tarefa"], columns="variante", values="acurácia balanceada", sort=False).join(ref)
display(fmt(piv, 3))
print("Conferência: 'atual' reproduz o TCC?", np.allclose(piv["atual (conferência)"], piv["TCC"], atol=1e-9))
display(res[["cenário", "tarefa", "variante", "k", "no teto", "doadores acima do acaso"]])
'''),
    *leitura("a primeira tabela compara a AB das variantes com a do TCC (a variante 'atual' precisa reproduzi-la exatamente). A segunda mostra o k escolhido em cada dobra e quantas vezes ele caiu no maior valor da grade."),
    *FIM,
]

# ============================================================================ E09
NB["E09-QC3-por-dobra"] = [
    cabecalho("E09", "QC-3 com referência estimada só no treino", "T10",
              "Se a exclusão pelo QC-3 for ligada, calcular a mediana e a MAD na base inteira (como hoje) ou só nos doadores de treino muda quais espectros saem e os resultados?",
              "se os conjuntos excluídos diferirem, o texto recomenda a referência no treino quando a exclusão estiver ligada (o padrão continua 'só sinalizar').",
              "≈ 5–10 min (inclui reler e pré-processar os brutos)"),
    code(SETUP),
    code(r'''
from scipy.signal import savgol_filter
from core import dados, preprocessamento as pp
meta, Xb, wnb, info = dados.ler_base(str(PASTA_BRUTOS), CFG["dados"])
Xp, wn, extras, reg = pp.preprocessar(Xb, wnb, CFG["preprocessamento"])
X0, y0, g0, wn0, meta0 = carregar()
print("pré-processamento igual ao da automação?", np.allclose(Xp, X0, atol=1e-6), "| espectros:", len(Xp))
y, g = meta["classe"].to_numpy(), meta["grupo"].to_numpy()
j = min(11, Xp.shape[1] - (1 - Xp.shape[1] % 2))
logsnr = np.log((Xp.max(1) / np.std(Xp - savgol_filter(Xp, j, 3, axis=1), axis=1)).clip(1e-12))

def sinalizar(ref_idx, alvo_idx, lim):
    """Sinaliza `alvo_idx` usando a mediana e a MAD estimadas em `ref_idx`."""
    mediano = np.median(Xp[ref_idx], axis=0)
    corr = np.array([np.corrcoef(x, mediano)[0, 1] for x in Xp])
    def z(v):
        m = np.median(v[ref_idx]); s = 1.4826 * np.median(np.abs(v[ref_idx] - m))
        return (v - m) / (s if s > 0 else 1e-12)
    f = (z(corr) < lim) | (z(logsnr) < lim)
    return set(np.asarray(alvo_idx)[f[alvo_idx]])
'''),
    code(r'''
tudo = np.arange(len(Xp))
LIMIARES = [-5.0, -3.0, -2.0]
lin_sets = []
for lim in LIMIARES:
    glob = sinalizar(tudo, tudo, lim)
    lin_sets.append({"limiar": lim, "sinalizados (global)": len(glob)})
display(pd.DataFrame(lin_sets))
'''),
    *leitura("número de espectros que o QC-3 marcaria com a referência da base inteira, para o limiar padrão (−5) e dois limiares mais rígidos."),
    code(r'''
from sklearn.base import clone
cat = md.catalogo(CFG)
linhas, difs = [], []
for lim in LIMIARES:
    glob = sinalizar(tudo, tudo, lim)
    for cen in CENARIOS:
        for tar, cls in TAREFAS.items():
            m = np.isin(y, cls) & ~np.isin(g, CENARIOS[cen])
            idx = np.flatnonzero(m)
            Xt, yt, gt = Xp[idx], y[idx], g[idx]
            divs = divisoes(yt, gt)
            # referência global: tira os sinalizados dos dois lados
            d_glob = [(tr[~np.isin(idx[tr], list(glob))], te[~np.isin(idx[te], list(glob))]) for tr, te in divs]
            # referência por dobra: estimada só no treino da dobra externa
            d_dob, n_dob = [], set()
            for tr, te in divs:
                fl = sinalizar(idx[tr], idx, lim)
                n_dob |= fl
                d_dob.append((tr[~np.isin(idx[tr], list(fl))], te[~np.isin(idx[te], list(fl))]))
            difs.append({"limiar": lim, "cenário": cen, "tarefa": tar, "global": len(glob & set(idx)), "por dobra (união)": len(n_dob),
                         "só global": len((glob & set(idx)) - n_dob), "só por dobra": len(n_dob - glob)})
            for nome in LINEARES:
                for modo, dv in [("sem exclusão", divs), ("exclusão global", d_glob), ("exclusão por dobra", d_dob)]:
                    pred, _ = av.avaliar_aninhado(cat[nome]["pipeline"], cat[nome]["grade"], Xt, yt, gt, dv, CFG["avaliacao"], SEMENTE)
                    av_idx = np.concatenate([te for _, te in dv])
                    linhas.append(resumir(yt[av_idx], pred[av_idx], gt[av_idx], cls, limiar=lim, cenário=cen, tarefa=tar, modelo=nome, modo=modo))
    print("limiar", lim, relogio())
difs, res = pd.DataFrame(difs), pd.DataFrame(linhas)
res.to_csv(SAIDA / "E09_qc3.csv", index=False, encoding="utf-8")
display(difs)
display(fmt(res.pivot_table(index=["limiar", "cenário", "tarefa", "modelo"], columns="modo", values="acurácia balanceada", sort=False)))
'''),
    *leitura("a primeira tabela compara os conjuntos excluídos pelas duas referências; a segunda, a AB dos lineares sem exclusão, com exclusão global e com exclusão por dobra (sempre avaliada nos espectros que sobraram no teste)."),
    *FIM,
]

# ============================================================================ E10
NB["E10-Linha-de-base-percentil"] = [
    cabecalho("E10", "Heurística da linha de base: mínimo × percentil", "T11",
              "A decisão 'brutos → airPLS' pela razão mín/máx falha com pixel morto ou queda na borda? Um percentil baixo resolve sem mudar a base atual?",
              "se o percentil 1% acertar todos os casos sem mudar a decisão na base atual, ele vira o padrão numa versão posterior ao TCC.",
              "≈ 1 min"),
    code(SETUP),
    code(r'''
from scipy.signal import savgol_filter
from core import dados, preprocessamento as pp
meta, Xb, wnb, info = dados.ler_base(str(PASTA_BRUTOS), CFG["dados"])
Xc, _ = pp.remover_raios_cosmicos(Xb, CFG["preprocessamento"]["raios_cosmicos"]["limiar"])
LIM = CFG["preprocessamento"]["linha_de_base"]["limiar_pedestal"]

def pedestal(X, est="min"):
    j = min(21, X.shape[1] - (1 - X.shape[1] % 2))
    S = savgol_filter(X, j, 2, axis=1)
    lo = S.min(1) if est == "min" else np.percentile(S, float(est[1:]), axis=1)
    return lo / np.where(S.max(1) != 0, S.max(1), 1.0)

print("conferência com a automação:", np.allclose(pedestal(Xc), pp.pedestal_relativo(Xc)))
casos = {"base atual (brutos)": (Xc, "airpls")}
Z = Xc.copy(); Z[:, 200] = 0;                 casos["1 pixel morto (=0)"] = (Z, "airpls")
Z = Xc.copy(); Z[:, 200:205] = 0;             casos["5 pixels mortos"] = (Z, "airpls")
Z = Xc.copy(); Z[:, -3:] = 0;                 casos["queda na borda (3 canais = 0)"] = (Z, "airpls")
Z = Xc.copy(); Z[:, 100] = -Z.max(1);         casos["valor negativo espúrio"] = (Z, "airpls")
X0, *_ = carregar(); casos["já corrigidos (saída da automação)"] = (X0, "nenhuma")
ext = pd.read_csv(RAIZ / "dados_espectros" / "externo_controle_aquecidas" / "externo_302-1797.csv")
casos["externo Controle × Aquecidas (já processado)"] = (ext.iloc[:, 10:].to_numpy(float), "nenhuma")
linhas = []
for nome, (Z, esperado) in casos.items():
    lin = {"caso": nome, "esperado": esperado}
    for est in ["min", "p1", "p5"]:
        ped = float(np.median(pedestal(Z, est)))
        dec = "airpls" if ped > LIM else "nenhuma"
        lin[f"{est}: fundo"] = ped; lin[f"{est}: decisão"] = dec; lin[f"{est}: acerta?"] = dec == esperado
    linhas.append(lin)
res = pd.DataFrame(linhas); res.to_csv(SAIDA / "E10_pedestal.csv", index=False, encoding="utf-8")
display(fmt(res, 3))
'''),
    *leitura("cada linha é um caso; 'fundo' é a mediana da razão (mínimo ou percentil do espectro suavizado)/(máximo). Acima de 5% a automação aplica o airPLS. 'acerta?' compara a decisão com o esperado para o caso."),
    *FIM,
]

# ============================================================================ E11
NB["E11-Modelos-pequenas-amostras"] = [
    cabecalho("E11", "Modelos para amostras pequenas: LightGBM, MiniROCKET e TabPFN", "T02",
              "Paradigmas pensados para poucos dados superam os lineares no mesmo protocolo agrupado por doador?",
              "se algum superar o melhor linear em AB **e** em doadores acima do acaso em Controle × FM1, a conclusão do TCC precisa ser revista; senão, a conclusão passa a citar esses paradigmas como avaliados.",
              "≈ 1–3 h (o LightGBM domina); roda no ambiente separado `C:/Users/lael_/.venvs/tcc-e11` (kernel `tcc-e11`); TabPFN com os pesos abertos do v2"),
    code(SETUP),
    code(GPU),
    code(r'''
import importlib.util as u
import os
disp = {m: u.find_spec(m) is not None for m in ["lightgbm", "aeon", "tabpfn"]}
# Pesos abertos do TabPFN v2 (Hollmann et al., 2025), baixados do Hugging Face sem licença;
# as versões 2.5+ do pacote exigem licença (TABPFN_TOKEN) e não são usadas aqui.
CKPT_V2 = None
if disp["tabpfn"]:
    from huggingface_hub import hf_hub_download
    CKPT_V2 = hf_hub_download("Prior-Labs/TabPFN-v2-clf", "tabpfn-v2-classifier.ckpt")
print(disp)
print("Ambiente separado: C:/Users/lael_/.venvs/tcc-e11 (numpy/scipy próprios; o ambiente principal não muda)")
'''),
    code(r'''
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import RidgeClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
MODELOS = {}
if disp["lightgbm"]:
    from lightgbm import LGBMClassifier
    MODELOS["LightGBM"] = (Pipeline([("clf", LGBMClassifier(class_weight="balanced", random_state=SEMENTE, n_jobs=1, verbose=-1))]),
                           {"clf__num_leaves": [7, 15, 31], "clf__learning_rate": [0.03, 0.1],
                            "clf__n_estimators": [200, 500], "clf__reg_lambda": [0, 1, 10]})
if disp["aeon"]:
    from aeon.transformations.collection.convolution_based import MiniRocket
    class MiniRocketRidge(ClassifierMixin, BaseEstimator):
        def __init__(self, n_kernels=10000, random_state=0):
            self.n_kernels, self.random_state = n_kernels, random_state
        def fit(self, X, y):
            self.t_ = MiniRocket(n_kernels=self.n_kernels, random_state=self.random_state).fit(np.asarray(X)[:, None, :])
            F = self.t_.transform(np.asarray(X)[:, None, :])
            self.esc_ = StandardScaler().fit(F)
            self.clf_ = RidgeClassifierCV(alphas=np.logspace(-3, 3, 10), class_weight="balanced").fit(self.esc_.transform(F), y)
            self.classes_ = self.clf_.classes_
            return self
        def decision_function(self, X):
            return self.clf_.decision_function(self.esc_.transform(self.t_.transform(np.asarray(X)[:, None, :])))
        def predict(self, X):
            return self.clf_.predict(self.esc_.transform(self.t_.transform(np.asarray(X)[:, None, :])))
    MODELOS["MiniROCKET"] = (Pipeline([("clf", MiniRocketRidge(random_state=SEMENTE))]), {})
if disp["tabpfn"]:
    from tabpfn import TabPFNClassifier
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    MODELOS["TabPFN v2"] = (Pipeline([("clf", TabPFNClassifier(model_path=CKPT_V2, device=dev, random_state=SEMENTE))]), {})
    MODELOS["PCA100-TabPFN v2"] = (Pipeline([("pca", md.PCASegura(n_components=100)), ("clf", TabPFNClassifier(model_path=CKPT_V2, device=dev, random_state=SEMENTE))]), {})
print("modelos disponíveis:", list(MODELOS))
'''),
    code(r'''
ARQ_RES = SAIDA / "E11_pequenas_amostras.csv"
feitos = pd.read_csv(ARQ_RES) if ARQ_RES.exists() else pd.DataFrame()
chaves = set(map(tuple, feitos[["cenário", "tarefa", "modelo"]].values)) if len(feitos) else set()
X, y, g, wn, meta = carregar()
for cen in CENARIOS:
    for tar, cls in TAREFAS.items():
        Xt, yt, gt = recortar(X, y, g, tar, cen)
        for nome, (pipe, grade) in MODELOS.items():
            if (cen, tar, nome) in chaves:
                continue
            pred, esc = aninhado(pipe, grade, Xt, yt, gt, n_jobs=1 if "TabPFN" in nome else 4)
            lin = resumir(yt, pred, gt, cls, cenário=cen, tarefa=tar, modelo=nome)
            feitos = pd.concat([feitos, pd.DataFrame([lin])], ignore_index=True)
            feitos.to_csv(ARQ_RES, index=False, encoding="utf-8")
            print(cen, tar, nome, f"AB = {lin['acurácia balanceada']:.3f}", relogio())
'''),
    code(r'''
res = pd.read_csv(ARQ_RES)
ref = referencia()
tudo = pd.concat([ref[ref.modelo.isin(LINEARES + ["SVM-RBF", "Random Forest"])], res], ignore_index=True)
display(fmt(tudo.pivot_table(index="modelo", columns=["cenário", "tarefa"], values="acurácia balanceada", sort=False)))
display(tudo.pivot_table(index="modelo", columns=["cenário", "tarefa"], values="doadores acima do acaso", aggfunc="first", sort=False))
'''),
    *leitura("linhas = modelos (os do TCC e os novos); colunas = cenário × tarefa. Critério: um modelo novo só muda a conclusão se superar o melhor linear em AB e em doadores acima do acaso em Controle × FM1."),
    *FIM,
]

# ============================================================================ E12
NB["E12-Ramos-da-automacao"] = [
    cabecalho("E12", "Exercitar os ramos da automação em bases sintéticas e na base externa", "T12, T11",
              "Os ramos automáticos que a base do TCC nunca acionou (só envelope, grades diferentes, raios cósmicos, exclusões QC-1/QC-2, base sem doador) funcionam sem ajuste manual?",
              "cada ramo que funcionar sem ajuste manual vai para a 3.3 como 'verificado em base sintética' (ou externa); os que falharem viram correção de código e limitação.",
              "≈ 5–10 min (só modelos lineares, sem redes nem explicabilidade)"),
    code(SETUP),
    code(r'''
import json, shutil
from core import pipeline, config as cfmod
BASES = SAIDA / "E12_bases"
shutil.rmtree(BASES, ignore_errors=True)   # OneDrive pode travar pastas; os arquivos são sobrescritos
rng = np.random.default_rng(0)
PICOS = ((1.0, 1000, 8), (0.8, 1375, 10), (1.2, 1585, 12), (0.6, 1640, 9), (0.5, 750, 10))

def espectro(wn, desloc, fundo, rng):
    picos = [(a + (desloc if c == 1375 else 0), c, w) for a, c, w in PICOS]
    s = sum(a * np.exp(-0.5 * ((wn - c) / w) ** 2) for a, c, w in picos)
    return 500 * s * rng.uniform(0.8, 1.2) + fundo * (1 + 0.3 * (wn - wn[0]) / (wn[-1] - wn[0])) + rng.normal(0, 8, len(wn))

def gravar(nome, casos):
    """casos: lista de (classe, arquivo, wn, intensidade)."""
    for classe, arq, wn, I in casos:
        d = BASES / nome / classe; d.mkdir(parents=True, exist_ok=True)
        (d / arq).write_text("\n".join(f"{a:.3f}\t{b:.8g}" for a, b in zip(wn, I)), encoding="utf-8")

def base(nome, fundo=2000, grades=1, cosmicos=0, ruins=0, sem_doador=False, pixel_morto=False):
    casos = []
    for classe, desloc in (("Controle", 0.0), ("Doente", 0.3)):
        for d in range(4):
            for i in range(12):
                wn = np.linspace(600, 1800, 360 if (grades == 1 or i % 2 == 0) else 343)
                I = espectro(wn, desloc, fundo, rng)
                if cosmicos and i < cosmicos:
                    I[rng.integers(20, len(wn) - 20)] += 30 * I.max()
                if pixel_morto:
                    I[150] = 0; I[-3:] = 0
                arq = f"cel{i:02d}.txt" if sem_doador else f"cel{i:02d}_dia{d + 1:02d}.txt"
                casos.append((classe, arq, wn, I))
    for r in range(ruins):                       # QC-1 (fundo negativo) e QC-2 (área ≤ 0)
        wn = np.linspace(600, 1800, 360)
        casos.append(("Controle", f"ruim_neg{r}_dia01.txt", wn, -np.abs(espectro(wn, 0, fundo, rng))))
    gravar(nome, casos)

base("B1_brutos_cosmicos", cosmicos=3)
base("B2_pre_corrigida", fundo=0)
base("B3_grades_diferentes", grades=2)
base("B4_espectros_ruins", ruins=3)
base("B5_pixel_morto", pixel_morto=True)
base("B6_sem_doador", sem_doador=True)
ext = pd.read_csv(RAIZ / "dados_espectros" / "externo_controle_aquecidas" / "externo_302-1797.csv")
wn_ext = ext.columns[10:].astype(float).to_numpy()
gravar("B7_externo_aquecidas", [(r["grupo"], f"esp{i:03d}.txt", wn_ext, r.iloc[10:].to_numpy(float)) for i, r in ext.iterrows()])
ESPERADO = {
    "B1_brutos_cosmicos": "airPLS; raios cósmicos corrigidos > 0",
    "B2_pre_corrigida": "só envelope (fundo ≈ 0)",
    "B3_grades_diferentes": "interpolação para grade comum",
    "B4_espectros_ruins": "3 exclusões (QC-1/QC-2)",
    "B5_pixel_morto": "airPLS (a heurística pelo mínimo pode errar; ver E10)",
    "B6_sem_doador": "sem grupo: validação por espectro, com aviso",
    "B7_externo_aquecidas": "só envelope (já processado); sem doador",
}
print(sorted(p.name for p in BASES.iterdir()))
'''),
    code(r'''
linhas = []
for pasta in sorted(BASES.iterdir()):
    cfg = cfmod.mesclar(cfmod.PADRAO, {"saida": "execucoes", "cenarios": [{"nome": "completo"}],
                                       "modelos": {"nao_lineares": [], "usar_redes_profundas": False},
                                       "explicabilidade": {"ativo": False}, "retreino": {"ativo": False},
                                       "avaliacao": {"bootstrap": 200}})
    cfg["_raiz"] = str(SAIDA / "E12")
    cfg = cfmod.da_base(cfg, {"nome": pasta.name, "pasta": str(pasta)})
    try:
        pipeline.executar_base(cfg)
        r = json.loads((SAIDA / "E12" / "execucoes" / pasta.name / "registro.json").read_text(encoding="utf-8"))
        res = pd.read_csv(SAIDA / "E12" / "execucoes" / pasta.name / "resultados.csv")
        linhas.append({"base": pasta.name, "esperado": ESPERADO[pasta.name],
                       "linha de base": r["preprocessamento"].get("linha_de_base_decisao"),
                       "raios cósmicos": r["preprocessamento"]["raios_cosmicos"],
                       "interpolado": r["dados"]["interpolado_para_grade_comum"],
                       "grupo": r["dados"]["origem_do_grupo"], "excluídos": r["qualidade"]["n_excluidos"],
                       "validação": str(r["cenarios"].get("completo", {}).get("validacao")),
                       "AB (PCA-LDA)": float(res[res.modelo == "PCA-LDA"]["acurácia balanceada"].max()), "erro": ""})
    except Exception as e:
        linhas.append({"base": pasta.name, "esperado": ESPERADO[pasta.name], "erro": repr(e)})
res = pd.DataFrame(linhas); res.to_csv(SAIDA / "E12_ramos.csv", index=False, encoding="utf-8")
display(res)
'''),
    *leitura("cada linha é uma base criada para acionar um ramo. Compare 'esperado' com o que a automação registrou (decisão da linha de base, raios cósmicos corrigidos, interpolação, origem do grupo, exclusões, tipo de validação). 'erro' preenchido indica um ramo que falhou."),
    md("**Base Pré-aquecido bruta (Rocha et al., 2023):** depende de `pendencias_humanas/06-base-pre-aquecido.md`. Com os dados: `python raman-auto/executar.py --dados <pasta> --sem-redes`, sem alterar parâmetros."),
    *FIM,
]

# ============================================================================ E13
NB["E13-ROAR-aninhado"] = [
    cabecalho("E13", "ROAR/KAR com regiões escolhidas sem o doador de teste", "T18",
              "A dependência indireta entre dobras (regiões vindas de modelos que viram o doador de teste) infla o ROAR/KAR?",
              "se a queda do ROAR e o ganho do KAR coincidirem com o E01 (mesmo lado de todos os sorteios), a ressalva vira nota de rodapé; se divergirem, o texto destaca a limitação.",
              "≈ 30–90 min (3 lineares × 2 cenários, 20 sorteios)"),
    code(SETUP),
    code(r'''
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV
from core import explicabilidade as exp
FRAC, N_SORT, TAR = 0.2, 20, "Controle × FM1"
cat = md.catalogo(CFG)
X, y, g, wn, meta = carregar()
L = exp.largura_em_canais(wn, CFG["explicabilidade"]["largura_janela_cm1"])
centros = exp.centros_janela(X.shape[1], L)
FAIXA = (wn >= 1530) & (wn <= 1660)

def perfil_aninhado(pipe, grade, Xo, yo, go, classe_pos):
    """Oclusão (média do treino) em LODO interno só nos doadores de `go` -> perfil médio."""
    perf = []
    for tr, te in av.divisoes_externas(yo, go, CFG["avaliacao"], SEMENTE)[0]:
        if len(np.unique(yo[te])) < 2:
            continue
        busca = GridSearchCV(clone(pipe), grade, cv=av._cv_interna(yo[tr], go[tr], CFG["avaliacao"], SEMENTE),
                             scoring="balanced_accuracy", n_jobs=4).fit(Xo[tr], yo[tr], groups=go[tr])
        perf.append(exp.oclusao(exp.pontuacao(busca.best_estimator_, classe_pos), Xo[tr], Xo[te], yo[te] == classe_pos, L, "media"))
    return np.nanmean(perf, axis=0)
'''),
    code(r'''
linhas = []
for cen in CENARIOS:
    Xt, yt, gt = recortar(X, y, g, TAR, cen)
    divs, pos = divisoes(yt, gt), TAREFAS[TAR][1]
    nj = exp.n_janelas(FRAC, X.shape[1], L)
    for nome in LINEARES:
        pipe, grade = cat[nome]["pipeline"], cat[nome]["grade"]
        mascaras = [exp.canais_das_janelas(centros, exp.janelas_por_ordem(perfil_aninhado(pipe, grade, Xt[tr], yt[tr], gt[tr], pos), nj, L), L, X.shape[1])
                    for tr, te in divs]
        sobre = np.mean([m[FAIXA].sum() / FAIXA.sum() for m in mascaras])
        b_roar, _ = exp.avaliar_mascaras(pipe, grade, Xt, yt, gt, divs, [~m for m in mascaras], CFG["avaliacao"], SEMENTE, pos)
        b_kar, _ = exp.avaliar_mascaras(pipe, grade, Xt, yt, gt, divs, mascaras, CFG["avaliacao"], SEMENTE, pos)
        rng_r, rng_k = np.random.default_rng(SEMENTE), np.random.default_rng(SEMENTE + 1)
        sr = [exp.avaliar_mascaras(pipe, grade, Xt, yt, gt, divs,
                                   [~exp.canais_das_janelas(centros, exp.janelas_sorteadas(rng_r, len(centros), nj, L), L, X.shape[1]) for _ in divs],
                                   CFG["avaliacao"], SEMENTE, pos)[0] for _ in range(N_SORT)]
        sk = [exp.avaliar_mascaras(pipe, grade, Xt, yt, gt, divs,
                                   [exp.canais_das_janelas(centros, exp.janelas_sorteadas(rng_k, len(centros), nj, L), L, X.shape[1]) for _ in divs],
                                   CFG["avaliacao"], SEMENTE, pos)[0] for _ in range(N_SORT)]
        linhas.append({"cenário": cen, "modelo": nome, "ROAR aninhado": b_roar, "ROAR acaso": np.mean(sr), "ROAR sorteios ≤": f"{sum(s <= b_roar for s in sr)}/{N_SORT}",
                       "KAR aninhado": b_kar, "KAR acaso": np.mean(sk), "KAR sorteios ≥": f"{sum(s >= b_kar for s in sk)}/{N_SORT}",
                       "% de 1530–1660 nas regiões": 100 * sobre})
        print(cen, nome, relogio())
res = pd.DataFrame(linhas); res.to_csv(SAIDA / "E13_roar_aninhado.csv", index=False, encoding="utf-8")
e01 = pd.read_csv(SAIDA / "E01_roar_kar_20.csv") if (SAIDA / "E01_roar_kar_20.csv").exists() else None
if e01 is not None:
    e01 = e01[e01.tarefa == TAR][["cenário", "modelo", "ROAR", "KAR"]].rename(columns={"ROAR": "ROAR (automação)", "KAR": "KAR (automação)"})
    res = res.merge(e01, on=["cenário", "modelo"])
display(fmt(res))
'''),
    *leitura("'aninhado' = regiões escolhidas só com modelos que nunca viram o doador de teste. Compare com as colunas da automação (E01): se o ROAR aninhado continuar abaixo de todos os sorteios e o KAR acima, a dependência indireta não inflou o resultado. A última coluna diz quanto da faixa 1530–1660 cm⁻¹ entrou nas regiões escolhidas."),
    *FIM,
]


def main(sel):
    for nome, cells in NB.items():
        if sel and nome.split("-")[0] not in sel:
            continue
        nb = nbf.v4.new_notebook()
        nb["cells"] = cells
        nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
        nbf.write(nb, DEST / f"{nome}.ipynb")
        print("gerado:", nome)


if __name__ == "__main__":
    main(sys.argv[1:])
