"""Artefatos citados no TCC que não saem diretamente da automação (19/11/2026).

1. experimentos/saidas/sensibilidade_suavizacao_automacao.csv — automação sem suavização
   (raman-auto/saidas_sem_suavizacao, configuração cfgs/fenilmercurio_sem_suavizacao.yaml; na falta dela,
   as saídas anteriores à mudança no commit 9c68ab7) × com suavização (raman-auto/saidas), por base, cenário,
   tarefa e modelo.
1b. experimentos/saidas/comparacao_automacao.csv — automação (brutos, sem dia01) × notebooks 02–03.
2. experimentos/saidas/bandas_tcc.csv — tabela de bandas do capítulo de resultados (Tabela tab:bandas),
   refeita com os espectros suavizados (dados_a2_suavizado.csv, todos os 6 doadores, como no texto):
   medida = máximo em [centro ± 5 cm⁻¹], em ‰ da área; unidade = doador (média por doador × classe);
   Δ% = média das diferenças relativas por doador; teste t pareado nos doadores com correção de Holm.
3. experimentos/saidas/bandas_tcc_normalizacao_pico.csv — a mesma tabela com normalização pelo pico.
4. experimentos/saidas/suavizacao_altura_bandas.csv — altura das bandas no espectro médio, com × sem SG 5/2.
Uso (da raiz do projeto): python experimentos/artefatos_tcc.py
"""
import io
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

RAIZ = Path(__file__).resolve().parents[1]
SAIDAS = RAIZ / "experimentos" / "saidas"
sys.path.insert(0, str(RAIZ / "experimentos"))

# ------------------------------------------------------------------ 1. sensibilidade
SEM = RAIZ / "raman-auto" / "saidas_sem_suavizacao" / "resumo_geral.csv"
if SEM.exists():   # gerado por: (em raman-auto/) python executar.py --config cfgs/fenilmercurio_sem_suavizacao.yaml --saida saidas_sem_suavizacao
    antigo = pd.read_csv(SEM)
else:              # alternativa: as saídas anteriores à mudança, guardadas no histórico do repositório
    antigo = pd.read_csv(io.StringIO(subprocess.run(
        ["git", "show", "9c68ab7:automacao/saidas/resumo_geral.csv"], cwd=RAIZ, capture_output=True,
        text=True, encoding="utf-8", check=True).stdout))
novo = pd.read_csv(RAIZ / "raman-auto" / "saidas" / "resumo_geral.csv")
chave = ["base", "cenário", "tarefa", "modelo"]
s = antigo[chave + ["acurácia balanceada"]].merge(novo[chave + ["acurácia balanceada"]], on=chave,
                                                    suffixes=(" sem suavização", " com suavização"))
s["diferença"] = s["acurácia balanceada com suavização"] - s["acurácia balanceada sem suavização"]
s.round(4).to_csv(SAIDAS / "sensibilidade_suavizacao_automacao.csv", index=False)
print("sensibilidade:", len(s), "linhas", "(fonte:", "saidas_sem_suavizacao" if SEM.exists() else "git 9c68ab7", ")")

# ------------------------------------------- 1b. automação × notebooks 02–03 (base A2, sem dia01)
a = pd.read_csv(RAIZ / "raman-auto" / "saidas" / "brutos" / "resultados.csv")
a = a[a["cenário"] == "sem_dia01"][["tarefa", "modelo", "acurácia balanceada"]]
e = pd.concat([pd.read_csv(SAIDAS / f) for f in ["02_lineares_resultados.csv", "03_nao_lineares_resultados.csv"]])
c = a.merge(e[["tarefa", "modelo", "acurácia balanceada"]], on=["tarefa", "modelo"],
            suffixes=(" (automação)", " (notebooks 02-03)"))
c["diferença"] = c.iloc[:, 2] - c.iloc[:, 3]
c.round(4).to_csv(SAIDAS / "comparacao_automacao.csv", index=False)
print("comparação automação × notebooks:", len(c), "linhas; maior diferença", round(c["diferença"].abs().max(), 3))

# ------------------------------------------------------------------ 2. bandas
import a2  # noqa: E402

meta, X, wn = a2.carregar()
area_pm = X * 1000  # área = 1 → ‰ da área por canal
BANDAS = [("FM1", 1553, "↓"), ("FM2", 1375, "↑"), ("FM2", 1640, "↑")]
linhas = []
for grupo, centro, sentido in BANDAS:
    m = (wn >= centro - 5) & (wn <= centro + 5)
    v = area_pm[:, m].max(1)
    d = pd.DataFrame({"g": meta.grupo, "s": meta.sessao, "v": v}).groupby(["s", "g"]).v.mean().unstack()
    d = d.dropna(subset=["Controle", grupo])
    rel = (d[grupo] - d["Controle"]) / d["Controle"] * 100
    no_sentido = int((rel < 0).sum() if sentido == "↓" else (rel > 0).sum())
    t, p = stats.ttest_rel(d[grupo], d["Controle"])
    linhas.append({"exposição": grupo, "banda (cm⁻¹)": centro, "sentido esperado": sentido,
                   "Δ médio (%)": rel.mean(), "doadores no sentido": f"{no_sentido} de {len(rel)}", "p t pareado": p})
b = pd.DataFrame(linhas)
b["p Holm"] = multipletests(b["p t pareado"], method="holm")[1]
b.round(4).to_csv(SAIDAS / "bandas_tcc.csv", index=False)
print(b.round(4).to_string())

# ------------------------------------------- 3. bandas com normalização pelo pico (frase do capítulo)
pico = X / X.max(1, keepdims=True) * 1000
linhas = []
for grupo, centro, sentido in BANDAS:
    m = (wn >= centro - 5) & (wn <= centro + 5)
    d = pd.DataFrame({"g": meta.grupo, "s": meta.sessao, "v": pico[:, m].max(1)}).groupby(["s", "g"]).v.mean().unstack()
    d = d.dropna(subset=["Controle", grupo])
    rel = (d[grupo] - d["Controle"]) / d["Controle"] * 100
    no_sentido = int((rel < 0).sum() if sentido == "↓" else (rel > 0).sum())
    linhas.append({"exposição": grupo, "banda (cm⁻¹)": centro, "Δ médio (%)": rel.mean(),
                   "doadores no sentido": f"{no_sentido} de {len(rel)}"})
pd.DataFrame(linhas).round(4).to_csv(SAIDAS / "bandas_tcc_normalizacao_pico.csv", index=False)
print(pd.DataFrame(linhas).round(3).to_string())

# ------------------------------- 4. efeito da suavização SG 5/2 na altura das bandas (espectro médio)
from core import config as cfg_auto  # noqa: E402
from core import preprocessamento as pp  # noqa: E402

mb, Xb, wb = a2.ler_brutos()
sem = cfg_auto.mesclar(a2.CFG["preprocessamento"], {"suavizacao": {"ativo": False}})
Xs, ws, _, _ = pp.preprocessar(Xb, wb, sem)
Xc, wc, _, _ = pp.preprocessar(Xb, wb, a2.CFG["preprocessamento"])
linhas = []
for centro in (1375, 1553, 1585, 1640):
    m = (wc >= centro - 5) & (wc <= centro + 5)
    h_sem, h_com = Xs.mean(0)[m].max(), Xc.mean(0)[m].max()
    linhas.append({"banda (cm⁻¹)": centro, "altura sem suavização (‰)": h_sem * 1000,
                   "altura com suavização (‰)": h_com * 1000, "diferença (%)": (h_com - h_sem) / h_sem * 100})
pd.DataFrame(linhas).round(4).to_csv(SAIDAS / "suavizacao_altura_bandas.csv", index=False)
print(pd.DataFrame(linhas).round(3).to_string())
