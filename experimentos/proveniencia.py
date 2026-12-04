"""Leitura das três pastas de dados, metadados a partir dos nomes e casamento entre pastas.

Pastas (em ``dados_espectros/``):
- ``bruto/``               espectros brutos (contagens), 302,8–1797,1 cm^-1;
- ``baseline_pelo_jonas/`` mesmos espectros com linha de base corrigida pelo Jonas (sobrecorrigida);
- ``usado_pelo_jonas/``    os 99 selecionados pelo Jonas, tratados no LabSpec, 849–1701 cm^-1.

Dois arquivos de pastas diferentes são considerados o MESMO espectro quando: (1) são do mesmo
grupo; (2) têm o mesmo número de aquisição no nome; (3) a correlação da 1ª derivada
(Savitzky-Golay 7/2, na faixa comum) é >= limiar; (4) cada um é o mais parecido do outro.
A 1ª derivada ignora a linha de base, que é justamente o que difere entre as pastas.
A correlação sozinha não basta: espectros diferentes da mesma sessão chegam a ~0,998.
"""
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

GRUPOS = {"Controle": "Controle", "Fenilmercúrio1": "FM1", "Fenilmercúrio2": "FM2"}
PASTA_DO_GRUPO = {g: p for p, g in GRUPOS.items()}
SESSOES = ["dia01", "dia04", "dia09", "dia11", "dia16", "dia18"]


def raiz_dados():
    """Localiza ``dados_espectros/`` a partir de experimentos/ ou da raiz do projeto."""
    for c in (Path("../dados_espectros"), Path("dados_espectros"), Path("../../dados_espectros")):
        if c.exists():
            return c
    raise FileNotFoundError("pasta dados_espectros/ não encontrada")


# ----------------------------------------------------------------------------- nomes
def numero_aquisicao(stem):
    """Número da aquisição no nome. A primeira aquisição de uma série não é numerada pelo
    software (``…Acumulacao__10`` ou ``…_10_1_``) e recebe 0. Sufixos ``diaXX`` (inclusive
    duplicados, como ``dia04dia04``) e ``_`` final são ignorados."""
    s = re.sub(r"(dia\d+)+$", "", stem)
    m = re.search(r"_10_1_(?:_(\d+))?_?$", s)          # séries do tipo "_10_1__n" (e a 1ª, "_10_1_")
    if m:
        return int(m.group(1)) if m.group(1) else 0
    m = re.search(r"_10_(\d+)_?$", s)                   # "_10_n"
    if m:
        return int(m.group(1))
    if re.search(r"(Acumulacao__10|Acc_10)_?$", s):     # primeira da série, sem número
        return 0
    return -1


def sufixo_sessao(stem):
    """Último sufixo ``diaXX`` do nome (``None`` se não houver)."""
    m = re.search(r"(dia\d+)$", stem)
    return m.group(1) if m else None


def padrao_nome(stem):
    if stem.startswith("Ery-001-acq"):
        return "Ery-001-acq", "Ery-001"
    if stem.startswith("ERY 1_"):
        return "ERY 1_", "ERY 1"
    if stem.startswith("ERY2_"):
        return "ERY2_TempoExposicao", "ERY2"
    if stem.startswith("ERY Fenilmercurio_"):
        return "ERY Fenilmercurio_TempoExposicao", "ERY"
    if stem.startswith("ERY fenilmercurio"):
        return "ERY fenilmercurioN_TempoExposicao", "ERY"
    if stem.startswith("ERY_"):
        return "ERY_TempoExposicao", "ERY"
    raise ValueError(f"padrão de nome desconhecido: {stem}")


def serie_do_nome(stem, grupo):
    """Série de aquisição (numeração contínua do software). Com sufixo: a própria sessão do nome;
    sem sufixo: A (``_10_n``), B (``_10_1__n``), Ery001 ou isolado."""
    padrao, amostra = padrao_nome(stem)
    suf = sufixo_sessao(stem)
    if padrao == "ERY 1_":
        return "isolado"
    if padrao == "Ery-001-acq":
        return "Ery001"
    if suf:
        return suf
    s = re.sub(r"_$", "", stem)
    return "B" if re.search(r"_10_1_(_\d+)?$", stem) else "A"


# ----------------------------------------------------------------------------- leitura
def ler_pasta(nome_pasta, raiz=None):
    """Lê todos os .txt de uma pasta de dados. Retorna (meta, X, wn).

    ``meta``: arquivo, caminho, grupo, padrao, amostra, sufixo, serie, numero, lote_nome.
    ``lote_nome`` é a série como os nomes indicam (sessão do sufixo, ou grupo-série sem sufixo),
    antes de qualquer correção.
    """
    raiz = Path(raiz) if raiz else raiz_dados()
    base = raiz / nome_pasta
    linhas, espectros, grade = [], [], None
    for pasta, g in GRUPOS.items():
        for f in sorted((base / pasta).glob("*.txt")):
            d = np.loadtxt(f)
            if d.ndim != 2 or d.shape[1] != 2 or not np.isfinite(d).all():
                raise ValueError(f"arquivo inválido: {f}")
            if grade is None:
                grade = d[:, 0]
            elif len(d) != len(grade) or not np.allclose(d[:, 0], grade):
                raise ValueError(f"grade diferente: {f}")
            padrao, amostra = padrao_nome(f.stem)
            serie = serie_do_nome(f.stem, g)
            suf = sufixo_sessao(f.stem)
            linhas.append(dict(arquivo=f.name, caminho=f"{pasta}/{f.name}", grupo=g, padrao=padrao,
                               amostra=amostra, sufixo=suf, serie=serie, numero=numero_aquisicao(f.stem),
                               lote_nome=suf if suf else f"{g}-{serie}"))
            espectros.append(d[:, 1])
    return pd.DataFrame(linhas), np.vstack(espectros), grade


# ----------------------------------------------------------------------------- casamento
def _deriv_z(X):
    D = savgol_filter(X, 7, 2, deriv=1, axis=1)
    return (D - D.mean(1, keepdims=True)) / D.std(1, keepdims=True)


def casar_espectros(metaA, XA, wnA, metaB, XB, wnB, limiar=0.99):
    """Para cada espectro de A, procura o mesmo espectro em B (critérios no topo do módulo).

    Os dois conjuntos são levados à grade de A na faixa comum (interpolação linear de B).
    Retorna DataFrame alinhado com ``metaA``: idx_B (-1 se não casou), arquivo_B, corr,
    reciproco, mesmo_numero, casou.
    """
    lo, hi = max(wnA.min(), wnB.min()), min(wnA.max(), wnB.max())
    m = (wnA >= lo - 1e-6) & (wnA <= hi + 1e-6)
    w = wnA[m]
    A = XA[:, m]
    B = np.vstack([np.interp(w, wnB, b) for b in XB])
    DA, DB = _deriv_z(A), _deriv_z(B)
    out = pd.DataFrame({"idx_B": -1, "arquivo_B": "", "corr": np.nan, "reciproco": False,
                        "mesmo_numero": False, "casou": False}, index=metaA.index)
    gA, gB = metaA["grupo"].to_numpy(), metaB["grupo"].to_numpy()
    nA, nB = metaA["numero"].to_numpy(), metaB["numero"].to_numpy()
    for g in np.unique(gA):
        ia, ib = np.where(gA == g)[0], np.where(gB == g)[0]
        if len(ib) == 0:
            continue
        C = DA[ia] @ DB[ib].T / len(w)
        melhor = C.argmax(1)
        rec = C.argmax(0)[melhor] == np.arange(len(ia))
        for k, (a, j) in enumerate(zip(ia, melhor)):
            b = ib[j]
            r = C[k, j]
            mn = nA[a] == nB[b]
            ok = bool(rec[k] and mn and r >= limiar)
            out.iloc[a] = [b if ok else -1, metaB["arquivo"].iloc[b] if ok else "", r, bool(rec[k]), bool(mn), ok]
    out["idx_B"] = out["idx_B"].astype(int)
    return out


def maior_corr_entre_diferentes(X):
    """Maior correlação de derivada entre espectros DIFERENTES de um mesmo conjunto."""
    D = _deriv_z(X)
    C = D @ D.T / X.shape[1]
    np.fill_diagonal(C, -1)
    return float(C.max())


def mapa_sessoes(meta, sessao_par):
    """Sessão de cada série (``grupo|amostra|lote_nome``) a partir das sessões dos espectros
    casados em outra pasta (``sessao_par``: Series alinhada a ``meta``, NaN se não casou).

    Regra: se todos os casados da série têm a mesma sessão, a série inteira recebe essa sessão
    (fonte = "baseline"); se nenhum casou, fica o sufixo do nome (fonte = "sufixo do nome") ou
    "desconhecida"; se houver mais de uma sessão, a série fica "ambigua" (não deve ocorrer).
    Retorna (sessao, fonte, tabela_por_serie).
    """
    chave = meta["grupo"] + "|" + meta["amostra"] + "|" + meta["lote_nome"].astype(str)
    sessao = pd.Series(index=meta.index, dtype=object)
    fonte = pd.Series(index=meta.index, dtype=object)
    linhas = []
    for k, idx in chave.groupby(chave).groups.items():
        s = sessao_par.loc[idx].dropna()
        suf = meta.loc[idx, "sufixo"].dropna().unique()
        if s.nunique() == 1:
            v, f = s.iloc[0], "baseline"
        elif s.nunique() > 1:
            v, f = "ambigua", "ambigua"
        elif len(suf) == 1:
            v, f = suf[0], "sufixo do nome"
        else:
            v, f = "desconhecida", "desconhecida"
        sessao.loc[idx], fonte.loc[idx] = v, f
        g, am, ln = k.split("|")
        linhas.append({"grupo": g, "amostra": am, "série (nome)": ln, "espectros": len(idx),
                       "casados": len(s), "sessões dos casados": ", ".join(f"{a} ({b})" for a, b in s.value_counts().items()),
                       "sessão atribuída": v, "fonte": f, "mudou": v != ln})
    return sessao, fonte, pd.DataFrame(linhas).sort_values(["grupo", "série (nome)", "amostra"]).reset_index(drop=True)
