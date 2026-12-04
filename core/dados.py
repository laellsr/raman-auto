"""Leitura dinâmica de uma base de espectros.

Convenção mínima: uma pasta com UMA SUBPASTA POR CLASSE; cada arquivo é um espectro em duas
colunas (número de onda, intensidade). O grupo independente (doador, sessão, lote) é lido do
nome do arquivo por uma expressão regular, ou de uma subpasta dentro da classe.
"""
import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd


def _ler_espectro(arq):
    """Lê um arquivo de duas colunas, com qualquer separador comum e com ou sem cabeçalho."""
    texto = Path(arq).read_text(encoding="utf-8", errors="ignore")
    linhas = []
    for ln in texto.splitlines():
        ln = ln.strip().replace(";", " ").replace("\t", " ")
        # vírgula: decimal quando a linha não tem ponto (padrão brasileiro); senão, separador de colunas
        ln = ln.replace(",", "." if "." not in ln else " ")
        try:
            v = [float(c) for c in ln.split()]
        except ValueError:
            continue                      # cabeçalho ou linha de texto
        if len(v) >= 2:
            linhas.append(v[:2])
    d = np.asarray(linhas, dtype=float)
    if d.ndim != 2 or len(d) < 10 or not np.isfinite(d).all():
        raise ValueError("não é um espectro de duas colunas")
    d = d[np.argsort(d[:, 0])]
    return d[:, 0], d[:, 1]


def _grupo_do_nome(stem, regex):
    achados = re.findall(regex, stem)
    if not achados:
        return None
    g = achados[-1]
    return g if isinstance(g, str) else next((x for x in g if x), None)


def _classe_referencia(classes, contagem, pedido):
    if pedido != "auto":
        if pedido not in classes:
            raise ValueError(f"classe_referencia '{pedido}' não existe; classes: {classes}")
        return pedido
    for c in classes:
        if re.search(r"contr|ctrl|saud|health|normal|ref", c, re.I):
            return c
    return max(classes, key=lambda c: contagem[c])


def ler_base(pasta, cfg_dados):
    """Descobre classes, grupos e grade espectral. Retorna (meta, X, wn, info).

    meta: arquivo, caminho, classe, grupo.  info: decisões tomadas (para o registro)."""
    pasta = Path(pasta)
    if not pasta.is_dir():
        raise FileNotFoundError(f"pasta de dados não encontrada: {pasta}")
    ext = {e.lower() for e in cfg_dados["extensoes"]}
    rot = cfg_dados.get("rotulos") or {}
    gcfg = cfg_dados["grupo"]
    ignorar = cfg_dados.get("ignorar_regex")
    linhas, espectros, grades, problemas, ignorados = [], [], [], [], []
    subpastas = sorted(p for p in pasta.iterdir() if p.is_dir())
    if not subpastas:
        raise ValueError(f"{pasta}: esperava uma subpasta por classe")
    for sub in subpastas:
        arquivos = sorted(f for f in sub.rglob("*") if f.is_file() and f.suffix.lower() in ext)
        classe = rot.get(sub.name, sub.name)
        for f in arquivos:
            if ignorar and re.search(ignorar, f.name):
                ignorados.append(str(f.relative_to(pasta)))
                continue
            try:
                wn, y = _ler_espectro(f)
            except Exception as e:            # arquivo que não é espectro: registra e segue
                problemas.append({"arquivo": str(f.relative_to(pasta)), "motivo": str(e)})
                continue
            g_nome = _grupo_do_nome(f.stem, gcfg["regex"]) if gcfg["origem"] in ("auto", "nome") else None
            g_sub = f.parent.name if f.parent != sub else None
            linhas.append({"arquivo": f.name, "caminho": str(f.relative_to(pasta)).replace("\\", "/"),
                           "classe": classe, "_g_nome": g_nome, "_g_sub": g_sub})
            espectros.append(y)
            grades.append(wn)
    if not linhas:
        raise ValueError(f"{pasta}: nenhum espectro legível")
    meta = pd.DataFrame(linhas)

    # ------------------------------------------------------------ grupo (doador/sessão)
    origem = gcfg["origem"]
    if origem == "auto":
        if meta["_g_nome"].notna().mean() >= 0.5:
            origem = "nome"
        elif meta["_g_sub"].notna().all():
            origem = "subpasta"
        else:
            origem = "nenhum"
    if origem == "nome":
        meta["grupo"] = meta["_g_nome"].fillna("sem_grupo")
    elif origem == "subpasta":
        meta["grupo"] = meta["_g_sub"].fillna("sem_grupo")
    else:
        meta["grupo"] = None
    meta = meta.drop(columns=["_g_nome", "_g_sub"])

    # ------------------------------------------------------------------ grade comum
    mesma = all(len(g) == len(grades[0]) and np.allclose(g, grades[0], atol=1e-3) for g in grades)
    if mesma:
        wn, X, interpolado = grades[0], np.vstack(espectros), False
    else:                                   # faixas/grades diferentes: interpola na faixa comum
        lo, hi = max(g.min() for g in grades), min(g.max() for g in grades)
        ref = min(grades, key=len)
        wn = ref[(ref >= lo) & (ref <= hi)]
        X = np.vstack([np.interp(wn, g, y) for g, y in zip(grades, espectros)])
        interpolado = True

    classes = sorted(meta["classe"].unique(), key=lambda c: list(meta["classe"]).index(c))
    contagem = meta["classe"].value_counts().to_dict()
    ref_classe = _classe_referencia(classes, contagem, cfg_dados.get("classe_referencia", "auto"))
    classes = [ref_classe] + [c for c in classes if c != ref_classe]
    h = hashlib.sha256()
    for c in meta["caminho"]:
        h.update((pasta / c).read_bytes())
    info = {"pasta": str(pasta), "n_arquivos": len(meta), "classes": classes, "classe_referencia": ref_classe,
            "contagem_por_classe": {c: int(contagem[c]) for c in classes},
            "origem_do_grupo": origem, "grupos": sorted(meta["grupo"].dropna().unique().tolist()) if origem != "nenhum" else [],
            "n_canais": int(len(wn)), "faixa_cm-1": [float(wn.min()), float(wn.max())],
            "passo_mediano_cm-1": float(np.median(np.diff(wn))), "interpolado_para_grade_comum": interpolado,
            "arquivos_ilegiveis": problemas, "arquivos_ignorados": ignorados, "sha256_dos_arquivos": h.hexdigest()}
    return meta, X, wn, info


def tabela_classe_grupo(meta):
    """Contagem de espectros por grupo × classe (com totais)."""
    g = meta["grupo"].fillna("(sem grupo)") if meta["grupo"].notna().any() else pd.Series(["(sem grupo)"] * len(meta))
    return pd.crosstab(g.rename("grupo"), meta["classe"].rename("classe"), margins=True, margins_name="Total")
