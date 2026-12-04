"""Validação externa: aplica um pacote de modelos salvo a uma pasta de espectros nova e escreve um relatório.

Fluxo: lê o pacote -> lê os espectros novos -> interpola cada um para a grade do treino -> mesmo
pré-processamento do treino (decisões automáticas congeladas) -> mesmo controle de qualidade ->
predição de cada modelo -> métricas (se houver rótulos) e comparação com a CV do treino -> relatório.

Rótulos: se alguma subpasta da pasta de dados tiver o nome de uma classe do treino, as subpastas são
tratadas como classes (como no treino). Caso contrário, todos os arquivos são lidos sem rótulo e o
relatório traz só as predições.
"""
import hashlib
import json
import re
import shutil
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from . import avaliacao as av, dados, graficos as gr, persistencia as ps, preprocessamento as pp, relatorio as rel
from .relatorio import _fmt, _tabela

SEM_ROTULO = "(sem rótulo)"


def _log(msg):
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


# --------------------------------------------------------------------------- leitura
def ler_dados_externos(pasta, leitura, classes_treino):
    """Lê os espectros sem juntá-los numa grade (cada um é interpolado depois, direto para a grade do treino).
    Retorna (meta, lista de (wn, y), info)."""
    pasta = Path(pasta)
    if not pasta.is_dir():
        raise FileNotFoundError(f"pasta de dados não encontrada: {pasta}")
    ext = {e.lower() for e in leitura.get("extensoes", [".txt", ".csv", ".dat", ".asc"])}
    rot = leitura.get("rotulos") or {}
    regex = (leitura.get("grupo") or {}).get("regex")
    origem = (leitura.get("grupo") or {}).get("origem", "auto")
    ignorar = leitura.get("ignorar_regex")
    subpastas = sorted(p for p in pasta.iterdir() if p.is_dir())
    rotulado = any(rot.get(s.name, s.name) in classes_treino for s in subpastas)
    linhas, espectros, problemas, ignorados = [], [], [], []
    fontes = [(s, rot.get(s.name, s.name)) for s in subpastas] if rotulado else [(pasta, SEM_ROTULO)]
    for raiz, classe in fontes:
        for f in sorted(f for f in raiz.rglob("*") if f.is_file() and f.suffix.lower() in ext):
            rel_ = str(f.relative_to(pasta)).replace("\\", "/")
            if ignorar and re.search(ignorar, f.name):
                ignorados.append(rel_)
                continue
            try:
                wn, y = dados._ler_espectro(f)
            except Exception as e:
                problemas.append({"arquivo": rel_, "motivo": str(e)})
                continue
            g = dados._grupo_do_nome(f.stem, regex) if (regex and origem in ("auto", "nome")) else None
            if g is None and origem in ("auto", "subpasta") and f.parent != raiz:
                g = f.parent.name
            linhas.append({"arquivo": f.name, "caminho": rel_, "classe": classe, "grupo": g})
            espectros.append((wn, y))
    if not linhas:
        raise ValueError(f"{pasta}: nenhum espectro legível")
    meta = pd.DataFrame(linhas)
    h = hashlib.sha256()
    for c in meta["caminho"]:
        h.update((pasta / c).read_bytes())
    info = {"pasta": str(pasta), "rotulado": rotulado, "n_arquivos": len(meta),
            "contagem_por_classe": {str(k): int(v) for k, v in meta["classe"].value_counts().items()},
            "classes_fora_do_treino": sorted(set(meta["classe"]) - set(classes_treino) - {SEM_ROTULO}),
            "grupos": sorted(meta["grupo"].dropna().astype(str).unique().tolist()),
            "arquivos_ilegiveis": problemas, "arquivos_ignorados": ignorados, "sha256_dos_arquivos": h.hexdigest()}
    return meta, espectros, info


def para_grade_do_treino(espectros, wn_treino, recorte=None):
    """Interpola cada espectro para a grade do treino. Um espectro que não cobre a faixa usada no treino
    (com tolerância de um passo) não é extrapolado: fica marcado em `cobre`."""
    wn_treino = np.asarray(wn_treino, dtype=float)
    usada = wn_treino if not recorte else wn_treino[(wn_treino >= recorte[0]) & (wn_treino <= recorte[1])]
    tol = float(np.median(np.diff(wn_treino)))
    X = np.empty((len(espectros), len(wn_treino)))
    cobre = np.zeros(len(espectros), bool)
    for i, (w, y) in enumerate(espectros):
        cobre[i] = (w.min() <= usada.min() + tol) and (w.max() >= usada.max() - tol)
        X[i] = np.interp(wn_treino, w, y)
    return X, cobre, [float(usada.min()), float(usada.max())]


# ---------------------------------------------------------------------- validação
def _chave(texto):
    """Normaliza nomes para o filtro: 'controle x fm1' casa com 'Controle × FM1'."""
    return " ".join(str(texto).replace("×", "x").replace("_", " ").lower().split())


def _filtrar(modelos, cenarios=None, tarefas=None, nomes=None):
    def ok(valor, filtro):
        return not filtro or _chave(valor) in {_chave(f) for f in filtro}
    return [e for e in modelos if ok(e["cenario"], cenarios) and ok(e["tarefa"], tarefas) and ok(e["modelo"], nomes)]


def _descrever_filtros(modelos, cenarios, tarefas, nomes):
    partes = []
    for rotulo, chave, filtro in (("cenários", "cenario", cenarios), ("tarefas", "tarefa", tarefas),
                                  ("modelos", "modelo", nomes)):
        if filtro:
            disp = sorted({e[chave] for e in modelos})
            partes.append(f"{rotulo} disponíveis: {', '.join(disp)}")
    return "; ".join(partes)


def validar(pasta_pacote, pasta_dados, saida=None, cenarios=None, tarefas=None, modelos=None):
    """Valida os modelos de `pasta_pacote` nos espectros de `pasta_dados`.

    `saida`: pasta onde criar `validacao_<dados>_DD-MM-AAAA_HHhMM/` (padrão: saidas/ ao lado do raman-auto).
    `cenarios`, `tarefas`, `modelos`: listas opcionais para usar só parte do pacote.
    Retorna {"saida": pasta, "metricas": DataFrame, "predicoes": DataFrame}."""
    t_ini = time.time()
    pasta_pacote, pasta_dados = Path(pasta_pacote).resolve(), Path(pasta_dados).resolve()
    man, wn_treino, avisos = ps.carregar_pacote(pasta_pacote)
    _log(f"== Validação: pacote '{pasta_pacote.name}' (base {man['base']}) | dados {pasta_dados}")
    for a in avisos:
        _log(f"   aviso de versão: {a}")
    entradas = _filtrar(man["modelos"], cenarios, tarefas, modelos)
    if not entradas:
        raise ValueError("nenhum modelo do pacote corresponde aos filtros pedidos ("
                         + _descrever_filtros(man["modelos"], cenarios, tarefas, modelos) + ")")

    agora = datetime.now()
    raiz = Path(saida) if saida else Path(__file__).resolve().parents[1] / "saidas"
    out = raiz / f"validacao_{ps._slug(pasta_dados.name)}_{agora:%d-%m-%Y_%Hh%M}"
    k = 2
    while out.exists():
        out = raiz / f"validacao_{ps._slug(pasta_dados.name)}_{agora:%d-%m-%Y_%Hh%M}_{k}"
        k += 1
    fig_dir = out / "figuras"
    fig_dir.mkdir(parents=True)
    try:
        return _validar(man, wn_treino, avisos, entradas, pasta_pacote, pasta_dados, out, fig_dir, agora, t_ini, cenarios, tarefas, modelos)
    except Exception:
        if not any(f.is_file() for f in out.rglob("*")):     # falhou antes de gravar qualquer coisa: não deixa pasta vazia
            shutil.rmtree(out, ignore_errors=True)
        raise


def _validar(man, wn_treino, avisos, entradas, pasta_pacote, pasta_dados, out, fig_dir, agora, t_ini, cenarios, tarefas, modelos):

    # 1. leitura e grade -------------------------------------------------------------
    classes_treino = man["classes"]
    meta, espectros, info = ler_dados_externos(pasta_dados, man["leitura"], classes_treino)
    prep_cfg = man["preprocessamento"]
    X_bruto, cobre, faixa_usada = para_grade_do_treino(espectros, wn_treino, prep_cfg.get("recorte"))
    info["faixa_usada_no_treino_cm-1"] = faixa_usada
    _log(f"   {len(meta)} espectros | rótulos: {'sim' if info['rotulado'] else 'não'} | "
         f"classes: {info['contagem_por_classe']} | grupos: {info['grupos'] or 'nenhum'}")
    if info["classes_fora_do_treino"]:
        _log(f"   classes que não existem no treino (só predição): {info['classes_fora_do_treino']}")
    if not cobre.all():
        _log(f"   {int((~cobre).sum())} espectro(s) não cobrem a faixa do treino ({faixa_usada[0]:.0f}–{faixa_usada[1]:.0f} cm-1): excluídos")
    if not cobre.any():
        raise ValueError(f"nenhum espectro cobre a faixa usada no treino ({faixa_usada[0]:.0f}–{faixa_usada[1]:.0f} cm-1)")

    # 2. pré-processamento congelado e QC -------------------------------------------
    alertas = []
    ped = float(np.median(pp.pedestal_relativo(X_bruto[cobre], prep_cfg["linha_de_base"].get("pedestal_estimador", "min"))))
    lim = prep_cfg["linha_de_base"].get("limiar_pedestal", 0.05)
    metodo = prep_cfg["linha_de_base"]["metodo"]
    if metodo == "airpls" and ped <= lim:
        alertas.append(f"O treino usou airPLS (espectros brutos), mas o fundo mediano destes dados é {ped:.1%} do máximo: "
                       "eles parecem já ter a linha de base removida. As predições podem não ser comparáveis.")
    elif metodo == "nenhuma" and ped > lim:
        alertas.append(f"O treino recebeu espectros com a linha de base já removida, mas o fundo mediano destes dados é "
                       f"{ped:.1%} do máximo (espectros brutos?). As predições podem não ser comparáveis.")
    X_proc, wn, extras, reg_prep = pp.preprocessar(X_bruto[cobre], wn_treino, prep_cfg)
    if len(wn) != man["grade_processada"]["n_canais"]:
        raise RuntimeError(f"grade processada com {len(wn)} canais; o pacote espera {man['grade_processada']['n_canais']}")
    qc = pp.controle_qualidade(X_proc, extras, man["qualidade"])
    meta["qc_status"], meta["qc_motivo"] = "excluido", "faixa espectral não cobre a do treino"
    idx_cobre = np.flatnonzero(cobre)
    meta.loc[idx_cobre, "qc_status"] = qc["qc_status"].to_numpy()
    meta.loc[idx_cobre, "qc_motivo"] = qc["qc_motivo"].to_numpy()
    meta.loc[idx_cobre, "QC3_atipico"] = qc["QC3_atipico"].to_numpy()
    meta.loc[idx_cobre, "snr"] = qc["snr"].to_numpy()

    # similaridade com o treino (fora do domínio?)
    ref = man.get("_referencia")
    if ref is not None and len(ref["mediano"]) == X_proc.shape[1]:
        corr = np.array([np.corrcoef(x, ref["mediano"])[0, 1] for x in X_proc])
        meta.loc[idx_cobre, "corr_mediano_treino"] = corr
        p1 = float(ref["corr_percentis"][0])
        fora = corr < p1
        meta.loc[idx_cobre, "fora_do_dominio"] = fora
        info["similaridade"] = {"corr_mediana_externa": float(np.median(corr)), "corr_p1_treino": p1,
                                "corr_mediana_treino": float(ref["corr_percentis"][2]), "n_fora_do_dominio": int(fora.sum())}
        if fora.mean() > 0.2:
            alertas.append(f"{fora.mean():.0%} dos espectros têm correlação com o espectro mediano do treino abaixo do 1º percentil "
                           f"do próprio treino ({p1:.3f}): os dados parecem diferentes dos de treino (outro equipamento, "
                           "protocolo ou amostra?).")
    meta.to_csv(out / "inventario.csv", index=False, encoding="utf-8")
    meta[meta["qc_status"] == "excluido"].to_csv(out / "exclusoes.csv", index=False, encoding="utf-8")
    inc_local = (qc["qc_status"] == "incluido").to_numpy()
    X = X_proc[inc_local]
    m_inc = meta.iloc[idx_cobre[inc_local]].reset_index(drop=True)
    y = m_inc["classe"].to_numpy()
    g = m_inc["grupo"].to_numpy(dtype=object)
    g = None if pd.isna(g).all() else np.array([str(v) if v is not None and not pd.isna(v) else "sem_grupo" for v in g], dtype=object)
    _log(f"   pré-processamento do treino aplicado ({metodo}) | QC: {int((meta['qc_status'] == 'excluido').sum())} excluídos")
    for a in alertas:
        _log(f"   ALERTA: {a}")
    if not len(X):
        motivo = meta["qc_motivo"].replace("", np.nan).dropna().value_counts()
        raise ValueError("todos os espectros foram excluídos pelo controle de qualidade"
                         + (f" (motivo mais comum: {motivo.index[0]})" if len(motivo) else "")
                         + (f". {alertas[0]}" if alertas else "") + f" Lista em {out / 'inventario.csv'}")
    figs = {"medios": None}
    if len(X):
        figs["medios"] = gr.espectros_medios(X, wn, y, list(dict.fromkeys(y)), fig_dir / "espectros_medios.png")

    # 3. predições e métricas ---------------------------------------------------------
    linhas, lin_grupo, preds_df, figs_c = [], [], [], {}
    bootstrap, semente = man["avaliacao"]["bootstrap"], man["semente"]
    teste_sinais = man["avaliacao"].get("teste_sinais", "estrito")
    por_ct, avisadas = {}, set()
    for e in entradas:
        por_ct.setdefault((e["cenario"], e["tarefa"]), []).append(e)
    for (cnome, tnome), ents in por_ct.items():
        tcls = ents[0]["classes"]
        acaso = 1 / len(tcls)
        cms, bacc, tab_g = {}, {}, {}
        for e in ents:
            t0 = time.time()
            prever = ps.carregar_modelo(pasta_pacote, e)
            pred = prever(X)
            preds_df.append(pd.DataFrame({"cenário": cnome, "tarefa": tnome, "modelo": e["modelo"], "caminho": m_inc["caminho"],
                                          "grupo": g if g is not None else "", "verdadeira": y, "prevista": pred}))
            cv = e.get("cv", {})
            lin = {"cenário": cnome, "tarefa": tnome, "modelo": e["modelo"], "família": e["familia"], "acaso": acaso,
                   "AB CV": cv.get("acurácia balanceada", np.nan), "IC CV inf": cv.get("IC95% inf", np.nan),
                   "IC CV sup": cv.get("IC95% sup", np.nan)}
            msk = np.isin(y, tcls)
            if info["rotulado"] and msk.any():
                yt, pt = y[msk], pred[msk]
                gt = None if g is None else g[msk]
                agrup = gt is not None and len(np.unique(gt)) >= 2
                mt = av.metricas(yt, pt, tcls)
                lo, hi = av.bootstrap_grupos(yt, pt, gt if agrup else None, bootstrap, semente)
                vals, sinais = av.por_grupo(yt, pt, gt if agrup else None, tcls, teste_sinais)
                faltam = [c for c in tcls if c not in set(yt)]
                if faltam and (tnome, tuple(faltam)) not in avisadas:
                    avisadas.add((tnome, tuple(faltam)))
                    alertas.append(f"Na tarefa {tnome}, os dados externos não têm espectros de {', '.join(map(str, faltam))}: "
                                   "a acurácia balanceada vira a taxa de acerto das classes presentes e não é comparável à da CV.")
                    _log(f"   ALERTA: {alertas[-1]}")
                lin.update({"n": int(msk.sum()), "classes presentes": len(np.unique(yt)), "AB externa": mt["acurácia balanceada"],
                            "IC externa inf": lo, "IC externa sup": hi,
                            "diferença (externa − CV)": mt["acurácia balanceada"] - lin["AB CV"],
                            **{k: v for k, v in mt.items() if k != "acurácia balanceada"}, **(sinais or {})})
                cms[e["modelo"]] = confusion_matrix(yt, pt, labels=tcls)
                bacc[e["modelo"]] = mt["acurácia balanceada"]
                tab_g[e["modelo"]] = vals
                for gg, v in vals.items():
                    lin_grupo.append({"cenário": cnome, "tarefa": tnome, "modelo": e["modelo"], "grupo": gg, "acurácia balanceada": v})
                _log(f"   [{cnome}] {tnome:22s}  {e['modelo']:14s} AB externa = {mt['acurácia balanceada']:.3f} "
                     f"(CV {lin['AB CV']:.3f}; {time.time() - t0:.0f} s)")
            else:
                lin.update({"n": int(len(pred)), **{f"previstos {c}": float(np.mean(pred == c)) for c in tcls}})
                _log(f"   [{cnome}] {tnome:22s}  {e['modelo']:14s} predições: "
                     + ", ".join(f"{c} {np.mean(pred == c):.0%}" for c in tcls) + f" ({time.time() - t0:.0f} s)")
            linhas.append(lin)
            del prever
        fc = figs_c.setdefault(cnome, {})
        if cms:
            fc.setdefault("confusao", {})[tnome] = gr.matrizes_confusao(
                cms, tcls, f"{tnome} — dados externos (cenário: {cnome})", fig_dir / gr.nome_arquivo("confusao", cnome, tnome), bacc=bacc)
            tg = pd.DataFrame(tab_g).T
            if tg.shape[1] >= 2:
                fc.setdefault("por_grupo", {})[tnome] = gr.por_grupo(
                    tg, acaso, f"{tnome} — acurácia balanceada por doador externo ({cnome})", fig_dir / gr.nome_arquivo("por_grupo", cnome, tnome))

    res = pd.DataFrame(linhas)
    res.to_csv(out / "metricas.csv", index=False, encoding="utf-8")
    pred_all = pd.concat(preds_df, ignore_index=True) if preds_df else pd.DataFrame()
    pred_all.to_csv(out / "predicoes.csv", index=False, encoding="utf-8")
    if lin_grupo:
        pd.DataFrame(lin_grupo).to_csv(out / "metricas_por_grupo.csv", index=False, encoding="utf-8")
    for cnome in figs_c:
        rc = res[res["cenário"] == cnome]
        if "AB externa" in rc and rc["AB externa"].notna().any():
            figs_c[cnome]["comparacao"] = gr.cv_vs_externo(
                rc[rc["AB externa"].notna()], f"CV do treino × dados externos (cenário: {cnome}; barra: IC 95%)",
                fig_dir / gr.nome_arquivo("cv_vs_externo", cnome))
        elif not info["rotulado"]:
            for tnome in rc["tarefa"].unique():
                rt = rc[rc["tarefa"] == tnome].set_index("modelo")
                tcls = next(e["classes"] for e in entradas if e["cenario"] == cnome and e["tarefa"] == tnome)
                tab = rt[[f"previstos {c}" for c in tcls]].rename(columns=lambda c: c.replace("previstos ", ""))
                figs_c[cnome].setdefault("proporcoes", {})[tnome] = gr.proporcao_predicoes(
                    tab, tcls, f"{tnome} — classe prevista ({cnome})", fig_dir / gr.nome_arquivo("proporcoes", cnome, tnome))

    # 4. registro e relatório ---------------------------------------------------------
    from .pipeline import _json, _versoes
    reg = {"executado_em": agora.isoformat(timespec="seconds"), "pacote": str(pasta_pacote), "pacote_base": man["base"],
           "pacote_criado_em": man["criado_em"], "dados": info, "preprocessamento": reg_prep, "pedestal_mediano": ped,
           "n_excluidos": int((meta["qc_status"] == "excluido").sum()), "n_incluidos": int(len(X)),
           "filtros": {"cenarios": cenarios, "tarefas": tarefas, "modelos": modelos},
           "avisos_de_versao": avisos, "alertas": alertas, "versoes": _versoes(), "tempo_total_s": time.time() - t_ini}
    _json(reg, out / "registro.json")
    _escrever_relatorio(out, reg, man, meta, res, figs, figs_c)
    _log(f"== Validação concluída em {reg['tempo_total_s']:.0f} s -> {out}")
    return {"saida": out, "metricas": res, "predicoes": pred_all}


# ----------------------------------------------------------------------- relatório
def _fmt_suav(sv):
    return f"Savitzky-Golay, janela {sv['janela']}, grau {sv['grau']}" if isinstance(sv, dict) else str(sv)


def _escrever_relatorio(out, reg, man, meta, res, figs, figs_c):
    d = reg["dados"]
    L = [f"# Validação externa — {Path(d['pasta']).name}", "",
         f"Gerado em {reg['executado_em']} pelo raman_auto {reg['versoes']['raman_auto']} com o pacote de modelos "
         f"`{Path(reg['pacote']).name}` (base de treino **{man['base']}**, salvo em {man['criado_em']}).", ""]
    for a in reg["avisos_de_versao"]:
        L += [f"> **Versão diferente da do treino:** {a}. Os modelos podem se comportar de forma ligeiramente diferente.", ""]
    for a in reg["alertas"]:
        L += [f"> **Alerta:** {a}", ""]
    if not d["rotulado"]:
        L += ["> **Dados sem rótulo:** nenhuma subpasta tem o nome de uma classe do treino "
              f"({', '.join(man['classes'])}). O relatório traz só as predições, sem acurácia.", ""]
    elif len(d["grupos"]) < 2:
        L += ["> **Sem grupos:** os dados externos não têm doadores/sessões identificados; o IC 95% reamostra "
              "espectros, não doadores, e tende a ser estreito demais.", ""]
    elif len(d["grupos"]) < 3:
        L += [f"> **Poucos grupos:** só {len(d['grupos'])} doadores/sessões externos ({', '.join(d['grupos'])}). O IC 95% "
              "reamostra doadores e, com tão poucos, fica instável (pode nem conter a própria estimativa); leia o "
              "desempenho por doador.", ""]

    # resumo
    L += ["## Resumo", ""]
    if d["rotulado"] and "AB externa" in res and res["AB externa"].notna().any():
        r = res[res["AB externa"].notna()]
        for (cnome, tnome), rt in r.groupby(["cenário", "tarefa"], sort=False):
            b = rt.loc[rt["AB externa"].idxmax()]
            L.append(f"- **{tnome}** ({cnome}): melhor modelo nos dados externos = {b['modelo']}, acurácia balanceada "
                     f"{_fmt(float(b['AB externa']))} ({rel._fmt_ic(b['IC externa inf'], b['IC externa sup'])}); na CV do treino, "
                     f"{_fmt(float(b['AB CV']))}. Diferença média (externa − CV) entre os modelos: "
                     f"{_fmt(float(rt['diferença (externa − CV)'].mean()))}.")
        L += ["", "Como ler: a CV do treino estima o desempenho em doadores novos **da mesma origem** dos dados de treino. "
              "Se a acurácia externa cair bem abaixo do IC da CV, os dados novos diferem dos de treino (equipamento, protocolo, "
              "população) ou os modelos aprenderam algo específico do treino.", ""]
    else:
        L += [f"- {reg['n_incluidos']} espectros classificados por {res['modelo'].nunique()} modelo(s); "
              "proporção prevista de cada classe na seção 3.", ""]

    L += ["## 1. Pacote de modelos", "",
          f"- Pasta: {reg['pacote']}",
          f"- Base de treino: {man['base']} ({man['dados_treino']['n_arquivos']} espectros; classes: "
          + ", ".join(f"{c} ({n})" for c, n in man["dados_treino"]["contagem_por_classe"].items()) + ")",
          f"- Doadores/sessões do treino: {', '.join(man['dados_treino']['grupos']) or 'nenhum'}",
          f"- Modelos usados: {res['modelo'].nunique()} | cenários: {', '.join(res['cenário'].unique())} | tarefas: {', '.join(res['tarefa'].unique())}",
          "", "## 2. Dados externos", "",
          f"- Pasta: {d['pasta']}",
          f"- Espectros lidos: {d['n_arquivos']} | por classe: " + ", ".join(f"{c} ({n})" for c, n in d["contagem_por_classe"].items()),
          f"- Doadores/sessões: {', '.join(d['grupos']) or 'não identificados'}",
          f"- Faixa espectral exigida (a do treino): {d['faixa_usada_no_treino_cm-1'][0]:.0f} a {d['faixa_usada_no_treino_cm-1'][1]:.0f} cm⁻¹; "
          "cada espectro foi interpolado para a grade do treino.",
          f"- Pré-processamento: o mesmo do treino, com as decisões automáticas congeladas (linha de base: "
          f"{reg['preprocessamento']['linha_de_base']['metodo']}; suavização: {_fmt_suav(reg['preprocessamento']['suavizacao'])}; "
          f"normalização: {reg['preprocessamento']['normalizacao']}).",
          f"- Excluídos: {reg['n_excluidos']} (faixa insuficiente ou controle de qualidade; lista em exclusoes.csv) | classificados: {reg['n_incluidos']}",
          f"- Arquivos ilegíveis: {len(d['arquivos_ilegiveis'])} | ignorados: {len(d['arquivos_ignorados'])}"]
    if d["classes_fora_do_treino"]:
        L.append(f"- Classes que não existem no treino (entram só nas predições): {', '.join(d['classes_fora_do_treino'])}")
    if "similaridade" in d:
        s = d["similaridade"]
        L.append(f"- Semelhança com o treino: correlação mediana com o espectro mediano do treino = {_fmt(s['corr_mediana_externa'])} "
                 f"(no próprio treino: {_fmt(s['corr_mediana_treino'])}); {s['n_fora_do_dominio']} espectro(s) abaixo do 1º percentil "
                 "do treino (coluna `fora_do_dominio` em inventario.csv).")
    L.append("")
    if figs.get("medios"):
        L += [f"![Espectros médios dos dados externos](figuras/{figs['medios']})", ""]

    L += ["## 3. " + ("Desempenho nos dados externos" if d["rotulado"] else "Predições"), ""]
    for cnome, fc in figs_c.items():
        rc = res[res["cenário"] == cnome]
        L += [f"### Cenário: {cnome}", ""]
        if d["rotulado"] and "AB externa" in rc:
            cols = [c for c in ["tarefa", "modelo", "n", "AB externa", "IC externa inf", "IC externa sup", "AB CV", "IC CV inf",
                                "IC CV sup", "diferença (externa − CV)", "F1 macro", "MCC", "acima do acaso", "grupos completos"] if c in rc]
            L += [_tabela(rc[cols]), ""]
            if "comparacao" in fc:
                L += [f"![CV do treino × dados externos — {cnome}](figuras/{fc['comparacao']})", ""]
            for tn, fg in fc.get("confusao", {}).items():
                L += [f"![Matrizes de confusão nos dados externos — {tn} ({cnome})](figuras/{fg})", ""]
                if tn in fc.get("por_grupo", {}):
                    L += [f"![Acurácia por doador externo — {tn} ({cnome})](figuras/{fc['por_grupo'][tn]})", ""]
        else:
            cols = ["tarefa", "modelo", "n"] + [c for c in rc.columns if c.startswith("previstos ")]
            L += ["Fração dos espectros atribuída a cada classe:", "", _tabela(rc[cols]), ""]
            for tn, fg in fc.get("proporcoes", {}).items():
                L += [f"![Classe prevista — {tn} ({cnome})](figuras/{fg})", ""]
    L += ["## 4. Reprodutibilidade", "",
          f"- Tempo total: {reg['tempo_total_s']:.0f} s",
          f"- SHA-256 dos arquivos externos: {d['sha256_dos_arquivos']}",
          f"- SHA-256 dos dados de treino: {man['dados_treino']['sha256_dos_arquivos']}",
          "- Versões: " + ", ".join(f"{k} {v}" for k, v in reg["versoes"].items() if v),
          "- Predições por espectro em predicoes.csv; métricas em metricas.csv; parâmetros em registro.json.", ""]
    md = "\n".join(L)
    (out / "relatorio.md").write_text(md, encoding="utf-8")
    (out / "relatorio.html").write_text(rel._para_html(md, f"Validação externa — {Path(d['pasta']).name}"), encoding="utf-8")
