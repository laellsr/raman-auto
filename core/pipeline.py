"""Orquestra uma base do início ao fim e escreve todas as saídas."""
import json
import platform
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from . import __version__, avaliacao as av, dados, explicabilidade as exp, graficos as gr, modelos as md, persistencia, preprocessamento as pp, relatorio


def _log(msg):
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def _rotulos_dobras(gt, divs):
    """Nome legível de cada dobra de teste (nome do grupo/doador ou índice da dobra)."""
    rotulos = []
    for k, (_, te) in enumerate(divs):
        if gt is None:
            rotulos.append(f"dobra_{k + 1}")
        else:
            gs = sorted({str(g) for g in gt[te]})
            rotulos.append(gs[0] if len(gs) == 1 else ",".join(gs))
    return rotulos


def _versoes():
    import matplotlib, scipy, sklearn
    v = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
         "scikit-learn": sklearn.__version__, "matplotlib": matplotlib.__version__, "raman_auto": __version__}
    try:
        import torch
        v["torch"] = torch.__version__
    except Exception:
        v["torch"] = None
    try:                                   # opcional (TabPFN); None quando não instalado
        from importlib.metadata import version
        v["tabpfn"] = version("tabpfn")
    except Exception:
        v["tabpfn"] = None
    return v


def _json(obj, caminho):
    def conv(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)
    Path(caminho).write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=conv), encoding="utf-8")


def executar_base(cfg):
    """Executa a automação numa base. `cfg` = configuração efetiva (config.da_base). Retorna o resumo."""
    t_ini = time.time()
    tempos = {}
    out = Path(cfg.get("_raiz_saida", cfg["_raiz"])) / cfg["saida"] / cfg["nome"]
    fig_dir = out / "figuras"
    fig_dir.mkdir(parents=True, exist_ok=True)
    semente = cfg["semente"]
    figs = {}

    # 1. leitura ---------------------------------------------------------------------
    _log(f"== Base '{cfg['nome']}': lendo {cfg['pasta']}")
    t0 = time.time()
    meta, X_bruto, wn_bruto, info = dados.ler_base(cfg["pasta"], cfg["dados"])
    tempos["leitura_s"] = time.time() - t0
    classes = info["classes"]
    _log(f"   {len(meta)} espectros | classes: {info['contagem_por_classe']} | grupos ({info['origem_do_grupo']}): {info['grupos']}")

    # 2. pré-processamento e 3. controle de qualidade --------------------------------
    t0 = time.time()
    X, wn, extras, reg_prep = pp.preprocessar(X_bruto, wn_bruto, cfg["preprocessamento"])
    tempos["preprocessamento_s"] = time.time() - t0
    t0 = time.time()
    qc = pp.controle_qualidade(X, extras, cfg["qualidade"])
    tempos["controle_qualidade_s"] = time.time() - t0
    meta = pd.concat([meta, qc[["qc_status", "qc_motivo", "QC3_atipico", "snr", "corr_mediano"]]], axis=1)
    meta.to_csv(out / "inventario.csv", index=False, encoding="utf-8")
    excl = meta[meta["qc_status"] == "excluido"]
    excl.to_csv(out / "exclusoes.csv", index=False, encoding="utf-8")
    _log(f"   pré-processamento: {reg_prep['linha_de_base']} | QC: {len(excl)} excluídos, {int(meta['QC3_atipico'].sum())} sinalizados")

    i_ex = int(np.argsort(meta["snr"].to_numpy())[len(meta) // 2])       # espectro de SNR mediana, como exemplo
    mb = (wn_bruto >= wn.min()) & (wn_bruto <= wn.max())
    figs["preprocessamento"] = gr.exemplo_preprocessamento(
        wn_bruto[mb], X_bruto[i_ex, mb], None if extras["linha_base"] is None else extras["linha_base"][i_ex],
        wn, X[i_ex], f"Exemplo: {meta['caminho'][i_ex]}", fig_dir / "preprocessamento_exemplo.png")
    figs["qualidade"] = gr.qualidade(meta, fig_dir / "controle_qualidade.png")

    inc = (meta["qc_status"] == "incluido").to_numpy()
    meta_i, X = meta[inc].reset_index(drop=True), X[inc]
    y_all = meta_i["classe"].to_numpy()
    g_all = meta_i["grupo"].to_numpy() if info["origem_do_grupo"] != "nenhum" else None
    pd.concat([meta_i[["caminho", "classe", "grupo"]], pd.DataFrame(X, columns=[f"{w:.3f}" for w in wn])], axis=1) \
        .to_csv(out / "espectros_processados.csv", index=False, encoding="utf-8")
    tab_cg = dados.tabela_classe_grupo(meta_i)
    tab_cg.to_csv(out / "contagem_grupo_classe.csv", encoding="utf-8")

    # 4. estatísticas descritivas ----------------------------------------------------
    figs["medios"] = gr.espectros_medios(X, wn, y_all, classes, fig_dir / "espectros_medios.png")
    fontes, T, var = av.fontes_de_variacao(X, y_all, g_all)
    figs["pca"] = gr.pca_e_variacao(T, var, y_all, g_all, classes, fontes, fig_dir / "pca_fontes_de_variacao.png")
    figs["diferencas"] = {}
    for c in classes[1:]:
        D, nomes = av.diferenca_pareada(X, y_all, g_all, classes[0], c)
        if D is not None:
            figs["diferencas"][c] = gr.diferenca(D, nomes, wn, classes[0], c, fig_dir / gr.nome_arquivo("diferenca", c))

    # 5. modelos ---------------------------------------------------------------------
    cat = md.catalogo(cfg)
    scfg = cfg.get("salvar_modelos", {})
    escritor = None
    if scfg.get("ativo"):
        raiz_mod = Path(scfg.get("pasta", "modelos"))
        raiz_mod = raiz_mod if raiz_mod.is_absolute() else Path(cfg.get("_raiz_saida", cfg["_raiz"])) / raiz_mod
        escritor = persistencia.EscritorPacote(persistencia.criar_pasta(raiz_mod, cfg["nome"]), wn_bruto)
        escritor.salvar_referencia(wn, X, y_all)
        _log(f"   modelos finais serão salvos em {escritor.pasta}")
    salvar_quais = scfg.get("modelos", "todos")

    def _salvar(nome):
        return escritor is not None and (salvar_quais == "todos" or nome in salvar_quais)

    nomes_redes = []
    rd, disp = None, "não usado"
    if cfg["modelos"]["usar_redes_profundas"] and cfg["modelos"]["redes_profundas"]:
        try:
            from . import redes as rd
            nomes_redes, disp = list(cfg["modelos"]["redes_profundas"]), rd.descricao_dispositivo()
            _log(f"   redes profundas em: {disp}")
        except ImportError:
            _log("   PyTorch não instalado: redes profundas ignoradas")
    tarefas = av.definir_tarefas(classes, cfg["avaliacao"]["tarefas"])
    acfg = cfg["avaliacao"]
    ecfg = cfg.get("explicabilidade", {})
    explic_ativo = bool(ecfg.get("ativo", False))
    explic_modelos_ped = list(ecfg.get("modelos", []))
    explic_resumo = {}
    rcfg = cfg.get("retreino", {})
    retreino_ativo = bool(rcfg.get("ativo", False))
    retreino_modelos_ped = list(rcfg.get("modelos", []))
    retreino_resumo = {}
    metricas_por_doador = bool(acfg.get("metricas_por_doador", False))      # E02
    teste_sinais = acfg.get("teste_sinais", "estrito")                      # E04 (a)
    concordancia = bool(cfg.get("estatisticas", {}).get("concordancia_doadores", False))   # E03
    oclusao_aninhada = bool(rcfg.get("oclusao_aninhada", False))            # E13
    diag_conc, diag_doador = {}, []
    linhas, lin_grupo, lin_hp, lin_borda, lin_redes, lin_tempo, predicoes = [], [], [], [], [], [], []
    cenarios_info, figs["cenarios"] = {}, {}

    for i_cen, cen in enumerate(cfg["cenarios"]):
        cnome = cen["nome"]
        figs["cenarios"][cnome] = {"confusao": {}, "por_grupo": {}, "vip": {}, "explic_oclusao": {}, "explic_pca_lda": {}, "retreino": {}}
        fora = set(cen.get("excluir_grupos") or [])
        mc = np.ones(len(y_all), bool) if (g_all is None or not fora) else ~np.isin(g_all, list(fora))
        if fora and g_all is not None and not (~mc).any():
            _log(f"   cenário '{cnome}': grupos {sorted(fora)} não existem nesta base — cenário ignorado")
            figs["cenarios"].pop(cnome)
            continue
        cenarios_info[cnome] = {"excluir_grupos": sorted(fora), "n_espectros": int(mc.sum())}
        for i_tar, (tnome, tcls) in enumerate(tarefas.items()):
            m = mc & np.isin(y_all, tcls)
            Xt, yt = X[m], y_all[m]
            gt = None if g_all is None else g_all[m]
            if len(np.unique(yt)) < len(tcls) or pd.Series(yt).value_counts().min() < 4:
                _log(f"   [{cnome}] {tnome}: classes insuficientes — tarefa ignorada")
                continue
            divs, desc_val, agrupada = av.divisoes_externas(yt, gt, acfg, semente)
            cenarios_info[cnome].setdefault("validacao", desc_val)
            acaso = 1 / len(tcls)
            preds = {}
            rodar_explic = explic_ativo and len(tcls) == 2
            rodar_retreino = retreino_ativo and len(tcls) == 2
            est_sk, funcoes_redes, grades_finais = {}, {}, {}
            # --- clássicos (lineares e não lineares)
            for nome, mo in cat.items():
                t0 = time.time()
                grade = mo["grade"]
                guardar = (rodar_explic and (nome in explic_modelos_ped)) or (rodar_retreino and (nome in retreino_modelos_ped))
                if guardar:
                    pred, esc, ests = av.avaliar_aninhado(
                        mo["pipeline"], grade, Xt, yt, gt, divs, acfg, semente, mo["n_jobs"],
                        guardar_modelos=True,
                    )
                else:
                    pred, esc = av.avaliar_aninhado(mo["pipeline"], grade, Xt, yt, gt, divs, acfg, semente, mo["n_jobs"])
                bl = av.bordas(grade, esc)
                rodada = 0
                while acfg["ampliar_grade_na_borda"] and rodada < acfg["max_ampliacoes"]:
                    nova, mudou = av.ampliar_grade(grade, bl)
                    if not mudou:
                        break
                    rodada += 1
                    grade = nova
                    if guardar:
                        pred, esc, ests = av.avaliar_aninhado(
                            mo["pipeline"], grade, Xt, yt, gt, divs, acfg, semente, mo["n_jobs"],
                            guardar_modelos=True,
                        )
                    else:
                        pred, esc = av.avaliar_aninhado(mo["pipeline"], grade, Xt, yt, gt, divs, acfg, semente, mo["n_jobs"])
                    bl = av.bordas(grade, esc)
                grades_finais[nome] = grade
                if guardar:
                    est_sk[nome] = ests
                preds[nome] = (mo["familia"], pred)
                dt = time.time() - t0
                for l in bl:
                    lin_borda.append({"cenário": cnome, "tarefa": tnome, "modelo": nome, "ampliações": rodada,
                                      **{k: v for k, v in l.items() if k != "_par"}})
                for k, e in enumerate(esc):
                    if e:
                        lin_hp.append({"cenário": cnome, "tarefa": tnome, "modelo": nome, "dobra": k,
                                       **{p.split("__")[-1]: v for p, v in e.items()}})
                lin_tempo.append({"cenário": cnome, "tarefa": tnome, "modelo": nome, "tempo_s": dt})
                _log(f"   [{cnome}] {tnome:22s}  {nome:14s} bacc = {av.balanced_accuracy_score(yt, pred):.3f} ({dt:.0f} s)")
                if _salvar(nome):
                    t1 = time.time()
                    est_f, hp_f = av.ajustar_final(mo["pipeline"], grade, Xt, yt, gt, acfg, semente, mo["n_jobs"])
                    escritor.salvar_sklearn(cnome, tnome, tcls, nome, mo["familia"], est_f, hp_f)
                    del est_f
                    _log(f"   [{cnome}] {tnome:22s}  {nome:14s} modelo final salvo ({time.time() - t1:.0f} s)")
            # --- redes profundas (voto entre sementes)
            for nome in nomes_redes:
                t0 = time.time()
                guardar = rodar_explic and (nome in explic_modelos_ped)
                ps, funcs_sem = [], []
                for s in cfg["modelos"]["sementes_redes"]:
                    if guardar:
                        pred_s, regs, funcs = rd.avaliar_rede(
                            nome, Xt, yt, gt, tcls, divs, semente=s, semente_divisao=semente, guardar_modelos=True,
                            retreino_final=cfg["modelos"].get("redes_retreino_final", "nenhum"),
                        )
                        funcs_sem.append(funcs)
                    else:
                        pred_s, regs = rd.avaliar_rede(nome, Xt, yt, gt, tcls, divs, semente=s, semente_divisao=semente,
                                                       retreino_final=cfg["modelos"].get("redes_retreino_final", "nenhum"))
                    ps.append(pred_s)
                    for r in regs:
                        lin_redes.append({"cenário": cnome, "tarefa": tnome, "modelo": nome, **r})
                if guardar:
                    funcoes_redes[nome] = [
                        (lambda sem=tuple(fs[k] for fs in funcs_sem): (lambda Z: np.mean([h(Z) for h in sem], axis=0)))()
                        for k in range(len(divs))
                    ]
                pred = av.voto(ps)
                preds[nome] = ("rede profunda", pred)
                dt = time.time() - t0
                lin_tempo.append({"cenário": cnome, "tarefa": tnome, "modelo": nome, "tempo_s": dt})
                sem = ", ".join(f"{av.balanced_accuracy_score(yt, q):.3f}" for q in ps)
                _log(f"   [{cnome}] {tnome:22s}  {nome:14s} bacc = {av.balanced_accuracy_score(yt, pred):.3f} (sementes: {sem}; {dt:.0f} s)")
                if _salvar(nome):
                    t1 = time.time()
                    finais = []
                    for s in cfg["modelos"]["sementes_redes"]:
                        mods, reg_f = rd.treinar_final(nome, Xt, yt, gt, tcls, semente=s, semente_divisao=semente,
                                                       retreino_final=cfg["modelos"].get("redes_retreino_final", "nenhum"))
                        finais.append((s, mods, reg_f))
                    escritor.salvar_rede(cnome, tnome, tcls, nome, finais, Xt.shape[1])
                    del finais
                    _log(f"   [{cnome}] {tnome:22s}  {nome:14s} modelo final salvo ({time.time() - t1:.0f} s)")
            # --- métricas, intervalos, matrizes
            cms, tab_g = {}, {}
            for nome, (familia, pred) in preds.items():
                lo, hi = av.bootstrap_grupos(yt, pred, gt if agrupada else None, acfg["bootstrap"], semente)
                vals, sinais = av.por_grupo(yt, pred, gt if agrupada else None, tcls, teste_sinais)
                extra_doador = av.metricas_doadores(yt, pred, gt if agrupada else None, tcls) if metricas_por_doador else {}
                linhas.append({"cenário": cnome, "tarefa": tnome, "modelo": nome, "família": familia, "n": len(yt),
                               "acaso": acaso, **av.metricas(yt, pred, tcls), "IC95% inf": lo, "IC95% sup": hi,
                               **({k: v for k, v in sinais.items()} if sinais else {}), **extra_doador})
                if extra_doador:
                    diag_doador.append({"cenário": cnome, "tarefa": tnome, "modelo": nome,
                                        "AB agregada": linhas[-1]["acurácia balanceada"], **extra_doador})
                cms[nome] = confusion_matrix(yt, pred, labels=tcls)
                tab_g[nome] = vals
                for g, v in vals.items():
                    lin_grupo.append({"cenário": cnome, "tarefa": tnome, "modelo": nome, "grupo": g, "acurácia balanceada": v})
                predicoes.append(pd.DataFrame({"cenário": cnome, "tarefa": tnome, "modelo": nome, "caminho": meta_i["caminho"][m].to_numpy(),
                                               "grupo": gt if gt is not None else "", "verdadeira": yt, "prevista": pred}))
            figs["cenarios"][cnome]["confusao"][tnome] = gr.matrizes_confusao(
                cms, tcls, f"{tnome} — matrizes de confusão (cenário: {cnome})", fig_dir / gr.nome_arquivo("confusao", cnome, tnome),
                bacc={nome: av.balanced_accuracy_score(yt, pred) for nome, (_, pred) in preds.items()})
            tg = pd.DataFrame(tab_g).T
            if tg.shape[1] >= 2:
                figs["cenarios"][cnome]["por_grupo"][tnome] = gr.por_grupo(
                    tg, acaso, f"{tnome} — acurácia balanceada por doador de teste ({cnome})", fig_dir / gr.nome_arquivo("por_grupo", cnome, tnome))
            # --- concordância de direção entre doadores (E03; só tarefas binárias com grupos)
            if concordancia and len(tcls) == 2 and gt is not None:
                D_conc, nomes_conc = av.diferenca_pareada(Xt, yt, gt, tcls[0], tcls[1])
                df_conc = av.concordancia_direcao(D_conc, nomes_conc, wn, rcfg.get("faixa_cm1"))
                if df_conc is not None:
                    df_conc.to_csv(out / ("concordancia_doadores_" + gr.nome_arquivo(cnome, tnome)[:-4] + ".csv"), index=False, encoding="utf-8")
                    diag_conc.setdefault(cnome, {})[tnome] = df_conc
            # --- interpretação: VIP do PLS-DA ajustado em todos os espectros da tarefa (descritivo)
            vip_vals = None
            if "PLS-DA" in cat:
                esc_pls = [e["n_components"] for e in lin_hp if e["cenário"] == cnome and e["tarefa"] == tnome and e["modelo"] == "PLS-DA"]
                ncomp = int(pd.Series(esc_pls).mode()[0]) if esc_pls else 10
                vip_vals = md.PLSDA(ncomp).fit(Xt, yt).vip()
                pd.DataFrame({"numero_de_onda": wn, "VIP": vip_vals}).to_csv(out / gr.nome_arquivo("vip", cnome, tnome).replace(".png", ".csv"), index=False)
                figs["cenarios"][cnome]["vip"][tnome] = gr.vip(wn, vip_vals, f"VIP do PLS-DA ({ncomp} variáveis latentes) — {tnome} ({cnome})",
                                                              fig_dir / gr.nome_arquivo("vip", cnome, tnome))
            # --- explicabilidade pós-treino fora da amostra (apenas tarefas binárias)
            imp_por_modo_exp = {}
            if explic_ativo:
                if len(tcls) != 2:
                    _log(f"   [{cnome}] {tnome}: explicabilidade não se aplica (tarefa com {len(tcls)} classes)")
                else:
                    t0_exp = time.time()
                    classe_ref, classe_pos = tcls[0], tcls[1]
                    y_pos = (yt == classe_pos)
                    doadores_dobras = _rotulos_dobras(gt, divs)
                    funcoes_exp = {}
                    for nome_m in explic_modelos_ped:
                        if nome_m in est_sk:
                            funcoes_exp[nome_m] = [exp.pontuacao(e, classe_pos=classe_pos) for e in est_sk[nome_m]]
                        elif nome_m in funcoes_redes:
                            funcoes_exp[nome_m] = funcoes_redes[nome_m]
                    if funcoes_exp:
                        L = exp.largura_em_canais(wn, ecfg.get("largura_janela_cm1", 24))
                        centros = exp.centros_janela(len(wn), L)
                        wc = wn[centros]
                        modos = list(ecfg.get("substituicao", ["media", "interp"]))
                        k_reg = int(ecfg.get("n_regioes", 6))
                        sep_cm1 = float(ecfg.get("separacao_regioes_cm1", 15))
                        n_sort = int(ecfg.get("sorteios_fidelidade", 200))
                        bandas_int = list(ecfg.get("bandas_interesse", []))

                        imp_por_modo = {}
                        lin_ocl, lin_reg, lin_ban, lin_fid = [], [], [], []
                        rng_fid = np.random.default_rng(semente)

                        for modo in modos:
                            imp_por_modo[modo] = {}
                            for nome_m, funcs in funcoes_exp.items():
                                M = np.vstack([
                                    exp.oclusao(funcs[k], Xt[tr], Xt[te], y_pos[te], L, modo)
                                    for k, (tr, te) in enumerate(divs)
                                ])
                                imp_por_modo[modo][nome_m] = M
                                pm = np.nanmean(M, axis=0)
                                pos_dob = np.sum(M > 0, axis=0)
                                n_dob = int(M.shape[0])
                                for wv, qm, dp_cnt in zip(wc, pm, pos_dob):
                                    lin_ocl.append({
                                        "modelo": nome_m,
                                        "modo": modo,
                                        "centro (cm⁻¹)": round(float(wv), 1),
                                        "queda média da AUC": float(qm),
                                        "dobras com queda > 0": int(dp_cnt),
                                        "dobras": n_dob,
                                    })
                                for r, idx_p in enumerate(exp.picos(pm, wc, k=k_reg, sep_cm1=sep_cm1), 1):
                                    lin_reg.append({
                                        "modelo": nome_m,
                                        "modo": modo,
                                        "posição": r,
                                        "centro (cm⁻¹)": round(float(wc[idx_p]), 1),
                                        "queda média da AUC": float(pm[idx_p]),
                                        "dobras com queda > 0": f"{int(pos_dob[idx_p])}/{n_dob}",
                                        "atribuição provável": exp.atribuicao(float(wc[idx_p]), tol=8),
                                    })
                                if bandas_int:
                                    df_b = exp.importancia_bandas(M, wc, bandas_int, tol_cm1=5)
                                    if len(df_b):
                                        df_b.insert(0, "modo", modo)
                                        df_b.insert(0, "modelo", nome_m)
                                        lin_ban.append(df_b)
                                df_f = exp.fidelidade(
                                    funcs, M, Xt, y_pos, divs, doadores_dobras, L,
                                    k=k_reg, n_sorteios=n_sort, modo=modo, semente=semente, rng=rng_fid,
                                )
                                df_f.insert(0, "modo", modo)
                                df_f.insert(0, "modelo", nome_m)
                                lin_fid.append(df_f)

                        df_ocl = pd.DataFrame(lin_ocl)
                        df_reg = pd.DataFrame(lin_reg)
                        df_ban = pd.concat(lin_ban, ignore_index=True) if lin_ban else pd.DataFrame()
                        df_fid = pd.concat(lin_fid, ignore_index=True) if lin_fid else pd.DataFrame()

                        df_ocl.to_csv(out / gr.nome_arquivo("explic_oclusao", cnome, tnome).replace(".png", ".csv"), index=False, encoding="utf-8")
                        df_reg.to_csv(out / gr.nome_arquivo("explic_regioes", cnome, tnome).replace(".png", ".csv"), index=False, encoding="utf-8")
                        df_ban.to_csv(out / gr.nome_arquivo("explic_bandas", cnome, tnome).replace(".png", ".csv"), index=False, encoding="utf-8")
                        df_fid.to_csv(out / gr.nome_arquivo("explic_fidelidade", cnome, tnome).replace(".png", ".csv"), index=False, encoding="utf-8")

                        dif_t, _ = av.diferenca_pareada(Xt, yt, gt, classe_ref, classe_pos)
                        modo_princ = modos[0]
                        modo_comp = modos[1] if len(modos) > 1 else None
                        larg_cm1 = float(L * np.abs(np.diff(wn)).mean())
                        fig_ocl = gr.explic_oclusao(
                            wc, imp_por_modo[modo_princ], doadores_dobras, wn, vip_vals, dif_t,
                            classe_ref, classe_pos, bandas_int,
                            f"Explicabilidade por oclusão ({L} canais ≈ {larg_cm1:.0f} cm⁻¹) — {tnome} ({cnome})",
                            fig_dir / gr.nome_arquivo("explic_oclusao", cnome, tnome),
                            perfis_comp=imp_por_modo[modo_comp] if modo_comp else None,
                            rotulo_modo=modo_princ, rotulo_comp=modo_comp,
                        )
                        figs["cenarios"][cnome]["explic_oclusao"][tnome] = fig_ocl

                        fig_pca = None
                        if "PCA-LDA" in est_sk and "PCA-LDA" in explic_modelos_ped:
                            W_list, C_list = [], []
                            for est_k, (tr, _) in zip(est_sk["PCA-LDA"], divs):
                                wk, ck = exp.contribuicao_pca_lda(est_k, Xt[tr], y_pos[tr], classe_pos=classe_pos)
                                W_list.append(wk); C_list.append(ck)
                            W_arr, C_arr = np.array(W_list), np.array(C_list)
                            cm = C_arr.mean(0)
                            df_pesos = pd.DataFrame({
                                "numero_de_onda": np.round(wn, 1),
                                "peso_medio": W_arr.mean(0),
                                "contribuicao_media": cm,
                                "dobras_mesmo_sinal": (np.sign(C_arr) == np.sign(cm)).sum(0),
                                "dobras": len(C_arr),
                                "atribuicao_provavel": [exp.atribuicao(float(w), tol=8) for w in wn],
                            })
                            df_pesos.to_csv(
                                out / gr.nome_arquivo("explic_pesos_pca_lda", cnome, tnome).replace(".png", ".csv"),
                                index=False, encoding="utf-8",
                            )
                            fig_pca = gr.explic_pca_lda(
                                wn, W_arr, C_arr, doadores_dobras, bandas_int,
                                f"Pesos e contribuição do PCA-LDA por dobra — {tnome} ({cnome})",
                                fig_dir / gr.nome_arquivo("explic_pca_lda", cnome, tnome),
                            )
                            figs["cenarios"][cnome]["explic_pca_lda"][tnome] = fig_pca

                        imp_por_modo_exp = imp_por_modo
                        explic_resumo.setdefault(cnome, {})[tnome] = {
                            "bandas": df_ban,
                            "fidelidade": df_fid,
                            "regioes": df_reg,
                            "fig_oclusao": fig_ocl,
                            "fig_pca_lda": fig_pca,
                            "L": L,
                            "largura_cm1": larg_cm1,
                            "modos": modos,
                        }
                        dt_exp = time.time() - t0_exp
                        lin_tempo.append({"cenário": cnome, "tarefa": tnome, "modelo": "explicabilidade", "tempo_s": dt_exp})
                        _log(f"   [{cnome}] {tnome:22s}  {'explicabilidade':14s} ({len(funcoes_exp)} modelos, L={L}; {dt_exp:.0f} s)")
                    funcoes_redes.clear()
                    if rd is not None and rd.torch.cuda.is_available():
                        rd.torch.cuda.empty_cache()
            # --- retreino (ROAR/KAR e faixa fixa; apenas tarefas binárias)
            if retreino_ativo:
                if len(tcls) != 2:
                    _log(f"   [{cnome}] {tnome}: retreino (ROAR/KAR) não se aplica (tarefa com {len(tcls)} classes)")
                else:
                    t0_ret = time.time()
                    classe_pos = tcls[1]
                    y_pos = (yt == classe_pos)
                    L_ret = exp.largura_em_canais(wn, ecfg.get("largura_janela_cm1", 24))
                    fracoes = [float(f) for f in rcfg.get("fracoes", [0.05, 0.10, 0.20, 0.30])]
                    n_sort_ret = int(rcfg.get("sorteios", 20))
                    fazer_kar = bool(rcfg.get("kar", True))
                    faixa_cm1 = rcfg.get("faixa_cm1", None)
                    modelos_ret = [m_nome for m_nome in retreino_modelos_ped if m_nome in cat and m_nome in est_sk]

                    if modelos_ret:
                        dfs_roar, dfs_kar, dfs_faixa = [], [], []
                        dfs_roar_an, dfs_kar_an, t_aninhado = [], [], 0.0
                        ref_bacc = {}
                        for i_mod, nome_m in enumerate(modelos_ret):
                            if "media" in imp_por_modo_exp and nome_m in imp_por_modo_exp["media"]:
                                P_mod = imp_por_modo_exp["media"][nome_m]
                            else:
                                funcs_m = [exp.pontuacao(e, classe_pos=classe_pos) for e in est_sk[nome_m]]
                                P_mod = np.vstack([
                                    exp.oclusao(funcs_m[k], Xt[tr], Xt[te], y_pos[te], L_ret, "media")
                                    for k, (tr, te) in enumerate(divs)
                                ])
                            rng_roar = np.random.default_rng(np.random.SeedSequence([semente, i_cen, i_tar, i_mod, 0]))
                            rng_kar = np.random.default_rng(np.random.SeedSequence([semente, i_cen, i_tar, i_mod, 1]))
                            df_r, df_k = exp.roar_kar(
                                cat[nome_m]["pipeline"], grades_finais[nome_m], P_mod, Xt, yt, gt, divs,
                                L_ret, fracoes, n_sort_ret, acfg, semente, classe_pos,
                                n_jobs=cat[nome_m]["n_jobs"], kar=fazer_kar,
                                rng_roar=rng_roar, rng_kar=rng_kar, tarefa=tnome, modelo=nome_m,
                            )
                            dfs_roar.append(df_r)
                            if fazer_kar and len(df_k):
                                dfs_kar.append(df_k)
                            if oclusao_aninhada:       # E13: ordem das regiões só com doadores de treino (além do ROAR/KAR acima)
                                t_an = time.time()
                                outros = [exp.perfil_aninhado(cat[nome_m]["pipeline"], grades_finais[nome_m], Xt[tr], yt[tr], gt[tr] if gt is not None else None,
                                                              L_ret, classe_pos, acfg, semente, cat[nome_m]["n_jobs"]) for tr, _ in divs]
                                df_ra, df_ka = exp.roar_kar(
                                    cat[nome_m]["pipeline"], grades_finais[nome_m], P_mod, Xt, yt, gt, divs,
                                    L_ret, fracoes, n_sort_ret, acfg, semente, classe_pos,
                                    n_jobs=cat[nome_m]["n_jobs"], kar=fazer_kar,
                                    rng_roar=np.random.default_rng(np.random.SeedSequence([semente, i_cen, i_tar, i_mod, 0])),
                                    rng_kar=np.random.default_rng(np.random.SeedSequence([semente, i_cen, i_tar, i_mod, 1])),
                                    tarefa=tnome, modelo=nome_m, outros=outros,
                                )
                                dfs_roar_an.append(df_ra)
                                if fazer_kar and len(df_ka):
                                    dfs_kar_an.append(df_ka)
                                t_aninhado += time.time() - t_an
                            if faixa_cm1 is not None:
                                rng_faixa = np.random.default_rng(np.random.SeedSequence([semente, i_cen, i_tar, i_mod, 2]))
                                df_fx = exp.faixa_fixa(
                                    cat[nome_m]["pipeline"], grades_finais[nome_m], wn, faixa_cm1, Xt, yt, gt, divs,
                                    n_sort_ret, acfg, semente, classe_pos,
                                    n_jobs=cat[nome_m]["n_jobs"], rng=rng_faixa, tarefa=tnome, modelo=nome_m,
                                )
                                if len(df_fx):
                                    dfs_faixa.append(df_fx)
                            ref_bacc[nome_m] = float(av.balanced_accuracy_score(yt, preds[nome_m][1]))

                        df_roar = pd.concat(dfs_roar, ignore_index=True)
                        df_roar.to_csv(
                            out / gr.nome_arquivo("retreino_roar", cnome, tnome).replace(".png", ".csv"),
                            index=False, encoding="utf-8",
                        )
                        df_kar = pd.concat(dfs_kar, ignore_index=True) if dfs_kar else pd.DataFrame()
                        if len(df_kar):
                            df_kar.to_csv(
                                out / gr.nome_arquivo("retreino_kar", cnome, tnome).replace(".png", ".csv"),
                                index=False, encoding="utf-8",
                            )
                        df_faixa = pd.concat(dfs_faixa, ignore_index=True) if dfs_faixa else pd.DataFrame()
                        if len(df_faixa):
                            df_faixa.to_csv(
                                out / gr.nome_arquivo("retreino_faixa", cnome, tnome).replace(".png", ".csv"),
                                index=False, encoding="utf-8",
                            )
                        df_roar_an = df_kar_an = None
                        if oclusao_aninhada and dfs_roar_an:
                            df_roar_an = pd.concat(dfs_roar_an, ignore_index=True)
                            df_roar_an.to_csv(out / gr.nome_arquivo("retreino_roar_aninhado", cnome, tnome).replace(".png", ".csv"),
                                              index=False, encoding="utf-8")
                            df_kar_an = pd.concat(dfs_kar_an, ignore_index=True) if dfs_kar_an else pd.DataFrame()
                            if len(df_kar_an):
                                df_kar_an.to_csv(out / gr.nome_arquivo("retreino_kar_aninhado", cnome, tnome).replace(".png", ".csv"),
                                                 index=False, encoding="utf-8")
                        fig_ret = gr.retreino_roar(
                            df_roar, ref_bacc, acaso,
                            f"ROAR (remover e retreinar) — {tnome} ({cnome})",
                            fig_dir / gr.nome_arquivo("retreino", cnome, tnome),
                        )
                        figs["cenarios"][cnome]["retreino"][tnome] = fig_ret
                        retreino_resumo.setdefault(cnome, {})[tnome] = {
                            "roar": df_roar,
                            "kar": df_kar,
                            "faixa": df_faixa,
                            "fig": fig_ret,
                            "ref_bacc": ref_bacc,
                            "faixa_cm1": faixa_cm1,
                            "sorteios": n_sort_ret,
                            "roar_aninhado": df_roar_an,
                            "kar_aninhado": df_kar_an,
                        }
                        dt_ret = time.time() - t0_ret
                        lin_tempo.append({"cenário": cnome, "tarefa": tnome, "modelo": "retreino", "tempo_s": dt_ret - t_aninhado})
                        if oclusao_aninhada:
                            lin_tempo.append({"cenário": cnome, "tarefa": tnome, "modelo": "retreino aninhado", "tempo_s": t_aninhado})
                        _log(f"   [{cnome}] {tnome:22s}  {'retreino':14s} ({len(modelos_ret)} modelos, {n_sort_ret} sorteios; {dt_ret:.0f} s)")
        res_c = pd.DataFrame([l for l in linhas if l["cenário"] == cnome])
        if len(res_c):
            figs["cenarios"][cnome]["desempenho"] = gr.desempenho(
                res_c, f"Base {cfg['nome']} — cenário: {cnome} (barra de erro: IC 95% por reamostragem de grupos)",
                fig_dir / gr.nome_arquivo("desempenho", cnome))

    res = pd.DataFrame(linhas)
    res.to_csv(out / "resultados.csv", index=False, encoding="utf-8")
    pd.DataFrame(lin_grupo).to_csv(out / "resultados_por_grupo.csv", index=False, encoding="utf-8")
    pd.DataFrame(lin_hp).to_csv(out / "hiperparametros_escolhidos.csv", index=False, encoding="utf-8")
    pd.DataFrame(lin_borda).to_csv(out / "grades_bordas.csv", index=False, encoding="utf-8")
    if lin_redes:
        pd.DataFrame(
            lin_redes,
            columns=["cenário", "tarefa", "modelo", "dobra", "semente", "lr", "epoca", "bacc_validacao", "validacao", "tempo_s"],
        ).to_csv(out / "redes_registros.csv", index=False, encoding="utf-8")
    tempos_modelos = pd.DataFrame(lin_tempo)
    tempos_modelos.to_csv(out / "tempos_modelos.csv", index=False, encoding="utf-8")
    if predicoes:
        pd.concat(predicoes).to_csv(out / "predicoes.csv", index=False, encoding="utf-8")
    tempos["modelos_s"] = float(tempos_modelos["tempo_s"].sum()) if len(tempos_modelos) else 0.0
    tempos["total_s"] = time.time() - t_ini

    registro = {"base": cfg["nome"], "executado_em": datetime.now().isoformat(timespec="seconds"), "dados": info,
                "preprocessamento": reg_prep, "qualidade": {**cfg["qualidade"], "n_excluidos": int(len(excl)),
                                                              "n_sinalizados": int(meta["QC3_atipico"].sum())},
                "fontes_de_variacao": fontes, "tarefas": tarefas, "cenarios": cenarios_info, "avaliacao": acfg,
                "modelos": {**{n: {"familia": m["familia"], "grade": m["grade"]} for n, m in cat.items()},
                            **{n: {"familia": "rede profunda", "sementes": cfg["modelos"]["sementes_redes"]} for n in nomes_redes}},
                "dispositivo_redes": disp, "semente": semente, "tempos": tempos, "intervencoes_manuais": 0, "versoes": _versoes()}
    if escritor is not None:
        escritor.finalizar(cfg, info, reg_prep, wn, cenarios_info, registro["versoes"], res)
        registro["pacote_modelos"] = str(escritor.pasta)
        _log(f"   pacote de modelos: {escritor.pasta} ({len(escritor.modelos)} modelos)")
    _json(registro, out / "registro.json")
    relatorio.escrever(out, registro, meta, tab_cg, res, pd.DataFrame(lin_borda), figs,
                       hp=pd.DataFrame(lin_hp), tempos_modelos=tempos_modelos,
                       explic=explic_resumo if explic_resumo else None,
                       retreino=retreino_resumo if retreino_resumo else None,
                       diagnosticos={"metricas_por_doador": pd.DataFrame(diag_doador) if diag_doador else None,
                                     "concordancia": diag_conc, "teste_sinais": teste_sinais})
    _log(f"== Base '{cfg['nome']}' concluída em {tempos['total_s']:.0f} s -> {out}")
    res.insert(0, "base", cfg["nome"])
    return res
