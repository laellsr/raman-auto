"""Relatório da base em Markdown e HTML (com as figuras), escrito a partir dos resultados."""
import html
import re

import pandas as pd


def _fmt(v):
    if isinstance(v, float):
        return "—" if pd.isna(v) else f"{v:.3f}".replace(".", ",")
    return str(v)


def _fmt_hp(v):
    if isinstance(v, (int,)) or (isinstance(v, float) and v.is_integer()):
        return str(int(v))
    if isinstance(v, float):
        return f"{v:g}".replace(".", ",")
    return str(v)


def _fmt_ic(lo, hi):
    if pd.isna(lo) or pd.isna(hi):
        return "IC 95% indisponível"
    return f"IC 95% {_fmt(lo)}–{_fmt(hi)}"


def _fmt_inline(txt):
    s = html.escape(txt)
    s = re.sub(r"\*\*([^*\n]+)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"`([^`\n]+)`", r"<code>\1</code>", s)
    return s


def _tabela(df, index=False):
    df = df.reset_index() if index else df
    cab = "| " + " | ".join(map(str, df.columns)) + " |\n|" + "---|" * len(df.columns)
    return cab + "\n" + "\n".join("| " + " | ".join(_fmt(v) for v in r) + " |" for r in df.itertuples(index=False))


def _para_html(md, titulo):
    """Conversão mínima de Markdown (títulos, alertas, tabelas, imagens, listas, parágrafos) para uma página HTML."""
    out, em_tab, em_lista, alerta = [], False, False, []

    def _fechar_blocos(exceto=None):
        nonlocal em_tab, em_lista, alerta
        if em_tab and exceto != "tab":
            out.append("</table></div>"); em_tab = False
        if em_lista and exceto != "lista":
            out.append("</ul>"); em_lista = False
        if alerta and exceto != "alerta":
            out.append('<div class="alerta">' + "<br>".join(_fmt_inline(a) for a in alerta) + "</div>")
            alerta = []

    for ln in md.splitlines():
        if ln.startswith("> "):
            _fechar_blocos("alerta")
            alerta.append(ln[2:].strip())
            continue
        if ln.startswith("|"):
            _fechar_blocos("tab")
            cel = [c.strip() for c in ln.strip().strip("|").split("|")]
            if set("".join(cel)) <= set("-: "):
                continue
            if not em_tab:
                out.append('<div class="tab-wrap"><table><tr>' + "".join(f"<th>{_fmt_inline(c)}</th>" for c in cel) + "</tr>")
                em_tab = True
            else:
                out.append("<tr>" + "".join(f"<td>{_fmt_inline(c)}</td>" for c in cel) + "</tr>")
            continue
        if ln.startswith("- "):
            _fechar_blocos("lista")
            if not em_lista:
                out.append("<ul>"); em_lista = True
            out.append(f"<li>{_fmt_inline(ln[2:])}</li>")
            continue
        _fechar_blocos()
        if ln.startswith("#"):
            n = len(ln) - len(ln.lstrip("#"))
            out.append(f"<h{n}>{_fmt_inline(ln[n:].strip())}</h{n}>")
        elif ln.startswith("!["):
            alt, src = ln[2:].split("](")
            out.append(f'<figure><img src="{src.rstrip(")")}" alt="{html.escape(alt)}"><figcaption>{html.escape(alt)}</figcaption></figure>')
        elif ln.strip():
            out.append(f"<p>{_fmt_inline(ln)}</p>")
    _fechar_blocos()
    css = ("body{font-family:system-ui,sans-serif;max-width:1000px;margin:2rem auto;padding:0 1rem;color:#0b0b0b;line-height:1.5}"
           ".tab-wrap{overflow-x:auto}table{border-collapse:collapse;margin:1rem 0;font-size:.9rem}"
           "th,td{border-bottom:1px solid #dddcd6;padding:.3rem .7rem;text-align:left}"
           "th{background:#f4f4f1}img{max-width:100%}figcaption{font-size:.85rem;color:#52514e}"
           "h2{margin-top:2.2rem;border-bottom:2px solid #2a78d6;padding-bottom:.2rem}"
           "code{background:#f4f4f1;padding:.1rem .3rem;border-radius:3px;font-size:.88em}"
           ".alerta{background:#fff4e5;border-left:4px solid #eb6834;padding:.8rem 1rem;margin:1rem 0;border-radius:4px}")
    return f"<!doctype html><html lang='pt-br'><meta charset='utf-8'><title>{html.escape(titulo)}</title><style>{css}</style><body>{''.join(out)}</body></html>"


def _alerta_grupos(d):
    grupos = d.get("grupos") or []
    origem = d.get("origem_do_grupo", "nenhum")
    if origem == "nenhum" or len(grupos) == 0:
        return ["> **Alerta — estimativa otimista/instável:** nenhum grupo (doador/sessão) foi identificado nos arquivos. "
                "A validação cruzada mistura espectros da mesma origem entre treino e teste; configure `dados.grupo.regex` "
                "ou organize subpastas por doador para obter uma estimativa realista.", ""]
    if len(grupos) < 3:
        return [f"> **Alerta — estimativa otimista/instável:** apenas {len(grupos)} grupo(s) identificado(s) ({', '.join(grupos)}). "
                "Com menos de 3 grupos independentes, o intervalo por reamostragem de doadores e a generalização ficam instáveis.", ""]
    return []


def _resumo_executivo(reg, res):
    if not len(res):
        return []
    L = ["## Resumo executivo", ""]
    for cnome in reg["cenarios"]:
        rc = res[res["cenário"] == cnome]
        if not len(rc):
            continue
        L += [f"### Cenário: {cnome}", ""]
        for tarefa in dict.fromkeys(rc["tarefa"]):
            rt = rc[rc["tarefa"] == tarefa]
            idx = rt.groupby("família", sort=False)["acurácia balanceada"].idxmax()
            melhores = rt.loc[idx]
            topo = rt.loc[rt["acurácia balanceada"].idxmax()]
            acaso = topo["acaso"]
            partes = []
            for _, r in melhores.iterrows():
                txt = f"{r['família']}: **{r['modelo']}** ({_fmt(r['acurácia balanceada'])}, {_fmt_ic(r['IC95% inf'], r['IC95% sup'])}"
                if "acima do acaso" in r and pd.notna(r["acima do acaso"]) and pd.notna(r.get("grupos completos")):
                    txt += f", acima do acaso em {int(r['acima do acaso'])} de {int(r['grupos completos'])} doadores"
                partes.append(txt + ")")
            frases = [
                f"Na tarefa **{tarefa}** (acaso = {_fmt(acaso)}), o maior desempenho geral foi de **{topo['modelo']}** "
                f"({topo['família']}, acurácia balanceada {_fmt(topo['acurácia balanceada'])}, {_fmt_ic(topo['IC95% inf'], topo['IC95% sup'])}).",
                f"Melhor modelo de cada família: {'; '.join(partes)}.",
            ]
            if pd.notna(topo["IC95% inf"]):
                if topo["IC95% inf"] > acaso:
                    frases.append(f"O limite inferior do intervalo ({_fmt(topo['IC95% inf'])}) ficou acima do acaso ({_fmt(acaso)}).")
                else:
                    frases.append(f"O limite inferior do intervalo ({_fmt(topo['IC95% inf'])}) ainda cruza o acaso ({_fmt(acaso)}), indicando incerteza na generalização.")
            if "acima do acaso" not in topo or pd.isna(topo.get("acima do acaso")):
                frases.append("Não houve grupos completos suficientes para o teste por doador.")
            L += [" ".join(frases), ""]
    return L


def _guia_leitura():
    return [
        "## Guia de leitura", "",
        "- **Acurácia balanceada:** média da taxa de acerto de cada classe. Evita que classes maiores escondam erros nas classes menores.",
        "- **Valor de acaso:** desempenho esperado de um chute aleatório (`1 / número de classes`, por exemplo `0,500` em 2 classes e `0,333` em 3 classes).",
        "- **Intervalo por reamostragem de doadores (IC 95%):** faixa estimada reamostrando doadores inteiros (*bootstrap* por grupo). Se o limite inferior estiver acima do acaso, há evidência mais sólida de generalização.",
        "- **Matriz de confusão:** cruza a classe verdadeira (linhas) com a classe prevista (colunas), mostrando os acertos na diagonal e quais classes se confundem.",
        "- **Desempenho por doador:** acurácia balanceada medida separadamente em cada doador quando ele ficou integralmente fora do treino; mostra se o resultado é consistente ou puxado por um único doador.",
        "",
    ]


def _tabela_hp(hp):
    if hp is None or not len(hp):
        return pd.DataFrame()
    cols_p = [c for c in hp.columns if c not in ("cenário", "tarefa", "modelo", "dobra")]
    linhas = []
    for (cen, tar, mod), g in hp.groupby(["cenário", "tarefa", "modelo"], sort=False):
        escolhas = []
        for c in cols_p:
            vals = g[c].dropna()
            if not len(vals):
                continue
            moda = vals.mode().iloc[0]
            distintos = list(dict.fromkeys(vals))
            if len(distintos) == 1:
                escolhas.append(f"{c}={_fmt_hp(moda)}")
            elif all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in distintos):
                escolhas.append(f"{c}={_fmt_hp(moda)} ({_fmt_hp(min(distintos))}–{_fmt_hp(max(distintos))})")
            else:   # valores de tipos diferentes (ex.: max_features = "sqrt" ou 0,1): lista em vez de faixa
                escolhas.append(f"{c}={_fmt_hp(moda)} (escolhas: {', '.join(_fmt_hp(v) for v in distintos)})")
        linhas.append({"cenário": cen, "tarefa": tar, "modelo": mod, "dobras": len(g),
                       "hiperparâmetros escolhidos (moda e faixa)": "; ".join(escolhas) if escolhas else "—"})
    return pd.DataFrame(linhas)


def _tabela_tempos(tempos_modelos):
    if tempos_modelos is None or not len(tempos_modelos):
        return pd.DataFrame()
    total = float(tempos_modelos["tempo_s"].sum())
    tab = (tempos_modelos.groupby("modelo", sort=False)["tempo_s"]
           .agg(execuções="count", **{"tempo médio (s)": "mean", "tempo total (s)": "sum"})
           .reset_index())
    tab["% do treino"] = (100.0 * tab["tempo total (s)"] / total) if total > 0 else 0.0
    return tab.sort_values("tempo total (s)", ascending=False).reset_index(drop=True)


def _resumo_fidelidade(df_fid):
    if df_fid is None or not len(df_fid):
        return pd.DataFrame()
    return (df_fid.groupby(["modelo", "modo"], sort=False)
            .agg(**{
                "queda média (indicadas)": ("queda (regiões indicadas)", "mean"),
                "queda média (ao acaso)": ("queda média (ao acaso)", "mean"),
                "percentil médio": ("percentil", "mean"),
                "doadores ≥ p95": ("percentil", lambda v: f"{int((v >= 95).sum())}/{len(v)}"),
            })
            .reset_index())


def _secao_explicabilidade(explic):
    if not explic:
        return []
    L = [
        "## Explicabilidade", "",
        "Avaliação fora da amostra (oclusão por janela no doador de teste, sem retreinar os modelos): "
        "picos positivos indicam regiões cuja remoção derruba a AUC; no teste de fidelidade, "
        "percentis próximos de 100 mostram que apagar as regiões indicadas pelos demais doadores "
        "derruba mais o desempenho do que apagar regiões ao acaso.", "",
    ]
    for cnome, tarefas_e in explic.items():
        if not tarefas_e:
            continue
        L += [f"### Cenário: {cnome}", ""]
        for tnome, info_e in tarefas_e.items():
            L += [f"#### {tnome}", ""]
            if info_e.get("fig_oclusao"):
                L += [f"![Perfis de oclusão — {tnome} ({cnome})](figuras/{info_e['fig_oclusao']})", ""]
            if info_e.get("fig_pca_lda"):
                L += [f"![Pesos e contribuição do PCA-LDA — {tnome} ({cnome})](figuras/{info_e['fig_pca_lda']})", ""]
            df_ban = info_e.get("bandas")
            if df_ban is not None and len(df_ban):
                L += ["Importância nas bandas de interesse:", "", _tabela(df_ban), ""]
            tab_fid = _resumo_fidelidade(info_e.get("fidelidade"))
            if len(tab_fid):
                L += ["Teste de fidelidade (resumo por modelo e modo de substituição):", "", _tabela(tab_fid), ""]
    return L


def _resumo_retreino(info_r):
    """Monta a tabela-resumo de ROAR/KAR na fração de 20% (ou a mais próxima) e da faixa fixa."""
    df_roar = info_r.get("roar")
    if df_roar is None or not len(df_roar):
        return pd.DataFrame(), None
    df_kar = info_r.get("kar")
    df_fx = info_r.get("faixa")
    ref_bacc = info_r.get("ref_bacc") or {}

    fracs = sorted(df_roar["fração removida"].unique())
    frac_ref = min(fracs, key=lambda f: abs(float(f) - 0.20))
    pct_rot = f"{int(round(100 * frac_ref))}%"
    sub_r = df_roar[df_roar["fração removida"] == frac_ref].set_index("modelo")
    sub_k = None
    if df_kar is not None and len(df_kar):
        fracs_k = sorted(df_kar["fração mantida"].unique())
        frac_k = min(fracs_k, key=lambda f: abs(float(f) - frac_ref))
        sub_k = df_kar[df_kar["fração mantida"] == frac_k].set_index("modelo")
    sub_f = df_fx.set_index("modelo") if (df_fx is not None and len(df_fx)) else None
    faixa_rot = str(df_fx["faixa (cm⁻¹)"].iloc[0]) if (df_fx is not None and len(df_fx) and "faixa (cm⁻¹)" in df_fx) else None

    linhas = []
    for mod in sub_r.index:
        r = sub_r.loc[mod]
        linha = {
            "modelo": mod,
            "todos os canais": ref_bacc.get(mod, float("nan")),
            f"ROAR {pct_rot} (apontadas)": r["bacc (apontadas)"],
            f"ROAR {pct_rot} (acaso, média)": r["bacc (acaso, média)"],
        }
        if "bacc (acaso, mín.)" in r.index:
            linha["ROAR abaixo de todos os sorteios"] = "sim" if r["bacc (apontadas)"] < r["bacc (acaso, mín.)"] else "não"
        if sub_k is not None and mod in sub_k.index:
            rk = sub_k.loc[mod]
            linha[f"KAR {pct_rot} (apontadas)"] = rk["bacc (só apontadas)"]
            linha[f"KAR {pct_rot} (acaso, média)"] = rk["bacc (acaso, média)"]
            if "bacc (acaso, máx.)" in rk.index:
                linha["KAR acima de todos os sorteios"] = "sim" if rk["bacc (só apontadas)"] > rk["bacc (acaso, máx.)"] else "não"
        if sub_f is not None and mod in sub_f.index:
            rf = sub_f.loc[mod]
            col_fx = f"sem {faixa_rot} cm⁻¹" if faixa_rot else "sem a faixa"
            linha[col_fx] = rf["bacc (sem a faixa)"]
            linha["bloco ao acaso (média)"] = rf["bacc (bloco ao acaso, média)"]
        linhas.append(linha)
    return pd.DataFrame(linhas), pct_rot


def _secao_retreino(retreino):
    if not retreino:
        return []
    L = [
        "## Explicabilidade com retreino (ROAR/KAR)", "",
        "Avaliação por retreino do zero (Hooker et al., 2019), aplicada apenas em tarefas binárias: "
        "no **ROAR**, as regiões apontadas pela oclusão nos demais doadores são removidas do treino e do teste e o modelo é retreinado; "
        "no **KAR**, mantêm-se apenas essas regiões. Quedas maiores no ROAR (e recuperação mais alta no KAR) em relação aos sorteios ao acaso "
        "indicam que a informação usada pelo classificador está concentrada nas regiões apontadas. "
        "**Limitação:** a ordem das regiões (e a faixa fixa, quando configurada) vem da explicabilidade desta mesma base; "
        "o teste verifica se essas regiões são necessárias para o modelo, mas não as confirma em doadores novos.", "",
    ]
    for cnome, tarefas_r in retreino.items():
        if not tarefas_r:
            continue
        L += [f"### Cenário: {cnome}", ""]
        for tnome, info_r in tarefas_r.items():
            L += [f"#### {tnome}", ""]
            if info_r.get("fig"):
                L += [f"![ROAR (remover e retreinar) — {tnome} ({cnome})](figuras/{info_r['fig']})", ""]
            tab_r, pct_rot = _resumo_retreino(info_r)
            if len(tab_r):
                L += [f"Resumo do retreino (fração de {pct_rot}: apontadas × média dos sorteios; acurácia balanceada):", "",
                      _tabela(tab_r), ""]
            if info_r.get("roar_aninhado") is not None:
                tab_a, pct_a = _resumo_retreino({"roar": info_r["roar_aninhado"], "kar": info_r.get("kar_aninhado"),
                                                 "ref_bacc": info_r.get("ref_bacc")})
                if len(tab_a):
                    L += [f"Variante com oclusão aninhada (opção `retreino.oclusao_aninhada`: a ordem das regiões vem só de doadores de treino; "
                          f"fração de {pct_a}; arquivos `retreino_roar_aninhado_*.csv` e `retreino_kar_aninhado_*.csv`):", "",
                          _tabela(tab_a), ""]
    return L


def _secao_diagnosticos(diag):
    """Subseção curta com os CSVs das opções de diagnóstico, quando ligadas (nada é escrito se todas estiverem desligadas)."""
    if not diag:
        return []
    L = []
    if diag.get("metricas_por_doador") is not None and len(diag["metricas_por_doador"]):
        L += ["### Diagnóstico: métricas por doador (`avaliacao.metricas_por_doador`)", "",
              "Colunas acrescentadas a `resultados.csv`: média da acurácia balanceada por doador completo e acurácia balanceada agregada "
              "só com os doadores que têm todas as classes da tarefa.", "", _tabela(diag["metricas_por_doador"]), ""]
    conc = diag.get("concordancia") or {}
    if conc:
        L += ["### Diagnóstico: concordância de direção entre doadores (`estatisticas.concordancia_doadores`)", "",
              "Cosseno do espectro-diferença de cada doador com a média dos demais (1 = mesma direção; negativo = direção oposta). "
              "Arquivos `concordancia_doadores_<cenário>_<tarefa>.csv`.", ""]
        for cnome, tarefas in conc.items():
            for tnome, df in tarefas.items():
                L += [f"**{tnome} ({cnome})**", "", _tabela(df), ""]
    if diag.get("teste_sinais") == "sem_empates":
        L += ["### Diagnóstico: teste de sinais sem empates (`avaliacao.teste_sinais`)", "",
              "Os doadores com acurácia balanceada igual ao acaso saem de n; a contagem está na coluna `empates` de `resultados.csv`.", ""]
    return L


def escrever(out, reg, meta, tab_cg, res, bordas, figs, hp=None, tempos_modelos=None, explic=None, retreino=None, diagnosticos=None):
    d, pre, t = reg["dados"], reg["preprocessamento"], reg["tempos"]
    L = [f"# Relatório da automação — base {reg['base']}", "",
         f"Gerado em {reg['executado_em']} pelo raman_auto {reg['versoes']['raman_auto']}. Nenhuma etapa manual.", ""]
    L += _alerta_grupos(d)
    L += _resumo_executivo(reg, res)
    L += _guia_leitura()
    L += ["## 1. Dados lidos", "",
         f"- Pasta: {d['pasta']}",
         f"- Espectros: {d['n_arquivos']} | classes (subpastas): {', '.join(f'{c} ({n})' for c, n in d['contagem_por_classe'].items())}",
         f"- Classe de referência: {d['classe_referencia']}",
         f"- Grupo independente (origem: {d['origem_do_grupo']}): {', '.join(d['grupos']) if d['grupos'] else 'não identificado'}",
         f"- Faixa: {d['faixa_cm-1'][0]:.0f} a {d['faixa_cm-1'][1]:.0f} cm⁻¹, {d['n_canais']} canais"
         + (" (interpolados para uma grade comum)" if d["interpolado_para_grade_comum"] else ""),
         f"- Arquivos ilegíveis: {len(d['arquivos_ilegiveis'])} | ignorados pela configuração: {len(d['arquivos_ignorados'])}", "",
         "Espectros aprovados por grupo e classe:", "", _tabela(tab_cg, index=True), "",
         "## 2. Pré-processamento e controle de qualidade", ""]
    if "linha_de_base_decisao" in pre:
        L.append(f"- Decisão automática da linha de base: {pre['linha_de_base_decisao']}")
    lb = pre["linha_de_base"]
    L += [f"- Recorte: {pre['recorte_cm-1']}", "- Raios cósmicos: " + (f"limiar z = {pre['raios_cosmicos']['limiar_z']}; {pre['raios_cosmicos']['espectros_corrigidos']} espectro(s) corrigido(s)"
                                  if isinstance(pre["raios_cosmicos"], dict) else str(pre["raios_cosmicos"])),
          f"- Linha de base: {lb['metodo']}" + (f" (λ = {lb['lambda']:g}, ordem {lb['ordem']})" if lb["metodo"] == "airpls" else "")
          + (" + envelope inferior" if lb["envelope_inferior"] else ""),
          f"- Suavização: {pre['suavizacao']}", f"- Normalização: {pre['normalizacao']}",
          f"- Controle de qualidade: {reg['qualidade']['n_excluidos']} excluído(s), {reg['qualidade']['n_sinalizados']} sinalizado(s) "
          f"(lista em exclusoes.csv e inventario.csv)", "",
          f"![Exemplo de pré-processamento](figuras/{figs['preprocessamento']})", "",
          f"![Controle de qualidade](figuras/{figs['qualidade']})", "",
          "## 3. Estatísticas descritivas", "",
          f"![Espectros médios por grupo experimental](figuras/{figs['medios']})", ""]
    f = reg["fontes_de_variacao"]
    L.append(f"Nas primeiras componentes principais ({f['variancia_das_PCs_%']:.0f}% da variância total), a classe explica "
             f"{f['classe_%']:.1f}%" + (f" e o grupo, dentro da classe, {f['grupo_dentro_da_classe_%']:.1f}%." if "grupo_dentro_da_classe_%" in f else "."))
    L += ["", f"![PCA e fontes de variação](figuras/{figs['pca']})", ""]
    for c, fg in figs["diferencas"].items():
        L += [f"![Espectro-diferença {c} − {d['classe_referencia']}](figuras/{fg})", ""]
    L += ["## 4. Classificação", ""]
    for cnome, ci in reg["cenarios"].items():
        L += [f"### Cenário: {cnome}", "",
              f"- Espectros: {ci['n_espectros']}" + (f" (sem os grupos {', '.join(ci['excluir_grupos'])})" if ci["excluir_grupos"] else ""),
              f"- Validação externa: {ci.get('validacao', '—')}; hiperparâmetros por validação interna só com o treino.", ""]
        rc = res[res["cenário"] == cnome]
        if not len(rc):
            continue
        cols = ["tarefa", "família", "modelo", "acurácia balanceada", "IC95% inf", "IC95% sup", "F1 macro", "MCC"] \
            + [c for c in ("acima do acaso", "grupos completos", "p (sinais, unilateral)") if c in rc]
        L += [_tabela(rc[cols]), ""]
        fc = figs["cenarios"][cnome]
        if "desempenho" in fc:
            L += [f"![Desempenho por modelo — {cnome}](figuras/{fc['desempenho']})", ""]
        for tn, fg in fc["confusao"].items():
            L += [f"![Matrizes de confusão — {tn} ({cnome})](figuras/{fg})", ""]
            if tn in fc["por_grupo"]:
                L += [f"![Acurácia por doador de teste — {tn} ({cnome})](figuras/{fc['por_grupo'][tn]})", ""]
            if tn in fc["vip"]:
                L += [f"![VIP do PLS-DA — {tn} ({cnome})](figuras/{fc['vip'][tn]})", ""]
        # resumo lineares × não lineares
        L += ["Melhor modelo de cada família:", ""]
        idx = rc.groupby(["tarefa", "família"], sort=False)["acurácia balanceada"].idxmax()
        L += [_tabela(rc.loc[idx, ["tarefa", "família", "modelo", "acurácia balanceada", "IC95% inf", "IC95% sup"]]), ""]
    L += _secao_diagnosticos(diagnosticos)
    L += _secao_explicabilidade(explic)
    L += _secao_retreino(retreino)
    tab_hp = _tabela_hp(hp)
    if len(tab_hp) or len(bordas):
        L += ["## 5. Hiperparâmetros escolhidos e escolhas na borda", ""]
        if len(tab_hp):
            L += ["### Hiperparâmetros escolhidos na validação interna", "",
                  "Moda (e faixa mínimo–máximo entre dobras externas) dos hiperparâmetros selecionados apenas dentro do treino.", "",
                  _tabela(tab_hp), ""]
        if len(bordas):
            L += ["### Escolhas na borda da grade", "",
                  "Quantas dobras externas escolheram o menor (piso) ou o maior (teto) valor da grade. Escolha frequente na borda indica grade curta.", "",
                  _tabela(bordas.groupby(["modelo", "parâmetro"], sort=False)[["dobras", "no piso", "no teto"]].sum(), index=True), ""]
    L += ["## 6. Tempo e reprodutibilidade", "",
          f"- Leitura: {t['leitura_s']:.1f} s | pré-processamento: {t['preprocessamento_s']:.1f} s | controle de qualidade: {t['controle_qualidade_s']:.1f} s",
          f"- Treino e avaliação dos modelos: {t['modelos_s'] / 60:.1f} min | total: {t['total_s'] / 60:.1f} min",
          f"- Intervenções manuais: {reg['intervencoes_manuais']}",
          f"- Redes profundas em: {reg['dispositivo_redes']}",
          f"- Semente: {reg['semente']} | versões: " + ", ".join(f"{k} {v}" for k, v in reg["versoes"].items() if v),
          f"- SHA-256 dos arquivos lidos: {d['sha256_dos_arquivos']}",
          "- Parâmetros completos em registro.json; predições por espectro em predicoes.csv.", ""]
    tab_tm = _tabela_tempos(tempos_modelos)
    if len(tab_tm):
        L += ["### Tempos por modelo", "", _tabela(tab_tm), ""]
    md = "\n".join(L)
    (out / "relatorio.md").write_text(md, encoding="utf-8")
    (out / "relatorio.html").write_text(_para_html(md, f"Automação Raman — {reg['base']}"), encoding="utf-8")
