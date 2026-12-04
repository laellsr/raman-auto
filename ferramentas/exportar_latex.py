# Ferramenta auxiliar do autor para exportar tabelas LaTeX e figuras para a monografia.
# NÃO é usada pelo programa principal (executar.py / core).
"""Exporta os resultados da automação para a monografia: tabelas em LaTeX e cópia das figuras.

Uso:  python ferramentas/exportar_latex.py [pasta de saídas] [pasta da monografia]
Assim, os números do texto vêm sempre dos arquivos gerados pela automação.
"""
import shutil
import sys
from pathlib import Path

import pandas as pd

AQUI = Path(__file__).resolve().parent.parent
SAIDAS = Path(sys.argv[1]) if len(sys.argv) > 1 else AQUI / "saidas"
MONO = Path(sys.argv[2]) if len(sys.argv) > 2 else AQUI.parent / "monografia_v2"
FAMILIAS = [("linear", "Lineares"), ("não linear", "Não lineares"), ("rede profunda", "Redes profundas")]


def n(v, casas=2):
    return "--" if pd.isna(v) else f"{v:.{casas}f}".replace(".", "{,}")


def tex(s):
    return str(s).replace("×", "$\\times$").replace("_", "\\_")


def tabela_geral(res, cenarios):
    """Acurácia balanceada: modelos (linhas, por família) × tarefas e cenários (colunas). Maior valor de cada coluna em negrito."""
    tarefas = list(dict.fromkeys(res["tarefa"]))
    cols = [(t, c) for t in tarefas for c in cenarios]
    piv = res.pivot_table(index="modelo", columns=["tarefa", "cenário"], values="acurácia balanceada", sort=False)
    L = ["\\begin{tabular}{l" + "rr" * len(tarefas) + "}", "\\toprule",
         " & " + " & ".join(f"\\multicolumn{{{len(cenarios)}}}{{c}}{{\\textbf{{{tex(t)}}}}}" for t in tarefas) + " \\\\",
         "\\textbf{Modelo} & " + " & ".join(tex(c).replace("completo", "todos").replace("sem\\_dia01", "sem d.~1") for _ in tarefas for c in cenarios) + " \\\\"]
    for fam, titulo in FAMILIAS:
        mods = list(dict.fromkeys(res[res["família"] == fam]["modelo"]))
        if not mods:
            continue
        L += ["\\midrule", f"\\multicolumn{{{1 + len(cols)}}}{{l}}{{\\textit{{{titulo}}}}} \\\\"]
        for m in mods:
            cel = []
            for col in cols:
                v = piv.loc[m, col] if col in piv.columns else float("nan")
                s = n(v)
                cel.append(f"\\textbf{{{s}}}" if col in piv.columns and abs(v - piv[col].max()) < 5e-4 else s)
            L.append(f"{m} & " + " & ".join(cel) + " \\\\")
    acaso = res.groupby("tarefa", sort=False)["acaso"].first()
    L += ["\\midrule", "Acaso & " + " & ".join(n(acaso[t]) for t in tarefas for _ in cenarios) + " \\\\", "\\bottomrule", "\\end{tabular}"]
    return "\n".join(L)


def tabela_detalhe(res, tarefa, cenario):
    d = res[(res["tarefa"] == tarefa) & (res["cenário"] == cenario)]
    acertos = [c for c in d.columns if c.startswith("acerto ") and d[c].notna().any()]
    L = ["\\begin{tabular}{l r c r r " + "r" * len(acertos) + " c}", "\\toprule",
         "\\textbf{Modelo} & \\textbf{AB} & \\textbf{IC 95\\%} & \\textbf{F1} & \\textbf{MCC} & "
         + " & ".join(f"\\textbf{{{c.replace('acerto ', '')}}}" for c in acertos) + " & \\textbf{Doadores} \\\\"]
    for fam, titulo in FAMILIAS:
        df = d[d["família"] == fam]
        if not len(df):
            continue
        L += ["\\midrule", f"\\multicolumn{{{6 + len(acertos)}}}{{l}}{{\\textit{{{titulo}}}}} \\\\"]
        for _, r in df.iterrows():
            doad = f"{int(r['acima do acaso'])}/{int(r['grupos completos'])}" if pd.notna(r.get("acima do acaso")) else "--"
            L.append(f"{r['modelo']} & {n(r['acurácia balanceada'])} & [{n(r['IC95% inf'])}; {n(r['IC95% sup'])}] & {n(r['F1 macro'])} & {n(r['MCC'])} & "
                     + " & ".join(n(100 * r[c], 0) + "\\%" for c in acertos) + f" & {doad} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(L)


def main():
    tab_dir, fig_dir = MONO / "Tabelas", MONO / "Figuras"
    tab_dir.mkdir(exist_ok=True)
    fig_dir.mkdir(exist_ok=True)
    for base in sorted(p for p in SAIDAS.iterdir() if (p / "resultados.csv").exists()):
        res = pd.read_csv(base / "resultados.csv")
        cenarios = list(dict.fromkeys(res["cenário"]))
        (tab_dir / f"{base.name}_geral.tex").write_text(tabela_geral(res, cenarios), encoding="utf-8")
        for t in dict.fromkeys(res["tarefa"]):
            for c in cenarios:
                nome = f"{base.name}_{t}_{c}".replace(" × ", "_x_").replace(" ", "_")
                (tab_dir / f"{nome}.tex").write_text(tabela_detalhe(res, t, c), encoding="utf-8")
        for f in (base / "figuras").glob("*.png"):
            shutil.copy2(f, fig_dir / f"{base.name}_{f.name}")
        print(f"{base.name}: tabelas em {tab_dir}, figuras em {fig_dir}")
    if (SAIDAS / "comparacao_bases.png").exists():
        shutil.copy2(SAIDAS / "comparacao_bases.png", fig_dir / "comparacao_bases.png")


if __name__ == "__main__":
    main()
