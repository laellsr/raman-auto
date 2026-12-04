"""Ponte JSON/NDJSON entre a CLI/TUI em Go (cli/) e o núcleo científico (core/).

O núcleo não é alterado por esta ponte: os eventos do `run` são obtidos
convertendo as linhas de log que `core.pipeline` imprime.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import re
import sys
import traceback
import warnings
from pathlib import Path

# Ensure matplotlib is headless and warnings/logs never pollute stdout (NDJSON/JSON)
os.environ.setdefault("MPLBACKEND", "Agg")
warnings.filterwarnings("default")
_orig_showwarning = warnings.showwarning


def _stderr_showwarning(message, category, filename, lineno, file=None, line=None):
    _orig_showwarning(message, category, filename, lineno, file=sys.stderr, line=line)


warnings.showwarning = _stderr_showwarning

# Garante que a pasta raman-auto/ esteja no sys.path para `import core` funcionar de qualquer CWD
RAIZ_DIR = Path(__file__).resolve().parent
if str(RAIZ_DIR) not in sys.path:
    sys.path.insert(0, str(RAIZ_DIR))


def _json_default(obj):
    import numpy as np

    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


for _fluxo in (sys.stdout, sys.stderr):  # no Windows o pipe sai em cp1252; a CLI em Go lê UTF-8
    if hasattr(_fluxo, "reconfigure"):
        _fluxo.reconfigure(encoding="utf-8")
_STDOUT = sys.stdout  # stdout real: durante o `run`, sys.stdout é trocado pelo conversor de logs


def _emit_json(obj: dict) -> None:
    _STDOUT.write(json.dumps(obj, ensure_ascii=False, default=_json_default) + "\n")
    _STDOUT.flush()


def _pkg_version(pkg_name: str) -> str | None:
    try:
        return importlib.metadata.version(pkg_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def cmd_doctor(_args: argparse.Namespace) -> int:
    required = ["numpy", "scipy", "scikit-learn", "pandas", "matplotlib", "pyyaml"]
    optional = ["torch"]
    packages = {}
    missing_required = []

    for pkg in required:
        ver = _pkg_version(pkg)
        packages[pkg] = ver
        if ver is None:
            missing_required.append(pkg)

    for pkg in optional:
        packages[pkg] = _pkg_version(pkg)

    cuda_available = False
    gpu_name = None
    if packages.get("torch") is not None:
        try:
            import torch

            cuda_available = bool(torch.cuda.is_available())
            if cuda_available:
                gpu_name = torch.cuda.get_device_name(0)
        except Exception:
            cuda_available = False

    _emit_json({
        "ok": len(missing_required) == 0,
        "python": sys.version.split()[0],
        "packages": packages,
        "cuda_available": cuda_available,
        "gpu_name": gpu_name,
        "missing_required": missing_required,
    })
    return 0 if len(missing_required) == 0 else 1


def _resolve_inspect_target(args: argparse.Namespace) -> tuple[Path, dict]:
    from core import config as cfg_mod

    if args.config:
        cfg = cfg_mod.carregar(caminho=args.config)
        base = cfg["bases"][0]
        bcfg = cfg_mod.da_base(cfg, base)
        pasta = Path(bcfg["pasta"])
        dcfg = bcfg["dados"]
    elif args.dados:
        cfg = cfg_mod.carregar(pasta_dados=args.dados)
        base = cfg["bases"][0]
        bcfg = cfg_mod.da_base(cfg, base)
        pasta = Path(bcfg["pasta"])
        dcfg = bcfg["dados"]
    else:
        raise ValueError("Informe --dados <dir> ou --config <yaml>.")

    if getattr(args, "regex", None):
        dcfg["grupo"]["regex"] = args.regex
    return pasta, dcfg


def _build_recommendations(info: dict, pedestal_mediano: float, recomenda_airpls: bool) -> list[dict]:
    recs = []
    n_arq = info.get("n_arquivos", 0)
    origem = info.get("origem_do_grupo", "nenhum")
    grupos = info.get("grupos", [])
    ilegiveis = info.get("arquivos_ilegiveis", [])

    if origem == "nenhum" or len(grupos) <= 1:
        recs.append({
            "level": "warning",
            "title": "Grupos de doadores/sessões não detectados",
            "detail": "Sem grupos distintos, a validação cruzada não pode isolar doadores/sessões, aumentando o risco de vazamento de dados.",
            "action": "Ajuste --regex para capturar o identificador do doador/sessão no nome do arquivo ou organize em subpastas.",
        })
    else:
        recs.append({
            "level": "info",
            "title": f"{len(grupos)} grupos detectados ({origem})",
            "detail": f"Validação agrupada será aplicada automaticamente sobre: {', '.join(map(str, grupos[:6]))}{'...' if len(grupos) > 6 else ''}.",
            "action": "Nenhuma ação necessária.",
        })

    if recomenda_airpls:
        recs.append({
            "level": "tip",
            "title": f"Pedestal de fluorescência elevado ({pedestal_mediano:.3f})",
            "detail": "O fundo mediano ultrapassa 5% do máximo espectral.",
            "action": "Use --linha-base airpls (ou auto) para remover fluorescência antes da classificação.",
        })
    else:
        recs.append({
            "level": "info",
            "title": f"Pedestal de fundo baixo ({pedestal_mediano:.3f})",
            "detail": "Os espectros já apresentam linha de base baixa.",
            "action": "O modo --linha-base auto preservará o espectro bruto.",
        })

    if n_arq < 30:
        recs.append({
            "level": "warning",
            "title": f"Amostragem pequena ({n_arq} espectros)",
            "detail": "Poucos espectros podem gerar intervalos de confiança amplos e instabilidade em redes profundas.",
            "action": "Considere usar --sem-redes para focar nos modelos clássicos.",
        })

    if ilegiveis:
        exemplos = ", ".join(x["arquivo"] if isinstance(x, dict) else str(x) for x in ilegiveis[:3])
        recs.append({
            "level": "warning",
            "title": f"{len(ilegiveis)} arquivo(s) ilegível(is) encontrado(s)",
            "detail": f"Exemplos: {exemplos}",
            "action": "Verifique o formato e separadores dos arquivos listados.",
        })

    cuda_ok = False
    try:
        import torch
        cuda_ok = bool(torch.cuda.is_available())
    except Exception:
        pass

    if cuda_ok:
        recs.append({
            "level": "info",
            "title": "GPU CUDA disponível",
            "detail": "Redes profundas (Deep CNN, SANet, RamanNet) podem ser treinadas com aceleração por GPU.",
            "action": "Execução completa recomendada.",
        })
    else:
        recs.append({
            "level": "tip",
            "title": "Execução em CPU (sem CUDA)",
            "detail": "Redes profundas serão significativamente mais lentas em CPU.",
            "action": "Use --sem-redes para rodadas rápidas com modelos clássicos.",
        })

    return recs


def cmd_inspect(args: argparse.Namespace) -> int:
    import numpy as np
    from core import dados

    pasta, dcfg = _resolve_inspect_target(args)
    meta, X_bruto, wn_bruto, info = dados.ler_base(pasta, dcfg)

    max_por_esp = np.maximum(np.max(X_bruto, axis=1), 1e-12)
    pedestal_mediano = float(np.median(np.median(X_bruto, axis=1) / max_por_esp))
    recomenda_airpls = bool(pedestal_mediano > 0.05)

    diffs = np.diff(wn_bruto)
    passo_mediano = float(np.median(np.abs(diffs))) if len(diffs) else 0.0
    sample_files = meta["caminho"].head(8).tolist() if "caminho" in meta.columns else []

    recommendations = _build_recommendations(info, pedestal_mediano, recomenda_airpls)

    _emit_json({
        "ok": True,
        "pasta": str(pasta),
        "n_arquivos": int(info.get("n_arquivos", len(meta))),
        "classes": info.get("classes", []),
        "classe_referencia": info.get("classe_referencia"),
        "contagem_por_classe": info.get("contagem_por_classe", {}),
        "origem_do_grupo": info.get("origem_do_grupo", "nenhum"),
        "grupos": info.get("grupos", []),
        "n_canais": int(X_bruto.shape[1]),
        "faixa_cm1": [float(wn_bruto.min()), float(wn_bruto.max())],
        "passo_mediano_cm1": passo_mediano,
        "interpolado": bool(info.get("interpolado_para_grade_comum", False)),
        "pedestal_mediano": pedestal_mediano,
        "recomenda_airpls": recomenda_airpls,
        "arquivos_ilegiveis": info.get("arquivos_ilegiveis", []),
        "sample_files": sample_files,
        "recommendations": recommendations,
    })
    return 0


def _downsample(wn, *arrays, max_points: int):
    import numpy as np

    n = len(wn)
    if n <= max_points or max_points <= 0:
        return (wn, *arrays)
    idx = np.linspace(0, n - 1, max_points, dtype=int)
    return (wn[idx], *[a[idx] if a is not None else None for a in arrays])


def _load_preview_data(target: Path, dcfg: dict):
    import numpy as np
    import pandas as pd
    from core import dados

    extensoes = set(dcfg.get("extensoes", [".txt", ".csv", ".dat", ".asc"]))

    if target.is_file():
        wn, y = dados._ler_espectro(target)
        siblings = sorted(
            p.name for p in target.parent.iterdir()
            if p.is_file() and p.suffix.lower() in extensoes
        )
        if target.name not in siblings:
            siblings = [target.name]
        meta = pd.DataFrame({"caminho": [target.name], "classe": [target.parent.name]})
        info = {"classes": [target.parent.name]}
        return meta, np.asarray([y], dtype=float), np.asarray(wn, dtype=float), info, siblings, True

    # Check if target has class subfolders
    subdirs = [p for p in target.iterdir() if p.is_dir()]
    if subdirs:
        meta, X_bruto, wn_bruto, info = dados.ler_base(target, dcfg)
        files = meta["caminho"].astype(str).tolist() if "caminho" in meta.columns else []
        return meta, X_bruto, wn_bruto, info, files, False

    # Flat folder containing spectrum files directly
    arq_list = sorted(
        p for p in target.iterdir()
        if p.is_file() and p.suffix.lower() in extensoes
    )
    if not arq_list:
        raise ValueError(f"Nenhum arquivo espectral encontrado em {target}")

    leituras = []
    nomes = []
    for p in arq_list:
        try:
            wn_i, y_i = dados._ler_espectro(p)
            leituras.append((wn_i, y_i))
            nomes.append(p.name)
        except Exception:
            continue
    if not leituras:
        raise ValueError(f"Não foi possível ler espectros em {target}")

    wn0 = leituras[0][0]
    mesma_grade = all(len(w) == len(wn0) and np.allclose(w, wn0, atol=1e-6) for w, _ in leituras)
    if mesma_grade:
        wn_bruto = wn0
        X_bruto = np.vstack([y for _, y in leituras])
    else:
        lo = max(w.min() for w, _ in leituras)
        hi = min(w.max() for w, _ in leituras)
        mask0 = (wn0 >= lo) & (wn0 <= hi)
        wn_bruto = wn0[mask0]
        X_bruto = np.vstack([np.interp(wn_bruto, w, y) for w, y in leituras])

    cls_name = target.name
    meta = pd.DataFrame({"caminho": nomes, "classe": [cls_name] * len(nomes)})
    info = {"classes": [cls_name]}
    return meta, X_bruto, wn_bruto, info, nomes, False


def cmd_preview(args: argparse.Namespace) -> int:
    import tempfile
    import numpy as np
    from core import config as cfg_mod, preprocessamento as pp

    target = Path(args.dados).resolve()
    cfg = cfg_mod.carregar(pasta_dados=str(target.parent if target.is_file() else target))
    bcfg = cfg_mod.da_base(cfg, cfg["bases"][0])
    meta, X_bruto, wn_bruto, info, files, is_single_file = _load_preview_data(target, bcfg["dados"])
    X_proc, wn_proc, extras, _ = pp.preprocessar(X_bruto, wn_bruto, bcfg["preprocessamento"])

    stage = "proc" if getattr(args, "preprocessado", False) else args.stage
    mode = "single" if is_single_file else args.mode
    series = []
    title = ""
    mb = (wn_bruto >= wn_proc.min()) & (wn_bruto <= wn_proc.max())
    X_raw_aligned = X_bruto[:, mb] if mb.sum() == len(wn_proc) else X_bruto
    wn_base = wn_proc if mb.sum() == len(wn_proc) else wn_bruto

    if mode == "single":
        idx = 0
        if args.arquivo and "caminho" in meta.columns:
            matches = meta.index[meta["caminho"].astype(str).str.contains(args.arquivo, regex=False)].tolist()
            if matches:
                idx = matches[0]
        nome_arq = str(meta["caminho"].iloc[idx]) if "caminho" in meta.columns else f"espectro_{idx}"
        title = f"Espectro: {nome_arq}"
        if stage == "raw":
            raw_y = X_raw_aligned[idx]
            base_y = extras["linha_base"][idx] if extras.get("linha_base") is not None else None
            wn_ds, raw_ds, base_ds = _downsample(wn_base, raw_y, base_y, max_points=args.max_points)
            series.append({"name": "Bruto", "kind": "raw", "y": raw_ds.tolist()})
            if base_ds is not None:
                series.append({"name": "Linha de base", "kind": "baseline", "y": base_ds.tolist()})
        else:
            proc_y = X_proc[idx]
            wn_ds, proc_ds = _downsample(wn_proc, proc_y, max_points=args.max_points)
            series.append({"name": "Pré-processado", "kind": "proc", "y": proc_ds.tolist()})
    else:
        title = f"Médias por classe ({Path(args.dados).name})"
        classes = info.get("classes", sorted(meta["classe"].unique().tolist()))
        wn_active = wn_base if stage == "raw" else wn_proc
        wn_ds = _downsample(wn_active, max_points=args.max_points)[0]
        for cls in classes:
            mask = (meta["classe"] == cls).to_numpy()
            if not mask.any():
                continue
            if stage == "raw":
                mean_raw = np.mean(X_raw_aligned[mask], axis=0)
                _, mean_ds = _downsample(wn_base, mean_raw, max_points=args.max_points)
                series.append({"name": str(cls), "kind": "raw", "y": mean_ds.tolist()})
            else:
                mean_proc = np.mean(X_proc[mask], axis=0)
                _, mean_ds = _downsample(wn_proc, mean_proc, max_points=args.max_points)
                series.append({"name": str(cls), "kind": "proc", "y": mean_ds.tolist()})
        if stage == "raw" and extras.get("linha_base") is not None:
            mean_base = np.mean(extras["linha_base"], axis=0)
            _, base_ds = _downsample(wn_proc, mean_base, max_points=args.max_points)
            series.append({"name": "Linha de base média", "kind": "baseline", "y": base_ds.tolist()})

    png_path = None
    save_png_target = args.save_png
    if not save_png_target and getattr(args, "png", False):
        save_png_target = str(Path(tempfile.gettempdir()) / f"raman_preview_{mode}_{stage}.png")

    if save_png_target:
        import matplotlib.pyplot as plt

        out_png = Path(save_png_target)
        out_png.parent.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(8, 4), dpi=120)
        for s in series:
            ls = "--" if s["kind"] == "baseline" else "-"
            ax.plot(wn_ds, s["y"], label=s["name"], linestyle=ls, linewidth=1.3)
        ax.set_title(title)
        ax.set_xlabel("Deslocamento Raman (cm⁻¹)")
        ax.set_ylabel("Intensidade (u.a.)")
        ax.legend(frameon=False, fontsize=8)
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(out_png)
        plt.close(fig)
        png_path = str(out_png.resolve())

    _emit_json({
        "ok": True,
        "mode": mode,
        "stage": stage,
        "title": title,
        "wn": wn_ds.tolist(),
        "series": series,
        "files": files,
        "png_path": png_path,
    })
    return 0


# ---------------------------------------------------------------- run: log -> NDJSON
_RE_INICIO = re.compile(r"== Base '(?P<base>.+)': lendo (?P<pasta>.+)$")
_RE_LEITURA = re.compile(r"^\s*\d+ espectros \|")
_RE_PREP = re.compile(r"^\s*pré-processamento: .* \| QC:")
_RE_MODELO = re.compile(
    r"^\s*\[(?P<cen>[^\]]+)\]\s+(?P<tarefa>.+?)\s{2,}(?P<modelo>\S.*?)\s+bacc = (?P<bacc>[-\d.]+) "
    r"\((?:sementes: [^;]*; )?(?P<dt>[\d.]+) s\)$")
_RE_PACOTE = re.compile(r"pacote de modelos: (?P<pasta>.+) \((?P<n>\d+) modelos\)$")
_RE_FINAL = re.compile(r"^\s*\[(?P<cen>[^\]]+)\]\s+(?P<tarefa>.+?)\s{2,}(?P<modelo>\S.*?)\s+modelo final salvo \((?P<dt>[\d.]+) s\)$")
_RE_FIM = re.compile(r"== Base '(?P<base>.+)' concluída em (?P<dt>[\d.]+) s -> (?P<out>.+)$")
_REDES = {"Deep CNN", "SANet", "RamanNet"}


class _LogParaEventos:
    """Substitui sys.stdout durante `core.pipeline.executar_base`: cada linha de log vira um evento NDJSON."""

    def __init__(self, base: str):
        self.base = base
        self._buf = ""

    def write(self, texto: str) -> int:
        self._buf += texto
        while "\n" in self._buf:
            linha, self._buf = self._buf.split("\n", 1)
            self._linha(linha)
        return len(texto)

    def flush(self) -> None:
        if self._buf.strip():
            self._linha(self._buf)
        self._buf = ""

    def _linha(self, linha: str) -> None:
        msg = re.sub(r"^\[\d{2}:\d{2}:\d{2}\] ", "", linha.rstrip())
        if not msg.strip():
            return
        ev = {"base": self.base, "message": msg.strip()}
        if _RE_INICIO.search(msg):
            ev.update(event="stage", stage="leitura")
        elif _RE_LEITURA.search(msg):
            ev.update(event="stage", stage="preprocessamento")
        elif _RE_PREP.search(msg):
            _emit_json({**ev, "event": "stage", "stage": "qc"})
            ev = {"base": self.base, "event": "stage", "stage": "modelos",
                  "message": "Avaliando modelos clássicos e redes profundas"}
        elif (m := _RE_MODELO.search(msg)):
            modelo = m["modelo"].strip()
            ev.update(event="model_done", cenario=m["cen"], tarefa=m["tarefa"].strip(), modelo=modelo,
                      familia="rede profunda" if modelo in _REDES else "",
                      bacc=float(m["bacc"]), tempo_s=float(m["dt"]))
        elif (m := _RE_FINAL.search(msg)):
            ev.update(event="model_saved", cenario=m["cen"], tarefa=m["tarefa"].strip(), modelo=m["modelo"].strip(),
                      tempo_s=float(m["dt"]))
        elif (m := _RE_PACOTE.search(msg)):
            ev.update(event="models_saved", pacote_dir=m["pasta"].strip(), n_modelos=int(m["n"]))
        elif (m := _RE_FIM.search(msg)):
            out = Path(m["out"].strip())
            _emit_json({**ev, "event": "stage", "stage": "relatorio"})
            ev.update(event="base_done", saida_dir=str(out), relatorio_html=str(out / "relatorio.html"),
                      tempo_s=float(m["dt"]))
        else:
            ev.update(event="log")
        _emit_json(ev)


def cmd_run(args: argparse.Namespace) -> int:
    from core import config as cfg_mod, pipeline

    cfg = cfg_mod.carregar(caminho=args.config, pasta_dados=args.dados)
    if args.bases:
        wanted = {b.strip() for b in args.bases.split(",") if b.strip()}
        cfg["bases"] = [b for b in cfg["bases"] if b["nome"] in wanted]
        if not cfg["bases"]:
            raise ValueError(f"Nenhuma base correspondente a: {args.bases}")

    if args.sem_redes:
        cfg["modelos"]["usar_redes_profundas"] = False
    if args.saida:
        cfg["_raiz_saida"] = str(Path(args.saida).resolve())
        cfg["saida"] = "."
    if args.regex:
        cfg["dados"]["grupo"]["regex"] = args.regex
    if args.sem_explicabilidade:
        cfg["explicabilidade"]["ativo"] = False
    if args.retreino:
        cfg["retreino"]["ativo"] = True
    if args.normalizacao:
        cfg["preprocessamento"]["normalizacao"] = args.normalizacao
    if args.linha_base:
        cfg["preprocessamento"]["linha_de_base"]["metodo"] = args.linha_base
    if args.salvar_modelos:
        cfg["salvar_modelos"]["ativo"] = True
        pm = Path(args.salvar_modelos)
        cfg["salvar_modelos"]["pasta"] = str(pm if pm.is_absolute() else RAIZ_DIR / pm)

    _emit_json({
        "event": "start",
        "bases": [b["nome"] for b in cfg["bases"]],
        "usar_redes_profundas": bool(cfg["modelos"]["usar_redes_profundas"]),
    })

    for b in cfg["bases"]:
        bcfg = cfg_mod.da_base(cfg, b)
        conversor = _LogParaEventos(bcfg["nome"])
        stdout_real = sys.stdout
        sys.stdout = conversor
        try:
            pipeline.executar_base(bcfg)
        finally:
            conversor.flush()
            sys.stdout = stdout_real

    _emit_json({"event": "complete", "n_bases": len(cfg["bases"])})
    return 0


def cmd_results(args: argparse.Namespace) -> int:
    import pandas as pd

    saida = Path(args.saida).resolve()
    bases_out, validacoes = [], []
    if saida.exists():
        for reg_path in sorted(saida.rglob("registro.json")):
            base_dir = reg_path.parent
            try:
                reg = json.loads(reg_path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if "pacote_base" in reg:                      # pasta de validação externa, não de uma base
                validacoes.append(_resumo_validacao(reg_path.parent, reg))
                continue

            res_csv = base_dir / "resultados.csv"
            resultados = []
            best_model = None
            best_bacc = None
            if res_csv.exists():
                df = pd.read_csv(res_csv)
                for row in df.to_dict(orient="records"):
                    resultados.append({
                        "cenario": str(row.get("cenário", row.get("cenario", ""))),
                        "tarefa": str(row.get("tarefa", "")),
                        "modelo": str(row.get("modelo", "")),
                        "familia": str(row.get("família", row.get("familia", ""))),
                        "bacc": float(row.get("acurácia balanceada", row.get("bacc", 0.0))),
                        "ic_inf": float(row.get("IC95% inf", row.get("ic_inf", 0.0))),
                        "ic_sup": float(row.get("IC95% sup", row.get("ic_sup", 0.0))),
                        "f1_macro": float(row.get("F1 macro", row.get("f1_macro", 0.0))),
                        "mcc": float(row.get("MCC", row.get("mcc", 0.0))),
                        "acaso": float(row.get("acaso", 0.0)),
                        "n": int(row.get("n", 0)),
                    })
                resultados.sort(key=lambda r: r.get("bacc", 0.0), reverse=True)
                bacc_col = "acurácia balanceada" if "acurácia balanceada" in df.columns else None
                if bacc_col and len(df):
                    idx_best = df[bacc_col].idxmax()
                    best_model = str(df.loc[idx_best, "modelo"]) if "modelo" in df.columns else None
                    best_bacc = float(df.loc[idx_best, bacc_col])

            figuras = []
            fig_dir = base_dir / "figuras"
            if fig_dir.exists():
                for png in sorted(fig_dir.glob("*.png")):
                    figuras.append({"nome": png.name, "caminho": str(png)})

            html_path = base_dir / "relatorio.html"
            dados_info = reg.get("dados", {})
            bases_out.append({
                "nome": reg.get("base", base_dir.name),
                "executado_em": reg.get("executado_em"),
                "relatorio_html": str(html_path) if html_path.exists() else None,
                "saida_dir": str(base_dir),
                "n_espectros": dados_info.get("n_arquivos"),
                "classes": dados_info.get("classes", []),
                "grupos": dados_info.get("grupos", []),
                "best_model": best_model,
                "best_bacc": best_bacc,
                "resultados": resultados,
                "figuras": figuras,
            })

    _emit_json({"ok": True, "saida": str(saida), "bases": bases_out, "validacoes": validacoes})
    return 0


def _num(v):
    try:
        f = float(v)
        return None if f != f else f
    except (TypeError, ValueError):
        return None


def _resumo_validacao(pasta: Path, reg: dict) -> dict:
    import pandas as pd
    metricas = []
    arq = pasta / "metricas.csv"
    if arq.exists():
        for row in pd.read_csv(arq).to_dict(orient="records"):
            metricas.append({"cenario": str(row.get("cenário", "")), "tarefa": str(row.get("tarefa", "")),
                             "modelo": str(row.get("modelo", "")), "familia": str(row.get("família", "")),
                             "n": int(row.get("n", 0) or 0), "acaso": _num(row.get("acaso")),
                             "ab_externa": _num(row.get("AB externa")), "ic_inf": _num(row.get("IC externa inf")),
                             "ic_sup": _num(row.get("IC externa sup")), "ab_cv": _num(row.get("AB CV")),
                             "diferenca": _num(row.get("diferença (externa − CV)")),
                             "previstos": {k.replace("previstos ", ""): _num(v) for k, v in row.items()
                                           if str(k).startswith("previstos ") and _num(v) is not None}})
    html = pasta / "relatorio.html"
    dados = reg.get("dados") or {}
    return {"nome": pasta.name, "saida_dir": str(pasta), "executado_em": reg.get("executado_em"),
            "pacote": reg.get("pacote"), "pacote_base": reg.get("pacote_base"),
            "dados": dados.get("pasta"), "rotulado": dados.get("rotulado"),
            "n_incluidos": reg.get("n_incluidos"), "n_excluidos": reg.get("n_excluidos"),
            "alertas": reg.get("alertas", []), "avisos_de_versao": reg.get("avisos_de_versao", []),
            "relatorio_html": str(html) if html.exists() else None, "metricas": metricas}


_RE_VAL_INICIO = re.compile(r"== Validação: pacote '(?P<pacote>.+)' \(base (?P<base>.+)\) \| dados (?P<dados>.+)$")
_RE_VAL_LEITURA = re.compile(r"^\s*(?P<n>\d+) espectros \| rótulos: (?P<rot>sim|não)")
_RE_VAL_PREP = re.compile(r"^\s*pré-processamento do treino aplicado")
_RE_VAL_AB = re.compile(r"^\s*\[(?P<cen>[^\]]+)\]\s+(?P<tarefa>.+?)\s{2,}(?P<modelo>\S.*?)\s+AB externa = (?P<ab>[-\d.]+) "
                        r"\(CV (?P<cv>[-\w.]+); (?P<dt>[\d.]+) s\)$")
_RE_VAL_PRED = re.compile(r"^\s*\[(?P<cen>[^\]]+)\]\s+(?P<tarefa>.+?)\s{2,}(?P<modelo>\S.*?)\s+predições: (?P<props>.+) \((?P<dt>[\d.]+) s\)$")
_RE_VAL_FIM = re.compile(r"== Validação concluída em (?P<dt>[\d.]+) s -> (?P<out>.+)$")


class _LogValidacao(_LogParaEventos):
    """Como `_LogParaEventos`, para `core.validacao_externa.validar`."""

    def _linha(self, linha: str) -> None:
        msg = re.sub(r"^\[\d{2}:\d{2}:\d{2}\] ", "", linha.rstrip())
        if not msg.strip():
            return
        ev = {"message": msg.strip()}
        if (m := _RE_VAL_INICIO.search(msg)):
            ev.update(event="stage", stage="leitura", pacote=m["pacote"], base=m["base"], dados=m["dados"].strip())
        elif (m := _RE_VAL_LEITURA.search(msg)):
            ev.update(event="stage", stage="preprocessamento", n_espectros=int(m["n"]), rotulado=m["rot"] == "sim")
        elif _RE_VAL_PREP.search(msg):
            ev.update(event="stage", stage="predicao")
        elif "ALERTA:" in msg:
            ev.update(event="alert", alerta=msg.split("ALERTA:", 1)[1].strip())
        elif (m := _RE_VAL_AB.search(msg)):
            ev.update(event="model_done", cenario=m["cen"], tarefa=m["tarefa"].strip(), modelo=m["modelo"].strip(),
                      ab_externa=float(m["ab"]), ab_cv=_num(m["cv"]), tempo_s=float(m["dt"]))
        elif (m := _RE_VAL_PRED.search(msg)):
            props = {}
            for parte in m["props"].split(", "):
                c, _, v = parte.rpartition(" ")
                x = _num(v.rstrip("%"))
                props[c] = None if x is None else x / 100
            ev.update(event="model_done", cenario=m["cen"], tarefa=m["tarefa"].strip(), modelo=m["modelo"].strip(),
                      previstos=props, tempo_s=float(m["dt"]))
        elif (m := _RE_VAL_FIM.search(msg)):
            out = Path(m["out"].strip())
            ev.update(event="validation_done", saida_dir=str(out), relatorio_html=str(out / "relatorio.html"),
                      tempo_s=float(m["dt"]))
        else:
            ev.update(event="log")
        _emit_json(ev)


def _lista(v):
    return [x.strip() for x in v.split(",") if x.strip()] if v else None


def _resolver_pacote(nome: str) -> Path:
    """Aceita o caminho do pacote, só o nome de uma pasta em modelos/, ou "ultimo" (o mais recente em modelos/)."""
    from core import persistencia
    p = Path(nome)
    if persistencia.eh_pacote(p):
        return p.resolve()
    raiz = RAIZ_DIR / "modelos"
    if nome in ("ultimo", "último"):
        pacotes = persistencia.listar_pacotes(raiz) if raiz.exists() else []
        if not pacotes:
            raise FileNotFoundError(f"nenhum pacote de modelos em {raiz}")
        return Path(pacotes[0]["pasta"])
    if persistencia.eh_pacote(raiz / nome):
        return raiz / nome
    raise FileNotFoundError(f"pacote de modelos não encontrado: {nome} (nem em {raiz})")


def cmd_validate(args: argparse.Namespace) -> int:
    from core import validacao_externa

    args.modelos = str(_resolver_pacote(args.modelos))

    _emit_json({"event": "start", "pacote": str(Path(args.modelos).resolve()), "dados": str(Path(args.dados).resolve())})
    conversor = _LogValidacao("")
    stdout_real = sys.stdout
    sys.stdout = conversor
    try:
        r = validacao_externa.validar(args.modelos, args.dados, args.saida, _lista(args.cenarios),
                                      _lista(args.tarefas), _lista(args.modelos_usar))
    finally:
        conversor.flush()
        sys.stdout = stdout_real
    reg = json.loads((r["saida"] / "registro.json").read_text(encoding="utf-8"))
    _emit_json({"event": "complete", **_resumo_validacao(r["saida"], reg)})
    return 0


def cmd_models(args: argparse.Namespace) -> int:
    from core import persistencia

    raiz = Path(args.pasta).resolve()
    _emit_json({"ok": True, "pasta": str(raiz), "pacotes": persistencia.listar_pacotes(raiz) if raiz.exists() else []})
    return 0


def cmd_init(args: argparse.Namespace) -> int:
    import numpy as np
    from core import config as cfg_mod, dados

    cfg = cfg_mod.carregar(pasta_dados=args.dados)
    bcfg = cfg_mod.da_base(cfg, cfg["bases"][0])
    if args.regex:
        bcfg["dados"]["grupo"]["regex"] = args.regex

    _, X_bruto, _, info = dados.ler_base(bcfg["pasta"], bcfg["dados"])
    max_por_esp = np.maximum(np.max(X_bruto, axis=1), 1e-12)
    pedestal = float(np.median(np.median(X_bruto, axis=1) / max_por_esp))
    linha_base = "airpls" if pedestal > 0.05 else "auto"

    nome = args.nome or Path(args.dados).resolve().name
    regex_val = args.regex or r"(dia\d+)"
    usar_redes = "false" if args.sem_redes else "true"

    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        rel_dados = os.path.relpath(Path(args.dados).resolve(), out_path.parent).replace("\\", "/")
    except ValueError:
        rel_dados = str(Path(args.dados).resolve())

    yaml_text = f"""# Configuração gerada automaticamente pela ponte raman-auto (bridge.py)
# Classes detectadas: {info.get('classes', [])}
# Grupos detectados ({info.get('origem_do_grupo', 'nenhum')}): {info.get('grupos', [])}

semente: 0
saida: saidas

dados:
  classe_referencia: auto
  grupo:
    origem: auto
    regex: "{regex_val}"

preprocessamento:
  linha_de_base:
    metodo: {linha_base}
  normalizacao: area

modelos:
  usar_redes_profundas: {usar_redes}

bases:
  - nome: {nome}
    pasta: "{rel_dados}"
"""
    out_path.write_text(yaml_text, encoding="utf-8")
    _emit_json({"ok": True, "path": str(out_path)})
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="bridge.py", description="JSON/NDJSON bridge for raman-auto core")
    sub = p.add_subparsers(dest="subcommand", required=True)

    sub.add_parser("doctor", help="Check Python environment and dependencies")

    p_insp = sub.add_parser("inspect", help="Inspect a Raman dataset directory or YAML config")
    p_insp.add_argument("--dados", help="Dataset directory")
    p_insp.add_argument("--config", help="YAML config path")
    p_insp.add_argument("--regex", help="Group regex override")

    p_prev = sub.add_parser("preview", help="Preview raw and preprocessed spectra")
    p_prev.add_argument("--dados", required=True, help="Dataset directory")
    p_prev.add_argument("--arquivo", help="Relative file path for single mode")
    p_prev.add_argument("--mode", choices=["means", "single"], default="means")
    p_prev.add_argument("--stage", choices=["raw", "proc"], default="proc")
    p_prev.add_argument("--preprocessado", action="store_true", help="Alias for --stage proc")
    p_prev.add_argument("--max-points", type=int, default=240)
    p_prev.add_argument("--png", action="store_true", help="Save PNG to temp directory")
    p_prev.add_argument("--save-png", help="Optional path to save preview PNG")

    p_run = sub.add_parser("run", help="Run the full Raman pipeline streaming NDJSON")
    p_run.add_argument("--config", help="YAML config path")
    p_run.add_argument("--dados", help="Dataset directory")
    p_run.add_argument("--bases", help="Comma-separated base names")
    p_run.add_argument("--sem-redes", action="store_true")
    p_run.add_argument("--saida", help="Output root directory")
    p_run.add_argument("--regex", help="Group regex override")
    p_run.add_argument("--sem-explicabilidade", action="store_true", help="Desliga a etapa de explicabilidade")
    p_run.add_argument("--retreino", action="store_true", help="Liga o retreino ROAR/KAR")
    p_run.add_argument("--normalizacao", choices=["area", "l2", "max", "snv", "nenhuma"])
    p_run.add_argument("--linha-base", choices=["auto", "airpls", "nenhuma"])
    p_run.add_argument("--salvar-modelos", nargs="?", const="modelos", metavar="PASTA",
                       help="Salva os modelos finais em PASTA/<base>_DD-MM-AAAA_HHhMM")

    p_val = sub.add_parser("validate", help="Validate external data with a saved model package (NDJSON)")
    p_val.add_argument("--modelos", required=True, help="Model package directory (has manifesto.json)")
    p_val.add_argument("--dados", required=True, help="Directory with the spectra to validate")
    p_val.add_argument("--saida", help="Output root directory (default: saidas/)")
    p_val.add_argument("--cenarios", help="Comma-separated scenarios to use")
    p_val.add_argument("--tarefas", help="Comma-separated tasks to use")
    p_val.add_argument("--modelos-usar", help="Comma-separated model names to use")

    p_mod = sub.add_parser("models", help="List saved model packages")
    p_mod.add_argument("--pasta", default=str(RAIZ_DIR / "modelos"), help="Packages root directory")

    p_res = sub.add_parser("results", help="Scan output directory for completed bases")
    p_res.add_argument("--saida", required=True, help="Output directory to scan")

    p_init = sub.add_parser("init", help="Generate a YAML config from a dataset directory")
    p_init.add_argument("--dados", required=True, help="Dataset directory")
    p_init.add_argument("--out", required=True, help="Output YAML path")
    p_init.add_argument("--nome", help="Base name")
    p_init.add_argument("--regex", help="Group regex")
    p_init.add_argument("--sem-redes", action="store_true")

    return p


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    dispatch = {
        "doctor": cmd_doctor,
        "inspect": cmd_inspect,
        "preview": cmd_preview,
        "run": cmd_run,
        "results": cmd_results,
        "init": cmd_init,
        "validate": cmd_validate,
        "models": cmd_models,
    }
    try:
        return dispatch[args.subcommand](args)
    except Exception as exc:
        if args.subcommand in ("run", "validate"):
            _emit_json({"event": "error", "error": str(exc), "traceback": traceback.format_exc()})
        else:
            _emit_json({"ok": False, "error": str(exc), "traceback": traceback.format_exc()})
        return 1


if __name__ == "__main__":
    sys.exit(main())
