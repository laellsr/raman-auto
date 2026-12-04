"""Automação do processamento e da classificação de espectros Raman.

Uso:
    python executar.py --dados <pasta com uma subpasta por classe>
    python executar.py --config cfgs/fenilmercurio.yaml
    python executar.py --config cfgs/fenilmercurio.yaml --bases brutos --sem-redes

Saídas (por base) em saidas/<nome da base>/: relatorio.html, relatorio.md, resultados.csv,
figuras/, inventario.csv, exclusoes.csv, predicoes.csv, registro.json.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from core import config, graficos, pipeline  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="arquivo YAML (opcional)")
    ap.add_argument("--dados", help="pasta de uma base (dispensa o YAML)")
    ap.add_argument("--bases", nargs="*", help="executa só as bases com estes nomes")
    ap.add_argument("--sem-redes", action="store_true", help="não treina as redes profundas (mais rápido)")
    ap.add_argument("--saida", help="pasta de saída (padrão: saidas/)")
    ap.add_argument("--salvar-modelos", nargs="?", const="modelos", metavar="PASTA",
                    help="salva os modelos finais em PASTA/<base>_DD-MM-AAAA_HHhMM (padrão: modelos/)")
    a = ap.parse_args()
    if not a.config and not a.dados:
        ap.error("informe --dados <pasta> ou --config <arquivo.yaml>")
    cfg = config.carregar(a.config, a.dados)
    cfg["_raiz_saida"] = str(Path(__file__).resolve().parent)      # saídas sempre ao lado deste script
    if a.saida:
        cfg["saida"] = a.saida
    if a.sem_redes:
        cfg["modelos"]["usar_redes_profundas"] = False
    if a.salvar_modelos:
        cfg["salvar_modelos"]["ativo"] = True
        cfg["salvar_modelos"]["pasta"] = a.salvar_modelos
    todos = []
    for base in cfg["bases"]:
        if a.bases and base["nome"] not in a.bases:
            continue
        cb = config.da_base(cfg, base)
        if a.sem_redes:
            cb["modelos"]["usar_redes_profundas"] = False
        todos.append(pipeline.executar_base(cb))
    if not todos:
        sys.exit("nenhuma base executada (confira --bases)")
    saida = Path(cfg["_raiz_saida"]) / cfg["saida"]
    geral = pd.concat(todos, ignore_index=True)
    if not a.bases:                                    # resumo geral só quando todas as bases rodaram
        geral.to_csv(saida / "resumo_geral.csv", index=False, encoding="utf-8")
        primeiro = geral[geral["cenário"] == geral["cenário"].iloc[0]]
        graficos.comparacao_bases(primeiro, saida / "comparacao_bases.png")
    print(f"\nPronto. Abra {saida}\\<base>\\relatorio.html")


if __name__ == "__main__":
    main()
