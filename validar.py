"""Valida dados externos com um pacote de modelos salvo pela automação.

Uso:
    python validar.py --modelos modelos/<base>_DD-MM-AAAA_HHhMM --dados <pasta>
    python validar.py --modelos ... --dados ... --modelos-usar PLS-DA SVM-RBF --cenarios completo
    python validar.py --listar [modelos/]

Pasta de dados: com uma subpasta por classe (mesmos nomes do treino) -> métricas e comparação com a CV;
sem essas subpastas -> todos os arquivos são lidos sem rótulo e o relatório traz só as predições.
Saída: saidas/validacao_<pasta dos dados>_DD-MM-AAAA_HHhMM/relatorio.html (+ CSVs e registro.json).
"""
import argparse
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ))
from core import persistencia, validacao_externa  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modelos", help="pasta de um pacote de modelos (contém manifesto.json)")
    ap.add_argument("--dados", help="pasta com os espectros a validar")
    ap.add_argument("--saida", help="pasta onde criar a validação (padrão: saidas/)")
    ap.add_argument("--cenarios", nargs="*", help="usa só estes cenários do pacote")
    ap.add_argument("--tarefas", nargs="*", help="usa só estas tarefas do pacote")
    ap.add_argument("--modelos-usar", nargs="*", help="usa só estes modelos do pacote")
    ap.add_argument("--listar", nargs="?", const=str(RAIZ / "modelos"), metavar="PASTA", help="lista os pacotes em PASTA e sai")
    a = ap.parse_args()
    if a.listar:
        for p in persistencia.listar_pacotes(a.listar):
            print(f"{p['nome']:40s} base={p['base']}  criado={p['criado_em']}  modelos={', '.join(p['modelos'])}")
        return
    if not a.modelos or not a.dados:
        ap.error("informe --modelos <pacote> e --dados <pasta> (ou --listar)")
    try:
        r = validacao_externa.validar(a.modelos, a.dados, a.saida, a.cenarios, a.tarefas, a.modelos_usar)
    except (FileNotFoundError, ValueError) as e:
        sys.exit(f"erro: {e}")
    print(f"\nPronto. Abra {r['saida'] / 'relatorio.html'}")


if __name__ == "__main__":
    main()
