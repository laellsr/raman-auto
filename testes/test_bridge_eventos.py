"""As linhas de log do core viram eventos com a tarefa e o modelo certos, inclusive com nomes longos."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import bridge  # noqa: E402


def _ler(regex, linha):
    m = regex.search(linha)
    assert m, linha
    return m["tarefa"].strip(), m["modelo"].strip()


def test_tarefa_longa_e_modelo_com_espaco():
    # tarefa com mais de 22 caracteres: o separador de dois espaços tem que existir
    t = "Controle × Fenilmercurio1"
    assert _ler(bridge._RE_MODELO, f"   [completo] {t:22s}  {'Random Forest':14s} bacc = 0.485 (37 s)") == (t, "Random Forest")
    assert _ler(bridge._RE_FINAL, f"   [completo] {t:22s}  {'LDA':14s} modelo final salvo (0 s)") == (t, "LDA")
    assert _ler(bridge._RE_VAL_AB, f"   [completo] {t:22s}  {'PLS-DA':14s} AB externa = 0.894 (CV 0.595; 1 s)") == (t, "PLS-DA")
    assert _ler(bridge._RE_VAL_PRED,
                f"   [sem_dia01] {'3 classes':22s}  {'Deep CNN':14s} predições: Controle 62%, FM1 38% (2 s)") == ("3 classes", "Deep CNN")


def test_redes_com_sementes():
    linha = f"   [completo] {'Controle × FM1':22s}  {'RamanNet':14s} bacc = 0.620 (sementes: 0.61, 0.63; 12 s)"
    assert _ler(bridge._RE_MODELO, linha) == ("Controle × FM1", "RamanNet")
