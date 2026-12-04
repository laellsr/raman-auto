"""Verifica, em bases sintéticas, os ramos de decisão da automação que a base do TCC não aciona (E12).

Rodar: `pytest raman-auto/testes/test_ramos.py` (cerca de 1 min; sem redes, sem explicabilidade, sem retreino).
"""
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "exemplos"))

from core import config as cfmod, pipeline                      # noqa: E402
from gerar_bases_de_teste import ESPERADO, gerar                 # noqa: E402

EXTERNO = RAIZ.parent / "dados_espectros" / "externo_controle_aquecidas" / "externo_302-1797.csv"


@pytest.fixture(scope="module")
def execucoes(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("ramos")
    bases = tmp / "bases"
    nomes = gerar(bases, EXTERNO)
    registros = {}
    for nome in nomes:
        cfg = cfmod.mesclar(cfmod.PADRAO, {"saida": "execucoes", "cenarios": [{"nome": "completo"}],
                                           "modelos": {"nao_lineares": [], "usar_redes_profundas": False},
                                           "explicabilidade": {"ativo": False}, "retreino": {"ativo": False},
                                           "avaliacao": {"bootstrap": 200}})
        cfg["_raiz"] = str(tmp)
        cfg = cfmod.da_base(cfg, {"nome": nome, "pasta": str(bases / nome)})
        pipeline.executar_base(cfg)
        pasta = tmp / "execucoes" / nome
        registros[nome] = (json.loads((pasta / "registro.json").read_text(encoding="utf-8")),
                           pd.read_csv(pasta / "resultados.csv"))
    return registros


def test_esperado_cobre_as_bases(execucoes):
    assert set(execucoes) <= set(ESPERADO)


def test_b1_brutos_com_raios_cosmicos(execucoes):
    reg, _ = execucoes["B1_brutos_cosmicos"]
    assert "airPLS" in reg["preprocessamento"]["linha_de_base_decisao"]
    assert reg["preprocessamento"]["raios_cosmicos"]["espectros_corrigidos"] > 0


def test_b2_pre_corrigida_so_envelope(execucoes):
    reg, _ = execucoes["B2_pre_corrigida"]
    assert "só o envelope" in reg["preprocessamento"]["linha_de_base_decisao"]
    assert reg["preprocessamento"]["linha_de_base"]["metodo"] == "nenhuma"


def test_b3_grades_diferentes_interpoladas(execucoes):
    reg, _ = execucoes["B3_grades_diferentes"]
    assert reg["dados"]["interpolado_para_grade_comum"] is True


def test_b4_espectros_ruins_excluidos(execucoes):
    reg, _ = execucoes["B4_espectros_ruins"]
    assert reg["qualidade"]["n_excluidos"] == 3


def test_b5_pixel_morto_ainda_airpls(execucoes):
    reg, _ = execucoes["B5_pixel_morto"]
    assert "airPLS" in reg["preprocessamento"]["linha_de_base_decisao"]


def test_b6_sem_doador(execucoes):
    reg, res = execucoes["B6_sem_doador"]
    assert reg["dados"]["origem_do_grupo"] == "nenhum"
    assert "POR ESPECTRO" in reg["cenarios"]["completo"]["validacao"]


@pytest.mark.skipif(not EXTERNO.exists(), reason="base externa não disponível")
def test_b7_externo_ja_processado(execucoes):
    reg, _ = execucoes["B7_externo_aquecidas"]
    assert "só o envelope" in reg["preprocessamento"]["linha_de_base_decisao"]
    assert reg["dados"]["origem_do_grupo"] == "nenhum"


def test_todas_as_bases_produzem_resultados(execucoes):
    for nome, (_, res) in execucoes.items():
        assert len(res) > 0, nome
        assert res["acurácia balanceada"].between(0, 1).all(), nome
