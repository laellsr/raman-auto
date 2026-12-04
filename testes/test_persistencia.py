"""Pacote de modelos e validação externa, em bases sintéticas.

Rodar: `pytest raman-auto/testes/test_persistencia.py` (cerca de 1 min; a rede só roda se o PyTorch estiver instalado).
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from core import avaliacao as av, config as cfmod, dados, persistencia as ps, pipeline, preprocessamento as pp  # noqa: E402
from core import validacao_externa as ve  # noqa: E402


def _gerar(raiz, dias, semente, banda_extra=0.0, n=10):
    rng = np.random.default_rng(semente)
    wn = np.linspace(600, 1700, 400)
    for classe, desloc in (("Controle", 0.0), ("Exposto", 0.3)):
        d = raiz / classe
        d.mkdir(parents=True, exist_ok=True)
        for dia in dias:
            for i in range(n):
                y = sum(a * np.exp(-0.5 * ((wn - c) / w) ** 2) for a, c, w in
                        ((1.0, 1000, 8), (0.8 + desloc, 1375, 10), (1.2, 1585, 12), (0.6, 1640, 9)))
                y = y + banda_extra * np.exp(-0.5 * ((wn - 1300) / 30) ** 2)
                y = 500 * y * rng.uniform(0.7, 1.3) + 2000 + 0.5 * (wn - 600) + rng.normal(0, 25, len(wn))
                (d / f"cel_{dia}_{i:02d}.txt").write_text("\n".join(f"{a:.3f}\t{b:.2f}" for a, b in zip(wn, y)))
    return raiz


def _cfg(tmp, pasta, salvar):
    cfg = cfmod.mesclar(cfmod.PADRAO, {
        "saida": "execucoes", "explicabilidade": {"ativo": False}, "retreino": {"ativo": False},
        "avaliacao": {"bootstrap": 200}, "modelos": {"nao_lineares": ["SVM-RBF"], "usar_redes_profundas": False},
        "salvar_modelos": {"ativo": salvar, "pasta": str(tmp / "modelos")}})
    cfg["_raiz"] = str(tmp)
    return cfmod.da_base(cfg, {"nome": "sint", "pasta": str(pasta)})


@pytest.fixture(scope="module")
def ambiente(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("persistencia")
    treino = _gerar(tmp / "treino", ["dia01", "dia02", "dia03", "dia04"], 0)
    pipeline.executar_base(_cfg(tmp, treino, True))
    pacote = next((tmp / "modelos").iterdir())
    res_com = pd.read_csv(tmp / "execucoes" / "sint" / "resultados.csv")
    shutil.rmtree(tmp / "execucoes")
    pipeline.executar_base(_cfg(tmp, treino, False))
    res_sem = pd.read_csv(tmp / "execucoes" / "sint" / "resultados.csv")
    return {"tmp": tmp, "treino": treino, "pacote": pacote, "res_com": res_com, "res_sem": res_sem}


def test_salvar_nao_muda_resultados(ambiente):
    pd.testing.assert_frame_equal(ambiente["res_com"], ambiente["res_sem"])


def test_nome_e_conteudo_do_pacote(ambiente):
    p = ambiente["pacote"]
    assert p.name.startswith("sint_") and len(p.name.split("_")) == 3          # sint_DD-MM-AAAA_HHhMM
    man = json.loads((p / "manifesto.json").read_text(encoding="utf-8"))
    assert man["preprocessamento"]["linha_de_base"]["metodo"] == "airpls"     # "auto" congelado
    assert {e["modelo"] for e in man["modelos"]} == {"LDA", "PCA-LDA", "PLS-DA", "SVM-RBF"}
    assert all("cv" in e and (p / e["arquivo"]).is_file() for e in man["modelos"])
    assert (p / "grade_bruta.npy").is_file() and (p / "referencia_treino.npz").is_file()


def test_recarregado_preve_igual_ao_ajuste_em_memoria(ambiente):
    p = ambiente["pacote"]
    man, wn, avisos = ps.carregar_pacote(p)
    assert avisos == []
    cfg = _cfg(ambiente["tmp"], ambiente["treino"], False)
    meta, X, _, _ = dados.ler_base(ambiente["treino"], cfg["dados"])
    X = pp.preprocessar(X, wn, cfg["preprocessamento"])[0]
    from core import modelos as md
    cat = md.catalogo(cfg)
    e = next(e for e in man["modelos"] if e["modelo"] == "PLS-DA")
    est, _ = av.ajustar_final(cat["PLS-DA"]["pipeline"], cat["PLS-DA"]["grade"], X, meta["classe"].to_numpy(),
                              meta["grupo"].to_numpy(), cfg["avaliacao"], cfg["semente"], 1)
    assert np.array_equal(ps.carregar_modelo(p, e)(X), est.predict(X))


def test_rede_salva_e_recarregada(tmp_path):
    pytest.importorskip("torch")
    from core import redes as rd
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 80)); y = np.array(["a", "b"] * 30); X[y == "b", 30:40] += 1.5
    g = np.repeat(["d1", "d2", "d3", "d4"], 15)
    finais = [(s, *rd.treinar_final("Deep CNN", X, y, g, ["a", "b"], semente=s)) for s in (0, 1)]
    esc = ps.EscritorPacote(ps.criar_pasta(tmp_path, "r"), np.arange(80.0))
    esc.salvar_rede("c", "a × b", ["a", "b"], "Deep CNN", finais, 80)
    esc.finalizar({"nome": "r", "pasta": "-", "dados": {"extensoes": [".txt"]}, "preprocessamento": {"linha_de_base": {}},
                   "qualidade": {}, "avaliacao": {"bootstrap": 10}, "semente": 0},
                  {"classes": ["a", "b"]}, {"linha_de_base": {"metodo": "nenhuma"}}, np.arange(80.0), {}, {})
    man, _, _ = ps.carregar_pacote(esc.pasta)
    esperado = av.voto([rd.prever_rede(mods, X, ["a", "b"]) for _, mods, _ in finais])
    assert np.array_equal(ps.carregar_modelo(esc.pasta, man["modelos"][0])(X), esperado)


def test_validacao_com_rotulos(ambiente):
    ext = _gerar(ambiente["tmp"] / "externo", ["dia07", "dia08"], 1)
    r = ve.validar(ambiente["pacote"], ext, ambiente["tmp"] / "val")
    m = r["metricas"]
    assert (m["AB externa"] > 0.9).all() and m["AB CV"].notna().all()
    assert (r["saida"] / "relatorio.html").is_file() and r["saida"].name.startswith("validacao_externo_")
    assert set(r["predicoes"]["grupo"]) == {"dia07", "dia08"}


def test_validacao_sem_rotulos(ambiente):
    ext = _gerar(ambiente["tmp"] / "tmp_flat", ["dia09"], 2)
    flat = ambiente["tmp"] / "flat"
    flat.mkdir()
    for f in ext.rglob("*.txt"):
        shutil.copy(f, flat / f"{f.parent.name[:3]}_{f.name}")
    r = ve.validar(ambiente["pacote"], flat, ambiente["tmp"] / "val", modelos=["PLS-DA"])
    m = r["metricas"]
    assert "AB externa" not in m and len(m) == 1
    assert abs(m["previstos Controle"].iloc[0] - 0.5) < 0.15


def test_dominio_diferente_gera_alerta(ambiente):
    ext = _gerar(ambiente["tmp"] / "banda", ["dia10"], 3, banda_extra=0.8)
    r = ve.validar(ambiente["pacote"], ext, ambiente["tmp"] / "val", modelos=["LDA"])
    reg = json.loads((r["saida"] / "registro.json").read_text(encoding="utf-8"))
    assert any("diferentes dos de treino" in a for a in reg["alertas"])


def test_faixa_insuficiente(ambiente):
    curto = ambiente["tmp"] / "curto" / "Controle"
    curto.mkdir(parents=True)
    for f in list((ambiente["treino"] / "Controle").glob("*.txt"))[:3]:
        d = np.loadtxt(f)
        np.savetxt(curto / f.name, d[d[:, 0] > 900], delimiter="\t")
    with pytest.raises(ValueError, match="faixa"):
        ve.validar(ambiente["pacote"], curto.parent, ambiente["tmp"] / "val")
