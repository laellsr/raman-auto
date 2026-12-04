"""Pacote de modelos: salva os modelos finais de uma execução e os recarrega para validar dados externos.

Estrutura de um pacote (`<pasta>/<base>_DD-MM-AAAA_HHhMM/`):

    manifesto.json                 o que é preciso para repetir o pré-processamento e usar os modelos
    grade_bruta.npy                grade espectral (cm^-1) dos dados lidos no treino, antes do recorte
    <cenário>/<tarefa>/<modelo>.joblib   modelos do scikit-learn (Pipeline já ajustado)
    <cenário>/<tarefa>/<rede>.pt         redes: pesos por semente + média/desvio da padronização

O pré-processamento é guardado com as decisões automáticas já resolvidas (por exemplo, `linha_de_base:
auto` vira o método escolhido no treino), para que os dados externos passem exatamente pelas mesmas etapas.
"""
import json
import re
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np

from . import __version__

FORMATO = 1


def _slug(s):
    s = str(s).replace("×", "x")
    for a, b in zip("ãáàâéêíóôõúç", "aaaaeeiooouc"):
        s = s.replace(a, b)
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", s).strip("-") or "x"


def _conv(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def criar_pasta(raiz, base, agora=None):
    """Cria `<raiz>/<base>_DD-MM-AAAA_HHhMM` (sufixo _2, _3… se já existir no mesmo minuto)."""
    agora = agora or datetime.now()
    nome = f"{_slug(base)}_{agora:%d-%m-%Y_%Hh%M}"
    pasta = Path(raiz) / nome
    k = 2
    while pasta.exists():
        pasta = Path(raiz) / f"{nome}_{k}"
        k += 1
    pasta.mkdir(parents=True)
    return pasta


class EscritorPacote:
    """Grava os modelos à medida que são ajustados (não guarda nada em memória) e o manifesto no fim."""

    def __init__(self, pasta, wn_bruto):
        self.pasta = Path(pasta)
        np.save(self.pasta / "grade_bruta.npy", np.asarray(wn_bruto, dtype=float))
        self.modelos = []          # uma entrada por (cenário, tarefa, modelo)
        self.tarefas = {}

    def salvar_referencia(self, wn, X, y):
        """Espectro mediano e médias por classe do treino processado, e a distribuição da correlação de cada
        espectro de treino com o mediano — a validação usa isso para sinalizar espectros fora do domínio."""
        X, y = np.asarray(X, dtype=float), np.asarray(y)
        med = np.median(X, axis=0)
        corr = np.array([np.corrcoef(x, med)[0, 1] for x in X])
        classes = list(dict.fromkeys(y))
        np.savez(self.pasta / "referencia_treino.npz", wn=np.asarray(wn, dtype=float), mediano=med,
                 classes=np.array(classes, dtype=str), medias=np.vstack([X[y == c].mean(0) for c in classes]),
                 corr_percentis=np.percentile(corr, [1, 5, 50]))

    def _arquivo(self, cenario, tarefa, nome, ext):
        d = self.pasta / _slug(cenario) / _slug(tarefa)
        d.mkdir(parents=True, exist_ok=True)
        return d / f"{_slug(nome)}{ext}"

    def salvar_sklearn(self, cenario, tarefa, classes, nome, familia, estimador, hiperparametros):
        arq = self._arquivo(cenario, tarefa, nome, ".joblib")
        joblib.dump(estimador, arq)
        self.tarefas[tarefa] = list(classes)
        self.modelos.append({"cenario": cenario, "tarefa": tarefa, "modelo": nome, "familia": familia, "tipo": "sklearn",
                             "arquivo": arq.relative_to(self.pasta).as_posix(), "classes": list(classes),
                             "hiperparametros": {k.split("__")[-1]: v for k, v in hiperparametros.items()}})

    def salvar_rede(self, cenario, tarefa, classes, nome, por_semente, n_pontos):
        """`por_semente`: lista de (semente, [(modelo, mu, dp), ...], registro)."""
        import torch
        arq = self._arquivo(cenario, tarefa, nome, ".pt")
        torch.save({
            "arquitetura": nome, "n_pontos": int(n_pontos), "classes": [str(c) for c in classes],
            "sementes": [{"semente": int(s), "registro": {k: (v if isinstance(v, (int, float, str)) else str(v)) for k, v in reg.items()},
                          "membros": [{"estado": {k: v.detach().cpu() for k, v in m.state_dict().items()},
                                       "mu": torch.as_tensor(mu, dtype=torch.float64), "dp": torch.as_tensor(dp, dtype=torch.float64)}
                                      for m, mu, dp in membros]}
                         for s, membros, reg in por_semente],
        }, arq)
        self.tarefas[tarefa] = list(classes)
        self.modelos.append({"cenario": cenario, "tarefa": tarefa, "modelo": nome, "familia": "rede profunda", "tipo": "torch",
                             "arquivo": arq.relative_to(self.pasta).as_posix(), "classes": list(classes),
                             "hiperparametros": {f"semente {s}": {"lr": reg.get("lr"), "epoca": reg.get("epoca")}
                                                 for s, _, reg in por_semente}})

    def finalizar(self, cfg, info, reg_prep, wn, cenarios, versoes, resultados=None):
        """Escreve manifesto.json. `resultados` (DataFrame da CV) anexa a cada modelo as métricas da CV."""
        prep = json.loads(json.dumps(cfg["preprocessamento"], default=_conv))
        prep["linha_de_base"]["metodo"] = reg_prep["linha_de_base"]["metodo"]     # decisão "auto" congelada
        if resultados is not None and len(resultados):
            for e in self.modelos:
                r = resultados[(resultados["cenário"] == e["cenario"]) & (resultados["tarefa"] == e["tarefa"])
                               & (resultados["modelo"] == e["modelo"])]
                if len(r):
                    r = r.iloc[0]
                    e["cv"] = {"acurácia balanceada": float(r["acurácia balanceada"]),
                               "IC95% inf": float(r["IC95% inf"]), "IC95% sup": float(r["IC95% sup"]), "n": int(r["n"])}
        manifesto = {
            "formato": FORMATO, "raman_auto": __version__, "criado_em": datetime.now().isoformat(timespec="seconds"),
            "base": cfg["nome"], "pasta_dados_treino": cfg["pasta"], "dados_treino": info,
            "leitura": {k: cfg["dados"][k] for k in ("extensoes", "rotulos", "grupo", "ignorar_regex") if k in cfg["dados"]},
            "preprocessamento": prep, "preprocessamento_registro": reg_prep, "qualidade": cfg["qualidade"],
            "grade_processada": {"n_canais": int(len(wn)), "faixa_cm-1": [float(wn.min()), float(wn.max())]},
            "classes": info["classes"], "tarefas": self.tarefas, "cenarios": cenarios,
            "avaliacao": {"bootstrap": cfg["avaliacao"]["bootstrap"], "teste_sinais": cfg["avaliacao"].get("teste_sinais", "estrito")},
            "semente": cfg["semente"], "versoes": versoes, "modelos": self.modelos,
        }
        (self.pasta / "manifesto.json").write_text(json.dumps(manifesto, indent=2, ensure_ascii=False, default=_conv),
                                                   encoding="utf-8")
        return manifesto


# ------------------------------------------------------------------------------ leitura
def eh_pacote(pasta):
    return (Path(pasta) / "manifesto.json").is_file()


def listar_pacotes(raiz):
    """Resumo dos pacotes em `raiz` (mais recentes primeiro)."""
    out = []
    for p in sorted(Path(raiz).glob("*/manifesto.json"), key=lambda f: f.stat().st_mtime, reverse=True):
        try:
            m = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        out.append({"pasta": str(p.parent), "nome": p.parent.name, "base": m.get("base"), "criado_em": m.get("criado_em"),
                    "classes": m.get("classes"), "n_modelos": len(m.get("modelos", [])),
                    "modelos": sorted({e["modelo"] for e in m.get("modelos", [])}),
                    "tarefas": list(m.get("tarefas", {})), "cenarios": sorted({e["cenario"] for e in m.get("modelos", [])})})
    return out


def carregar_pacote(pasta):
    """Lê o manifesto e a grade. Retorna (manifesto, grade_bruta, avisos sobre versões diferentes)."""
    pasta = Path(pasta)
    if not eh_pacote(pasta):
        raise FileNotFoundError(f"{pasta}: não é um pacote de modelos (falta manifesto.json)")
    man = json.loads((pasta / "manifesto.json").read_text(encoding="utf-8"))
    if man.get("formato", 0) > FORMATO:
        raise ValueError(f"pacote no formato {man['formato']}, mais novo que o suportado ({FORMATO}); atualize o raman-auto")
    wn = np.load(pasta / "grade_bruta.npy")
    ref = pasta / "referencia_treino.npz"
    if ref.is_file():
        with np.load(ref) as z:
            man["_referencia"] = {k: z[k] for k in z.files}
    avisos = []
    from importlib.metadata import version
    for lib, chave in (("scikit-learn", "scikit-learn"), ("numpy", "numpy"), ("torch", "torch")):
        salvo = (man.get("versoes") or {}).get(chave)
        try:
            atual = version(lib)
        except Exception:
            atual = None
        if salvo and atual and salvo.split("+")[0] != atual.split("+")[0]:
            avisos.append(f"{lib}: pacote salvo com {salvo}, ambiente atual {atual}")
    return man, wn, avisos


def carregar_modelo(pasta, entrada):
    """Retorna uma função `prever(X processado) -> rótulos` para uma entrada de `manifesto['modelos']`."""
    arq = Path(pasta) / entrada["arquivo"]
    if entrada["tipo"] == "sklearn":
        est = joblib.load(arq)
        return lambda X: np.asarray(est.predict(X), dtype=object)
    import torch
    from . import avaliacao as av, redes as rd
    d = torch.load(arq, map_location=rd.DISPOSITIVO, weights_only=True)
    arq_cls = rd.ARQUITETURAS[d["arquitetura"]]
    classes = d["classes"]
    por_semente = []
    for s in d["sementes"]:
        membros = []
        for mb in s["membros"]:
            m = arq_cls(d["n_pontos"], len(classes)).to(rd.DISPOSITIVO)
            m.load_state_dict(mb["estado"])
            membros.append((m.eval(), mb["mu"].cpu().numpy(), mb["dp"].cpu().numpy()))
        por_semente.append(membros)
    return lambda X: av.voto([rd.prever_rede(mbs, X, classes) for mbs in por_semente])
