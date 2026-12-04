"""Configuração: valores padrão + arquivo YAML opcional.

Nada aqui é específico de uma base. O que não for informado é deduzido dos dados
(classes, grupos, faixa espectral, tipo de linha de base, tarefas, esquema de validação).
"""
from copy import deepcopy
from pathlib import Path

import yaml

PADRAO = {
    "semente": 0,
    "saida": "saidas",
    # ------------------------------------------------------------------ leitura
    "dados": {
        "extensoes": [".txt", ".csv", ".dat", ".asc"],
        "rotulos": {},                 # opcional: {"nome da subpasta": "rótulo curto"}
        "classe_referencia": "auto",   # "auto" = classe cujo nome lembra controle; senão a mais numerosa
        "grupo": {
            "origem": "auto",          # auto | nome | subpasta | nenhum
            "regex": r"(dia\d+)",      # padrão do grupo (doador/sessão) no nome do arquivo; usa a última ocorrência
        },
        "ignorar_regex": None,         # arquivos cujo nome casa com este padrão são ignorados (e registrados)
    },
    # ------------------------------------------------------------- pré-processamento
    "preprocessamento": {
        "recorte": None,               # [início, fim] em cm^-1, ou None = faixa inteira
        "raios_cosmicos": {"ativo": True, "limiar": 7.0},
        "linha_de_base": {
            "metodo": "auto",          # auto | airpls | nenhuma
            "lambda": 1e5,
            "ordem": 2,
            "envelope": True,          # envelope inferior convexo depois da linha de base ("tocar o zero")
            "limiar_pedestal": 0.05,   # auto: fundo mediano acima desta fração do máximo -> espectro bruto
            "pedestal_estimador": "min",   # min (TCC) | p1 | p5: estimador do fundo da decisão automática (E10; p1/p5 resistem a pixel morto)
        },
        "suavizacao": {"ativo": True, "janela": 5, "grau": 2},   # SG 5/2 após a linha de base (decisão de 2026-11-19, notebooks 28–29)
        "normalizacao": "area",        # area | l2 | max | snv | nenhuma
    },
    # ---------------------------------------------------------- controle de qualidade
    "qualidade": {
        "limiar_z": -5.0,              # z robusto da correlação com o espectro mediano e do log(SNR)
        "excluir_atipicos": False,     # False = só sinaliza (QC-3); True = exclui
    },
    # --------------------------------------------------------------------- avaliação
    "avaliacao": {
        "max_grupos_logo": 12,         # até este nº de grupos: um grupo de fora por vez; acima: k dobras agrupadas
        "k_externo": 5,
        "k_interno": 3,
        "bootstrap": 2000,
        "tarefas": "auto",             # auto = multiclasse + referência × cada outra classe; ou lista de listas de classes
        "ampliar_grade_na_borda": False,  # regra da borda automática (usa só a validação interna)
        "max_ampliacoes": 2,
        "metricas_por_doador": False,  # True: acrescenta a resultados.csv "AB média por doador" e "AB (só doadores completos)" (E02)
        "teste_sinais": "estrito",     # estrito (TCC) | sem_empates: retira de n os doadores com AB = 1/C e grava a coluna "empates" (E04)
    },
    "estatisticas": {                  # diagnósticos descritivos; só acrescentam arquivos
        "concordancia_doadores": False,   # True: grava concordancia_doadores_<cenário>_<tarefa>.csv (cosseno do espectro-diferença de cada doador com os demais; E03)
    },
    "cenarios": [{"nome": "completo"}],   # ex.: {"nome": "sem_dia01", "excluir_grupos": ["dia01"]}
    # ----------------------------------------------------------------------- modelos
    "modelos": {
        "lineares": ["LDA", "PCA-LDA", "PLS-DA"],
        "nao_lineares": ["SVM-RBF", "Random Forest", "MLP"],
        "redes_profundas": ["Deep CNN", "SANet", "RamanNet"],
        "usar_redes_profundas": True,
        "sementes_redes": [0, 1, 2],
        "redes_retreino_final": "nenhum",  # nenhum (TCC) | todos (retreina com todos os doadores de treino) | ensemble
        "mlp_parada_antecipada": True,     # True (TCC): 10% dos espectros, por espectro; False: regularização só pela CV agrupada
        "plsda_regra": "centrado",         # centrado (TCC) | bruto | balanceado | lda: regra de decisão do PLS-DA (E05); o VIP não muda
        "pca_limite": "n-1",               # n-1 (TCC: min(n,p)−1) | n-C (min(n−C,p)) para o PCA do PCA-LDA (E08)
        "n_jobs": 4,
        "tabpfn": {                    # só usado se "TabPFN" ou "PCA-TabPFN" estiver em nao_lineares (opcional; E11)
            "pesos": "Prior-Labs/TabPFN-v2-clf:tabpfn-v2-classifier.ckpt",   # pesos abertos v2 (Hugging Face) ou caminho local
            "dispositivo": "auto",     # auto | cuda | cpu
            "pca_componentes": 100,    # k do PCA-TabPFN (E11: PCA-100 empatou com os lineares)
        },
        "grades": {                    # qualquer grade pode ser trocada no YAML
            "PCA-LDA": {"pca__n_components": [2, 3, 5, 10, 20, 30, 40, 50, 60, 80]},
            "PLS-DA": {"clf__n_components": [2, 3, 5, 10, 20]},
            "SVM-RBF": {"clf__C": [1, 10, 100, 1000, 1e4, 1e5],
                        "clf__gamma": [3e-6, 1e-5, 3e-5, 1e-4, 5e-4, 2e-3, 1e-2]},
            "Random Forest": {"clf__max_features": ["sqrt", 0.05, 0.1, 0.2, 0.3, 0.5],
                              "clf__min_samples_leaf": [1, 5]},
            "MLP": {"clf__alpha": [1e-5, 1e-4, 1e-3, 1e-2, 1e-1]},
        },
    },
    # ------------------------------------------------------------ explicabilidade
    "explicabilidade": {
        "ativo": True,
        "modelos": ["PCA-LDA", "PLS-DA", "SVM-RBF", "RamanNet"],   # os que existirem no catálogo/redes
        "largura_janela_cm1": 24,        # convertida em nº ímpar de canais pelo passo médio da grade (7 canais na A2)
        "substituicao": ["media", "interp"],
        "n_regioes": 6,
        "separacao_regioes_cm1": 15,
        "sorteios_fidelidade": 200,
        "bandas_interesse": [1375, 1553, 1585, 1640],   # Tabela tab:regioes do TCC
    },
    # ------------------------------------------------------------ retreino (ROAR/KAR)
    "retreino": {                      # ROAR/KAR (Hooker et al., 2019); só tarefas binárias
        "ativo": False,
        "modelos": ["LDA", "PCA-LDA", "PLS-DA"],
        "fracoes": [0.05, 0.10, 0.20, 0.30],
        "sorteios": 20,
        "kar": True,
        "faixa_cm1": None,             # [início, fim] em cm^-1, ou None para não testar faixa fixa
        "oclusao_aninhada": False,     # True: além do ROAR/KAR atual, repete com a ordem das regiões vinda só de doadores de treino
                                       # (retreino_roar_aninhado_*.csv, retreino_kar_aninhado_*.csv; custo alto; E13)
    },
    # ------------------------------------------------------------ pacote de modelos
    "salvar_modelos": {                # modelos finais (ajustados com todos os espectros) para validar dados externos
        "ativo": False,
        "pasta": "modelos",            # relativa à pasta do raman-auto; cada execução cria <base>_DD-MM-AAAA_HHhMM/
        "modelos": "todos",            # "todos" ou lista de nomes (ex.: ["PLS-DA", "SVM-RBF"])
    },
    "bases": [],                       # lista de {"nome": ..., "pasta": ..., + qualquer chave acima para sobrescrever}
}


def mesclar(base, extra):
    """Mescla dicionários em profundidade (listas e escalares de `extra` substituem os de `base`)."""
    out = deepcopy(base)
    for k, v in (extra or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = mesclar(out[k], v)
        else:
            out[k] = deepcopy(v)
    return out


def carregar(caminho=None, pasta_dados=None):
    """Retorna a configuração final. `caminho`: YAML opcional. `pasta_dados`: atalho para uma base só."""
    cfg = deepcopy(PADRAO)
    raiz = Path.cwd()
    if caminho:
        caminho = Path(caminho).resolve()
        raiz = caminho.parent
        cfg = mesclar(cfg, yaml.safe_load(caminho.read_text(encoding="utf-8")) or {})
    if pasta_dados:
        p = Path(pasta_dados).resolve()
        cfg["bases"] = [{"nome": p.name, "pasta": str(p)}]
    if not cfg["bases"]:
        raise ValueError("Nenhuma base informada: use --dados <pasta> ou a chave 'bases' no YAML.")
    for b in cfg["bases"]:
        p = Path(b["pasta"])
        b["pasta"] = str(p if p.is_absolute() else (raiz / p).resolve())
    cfg["_raiz"] = str(raiz)
    return cfg


def da_base(cfg, base):
    """Configuração efetiva de uma base: a geral + o que a base sobrescreve."""
    extra = {k: v for k, v in base.items() if k not in ("nome", "pasta")}
    out = mesclar({k: v for k, v in cfg.items() if k != "bases"}, extra)
    out["nome"], out["pasta"] = base["nome"], base["pasta"]
    return out
