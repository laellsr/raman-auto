"""Gera figuras e tabelas auxiliares para o Capítulo 4 da monografia."""

from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import pandas as pd


RAIZ = Path(__file__).resolve().parents[2]
SAIDAS_BRUTOS = RAIZ / "raman-auto" / "saidas" / "brutos"
DIR_FIGURAS = RAIZ / "monografia_v2" / "Figuras"
DIR_TABELAS = RAIZ / "monografia_v2" / "Tabelas"

FAMILIA_MODELO = {
    "LDA": ("Lineares", "#2a78d6"),
    "PCA-LDA": ("Lineares", "#2a78d6"),
    "PLS-DA": ("Lineares", "#2a78d6"),
    "SVM-RBF": ("Não lineares", "#eb6834"),
    "Random Forest": ("Não lineares", "#eb6834"),
    "MLP": ("Não lineares", "#eb6834"),
    "Deep CNN": ("Redes profundas", "#1baf7a"),
    "SANet": ("Redes profundas", "#1baf7a"),
    "RamanNet": ("Redes profundas", "#1baf7a"),
}


def formatar_decimal_br(valor: float, casas: int = 2) -> str:
    return f"{valor:.{casas}f}".replace(".", ",")


def gerar_figura_custo(csv_tempos: Path, destino: Path) -> None:
    df = pd.read_csv(csv_tempos)
    totais = (
        df.groupby("modelo", as_index=False)["tempo_s"]
        .sum()
        .assign(tempo_min=lambda d: d["tempo_s"] / 60.0)
        .sort_values("tempo_min", ascending=True)
    )

    cores = [FAMILIA_MODELO[m][1] for m in totais["modelo"]]

    plt.rcParams.update({"font.size": 10})
    fig, ax = plt.subplots(figsize=(7.6, 4.2), dpi=200)

    barras = ax.barh(
        totais["modelo"],
        totais["tempo_min"],
        color=cores,
        height=0.65,
        edgecolor="none",
    )

    max_min = float(totais["tempo_min"].max())
    ax.set_xlim(0, max_min * 1.18)

    for barra, minutos in zip(barras, totais["tempo_min"]):
        if minutos < 1.0:
            rotulo = f"{formatar_decimal_br(minutos, 2)} min"
        else:
            rotulo = f"{formatar_decimal_br(minutos, 1)} min"
        ax.text(
            barra.get_width() + max_min * 0.015,
            barra.get_y() + barra.get_height() / 2.0,
            rotulo,
            va="center",
            ha="left",
            fontsize=9.5,
            color="#222222",
        )

    ax.set_xlabel("Tempo total acumulado (min)", fontsize=10.5)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    legenda = [
        Patch(facecolor="#2a78d6", label="Lineares"),
        Patch(facecolor="#eb6834", label="Não lineares"),
        Patch(facecolor="#1baf7a", label="Redes profundas"),
    ]
    ax.legend(
        handles=legenda,
        loc="lower right",
        frameon=True,
        facecolor="white",
        edgecolor="#dddddd",
        fontsize=9.5,
    )

    fig.tight_layout()
    destino.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destino, dpi=200)
    plt.close(fig)


def _formatar_numero_hp(val: float) -> str:
    if val >= 1000 and float(val).is_integer():
        return f"{int(val):,}".replace(",", r"\,")
    if float(val).is_integer():
        return str(int(val))
    if val < 1e-3:
        expoente = f"{val:.0e}"
        mantissa_str, exp_str = expoente.split("e")
        exp_int = int(exp_str)
        mantissa_int = int(mantissa_str)
        if mantissa_int == 1:
            return f"$10^{{{exp_int}}}$"
        return f"${mantissa_int}\\times 10^{{{exp_int}}}$"
    texto = f"{val:g}"
    return texto.replace(".", ",")


def _resumir_valores(serie: pd.Series) -> str:
    brutos = [str(v).strip() for v in serie.dropna().tolist()]
    numericos: list[float] = []
    nao_numericos: list[str] = []
    for item in brutos:
        try:
            numericos.append(float(item))
        except ValueError:
            if item not in nao_numericos:
                nao_numericos.append(item)

    partes: list[str] = []
    if numericos:
        v_min, v_max = min(numericos), max(numericos)
        if v_min == v_max:
            partes.append(_formatar_numero_hp(v_min))
        else:
            partes.append(f"{_formatar_numero_hp(v_min)}--{_formatar_numero_hp(v_max)}")
    for nn in nao_numericos:
        partes.append(rf"\texttt{{{nn}}}")
    return "; ".join(partes)


def gerar_tabela_hiperparametros(csv_hp: Path, destino: Path) -> None:
    df = pd.read_csv(csv_hp)
    df = df[df["tarefa"] == "Controle × FM1"].copy()

    especificacao = [
        ("PCA-LDA", [("n_components", r"\texttt{n\_components}")]),
        ("PLS-DA", [("n_components", r"\texttt{n\_components}")]),
        ("SVM-RBF", [("C", r"\texttt{C}"), ("gamma", r"\texttt{gamma}")]),
        (
            "Random Forest",
            [
                ("max_features", r"\texttt{max\_features}"),
                ("min_samples_leaf", r"\texttt{min\_samples\_leaf}"),
            ],
        ),
        ("MLP", [("alpha", r"\texttt{alpha}")]),
    ]

    linhas = [
        r"\begin{tabular}{llcc}",
        r"\toprule",
        r"\textbf{Modelo} & \textbf{Hiperparâmetro} & \textbf{Todos os doadores} & \textbf{Sem o doador 1} \\",
        r"\midrule",
    ]

    for idx_modelo, (modelo, params) in enumerate(especificacao):
        sub_modelo = df[df["modelo"] == modelo]
        for idx_param, (col, rotulo_param) in enumerate(params):
            col_modelo = modelo if idx_param == 0 else ""
            val_comp = _resumir_valores(
                sub_modelo[sub_modelo["cenário"] == "completo"][col]
            )
            val_sem1 = _resumir_valores(
                sub_modelo[sub_modelo["cenário"] == "sem_dia01"][col]
            )
            linhas.append(f"{col_modelo} & {rotulo_param} & {val_comp} & {val_sem1} \\\\")
        if idx_modelo < len(especificacao) - 1:
            linhas.append(r"\midrule")

    linhas.extend([r"\bottomrule", r"\end{tabular}"])

    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text("\n".join(linhas) + "\n", encoding="utf-8")


def main() -> None:
    gerar_figura_custo(
        SAIDAS_BRUTOS / "tempos_modelos.csv",
        DIR_FIGURAS / "extra_custo_por_modelo.png",
    )
    gerar_tabela_hiperparametros(
        SAIDAS_BRUTOS / "hiperparametros_escolhidos.csv",
        DIR_TABELAS / "extra_hiperparametros.tex",
    )


if __name__ == "__main__":
    main()
