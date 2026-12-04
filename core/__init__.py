"""raman_auto — automação do processamento e da classificação de espectros Raman.

Fluxo: dados -> pré-processamento -> controle de qualidade -> modelos (lineares, não lineares e
redes profundas) -> avaliação agrupada -> gráficos e relatório. Tudo é guiado pela própria base
(classes = subpastas; grupo/doador = padrão no nome do arquivo) e por um arquivo de configuração opcional.
"""
__version__ = "1.0.0"
