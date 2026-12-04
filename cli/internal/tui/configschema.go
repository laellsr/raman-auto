package tui

import (
	"bytes"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"

	"gopkg.in/yaml.v3"
)

// FieldType define o tipo de interação e validação de um campo do formulário.
type FieldType int

const (
	FieldBool FieldType = iota
	FieldChoice
	FieldMulti
	FieldInt
	FieldFloat
	FieldNumList
	FieldRange
	FieldText
	FieldBases
	FieldScenarios
	FieldLabels
)

// RangeVal representa uma faixa numérica opcional [Start, End] em cm^-1.
type RangeVal struct {
	Enabled bool
	Start   float64
	End     float64
}

// RangePreset define uma predefinição selecionável para um campo FieldRange.
type RangePreset struct {
	Label    string
	Value    RangeVal
	IsCustom bool
}

// BaseRow representa um item da lista `bases`.
type BaseRow struct {
	Nome       string
	Pasta      string
	ExtraNodes []*yaml.Node // pares chave/valor extras (sobrescritas por base) preservados ao salvar
}

// ScenarioRow representa um item da lista `cenarios`.
type ScenarioRow struct {
	Nome          string
	ExcluirGrupos []string
	ExtraNodes    []*yaml.Node // pares extras preservados ao salvar
}

// LabelRow representa um par subpasta -> rótulo curto em `dados.rotulos`.
type LabelRow struct {
	Subpasta string
	Rotulo   string
}

// ConfigField descreve um campo editável do schema de core/config.py (PADRAO).
type ConfigField struct {
	Path         string
	Section      string
	Label        string
	Help         string
	Type         FieldType
	Default      any
	Options      []string
	RangePresets []RangePreset
	HasMin       bool
	Min          float64
	HasMax       bool
	Max          float64
	Step         float64
	IntOnly      bool // para FieldNumList: exige números inteiros
	IsRegex      bool // para FieldText: valida com regexp.Compile
	Optional     bool // para FieldText: string vazia grava/equivale a null (None)
	Unit         string
	Placeholder  string
}

// ConfigSection agrupa campos relacionados na coluna esquerda do editor.
type ConfigSection struct {
	ID    string
	Title string
}

var configSections = []ConfigSection{
	{ID: "geral", Title: "Geral"},
	{ID: "dados", Title: "Dados"},
	{ID: "preprocessamento", Title: "Pré-processamento"},
	{ID: "qualidade", Title: "Qualidade"},
	{ID: "avaliacao", Title: "Avaliação"},
	{ID: "cenarios", Title: "Cenários"},
	{ID: "modelos", Title: "Modelos"},
	{ID: "explicabilidade", Title: "Explicabilidade"},
	{ID: "retreino", Title: "Retreino ROAR/KAR"},
	{ID: "salvar_modelos", Title: "Salvar Modelos"},
	{ID: "bases", Title: "Bases"},
}

var (
	linearModels    = []string{"LDA", "PCA-LDA", "PLS-DA"}
	nonLinearModels = []string{"SVM-RBF", "Random Forest", "MLP", "TabPFN", "PCA-TabPFN"}
	deepModels      = []string{"Deep CNN", "SANet", "RamanNet"}
	allModels       = []string{"LDA", "PCA-LDA", "PLS-DA", "SVM-RBF", "Random Forest", "MLP", "Deep CNN", "SANet", "RamanNet"}
)

// configSchema espelha integralmente PADRAO em raman-auto/core/config.py.
// Chaves avançadas (modelos.grades e avaliacao.tarefas quando != "auto") ficam fora do formulário
// mas são preservadas no YAML AST ao salvar.
var configSchema = []ConfigField{
	// --- Geral ---
	{
		Path:    "semente",
		Section: "geral",
		Label:   "Semente aleatória",
		Help:    "Semente global para reprodutibilidade das divisões e modelos.",
		Type:    FieldInt,
		Default: 0,
		HasMin:  true,
		Min:     0,
		HasMax:  true,
		Max:     999999,
		Step:    1,
	},
	{
		Path:        "saida",
		Section:     "geral",
		Label:       "Pasta de saída",
		Help:        "Diretório onde resultados, figuras, tabelas e relatório HTML são gravados.",
		Type:        FieldText,
		Default:     "saidas",
		Placeholder: "saidas",
	},

	// --- Dados ---
	{
		Path:    "dados.extensoes",
		Section: "dados",
		Label:   "Extensões aceitas",
		Help:    "Extensões de arquivos de espectro lidas nas pastas das bases.",
		Type:    FieldMulti,
		Default: []string{".txt", ".csv", ".dat", ".asc"},
		Options: []string{".txt", ".csv", ".dat", ".asc"},
	},
	{
		Path:    "dados.rotulos",
		Section: "dados",
		Label:   "Rótulos de subpastas",
		Help:    "Mapeamento opcional de nome da subpasta para rótulo curto de classe.",
		Type:    FieldLabels,
		Default: []LabelRow{},
	},
	{
		Path:        "dados.classe_referencia",
		Section:     "dados",
		Label:       "Classe de referência",
		Help:        `"auto" escolhe a classe que lembra controle (ou a mais numerosa); ou informe o nome.`,
		Type:        FieldText,
		Default:     "auto",
		Placeholder: "auto",
	},
	{
		Path:    "dados.grupo.origem",
		Section: "dados",
		Label:   "Origem do grupo",
		Help:    "De onde extrair o identificador de grupo (doador/sessão) para validação agrupada.",
		Type:    FieldChoice,
		Default: "auto",
		Options: []string{"auto", "nome", "subpasta", "nenhum"},
	},
	{
		Path:        "dados.grupo.regex",
		Section:     "dados",
		Label:       "Regex do grupo",
		Help:        "Padrão do grupo (doador/sessão) no nome do arquivo; usa a última ocorrência.",
		Type:        FieldText,
		Default:     `(dia\d+)`,
		IsRegex:     true,
		Placeholder: `(dia\d+)`,
	},
	{
		Path:        "dados.ignorar_regex",
		Section:     "dados",
		Label:       "Regex para ignorar",
		Help:        "Arquivos cujo nome casa com este padrão são ignorados (vazio = nenhum).",
		Type:        FieldText,
		Default:     "",
		IsRegex:     true,
		Optional:    true,
		Placeholder: "(vazio = nenhum)",
	},

	// --- Pré-processamento ---
	{
		Path:    "preprocessamento.recorte",
		Section: "preprocessamento",
		Label:   "Recorte espectral",
		Help:    "Faixa [início, fim] em cm⁻¹, ou desativado para usar a faixa inteira.",
		Type:    FieldRange,
		Default: RangeVal{Enabled: false},
		RangePresets: []RangePreset{
			{Label: "faixa inteira", Value: RangeVal{Enabled: false}},
			{Label: "400–1800 (impressão digital)", Value: RangeVal{Enabled: true, Start: 400, End: 1800}},
			{Label: "600–1800", Value: RangeVal{Enabled: true, Start: 600, End: 1800}},
			{Label: "1000–1800", Value: RangeVal{Enabled: true, Start: 1000, End: 1800}},
			{Label: "1530–1660 (região da XAI)", Value: RangeVal{Enabled: true, Start: 1530, End: 1660}},
			{Label: "personalizada", IsCustom: true},
		},
		Unit: "cm⁻¹",
	},
	{
		Path:    "preprocessamento.raios_cosmicos.ativo",
		Section: "preprocessamento",
		Label:   "Raios cósmicos",
		Help:    "Ativa a detecção e remoção de picos espúrios de raios cósmicos.",
		Type:    FieldBool,
		Default: true,
	},
	{
		Path:    "preprocessamento.raios_cosmicos.limiar",
		Section: "preprocessamento",
		Label:   "Limiar raios cósmicos",
		Help:    "Limiar robusto para detecção de picos de raios cósmicos.",
		Type:    FieldFloat,
		Default: 7.0,
		HasMin:  true,
		Min:     1.0,
		HasMax:  true,
		Max:     50.0,
		Step:    0.5,
	},
	{
		Path:    "preprocessamento.linha_de_base.metodo",
		Section: "preprocessamento",
		Label:   "Linha de base",
		Help:    "Método de remoção de linha de base (auto decide pelo pedestal mediano).",
		Type:    FieldChoice,
		Default: "auto",
		Options: []string{"auto", "airpls", "nenhuma"},
	},
	{
		Path:    "preprocessamento.linha_de_base.lambda",
		Section: "preprocessamento",
		Label:   "Lambda (airPLS)",
		Help:    "Parâmetro de suavidade λ do algoritmo airPLS.",
		Type:    FieldFloat,
		Default: 1e5,
		HasMin:  true,
		Min:     10,
		HasMax:  true,
		Max:     1e9,
		Step:    1e4,
	},
	{
		Path:    "preprocessamento.linha_de_base.ordem",
		Section: "preprocessamento",
		Label:   "Ordem (airPLS)",
		Help:    "Ordem das diferenças finitas na penalização do airPLS.",
		Type:    FieldInt,
		Default: 2,
		HasMin:  true,
		Min:     1,
		HasMax:  true,
		Max:     5,
		Step:    1,
	},
	{
		Path:    "preprocessamento.linha_de_base.envelope",
		Section: "preprocessamento",
		Label:   "Envelope inferior",
		Help:    `Envelope inferior convexo após a linha de base ("tocar o zero").`,
		Type:    FieldBool,
		Default: true,
	},
	{
		Path:    "preprocessamento.linha_de_base.limiar_pedestal",
		Section: "preprocessamento",
		Label:   "Limiar de pedestal",
		Help:    "No modo auto: fundo mediano acima desta fração do máximo indica espectro bruto.",
		Type:    FieldFloat,
		Default: 0.05,
		HasMin:  true,
		Min:     0.0,
		HasMax:  true,
		Max:     1.0,
		Step:    0.01,
	},
	{
		Path:    "preprocessamento.linha_de_base.pedestal_estimador",
		Section: "preprocessamento",
		Label:   "Estimador do fundo",
		Help:    "min (TCC) | p1 | p5: estimador do fundo na decisão automática (p1/p5 resistem a pixel morto; E10).",
		Type:    FieldChoice,
		Default: "min",
		Options: []string{"min", "p1", "p5"},
	},
	{
		Path:    "preprocessamento.suavizacao.ativo",
		Section: "preprocessamento",
		Label:   "Suavização (SG)",
		Help:    "Ativa a suavização Savitzky-Golay após a correção de linha de base.",
		Type:    FieldBool,
		Default: true,
	},
	{
		Path:    "preprocessamento.suavizacao.janela",
		Section: "preprocessamento",
		Label:   "Janela SG",
		Help:    "Largura da janela Savitzky-Golay (deve ser ímpar e maior que o grau).",
		Type:    FieldInt,
		Default: 5,
		HasMin:  true,
		Min:     3,
		HasMax:  true,
		Max:     51,
		Step:    2,
	},
	{
		Path:    "preprocessamento.suavizacao.grau",
		Section: "preprocessamento",
		Label:   "Grau SG",
		Help:    "Grau do polinômio Savitzky-Golay (deve ser menor que a janela).",
		Type:    FieldInt,
		Default: 2,
		HasMin:  true,
		Min:     1,
		HasMax:  true,
		Max:     10,
		Step:    1,
	},
	{
		Path:    "preprocessamento.normalizacao",
		Section: "preprocessamento",
		Label:   "Normalização",
		Help:    "Normalização aplicada aos espectros após o pré-processamento.",
		Type:    FieldChoice,
		Default: "area",
		Options: []string{"area", "l2", "max", "snv", "nenhuma"},
	},

	// --- Qualidade ---
	{
		Path:    "qualidade.limiar_z",
		Section: "qualidade",
		Label:   "Limiar z robusto",
		Help:    "Escore z robusto da correlação com o espectro mediano e do log(SNR).",
		Type:    FieldFloat,
		Default: -5.0,
		HasMin:  true,
		Min:     -20.0,
		HasMax:  true,
		Max:     0.0,
		Step:    0.5,
	},
	{
		Path:    "qualidade.excluir_atipicos",
		Section: "qualidade",
		Label:   "Excluir atípicos",
		Help:    "Desativado apenas sinaliza atípicos (QC-3); ativado exclui da modelagem.",
		Type:    FieldBool,
		Default: false,
	},

	// --- Avaliação ---
	{
		Path:    "avaliacao.max_grupos_logo",
		Section: "avaliacao",
		Label:   "Máx. grupos LOGO",
		Help:    "Até este nº de grupos usa LOGO (um grupo fora); acima usa k dobras agrupadas.",
		Type:    FieldInt,
		Default: 12,
		HasMin:  true,
		Min:     2,
		HasMax:  true,
		Max:     100,
		Step:    1,
	},
	{
		Path:    "avaliacao.k_externo",
		Section: "avaliacao",
		Label:   "k externo",
		Help:    "Número de dobras (≥ 2) da validação cruzada externa agrupada.",
		Type:    FieldInt,
		Default: 5,
		HasMin:  true,
		Min:     2,
		HasMax:  true,
		Max:     20,
		Step:    1,
	},
	{
		Path:    "avaliacao.k_interno",
		Section: "avaliacao",
		Label:   "k interno",
		Help:    "Número de dobras (≥ 2) da validação cruzada interna para hiperparâmetros.",
		Type:    FieldInt,
		Default: 3,
		HasMin:  true,
		Min:     2,
		HasMax:  true,
		Max:     20,
		Step:    1,
	},
	{
		Path:    "avaliacao.bootstrap",
		Section: "avaliacao",
		Label:   "Reamostras bootstrap",
		Help:    "Número de reamostras bootstrap para intervalos de confiança (IC 95%).",
		Type:    FieldInt,
		Default: 2000,
		HasMin:  true,
		Min:     100,
		HasMax:  true,
		Max:     20000,
		Step:    500,
	},
	{
		Path:    "avaliacao.ampliar_grade_na_borda",
		Section: "avaliacao",
		Label:   "Ampliar grade na borda",
		Help:    "Regra da borda automática para hiperparâmetros (usa só a validação interna).",
		Type:    FieldBool,
		Default: false,
	},
	{
		Path:    "avaliacao.max_ampliacoes",
		Section: "avaliacao",
		Label:   "Máx. ampliações",
		Help:    "Limite de ampliações sucessivas da grade quando a regra da borda está ativa.",
		Type:    FieldInt,
		Default: 2,
		HasMin:  true,
		Min:     0,
		HasMax:  true,
		Max:     10,
		Step:    1,
	},
	{
		Path:    "avaliacao.metricas_por_doador",
		Section: "avaliacao",
		Label:   "Métricas por doador",
		Help:    "Acrescenta a resultados.csv a AB média por doador e a AB só dos doadores completos (diagnóstico; E02).",
		Type:    FieldBool,
		Default: false,
	},
	{
		Path:    "avaliacao.teste_sinais",
		Section: "avaliacao",
		Label:   "Teste de sinais",
		Help:    "estrito (TCC) | sem_empates: retira de n os doadores com AB = 1/C (E04).",
		Type:    FieldChoice,
		Default: "estrito",
		Options: []string{"estrito", "sem_empates"},
	},
	{
		Path:    "estatisticas.concordancia_doadores",
		Section: "avaliacao",
		Label:   "Concordância doadores",
		Help:    "Grava concordancia_doadores_*.csv: cosseno do espectro-diferença de cada doador com os demais (diagnóstico; E03).",
		Type:    FieldBool,
		Default: false,
	},

	// --- Cenários ---
	{
		Path:    "cenarios",
		Section: "cenarios",
		Label:   "Cenários de análise",
		Help:    "Cenários avaliados (ex.: completo e análises de sensibilidade excluindo grupos).",
		Type:    FieldScenarios,
		Default: []ScenarioRow{{Nome: "completo"}},
	},

	// --- Modelos ---
	{
		Path:    "modelos.lineares",
		Section: "modelos",
		Label:   "Modelos lineares",
		Help:    "Classificadores lineares incluídos no benchmark.",
		Type:    FieldMulti,
		Default: []string{"LDA", "PCA-LDA", "PLS-DA"},
		Options: linearModels,
	},
	{
		Path:    "modelos.nao_lineares",
		Section: "modelos",
		Label:   "Modelos não lineares",
		Help:    "Classificadores clássicos não lineares incluídos no benchmark.",
		Type:    FieldMulti,
		Default: []string{"SVM-RBF", "Random Forest", "MLP"},
		Options: nonLinearModels,
	},
	{
		Path:    "modelos.redes_profundas",
		Section: "modelos",
		Label:   "Redes profundas",
		Help:    "Arquiteturas de redes neurais profundas 1D avaliadas.",
		Type:    FieldMulti,
		Default: []string{"Deep CNN", "SANet", "RamanNet"},
		Options: deepModels,
	},
	{
		Path:    "modelos.usar_redes_profundas",
		Section: "modelos",
		Label:   "Usar redes profundas",
		Help:    "Ativa o treinamento de redes profundas (desative para execução rápida em CPU).",
		Type:    FieldBool,
		Default: true,
	},
	{
		Path:        "modelos.sementes_redes",
		Section:     "modelos",
		Label:       "Sementes das redes",
		Help:        "Lista de sementes usadas nas repetições das redes profundas.",
		Type:        FieldNumList,
		Default:     []float64{0, 1, 2},
		IntOnly:     true,
		Placeholder: "0, 1, 2",
	},
	{
		Path:    "modelos.redes_retreino_final",
		Section: "modelos",
		Label:   "Retreino final redes",
		Help:    "nenhum (TCC) | todos (retreina com todos os doadores de treino) | ensemble.",
		Type:    FieldChoice,
		Default: "nenhum",
		Options: []string{"nenhum", "todos", "ensemble"},
	},
	{
		Path:    "modelos.mlp_parada_antecipada",
		Section: "modelos",
		Label:   "MLP parada antecipada",
		Help:    "Ativo (TCC): early stopping com 10% dos espectros; desativado: só CV agrupada.",
		Type:    FieldBool,
		Default: true,
	},
	{
		Path:    "modelos.plsda_regra",
		Section: "modelos",
		Label:   "Regra do PLS-DA",
		Help:    "centrado (TCC) | bruto | balanceado | lda: regra de decisão do PLS-DA; o VIP não muda (E05).",
		Type:    FieldChoice,
		Default: "centrado",
		Options: []string{"centrado", "bruto", "balanceado", "lda"},
	},
	{
		Path:    "modelos.pca_limite",
		Section: "modelos",
		Label:   "Limite da PCA (PCA-LDA)",
		Help:    "n-1 (TCC: min(n,p)−1) | n-C (min(n−C,p)) para o PCA do PCA-LDA (E08).",
		Type:    FieldChoice,
		Default: "n-1",
		Options: []string{"n-1", "n-C"},
	},
	{
		Path:        "modelos.tabpfn.pesos",
		Section:     "modelos",
		Label:       "TabPFN: pesos",
		Help:        "Só se TabPFN/PCA-TabPFN estiver nos não lineares (requer pip install tabpfn). Checkpoint v2 (repositório:arquivo do Hugging Face) ou caminho local; os pesos 2.5+ têm licença não comercial.",
		Type:        FieldText,
		Default:     "Prior-Labs/TabPFN-v2-clf:tabpfn-v2-classifier.ckpt",
		Placeholder: "Prior-Labs/TabPFN-v2-clf:tabpfn-v2-classifier.ckpt",
	},
	{
		Path:    "modelos.tabpfn.dispositivo",
		Section: "modelos",
		Label:   "TabPFN: dispositivo",
		Help:    "auto (GPU se houver) | cuda | cpu.",
		Type:    FieldChoice,
		Default: "auto",
		Options: []string{"auto", "cuda", "cpu"},
	},
	{
		Path:    "modelos.tabpfn.pca_componentes",
		Section: "modelos",
		Label:   "TabPFN: componentes PCA",
		Help:    "Número de componentes da PCA no PCA-TabPFN (E11: 100).",
		Type:    FieldInt,
		Default: 100,
		HasMin:  true,
		Min:     2,
		HasMax:  true,
		Max:     500,
		Step:    10,
	},
	{
		Path:    "modelos.n_jobs",
		Section: "modelos",
		Label:   "Processos (n_jobs)",
		Help:    "Número de núcleos paralelos para modelos clássicos.",
		Type:    FieldInt,
		Default: 4,
		HasMin:  true,
		Min:     1,
		HasMax:  true,
		Max:     64,
		Step:    1,
	},

	// --- Explicabilidade ---
	{
		Path:    "explicabilidade.ativo",
		Section: "explicabilidade",
		Label:   "Explicabilidade ativa",
		Help:    "Executa análise de explicabilidade por oclusão espectral.",
		Type:    FieldBool,
		Default: true,
	},
	{
		Path:    "explicabilidade.modelos",
		Section: "explicabilidade",
		Label:   "Modelos explicados",
		Help:    "Modelos analisados na explicabilidade (os que existirem no catálogo/redes).",
		Type:    FieldMulti,
		Default: []string{"PCA-LDA", "PLS-DA", "SVM-RBF", "RamanNet"},
		Options: allModels,
	},
	{
		Path:    "explicabilidade.largura_janela_cm1",
		Section: "explicabilidade",
		Label:   "Largura da janela",
		Help:    "Largura da janela de oclusão em cm⁻¹ (convertida em nº ímpar de canais).",
		Type:    FieldInt,
		Default: 24,
		HasMin:  true,
		Min:     2,
		HasMax:  true,
		Max:     200,
		Step:    2,
		Unit:    "cm⁻¹",
	},
	{
		Path:    "explicabilidade.substituicao",
		Section: "explicabilidade",
		Label:   "Substituição",
		Help:    "Estratégias de preenchimento da janela ocluída (média ou interpolação).",
		Type:    FieldMulti,
		Default: []string{"media", "interp"},
		Options: []string{"media", "interp"},
	},
	{
		Path:    "explicabilidade.n_regioes",
		Section: "explicabilidade",
		Label:   "Nº de regiões",
		Help:    "Quantidade de regiões espectrais mais relevantes destacadas.",
		Type:    FieldInt,
		Default: 6,
		HasMin:  true,
		Min:     1,
		HasMax:  true,
		Max:     30,
		Step:    1,
	},
	{
		Path:    "explicabilidade.separacao_regioes_cm1",
		Section: "explicabilidade",
		Label:   "Separação regiões",
		Help:    "Distância mínima em cm⁻¹ entre regiões relevantes selecionadas.",
		Type:    FieldInt,
		Default: 15,
		HasMin:  true,
		Min:     1,
		HasMax:  true,
		Max:     200,
		Step:    1,
		Unit:    "cm⁻¹",
	},
	{
		Path:    "explicabilidade.sorteios_fidelidade",
		Section: "explicabilidade",
		Label:   "Sorteios fidelidade",
		Help:    "Número de sorteios aleatórios no teste de fidelidade da explicabilidade.",
		Type:    FieldInt,
		Default: 200,
		HasMin:  true,
		Min:     10,
		HasMax:  true,
		Max:     5000,
		Step:    50,
	},
	{
		Path:        "explicabilidade.bandas_interesse",
		Section:     "explicabilidade",
		Label:       "Bandas de interesse",
		Help:        "Posições Raman de referência em cm⁻¹ (Tabela tab:regioes do TCC).",
		Type:        FieldNumList,
		Default:     []float64{1375, 1553, 1585, 1640},
		Unit:        "cm⁻¹",
		Placeholder: "1375, 1553, 1585, 1640",
	},

	// --- Retreino ROAR/KAR ---
	{
		Path:    "retreino.ativo",
		Section: "retreino",
		Label:   "Retreino ativo",
		Help:    "Executa validação por retreino ROAR/KAR (Hooker et al., 2019; só tarefas binárias).",
		Type:    FieldBool,
		Default: false,
	},
	{
		Path:    "retreino.modelos",
		Section: "retreino",
		Label:   "Modelos ROAR/KAR",
		Help:    "Modelos lineares usados nos experimentos de retreino.",
		Type:    FieldMulti,
		Default: []string{"LDA", "PCA-LDA", "PLS-DA"},
		Options: linearModels,
	},
	{
		Path:        "retreino.fracoes",
		Section:     "retreino",
		Label:       "Frações removidas",
		Help:        "Frações de canais testadas no ROAR/KAR (cada valor entre 0 e 1).",
		Type:        FieldNumList,
		Default:     []float64{0.05, 0.10, 0.20, 0.30},
		Placeholder: "0.05, 0.10, 0.20, 0.30",
	},
	{
		Path:    "retreino.sorteios",
		Section: "retreino",
		Label:   "Sorteios controle",
		Help:    "Número de repetições com remoção aleatória de controle.",
		Type:    FieldInt,
		Default: 20,
		HasMin:  true,
		Min:     1,
		HasMax:  true,
		Max:     500,
		Step:    5,
	},
	{
		Path:    "retreino.kar",
		Section: "retreino",
		Label:   "Executar KAR",
		Help:    "Além do ROAR (remover), executa KAR (manter apenas os canais relevantes).",
		Type:    FieldBool,
		Default: true,
	},
	{
		Path:    "retreino.faixa_cm1",
		Section: "retreino",
		Label:   "Faixa fixa",
		Help:    "Faixa [início, fim] em cm⁻¹ para testar necessidade, ou desativado.",
		Type:    FieldRange,
		Default: RangeVal{Enabled: false},
		RangePresets: []RangePreset{
			{Label: "nenhuma (não testar faixa fixa)", Value: RangeVal{Enabled: false}},
			{Label: "400–1800 (impressão digital)", Value: RangeVal{Enabled: true, Start: 400, End: 1800}},
			{Label: "600–1800", Value: RangeVal{Enabled: true, Start: 600, End: 1800}},
			{Label: "1000–1800", Value: RangeVal{Enabled: true, Start: 1000, End: 1800}},
			{Label: "1530–1660 (região da XAI)", Value: RangeVal{Enabled: true, Start: 1530, End: 1660}},
			{Label: "personalizada", IsCustom: true},
		},
		Unit: "cm⁻¹",
	},
	{
		Path:    "retreino.oclusao_aninhada",
		Section: "retreino",
		Label:   "Oclusão aninhada",
		Help:    "Repete o ROAR/KAR com a ordem das regiões vinda só dos doadores de treino (diagnóstico; custo alto; E13).",
		Type:    FieldBool,
		Default: false,
	},

	// --- Salvar modelos (validação externa) ---
	{
		Path:    "salvar_modelos.ativo",
		Section: "salvar_modelos",
		Label:   "Salvar modelos",
		Help:    "Ajusta cada modelo com todos os espectros após a CV e salva em <pasta>/<base>_DD-MM-AAAA_HHhMM, para validar dados externos depois (raman validate).",
		Type:    FieldBool,
		Default: false,
	},
	{
		Path:        "salvar_modelos.pasta",
		Section:     "salvar_modelos",
		Label:       "Pasta dos pacotes",
		Help:        "Relativa à pasta do raman-auto, ou absoluta. A chave salvar_modelos.modelos (\"todos\" ou lista) pode ser editada direto no YAML.",
		Type:        FieldText,
		Default:     "modelos",
		Placeholder: "modelos",
	},

	// --- Bases ---
	{
		Path:    "bases",
		Section: "bases",
		Label:   "Bases de espectros",
		Help:    "Lista de bases (nome e pasta relativa ao arquivo YAML ou absoluta).",
		Type:    FieldBases,
		Default: []BaseRow{},
	},
}

// ConfigDoc mantém os valores em edição e o yaml.Node original para preservar comentários e chaves extras.
type ConfigDoc struct {
	rootDoc        yaml.Node
	values         map[string]any
	touched        map[string]bool
	dirty          bool
	HasCustomGrade bool
	HasCustomTasks bool
}

// NewDefaultConfigDoc cria um documento novo com todos os campos no padrão.
func NewDefaultConfigDoc() *ConfigDoc {
	doc := &ConfigDoc{
		rootDoc: newEmptyYAMLDoc(),
		values:  make(map[string]any, len(configSchema)),
		touched: make(map[string]bool),
	}
	for _, f := range configSchema {
		doc.values[f.Path] = cloneFieldValue(f.Default)
	}
	return doc
}

// LoadConfigDoc carrega um YAML existente preservando seu AST (comentários, ordem e chaves extras).
func LoadConfigDoc(raw string) (*ConfigDoc, error) {
	doc := NewDefaultConfigDoc()
	if strings.TrimSpace(raw) == "" {
		return doc, nil
	}

	var parsed yaml.Node
	if err := yaml.Unmarshal([]byte(raw), &parsed); err != nil {
		return nil, err
	}
	if parsed.Kind == 0 || len(parsed.Content) == 0 {
		return doc, nil
	}
	root := parsed.Content[0]
	if root.Kind == yaml.ScalarNode && root.Tag == "!!null" {
		root.Kind = yaml.MappingNode
		root.Tag = "!!map"
		root.Value = ""
		root.Content = nil
	}
	if root.Kind != yaml.MappingNode {
		return nil, errors.New("o arquivo YAML deve conter um mapeamento na raiz")
	}

	doc.rootDoc = parsed

	for _, f := range configSchema {
		node := lookupNode(root, f.Path)
		if node == nil {
			continue
		}
		val, err := decodeFieldNode(f, node)
		if err != nil {
			return nil, fmt.Errorf("campo %s: %w", f.Path, err)
		}
		doc.values[f.Path] = val
	}

	if lookupNode(root, "modelos.grades") != nil {
		doc.HasCustomGrade = true
	}
	if tn := lookupNode(root, "avaliacao.tarefas"); tn != nil {
		if !(tn.Kind == yaml.ScalarNode && tn.Value == "auto") {
			doc.HasCustomTasks = true
		}
	}

	return doc, nil
}

// SchemaBySection retorna os campos pertencentes à seção informada.
func SchemaBySection(sectionID string) []ConfigField {
	var out []ConfigField
	for _, f := range configSchema {
		if f.Section == sectionID {
			out = append(out, f)
		}
	}
	return out
}

// FieldByPath busca a definição de um campo pelo caminho completo.
func FieldByPath(path string) (ConfigField, bool) {
	for _, f := range configSchema {
		if f.Path == path {
			return f, true
		}
	}
	return ConfigField{}, false
}

// Value retorna o valor atual do campo.
func (d *ConfigDoc) Value(path string) any {
	return d.values[path]
}

// SetValue atualiza o valor de um campo e marca o documento como modificado.
func (d *ConfigDoc) SetValue(path string, val any) {
	d.values[path] = cloneFieldValue(val)
	d.touched[path] = true
	d.dirty = true
}

// ResetField devolve o campo ao valor padrão e marca para remoção da chave ao salvar.
func (d *ConfigDoc) ResetField(path string) {
	f, ok := FieldByPath(path)
	if !ok {
		return
	}
	d.values[path] = cloneFieldValue(f.Default)
	d.touched[path] = true
	d.dirty = true
}

// IsDefault informa se o valor atual do campo é igual ao padrão de core/config.py.
func (d *ConfigDoc) IsDefault(path string) bool {
	f, ok := FieldByPath(path)
	if !ok {
		return true
	}
	return fieldValuesEqual(f.Type, d.values[path], f.Default)
}

// IsDirty informa se houve alterações desde o carregamento ou último salvamento.
func (d *ConfigDoc) IsDirty() bool {
	return d.dirty
}

// SectionHasChanges informa se algum campo da seção difere do padrão.
func (d *ConfigDoc) SectionHasChanges(sectionID string) bool {
	for _, f := range configSchema {
		if f.Section == sectionID && !d.IsDefault(f.Path) {
			return true
		}
	}
	return false
}

// Validate executa todas as validações de domínio e regras cruzadas antes de salvar.
// Retorna mapa caminho -> mensagem de erro.
func (d *ConfigDoc) Validate() map[string]string {
	errs := make(map[string]string)

	// 1. Limites numéricos individuais
	for _, f := range configSchema {
		switch f.Type {
		case FieldInt:
			v, _ := d.values[f.Path].(int)
			if f.HasMin && float64(v) < f.Min {
				errs[f.Path] = fmt.Sprintf("deve ser ≥ %.0f", f.Min)
			} else if f.HasMax && float64(v) > f.Max {
				errs[f.Path] = fmt.Sprintf("deve ser ≤ %.0f", f.Max)
			}
		case FieldFloat:
			v, _ := d.values[f.Path].(float64)
			if f.HasMin && v < f.Min {
				errs[f.Path] = fmt.Sprintf("deve ser ≥ %s", formatNumber(f.Min))
			} else if f.HasMax && v > f.Max {
				errs[f.Path] = fmt.Sprintf("deve ser ≤ %s", formatNumber(f.Max))
			}
		case FieldRange:
			rv, _ := d.values[f.Path].(RangeVal)
			if rv.Enabled && rv.Start >= rv.End {
				errs[f.Path] = "início deve ser menor que fim"
			}
		case FieldText:
			s, _ := d.values[f.Path].(string)
			if f.IsRegex && (!f.Optional || strings.TrimSpace(s) != "") {
				if _, err := regexp.Compile(s); err != nil {
					errs[f.Path] = "regex inválida: " + err.Error()
				}
			}
		}
	}

	// 2. Savitzky-Golay: janela ímpar e maior que grau
	janela, _ := d.values["preprocessamento.suavizacao.janela"].(int)
	grau, _ := d.values["preprocessamento.suavizacao.grau"].(int)
	if janela%2 == 0 {
		errs["preprocessamento.suavizacao.janela"] = "janela deve ser ímpar"
	} else if janela <= grau {
		errs["preprocessamento.suavizacao.janela"] = fmt.Sprintf("janela (%d) deve ser maior que o grau (%d)", janela, grau)
	}

	// 3. k_interno >= 2 e k_externo >= 2
	if kExt, _ := d.values["avaliacao.k_externo"].(int); kExt < 2 {
		errs["avaliacao.k_externo"] = "deve ser ≥ 2"
	}
	if kInt, _ := d.values["avaliacao.k_interno"].(int); kInt < 2 {
		errs["avaliacao.k_interno"] = "deve ser ≥ 2"
	}

	// 4. Frações do ROAR/KAR em (0, 1)
	if fracs, _ := d.values["retreino.fracoes"].([]float64); len(fracs) > 0 {
		for _, fr := range fracs {
			if fr <= 0 || fr >= 1 {
				errs["retreino.fracoes"] = "cada fração deve estar em (0, 1)"
				break
			}
		}
	} else if ativo, _ := d.values["retreino.ativo"].(bool); ativo {
		errs["retreino.fracoes"] = "informe ao menos uma fração em (0, 1)"
	}

	// 5. Cenários: nomes não vazios e únicos
	if scenarios, _ := d.values["cenarios"].([]ScenarioRow); len(scenarios) > 0 {
		seen := make(map[string]bool, len(scenarios))
		for _, sc := range scenarios {
			name := strings.TrimSpace(sc.Nome)
			if name == "" {
				errs["cenarios"] = "todos os cenários precisam de um nome"
				break
			}
			if seen[name] {
				errs["cenarios"] = fmt.Sprintf("nome de cenário duplicado: %q", name)
				break
			}
			seen[name] = true
		}
	}

	// 6. Bases: ao menos uma base, nome e pasta não vazios, nomes únicos
	bases, _ := d.values["bases"].([]BaseRow)
	if len(bases) == 0 {
		errs["bases"] = "informe ao menos uma base"
	} else {
		seen := make(map[string]bool, len(bases))
		for _, b := range bases {
			name := strings.TrimSpace(b.Nome)
			pasta := strings.TrimSpace(b.Pasta)
			if name == "" || pasta == "" {
				errs["bases"] = "cada base precisa de nome e pasta"
				break
			}
			if seen[name] {
				errs["bases"] = fmt.Sprintf("nome de base duplicado: %q", name)
				break
			}
			seen[name] = true
		}
	}

	return errs
}

// MarshalYAML aplica os valores alterados sobre o YAML AST original (preservando comentários,
// ordem e chaves desconhecidas/avançadas) e serializa para texto YAML.
func (d *ConfigDoc) MarshalYAML() (string, error) {
	cloned := cloneYAMLNode(&d.rootDoc)
	if cloned.Kind == 0 || len(cloned.Content) == 0 {
		empty := newEmptyYAMLDoc()
		cloned = &empty
	}
	root := cloned.Content[0]
	if root.Kind != yaml.MappingNode {
		root.Kind = yaml.MappingNode
		root.Tag = "!!map"
		root.Content = nil
	}

	for _, f := range configSchema {
		val := d.values[f.Path]
		isDef := fieldValuesEqual(f.Type, val, f.Default)
		touched := d.touched[f.Path]

		if isDef {
			// Remove a chave se o usuário devolveu/alterou para o padrão
			if touched {
				deleteNodeAtPath(root, f.Path)
			}
			continue
		}

		// Valor difere do padrão: cria ou atualiza no AST preservando comentários existentes
		if err := setNodeAtPath(root, f, val); err != nil {
			return "", fmt.Errorf("serializar %s: %w", f.Path, err)
		}
	}

	var buf bytes.Buffer
	enc := yaml.NewEncoder(&buf)
	enc.SetIndent(2)
	if err := enc.Encode(cloned); err != nil {
		_ = enc.Close()
		return "", err
	}
	if err := enc.Close(); err != nil {
		return "", err
	}

	out := buf.String()
	if strings.TrimSpace(out) == "{}" {
		out = ""
	}
	return out, nil
}

// CommitSaved atualiza o AST base após salvamento bem-sucedido e limpa a flag dirty.
func (d *ConfigDoc) CommitSaved(serialized string) {
	if reloaded, err := LoadConfigDoc(serialized); err == nil {
		d.rootDoc = reloaded.rootDoc
		d.HasCustomGrade = reloaded.HasCustomGrade
		d.HasCustomTasks = reloaded.HasCustomTasks
	}
	d.touched = make(map[string]bool)
	d.dirty = false
}

// ParseNumberList interpreta listas como "0,05; 0,10" ou "0.05, 0.10" ou "1375 1553 1585".
func ParseNumberList(raw string, intOnly bool) ([]float64, error) {
	s := strings.TrimSpace(raw)
	s = strings.TrimPrefix(s, "[")
	s = strings.TrimSuffix(s, "]")
	s = strings.TrimSpace(s)
	if s == "" {
		return []float64{}, nil
	}

	var tokens []string
	if strings.Contains(s, ";") {
		// Formato brasileiro: ";" separa itens e "," pode ser separador decimal
		for _, part := range strings.Split(s, ";") {
			p := strings.TrimSpace(part)
			if p != "" {
				tokens = append(tokens, strings.ReplaceAll(p, ",", "."))
			}
		}
	} else {
		// Separa por vírgula ou espaços
		fields := strings.FieldsFunc(s, func(r rune) bool {
			return r == ',' || r == ' ' || r == '\t'
		})
		for _, p := range fields {
			if p != "" {
				tokens = append(tokens, p)
			}
		}
	}

	out := make([]float64, 0, len(tokens))
	for _, tok := range tokens {
		v, err := strconv.ParseFloat(tok, 64)
		if err != nil || math.IsNaN(v) || math.IsInf(v, 0) {
			return nil, fmt.Errorf("número inválido: %q", tok)
		}
		if intOnly && math.Trunc(v) != v {
			return nil, fmt.Errorf("esperado número inteiro, obtido %q", tok)
		}
		out = append(out, v)
	}
	return out, nil
}

// FormatNumberList formata uma lista numérica para exibição/edição.
func FormatNumberList(vals []float64, intOnly bool) string {
	if len(vals) == 0 {
		return ""
	}
	parts := make([]string, len(vals))
	for i, v := range vals {
		if intOnly {
			parts[i] = strconv.Itoa(int(math.Round(v)))
		} else {
			parts[i] = formatNumber(v)
		}
	}
	return strings.Join(parts, ", ")
}

// ResolveBasePath resolve a pasta de uma base (relativa ao diretório do YAML ou absoluta).
func ResolveBasePath(configsDir, pasta string) string {
	p := strings.TrimSpace(pasta)
	if p == "" {
		return ""
	}
	if !filepath.IsAbs(p) {
		baseDir := configsDir
		if baseDir == "" {
			baseDir = defaultConfigsDir
		}
		p = filepath.Join(baseDir, p)
	}
	return filepath.Clean(p)
}

// BasePathExists verifica se a pasta de uma base existe (relativa ao diretório do YAML ou absoluta).
func BasePathExists(configsDir, pasta string) bool {
	p := ResolveBasePath(configsDir, pasta)
	if p == "" {
		return false
	}
	info, err := os.Stat(p)
	return err == nil && info.IsDir()
}

// MatchRangePreset retorna o índice da predefinição que corresponde a rv.
// Se rv não coincidir com nenhuma predefinição fixa, retorna o índice da opção IsCustom (ou -1).
func MatchRangePreset(presets []RangePreset, rv RangeVal) int {
	customIdx := -1
	for i, p := range presets {
		if p.IsCustom {
			customIdx = i
			continue
		}
		if fieldValuesEqual(FieldRange, rv, p.Value) {
			return i
		}
	}
	return customIdx
}

// --- Auxiliares internos de YAML Node e comparação ---

func newEmptyYAMLDoc() yaml.Node {
	return yaml.Node{
		Kind: yaml.DocumentNode,
		Content: []*yaml.Node{
			{Kind: yaml.MappingNode, Tag: "!!map"},
		},
	}
}

func cloneYAMLNode(n *yaml.Node) *yaml.Node {
	if n == nil {
		return nil
	}
	cp := *n
	if len(n.Content) > 0 {
		cp.Content = make([]*yaml.Node, len(n.Content))
		for i, ch := range n.Content {
			cp.Content[i] = cloneYAMLNode(ch)
		}
	}
	return &cp
}

func findMapValue(m *yaml.Node, key string) *yaml.Node {
	if m == nil || m.Kind != yaml.MappingNode {
		return nil
	}
	for i := 0; i+1 < len(m.Content); i += 2 {
		if m.Content[i].Value == key {
			return m.Content[i+1]
		}
	}
	return nil
}

func lookupNode(root *yaml.Node, path string) *yaml.Node {
	cur := root
	for _, seg := range strings.Split(path, ".") {
		cur = findMapValue(cur, seg)
		if cur == nil {
			return nil
		}
	}
	return cur
}

func deleteNodeAtPath(root *yaml.Node, path string) {
	parts := strings.Split(path, ".")
	deleteNodeRecursive(root, parts)
}

func deleteNodeRecursive(m *yaml.Node, parts []string) bool {
	if m == nil || m.Kind != yaml.MappingNode || len(parts) == 0 {
		return false
	}
	key := parts[0]
	for i := 0; i+1 < len(m.Content); i += 2 {
		if m.Content[i].Value != key {
			continue
		}
		if len(parts) == 1 {
			headComment := m.Content[i].HeadComment
			m.Content = append(m.Content[:i], m.Content[i+2:]...)
			// Preserva comentário de cabeçalho se o primeiro item foi removido
			if i == 0 && headComment != "" && len(m.Content) > 0 && m.Content[0].HeadComment == "" {
				m.Content[0].HeadComment = headComment
			}
			return true
		}
		child := m.Content[i+1]
		removed := deleteNodeRecursive(child, parts[1:])
		if removed && child.Kind == yaml.MappingNode && len(child.Content) == 0 {
			headComment := m.Content[i].HeadComment
			m.Content = append(m.Content[:i], m.Content[i+2:]...)
			if i == 0 && headComment != "" && len(m.Content) > 0 && m.Content[0].HeadComment == "" {
				m.Content[0].HeadComment = headComment
			}
		}
		return removed
	}
	return false
}

func setNodeAtPath(root *yaml.Node, f ConfigField, val any) error {
	parts := strings.Split(f.Path, ".")
	cur := root
	for i := 0; i < len(parts)-1; i++ {
		seg := parts[i]
		next := findMapValue(cur, seg)
		if next == nil {
			kNode := &yaml.Node{Kind: yaml.ScalarNode, Tag: "!!str", Value: seg}
			next = &yaml.Node{Kind: yaml.MappingNode, Tag: "!!map"}
			cur.Content = append(cur.Content, kNode, next)
		} else if next.Kind != yaml.MappingNode {
			next.Kind = yaml.MappingNode
			next.Tag = "!!map"
			next.Value = ""
			next.Content = nil
		}
		cur = next
	}

	leafKey := parts[len(parts)-1]
	existing := findMapValue(cur, leafKey)
	encoded, err := encodeFieldNode(f, val)
	if err != nil {
		return err
	}

	if existing != nil {
		// Preserva comentários do nó existente ao substituir o valor
		encoded.HeadComment = existing.HeadComment
		encoded.LineComment = existing.LineComment
		encoded.FootComment = existing.FootComment
		*existing = *encoded
		return nil
	}

	kNode := &yaml.Node{Kind: yaml.ScalarNode, Tag: "!!str", Value: leafKey}
	cur.Content = append(cur.Content, kNode, encoded)
	return nil
}

func decodeFieldNode(f ConfigField, node *yaml.Node) (any, error) {
	switch f.Type {
	case FieldBool:
		var b bool
		if err := node.Decode(&b); err != nil {
			return nil, err
		}
		return b, nil

	case FieldChoice, FieldText:
		if node.Kind == yaml.ScalarNode && node.Tag == "!!null" {
			return "", nil
		}
		var s string
		if err := node.Decode(&s); err != nil {
			return nil, err
		}
		return s, nil

	case FieldInt:
		var v int
		if err := node.Decode(&v); err == nil {
			return v, nil
		}
		var fv float64
		if err := node.Decode(&fv); err != nil {
			return nil, err
		}
		return int(math.Round(fv)), nil

	case FieldFloat:
		var v float64
		if err := node.Decode(&v); err != nil {
			return nil, err
		}
		return v, nil

	case FieldMulti:
		if node.Kind == yaml.ScalarNode && node.Tag == "!!null" {
			return []string{}, nil
		}
		var xs []string
		if err := node.Decode(&xs); err != nil {
			return nil, err
		}
		if xs == nil {
			xs = []string{}
		}
		return xs, nil

	case FieldNumList:
		if node.Kind == yaml.ScalarNode && node.Tag == "!!null" {
			return []float64{}, nil
		}
		var xs []float64
		if err := node.Decode(&xs); err != nil {
			return nil, err
		}
		if xs == nil {
			xs = []float64{}
		}
		return xs, nil

	case FieldRange:
		if node.Kind == yaml.ScalarNode && node.Tag == "!!null" {
			return RangeVal{Enabled: false}, nil
		}
		var xs []float64
		if err := node.Decode(&xs); err != nil {
			return nil, err
		}
		if len(xs) != 2 {
			return nil, fmt.Errorf("faixa deve ter 2 valores, obtido %d", len(xs))
		}
		return RangeVal{Enabled: true, Start: xs[0], End: xs[1]}, nil

	case FieldBases:
		if node.Kind == yaml.ScalarNode && node.Tag == "!!null" {
			return []BaseRow{}, nil
		}
		if node.Kind != yaml.SequenceNode {
			return nil, errors.New("bases deve ser uma lista")
		}
		rows := make([]BaseRow, 0, len(node.Content))
		for _, item := range node.Content {
			if item.Kind != yaml.MappingNode {
				continue
			}
			var row BaseRow
			for i := 0; i+1 < len(item.Content); i += 2 {
				k, v := item.Content[i], item.Content[i+1]
				switch k.Value {
				case "nome":
					_ = v.Decode(&row.Nome)
				case "pasta":
					_ = v.Decode(&row.Pasta)
				default:
					row.ExtraNodes = append(row.ExtraNodes, cloneYAMLNode(k), cloneYAMLNode(v))
				}
			}
			rows = append(rows, row)
		}
		return rows, nil

	case FieldScenarios:
		if node.Kind == yaml.ScalarNode && node.Tag == "!!null" {
			return []ScenarioRow{}, nil
		}
		if node.Kind != yaml.SequenceNode {
			return nil, errors.New("cenarios deve ser uma lista")
		}
		rows := make([]ScenarioRow, 0, len(node.Content))
		for _, item := range node.Content {
			if item.Kind != yaml.MappingNode {
				continue
			}
			var row ScenarioRow
			for i := 0; i+1 < len(item.Content); i += 2 {
				k, v := item.Content[i], item.Content[i+1]
				switch k.Value {
				case "nome":
					_ = v.Decode(&row.Nome)
				case "excluir_grupos":
					_ = v.Decode(&row.ExcluirGrupos)
				default:
					row.ExtraNodes = append(row.ExtraNodes, cloneYAMLNode(k), cloneYAMLNode(v))
				}
			}
			rows = append(rows, row)
		}
		return rows, nil

	case FieldLabels:
		if node.Kind == yaml.ScalarNode && node.Tag == "!!null" {
			return []LabelRow{}, nil
		}
		if node.Kind != yaml.MappingNode {
			return nil, errors.New("dados.rotulos deve ser um mapeamento")
		}
		rows := make([]LabelRow, 0, len(node.Content)/2)
		for i := 0; i+1 < len(node.Content); i += 2 {
			var rot string
			_ = node.Content[i+1].Decode(&rot)
			rows = append(rows, LabelRow{
				Subpasta: node.Content[i].Value,
				Rotulo:   rot,
			})
		}
		return rows, nil
	}

	return f.Default, nil
}

func encodeFieldNode(f ConfigField, val any) (*yaml.Node, error) {
	switch f.Type {
	case FieldBool:
		b, _ := val.(bool)
		return &yaml.Node{Kind: yaml.ScalarNode, Tag: "!!bool", Value: strconv.FormatBool(b)}, nil

	case FieldChoice, FieldText:
		s, _ := val.(string)
		if f.Optional && strings.TrimSpace(s) == "" {
			return &yaml.Node{Kind: yaml.ScalarNode, Tag: "!!null", Value: "null"}, nil
		}
		n := &yaml.Node{Kind: yaml.ScalarNode, Tag: "!!str", Value: s}
		if f.IsRegex {
			n.Style = yaml.SingleQuotedStyle
		}
		return n, nil

	case FieldInt:
		v, _ := val.(int)
		return &yaml.Node{Kind: yaml.ScalarNode, Tag: "!!int", Value: strconv.Itoa(v)}, nil

	case FieldFloat:
		v, _ := val.(float64)
		return &yaml.Node{Kind: yaml.ScalarNode, Tag: "!!float", Value: formatNumber(v)}, nil

	case FieldMulti:
		xs, _ := val.([]string)
		seq := &yaml.Node{Kind: yaml.SequenceNode, Tag: "!!seq", Style: yaml.FlowStyle}
		for _, item := range xs {
			seq.Content = append(seq.Content, &yaml.Node{Kind: yaml.ScalarNode, Tag: "!!str", Value: item})
		}
		return seq, nil

	case FieldNumList:
		xs, _ := val.([]float64)
		seq := &yaml.Node{Kind: yaml.SequenceNode, Tag: "!!seq", Style: yaml.FlowStyle}
		for _, x := range xs {
			if f.IntOnly || math.Trunc(x) == x {
				seq.Content = append(seq.Content, &yaml.Node{Kind: yaml.ScalarNode, Tag: "!!int", Value: strconv.Itoa(int(math.Round(x)))})
			} else {
				seq.Content = append(seq.Content, &yaml.Node{Kind: yaml.ScalarNode, Tag: "!!float", Value: formatNumber(x)})
			}
		}
		return seq, nil

	case FieldRange:
		rv, _ := val.(RangeVal)
		if !rv.Enabled {
			return &yaml.Node{Kind: yaml.ScalarNode, Tag: "!!null", Value: "null"}, nil
		}
		seq := &yaml.Node{Kind: yaml.SequenceNode, Tag: "!!seq", Style: yaml.FlowStyle}
		for _, x := range []float64{rv.Start, rv.End} {
			if math.Trunc(x) == x {
				seq.Content = append(seq.Content, &yaml.Node{Kind: yaml.ScalarNode, Tag: "!!int", Value: strconv.Itoa(int(math.Round(x)))})
			} else {
				seq.Content = append(seq.Content, &yaml.Node{Kind: yaml.ScalarNode, Tag: "!!float", Value: formatNumber(x)})
			}
		}
		return seq, nil

	case FieldBases:
		rows, _ := val.([]BaseRow)
		seq := &yaml.Node{Kind: yaml.SequenceNode, Tag: "!!seq"}
		for _, r := range rows {
			m := &yaml.Node{Kind: yaml.MappingNode, Tag: "!!map"}
			m.Content = append(m.Content,
				&yaml.Node{Kind: yaml.ScalarNode, Tag: "!!str", Value: "nome"},
				&yaml.Node{Kind: yaml.ScalarNode, Tag: "!!str", Value: r.Nome},
				&yaml.Node{Kind: yaml.ScalarNode, Tag: "!!str", Value: "pasta"},
				&yaml.Node{Kind: yaml.ScalarNode, Tag: "!!str", Value: r.Pasta},
			)
			for _, extra := range r.ExtraNodes {
				m.Content = append(m.Content, cloneYAMLNode(extra))
			}
			seq.Content = append(seq.Content, m)
		}
		return seq, nil

	case FieldScenarios:
		rows, _ := val.([]ScenarioRow)
		seq := &yaml.Node{Kind: yaml.SequenceNode, Tag: "!!seq"}
		for _, r := range rows {
			m := &yaml.Node{Kind: yaml.MappingNode, Tag: "!!map"}
			m.Content = append(m.Content,
				&yaml.Node{Kind: yaml.ScalarNode, Tag: "!!str", Value: "nome"},
				&yaml.Node{Kind: yaml.ScalarNode, Tag: "!!str", Value: r.Nome},
			)
			if len(r.ExcluirGrupos) > 0 {
				exSeq := &yaml.Node{Kind: yaml.SequenceNode, Tag: "!!seq", Style: yaml.FlowStyle}
				for _, g := range r.ExcluirGrupos {
					exSeq.Content = append(exSeq.Content, &yaml.Node{Kind: yaml.ScalarNode, Tag: "!!str", Value: g})
				}
				m.Content = append(m.Content,
					&yaml.Node{Kind: yaml.ScalarNode, Tag: "!!str", Value: "excluir_grupos"},
					exSeq,
				)
			}
			for _, extra := range r.ExtraNodes {
				m.Content = append(m.Content, cloneYAMLNode(extra))
			}
			seq.Content = append(seq.Content, m)
		}
		return seq, nil

	case FieldLabels:
		rows, _ := val.([]LabelRow)
		m := &yaml.Node{Kind: yaml.MappingNode, Tag: "!!map"}
		for _, r := range rows {
			m.Content = append(m.Content,
				&yaml.Node{Kind: yaml.ScalarNode, Tag: "!!str", Value: r.Subpasta},
				&yaml.Node{Kind: yaml.ScalarNode, Tag: "!!str", Value: r.Rotulo},
			)
		}
		return m, nil
	}

	return &yaml.Node{Kind: yaml.ScalarNode, Tag: "!!null", Value: "null"}, nil
}

func cloneFieldValue(v any) any {
	switch x := v.(type) {
	case []string:
		cp := make([]string, len(x))
		copy(cp, x)
		return cp
	case []float64:
		cp := make([]float64, len(x))
		copy(cp, x)
		return cp
	case []BaseRow:
		cp := make([]BaseRow, len(x))
		for i, r := range x {
			cp[i] = BaseRow{Nome: r.Nome, Pasta: r.Pasta}
			for _, en := range r.ExtraNodes {
				cp[i].ExtraNodes = append(cp[i].ExtraNodes, cloneYAMLNode(en))
			}
		}
		return cp
	case []ScenarioRow:
		cp := make([]ScenarioRow, len(x))
		for i, r := range x {
			ex := make([]string, len(r.ExcluirGrupos))
			copy(ex, r.ExcluirGrupos)
			cp[i] = ScenarioRow{Nome: r.Nome, ExcluirGrupos: ex}
			for _, en := range r.ExtraNodes {
				cp[i].ExtraNodes = append(cp[i].ExtraNodes, cloneYAMLNode(en))
			}
		}
		return cp
	case []LabelRow:
		cp := make([]LabelRow, len(x))
		copy(cp, x)
		return cp
	default:
		return v
	}
}

func fieldValuesEqual(ft FieldType, a, b any) bool {
	switch ft {
	case FieldBool:
		va, _ := a.(bool)
		vb, _ := b.(bool)
		return va == vb
	case FieldChoice, FieldText:
		va, _ := a.(string)
		vb, _ := b.(string)
		return va == vb
	case FieldInt:
		va, _ := a.(int)
		vb, _ := b.(int)
		return va == vb
	case FieldFloat:
		va, _ := a.(float64)
		vb, _ := b.(float64)
		return math.Abs(va-vb) < 1e-9
	case FieldMulti:
		va, _ := a.([]string)
		vb, _ := b.([]string)
		if len(va) != len(vb) {
			return false
		}
		for i := range va {
			if va[i] != vb[i] {
				return false
			}
		}
		return true
	case FieldNumList:
		va, _ := a.([]float64)
		vb, _ := b.([]float64)
		if len(va) != len(vb) {
			return false
		}
		for i := range va {
			if math.Abs(va[i]-vb[i]) >= 1e-9 {
				return false
			}
		}
		return true
	case FieldRange:
		va, _ := a.(RangeVal)
		vb, _ := b.(RangeVal)
		if va.Enabled != vb.Enabled {
			return false
		}
		if !va.Enabled {
			return true
		}
		return math.Abs(va.Start-vb.Start) < 1e-9 && math.Abs(va.End-vb.End) < 1e-9
	case FieldBases:
		va, _ := a.([]BaseRow)
		vb, _ := b.([]BaseRow)
		if len(va) != len(vb) {
			return false
		}
		for i := range va {
			if va[i].Nome != vb[i].Nome || va[i].Pasta != vb[i].Pasta || len(va[i].ExtraNodes) != len(vb[i].ExtraNodes) {
				return false
			}
		}
		return true
	case FieldScenarios:
		va, _ := a.([]ScenarioRow)
		vb, _ := b.([]ScenarioRow)
		if len(va) != len(vb) {
			return false
		}
		for i := range va {
			if va[i].Nome != vb[i].Nome || len(va[i].ExcluirGrupos) != len(vb[i].ExcluirGrupos) {
				return false
			}
			for j := range va[i].ExcluirGrupos {
				if va[i].ExcluirGrupos[j] != vb[i].ExcluirGrupos[j] {
					return false
				}
			}
		}
		return true
	case FieldLabels:
		va, _ := a.([]LabelRow)
		vb, _ := b.([]LabelRow)
		if len(va) != len(vb) {
			return false
		}
		for i := range va {
			if va[i] != vb[i] {
				return false
			}
		}
		return true
	}
	return false
}

func formatNumber(v float64) string {
	if math.Abs(v) >= 1e5 && math.Mod(v, 1000) == 0 {
		return strconv.FormatFloat(v, 'f', 0, 64)
	}
	return strconv.FormatFloat(v, 'f', -1, 64)
}

// roundFloat evita artefatos binários como 0.30000000000000004 ao incrementar passos decimais.
func roundFloat(v float64) float64 {
	return math.Round(v*1e6) / 1e6
}

// FormatFieldDefault retorna uma representação amigável do valor padrão para o rodapé de ajuda.
func FormatFieldDefault(f ConfigField) string {
	switch f.Type {
	case FieldBool:
		if b, _ := f.Default.(bool); b {
			return "sim"
		}
		return "não"
	case FieldChoice, FieldText:
		s, _ := f.Default.(string)
		if s == "" {
			return "(nenhum)"
		}
		return s
	case FieldInt:
		v, _ := f.Default.(int)
		if f.Unit != "" {
			return fmt.Sprintf("%d %s", v, f.Unit)
		}
		return strconv.Itoa(v)
	case FieldFloat:
		v, _ := f.Default.(float64)
		return formatNumber(v)
	case FieldMulti:
		xs, _ := f.Default.([]string)
		return "[" + strings.Join(xs, ", ") + "]"
	case FieldNumList:
		xs, _ := f.Default.([]float64)
		return "[" + FormatNumberList(xs, f.IntOnly) + "]"
	case FieldRange:
		if len(f.RangePresets) > 0 && !f.RangePresets[0].IsCustom && !f.RangePresets[0].Value.Enabled {
			return f.RangePresets[0].Label
		}
		return "faixa inteira (nenhuma)"
	case FieldBases:
		return "(lista vazia — ao menos 1 obrigatória)"
	case FieldScenarios:
		return "[completo]"
	case FieldLabels:
		return "(vazio)"
	}
	return ""
}
