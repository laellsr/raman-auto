package bridge

import "encoding/json"

// DoctorResponse represents the output of `bridge.py doctor`.
type DoctorResponse struct {
	OK              bool              `json:"ok"`
	Python          string            `json:"python"`
	Packages        map[string]string `json:"packages"`
	CudaAvailable   bool              `json:"cuda_available"`
	GPUName         string            `json:"gpu_name,omitempty"`
	MissingRequired []string          `json:"missing_required,omitempty"`
}

// RecommendationItem represents a structured recommendation from `bridge.py inspect`.
type RecommendationItem struct {
	Level  string `json:"level"`
	Title  string `json:"title"`
	Detail string `json:"detail"`
	Action string `json:"action,omitempty"`
}

// InspectResponse represents the output of `bridge.py inspect`.
type InspectResponse struct {
	OK                bool                 `json:"ok"`
	Pasta             string               `json:"pasta"`
	NArquivos         int                  `json:"n_arquivos"`
	Classes           []string             `json:"classes"`
	ContagemPorClasse map[string]int       `json:"contagem_por_classe"`
	Grupos            []string             `json:"grupos"`
	NCanais           int                  `json:"n_canais"`
	FaixaCM1          []float64            `json:"faixa_cm1"`
	PedestalMediano   float64              `json:"pedestal_mediano"`
	RecomendaAirPLS   bool                 `json:"recomenda_airpls"`
	Recommendations   []RecommendationItem `json:"recommendations,omitempty"`
}

// PreviewSeries represents a single spectral curve in `bridge.py preview`.
type PreviewSeries struct {
	Name string    `json:"name"`
	Kind string    `json:"kind,omitempty"`
	Y    []float64 `json:"y"`
}

// PreviewResponse represents the output of `bridge.py preview`.
type PreviewResponse struct {
	OK      bool            `json:"ok"`
	Mode    string          `json:"mode"`
	Title   string          `json:"title,omitempty"`
	WN      []float64       `json:"wn"`
	Series  []PreviewSeries `json:"series"`
	Files   []string        `json:"files,omitempty"`
	PNGPath string          `json:"png_path,omitempty"`
}

// RunEvent represents a single NDJSON event emitted by `bridge.py run`.
type RunEvent struct {
	Event   string          `json:"event"`
	Message string          `json:"message,omitempty"`
	Error   string          `json:"error,omitempty"`
	Stage   string          `json:"stage,omitempty"`
	Step    int             `json:"step,omitempty"`
	Total   int             `json:"total,omitempty"`
	Base    string          `json:"base,omitempty"`
	Model   string          `json:"modelo,omitempty"`
	Family  string          `json:"familia,omitempty"`
	BalAcc  float64         `json:"bacc,omitempty"`
	CI95Low float64         `json:"ic_inf,omitempty"`
	CI95Hi  float64         `json:"ic_sup,omitempty"`
	TimeSec float64         `json:"tempo_s,omitempty"`
	Report  string          `json:"relatorio_html,omitempty"`
	OutDir  string          `json:"saida_dir,omitempty"`
	Data    json.RawMessage `json:"data,omitempty"`

	// Campos de `run --salvar-modelos` e de `validate`
	Cenario    string             `json:"cenario,omitempty"`
	Tarefa     string             `json:"tarefa,omitempty"`
	PacoteDir  string             `json:"pacote_dir,omitempty"`
	NModelos   int                `json:"n_modelos,omitempty"`
	AbExterna  *float64           `json:"ab_externa,omitempty"`
	AbCV       *float64           `json:"ab_cv,omitempty"`
	Previstos  map[string]float64 `json:"previstos,omitempty"`
	Alerta     string             `json:"alerta,omitempty"`
	NEspectros int                `json:"n_espectros,omitempty"`
	Rotulado   *bool              `json:"rotulado,omitempty"`
	Alertas    []string           `json:"alertas,omitempty"`
	Metricas   []ValidationMetric `json:"metricas,omitempty"`
}

// ValidationMetric is one model's result in an external validation.
type ValidationMetric struct {
	Cenario   string             `json:"cenario"`
	Tarefa    string             `json:"tarefa"`
	Model     string             `json:"modelo"`
	Family    string             `json:"familia"`
	N         int                `json:"n"`
	Acaso     *float64           `json:"acaso"`
	AbExterna *float64           `json:"ab_externa"`
	CI95Low   *float64           `json:"ic_inf"`
	CI95Hi    *float64           `json:"ic_sup"`
	AbCV      *float64           `json:"ab_cv"`
	Diferenca *float64           `json:"diferenca"`
	Previstos map[string]float64 `json:"previstos,omitempty"`
}

// ValidationSummary describes a finished external validation (in `results` and in the `complete` event).
type ValidationSummary struct {
	Nome           string             `json:"nome"`
	SaidaDir       string             `json:"saida_dir"`
	ExecutadoEm    string             `json:"executado_em"`
	Pacote         string             `json:"pacote"`
	PacoteBase     string             `json:"pacote_base"`
	Dados          string             `json:"dados"`
	Rotulado       bool               `json:"rotulado"`
	NIncluidos     int                `json:"n_incluidos"`
	NExcluidos     int                `json:"n_excluidos"`
	Alertas        []string           `json:"alertas"`
	AvisosDeVersao []string           `json:"avisos_de_versao"`
	RelatorioHTML  string             `json:"relatorio_html,omitempty"`
	Metricas       []ValidationMetric `json:"metricas"`
}

// ModelPackage is a saved model package listed by `bridge.py models`.
type ModelPackage struct {
	Pasta    string   `json:"pasta"`
	Nome     string   `json:"nome"`
	Base     string   `json:"base"`
	CriadoEm string   `json:"criado_em"`
	Classes  []string `json:"classes"`
	NModelos int      `json:"n_modelos"`
	Modelos  []string `json:"modelos"`
	Tarefas  []string `json:"tarefas"`
	Cenarios []string `json:"cenarios"`
}

// ModelsResponse represents the output of `bridge.py models`.
type ModelsResponse struct {
	OK      bool           `json:"ok"`
	Pasta   string         `json:"pasta"`
	Pacotes []ModelPackage `json:"pacotes"`
}

// ModelResult represents a ranked model in `results`.
type ModelResult struct {
	Cenario string  `json:"cenario,omitempty"`
	Tarefa  string  `json:"tarefa,omitempty"`
	Model   string  `json:"modelo"`
	Family  string  `json:"familia"`
	BalAcc  float64 `json:"bacc"`
	CI95Low float64 `json:"ic_inf"`
	CI95Hi  float64 `json:"ic_sup"`
	F1Macro float64 `json:"f1_macro,omitempty"`
	MCC     float64 `json:"mcc,omitempty"`
	Acaso   float64 `json:"acaso,omitempty"`
	N       int     `json:"n,omitempty"`
	TimeSec float64 `json:"tempo_s,omitempty"`
}

// FigureItem represents a generated PNG figure in `bridge.py results`.
type FigureItem struct {
	Nome    string `json:"nome"`
	Caminho string `json:"caminho"`
}

// RunSummary represents a completed experiment base in `bridge.py results`.
type RunSummary struct {
	Nome          string        `json:"nome"`
	ExecutadoEm   string        `json:"executado_em"`
	RelatorioHTML string        `json:"relatorio_html,omitempty"`
	SaidaDir      string        `json:"saida_dir"`
	NEspectros    int           `json:"n_espectros"`
	Classes       []string      `json:"classes"`
	Grupos        []string      `json:"grupos"`
	BestModel     string        `json:"best_model"`
	BestBacc      float64       `json:"best_bacc"`
	Resultados    []ModelResult `json:"resultados"`
	Figuras       []FigureItem  `json:"figuras,omitempty"`
}

// ResultsResponse represents the output of `bridge.py results`.
type ResultsResponse struct {
	OK         bool                `json:"ok"`
	Saida      string              `json:"saida"`
	Bases      []RunSummary        `json:"bases"`
	Validacoes []ValidationSummary `json:"validacoes,omitempty"`
}

// InitResponse represents the output of `bridge.py init`.
type InitResponse struct {
	OK   bool   `json:"ok"`
	Path string `json:"path"`
}

// ParseRunEvent parses a single NDJSON line into a RunEvent.
func ParseRunEvent(line []byte) (RunEvent, error) {
	var ev RunEvent
	err := json.Unmarshal(line, &ev)
	return ev, err
}
