package tui

import (
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"sort"
	"strconv"
	"strings"
	"unicode"

	"github.com/charmbracelet/bubbles/textinput"
	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"
	"raman/internal/theme"
)

const defaultConfigsDir = "cfgs"

type configsMode int

const (
	configsModeList configsMode = iota
	configsModeCreate
	configsModeDuplicate
	configsModeConfirmOverwrite
	configsModeConfirmDelete
	configsModeForm
	configsModeFieldInput
	configsModeRangeInput
	configsModeMulti
	configsModeTable
	configsModeTableEdit
	configsModeConfirmDiscard
)

type formFocus int

const (
	formFocusSections formFocus = iota
	formFocusFields
)

// dataRangeInfo armazena a faixa espectral real de uma pasta de dados obtida via bridge inspect.
type dataRangeInfo struct {
	BaseName string
	Folder   string
	MinCM1   float64
	MaxCM1   float64
	NCanais  int
	HasRange bool
}

// configRangeLoadedMsg entrega o resultado assíncrono de bridge.Client.Inspect para o editor de configs.
type configRangeLoadedMsg struct {
	file     string
	baseName string
	folder   string
	faixaCM1 []float64
	nCanais  int
	err      error
}

// ConfigsModel gerencia a listagem, criação, duplicação, edição em formulário e exclusão de arquivos YAML em cfgs/.
type ConfigsModel struct {
	dir     string
	mode    configsMode
	files   []string
	cursor  int
	offset  int
	width   int
	height  int
	errMsg  string
	infoMsg string

	// Estado do formulário
	editingFile    string
	isNew          bool
	doc            *ConfigDoc
	focus          formFocus
	sectionIdx     int
	fieldIdx       int
	fieldOffset    int
	validationErrs map[string]string

	// Faixa espectral real dos dados (inspeção assíncrona + cache por pasta)
	rangeCache        map[string]dataRangeInfo
	dataRange         *dataRangeInfo
	rangeLoading      bool
	rangeErr          string
	rangeCustomActive map[string]bool
	lastValidRange    map[string]RangeVal
	lastCustomRange   map[string]RangeVal

	// Campo de nome ao criar ou duplicar configuração
	nameInput          textinput.Model
	pendingName        string
	pendingIsDuplicate bool
	duplicateSource    string

	// Alvo para exclusão
	deleteTarget string

	// Sub-tela: entrada de texto/número/lista
	fieldInput textinput.Model
	inputErr   string

	// Sub-tela: faixa opcional [início, fim]
	rangeStartIn textinput.Model
	rangeEndIn   textinput.Model
	rangeFocus   int // 0 = início, 1 = fim

	// Sub-tela: múltipla escolha
	multiCursor   int
	multiSelected map[string]bool

	// Sub-tela: tabelas editáveis (bases, cenarios, dados.rotulos)
	tableCursor  int
	tableOffset  int
	tableEditIdx int // -1 = adicionando nova linha
	tableIn1     textinput.Model
	tableIn2     textinput.Model
	tableFocus   int // 0 = campo 1, 1 = campo 2
}

// NewConfigsModel cria o modelo da tela de gerenciamento de configurações.
func NewConfigsModel(dir string) ConfigsModel {
	if dir == "" {
		dir = defaultConfigsDir
	}

	newInput := func(placeholder string, limit, w int) textinput.Model {
		ti := textinput.New()
		ti.Placeholder = placeholder
		ti.CharLimit = limit
		ti.Width = w
		return ti
	}

	m := ConfigsModel{
		dir:               dir,
		mode:              configsModeList,
		nameInput:         newInput("ex.: meu_experimento.yaml", 80, 50),
		fieldInput:        newInput("", 256, 54),
		rangeStartIn:      newInput("ex.: 400", 24, 20),
		rangeEndIn:        newInput("ex.: 1800", 24, 20),
		tableIn1:          newInput("", 120, 44),
		tableIn2:          newInput("", 240, 54),
		width:             100,
		height:            32,
		rangeCache:        make(map[string]dataRangeInfo),
		rangeCustomActive: make(map[string]bool),
		lastValidRange:    make(map[string]RangeVal),
		lastCustomRange:   make(map[string]RangeVal),
	}
	m.reload()
	return m
}

// SetSize ajusta as dimensões do editor conforme o tamanho do terminal.
func (c *ConfigsModel) SetSize(width, height int) {
	if c.dir == "" { // modelo zerado não inicializado
		return
	}
	if width > 0 {
		c.width = width
	}
	if height > 0 {
		c.height = height
	}
	w := minInt(104, c.width-2)
	if w < 56 {
		w = 56
	}
	inW := minInt(60, w-12)
	if inW < 24 {
		inW = 24
	}
	c.nameInput.Width = inW
	c.fieldInput.Width = inW
	c.tableIn1.Width = minInt(48, inW)
	c.tableIn2.Width = inW
}

// TextInputActive informa se a tela está em edição/entrada/confirmação,
// impedindo que a paleta global ('/') ou 'q' interfiram.
func (c ConfigsModel) TextInputActive() bool {
	return c.mode != configsModeList
}

func (c ConfigsModel) isModified() bool {
	return c.isNew || (c.doc != nil && c.doc.IsDirty())
}

func (c *ConfigsModel) reload() {
	files, err := ListConfigFiles(c.dir)
	if err != nil {
		c.errMsg = "Erro ao listar " + c.dir + "/: " + err.Error()
		c.files = nil
		c.cursor = 0
		c.offset = 0
		return
	}
	c.files = files
	if c.cursor >= len(c.files) {
		if len(c.files) > 0 {
			c.cursor = len(c.files) - 1
		} else {
			c.cursor = 0
		}
	}
	if c.cursor < c.offset {
		c.offset = c.cursor
	}
}

func (c *ConfigsModel) selectFile(name string) {
	for i, f := range c.files {
		if f == name {
			c.cursor = i
			if c.cursor < c.offset {
				c.offset = c.cursor
			} else if c.cursor >= c.offset+10 {
				c.offset = c.cursor - 9
			}
			return
		}
	}
}

func sectionIndexByID(id string) int {
	for i, s := range configSections {
		if s.ID == id {
			return i
		}
	}
	return 0
}

func (c ConfigsModel) currentSection() ConfigSection {
	if c.sectionIdx < 0 || c.sectionIdx >= len(configSections) {
		return configSections[0]
	}
	return configSections[c.sectionIdx]
}

func (c ConfigsModel) currentFields() []ConfigField {
	return SchemaBySection(c.currentSection().ID)
}

func (c ConfigsModel) currentField() (ConfigField, bool) {
	fields := c.currentFields()
	if len(fields) == 0 || c.fieldIdx < 0 || c.fieldIdx >= len(fields) {
		return ConfigField{}, false
	}
	return fields[c.fieldIdx], true
}

func (c ConfigsModel) visibleFieldRows() int {
	rows := c.height - 17
	if rows < 6 {
		rows = 6
	}
	if rows > 18 {
		rows = 18
	}
	return rows
}

func (c *ConfigsModel) ensureFieldVisible() {
	vis := c.visibleFieldRows()
	if c.fieldIdx < c.fieldOffset {
		c.fieldOffset = c.fieldIdx
	} else if c.fieldIdx >= c.fieldOffset+vis {
		c.fieldOffset = c.fieldIdx - vis + 1
	}
	if c.fieldOffset < 0 {
		c.fieldOffset = 0
	}
}

func (c *ConfigsModel) openForm(name string, doc *ConfigDoc, isNew bool) {
	c.editingFile = name
	c.doc = doc
	c.isNew = isNew
	c.mode = configsModeForm
	c.errMsg = ""
	c.validationErrs = doc.Validate()
	c.dataRange = nil
	c.rangeLoading = false
	c.rangeErr = ""
	c.rangeCustomActive = make(map[string]bool)
	c.lastValidRange = make(map[string]RangeVal)
	c.lastCustomRange = make(map[string]RangeVal)
	for _, f := range configSchema {
		if f.Type == FieldRange {
			if rv, ok := doc.Value(f.Path).(RangeVal); ok && rv.Enabled && rv.Start < rv.End {
				c.lastValidRange[f.Path] = rv
				idx := MatchRangePreset(f.RangePresets, rv)
				if idx >= 0 && idx < len(f.RangePresets) && f.RangePresets[idx].IsCustom {
					c.lastCustomRange[f.Path] = rv
				}
			}
		}
	}
	if isNew {
		c.sectionIdx = sectionIndexByID("bases")
		c.focus = formFocusFields
		c.infoMsg = "Nova configuração: adicione ao menos uma base e pressione Ctrl+S para salvar."
	} else {
		c.sectionIdx = 0
		c.focus = formFocusSections
	}
	c.fieldIdx = 0
	c.fieldOffset = 0
	c.SetSize(c.width, c.height)
}

func (c *ConfigsModel) clearFormRangeState() {
	c.dataRange = nil
	c.rangeLoading = false
	c.rangeErr = ""
}

func (c ConfigsModel) isInFormContext() bool {
	switch c.mode {
	case configsModeForm, configsModeFieldInput, configsModeRangeInput,
		configsModeMulti, configsModeTable, configsModeTableEdit, configsModeConfirmDiscard:
		return true
	default:
		return false
	}
}

func (c ConfigsModel) firstExistingBase() (baseName, resolvedPath string, ok bool) {
	if c.doc == nil {
		return "", "", false
	}
	rows, _ := c.doc.Value("bases").([]BaseRow)
	for _, r := range rows {
		if BasePathExists(c.dir, r.Pasta) {
			return r.Nome, ResolveBasePath(c.dir, r.Pasta), true
		}
	}
	return "", "", false
}

func (c *ConfigsModel) handleDataRangeLoaded(msg configRangeLoadedMsg) {
	if !c.isInFormContext() || c.editingFile == "" || c.editingFile != msg.file {
		return
	}
	c.rangeLoading = false
	if msg.err != nil {
		c.rangeErr = msg.err.Error()
		c.dataRange = nil
		return
	}
	if len(msg.faixaCM1) < 2 {
		c.rangeErr = "faixa espectral indisponível nos dados"
		c.dataRange = nil
		return
	}
	minV, maxV := msg.faixaCM1[0], msg.faixaCM1[1]
	if minV > maxV {
		minV, maxV = maxV, minV
	}
	info := dataRangeInfo{
		BaseName: msg.baseName,
		Folder:   msg.folder,
		MinCM1:   minV,
		MaxCM1:   maxV,
		NCanais:  msg.nCanais,
		HasRange: true,
	}
	if c.rangeCache == nil {
		c.rangeCache = make(map[string]dataRangeInfo)
	}
	if msg.folder != "" {
		c.rangeCache[msg.folder] = info
	}
	c.dataRange = &info
	c.rangeErr = ""
}

func (c *ConfigsModel) setRangeCustomActive(path string, active bool) {
	if c.rangeCustomActive == nil {
		c.rangeCustomActive = make(map[string]bool)
	}
	if active {
		c.rangeCustomActive[path] = true
	} else {
		delete(c.rangeCustomActive, path)
	}
}

func (c *ConfigsModel) rememberValidRange(path string, rv RangeVal) {
	if !rv.Enabled || rv.Start >= rv.End {
		return
	}
	if c.lastValidRange == nil {
		c.lastValidRange = make(map[string]RangeVal)
	}
	c.lastValidRange[path] = rv
}

func (c *ConfigsModel) rememberCustomRange(path string, rv RangeVal) {
	if !rv.Enabled || rv.Start >= rv.End {
		return
	}
	if c.lastCustomRange == nil {
		c.lastCustomRange = make(map[string]RangeVal)
	}
	c.lastCustomRange[path] = rv
}

func (c ConfigsModel) activeRangePresetIdx(f ConfigField, rv RangeVal) int {
	if len(f.RangePresets) == 0 {
		return -1
	}
	if c.rangeCustomActive != nil && c.rangeCustomActive[f.Path] && rv.Enabled {
		for i, p := range f.RangePresets {
			if p.IsCustom {
				return i
			}
		}
	}
	return MatchRangePreset(f.RangePresets, rv)
}

func rangeIntersectsData(rv RangeVal, dr *dataRangeInfo) bool {
	if dr == nil || !dr.HasRange || !rv.Enabled {
		return true
	}
	return rv.End >= dr.MinCM1 && rv.Start <= dr.MaxCM1
}

func formatCM1(v float64) string {
	if math.Abs(v-math.Round(v)) < 0.05 {
		return strconv.Itoa(int(math.Round(v)))
	}
	return strconv.FormatFloat(math.Round(v*10)/10, 'f', -1, 64)
}

func rangeWarningFor(rv RangeVal, dr *dataRangeInfo) string {
	if dr == nil || !dr.HasRange || !rv.Enabled || rv.Start >= rv.End {
		return ""
	}
	if !rangeIntersectsData(rv, dr) {
		return fmt.Sprintf("a faixa não cobre nenhum canal (dados: %s–%s cm⁻¹)", formatCM1(dr.MinCM1), formatCM1(dr.MaxCM1))
	}
	// Tolerância de um canal: 1800 com dados até 1797,1 não merece aviso.
	tol := 0.0
	if dr.NCanais > 1 {
		tol = (dr.MaxCM1 - dr.MinCM1) / float64(dr.NCanais-1)
	}
	var msgs []string
	if rv.Start < dr.MinCM1-tol {
		msgs = append(msgs, fmt.Sprintf("%s está abaixo do início dos dados (%s)", formatCM1(rv.Start), formatCM1(dr.MinCM1)))
	}
	if rv.End > dr.MaxCM1+tol {
		msgs = append(msgs, fmt.Sprintf("%s está acima do fim dos dados (%s)", formatCM1(rv.End), formatCM1(dr.MaxCM1)))
	}
	return strings.Join(msgs, "; ")
}

// RangeWarning retorna um aviso (não bloqueante) se a faixa configurada em path sai da faixa real dos dados.
func (c ConfigsModel) RangeWarning(path string) string {
	if c.doc == nil || c.dataRange == nil || !c.dataRange.HasRange {
		return ""
	}
	rv, ok := c.doc.Value(path).(RangeVal)
	if !ok {
		return ""
	}
	return rangeWarningFor(rv, c.dataRange)
}

func (c ConfigsModel) dataRangeHelpLine() string {
	if c.rangeLoading {
		return theme.SubtitleStyle.Render("lendo faixa dos dados…")
	}
	if c.dataRange != nil && c.dataRange.HasRange {
		txt := fmt.Sprintf("Seus dados: %s–%s cm⁻¹ (%d canais)",
			formatCM1(c.dataRange.MinCM1), formatCM1(c.dataRange.MaxCM1), c.dataRange.NCanais)
		if c.dataRange.BaseName != "" {
			txt += " — base " + c.dataRange.BaseName
		}
		return lipgloss.NewStyle().Foreground(theme.Cyan).Render(txt)
	}
	if c.rangeErr != "" {
		return theme.SubtitleStyle.Render("Faixa dos dados indisponível: " + c.rangeErr)
	}
	return ""
}

func (a App) openConfigForm(name string, doc *ConfigDoc, isNew bool) (App, tea.Cmd) {
	a.configs.openForm(name, doc, isNew)
	cmd := a.inspectConfigDataRangeCmd()
	return a, cmd
}

func (a *App) inspectConfigDataRangeCmd() tea.Cmd {
	a.configs.clearFormRangeState()
	baseName, resolvedPath, ok := a.configs.firstExistingBase()
	if !ok {
		return nil
	}
	cacheKey := absPath(resolvedPath)
	if a.configs.rangeCache != nil {
		if cached, hit := a.configs.rangeCache[cacheKey]; hit && cached.HasRange {
			cp := cached
			cp.BaseName = baseName
			a.configs.dataRange = &cp
			return nil
		}
	}
	if a.client == nil {
		return nil
	}
	a.configs.rangeLoading = true
	file := a.configs.editingFile
	regex, _ := a.configs.doc.Value("dados.grupo.regex").(string)
	client := a.client
	return func() tea.Msg {
		res, err := client.Inspect(resolvedPath, regex)
		if err != nil {
			return configRangeLoadedMsg{
				file:     file,
				baseName: baseName,
				folder:   cacheKey,
				err:      err,
			}
		}
		return configRangeLoadedMsg{
			file:     file,
			baseName: baseName,
			folder:   cacheKey,
			faixaCM1: res.FaixaCM1,
			nCanais:  res.NCanais,
		}
	}
}

// --- Funções puras de manipulação de arquivos e validação ---

// ValidateConfigName valida e normaliza o nome de um arquivo de configuração YAML.
func ValidateConfigName(name string) (string, error) {
	trimmed := strings.TrimSpace(name)
	if trimmed == "" {
		return "", errors.New("informe um nome de arquivo")
	}
	if strings.ContainsAny(trimmed, `/\`) || strings.Contains(trimmed, "..") {
		return "", errors.New("o nome não pode conter caminhos ou '..'")
	}
	if strings.HasPrefix(trimmed, ".") {
		return "", errors.New("o nome não pode começar com '.'")
	}
	for _, r := range trimmed {
		if !(unicode.IsLetter(r) || unicode.IsDigit(r) || r == '_' || r == '-' || r == '.') {
			return "", fmt.Errorf("caractere inválido %q (use letras, números, '-', '_' ou '.')", r)
		}
	}

	lower := strings.ToLower(trimmed)
	if strings.HasSuffix(lower, ".yaml") || strings.HasSuffix(lower, ".yml") {
		base := strings.TrimSuffix(trimmed, filepath.Ext(trimmed))
		if base == "" {
			return "", errors.New("informe um nome antes da extensão")
		}
		return trimmed, nil
	}
	return trimmed + ".yaml", nil
}

// ListConfigFiles lista arquivos *.yaml e *.yml no diretório informado, ordenados alfabeticamente.
func ListConfigFiles(dir string) ([]string, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		if os.IsNotExist(err) {
			return nil, nil
		}
		return nil, err
	}
	var out []string
	for _, e := range entries {
		if e.IsDir() {
			continue
		}
		ext := strings.ToLower(filepath.Ext(e.Name()))
		if ext == ".yaml" || ext == ".yml" {
			out = append(out, e.Name())
		}
	}
	sort.Strings(out)
	return out, nil
}

// ReadConfigFile lê o conteúdo UTF-8 de um arquivo de configuração.
func ReadConfigFile(path string) (string, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return "", err
	}
	return string(data), nil
}

// SaveConfigAtomic grava o conteúdo em arquivo temporário no mesmo diretório e renomeia atomicamente.
func SaveConfigAtomic(path, content string) error {
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return fmt.Errorf("criar diretório %s: %w", dir, err)
	}

	tmp, err := os.CreateTemp(dir, ".tmp-config-*.yaml")
	if err != nil {
		return fmt.Errorf("criar arquivo temporário: %w", err)
	}
	tmpPath := tmp.Name()
	cleanup := true
	defer func() {
		if cleanup {
			_ = os.Remove(tmpPath)
		}
	}()

	if _, err := tmp.WriteString(content); err != nil {
		_ = tmp.Close()
		return fmt.Errorf("gravar arquivo temporário: %w", err)
	}
	if err := tmp.Sync(); err != nil {
		_ = tmp.Close()
		return fmt.Errorf("sincronizar arquivo temporário: %w", err)
	}
	if err := tmp.Close(); err != nil {
		return fmt.Errorf("fechar arquivo temporário: %w", err)
	}
	if err := os.Rename(tmpPath, path); err != nil {
		return fmt.Errorf("substituir arquivo de destino: %w", err)
	}
	cleanup = false
	return nil
}

// DeleteConfigFile remove um arquivo de configuração do disco.
func DeleteConfigFile(path string) error {
	return os.Remove(path)
}

// --- Update e integração com App ---

func (a App) updateConfigs(msg tea.Msg) (App, tea.Cmd) {
	switch a.configs.mode {
	case configsModeList:
		return a.updateConfigsList(msg)
	case configsModeCreate, configsModeDuplicate:
		return a.updateConfigsNamePrompt(msg)
	case configsModeConfirmOverwrite:
		return a.updateConfigsConfirmOverwrite(msg)
	case configsModeConfirmDelete:
		return a.updateConfigsConfirmDelete(msg)
	case configsModeForm:
		return a.updateConfigsForm(msg)
	case configsModeFieldInput:
		return a.updateConfigsFieldInput(msg)
	case configsModeRangeInput:
		return a.updateConfigsRangeInput(msg)
	case configsModeMulti:
		return a.updateConfigsMulti(msg)
	case configsModeTable:
		return a.updateConfigsTable(msg)
	case configsModeTableEdit:
		return a.updateConfigsTableEdit(msg)
	case configsModeConfirmDiscard:
		return a.updateConfigsConfirmDiscard(msg)
	}
	return a, nil
}

func (a App) updateConfigsList(msg tea.Msg) (App, tea.Cmd) {
	key, ok := msg.(tea.KeyMsg)
	if !ok {
		return a, nil
	}

	switch key.String() {
	case "esc", "q":
		a.screen = ScreenHome
		return a, nil
	case "up", "k":
		if a.configs.cursor > 0 {
			a.configs.cursor--
			if a.configs.cursor < a.configs.offset {
				a.configs.offset = a.configs.cursor
			}
		}
	case "down", "j":
		if a.configs.cursor < len(a.configs.files)-1 {
			a.configs.cursor++
			if a.configs.cursor >= a.configs.offset+10 {
				a.configs.offset = a.configs.cursor - 9
			}
		}
	case "enter", "e":
		if len(a.configs.files) == 0 {
			return a, nil
		}
		name := a.configs.files[a.configs.cursor]
		fullPath := filepath.Join(a.configs.dir, name)
		content, err := ReadConfigFile(fullPath)
		if err != nil {
			a.configs.errMsg = "Erro ao abrir " + name + ": " + err.Error()
			return a, nil
		}
		doc, err := LoadConfigDoc(content)
		if err != nil {
			a.configs.errMsg = "Erro ao interpretar " + name + ": " + err.Error()
			return a, nil
		}
		a.configs.infoMsg = ""
		return a.openConfigForm(name, doc, false)
	case "n":
		a.configs.mode = configsModeCreate
		a.configs.pendingIsDuplicate = false
		a.configs.duplicateSource = ""
		a.configs.nameInput.Placeholder = "ex.: meu_experimento.yaml"
		a.configs.nameInput.SetValue("")
		a.configs.errMsg = ""
		a.configs.infoMsg = ""
		return a, a.configs.nameInput.Focus()
	case "c":
		if len(a.configs.files) == 0 {
			return a, nil
		}
		src := a.configs.files[a.configs.cursor]
		base := strings.TrimSuffix(src, filepath.Ext(src))
		a.configs.mode = configsModeDuplicate
		a.configs.pendingIsDuplicate = true
		a.configs.duplicateSource = src
		a.configs.nameInput.Placeholder = "ex.: " + base + "_copia.yaml"
		a.configs.nameInput.SetValue("")
		a.configs.errMsg = ""
		a.configs.infoMsg = ""
		return a, a.configs.nameInput.Focus()
	case "d":
		if len(a.configs.files) == 0 {
			return a, nil
		}
		a.configs.deleteTarget = a.configs.files[a.configs.cursor]
		a.configs.mode = configsModeConfirmDelete
		a.configs.errMsg = ""
		a.configs.infoMsg = ""
	}
	return a, nil
}

func (a App) updateConfigsNamePrompt(msg tea.Msg) (App, tea.Cmd) {
	if key, ok := msg.(tea.KeyMsg); ok {
		switch key.String() {
		case "esc":
			a.configs.nameInput.Blur()
			a.configs.mode = configsModeList
			a.configs.errMsg = ""
			a.configs.pendingIsDuplicate = false
			a.configs.duplicateSource = ""
			return a, nil
		case "enter":
			normalized, err := ValidateConfigName(a.configs.nameInput.Value())
			if err != nil {
				a.configs.errMsg = err.Error()
				return a, nil
			}
			fullPath := filepath.Join(a.configs.dir, normalized)
			if _, err := os.Stat(fullPath); err == nil {
				a.configs.pendingName = normalized
				a.configs.nameInput.Blur()
				a.configs.mode = configsModeConfirmOverwrite
				a.configs.errMsg = ""
				return a, nil
			}
			return a.finishCreateOrDuplicate(normalized)
		}
	}
	var cmd tea.Cmd
	a.configs.nameInput, cmd = a.configs.nameInput.Update(msg)
	return a, cmd
}

func (a App) updateConfigsConfirmOverwrite(msg tea.Msg) (App, tea.Cmd) {
	key, ok := msg.(tea.KeyMsg)
	if !ok {
		return a, nil
	}
	switch strings.ToLower(key.String()) {
	case "s":
		return a.finishCreateOrDuplicate(a.configs.pendingName)
	case "n", "esc":
		if a.configs.pendingIsDuplicate {
			a.configs.mode = configsModeDuplicate
		} else {
			a.configs.mode = configsModeCreate
		}
		a.configs.pendingName = ""
		return a, a.configs.nameInput.Focus()
	}
	return a, nil
}

func (a App) finishCreateOrDuplicate(name string) (App, tea.Cmd) {
	a.configs.nameInput.Blur()
	a.configs.pendingName = ""

	if a.configs.pendingIsDuplicate {
		srcPath := filepath.Join(a.configs.dir, a.configs.duplicateSource)
		content, err := ReadConfigFile(srcPath)
		if err != nil {
			a.configs.errMsg = "Erro ao ler origem: " + err.Error()
			a.configs.mode = configsModeList
			return a, nil
		}
		dstPath := filepath.Join(a.configs.dir, name)
		if err := SaveConfigAtomic(dstPath, content); err != nil {
			a.configs.errMsg = "Erro ao duplicar arquivo: " + err.Error()
			a.configs.mode = configsModeList
			return a, nil
		}
		doc, err := LoadConfigDoc(content)
		if err != nil {
			a.configs.errMsg = "Erro ao interpretar cópia: " + err.Error()
			a.configs.mode = configsModeList
			return a, nil
		}
		a.configs.pendingIsDuplicate = false
		a.configs.duplicateSource = ""
		a.configs.reload()
		a.configs.selectFile(name)
		a.home.hasConfig = true
		a.home.configPath = filepath.ToSlash(dstPath)
		a.configs.infoMsg = "Duplicado para " + filepath.ToSlash(dstPath)
		return a.openConfigForm(name, doc, false)
	}

	// Nova configuração: começa no padrão e já abre a seção Bases
	doc := NewDefaultConfigDoc()
	return a.openConfigForm(name, doc, true)
}

func (a App) updateConfigsForm(msg tea.Msg) (App, tea.Cmd) {
	key, ok := msg.(tea.KeyMsg)
	if !ok {
		return a, nil
	}

	switch key.String() {
	case "ctrl+s":
		return a.saveFormConfig()

	case "esc":
		if a.configs.focus == formFocusFields { // Esc nos campos volta à coluna de seções
			a.configs.focus = formFocusSections
			return a, nil
		}
		if a.configs.isModified() {
			a.configs.mode = configsModeConfirmDiscard
			return a, nil
		}
		a.configs.mode = configsModeList
		a.configs.editingFile = ""
		a.configs.clearFormRangeState()
		a.configs.errMsg = ""
		return a, nil

	case "tab", "shift+tab":
		if a.configs.focus == formFocusSections {
			a.configs.focus = formFocusFields
		} else {
			a.configs.focus = formFocusSections
		}
		return a, nil
	}

	if a.configs.focus == formFocusSections {
		switch key.String() {
		case "up", "k":
			if a.configs.sectionIdx > 0 {
				a.configs.sectionIdx--
				a.configs.fieldIdx = 0
				a.configs.fieldOffset = 0
			}
		case "down", "j":
			if a.configs.sectionIdx < len(configSections)-1 {
				a.configs.sectionIdx++
				a.configs.fieldIdx = 0
				a.configs.fieldOffset = 0
			}
		case "enter", "right", "l":
			a.configs.focus = formFocusFields
		}
		return a, nil
	}

	// Foco na coluna de campos
	fields := a.configs.currentFields()
	if len(fields) == 0 {
		return a, nil
	}

	switch key.String() {
	case "up", "k":
		if a.configs.fieldIdx > 0 {
			a.configs.fieldIdx--
			a.configs.ensureFieldVisible()
		}
	case "down", "j":
		if a.configs.fieldIdx < len(fields)-1 {
			a.configs.fieldIdx++
			a.configs.ensureFieldVisible()
		}
	case "left":
		a.configs.adjustCurrentField(-1)
	case "right":
		a.configs.adjustCurrentField(1)
	case " ":
		a.configs.toggleCurrentField()
	case "r":
		if f, ok := a.configs.currentField(); ok {
			a.configs.doc.ResetField(f.Path)
			if f.Type == FieldRange {
				a.configs.setRangeCustomActive(f.Path, false)
			}
			a.configs.validationErrs = a.configs.doc.Validate()
			a.configs.infoMsg = f.Label + " restaurado ao padrão."
			a.configs.errMsg = ""
		}
	case "enter":
		return a.activateCurrentField()
	}

	return a, nil
}

func (c *ConfigsModel) adjustCurrentField(delta int) {
	f, ok := c.currentField()
	if !ok || c.doc == nil {
		return
	}
	c.errMsg = ""
	c.infoMsg = ""

	switch f.Type {
	case FieldBool:
		cur, _ := c.doc.Value(f.Path).(bool)
		c.doc.SetValue(f.Path, !cur)

	case FieldChoice:
		if len(f.Options) == 0 {
			return
		}
		cur, _ := c.doc.Value(f.Path).(string)
		idx := 0
		for i, opt := range f.Options {
			if opt == cur {
				idx = i
				break
			}
		}
		idx = (idx + delta + len(f.Options)) % len(f.Options)
		c.doc.SetValue(f.Path, f.Options[idx])

	case FieldInt:
		cur, _ := c.doc.Value(f.Path).(int)
		step := int(f.Step)
		if step == 0 {
			step = 1
		}
		next := cur + delta*step
		if f.HasMin && next < int(f.Min) {
			next = int(f.Min)
		}
		if f.HasMax && next > int(f.Max) {
			next = int(f.Max)
		}
		c.doc.SetValue(f.Path, next)

	case FieldFloat:
		cur, _ := c.doc.Value(f.Path).(float64)
		step := f.Step
		if step == 0 {
			step = 0.1
		}
		next := roundFloat(cur + float64(delta)*step)
		if f.HasMin && next < f.Min {
			next = f.Min
		}
		if f.HasMax && next > f.Max {
			next = f.Max
		}
		c.doc.SetValue(f.Path, next)

	case FieldRange:
		rv, _ := c.doc.Value(f.Path).(RangeVal)
		if len(f.RangePresets) == 0 {
			rv.Enabled = !rv.Enabled
			if rv.Enabled && rv.Start == 0 && rv.End == 0 {
				rv.Start = 400
				rv.End = 1800
			}
			c.doc.SetValue(f.Path, rv)
			break
		}

		c.rememberValidRange(f.Path, rv)
		idx := c.activeRangePresetIdx(f, rv)
		if idx < 0 {
			idx = 0
		}
		idx = (idx + delta + len(f.RangePresets)) % len(f.RangePresets)
		target := f.RangePresets[idx]
		if target.IsCustom {
			var next RangeVal
			if prev, ok := c.lastCustomRange[f.Path]; ok && prev.Enabled && prev.Start < prev.End {
				next = prev
			} else if c.dataRange != nil && c.dataRange.HasRange && c.dataRange.MinCM1 < c.dataRange.MaxCM1 {
				next = RangeVal{
					Enabled: true,
					Start:   math.Round(c.dataRange.MinCM1*10) / 10,
					End:     math.Round(c.dataRange.MaxCM1*10) / 10,
				}
			} else if rv.Enabled && rv.Start < rv.End {
				next = rv
			} else if prev, ok := c.lastValidRange[f.Path]; ok && prev.Enabled && prev.Start < prev.End {
				next = prev
			} else {
				next = RangeVal{Enabled: true, Start: 400, End: 1800}
			}
			c.doc.SetValue(f.Path, next)
			c.rememberValidRange(f.Path, next)
			c.setRangeCustomActive(f.Path, true)
		} else {
			c.doc.SetValue(f.Path, target.Value)
			c.setRangeCustomActive(f.Path, false)
			if target.Value.Enabled {
				c.rememberValidRange(f.Path, target.Value)
			}
		}
	}

	c.validationErrs = c.doc.Validate()
}

func (c *ConfigsModel) toggleCurrentField() {
	f, ok := c.currentField()
	if !ok || c.doc == nil {
		return
	}
	switch f.Type {
	case FieldBool:
		c.adjustCurrentField(1)
	case FieldRange:
		c.errMsg = ""
		c.infoMsg = ""
		rv, _ := c.doc.Value(f.Path).(RangeVal)
		if rv.Enabled {
			c.rememberValidRange(f.Path, rv)
			c.doc.SetValue(f.Path, RangeVal{Enabled: false})
			c.setRangeCustomActive(f.Path, false)
		} else {
			next := RangeVal{Enabled: true, Start: 400, End: 1800}
			if prev, ok := c.lastValidRange[f.Path]; ok && prev.Enabled && prev.Start < prev.End {
				next = prev
			} else if c.dataRange != nil && c.dataRange.HasRange && c.dataRange.MinCM1 < c.dataRange.MaxCM1 {
				next = RangeVal{
					Enabled: true,
					Start:   math.Round(c.dataRange.MinCM1*10) / 10,
					End:     math.Round(c.dataRange.MaxCM1*10) / 10,
				}
			}
			c.doc.SetValue(f.Path, next)
		}
		c.validationErrs = c.doc.Validate()
	}
}

func (a App) activateCurrentField() (App, tea.Cmd) {
	f, ok := a.configs.currentField()
	if !ok || a.configs.doc == nil {
		return a, nil
	}
	a.configs.errMsg = ""
	a.configs.infoMsg = ""

	switch f.Type {
	case FieldBool:
		a.configs.adjustCurrentField(1)
		return a, nil

	case FieldChoice:
		a.configs.adjustCurrentField(1)
		return a, nil

	case FieldMulti:
		cur, _ := a.configs.doc.Value(f.Path).([]string)
		sel := make(map[string]bool, len(cur))
		for _, item := range cur {
			sel[item] = true
		}
		a.configs.multiSelected = sel
		a.configs.multiCursor = 0
		a.configs.mode = configsModeMulti
		return a, nil

	case FieldInt, FieldFloat, FieldNumList, FieldText:
		var initVal string
		switch f.Type {
		case FieldInt:
			v, _ := a.configs.doc.Value(f.Path).(int)
			initVal = strconv.Itoa(v)
		case FieldFloat:
			v, _ := a.configs.doc.Value(f.Path).(float64)
			initVal = formatNumber(v)
		case FieldNumList:
			v, _ := a.configs.doc.Value(f.Path).([]float64)
			initVal = FormatNumberList(v, f.IntOnly)
		case FieldText:
			initVal, _ = a.configs.doc.Value(f.Path).(string)
		}
		a.configs.fieldInput.Placeholder = f.Placeholder
		a.configs.fieldInput.SetValue(initVal)
		a.configs.fieldInput.CursorEnd()
		a.configs.inputErr = ""
		a.configs.mode = configsModeFieldInput
		return a, a.configs.fieldInput.Focus()

	case FieldRange:
		rv, _ := a.configs.doc.Value(f.Path).(RangeVal)
		if rv.Enabled {
			a.configs.rangeStartIn.SetValue(formatNumber(rv.Start))
			a.configs.rangeEndIn.SetValue(formatNumber(rv.End))
		} else {
			a.configs.rangeStartIn.SetValue("")
			a.configs.rangeEndIn.SetValue("")
		}
		a.configs.rangeFocus = 0
		a.configs.inputErr = ""
		a.configs.rangeEndIn.Blur()
		a.configs.mode = configsModeRangeInput
		return a, a.configs.rangeStartIn.Focus()

	case FieldBases, FieldScenarios, FieldLabels:
		a.configs.tableCursor = 0
		a.configs.tableOffset = 0
		a.configs.mode = configsModeTable
		return a, nil
	}

	return a, nil
}

func (a App) saveFormConfig() (App, tea.Cmd) {
	if a.configs.doc == nil {
		return a, nil
	}
	errs := a.configs.doc.Validate()
	a.configs.validationErrs = errs
	if len(errs) > 0 {
		// Posiciona no primeiro campo com erro na ordem do schema
		for _, f := range configSchema {
			if msg, has := errs[f.Path]; has {
				a.configs.errMsg = fmt.Sprintf("%s: %s", f.Label, msg)
				a.configs.infoMsg = ""
				a.configs.sectionIdx = sectionIndexByID(f.Section)
				secFields := SchemaBySection(f.Section)
				for idx, sf := range secFields {
					if sf.Path == f.Path {
						a.configs.fieldIdx = idx
						a.configs.ensureFieldVisible()
						break
					}
				}
				a.configs.focus = formFocusFields
				break
			}
		}
		return a, nil
	}

	content, err := a.configs.doc.MarshalYAML()
	if err != nil {
		a.configs.errMsg = "Erro ao serializar YAML: " + err.Error()
		a.configs.infoMsg = ""
		return a, nil
	}

	fullPath := filepath.Join(a.configs.dir, a.configs.editingFile)
	if err := SaveConfigAtomic(fullPath, content); err != nil {
		a.configs.errMsg = "Erro ao salvar: " + err.Error()
		a.configs.infoMsg = ""
		return a, nil
	}

	a.configs.doc.CommitSaved(content)
	a.configs.isNew = false
	a.configs.errMsg = ""
	a.configs.validationErrs = nil
	slashPath := filepath.ToSlash(fullPath)
	a.configs.infoMsg = "Salvo em " + slashPath
	a.configs.reload()
	a.configs.selectFile(a.configs.editingFile)
	a.home.hasConfig = true
	a.home.configPath = slashPath
	return a, nil
}

// --- Sub-tela: FieldInput (texto, int, float, lista de números) ---

func (a App) updateConfigsFieldInput(msg tea.Msg) (App, tea.Cmd) {
	f, ok := a.configs.currentField()
	if !ok {
		a.configs.mode = configsModeForm
		return a, nil
	}

	if key, ok := msg.(tea.KeyMsg); ok {
		switch key.String() {
		case "esc":
			a.configs.fieldInput.Blur()
			a.configs.inputErr = ""
			a.configs.mode = configsModeForm
			return a, nil

		case "enter":
			raw := a.configs.fieldInput.Value()
			if err := a.configs.applyFieldInput(f, raw); err != nil {
				a.configs.inputErr = err.Error()
				return a, nil
			}
			a.configs.fieldInput.Blur()
			a.configs.inputErr = ""
			a.configs.validationErrs = a.configs.doc.Validate()
			a.configs.mode = configsModeForm
			return a, nil
		}
	}

	var cmd tea.Cmd
	a.configs.fieldInput, cmd = a.configs.fieldInput.Update(msg)

	// Validação instantânea de regex durante a digitação
	if f.Type == FieldText && f.IsRegex {
		val := a.configs.fieldInput.Value()
		if f.Optional && strings.TrimSpace(val) == "" {
			a.configs.inputErr = ""
		} else if _, err := regexp.Compile(val); err != nil {
			a.configs.inputErr = "regex inválida: " + err.Error()
		} else {
			a.configs.inputErr = ""
		}
	}
	return a, cmd
}

func (c *ConfigsModel) applyFieldInput(f ConfigField, raw string) error {
	s := strings.TrimSpace(raw)
	switch f.Type {
	case FieldInt:
		v, err := strconv.Atoi(s)
		if err != nil {
			return fmt.Errorf("informe um número inteiro válido")
		}
		if f.HasMin && float64(v) < f.Min {
			return fmt.Errorf("valor mínimo permitido: %.0f", f.Min)
		}
		if f.HasMax && float64(v) > f.Max {
			return fmt.Errorf("valor máximo permitido: %.0f", f.Max)
		}
		c.doc.SetValue(f.Path, v)
		return nil

	case FieldFloat:
		normalized := strings.ReplaceAll(s, ",", ".")
		v, err := strconv.ParseFloat(normalized, 64)
		if err != nil || math.IsNaN(v) || math.IsInf(v, 0) {
			return fmt.Errorf("informe um número real válido")
		}
		if f.HasMin && v < f.Min {
			return fmt.Errorf("valor mínimo permitido: %s", formatNumber(f.Min))
		}
		if f.HasMax && v > f.Max {
			return fmt.Errorf("valor máximo permitido: %s", formatNumber(f.Max))
		}
		c.doc.SetValue(f.Path, v)
		return nil

	case FieldNumList:
		nums, err := ParseNumberList(raw, f.IntOnly)
		if err != nil {
			return err
		}
		if f.Path == "retreino.fracoes" {
			for _, fr := range nums {
				if fr <= 0 || fr >= 1 {
					return errors.New("cada fração deve estar estritamente entre 0 e 1")
				}
			}
		}
		c.doc.SetValue(f.Path, nums)
		return nil

	case FieldText:
		if f.IsRegex && (!f.Optional || s != "") {
			if _, err := regexp.Compile(raw); err != nil {
				return fmt.Errorf("regex inválida: %w", err)
			}
		}
		if f.Optional && s == "" {
			c.doc.SetValue(f.Path, "")
			return nil
		}
		c.doc.SetValue(f.Path, raw)
		return nil
	}
	return nil
}

// --- Sub-tela: RangeInput (faixa opcional [início, fim]) ---

func (a App) updateConfigsRangeInput(msg tea.Msg) (App, tea.Cmd) {
	f, ok := a.configs.currentField()
	if !ok {
		a.configs.mode = configsModeForm
		return a, nil
	}

	if key, ok := msg.(tea.KeyMsg); ok {
		switch key.String() {
		case "esc":
			a.configs.rangeStartIn.Blur()
			a.configs.rangeEndIn.Blur()
			a.configs.inputErr = ""
			a.configs.mode = configsModeForm
			return a, nil

		case "tab", "shift+tab", "up", "down":
			if a.configs.rangeFocus == 0 {
				a.configs.rangeFocus = 1
				a.configs.rangeStartIn.Blur()
				return a, a.configs.rangeEndIn.Focus()
			}
			a.configs.rangeFocus = 0
			a.configs.rangeEndIn.Blur()
			return a, a.configs.rangeStartIn.Focus()

		case "ctrl+x":
			// Desativar faixa (faixa inteira / nenhuma)
			a.configs.doc.SetValue(f.Path, RangeVal{Enabled: false})
			a.configs.setRangeCustomActive(f.Path, false)
			a.configs.validationErrs = a.configs.doc.Validate()
			a.configs.rangeStartIn.Blur()
			a.configs.rangeEndIn.Blur()
			a.configs.inputErr = ""
			a.configs.mode = configsModeForm
			return a, nil

		case "enter":
			s1 := strings.TrimSpace(strings.ReplaceAll(a.configs.rangeStartIn.Value(), ",", "."))
			s2 := strings.TrimSpace(strings.ReplaceAll(a.configs.rangeEndIn.Value(), ",", "."))
			if s1 == "" && s2 == "" {
				a.configs.doc.SetValue(f.Path, RangeVal{Enabled: false})
				a.configs.setRangeCustomActive(f.Path, false)
				a.configs.validationErrs = a.configs.doc.Validate()
				a.configs.rangeStartIn.Blur()
				a.configs.rangeEndIn.Blur()
				a.configs.inputErr = ""
				a.configs.mode = configsModeForm
				return a, nil
			}
			v1, err1 := strconv.ParseFloat(s1, 64)
			v2, err2 := strconv.ParseFloat(s2, 64)
			if err1 != nil || err2 != nil {
				a.configs.inputErr = "informe dois números válidos (ou deixe ambos vazios para desativar)"
				return a, nil
			}
			if v1 >= v2 {
				a.configs.inputErr = "início deve ser menor que fim"
				return a, nil
			}
			rv := RangeVal{Enabled: true, Start: v1, End: v2}
			a.configs.doc.SetValue(f.Path, rv)
			a.configs.rememberValidRange(f.Path, rv)
			a.configs.rememberCustomRange(f.Path, rv)
			a.configs.setRangeCustomActive(f.Path, true)
			a.configs.validationErrs = a.configs.doc.Validate()
			a.configs.rangeStartIn.Blur()
			a.configs.rangeEndIn.Blur()
			a.configs.inputErr = ""
			a.configs.mode = configsModeForm
			return a, nil
		}
	}

	var cmd tea.Cmd
	if a.configs.rangeFocus == 0 {
		a.configs.rangeStartIn, cmd = a.configs.rangeStartIn.Update(msg)
	} else {
		a.configs.rangeEndIn, cmd = a.configs.rangeEndIn.Update(msg)
	}
	return a, cmd
}

// --- Sub-tela: Multi-select ([x] caixas) ---

func (a App) updateConfigsMulti(msg tea.Msg) (App, tea.Cmd) {
	f, ok := a.configs.currentField()
	if !ok {
		a.configs.mode = configsModeForm
		return a, nil
	}
	key, ok := msg.(tea.KeyMsg)
	if !ok {
		return a, nil
	}

	switch key.String() {
	case "esc":
		a.configs.mode = configsModeForm
		return a, nil
	case "up", "k":
		if a.configs.multiCursor > 0 {
			a.configs.multiCursor--
		}
	case "down", "j":
		if a.configs.multiCursor < len(f.Options)-1 {
			a.configs.multiCursor++
		}
	case " ":
		if a.configs.multiCursor >= 0 && a.configs.multiCursor < len(f.Options) {
			opt := f.Options[a.configs.multiCursor]
			a.configs.multiSelected[opt] = !a.configs.multiSelected[opt]
		}
	case "enter":
		var selected []string
		for _, opt := range f.Options {
			if a.configs.multiSelected[opt] {
				selected = append(selected, opt)
			}
		}
		// itens do YAML fora da lista de opções (ex.: modelos novos) são mantidos, não descartados
		cur, _ := a.configs.doc.Value(f.Path).([]string)
		for _, item := range cur {
			if !slices.Contains(f.Options, item) {
				selected = append(selected, item)
			}
		}
		a.configs.doc.SetValue(f.Path, selected)
		a.configs.validationErrs = a.configs.doc.Validate()
		a.configs.mode = configsModeForm
		return a, nil
	}
	return a, nil
}

// --- Sub-tela: Tabelas editáveis (bases, cenarios, dados.rotulos) ---

func (c ConfigsModel) tableRowCount(f ConfigField) int {
	switch f.Type {
	case FieldBases:
		rows, _ := c.doc.Value(f.Path).([]BaseRow)
		return len(rows)
	case FieldScenarios:
		rows, _ := c.doc.Value(f.Path).([]ScenarioRow)
		return len(rows)
	case FieldLabels:
		rows, _ := c.doc.Value(f.Path).([]LabelRow)
		return len(rows)
	}
	return 0
}

func (a App) updateConfigsTable(msg tea.Msg) (App, tea.Cmd) {
	f, ok := a.configs.currentField()
	if !ok {
		a.configs.mode = configsModeForm
		return a, nil
	}
	key, ok := msg.(tea.KeyMsg)
	if !ok {
		return a, nil
	}

	n := a.configs.tableRowCount(f)
	switch key.String() {
	case "esc":
		a.configs.mode = configsModeForm
		if f.Type == FieldBases {
			cmd := a.inspectConfigDataRangeCmd()
			return a, cmd
		}
		return a, nil
	case "up", "k":
		if a.configs.tableCursor > 0 {
			a.configs.tableCursor--
			if a.configs.tableCursor < a.configs.tableOffset {
				a.configs.tableOffset = a.configs.tableCursor
			}
		}
	case "down", "j":
		if a.configs.tableCursor < n-1 {
			a.configs.tableCursor++
			if a.configs.tableCursor >= a.configs.tableOffset+8 {
				a.configs.tableOffset = a.configs.tableCursor - 7
			}
		}
	case "a":
		return a.openTableRowEdit(f, -1)
	case "enter", "e":
		if n > 0 && a.configs.tableCursor < n {
			return a.openTableRowEdit(f, a.configs.tableCursor)
		}
	case "x", "d":
		if n > 0 && a.configs.tableCursor < n {
			a.configs.deleteTableRow(f, a.configs.tableCursor)
			newN := a.configs.tableRowCount(f)
			if a.configs.tableCursor >= newN && newN > 0 {
				a.configs.tableCursor = newN - 1
			}
			a.configs.validationErrs = a.configs.doc.Validate()
		}
	}
	return a, nil
}

func (a App) openTableRowEdit(f ConfigField, idx int) (App, tea.Cmd) {
	a.configs.tableEditIdx = idx
	a.configs.tableFocus = 0
	a.configs.inputErr = ""

	switch f.Type {
	case FieldBases:
		a.configs.tableIn1.Placeholder = "ex.: brutos"
		a.configs.tableIn2.Placeholder = "ex.: ./dados ou ../../dados_espectros/..."
		if idx >= 0 {
			rows, _ := a.configs.doc.Value(f.Path).([]BaseRow)
			a.configs.tableIn1.SetValue(rows[idx].Nome)
			a.configs.tableIn2.SetValue(rows[idx].Pasta)
		} else {
			a.configs.tableIn1.SetValue("")
			a.configs.tableIn2.SetValue("")
		}

	case FieldScenarios:
		a.configs.tableIn1.Placeholder = "ex.: sem_dia01"
		a.configs.tableIn2.Placeholder = "ex.: dia01, dia02 (opcional)"
		if idx >= 0 {
			rows, _ := a.configs.doc.Value(f.Path).([]ScenarioRow)
			a.configs.tableIn1.SetValue(rows[idx].Nome)
			a.configs.tableIn2.SetValue(strings.Join(rows[idx].ExcluirGrupos, ", "))
		} else {
			a.configs.tableIn1.SetValue("")
			a.configs.tableIn2.SetValue("")
		}

	case FieldLabels:
		a.configs.tableIn1.Placeholder = "ex.: Fenilmercurio1"
		a.configs.tableIn2.Placeholder = "ex.: FM1"
		if idx >= 0 {
			rows, _ := a.configs.doc.Value(f.Path).([]LabelRow)
			a.configs.tableIn1.SetValue(rows[idx].Subpasta)
			a.configs.tableIn2.SetValue(rows[idx].Rotulo)
		} else {
			a.configs.tableIn1.SetValue("")
			a.configs.tableIn2.SetValue("")
		}
	}

	a.configs.tableIn2.Blur()
	a.configs.mode = configsModeTableEdit
	return a, a.configs.tableIn1.Focus()
}

func (c *ConfigsModel) deleteTableRow(f ConfigField, idx int) {
	switch f.Type {
	case FieldBases:
		rows, _ := c.doc.Value(f.Path).([]BaseRow)
		cp := make([]BaseRow, 0, len(rows)-1)
		cp = append(cp, rows[:idx]...)
		cp = append(cp, rows[idx+1:]...)
		c.doc.SetValue(f.Path, cp)
	case FieldScenarios:
		rows, _ := c.doc.Value(f.Path).([]ScenarioRow)
		cp := make([]ScenarioRow, 0, len(rows)-1)
		cp = append(cp, rows[:idx]...)
		cp = append(cp, rows[idx+1:]...)
		c.doc.SetValue(f.Path, cp)
	case FieldLabels:
		rows, _ := c.doc.Value(f.Path).([]LabelRow)
		cp := make([]LabelRow, 0, len(rows)-1)
		cp = append(cp, rows[:idx]...)
		cp = append(cp, rows[idx+1:]...)
		c.doc.SetValue(f.Path, cp)
	}
}

func (a App) updateConfigsTableEdit(msg tea.Msg) (App, tea.Cmd) {
	f, ok := a.configs.currentField()
	if !ok {
		a.configs.mode = configsModeForm
		return a, nil
	}

	if key, ok := msg.(tea.KeyMsg); ok {
		switch key.String() {
		case "esc":
			a.configs.tableIn1.Blur()
			a.configs.tableIn2.Blur()
			a.configs.inputErr = ""
			a.configs.mode = configsModeTable
			return a, nil

		case "tab", "shift+tab", "up", "down":
			if a.configs.tableFocus == 0 {
				a.configs.tableFocus = 1
				a.configs.tableIn1.Blur()
				return a, a.configs.tableIn2.Focus()
			}
			a.configs.tableFocus = 0
			a.configs.tableIn2.Blur()
			return a, a.configs.tableIn1.Focus()

		case "enter":
			v1 := strings.TrimSpace(a.configs.tableIn1.Value())
			v2 := strings.TrimSpace(a.configs.tableIn2.Value())
			// Se está no campo 1 e o campo 2 é obrigatório e vazio, avança para o campo 2
			if a.configs.tableFocus == 0 && v1 != "" && v2 == "" && (f.Type == FieldBases || f.Type == FieldLabels) {
				a.configs.tableFocus = 1
				a.configs.tableIn1.Blur()
				return a, a.configs.tableIn2.Focus()
			}
			if err := a.configs.commitTableRow(f, v1, v2); err != nil {
				a.configs.inputErr = err.Error()
				return a, nil
			}
			a.configs.tableIn1.Blur()
			a.configs.tableIn2.Blur()
			a.configs.inputErr = ""
			a.configs.validationErrs = a.configs.doc.Validate()
			a.configs.mode = configsModeTable
			return a, nil
		}
	}

	var cmd tea.Cmd
	if a.configs.tableFocus == 0 {
		a.configs.tableIn1, cmd = a.configs.tableIn1.Update(msg)
	} else {
		a.configs.tableIn2, cmd = a.configs.tableIn2.Update(msg)
	}
	return a, cmd
}

func (c *ConfigsModel) commitTableRow(f ConfigField, v1, v2 string) error {
	switch f.Type {
	case FieldBases:
		if v1 == "" {
			return errors.New("informe o nome da base")
		}
		if v2 == "" {
			return errors.New("informe a pasta da base")
		}
		rows, _ := c.doc.Value(f.Path).([]BaseRow)
		cp := make([]BaseRow, len(rows))
		copy(cp, rows)
		if c.tableEditIdx >= 0 && c.tableEditIdx < len(cp) {
			cp[c.tableEditIdx].Nome = v1
			cp[c.tableEditIdx].Pasta = v2
		} else {
			cp = append(cp, BaseRow{Nome: v1, Pasta: v2})
			c.tableCursor = len(cp) - 1
		}
		c.doc.SetValue(f.Path, cp)
		return nil

	case FieldScenarios:
		if v1 == "" {
			return errors.New("informe o nome do cenário")
		}
		var excl []string
		if v2 != "" {
			for _, part := range strings.Split(v2, ",") {
				if p := strings.TrimSpace(part); p != "" {
					excl = append(excl, p)
				}
			}
		}
		rows, _ := c.doc.Value(f.Path).([]ScenarioRow)
		cp := make([]ScenarioRow, len(rows))
		copy(cp, rows)
		if c.tableEditIdx >= 0 && c.tableEditIdx < len(cp) {
			cp[c.tableEditIdx].Nome = v1
			cp[c.tableEditIdx].ExcluirGrupos = excl
		} else {
			cp = append(cp, ScenarioRow{Nome: v1, ExcluirGrupos: excl})
			c.tableCursor = len(cp) - 1
		}
		c.doc.SetValue(f.Path, cp)
		return nil

	case FieldLabels:
		if v1 == "" || v2 == "" {
			return errors.New("informe a subpasta e o rótulo curto")
		}
		rows, _ := c.doc.Value(f.Path).([]LabelRow)
		cp := make([]LabelRow, len(rows))
		copy(cp, rows)
		if c.tableEditIdx >= 0 && c.tableEditIdx < len(cp) {
			cp[c.tableEditIdx] = LabelRow{Subpasta: v1, Rotulo: v2}
		} else {
			cp = append(cp, LabelRow{Subpasta: v1, Rotulo: v2})
			c.tableCursor = len(cp) - 1
		}
		c.doc.SetValue(f.Path, cp)
		return nil
	}
	return nil
}

// --- Confirmações (descartar / deletar) ---

func (a App) updateConfigsConfirmDiscard(msg tea.Msg) (App, tea.Cmd) {
	key, ok := msg.(tea.KeyMsg)
	if !ok {
		return a, nil
	}
	switch strings.ToLower(key.String()) {
	case "s":
		a.configs.mode = configsModeList
		a.configs.editingFile = ""
		a.configs.clearFormRangeState()
		a.configs.errMsg = ""
		a.configs.infoMsg = "Alterações descartadas."
		a.configs.isNew = false
		return a, nil
	case "n", "esc":
		a.configs.mode = configsModeForm
		return a, nil
	}
	return a, nil
}

func (a App) updateConfigsConfirmDelete(msg tea.Msg) (App, tea.Cmd) {
	key, ok := msg.(tea.KeyMsg)
	if !ok {
		return a, nil
	}
	switch strings.ToLower(key.String()) {
	case "s":
		target := a.configs.deleteTarget
		fullPath := filepath.Join(a.configs.dir, target)
		if err := DeleteConfigFile(fullPath); err != nil {
			a.configs.errMsg = "Erro ao deletar " + target + ": " + err.Error()
		} else {
			a.configs.infoMsg = "Configuração removida: " + target
			a.configs.errMsg = ""
			a.configs.reload()
			a.refreshHomeConfig()
		}
		a.configs.deleteTarget = ""
		a.configs.mode = configsModeList
		return a, nil
	case "n", "esc":
		a.configs.deleteTarget = ""
		a.configs.mode = configsModeList
		return a, nil
	}
	return a, nil
}

// --- Views ---

func (c ConfigsModel) View(width, height int) string {
	w := minInt(104, width-2)
	if w < 56 {
		w = 56
	}

	header := theme.HeaderBar.Width(w).Render(
		theme.TitleStyle.Render("◆ GERENCIAR CONFIGURAÇÕES") + "  " +
			theme.SubtitleStyle.Render(c.dir+"/"),
	)

	switch c.mode {
	case configsModeCreate, configsModeDuplicate, configsModeConfirmOverwrite:
		return c.viewNamePrompt(w, header)
	case configsModeConfirmDelete:
		return c.viewConfirmDelete(w, header)
	case configsModeForm, configsModeConfirmDiscard:
		return c.viewForm(w, header)
	case configsModeFieldInput:
		return c.viewFieldInput(w, header)
	case configsModeRangeInput:
		return c.viewRangeInput(w, header)
	case configsModeMulti:
		return c.viewMulti(w, header)
	case configsModeTable, configsModeTableEdit:
		return c.viewTable(w, header)
	default:
		return c.viewList(w, header)
	}
}

func (c ConfigsModel) viewList(w int, header string) string {
	var lines []string
	lines = append(lines, theme.TitleStyle.Render("Arquivos YAML em "+c.dir+"/"))
	lines = append(lines, "")

	if len(c.files) == 0 {
		lines = append(lines, theme.SubtitleStyle.Render("  Nenhum arquivo *.yaml ou *.yml encontrado."))
		lines = append(lines, theme.SubtitleStyle.Render("  Pressione 'n' para criar uma nova configuração."))
	} else {
		end := minInt(len(c.files), c.offset+10)
		for i := c.offset; i < end; i++ {
			name := c.files[i]
			if i == c.cursor {
				lines = append(lines, theme.SelectedRow.Render("▸ "+name))
			} else {
				lines = append(lines, "  "+theme.NormalRow.Render(name))
			}
		}
		if len(c.files) > 10 {
			lines = append(lines, "")
			lines = append(lines, theme.SubtitleStyle.Render(fmt.Sprintf("  %d/%d arquivos", c.cursor+1, len(c.files))))
		}
	}

	if c.errMsg != "" {
		lines = append(lines, "", theme.PillError.Render("ERRO")+" "+c.errMsg)
	} else if c.infoMsg != "" {
		lines = append(lines, "", theme.PillSuccess.Render("OK")+" "+c.infoMsg)
	}

	card := theme.ActiveCardStyle.Width(w).Render(strings.Join(lines, "\n"))

	hints := "  " + strings.Join([]string{
		theme.Hint("↑/↓", "navegar"),
		theme.Hint("Enter/e", "editar"),
		theme.Hint("n", "nova"),
		theme.Hint("c", "duplicar"),
		theme.Hint("d", "deletar"),
		theme.Hint("Esc", "voltar"),
	}, "   ")

	return lipgloss.JoinVertical(lipgloss.Left, "", header, "", card, "", hints)
}

func (c ConfigsModel) viewNamePrompt(w int, header string) string {
	title := "Nova Configuração"
	subtitle := "Informe o nome do arquivo (a extensão .yaml será adicionada se omitida):"
	if c.mode == configsModeDuplicate || c.pendingIsDuplicate {
		title = "Duplicar Configuração"
		subtitle = fmt.Sprintf("Duplicando %q — informe o nome do novo arquivo:", c.duplicateSource)
	}

	var lines []string
	lines = append(lines, theme.TitleStyle.Render(title))
	lines = append(lines, theme.SubtitleStyle.Render(subtitle))
	lines = append(lines, "")
	lines = append(lines, c.nameInput.View())

	if c.errMsg != "" {
		lines = append(lines, "", theme.PillError.Render("ERRO")+" "+c.errMsg)
	}

	if c.mode == configsModeConfirmOverwrite {
		lines = append(lines, "",
			theme.PillWarn.Render("CONFIRMAR")+" "+
				fmt.Sprintf("O arquivo %q já existe. Sobrescrever? (s/n)", c.pendingName),
		)
	}

	card := theme.ActiveCardStyle.Width(w).Render(strings.Join(lines, "\n"))

	var hints string
	if c.mode == configsModeConfirmOverwrite {
		hints = "  " + strings.Join([]string{
			theme.Hint("s", "sobrescrever"),
			theme.Hint("n/Esc", "cancelar"),
		}, "   ")
	} else {
		hints = "  " + strings.Join([]string{
			theme.Hint("Enter", "confirmar"),
			theme.Hint("Esc", "cancelar"),
		}, "   ")
	}

	return lipgloss.JoinVertical(lipgloss.Left, "", header, "", card, "", hints)
}

func (c ConfigsModel) viewForm(w int, header string) string {
	statusBadge := theme.PillSuccess.Render("salvo")
	if c.isModified() {
		statusBadge = theme.PillWarn.Render("modificado")
	}
	fileBar := "  " + theme.TitleStyle.Render(filepath.ToSlash(filepath.Join(c.dir, c.editingFile))) + "  " + statusBadge

	leftW := 28
	rightW := w - leftW - 3
	if rightW < 30 {
		rightW = 30
	}

	// Coluna esquerda: Seções
	var secLines []string
	secLines = append(secLines, theme.TitleStyle.Render("Seções"))
	secLines = append(secLines, "")
	for i, sec := range configSections {
		hasErr := c.sectionHasError(sec.ID)
		hasMod := c.doc != nil && c.doc.SectionHasChanges(sec.ID)

		marker := " "
		if hasErr {
			marker = lipgloss.NewStyle().Foreground(theme.Rose).Bold(true).Render("!")
		} else if hasMod {
			marker = lipgloss.NewStyle().Foreground(theme.Amber).Render("●")
		}

		if i == c.sectionIdx {
			prefix := "▸ "
			if c.focus == formFocusSections {
				secLines = append(secLines, theme.SelectedRow.Render(prefix+sec.Title)+" "+marker)
			} else {
				secLines = append(secLines, lipgloss.NewStyle().Bold(true).Foreground(theme.Violet).Render(prefix+sec.Title)+" "+marker)
			}
		} else {
			secLines = append(secLines, "  "+theme.SubtitleStyle.Render(sec.Title)+" "+marker)
		}
	}

	leftStyle := theme.CardStyle.Width(leftW)
	rightStyle := theme.CardStyle.Width(rightW)
	if c.focus == formFocusSections {
		leftStyle = theme.ActiveCardStyle.Width(leftW)
	} else {
		rightStyle = theme.ActiveCardStyle.Width(rightW)
	}

	// Coluna direita: Campos da seção
	sec := c.currentSection()
	fields := c.currentFields()
	var fieldLines []string
	fieldLines = append(fieldLines, theme.TitleStyle.Render(sec.Title))

	// Aviso de chaves avançadas preservadas
	if c.doc != nil {
		if sec.ID == "modelos" && c.doc.HasCustomGrade {
			fieldLines = append(fieldLines, theme.BadgeMuted.Render("ℹ modelos.grades customizado no YAML (preservado ao salvar)"))
		}
		if sec.ID == "avaliacao" && c.doc.HasCustomTasks {
			fieldLines = append(fieldLines, theme.BadgeMuted.Render("ℹ avaliacao.tarefas customizado no YAML (preservado ao salvar)"))
		}
	}
	fieldLines = append(fieldLines, "")

	vis := c.visibleFieldRows()
	start := c.fieldOffset
	if start < 0 {
		start = 0
	}
	end := minInt(len(fields), start+vis)

	for i := start; i < end; i++ {
		f := fields[i]
		isSelected := c.focus == formFocusFields && i == c.fieldIdx
		isDef := c.doc == nil || c.doc.IsDefault(f.Path)

		cursor := "  "
		if isSelected {
			cursor = theme.SelectedRow.Render("▸ ")
		}

		dot := lipgloss.NewStyle().Foreground(theme.TextDim).Render("○")
		if !isDef {
			dot = lipgloss.NewStyle().Foreground(theme.Amber).Render("●")
		}

		lblText := fmt.Sprintf("%-22s", truncateRunes(f.Label, 22))
		var lbl string
		if isSelected {
			lbl = theme.SelectedRow.Render(lblText)
		} else if !isDef {
			lbl = theme.NormalRow.Render(lblText)
		} else {
			lbl = theme.SubtitleStyle.Render(lblText)
		}

		valStr := c.renderFieldValue(f, isSelected, isDef)
		line := fmt.Sprintf("%s%s %s %s", cursor, dot, lbl, valStr)
		if f.Type == FieldRange {
			if warn := c.RangeWarning(f.Path); warn != "" {
				line += " " + lipgloss.NewStyle().Foreground(theme.Amber).Render("⚠ "+warn)
			}
		}
		fieldLines = append(fieldLines, line)

		if errText, hasErr := c.validationErrs[f.Path]; hasErr {
			fieldLines = append(fieldLines, "    "+lipgloss.NewStyle().Foreground(theme.Rose).Render("✗ "+errText))
		}
	}

	if len(fields) > vis {
		fieldLines = append(fieldLines, "")
		fieldLines = append(fieldLines, theme.SubtitleStyle.Render(fmt.Sprintf("  Campo %d/%d (↑/↓ rola)", c.fieldIdx+1, len(fields))))
	}

	columns := lipgloss.JoinHorizontal(
		lipgloss.Top,
		leftStyle.Render(strings.Join(secLines, "\n")),
		" ",
		rightStyle.Render(strings.Join(fieldLines, "\n")),
	)

	// Rodapé de ajuda do campo selecionado
	var footerLines []string
	if f, ok := c.currentField(); ok {
		footerLines = append(footerLines,
			theme.TitleStyle.Render(f.Label)+" "+theme.SubtitleStyle.Render("("+f.Path+")"),
			theme.NormalRow.Render(f.Help),
			theme.SubtitleStyle.Render(c.fieldMetaLine(f)),
		)
		if f.Type == FieldRange {
			if drLine := c.dataRangeHelpLine(); drLine != "" {
				footerLines = append(footerLines, drLine)
			}
			if warn := c.RangeWarning(f.Path); warn != "" {
				footerLines = append(footerLines, lipgloss.NewStyle().Foreground(theme.Amber).Render("⚠ "+warn))
			}
		}
	}
	if c.errMsg != "" {
		footerLines = append(footerLines, "", theme.PillError.Render("ERRO")+" "+c.errMsg)
	} else if c.infoMsg != "" {
		footerLines = append(footerLines, "", theme.PillSuccess.Render("OK")+" "+c.infoMsg)
	}
	if c.mode == configsModeConfirmDiscard {
		footerLines = append(footerLines, "",
			theme.PillWarn.Render("ALTERAÇÕES NÃO SALVAS")+" "+
				fmt.Sprintf("Descartar alterações em %q e voltar à lista? (s/n)", c.editingFile),
		)
	}
	footerCard := theme.CardStyle.Width(w).Render(strings.Join(footerLines, "\n"))

	// Barra de dicas contextual
	var hints string
	if c.mode == configsModeConfirmDiscard {
		hints = "  " + strings.Join([]string{
			theme.Hint("s", "descartar e sair"),
			theme.Hint("n/Esc", "continuar editando"),
		}, "   ")
	} else if c.focus == formFocusSections {
		hints = "  " + strings.Join([]string{
			theme.Hint("↑/↓", "seção"),
			theme.Hint("Tab/Enter", "ir aos campos"),
			theme.Hint("Ctrl+S", "salvar"),
			theme.Hint("Esc", "voltar"),
		}, "   ")
	} else {
		actionHint := theme.Hint("←/→", "alterar")
		if f, ok := c.currentField(); ok {
			switch f.Type {
			case FieldBool:
				actionHint = theme.Hint("Espaço/←/→", "alternar")
			case FieldChoice:
				actionHint = theme.Hint("←/→", "escolher")
			case FieldMulti:
				actionHint = theme.Hint("Enter", "marcar opções")
			case FieldInt, FieldFloat:
				actionHint = theme.Hint("←/→", "ajustar") + "   " + theme.Hint("Enter", "digitar")
			case FieldNumList, FieldText:
				actionHint = theme.Hint("Enter", "editar")
			case FieldRange:
				actionHint = theme.Hint("←/→", "escolher faixa") + "   " + theme.Hint("Enter", "personalizar")
			case FieldBases, FieldScenarios, FieldLabels:
				actionHint = theme.Hint("Enter", "editar lista")
			}
		}
		hints = "  " + strings.Join([]string{
			theme.Hint("Tab/Esc", "seções"),
			theme.Hint("↑/↓", "campo"),
			actionHint,
			theme.Hint("r", "padrão"),
			theme.Hint("Ctrl+S", "salvar"),
		}, "   ")
	}

	return lipgloss.JoinVertical(lipgloss.Left, "", header, "", fileBar, "", columns, "", footerCard, "", hints)
}

func (c ConfigsModel) sectionHasError(sectionID string) bool {
	for _, f := range configSchema {
		if f.Section == sectionID {
			if _, has := c.validationErrs[f.Path]; has {
				return true
			}
		}
	}
	return false
}

func (c ConfigsModel) fieldMetaLine(f ConfigField) string {
	var parts []string
	parts = append(parts, "Padrão: "+FormatFieldDefault(f))
	switch f.Type {
	case FieldChoice:
		parts = append(parts, "Opções: "+strings.Join(f.Options, " | "))
	case FieldMulti:
		parts = append(parts, "Opções: "+strings.Join(f.Options, ", "))
	case FieldInt:
		if f.HasMin && f.HasMax {
			parts = append(parts, fmt.Sprintf("Intervalo: %.0f–%.0f (passo %.0f)", f.Min, f.Max, f.Step))
		}
	case FieldFloat:
		if f.HasMin && f.HasMax {
			parts = append(parts, fmt.Sprintf("Intervalo: %s–%s (passo %s)", formatNumber(f.Min), formatNumber(f.Max), formatNumber(f.Step)))
		}
	case FieldRange:
		if len(f.RangePresets) > 0 {
			labels := make([]string, len(f.RangePresets))
			for i, p := range f.RangePresets {
				labels[i] = p.Label
			}
			parts = append(parts, "Predefinições: "+strings.Join(labels, " | "))
		}
	}
	return strings.Join(parts, "   •   ")
}

func (c ConfigsModel) renderFieldValue(f ConfigField, selected, isDef bool) string {
	if c.doc == nil {
		return ""
	}
	val := c.doc.Value(f.Path)
	accent := lipgloss.NewStyle().Bold(true).Foreground(theme.Cyan)
	if !selected && !isDef {
		accent = lipgloss.NewStyle().Bold(true).Foreground(theme.Amber)
	}
	muted := theme.SubtitleStyle

	switch f.Type {
	case FieldBool:
		b, _ := val.(bool)
		if b {
			return muted.Render("‹ ") + accent.Render("sim") + muted.Render(" │ não ›")
		}
		return muted.Render("‹ sim │ ") + accent.Render("não") + muted.Render(" ›")

	case FieldChoice:
		cur, _ := val.(string)
		parts := make([]string, len(f.Options))
		for i, opt := range f.Options {
			if opt == cur {
				parts[i] = accent.Render(opt)
			} else {
				parts[i] = muted.Render(opt)
			}
		}
		return muted.Render("‹ ") + strings.Join(parts, muted.Render(" │ ")) + muted.Render(" ›")

	case FieldMulti:
		xs, _ := val.([]string)
		if len(xs) == 0 {
			return muted.Render("(nenhum) [Enter]")
		}
		txt := "[" + strings.Join(xs, ", ") + "]"
		if isDef && !selected {
			return muted.Render(truncateRunes(txt, 36))
		}
		return accent.Render(truncateRunes(txt, 36))

	case FieldInt:
		v, _ := val.(int)
		txt := strconv.Itoa(v)
		if f.Unit != "" {
			txt += " " + f.Unit
		}
		if isDef && !selected {
			return muted.Render("‹ " + txt + " ›")
		}
		return muted.Render("‹ ") + accent.Render(txt) + muted.Render(" ›")

	case FieldFloat:
		v, _ := val.(float64)
		txt := formatNumber(v)
		if isDef && !selected {
			return muted.Render("‹ " + txt + " ›")
		}
		return muted.Render("‹ ") + accent.Render(txt) + muted.Render(" ›")

	case FieldNumList:
		xs, _ := val.([]float64)
		txt := "[" + FormatNumberList(xs, f.IntOnly) + "]"
		if isDef && !selected {
			return muted.Render(truncateRunes(txt, 36))
		}
		return accent.Render(truncateRunes(txt, 36))

	case FieldRange:
		rv, _ := val.(RangeVal)
		if len(f.RangePresets) == 0 {
			if !rv.Enabled {
				return muted.Render("faixa inteira (nenhuma)")
			}
			txt := fmt.Sprintf("[%s, %s]", formatNumber(rv.Start), formatNumber(rv.End))
			if f.Unit != "" {
				txt += " " + f.Unit
			}
			return accent.Render(txt)
		}

		activeIdx := c.activeRangePresetIdx(f, rv)
		strikeMuted := lipgloss.NewStyle().Foreground(theme.TextDim).Strikethrough(true)
		strikeAccent := accent.Strikethrough(true)

		// Mostra só a opção atual (a lista completa fica na ajuda do rodapé), para não quebrar a linha.
		_ = strikeMuted
		if activeIdx < 0 || activeIdx >= len(f.RangePresets) {
			activeIdx = 0
		}
		p := f.RangePresets[activeIdx]
		label := p.Label
		isOutOfData := false
		if p.IsCustom {
			if rv.Enabled {
				label = fmt.Sprintf("personalizada [%s–%s]", formatNumber(rv.Start), formatNumber(rv.End))
				isOutOfData = !rangeIntersectsData(rv, c.dataRange)
			}
		} else if p.Value.Enabled {
			isOutOfData = !rangeIntersectsData(p.Value, c.dataRange)
		}
		cur := accent.Render(label)
		if isOutOfData {
			cur = strikeAccent.Render(label)
		}
		return muted.Render("‹ ") + cur + muted.Render(" ›") + muted.Render(fmt.Sprintf("  %d/%d", activeIdx+1, len(f.RangePresets)))

	case FieldText:
		s, _ := val.(string)
		if s == "" {
			return muted.Render("(nenhum)")
		}
		if isDef && !selected {
			return muted.Render(truncateRunes(s, 36))
		}
		return accent.Render(truncateRunes(s, 36))

	case FieldBases:
		rows, _ := val.([]BaseRow)
		if len(rows) == 0 {
			return lipgloss.NewStyle().Foreground(theme.Rose).Render("0 bases [Enter para adicionar]")
		}
		var names []string
		for _, r := range rows {
			mark := lipgloss.NewStyle().Foreground(theme.Rose).Render("✗")
			if BasePathExists(c.dir, r.Pasta) {
				mark = lipgloss.NewStyle().Foreground(theme.Emerald).Render("✓")
			}
			names = append(names, r.Nome+" "+mark)
		}
		return fmt.Sprintf("%d: %s", len(rows), strings.Join(names, ", "))

	case FieldScenarios:
		rows, _ := val.([]ScenarioRow)
		if len(rows) == 0 {
			return muted.Render("0 cenários [Enter]")
		}
		names := make([]string, len(rows))
		for i, r := range rows {
			names[i] = r.Nome
		}
		txt := fmt.Sprintf("%d (%s)", len(rows), strings.Join(names, ", "))
		if isDef && !selected {
			return muted.Render(truncateRunes(txt, 36))
		}
		return accent.Render(truncateRunes(txt, 36))

	case FieldLabels:
		rows, _ := val.([]LabelRow)
		if len(rows) == 0 {
			return muted.Render("0 rótulos [Enter]")
		}
		return accent.Render(fmt.Sprintf("%d mapeamento(s) [Enter]", len(rows)))
	}

	return ""
}

func (c ConfigsModel) viewFieldInput(w int, header string) string {
	f, _ := c.currentField()
	var lines []string
	lines = append(lines, theme.TitleStyle.Render("Editar: "+f.Label))
	lines = append(lines, theme.SubtitleStyle.Render(f.Help))
	if f.Type == FieldNumList {
		lines = append(lines, theme.SubtitleStyle.Render(`Aceita "0,05; 0,10" ou "0.05, 0.10".`))
	}
	lines = append(lines, "")
	lines = append(lines, c.fieldInput.View())
	if c.inputErr != "" {
		lines = append(lines, "", theme.PillError.Render("INVÁLIDO")+" "+c.inputErr)
	}
	card := theme.ActiveCardStyle.Width(w).Render(strings.Join(lines, "\n"))
	hints := "  " + strings.Join([]string{
		theme.Hint("Enter", "aplicar"),
		theme.Hint("Esc", "cancelar"),
	}, "   ")
	return lipgloss.JoinVertical(lipgloss.Left, "", header, "", card, "", hints)
}

func (c ConfigsModel) viewRangeInput(w int, header string) string {
	f, _ := c.currentField()
	lbl1 := "Início (" + f.Unit + "):"
	lbl2 := "Fim (" + f.Unit + "):"
	if c.rangeFocus == 0 {
		lbl1 = theme.SelectedRow.Render("▸ " + lbl1)
		lbl2 = "  " + theme.SubtitleStyle.Render(lbl2)
	} else {
		lbl1 = "  " + theme.SubtitleStyle.Render(lbl1)
		lbl2 = theme.SelectedRow.Render("▸ " + lbl2)
	}

	var lines []string
	lines = append(lines, theme.TitleStyle.Render("Editar Faixa: "+f.Label))
	lines = append(lines, theme.SubtitleStyle.Render(f.Help))
	if drLine := c.dataRangeHelpLine(); drLine != "" {
		lines = append(lines, drLine)
	}
	lines = append(lines, "")
	lines = append(lines, lbl1, "  "+c.rangeStartIn.View())
	lines = append(lines, "")
	lines = append(lines, lbl2, "  "+c.rangeEndIn.View())
	if c.inputErr != "" {
		lines = append(lines, "", theme.PillError.Render("INVÁLIDO")+" "+c.inputErr)
	}
	card := theme.ActiveCardStyle.Width(w).Render(strings.Join(lines, "\n"))
	hints := "  " + strings.Join([]string{
		theme.Hint("Tab", "trocar campo"),
		theme.Hint("Enter", "aplicar"),
		theme.Hint("Ctrl+X", "desativar faixa"),
		theme.Hint("Esc", "cancelar"),
	}, "   ")
	return lipgloss.JoinVertical(lipgloss.Left, "", header, "", card, "", hints)
}

func (c ConfigsModel) viewMulti(w int, header string) string {
	f, _ := c.currentField()
	var lines []string
	lines = append(lines, theme.TitleStyle.Render("Selecionar: "+f.Label))
	lines = append(lines, theme.SubtitleStyle.Render(f.Help))
	lines = append(lines, "")
	for i, opt := range f.Options {
		box := "[ ]"
		if c.multiSelected[opt] {
			box = "[x]"
		}
		row := fmt.Sprintf("%s %s", box, opt)
		if i == c.multiCursor {
			lines = append(lines, theme.SelectedRow.Render("▸ "+row))
		} else {
			lines = append(lines, "  "+theme.NormalRow.Render(row))
		}
	}
	card := theme.ActiveCardStyle.Width(w).Render(strings.Join(lines, "\n"))
	hints := "  " + strings.Join([]string{
		theme.Hint("↑/↓", "navegar"),
		theme.Hint("Espaço", "marcar/desmarcar"),
		theme.Hint("Enter", "confirmar"),
		theme.Hint("Esc", "cancelar"),
	}, "   ")
	return lipgloss.JoinVertical(lipgloss.Left, "", header, "", card, "", hints)
}

func (c ConfigsModel) viewTable(w int, header string) string {
	f, _ := c.currentField()
	var lines []string
	lines = append(lines, theme.TitleStyle.Render(f.Label))
	lines = append(lines, theme.SubtitleStyle.Render(f.Help))
	lines = append(lines, "")

	switch f.Type {
	case FieldBases:
		rows, _ := c.doc.Value(f.Path).([]BaseRow)
		if len(rows) == 0 {
			lines = append(lines, theme.SubtitleStyle.Render("  Nenhuma base cadastrada. Pressione 'a' para adicionar."))
		} else {
			end := minInt(len(rows), c.tableOffset+8)
			for i := c.tableOffset; i < end; i++ {
				r := rows[i]
				exists := BasePathExists(c.dir, r.Pasta)
				badge := lipgloss.NewStyle().Foreground(theme.Rose).Render("✗ pasta não encontrada")
				if exists {
					badge = lipgloss.NewStyle().Foreground(theme.Emerald).Render("✓ ok")
				}
				txt := fmt.Sprintf("%-18s  %s  %s", r.Nome, r.Pasta, badge)
				if i == c.tableCursor && c.mode == configsModeTable {
					lines = append(lines, theme.SelectedRow.Render("▸ "+txt))
				} else {
					lines = append(lines, "  "+theme.NormalRow.Render(txt))
				}
			}
		}

	case FieldScenarios:
		rows, _ := c.doc.Value(f.Path).([]ScenarioRow)
		if len(rows) == 0 {
			lines = append(lines, theme.SubtitleStyle.Render("  Nenhum cenário cadastrado. Pressione 'a' para adicionar."))
		} else {
			end := minInt(len(rows), c.tableOffset+8)
			for i := c.tableOffset; i < end; i++ {
				r := rows[i]
				excl := "todos os grupos"
				if len(r.ExcluirGrupos) > 0 {
					excl = "excluir: " + strings.Join(r.ExcluirGrupos, ", ")
				}
				txt := fmt.Sprintf("%-20s  %s", r.Nome, excl)
				if i == c.tableCursor && c.mode == configsModeTable {
					lines = append(lines, theme.SelectedRow.Render("▸ "+txt))
				} else {
					lines = append(lines, "  "+theme.NormalRow.Render(txt))
				}
			}
		}

	case FieldLabels:
		rows, _ := c.doc.Value(f.Path).([]LabelRow)
		if len(rows) == 0 {
			lines = append(lines, theme.SubtitleStyle.Render("  Nenhum rótulo cadastrado. Pressione 'a' para adicionar."))
		} else {
			end := minInt(len(rows), c.tableOffset+8)
			for i := c.tableOffset; i < end; i++ {
				r := rows[i]
				txt := fmt.Sprintf("%-24s → %s", r.Subpasta, r.Rotulo)
				if i == c.tableCursor && c.mode == configsModeTable {
					lines = append(lines, theme.SelectedRow.Render("▸ "+txt))
				} else {
					lines = append(lines, "  "+theme.NormalRow.Render(txt))
				}
			}
		}
	}

	if c.mode == configsModeTableEdit {
		l1, l2 := "Campo 1:", "Campo 2:"
		switch f.Type {
		case FieldBases:
			l1 = "Nome da base:"
			l2 = "Pasta (relativa a " + c.dir + "/ ou absoluta):"
		case FieldScenarios:
			l1 = "Nome do cenário:"
			l2 = "Excluir grupos (separados por vírgula, opcional):"
		case FieldLabels:
			l1 = "Nome da subpasta:"
			l2 = "Rótulo curto:"
		}
		if c.tableFocus == 0 {
			l1 = theme.SelectedRow.Render("▸ " + l1)
			l2 = "  " + theme.SubtitleStyle.Render(l2)
		} else {
			l1 = "  " + theme.SubtitleStyle.Render(l1)
			l2 = theme.SelectedRow.Render("▸ " + l2)
		}

		lines = append(lines, "", l1, "  "+c.tableIn1.View(), "", l2, "  "+c.tableIn2.View())
		if f.Type == FieldBases && strings.TrimSpace(c.tableIn2.Value()) != "" {
			if BasePathExists(c.dir, c.tableIn2.Value()) {
				lines = append(lines, "  "+lipgloss.NewStyle().Foreground(theme.Emerald).Render("✓ pasta encontrada"))
			} else {
				lines = append(lines, "  "+lipgloss.NewStyle().Foreground(theme.Rose).Render("✗ pasta não encontrada (relativa a "+c.dir+"/)"))
			}
		}
		if c.inputErr != "" {
			lines = append(lines, "", theme.PillError.Render("INVÁLIDO")+" "+c.inputErr)
		}
	}

	card := theme.ActiveCardStyle.Width(w).Render(strings.Join(lines, "\n"))

	var hints string
	if c.mode == configsModeTableEdit {
		hints = "  " + strings.Join([]string{
			theme.Hint("Tab", "próximo campo"),
			theme.Hint("Enter", "salvar linha"),
			theme.Hint("Esc", "cancelar"),
		}, "   ")
	} else {
		hints = "  " + strings.Join([]string{
			theme.Hint("↑/↓", "navegar"),
			theme.Hint("a", "adicionar"),
			theme.Hint("Enter", "editar"),
			theme.Hint("x", "remover"),
			theme.Hint("Esc", "voltar ao formulário"),
		}, "   ")
	}

	return lipgloss.JoinVertical(lipgloss.Left, "", header, "", card, "", hints)
}

func (c ConfigsModel) viewConfirmDelete(w int, header string) string {
	msg := fmt.Sprintf("Tem certeza que deseja excluir permanentemente %q?", filepath.ToSlash(filepath.Join(c.dir, c.deleteTarget)))
	card := theme.ActiveCardStyle.Width(w).Render(
		theme.PillError.Render("CONFIRMAR EXCLUSÃO") + "\n\n" +
			theme.NormalRow.Render(msg) + "\n\n" +
			theme.SubtitleStyle.Render("Esta ação não pode ser desfeita."),
	)

	hints := "  " + strings.Join([]string{
		theme.Hint("s", "excluir"),
		theme.Hint("n/Esc", "cancelar"),
	}, "   ")

	return lipgloss.JoinVertical(lipgloss.Left, "", header, "", card, "", hints)
}

func truncateRunes(s string, max int) string {
	runes := []rune(s)
	if len(runes) <= max {
		return s
	}
	if max <= 1 {
		return string(runes[:max])
	}
	return string(runes[:max-1]) + "…"
}
