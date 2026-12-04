package tui

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	tea "github.com/charmbracelet/bubbletea"
	"gopkg.in/yaml.v3"
)

const fenilmercurioYAML = `# Bases de eritrócitos expostos ao acetato de fenilmercúrio (dados de Lima, 2026).
# Só o que foge do padrão precisa ser escrito aqui; o resto é deduzido das pastas.
saida: saidas

dados:
  rotulos:                      # nome da subpasta -> rótulo curto
    Fenilmercurio1: FM1
    Fenilmercurio2: FM2
    Fenilmercúrio1: FM1
    Fenilmercúrio2: FM2
  grupo:
    regex: '(dia\d+)'           # doador = dia de aquisição, no fim do nome do arquivo

cenarios:
  - nome: completo
  - nome: sem_dia01             # análise de sensibilidade sem o doador 1
    excluir_grupos: [dia01]

explicabilidade:
  ativo: true
  modelos: [PCA-LDA, PLS-DA, SVM-RBF, RamanNet]   # os que existirem no catálogo/redes
  largura_janela_cm1: 24        # convertida em nº ímpar de canais pelo passo médio da grade (7 canais na A2)
  substituicao: [media, interp]
  n_regioes: 6
  separacao_regioes_cm1: 15
  sorteios_fidelidade: 200
  bandas_interesse: [1375, 1553, 1585, 1640]   # Tabela tab:regioes do TCC

retreino:                       # ROAR/KAR (Hooker et al., 2019); só tarefas binárias
  ativo: true
  modelos: [LDA, PCA-LDA, PLS-DA]
  fracoes: [0.05, 0.10, 0.20, 0.30]
  sorteios: 20
  kar: true
  # A faixa 1530–1660 cm^-1 veio da explicabilidade desta mesma base: testa necessidade, não confirma a região em doadores novos.
  faixa_cm1: [1530, 1660]

bases:
  - nome: brutos                # 475 espectros brutos, 6 doadores
    pasta: ../../dados_espectros/bruto_rotulado_pelo_jonas
`

func TestValidateConfigName(t *testing.T) {
	validCases := []struct {
		in   string
		want string
	}{
		{"experimento", "experimento.yaml"},
		{"  meu_exp-01  ", "meu_exp-01.yaml"},
		{"fenilmercurio.yaml", "fenilmercurio.yaml"},
		{"teste.yml", "teste.yml"},
		{"teste.YML", "teste.YML"},
		{"base.v2.yaml", "base.v2.yaml"},
	}

	for _, tc := range validCases {
		got, err := ValidateConfigName(tc.in)
		if err != nil {
			t.Errorf("ValidateConfigName(%q) retornou erro inesperado: %v", tc.in, err)
			continue
		}
		if got != tc.want {
			t.Errorf("ValidateConfigName(%q) = %q, esperado %q", tc.in, got, tc.want)
		}
	}

	invalidCases := []string{
		"",
		"   ",
		"../fora.yaml",
		"sub/arquivo.yaml",
		`sub\arquivo.yaml`,
		".oculto.yaml",
		".yaml",
		"..",
		"nome com espaco",
		"invalido@nome",
	}

	for _, in := range invalidCases {
		if got, err := ValidateConfigName(in); err == nil {
			t.Errorf("ValidateConfigName(%q) = %q, esperado erro", in, got)
		}
	}
}

func TestListConfigFiles(t *testing.T) {
	nonExistent := filepath.Join(t.TempDir(), "nao_existe")
	files, err := ListConfigFiles(nonExistent)
	if err != nil {
		t.Fatalf("ListConfigFiles em diretório inexistente retornou erro: %v", err)
	}
	if len(files) != 0 {
		t.Fatalf("esperado vazio, obtido %v", files)
	}

	dir := t.TempDir()
	for _, name := range []string{"z_base.yaml", "a_base.yml", "m_base.YAML", "notas.txt", "README.md"} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte("saida: saidas\n"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.Mkdir(filepath.Join(dir, "pasta.yaml"), 0o755); err != nil {
		t.Fatal(err)
	}

	files, err = ListConfigFiles(dir)
	if err != nil {
		t.Fatalf("ListConfigFiles falhou: %v", err)
	}
	want := []string{"a_base.yml", "m_base.YAML", "z_base.yaml"}
	if len(files) != len(want) {
		t.Fatalf("ListConfigFiles = %v, esperado %v", files, want)
	}
	for i := range want {
		if files[i] != want[i] {
			t.Errorf("files[%d] = %q, esperado %q", i, files[i], want[i])
		}
	}
}

func TestSaveReadDeleteConfigAtomic(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "cfgs")
	target := filepath.Join(dir, "experimento.yaml")

	content1 := "saida: saidas\nbases:\n  - nome: b1\n    pasta: ./dados\n"
	if err := SaveConfigAtomic(target, content1); err != nil {
		t.Fatalf("SaveConfigAtomic (criar) falhou: %v", err)
	}

	got, err := ReadConfigFile(target)
	if err != nil {
		t.Fatalf("ReadConfigFile falhou: %v", err)
	}
	if got != content1 {
		t.Errorf("conteúdo lido = %q, esperado %q", got, content1)
	}

	content2 := "saida: outras_saidas\nbases:\n  - nome: b2\n    pasta: ./dados2\n"
	if err := SaveConfigAtomic(target, content2); err != nil {
		t.Fatalf("SaveConfigAtomic (sobrescrever) falhou: %v", err)
	}

	got, err = ReadConfigFile(target)
	if err != nil {
		t.Fatalf("ReadConfigFile após sobrescrita falhou: %v", err)
	}
	if got != content2 {
		t.Errorf("conteúdo sobrescrito = %q, esperado %q", got, content2)
	}

	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	if len(entries) != 1 || entries[0].Name() != "experimento.yaml" {
		t.Errorf("arquivos inesperados no diretório após escrita atômica: %v", entries)
	}

	if err := DeleteConfigFile(target); err != nil {
		t.Fatalf("DeleteConfigFile falhou: %v", err)
	}
	if _, err := os.Stat(target); !os.IsNotExist(err) {
		t.Errorf("arquivo ainda existe após DeleteConfigFile")
	}
}

func TestLoadFenilmercurioYAML(t *testing.T) {
	doc, err := LoadConfigDoc(fenilmercurioYAML)
	if err != nil {
		t.Fatalf("LoadConfigDoc(fenilmercurio) falhou: %v", err)
	}

	if got, _ := doc.Value("explicabilidade.n_regioes").(int); got != 6 {
		t.Errorf("explicabilidade.n_regioes = %d, esperado 6", got)
	}
	if got, _ := doc.Value("retreino.ativo").(bool); !got {
		t.Errorf("retreino.ativo = %v, esperado true", got)
	}
	faixa, _ := doc.Value("retreino.faixa_cm1").(RangeVal)
	if !faixa.Enabled || faixa.Start != 1530 || faixa.End != 1660 {
		t.Errorf("retreino.faixa_cm1 = %+v, esperado [1530, 1660]", faixa)
	}
	bases, _ := doc.Value("bases").([]BaseRow)
	if len(bases) != 1 || bases[0].Nome != "brutos" || bases[0].Pasta != "../../dados_espectros/bruto_rotulado_pelo_jonas" {
		t.Errorf("bases = %+v, inesperado", bases)
	}
	rotulos, _ := doc.Value("dados.rotulos").([]LabelRow)
	if len(rotulos) != 4 {
		t.Errorf("dados.rotulos len = %d, esperado 4", len(rotulos))
	}
	cenarios, _ := doc.Value("cenarios").([]ScenarioRow)
	if len(cenarios) != 2 || cenarios[1].Nome != "sem_dia01" || len(cenarios[1].ExcluirGrupos) != 1 || cenarios[1].ExcluirGrupos[0] != "dia01" {
		t.Errorf("cenarios = %+v, inesperado", cenarios)
	}

	// Padrões não presentes no arquivo devem vir preenchidos de PADRAO
	if got, _ := doc.Value("preprocessamento.normalizacao").(string); got != "area" {
		t.Errorf("preprocessamento.normalizacao = %q, esperado area", got)
	}
	if got, _ := doc.Value("avaliacao.k_interno").(int); got != 3 {
		t.Errorf("avaliacao.k_interno = %d, esperado 3", got)
	}
	if errs := doc.Validate(); len(errs) != 0 {
		t.Errorf("fenilmercurio.yaml deveria validar sem erros, obtido: %v", errs)
	}
}

func TestModifySavePreservesComments(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "fenilmercurio.yaml")
	if err := SaveConfigAtomic(path, fenilmercurioYAML); err != nil {
		t.Fatal(err)
	}

	doc, err := LoadConfigDoc(fenilmercurioYAML)
	if err != nil {
		t.Fatal(err)
	}

	// Altera um booleano (retreino.kar: true -> false) e uma escolha (preprocessamento.normalizacao: area -> snv)
	doc.SetValue("retreino.kar", false)
	doc.SetValue("preprocessamento.normalizacao", "snv")

	serialized, err := doc.MarshalYAML()
	if err != nil {
		t.Fatalf("MarshalYAML falhou: %v", err)
	}
	if err := SaveConfigAtomic(path, serialized); err != nil {
		t.Fatal(err)
	}

	onDisk, err := ReadConfigFile(path)
	if err != nil {
		t.Fatal(err)
	}

	// Comentários do arquivo original devem ser preservados
	for _, comment := range []string{
		"Bases de eritrócitos expostos ao acetato de fenilmercúrio",
		"doador = dia de aquisição",
		"Tabela tab:regioes do TCC",
		"ROAR/KAR (Hooker et al., 2019)",
		"A faixa 1530–1660 cm^-1 veio da explicabilidade",
	} {
		if !strings.Contains(onDisk, comment) {
			t.Errorf("comentário perdido após salvar: %q\nYAML salvo:\n%s", comment, onDisk)
		}
	}

	// Reler e verificar os novos valores
	reloaded, err := LoadConfigDoc(onDisk)
	if err != nil {
		t.Fatalf("LoadConfigDoc após salvar falhou: %v", err)
	}
	if got, _ := reloaded.Value("retreino.kar").(bool); got != false {
		t.Errorf("retreino.kar após reler = %v, esperado false", got)
	}
	if got, _ := reloaded.Value("preprocessamento.normalizacao").(string); got != "snv" {
		t.Errorf("preprocessamento.normalizacao após reler = %q, esperado snv", got)
	}
}

func TestResetFieldToDefaultRemovesKey(t *testing.T) {
	initial := `preprocessamento:
  normalizacao: snv
bases:
  - nome: b1
    pasta: ./dados
`
	doc, err := LoadConfigDoc(initial)
	if err != nil {
		t.Fatal(err)
	}
	if got, _ := doc.Value("preprocessamento.normalizacao").(string); got != "snv" {
		t.Fatalf("esperado snv, obtido %q", got)
	}

	// Devolve ao padrão ("area") -> remove a chave e o mapa pai `preprocessamento` que ficou vazio
	doc.ResetField("preprocessamento.normalizacao")
	out, err := doc.MarshalYAML()
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(out, "normalizacao") {
		t.Errorf("chave normalizacao deveria ter sido removida:\n%s", out)
	}
	if strings.Contains(out, "preprocessamento") {
		t.Errorf("mapa pai preprocessamento vazio deveria ter sido removido:\n%s", out)
	}
	if !strings.Contains(out, "bases:") {
		t.Errorf("chave bases deveria permanecer:\n%s", out)
	}
}

func TestCustomGradesPreserved(t *testing.T) {
	raw := `modelos:
  usar_redes_profundas: false
  grades:
    PCA-LDA:
      pca__n_components: [5, 10, 15]
    SVM-RBF:
      clf__C: [1, 10]
bases:
  - nome: b1
    pasta: ./dados
`
	doc, err := LoadConfigDoc(raw)
	if err != nil {
		t.Fatal(err)
	}
	if !doc.HasCustomGrade {
		t.Fatal("HasCustomGrade deveria ser true")
	}

	// Altera outro campo e salva
	doc.SetValue("semente", 42)
	out, err := doc.MarshalYAML()
	if err != nil {
		t.Fatal(err)
	}

	var parsed map[string]any
	if err := yaml.Unmarshal([]byte(out), &parsed); err != nil {
		t.Fatalf("YAML salvo inválido: %v", err)
	}
	modelos, ok := parsed["modelos"].(map[string]any)
	if !ok {
		t.Fatalf("bloco modelos ausente:\n%s", out)
	}
	grades, ok := modelos["grades"].(map[string]any)
	if !ok {
		t.Fatalf("modelos.grades deveria ter sido preservado:\n%s", out)
	}
	if _, ok := grades["PCA-LDA"]; !ok {
		t.Errorf("modelos.grades.PCA-LDA ausente:\n%s", out)
	}
	if _, ok := grades["SVM-RBF"]; !ok {
		t.Errorf("modelos.grades.SVM-RBF ausente:\n%s", out)
	}
}

func TestCrossFieldValidation(t *testing.T) {
	// Sem bases
	doc := NewDefaultConfigDoc()
	errs := doc.Validate()
	if _, ok := errs["bases"]; !ok {
		t.Errorf("esperado erro em bases quando vazio, obtido: %v", errs)
	}

	// Adiciona uma base válida
	doc.SetValue("bases", []BaseRow{{Nome: "b1", Pasta: "./dados"}})
	if errs = doc.Validate(); len(errs) != 0 {
		t.Errorf("esperado válido com 1 base, obtido: %v", errs)
	}

	// Janela par
	doc.SetValue("preprocessamento.suavizacao.janela", 6)
	errs = doc.Validate()
	if _, ok := errs["preprocessamento.suavizacao.janela"]; !ok {
		t.Errorf("esperado erro para janela par, obtido: %v", errs)
	}

	// Janela <= grau
	doc.SetValue("preprocessamento.suavizacao.janela", 3)
	doc.SetValue("preprocessamento.suavizacao.grau", 3)
	errs = doc.Validate()
	if _, ok := errs["preprocessamento.suavizacao.janela"]; !ok {
		t.Errorf("esperado erro para janela <= grau, obtido: %v", errs)
	}
	doc.ResetField("preprocessamento.suavizacao.janela")
	doc.ResetField("preprocessamento.suavizacao.grau")

	// k_interno = 1 e k_externo = 1
	doc.SetValue("avaliacao.k_interno", 1)
	doc.SetValue("avaliacao.k_externo", 1)
	errs = doc.Validate()
	if _, ok := errs["avaliacao.k_interno"]; !ok {
		t.Errorf("esperado erro para k_interno=1, obtido: %v", errs)
	}
	if _, ok := errs["avaliacao.k_externo"]; !ok {
		t.Errorf("esperado erro para k_externo=1, obtido: %v", errs)
	}
	doc.ResetField("avaliacao.k_interno")
	doc.ResetField("avaliacao.k_externo")

	// Regex inválida
	doc.SetValue("dados.grupo.regex", "(nao_fechado")
	errs = doc.Validate()
	if _, ok := errs["dados.grupo.regex"]; !ok {
		t.Errorf("esperado erro para regex inválida, obtido: %v", errs)
	}
	doc.ResetField("dados.grupo.regex")

	// Frações fora de (0, 1)
	doc.SetValue("retreino.fracoes", []float64{0.1, 1.0})
	errs = doc.Validate()
	if _, ok := errs["retreino.fracoes"]; !ok {
		t.Errorf("esperado erro para fração >= 1, obtido: %v", errs)
	}
	doc.ResetField("retreino.fracoes")

	// Nomes duplicados de bases e cenários
	doc.SetValue("bases", []BaseRow{{Nome: "b1", Pasta: "./a"}, {Nome: "b1", Pasta: "./b"}})
	doc.SetValue("cenarios", []ScenarioRow{{Nome: "c1"}, {Nome: "c1"}})
	errs = doc.Validate()
	if _, ok := errs["bases"]; !ok {
		t.Errorf("esperado erro para nomes de bases duplicados, obtido: %v", errs)
	}
	if _, ok := errs["cenarios"]; !ok {
		t.Errorf("esperado erro para nomes de cenários duplicados, obtido: %v", errs)
	}
}

func TestParseNumberList(t *testing.T) {
	got, err := ParseNumberList("0,05; 0,10; 0,20", false)
	if err != nil || len(got) != 3 || got[0] != 0.05 || got[2] != 0.20 {
		t.Fatalf("ParseNumberList formato PT-BR falhou: got=%v err=%v", got, err)
	}
	got, err = ParseNumberList("0.05, 0.10, 0.30", false)
	if err != nil || len(got) != 3 || got[1] != 0.10 {
		t.Fatalf("ParseNumberList formato ponto falhou: got=%v err=%v", got, err)
	}
	if _, err := ParseNumberList("1.5, 2", true); err == nil {
		t.Error("ParseNumberList com intOnly=true deveria rejeitar 1.5")
	}
}

func TestConfigsFormKeyInteractions(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "fenil.yaml")
	if err := SaveConfigAtomic(path, fenilmercurioYAML); err != nil {
		t.Fatal(err)
	}

	app := NewApp(nil)
	app.configs = NewConfigsModel(dir)
	app.screen = ScreenConfigs

	// Na lista, '/' abre a paleta global
	if app.configs.TextInputActive() {
		t.Fatal("TextInputActive deveria ser false no modo lista")
	}
	model, _ := app.Update(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune{'/'}})
	app = model.(App)
	if !app.paletteOpen {
		t.Fatal("'/' na lista deveria abrir a paleta de comandos")
	}
	model, _ = app.Update(tea.KeyMsg{Type: tea.KeyEsc})
	app = model.(App)

	// Enter abre o formulário
	model, _ = app.Update(tea.KeyMsg{Type: tea.KeyEnter})
	app = model.(App)
	if app.configs.mode != configsModeForm {
		t.Fatalf("esperado configsModeForm, obtido %v", app.configs.mode)
	}

	// Navegar para seção Pré-processamento e campo normalizacao (escolha única)
	app.configs.sectionIdx = sectionIndexByID("preprocessamento")
	app.configs.focus = formFocusFields
	preFields := SchemaBySection("preprocessamento")
	normIdx, cosIdx := -1, -1
	for i, f := range preFields {
		if f.Path == "preprocessamento.normalizacao" {
			normIdx = i
		}
		if f.Path == "preprocessamento.raios_cosmicos.ativo" {
			cosIdx = i
		}
	}
	if normIdx < 0 || cosIdx < 0 {
		t.Fatal("campos esperados não encontrados em preprocessamento")
	}

	// '→' numa escolha muda "area" -> "l2" e '←' volta para "area"
	app.configs.fieldIdx = normIdx
	model, _ = app.Update(tea.KeyMsg{Type: tea.KeyRight})
	app = model.(App)
	if got, _ := app.configs.doc.Value("preprocessamento.normalizacao").(string); got != "l2" {
		t.Fatalf("após → em normalizacao: obtido %q, esperado l2", got)
	}
	model, _ = app.Update(tea.KeyMsg{Type: tea.KeyLeft})
	app = model.(App)
	if got, _ := app.configs.doc.Value("preprocessamento.normalizacao").(string); got != "area" {
		t.Fatalf("após ← em normalizacao: obtido %q, esperado area", got)
	}

	// Espaço num booleano alterna true -> false
	app.configs.fieldIdx = cosIdx
	model, _ = app.Update(tea.KeyMsg{Type: tea.KeySpace})
	app = model.(App)
	if got, _ := app.configs.doc.Value("preprocessamento.raios_cosmicos.ativo").(bool); got != false {
		t.Fatalf("após Espaço em raios_cosmicos.ativo: obtido %v, esperado false", got)
	}

	// Ctrl+S com erro de validação (ex.: janela par) NÃO grava no disco
	app.configs.doc.SetValue("preprocessamento.suavizacao.janela", 6)
	model, _ = app.Update(tea.KeyMsg{Type: tea.KeyCtrlS})
	app = model.(App)
	if app.configs.errMsg == "" {
		t.Fatal("Ctrl+S com janela par deveria reportar erro")
	}
	onDisk, err := ReadConfigFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if onDisk != fenilmercurioYAML {
		t.Fatal("arquivo no disco foi modificado apesar do erro de validação")
	}

	// Esc nos campos volta à coluna de seções
	if app.configs.focus == formFocusFields {
		model, _ = app.Update(tea.KeyMsg{Type: tea.KeyEsc})
		app = model.(App)
		if app.configs.focus != formFocusSections || app.configs.mode != configsModeForm {
			t.Fatalf("Esc nos campos deveria voltar às seções, obtido foco %v modo %v", app.configs.focus, app.configs.mode)
		}
	}

	// Esc nas seções com alteração não salva pede confirmação
	model, _ = app.Update(tea.KeyMsg{Type: tea.KeyEsc})
	app = model.(App)
	if app.configs.mode != configsModeConfirmDiscard {
		t.Fatalf("Esc com alterações deveria abrir configsModeConfirmDiscard, obtido %v", app.configs.mode)
	}

	// 'n' continua editando
	model, _ = app.Update(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune{'n'}})
	app = model.(App)
	if app.configs.mode != configsModeForm {
		t.Fatalf("esperado retorno a configsModeForm após 'n', obtido %v", app.configs.mode)
	}

	// Corrigir janela, salvar com Ctrl+S e confirmar escrita no disco
	app.configs.doc.ResetField("preprocessamento.suavizacao.janela")
	model, _ = app.Update(tea.KeyMsg{Type: tea.KeyCtrlS})
	app = model.(App)
	if app.configs.errMsg != "" {
		t.Fatalf("erro inesperado ao salvar: %s", app.configs.errMsg)
	}
	if app.configs.isModified() {
		t.Fatal("isModified deveria ser false logo após Ctrl+S bem-sucedido")
	}
	if !strings.Contains(app.configs.infoMsg, "Salvo em") {
		t.Errorf("infoMsg esperado com 'Salvo em', obtido %q", app.configs.infoMsg)
	}
	if !app.home.hasConfig || !strings.HasSuffix(app.home.configPath, "fenil.yaml") {
		t.Errorf("pílula da Home não foi atualizada: hasConfig=%v path=%q", app.home.hasConfig, app.home.configPath)
	}

	// Esc sem alterações volta direto para a lista
	model, _ = app.Update(tea.KeyMsg{Type: tea.KeyEsc})
	app = model.(App)
	if app.configs.mode != configsModeList {
		t.Fatalf("Esc sem alterações deveria voltar para configsModeList, obtido %v", app.configs.mode)
	}

	// Nova configuração ('n') abre direto na seção Bases
	model, _ = app.Update(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune{'n'}})
	app = model.(App)
	app.configs.nameInput.SetValue("novo_exp")
	model, _ = app.Update(tea.KeyMsg{Type: tea.KeyEnter})
	app = model.(App)
	if app.configs.mode != configsModeForm || app.configs.currentSection().ID != "bases" {
		t.Fatalf("nova config deveria abrir formulário na seção bases, obtido mode=%v sec=%s", app.configs.mode, app.configs.currentSection().ID)
	}
}

func TestAppWindowResizeDoesNotPanic(t *testing.T) {
	app := NewApp(nil)
	if _, cmd := app.Update(tea.WindowSizeMsg{Width: 120, Height: 40}); cmd != nil {
		_ = cmd
	}
	var zero ConfigsModel
	zero.SetSize(120, 40)
}

func TestRangePresetsNavigation(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "fenil.yaml")
	if err := SaveConfigAtomic(path, fenilmercurioYAML); err != nil {
		t.Fatal(err)
	}

	app := NewApp(nil)
	app.configs = NewConfigsModel(dir)
	app.screen = ScreenConfigs

	// Abre formulário
	model, _ := app.Update(tea.KeyMsg{Type: tea.KeyEnter})
	app = model.(App)

	// Posiciona em preprocessamento.recorte
	app.configs.sectionIdx = sectionIndexByID("preprocessamento")
	app.configs.focus = formFocusFields
	preFields := SchemaBySection("preprocessamento")
	recIdx := -1
	var recField ConfigField
	for i, f := range preFields {
		if f.Path == "preprocessamento.recorte" {
			recIdx = i
			recField = f
			break
		}
	}
	if recIdx < 0 {
		t.Fatal("campo preprocessamento.recorte não encontrado")
	}
	app.configs.fieldIdx = recIdx

	// Inicialmente desligado (faixa inteira)
	if rv, _ := app.configs.doc.Value("preprocessamento.recorte").(RangeVal); rv.Enabled {
		t.Fatalf("recorte inicial deveria estar desativado, obtido %+v", rv)
	}

	// → 1x: 400–1800
	model, _ = app.Update(tea.KeyMsg{Type: tea.KeyRight})
	app = model.(App)
	rv, _ := app.configs.doc.Value("preprocessamento.recorte").(RangeVal)
	if !rv.Enabled || rv.Start != 400 || rv.End != 1800 {
		t.Fatalf("após 1x → esperado [400, 1800], obtido %+v", rv)
	}
	outYAML, err := app.configs.doc.MarshalYAML()
	if err != nil {
		t.Fatalf("MarshalYAML falhou: %v", err)
	}
	if !strings.Contains(outYAML, "recorte: [400, 1800]") {
		t.Errorf("YAML deveria conter recorte: [400, 1800], obtido:\n%s", outYAML)
	}

	// → 3x: 600–1800 -> 1000–1800 -> 1530–1660
	for i := 0; i < 3; i++ {
		model, _ = app.Update(tea.KeyMsg{Type: tea.KeyRight})
		app = model.(App)
	}
	rv, _ = app.configs.doc.Value("preprocessamento.recorte").(RangeVal)
	if !rv.Enabled || rv.Start != 1530 || rv.End != 1660 {
		t.Fatalf("após 4x → esperado [1530, 1660], obtido %+v", rv)
	}
	outYAML, err = app.configs.doc.MarshalYAML()
	if err != nil {
		t.Fatalf("MarshalYAML falhou: %v", err)
	}
	if !strings.Contains(outYAML, "recorte: [1530, 1660]") {
		t.Errorf("YAML deveria conter recorte: [1530, 1660], obtido:\n%s", outYAML)
	}

	// → 1x: personalizada (mantém último valor válido)
	model, _ = app.Update(tea.KeyMsg{Type: tea.KeyRight})
	app = model.(App)
	if !app.configs.rangeCustomActive["preprocessamento.recorte"] {
		t.Fatalf("esperado modo personalizada ativo após 5x →")
	}

	// → 1x: volta para faixa inteira (desligado / null)
	model, _ = app.Update(tea.KeyMsg{Type: tea.KeyRight})
	app = model.(App)
	rv, _ = app.configs.doc.Value("preprocessamento.recorte").(RangeVal)
	if rv.Enabled {
		t.Fatalf("após voltar para faixa inteira esperado Enabled=false, obtido %+v", rv)
	}
	node, err := encodeFieldNode(recField, rv)
	if err != nil || node.Tag != "!!null" || node.Value != "null" {
		t.Errorf("codificação de faixa desativada esperada !!null/null, obtido tag=%q val=%q err=%v", node.Tag, node.Value, err)
	}
	outYAML, err = app.configs.doc.MarshalYAML()
	if err != nil {
		t.Fatalf("MarshalYAML falhou: %v", err)
	}
	if strings.Contains(outYAML, "recorte:") {
		t.Errorf("chave recorte no padrão deveria ser removida ao serializar:\n%s", outYAML)
	}

	// ← a partir de faixa inteira cai em personalizada mantendo último valor válido
	model, _ = app.Update(tea.KeyMsg{Type: tea.KeyLeft})
	app = model.(App)
	rv, _ = app.configs.doc.Value("preprocessamento.recorte").(RangeVal)
	if !rv.Enabled || rv.Start != 1530 || rv.End != 1660 {
		t.Fatalf("após ← de faixa inteira para personalizada esperado [1530, 1660], obtido %+v", rv)
	}

	// Valor fora das predefinições é reconhecido como personalizada
	custom := RangeVal{Enabled: true, Start: 500, End: 1700}
	app.configs.doc.SetValue("preprocessamento.recorte", custom)
	app.configs.setRangeCustomActive("preprocessamento.recorte", false)
	idx := MatchRangePreset(recField.RangePresets, custom)
	if idx < 0 || !recField.RangePresets[idx].IsCustom {
		t.Fatalf("valor [500, 1700] deveria casar com personalizada, obtido idx=%d", idx)
	}
	rendered := app.configs.renderFieldValue(recField, true, false)
	if !strings.Contains(rendered, "personalizada [500–1700]") {
		t.Errorf("renderização esperada com 'personalizada [500–1700]', obtido %q", rendered)
	}

	// Verifica rótulo desligado específico de retreino.faixa_cm1
	retField, ok := FieldByPath("retreino.faixa_cm1")
	if !ok || len(retField.RangePresets) == 0 {
		t.Fatal("campo retreino.faixa_cm1 sem predefinições")
	}
	if retField.RangePresets[0].Label != "nenhuma (não testar faixa fixa)" {
		t.Errorf("rótulo desligado de retreino.faixa_cm1 = %q, esperado 'nenhuma (não testar faixa fixa)'", retField.RangePresets[0].Label)
	}
}

func TestDataRangeWarningsAndFormatting(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "fenil.yaml")
	if err := SaveConfigAtomic(path, fenilmercurioYAML); err != nil {
		t.Fatal(err)
	}

	app := NewApp(nil)
	app.configs = NewConfigsModel(dir)
	app.screen = ScreenConfigs

	model, _ := app.Update(tea.KeyMsg{Type: tea.KeyEnter})
	app = model.(App)

	folder := filepath.Join(dir, "brutos")
	model, _ = app.Update(configRangeLoadedMsg{
		file:     "fenil.yaml",
		baseName: "brutos",
		folder:   folder,
		faixaCM1: []float64{389, 1802},
		nCanais:  712,
	})
	app = model.(App)

	if app.configs.dataRange == nil || !app.configs.dataRange.HasRange {
		t.Fatal("dataRange deveria estar preenchido após configRangeLoadedMsg")
	}
	if _, ok := app.configs.rangeCache[folder]; !ok {
		t.Error("resultado deveria ter sido armazenado no rangeCache")
	}

	help := app.configs.dataRangeHelpLine()
	if !strings.Contains(help, "Seus dados: 389–1802 cm⁻¹ (712 canais) — base brutos") {
		t.Errorf("linha de ajuda inesperada: %q", help)
	}

	// Faixa [300, 1800] sai do início dos dados (389) -> gera aviso, mas não bloqueia validação
	app.configs.doc.SetValue("preprocessamento.recorte", RangeVal{Enabled: true, Start: 300, End: 1800})
	warn := app.configs.RangeWarning("preprocessamento.recorte")
	if warn == "" || !strings.Contains(warn, "300") || !strings.Contains(warn, "389") {
		t.Errorf("esperado aviso para [300, 1800] com dados [389, 1802], obtido %q", warn)
	}
	if errs := app.configs.doc.Validate(); errs["preprocessamento.recorte"] != "" {
		t.Errorf("aviso de faixa não deveria bloquear validação, erro: %q", errs["preprocessamento.recorte"])
	}

	// Faixa [400, 1800] dentro de [389, 1802] -> sem aviso
	app.configs.doc.SetValue("preprocessamento.recorte", RangeVal{Enabled: true, Start: 400, End: 1800})
	if warn := app.configs.RangeWarning("preprocessamento.recorte"); warn != "" {
		t.Errorf("não esperado aviso para [400, 1800] com dados [389, 1802], obtido %q", warn)
	}

	// Faixa sem interseção [2000, 2500] -> aviso de nenhum canal
	app.configs.doc.SetValue("preprocessamento.recorte", RangeVal{Enabled: true, Start: 2000, End: 2500})
	if warn := app.configs.RangeWarning("preprocessamento.recorte"); !strings.Contains(warn, "não cobre nenhum canal") {
		t.Errorf("esperado aviso de nenhum canal para [2000, 2500], obtido %q", warn)
	}
}

func TestAsyncDataRangeIgnoredForOtherFile(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "fenil.yaml")
	if err := SaveConfigAtomic(path, fenilmercurioYAML); err != nil {
		t.Fatal(err)
	}

	app := NewApp(nil)
	app.configs = NewConfigsModel(dir)
	app.screen = ScreenConfigs

	// Abre fenil.yaml
	model, _ := app.Update(tea.KeyMsg{Type: tea.KeyEnter})
	app = model.(App)

	// Resposta de outro arquivo deve ser ignorada
	model, _ = app.Update(configRangeLoadedMsg{
		file:     "outro.yaml",
		baseName: "outra",
		folder:   filepath.Join(dir, "outra"),
		faixaCM1: []float64{389, 1802},
		nCanais:  700,
	})
	app = model.(App)
	if app.configs.dataRange != nil {
		t.Fatalf("resposta de outro arquivo deveria ser ignorada, obtido %+v", app.configs.dataRange)
	}

	// Erro de outro arquivo também deve ser ignorado
	model, _ = app.Update(configRangeLoadedMsg{
		file: "outro.yaml",
		err:  errors.New("falha simulada"),
	})
	app = model.(App)
	if app.configs.rangeErr != "" {
		t.Fatalf("erro de outro arquivo deveria ser ignorado, obtido %q", app.configs.rangeErr)
	}

	// Sai do formulário (volta para a lista)
	model, _ = app.Update(tea.KeyMsg{Type: tea.KeyEsc})
	app = model.(App)
	if app.configs.mode != configsModeList {
		t.Fatalf("esperado configsModeList após Esc, obtido %v", app.configs.mode)
	}

	// Resposta tardia do próprio arquivo após sair do formulário deve ser ignorada
	model, _ = app.Update(configRangeLoadedMsg{
		file:     "fenil.yaml",
		baseName: "brutos",
		folder:   filepath.Join(dir, "brutos"),
		faixaCM1: []float64{389, 1802},
		nCanais:  700,
	})
	app = model.(App)
	if app.configs.dataRange != nil {
		t.Fatalf("resposta após sair do formulário deveria ser ignorada, obtido %+v", app.configs.dataRange)
	}
}

func TestNovasChavesETabPFN(t *testing.T) {
	src := `modelos:
  nao_lineares: [SVM-RBF, TabPFN, PCA-TabPFN]
  plsda_regra: lda
  tabpfn:
    dispositivo: cpu
    pca_componentes: 50
retreino:
  oclusao_aninhada: true
estatisticas:
  concordancia_doadores: true
bases:
  - nome: b
    pasta: dados
`
	doc, err := LoadConfigDoc(src)
	if err != nil {
		t.Fatal(err)
	}
	if errs := doc.Validate(); len(errs) != 0 {
		t.Fatalf("não deveria ter erros: %v", errs)
	}
	checks := map[string]any{
		"modelos.plsda_regra":                "lda",
		"modelos.tabpfn.dispositivo":         "cpu",
		"modelos.tabpfn.pca_componentes":     50,
		"modelos.tabpfn.pesos":               "Prior-Labs/TabPFN-v2-clf:tabpfn-v2-classifier.ckpt",
		"modelos.pca_limite":                 "n-1",
		"retreino.oclusao_aninhada":          true,
		"estatisticas.concordancia_doadores": true,
		"avaliacao.teste_sinais":             "estrito",
	}
	for p, want := range checks {
		if got := doc.Value(p); got != want {
			t.Errorf("%s = %v, esperado %v", p, got, want)
		}
	}
	nl, _ := doc.Value("modelos.nao_lineares").([]string)
	if len(nl) != 3 || nl[1] != "TabPFN" || nl[2] != "PCA-TabPFN" {
		t.Errorf("modelos.nao_lineares = %v", nl)
	}
	doc.SetValue("modelos.tabpfn.dispositivo", "cuda")
	out, err := doc.MarshalYAML()
	if err != nil {
		t.Fatal(err)
	}
	for _, s := range []string{"TabPFN", "PCA-TabPFN", "dispositivo: cuda", "pca_componentes: 50", "plsda_regra: lda"} {
		if !strings.Contains(out, s) {
			t.Errorf("YAML salvo sem %q:\n%s", s, out)
		}
	}
}
