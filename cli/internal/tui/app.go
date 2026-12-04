package tui

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/charmbracelet/bubbles/spinner"
	"github.com/charmbracelet/bubbles/textinput"
	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"
	"raman/internal/bridge"
	"raman/internal/theme"
)

type Screen int

const (
	ScreenHome Screen = iota
	ScreenPicker
	ScreenWizard
	ScreenDashboard
	ScreenPlotter
	ScreenResults
	ScreenDoctor
	ScreenConfigs
	ScreenModels
	ScreenValidation
)

type PickerPurpose int

const (
	PurposeWizard PickerPurpose = iota
	PurposePlotter
	PurposeValidate
)

// App is the root Bubble Tea model for Raman Studio.
type App struct {
	client *bridge.Client
	width  int
	height int

	screen  Screen
	spinner spinner.Model

	// Slash command palette
	paletteOpen  bool
	paletteInput textinput.Model
	paletteIdx   int

	// Sub-models
	home       HomeModel
	picker     PickerModel
	wizard     WizardModel
	dashboard  DashboardModel
	plotter    PlotterModel
	results    ResultsModel
	doctor     DoctorModel
	configs    ConfigsModel
	models     ModelsListModel
	validation ValidationModel

	errMsg string
}

var slashCommands = []struct {
	Cmd  string
	Desc string
}{
	{"/wizard", "Nova Análise Guiada (Wizard)"},
	{"/plot", "Explorar & Plotar Espectros Raman"},
	{"/results", "Ver Resultados & Gráficos"},
	{"/validar", "Validar Dados Externos com Modelos Salvos"},
	{"/doctor", "Diagnóstico do Ambiente"},
	{"/config", "Gerenciar Configurações (YAML)"},
	{"/home", "Voltar para a Tela Inicial"},
	{"/quit", "Sair do Raman Studio"},
}

// NewApp creates the root TUI application.
func NewApp(client *bridge.Client) App {
	sp := spinner.New()
	sp.Spinner = spinner.Dot
	sp.Style = lipgloss.NewStyle().Foreground(theme.Cyan)

	ti := textinput.New()
	ti.Placeholder = "Digite um comando (/wizard, /plot, /results, /validar, /doctor, /config, /quit)..."
	ti.CharLimit = 64

	app := App{
		client:       client,
		screen:       ScreenHome,
		spinner:      sp,
		paletteInput: ti,
		width:        100,
		height:       32,
	}
	app.home = NewHomeModel()
	app.configs = NewConfigsModel(defaultConfigsDir)
	return app
}

func (a App) Init() tea.Cmd {
	return tea.Batch(
		a.spinner.Tick,
		a.detectEnvCmd(),
	)
}

type envDetectedMsg struct {
	doctor     *bridge.DoctorResponse
	hasConfig  bool
	configPath string
	hasResults bool
}

func (a App) detectEnvCmd() tea.Cmd {
	return func() tea.Msg {
		var msg envDetectedMsg
		if a.client != nil {
			if doc, err := a.client.Doctor(); err == nil {
				msg.doctor = doc
			}
		}
		// Check common config paths
		msg.hasConfig, msg.configPath = detectFirstConfig(defaultConfigsDir)
		if entries, err := os.ReadDir("saidas"); err == nil && len(entries) > 0 {
			msg.hasResults = true
		}
		return msg
	}
}

func detectFirstConfig(configsDir string) (bool, string) {
	if configsDir == "" {
		configsDir = defaultConfigsDir
	}
	for _, p := range []string{filepath.ToSlash(filepath.Join(configsDir, "fenilmercurio.yaml")), "fenilmercurio.yaml", "raman.yaml"} {
		if _, err := os.Stat(p); err == nil {
			return true, p
		}
	}
	if files, err := ListConfigFiles(configsDir); err == nil && len(files) > 0 {
		return true, filepath.ToSlash(filepath.Join(configsDir, files[0]))
	}
	return false, ""
}

func (a *App) refreshHomeConfig() {
	dir := a.configs.dir
	if dir == "" {
		dir = defaultConfigsDir
	}
	if a.home.configPath != "" {
		if _, err := os.Stat(a.home.configPath); err == nil {
			a.home.hasConfig = true
			return
		}
	}
	a.home.hasConfig, a.home.configPath = detectFirstConfig(dir)
}

func (a App) openConfigs() (App, tea.Cmd) {
	cache := a.configs.rangeCache
	a.configs = NewConfigsModel(defaultConfigsDir)
	if cache != nil {
		a.configs.rangeCache = cache
	}
	a.configs.SetSize(a.width, a.height)
	a.screen = ScreenConfigs
	return a, nil
}

func (a App) Update(msg tea.Msg) (tea.Model, tea.Cmd) {
	switch msg := msg.(type) {
	case tea.WindowSizeMsg:
		a.width = msg.Width
		a.height = msg.Height
		a.configs.SetSize(msg.Width, msg.Height)
		return a, nil

	case spinner.TickMsg:
		var cmd tea.Cmd
		a.spinner, cmd = a.spinner.Update(msg)
		return a, cmd

	case envDetectedMsg:
		a.home.doctor = msg.doctor
		a.home.hasConfig = msg.hasConfig
		a.home.configPath = msg.configPath
		a.home.hasResults = msg.hasResults
		return a, nil

	case configRangeLoadedMsg:
		if a.screen == ScreenConfigs {
			a.configs.handleDataRangeLoaded(msg)
		}
		return a, nil

	case tea.KeyMsg:
		// Global slash command palette
		if a.paletteOpen {
			switch msg.String() {
			case "esc":
				a.paletteOpen = false
				a.paletteInput.Blur()
				return a, nil
			case "enter":
				filtered := a.filteredCommands()
				cmdStr := strings.TrimSpace(a.paletteInput.Value())
				if len(filtered) > 0 && a.paletteIdx < len(filtered) {
					cmdStr = filtered[a.paletteIdx].Cmd
				}
				a.paletteOpen = false
				a.paletteInput.Blur()
				a.paletteInput.SetValue("")
				return a.execSlashCommand(cmdStr)
			case "up":
				if a.paletteIdx > 0 {
					a.paletteIdx--
				}
				return a, nil
			case "down":
				filtered := a.filteredCommands()
				if a.paletteIdx < len(filtered)-1 {
					a.paletteIdx++
				}
				return a, nil
			default:
				var cmd tea.Cmd
				a.paletteInput, cmd = a.paletteInput.Update(msg)
				a.paletteIdx = 0
				return a, cmd
			}
		}

		// Open palette with '/' (except when Dashboard or a text input/editor is active)
		if msg.String() == "/" && a.screen != ScreenDashboard && a.screen != ScreenValidation && !(a.screen == ScreenConfigs && a.configs.TextInputActive()) {
			a.paletteOpen = true
			a.paletteInput.SetValue("/")
			a.paletteInput.Focus()
			a.paletteIdx = 0
			return a, nil
		}

		if msg.String() == "ctrl+c" {
			return a, tea.Quit
		}
	}

	// Route to active screen
	var cmd tea.Cmd
	switch a.screen {
	case ScreenHome:
		a, cmd = a.updateHome(msg)
	case ScreenPicker:
		a, cmd = a.updatePicker(msg)
	case ScreenWizard:
		a, cmd = a.updateWizard(msg)
	case ScreenDashboard:
		a, cmd = a.updateDashboard(msg)
	case ScreenPlotter:
		a, cmd = a.updatePlotter(msg)
	case ScreenResults:
		a, cmd = a.updateResults(msg)
	case ScreenDoctor:
		a, cmd = a.updateDoctor(msg)
	case ScreenConfigs:
		a, cmd = a.updateConfigs(msg)
	case ScreenModels:
		a, cmd = a.updateModels(msg)
	case ScreenValidation:
		a, cmd = a.updateValidation(msg)
	}
	return a, cmd
}

func (a App) filteredCommands() []struct {
	Cmd  string
	Desc string
} {
	q := strings.ToLower(strings.TrimSpace(a.paletteInput.Value()))
	var out []struct {
		Cmd  string
		Desc string
	}
	for _, c := range slashCommands {
		if q == "" || q == "/" || strings.Contains(c.Cmd, q) || strings.Contains(strings.ToLower(c.Desc), strings.TrimPrefix(q, "/")) {
			out = append(out, c)
		}
	}
	return out
}

func (a App) execSlashCommand(cmdStr string) (App, tea.Cmd) {
	switch {
	case strings.HasPrefix(cmdStr, "/wizard"):
		cwd, _ := os.Getwd()
		a.picker = NewPickerModel(cwd, PurposeWizard)
		a.screen = ScreenPicker
		return a, nil
	case strings.HasPrefix(cmdStr, "/plot"):
		cwd, _ := os.Getwd()
		a.picker = NewPickerModel(cwd, PurposePlotter)
		a.screen = ScreenPicker
		return a, nil
	case strings.HasPrefix(cmdStr, "/results"):
		a.results = NewResultsModel()
		a.screen = ScreenResults
		return a, a.loadResultsCmd("saidas")
	case strings.HasPrefix(cmdStr, "/validar"):
		return a.openModels()
	case strings.HasPrefix(cmdStr, "/doctor"):
		a.doctor = NewDoctorModel()
		a.screen = ScreenDoctor
		return a, a.loadDoctorCmd()
	case strings.HasPrefix(cmdStr, "/config"):
		return a.openConfigs()
	case strings.HasPrefix(cmdStr, "/home"):
		a.screen = ScreenHome
		return a, nil
	case strings.HasPrefix(cmdStr, "/quit"):
		return a, tea.Quit
	}
	return a, nil
}

func (a App) View() string {
	var body string
	switch a.screen {
	case ScreenHome:
		body = a.home.View(a.width, a.spinner.View())
	case ScreenPicker:
		body = a.picker.View(a.width)
	case ScreenWizard:
		body = a.wizard.View(a.width, a.spinner.View())
	case ScreenDashboard:
		body = a.dashboard.View(a.width, a.spinner.View())
	case ScreenPlotter:
		body = a.plotter.View(a.width, a.height, a.spinner.View())
	case ScreenResults:
		body = a.results.View(a.width, a.spinner.View())
	case ScreenDoctor:
		body = a.doctor.View(a.width, a.spinner.View())
	case ScreenConfigs:
		body = a.configs.View(a.width, a.height)
	case ScreenModels:
		body = a.models.View(a.width, a.spinner.View())
	case ScreenValidation:
		body = a.validation.View(a.width, a.spinner.View())
	}

	if a.paletteOpen {
		var items []string
		filtered := a.filteredCommands()
		for i, c := range filtered {
			line := fmt.Sprintf("%-10s  %s", c.Cmd, theme.SubtitleStyle.Render(c.Desc))
			if i == a.paletteIdx {
				line = theme.SelectedRow.Render("▸ " + line)
			} else {
				line = "  " + theme.NormalRow.Render(line)
			}
			items = append(items, line)
		}
		paletteBox := theme.ActiveCardStyle.Width(minInt(70, a.width-4)).Render(
			theme.TitleStyle.Render("Paleta de Comandos") + "\n\n" +
				a.paletteInput.View() + "\n\n" +
				strings.Join(items, "\n"),
		)
		return lipgloss.Place(a.width, a.height, lipgloss.Center, lipgloss.Center, paletteBox)
	}

	return body
}

func minInt(a, b int) int {
	if a < b {
		return a
	}
	return b
}

func absPath(p string) string {
	if a, err := filepath.Abs(p); err == nil {
		return a
	}
	return p
}
