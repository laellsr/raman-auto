package tui

import (
	"fmt"
	"os"
	"strings"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"
	"raman/internal/bridge"
	"raman/internal/theme"
)

type HomeModel struct {
	cursor     int
	doctor     *bridge.DoctorResponse
	hasConfig  bool
	configPath string
	hasResults bool
}

var homeActions = []struct {
	Title string
	Desc  string
}{
	{"Nova Análise Guiada (Wizard)", "Selecionar pasta de espectros, inspecionar classes e configurar pipeline"},
	{"Explorar & Plotar Espectros Raman", "Visualizar curvas médias e individuais no terminal (Braille 2D) ou PNG"},
	{"Ver Resultados & Gráficos", "Explorar ranking de modelos, IC 95%, figuras e abrir relatório HTML"},
	{"Validar Dados Externos", "Recarregar um pacote de modelos salvo e validar uma pasta de espectros nova"},
	{"Diagnóstico do Ambiente (Doctor)", "Verificar Python, GPU/CUDA e pacotes científicos instalados"},
	{"Gerenciar Configurações", "Criar, editar, validar e excluir arquivos YAML em cfgs/"},
	{"Sair", "Encerrar o Raman Studio"},
}

func NewHomeModel() HomeModel {
	return HomeModel{}
}

func (a App) updateHome(msg tea.Msg) (App, tea.Cmd) {
	switch msg := msg.(type) {
	case tea.KeyMsg:
		switch msg.String() {
		case "q":
			return a, tea.Quit
		case "up", "k":
			if a.home.cursor > 0 {
				a.home.cursor--
			}
		case "down", "j":
			if a.home.cursor < len(homeActions)-1 {
				a.home.cursor++
			}
		case "enter":
			switch a.home.cursor {
			case 0: // Wizard
				cwd, _ := os.Getwd()
				a.picker = NewPickerModel(cwd, PurposeWizard)
				a.screen = ScreenPicker
			case 1: // Plotter
				cwd, _ := os.Getwd()
				a.picker = NewPickerModel(cwd, PurposePlotter)
				a.screen = ScreenPicker
			case 2: // Results
				a.results = NewResultsModel()
				a.screen = ScreenResults
				return a, a.loadResultsCmd("saidas")
			case 3: // Validação externa
				return a.openModels()
			case 4: // Doctor
				a.doctor = NewDoctorModel()
				a.screen = ScreenDoctor
				return a, a.loadDoctorCmd()
			case 5: // Configs
				return a.openConfigs()
			case 6: // Quit
				return a, tea.Quit
			}
		}
	}
	return a, nil
}

func (h HomeModel) View(width int, spin string) string {
	w := minInt(96, width-2)
	if w < 50 {
		w = 50
	}

	// Header
	header := theme.HeaderBar.Width(w).Render(
		theme.TitleStyle.Render("◆ RAMAN STUDIO") + "  " +
			theme.SubtitleStyle.Render("Automação Científica para Espectroscopia Raman"),
	)

	// Environment pills
	var pills []string
	if h.doctor != nil {
		pills = append(pills, theme.PillSuccess.Render("Python "+h.doctor.Python))
		if h.doctor.CudaAvailable {
			gpuLbl := "GPU"
			if h.doctor.GPUName != "" {
				gpuLbl = h.doctor.GPUName
			}
			pills = append(pills, theme.PillViolet.Render(gpuLbl))
		} else {
			pills = append(pills, theme.PillInfo.Render("CPU"))
		}
	} else {
		pills = append(pills, theme.BadgeMuted.Render(spin+" Detectando ambiente..."))
	}
	if h.hasConfig {
		pills = append(pills, theme.PillInfo.Render("Config: "+h.configPath))
	}
	if h.hasResults {
		pills = append(pills, theme.PillSuccess.Render("Resultados em saidas/"))
	}
	pillBar := "  " + strings.Join(pills, "  ")

	// Smart contextual recommendations
	var recs []string
	if h.hasConfig {
		recs = append(recs, fmt.Sprintf("• Config detectado (%s): execute o pipeline completo ou ajuste no Wizard.", h.configPath))
	} else {
		recs = append(recs, "• Comece com \"Nova Análise Guiada (Wizard)\" para inspecionar seus espectros.")
	}
	if h.hasResults {
		recs = append(recs, "• Há experimentos concluídos em saidas/: abra \"Ver Resultados & Gráficos\".")
	}
	if h.doctor != nil && !h.doctor.CudaAvailable {
		recs = append(recs, "• Sem GPU CUDA detectada: recomendamos ativar --sem-redes para execução rápida.")
	}
	recCard := theme.CardStyle.Width(w).Render(
		lipgloss.NewStyle().Bold(true).Foreground(theme.Amber).Render("Recomendações Contextuais") + "\n" +
			theme.SubtitleStyle.Render(strings.Join(recs, "\n")),
	)

	// Actions menu
	var menuLines []string
	for i, act := range homeActions {
		prefix := "  "
		title := theme.NormalRow.Render(act.Title)
		if i == h.cursor {
			prefix = theme.SelectedRow.Render("▸ ")
			title = theme.SelectedRow.Render(act.Title)
		}
		menuLines = append(menuLines, prefix+title+"\n    "+theme.SubtitleStyle.Render(act.Desc))
	}
	menuCard := theme.ActiveCardStyle.Width(w).Render(
		theme.TitleStyle.Render("Ações Rápidas") + "\n\n" + strings.Join(menuLines, "\n\n"),
	)

	// Hint bar
	hints := "  " + strings.Join([]string{
		theme.Hint("↑/↓", "navegar"),
		theme.Hint("Enter", "selecionar"),
		theme.Hint("/", "comandos"),
		theme.Hint("q", "sair"),
	}, "   ")

	return lipgloss.JoinVertical(lipgloss.Left,
		"",
		header,
		"",
		pillBar,
		"",
		recCard,
		"",
		menuCard,
		"",
		hints,
	)
}
