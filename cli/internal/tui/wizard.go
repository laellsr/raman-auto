package tui

import (
	"fmt"
	"strings"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"
	"raman/internal/bridge"
	"raman/internal/theme"
)

type WizardModel struct {
	targetPath string
	isYAML     bool
	loading    bool
	inspect    *bridge.InspectResponse
	errMsg     string
	statusMsg  string

	cursor        int
	noNN          bool
	saveModels    bool
	normIdx       int
	baseIdx       int
	outDir        string
}

var normOptions = []string{"area", "snv", "l2", "max", "nenhuma"}
var baseOptions = []string{"auto", "airpls", "nenhuma"}

func NewWizardModel(path string, isYAML bool) WizardModel {
	return WizardModel{
		targetPath: path,
		isYAML:     isYAML,
		loading:    !isYAML,
		outDir:     "saidas",
	}
}

type inspectDoneMsg struct {
	res *bridge.InspectResponse
	err error
}

type initDoneMsg struct {
	res *bridge.InitResponse
	err error
}

func (a App) inspectDirCmd(dir, regex string) tea.Cmd {
	return func() tea.Msg {
		if a.client == nil {
			return inspectDoneMsg{err: fmt.Errorf("bridge Python não disponível")}
		}
		res, err := a.client.Inspect(dir, regex)
		return inspectDoneMsg{res: res, err: err}
	}
}

func (a App) initConfigCmd(dir, outYAML, regex string, noNN bool) tea.Cmd {
	return func() tea.Msg {
		if a.client == nil {
			return initDoneMsg{err: fmt.Errorf("bridge Python não disponível")}
		}
		res, err := a.client.Init(dir, outYAML, regex, noNN)
		return initDoneMsg{res: res, err: err}
	}
}

func (a App) updateWizard(msg tea.Msg) (App, tea.Cmd) {
	switch msg := msg.(type) {
	case inspectDoneMsg:
		a.wizard.loading = false
		a.wizard.inspect = msg.res
		if msg.err != nil {
			a.wizard.errMsg = msg.err.Error()
		} else if msg.res != nil {
			if (a.home.doctor != nil && !a.home.doctor.CudaAvailable) || msg.res.NArquivos < 30 {
				a.wizard.noNN = true
			}
			if msg.res.RecomendaAirPLS {
				a.wizard.baseIdx = 0 // "auto"
			}
		}
		return a, nil

	case initDoneMsg:
		if msg.err != nil {
			a.wizard.statusMsg = "Erro ao salvar YAML: " + msg.err.Error()
		} else if msg.res != nil {
			a.wizard.statusMsg = "Config salvo em: " + msg.res.Path
		}
		return a, nil

	case tea.KeyMsg:
		switch msg.String() {
		case "esc", "q":
			a.screen = ScreenHome
			return a, nil
		case "up", "k":
			if a.wizard.cursor > 0 {
				a.wizard.cursor--
			}
		case "down", "j":
			if a.wizard.cursor < 5 {
				a.wizard.cursor++
			}
		case " ", "left", "right":
			switch a.wizard.cursor {
			case 0:
				a.wizard.noNN = !a.wizard.noNN
			case 1:
				a.wizard.normIdx = (a.wizard.normIdx + 1) % len(normOptions)
			case 2:
				a.wizard.baseIdx = (a.wizard.baseIdx + 1) % len(baseOptions)
			case 3:
				a.wizard.saveModels = !a.wizard.saveModels
			}
		case "enter":
			switch a.wizard.cursor {
			case 0:
				a.wizard.noNN = !a.wizard.noNN
			case 1:
				a.wizard.normIdx = (a.wizard.normIdx + 1) % len(normOptions)
			case 2:
				a.wizard.baseIdx = (a.wizard.baseIdx + 1) % len(baseOptions)
			case 3:
				a.wizard.saveModels = !a.wizard.saveModels
			case 4: // Run now
				opts := bridge.RunOpts{
					NoNN:          a.wizard.noNN,
					OutDir:        a.wizard.outDir,
					Normalization: normOptions[a.wizard.normIdx],
					Baseline:      baseOptions[a.wizard.baseIdx],
				}
				if a.wizard.saveModels {
					opts.SaveModels = "modelos"
				}
				if a.wizard.isYAML {
					opts.ConfigYAML = a.wizard.targetPath
				} else {
					opts.DataDir = a.wizard.targetPath
				}
				a.dashboard = NewDashboardModel(opts)
				a.screen = ScreenDashboard
				return a, a.startRunCmd(opts)
			case 5: // Save YAML
				if !a.wizard.isYAML {
					return a, a.initConfigCmd(a.wizard.targetPath, "cfgs/raman_config.yaml", "", a.wizard.noNN)
				}
			}
		}
	}
	return a, nil
}

func (w WizardModel) View(width int, spin string) string {
	cardW := minInt(96, width-2)
	header := theme.HeaderBar.Width(cardW).Render(
		theme.TitleStyle.Render("◆ WIZARD DE ANÁLISE GUIADA") + "\n" +
			theme.SubtitleStyle.Render(w.targetPath),
	)

	var sections []string
	sections = append(sections, "", header, "")

	if w.loading {
		sections = append(sections, theme.CardStyle.Width(cardW).Render(spin+" Inspecionando dataset e estrutura de doadores..."))
	} else if w.errMsg != "" {
		sections = append(sections, theme.CardStyle.Width(cardW).Render(theme.PillError.Render("ERRO")+" "+w.errMsg))
	} else if w.inspect != nil {
		ins := w.inspect
		var clsParts []string
		for k, v := range ins.ContagemPorClasse {
			clsParts = append(clsParts, fmt.Sprintf("%s (%d)", k, v))
		}
		faixa := ""
		if len(ins.FaixaCM1) >= 2 {
			faixa = fmt.Sprintf("%.0f–%.0f cm⁻¹ (%d pts)", ins.FaixaCM1[0], ins.FaixaCM1[1], ins.NCanais)
		}
		summary := fmt.Sprintf(
			"Espectros: %d   |   Classes (%d): %s\nGrupos/Doadores: %d   |   Faixa: %s   |   Pedestal: %.2f",
			ins.NArquivos, len(ins.Classes), strings.Join(clsParts, ", "),
			len(ins.Grupos), faixa, ins.PedestalMediano,
		)
		var recLines []string
		for _, r := range ins.Recommendations {
			pill := theme.PillInfo.Render(strings.ToUpper(r.Level))
			if strings.EqualFold(r.Level, "warn") || strings.EqualFold(r.Level, "warning") {
				pill = theme.PillWarn.Render("AVISO")
			}
			recLines = append(recLines, pill+" "+r.Title+": "+r.Detail)
		}
		content := theme.NormalRow.Render(summary)
		if len(recLines) > 0 {
			content += "\n\n" + strings.Join(recLines, "\n")
		}
		sections = append(sections, theme.CardStyle.Width(cardW).Render(content))
	}

	// Options
	nnVal := "Ativadas (CNN/MLP)"
	if w.noNN {
		nnVal = "Desativadas (--sem-redes)"
	}
	saveVal := "Não"
	if w.saveModels {
		saveVal = "Sim (modelos/<base>_DD-MM-AAAA_HHhMM)"
	}
	opts := []string{
		fmt.Sprintf("Redes Neurais:  %s", nnVal),
		fmt.Sprintf("Normalização:   %s", normOptions[w.normIdx]),
		fmt.Sprintf("Linha de Base:  %s", baseOptions[w.baseIdx]),
		fmt.Sprintf("Salvar modelos: %s", saveVal),
		"▶ Executar Pipeline Completo Agora",
		"💾 Salvar Configuração YAML",
	}
	var optLines []string
	for i, o := range opts {
		if i == w.cursor {
			optLines = append(optLines, theme.SelectedRow.Render("▸ "+o))
		} else {
			optLines = append(optLines, "  "+theme.NormalRow.Render(o))
		}
	}
	if w.statusMsg != "" {
		optLines = append(optLines, "", theme.PillSuccess.Render("OK")+" "+w.statusMsg)
	}
	sections = append(sections, "", theme.ActiveCardStyle.Width(cardW).Render(strings.Join(optLines, "\n")))

	hints := "  " + strings.Join([]string{
		theme.Hint("↑/↓", "navegar"),
		theme.Hint("Espaço/Enter", "alternar / confirmar"),
		theme.Hint("Esc", "voltar"),
	}, "   ")
	sections = append(sections, "", hints)

	return lipgloss.JoinVertical(lipgloss.Left, sections...)
}
