package tui

import (
	"fmt"
	"strings"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"
	"raman/internal/bridge"
	"raman/internal/theme"
)

var pipelineStages = []string{
	"Leitura",
	"Pré-proc",
	"QC",
	"Descritivas",
	"Modelos",
	"Relatório",
}

type DashboardModel struct {
	opts       bridge.RunOpts
	running    bool
	done       bool
	errMsg     string
	stageIdx   int
	stageLabel string
	progress   float64
	reportPath string
	models     []bridge.ModelResult
	logs       []string

	evCh  <-chan bridge.RunEvent
	errCh <-chan error
}

func NewDashboardModel(opts bridge.RunOpts) DashboardModel {
	return DashboardModel{
		opts:       opts,
		running:    true,
		stageLabel: "Iniciando...",
	}
}

type runEventMsg bridge.RunEvent
type runStreamErrMsg error
type runStreamClosedMsg struct{}

func (a App) startRunCmd(opts bridge.RunOpts) tea.Cmd {
	return func() tea.Msg {
		if a.client == nil {
			return runStreamErrMsg(fmt.Errorf("bridge Python não disponível"))
		}
		evCh, errCh := a.client.RunStream(opts)
		return runStartedMsg{evCh: evCh, errCh: errCh}
	}
}

type runStartedMsg struct {
	evCh  <-chan bridge.RunEvent
	errCh <-chan error
}

func waitNextEventCmd(evCh <-chan bridge.RunEvent, errCh <-chan error) tea.Cmd {
	return func() tea.Msg {
		select {
		case ev, ok := <-evCh:
			if !ok {
				return runStreamClosedMsg{}
			}
			return runEventMsg(ev)
		case err, ok := <-errCh:
			if ok && err != nil {
				return runStreamErrMsg(err)
			}
			return runStreamClosedMsg{}
		}
	}
}

func (a App) updateDashboard(msg tea.Msg) (App, tea.Cmd) {
	switch msg := msg.(type) {
	case runStartedMsg:
		a.dashboard.evCh = msg.evCh
		a.dashboard.errCh = msg.errCh
		return a, waitNextEventCmd(msg.evCh, msg.errCh)

	case runEventMsg:
		ev := bridge.RunEvent(msg)
		a.dashboard.applyEvent(ev)
		if a.dashboard.done {
			return a, nil
		}
		return a, waitNextEventCmd(a.dashboard.evCh, a.dashboard.errCh)

	case runStreamErrMsg:
		a.dashboard.running = false
		a.dashboard.done = true
		a.dashboard.errMsg = msg.Error()
		return a, nil

	case runStreamClosedMsg:
		a.dashboard.running = false
		a.dashboard.done = true
		return a, nil

	case tea.KeyMsg:
		switch msg.String() {
		case "esc", "q":
			a.screen = ScreenHome
			return a, nil
		case "o":
			if a.dashboard.reportPath != "" {
				_ = bridge.OpenInOS(a.dashboard.reportPath)
			}
		}
	}
	return a, nil
}

func (d *DashboardModel) applyEvent(ev bridge.RunEvent) {
	if ev.Message != "" {
		d.logs = append(d.logs, fmt.Sprintf("[%s] %s", ev.Event, ev.Message))
		if len(d.logs) > 8 {
			d.logs = d.logs[len(d.logs)-8:]
		}
	}

	switch ev.Event {
	case "stage":
		d.stageLabel = ev.Stage
		switch strings.ToLower(ev.Stage) {
		case "leitura":
			d.stageIdx, d.progress = 0, 0.10
		case "preprocessamento":
			d.stageIdx, d.progress = 1, 0.25
		case "qc":
			d.stageIdx, d.progress = 2, 0.35
		case "descritivas":
			d.stageIdx, d.progress = 3, 0.45
		case "modelos":
			d.stageIdx, d.progress = 4, 0.55
		case "relatorio":
			d.stageIdx, d.progress = 5, 0.95
		default:
			if ev.Total > 0 {
				d.progress = float64(ev.Step) / float64(ev.Total)
			}
		}
	case "model_done":
		d.models = append(d.models, bridge.ModelResult{
			Model:   ev.Model,
			Family:  ev.Family,
			BalAcc:  ev.BalAcc,
			CI95Low: ev.CI95Low,
			CI95Hi:  ev.CI95Hi,
			TimeSec: ev.TimeSec,
		})
		if d.progress < 0.92 {
			d.progress += 0.05
			if d.progress > 0.92 {
				d.progress = 0.92
			}
		}
	case "base_done":
		if ev.Report != "" {
			d.reportPath = ev.Report
		}
	case "complete":
		d.running = false
		d.done = true
		d.progress = 1.0
		d.stageIdx = len(pipelineStages) - 1
		if ev.Report != "" {
			d.reportPath = ev.Report
		}
	case "error":
		d.running = false
		d.done = true
		if ev.Error != "" {
			d.errMsg = ev.Error
		} else {
			d.errMsg = ev.Message
		}
	}
}

func (d DashboardModel) View(width int, spin string) string {
	w := minInt(96, width-2)
	statusPill := theme.PillInfo.Render(spin + " EXECUTANDO")
	if d.errMsg != "" {
		statusPill = theme.PillError.Render("ERRO")
	} else if d.done {
		statusPill = theme.PillSuccess.Render("CONCLUÍDO")
	}

	header := theme.HeaderBar.Width(w).Render(
		theme.TitleStyle.Render("◆ EXECUÇÃO DO PIPELINE") + "   " + statusPill,
	)

	// Stepper
	var steps []string
	for i, s := range pipelineStages {
		if i < d.stageIdx || (d.done && d.errMsg == "") {
			steps = append(steps, theme.PillSuccess.Render("✓ "+s))
		} else if i == d.stageIdx && d.running {
			steps = append(steps, theme.PillInfo.Render("▸ "+s))
		} else {
			steps = append(steps, theme.BadgeMuted.Render("  "+s))
		}
	}
	stepper := "  " + strings.Join(steps, " → ")

	// Progress bar
	barW := minInt(60, w-10)
	filled := int(d.progress * float64(barW))
	if filled > barW {
		filled = barW
	}
	bar := lipgloss.NewStyle().Foreground(theme.Cyan).Render(strings.Repeat("█", filled)) +
		lipgloss.NewStyle().Foreground(theme.Border).Render(strings.Repeat("░", barW-filled))
	progLine := fmt.Sprintf("  %s  %3.0f%%  %s", bar, d.progress*100, theme.SubtitleStyle.Render(d.stageLabel))

	// Models table
	var tableLines []string
	tableLines = append(tableLines, theme.TitleStyle.Render("Modelos Avaliados"))
	if len(d.models) == 0 {
		tableLines = append(tableLines, theme.SubtitleStyle.Render("  Aguardando avaliação dos modelos..."))
	} else {
		tableLines = append(tableLines, theme.SubtitleStyle.Render(fmt.Sprintf("  %-22s %-14s %-10s %s", "Modelo", "Família", "Bal. Acc", "Tempo")))
		for _, m := range d.models {
			tableLines = append(tableLines, fmt.Sprintf("  %-22s %-14s %6.2f%%    %.1fs",
				m.Model, m.Family, m.BalAcc*100, m.TimeSec))
		}
	}
	modelsCard := theme.CardStyle.Width(w).Render(strings.Join(tableLines, "\n"))

	// Logs
	logCard := theme.CardStyle.Width(w).Render(
		theme.TitleStyle.Render("Eventos Recentes") + "\n" +
			theme.SubtitleStyle.Render(strings.Join(d.logs, "\n")),
	)

	var footer string
	if d.errMsg != "" {
		footer = "  " + theme.PillError.Render("ERRO: "+d.errMsg)
	} else if d.reportPath != "" {
		footer = "  " + theme.PillSuccess.Render("Relatório: "+d.reportPath) + "  " + theme.Hint("o", "abrir no navegador")
	}

	hints := "  " + strings.Join([]string{
		theme.Hint("o", "abrir relatório"),
		theme.Hint("Esc", "voltar"),
	}, "   ")

	return lipgloss.JoinVertical(lipgloss.Left,
		"", header, "", stepper, "", progLine, "", modelsCard, "", logCard, "", footer, "", hints,
	)
}
