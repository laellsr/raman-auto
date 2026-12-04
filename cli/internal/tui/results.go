package tui

import (
	"fmt"
	"path/filepath"
	"strings"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"
	"raman/internal/bridge"
	"raman/internal/plot"
	"raman/internal/theme"
)

type ResultsModel struct {
	loading   bool
	res       *bridge.ResultsResponse
	errMsg    string
	runIdx    int
	figIdx    int
	figOffset int
}

func NewResultsModel() ResultsModel {
	return ResultsModel{loading: true}
}

type resultsDoneMsg struct {
	res *bridge.ResultsResponse
	err error
}

func (a App) loadResultsCmd(outDir string) tea.Cmd {
	return func() tea.Msg {
		if a.client == nil {
			return resultsDoneMsg{err: fmt.Errorf("bridge Python não disponível")}
		}
		res, err := a.client.Results(outDir)
		return resultsDoneMsg{res: res, err: err}
	}
}

func (a App) updateResults(msg tea.Msg) (App, tea.Cmd) {
	switch msg := msg.(type) {
	case resultsDoneMsg:
		a.results.loading = false
		a.results.res = msg.res
		if msg.err != nil {
			a.results.errMsg = msg.err.Error()
		}
		return a, nil

	case tea.KeyMsg:
		switch msg.String() {
		case "esc", "q":
			a.screen = ScreenHome
			return a, nil
		case "left", "h":
			if a.results.runIdx > 0 {
				a.results.runIdx--
				a.results.figIdx = 0
				a.results.figOffset = 0
			}
		case "right", "l":
			if a.results.res != nil && a.results.runIdx < len(a.results.res.Bases)-1 {
				a.results.runIdx++
				a.results.figIdx = 0
				a.results.figOffset = 0
			}
		case "up", "k":
			if a.results.figIdx > 0 {
				a.results.figIdx--
				if a.results.figIdx < a.results.figOffset {
					a.results.figOffset = a.results.figIdx
				}
			}
		case "down", "j":
			if a.results.res != nil && a.results.runIdx < len(a.results.res.Bases) {
				figs := a.results.res.Bases[a.results.runIdx].Figuras
				if a.results.figIdx < len(figs)-1 {
					a.results.figIdx++
					if a.results.figIdx >= a.results.figOffset+8 {
						a.results.figOffset = a.results.figIdx - 7
					}
				}
			}
		case "o":
			if a.results.res != nil && a.results.runIdx < len(a.results.res.Bases) {
				run := a.results.res.Bases[a.results.runIdx]
				if run.RelatorioHTML != "" {
					_ = bridge.OpenInOS(run.RelatorioHTML)
				}
			}
		case "enter":
			if a.results.res != nil && a.results.runIdx < len(a.results.res.Bases) {
				figs := a.results.res.Bases[a.results.runIdx].Figuras
				if len(figs) > 0 && a.results.figIdx < len(figs) {
					_ = bridge.OpenInOS(figs[a.results.figIdx].Caminho)
				}
			}
		}
	}
	return a, nil
}

func (r ResultsModel) View(width int, spin string) string {
	w := minInt(96, width-2)
	header := theme.HeaderBar.Width(w).Render(
		theme.TitleStyle.Render("◆ RESULTADOS & GRÁFICOS"),
	)

	if r.loading {
		return lipgloss.JoinVertical(lipgloss.Left, "", header, "",
			theme.CardStyle.Width(w).Render(spin+" Carregando experimentos concluídos..."))
	}
	if r.errMsg != "" {
		return lipgloss.JoinVertical(lipgloss.Left, "", header, "",
			theme.CardStyle.Width(w).Render(theme.PillError.Render("ERRO")+" "+r.errMsg), "", "  "+theme.Hint("Esc", "voltar"))
	}
	if r.res == nil || len(r.res.Bases) == 0 {
		parts := []string{"", header, "", theme.CardStyle.Width(w).Render("Nenhum experimento encontrado em saidas/.")}
		if r.res != nil && len(r.res.Validacoes) > 0 {
			parts = append(parts, "", validationsCard(r.res.Validacoes, w))
		}
		return lipgloss.JoinVertical(lipgloss.Left, append(parts, "", "  "+theme.Hint("Esc", "voltar"))...)
	}

	run := r.res.Bases[r.runIdx]
	runHeader := fmt.Sprintf("Experimento (%d/%d): %s   %s",
		r.runIdx+1, len(r.res.Bases),
		theme.SelectedRow.Render(run.Nome),
		theme.SubtitleStyle.Render(run.ExecutadoEm),
	)

	// Leaderboard bar chart
	var bars []plot.BarItem
	for i, m := range run.Resultados {
		if i >= 8 {
			break
		}
		lbl := m.Model
		if m.Tarefa != "" {
			lbl = m.Model + " (" + m.Tarefa + ")"
		}
		bars = append(bars, plot.BarItem{
			Label: lbl,
			Value: m.BalAcc,
			Extra: fmt.Sprintf("%.2f%% (IC95: %.1f–%.1f%%) [%s]", m.BalAcc*100, m.CI95Low*100, m.CI95Hi*100, m.Family),
			Color: theme.SeriesColors[i%len(theme.SeriesColors)],
		})
	}
	chartCard := theme.CardStyle.Width(w).Render(
		theme.TitleStyle.Render("Ranking de Modelos (Balanced Accuracy)") + "\n\n" +
			plot.HorizontalBars(bars, 24),
	)

	// Figures list
	var figLines []string
	figLines = append(figLines, theme.TitleStyle.Render("Figuras Geradas"))
	if len(run.Figuras) == 0 {
		figLines = append(figLines, theme.SubtitleStyle.Render("  Nenhuma figura PNG encontrada."))
	} else {
		end := minInt(len(run.Figuras), r.figOffset+8)
		for i := r.figOffset; i < end; i++ {
			f := run.Figuras[i]
			name := f.Nome
			if name == "" {
				name = filepath.Base(f.Caminho)
			}
			if i == r.figIdx {
				figLines = append(figLines, theme.SelectedRow.Render("▸ "+name))
			} else {
				figLines = append(figLines, "  "+theme.NormalRow.Render(name))
			}
		}
	}
	figCard := theme.CardStyle.Width(w).Render(strings.Join(figLines, "\n"))

	hints := "  " + strings.Join([]string{
		theme.Hint("←/→", "trocar experimento"),
		theme.Hint("↑/↓", "selecionar figura"),
		theme.Hint("Enter", "abrir figura"),
		theme.Hint("o", "abrir relatorio.html"),
		theme.Hint("Esc", "voltar"),
	}, "   ")

	parts := []string{"", header, "", "  " + runHeader, "", chartCard, "", figCard}
	if len(r.res.Validacoes) > 0 {
		parts = append(parts, "", validationsCard(r.res.Validacoes, w))
	}
	return lipgloss.JoinVertical(lipgloss.Left, append(parts, "", hints)...)
}

// validationsCard resume as validações externas encontradas em saidas/ (melhor modelo de cada uma).
func validationsCard(vs []bridge.ValidationSummary, w int) string {
	lines := []string{theme.TitleStyle.Render(fmt.Sprintf("Validações Externas (%d)", len(vs)))}
	for i, v := range vs {
		if i >= 6 {
			lines = append(lines, theme.SubtitleStyle.Render(fmt.Sprintf("  ... e mais %d", len(vs)-i)))
			break
		}
		resumo := "sem rótulos (só predições)"
		var melhor *bridge.ValidationMetric
		for j := range v.Metricas {
			m := &v.Metricas[j]
			if m.AbExterna != nil && (melhor == nil || *m.AbExterna > *melhor.AbExterna) {
				melhor = m
			}
		}
		if melhor != nil {
			resumo = fmt.Sprintf("melhor: %s %.1f%%", melhor.Model, *melhor.AbExterna*100)
			if melhor.AbCV != nil {
				resumo += fmt.Sprintf(" (CV %.1f%%)", *melhor.AbCV*100)
			}
		}
		aviso := ""
		if len(v.Alertas) > 0 {
			aviso = " " + theme.PillWarn.Render("AVISO")
		}
		lines = append(lines, fmt.Sprintf("  %s  %s%s", theme.NormalRow.Render(v.Nome), theme.SubtitleStyle.Render("pacote "+v.PacoteBase+" | "+resumo), aviso))
	}
	return theme.CardStyle.Width(w).Render(strings.Join(lines, "\n"))
}
