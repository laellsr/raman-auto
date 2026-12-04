package tui

import (
	"fmt"
	"strings"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"
	"raman/internal/bridge"
	"raman/internal/plot"
	"raman/internal/theme"
)

type PlotterModel struct {
	dataDir      string
	mode         string // "means" or "single"
	preprocessed bool
	showBaseline bool
	fileIdx      int
	initialFile  string
	files        []string
	loading      bool
	preview      *bridge.PreviewResponse
	errMsg       string
	statusMsg    string
}

func NewPlotterModel(dataDir string) PlotterModel {
	return PlotterModel{
		dataDir:      dataDir,
		mode:         "means",
		preprocessed: true,
		loading:      true,
	}
}

func NewPlotterModelForFile(dataDir, filename string) PlotterModel {
	return PlotterModel{
		dataDir:      dataDir,
		mode:         "single",
		initialFile:  filename,
		preprocessed: true,
		loading:      true,
	}
}

func (p PlotterModel) opts() bridge.PreviewOpts {
	file := ""
	if p.mode == "single" {
		if len(p.files) > 0 && p.fileIdx < len(p.files) {
			file = p.files[p.fileIdx]
		} else if p.initialFile != "" {
			file = p.initialFile
		}
	}
	return bridge.PreviewOpts{
		DataDir:      p.dataDir,
		Mode:         p.mode,
		File:         file,
		Preprocessed: p.preprocessed,
	}
}

type previewDoneMsg struct {
	res     *bridge.PreviewResponse
	err     error
	openPNG bool
}

func (a App) loadPreviewCmd(opts bridge.PreviewOpts) tea.Cmd {
	return func() tea.Msg {
		if a.client == nil {
			return previewDoneMsg{err: fmt.Errorf("bridge Python não disponível")}
		}
		res, err := a.client.Preview(opts)
		return previewDoneMsg{res: res, err: err, openPNG: opts.SavePNG}
	}
}

func (a App) updatePlotter(msg tea.Msg) (App, tea.Cmd) {
	switch msg := msg.(type) {
	case previewDoneMsg:
		a.plotter.loading = false
		if msg.err != nil {
			a.plotter.errMsg = msg.err.Error()
			return a, nil
		}
		a.plotter.errMsg = ""
		a.plotter.preview = msg.res
		if msg.res != nil && len(msg.res.Files) > 0 {
			a.plotter.files = msg.res.Files
			if a.plotter.initialFile != "" {
				for i, f := range a.plotter.files {
					if f == a.plotter.initialFile || strings.HasSuffix(f, a.plotter.initialFile) {
						a.plotter.fileIdx = i
						break
					}
				}
				a.plotter.initialFile = ""
			}
		}
		if msg.openPNG && msg.res != nil && msg.res.PNGPath != "" {
			_ = bridge.OpenInOS(msg.res.PNGPath)
			a.plotter.statusMsg = "PNG aberto: " + msg.res.PNGPath
		}
		return a, nil

	case tea.KeyMsg:
		switch msg.String() {
		case "esc", "q":
			a.screen = ScreenHome
			return a, nil
		case "t":
			a.plotter.preprocessed = !a.plotter.preprocessed
			a.plotter.loading = true
			return a, a.loadPreviewCmd(a.plotter.opts())
		case "b":
			a.plotter.showBaseline = !a.plotter.showBaseline
			return a, nil
		case "m":
			if a.plotter.mode == "means" {
				a.plotter.mode = "single"
			} else {
				a.plotter.mode = "means"
			}
			a.plotter.loading = true
			return a, a.loadPreviewCmd(a.plotter.opts())
		case "n":
			if a.plotter.mode == "single" && len(a.plotter.files) > 0 {
				a.plotter.fileIdx = (a.plotter.fileIdx + 1) % len(a.plotter.files)
				a.plotter.loading = true
				return a, a.loadPreviewCmd(a.plotter.opts())
			}
		case "p":
			if a.plotter.mode == "single" && len(a.plotter.files) > 0 {
				a.plotter.fileIdx = (a.plotter.fileIdx - 1 + len(a.plotter.files)) % len(a.plotter.files)
				a.plotter.loading = true
				return a, a.loadPreviewCmd(a.plotter.opts())
			}
		case "o":
			opts := a.plotter.opts()
			opts.SavePNG = true
			a.plotter.loading = true
			return a, a.loadPreviewCmd(opts)
		}
	}
	return a, nil
}

func (p PlotterModel) View(width, height int, spin string) string {
	w := minInt(100, width-2)
	modeBadge := theme.PillInfo.Render("MÉDIAS POR CLASSE")
	if p.mode == "single" {
		lbl := "ESPECTRO INDIVIDUAL"
		if len(p.files) > 0 && p.fileIdx < len(p.files) {
			lbl = fmt.Sprintf("[%d/%d] %s", p.fileIdx+1, len(p.files), p.files[p.fileIdx])
		}
		modeBadge = theme.PillViolet.Render(lbl)
	}
	procBadge := theme.BadgeMuted.Render("BRUTO")
	if p.preprocessed {
		procBadge = theme.PillSuccess.Render("PRÉ-PROCESSADO")
	}

	header := theme.HeaderBar.Width(w).Render(
		theme.TitleStyle.Render("◆ EXPLORADOR ESPECTRAL RAMAN") + "   " + modeBadge + " " + procBadge,
	)

	var body string
	if p.loading {
		body = theme.CardStyle.Width(w).Render(spin + " Carregando espectros...")
	} else if p.errMsg != "" {
		body = theme.CardStyle.Width(w).Render(theme.PillError.Render("ERRO") + " " + p.errMsg)
	} else if p.preview != nil {
		var series []plot.Series
		for i, s := range p.preview.Series {
			if !p.showBaseline && s.Kind == "baseline" {
				continue
			}
			col := theme.SeriesColors[i%len(theme.SeriesColors)]
			if s.Kind == "baseline" {
				col = theme.Amber
			}
			series = append(series, plot.Series{
				Name:   s.Name,
				Values: s.Y,
				Color:  col,
			})
		}
		plotH := maxInt(10, height-14)
		plotW := maxInt(40, w-6)
		canvas := plot.BrailleSpectrum(p.preview.WN, series, plotW, plotH)
		body = theme.ActiveCardStyle.Width(w).Render(canvas)
	}

	status := ""
	if p.statusMsg != "" {
		status = "  " + theme.PillSuccess.Render(p.statusMsg)
	}

	hintList := []string{
		theme.Hint("t", "bruto/pré-proc"),
		theme.Hint("b", "linha de base"),
		theme.Hint("m", "médias/individual"),
	}
	if p.mode == "single" {
		hintList = append(hintList, theme.Hint("n/p", "próx/ant"))
	}
	hintList = append(hintList, theme.Hint("o", "abrir PNG"), theme.Hint("Esc", "voltar"))
	hints := "  " + strings.Join(hintList, "   ")

	return lipgloss.JoinVertical(lipgloss.Left, "", header, "", body, status, "", hints)
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}
