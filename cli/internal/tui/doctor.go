package tui

import (
	"fmt"
	"sort"
	"strings"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"
	"raman/internal/bridge"
	"raman/internal/theme"
)

type DoctorModel struct {
	loading bool
	doc     *bridge.DoctorResponse
	errMsg  string
}

func NewDoctorModel() DoctorModel {
	return DoctorModel{loading: true}
}

type doctorDoneMsg struct {
	doc *bridge.DoctorResponse
	err error
}

func (a App) loadDoctorCmd() tea.Cmd {
	return func() tea.Msg {
		if a.client == nil {
			return doctorDoneMsg{err: fmt.Errorf("bridge Python não disponível")}
		}
		doc, err := a.client.Doctor()
		return doctorDoneMsg{doc: doc, err: err}
	}
}

func (a App) updateDoctor(msg tea.Msg) (App, tea.Cmd) {
	switch msg := msg.(type) {
	case doctorDoneMsg:
		a.doctor.loading = false
		a.doctor.doc = msg.doc
		if msg.err != nil {
			a.doctor.errMsg = msg.err.Error()
		}
		return a, nil
	case tea.KeyMsg:
		switch msg.String() {
		case "esc", "q":
			a.screen = ScreenHome
			return a, nil
		}
	}
	return a, nil
}

func (d DoctorModel) View(width int, spin string) string {
	w := minInt(96, width-2)
	header := theme.HeaderBar.Width(w).Render(
		theme.TitleStyle.Render("◆ DIAGNÓSTICO DO AMBIENTE"),
	)

	if d.loading {
		return lipgloss.JoinVertical(lipgloss.Left, "", header, "",
			theme.CardStyle.Width(w).Render(spin+" Verificando Python, GPU e pacotes..."))
	}
	if d.errMsg != "" {
		return lipgloss.JoinVertical(lipgloss.Left, "", header, "",
			theme.CardStyle.Width(w).Render(theme.PillError.Render("ERRO")+" "+d.errMsg))
	}

	doc := d.doc
	if doc == nil {
		return lipgloss.JoinVertical(lipgloss.Left, "", header, "",
			theme.CardStyle.Width(w).Render("Nenhum dado de diagnóstico disponível."), "", "  "+theme.Hint("Esc", "voltar"))
	}
	gpuText := "Não disponível (CPU)"
	if doc.CudaAvailable {
		gpuText = doc.GPUName
		if gpuText == "" {
			gpuText = "CUDA disponível"
		}
	}

	var pkgNames []string
	for k := range doc.Packages {
		pkgNames = append(pkgNames, k)
	}
	sort.Strings(pkgNames)
	var pkgLines []string
	for _, k := range pkgNames {
		pkgLines = append(pkgLines, fmt.Sprintf("  %-18s %s", k, theme.SubtitleStyle.Render(doc.Packages[k])))
	}

	info := fmt.Sprintf("Python: %s\nGPU:    %s", doc.Python, gpuText)
	card := theme.CardStyle.Width(w).Render(
		theme.NormalRow.Render(info) + "\n\n" +
			theme.TitleStyle.Render("Pacotes Científicos") + "\n" +
			strings.Join(pkgLines, "\n"),
	)

	hints := "  " + theme.Hint("Esc", "voltar")
	return lipgloss.JoinVertical(lipgloss.Left, "", header, "", card, "", hints)
}
