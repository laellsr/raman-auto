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

// ---------------------------------------------------------------- lista de pacotes

// ModelsListModel lista os pacotes de modelos salvos para escolher um e validar dados externos.
type ModelsListModel struct {
	loading bool
	res     *bridge.ModelsResponse
	errMsg  string
	cursor  int
}

type modelsDoneMsg struct {
	res *bridge.ModelsResponse
	err error
}

func (a App) loadModelsCmd() tea.Cmd {
	return func() tea.Msg {
		if a.client == nil {
			return modelsDoneMsg{err: fmt.Errorf("bridge Python não disponível")}
		}
		res, err := a.client.Models("")
		return modelsDoneMsg{res: res, err: err}
	}
}

func (a App) openModels() (App, tea.Cmd) {
	a.models = ModelsListModel{loading: true}
	a.screen = ScreenModels
	return a, a.loadModelsCmd()
}

func (a App) updateModels(msg tea.Msg) (App, tea.Cmd) {
	switch msg := msg.(type) {
	case modelsDoneMsg:
		a.models.loading = false
		a.models.res = msg.res
		if msg.err != nil {
			a.models.errMsg = msg.err.Error()
		}
		return a, nil
	case tea.KeyMsg:
		n := 0
		if a.models.res != nil {
			n = len(a.models.res.Pacotes)
		}
		switch msg.String() {
		case "esc", "q":
			a.screen = ScreenHome
		case "up", "k":
			if a.models.cursor > 0 {
				a.models.cursor--
			}
		case "down", "j":
			if a.models.cursor < n-1 {
				a.models.cursor++
			}
		case "enter":
			if n == 0 {
				return a, nil
			}
			a.validation = ValidationModel{pkg: a.models.res.Pacotes[a.models.cursor]}
			cwd, _ := os.Getwd()
			a.picker = NewPickerModel(cwd, PurposeValidate)
			a.screen = ScreenPicker
		}
	}
	return a, nil
}

func (m ModelsListModel) View(width int, spin string) string {
	w := minInt(96, width-2)
	header := theme.HeaderBar.Width(w).Render(
		theme.TitleStyle.Render("◆ VALIDAR DADOS EXTERNOS") + "\n" +
			theme.SubtitleStyle.Render("1. Escolha o pacote de modelos   2. Escolha a pasta de dados"),
	)
	var body string
	switch {
	case m.loading:
		body = spin + " Procurando pacotes de modelos..."
	case m.errMsg != "":
		body = theme.PillError.Render("ERRO") + " " + m.errMsg
	case m.res == nil || len(m.res.Pacotes) == 0:
		pasta := ""
		if m.res != nil {
			pasta = m.res.Pasta
		}
		body = "Nenhum pacote de modelos em " + pasta + ".\n\n" +
			theme.SubtitleStyle.Render("Gere um no Wizard (opção \"Salvar modelos\") ou com: raman run --dados <pasta> --salvar-modelos")
	default:
		var rows []string
		for i, p := range m.res.Pacotes {
			linha := fmt.Sprintf("%s  %s", p.Nome, theme.SubtitleStyle.Render(p.CriadoEm))
			det := fmt.Sprintf("    base %s | %s | %d modelos: %s", p.Base, strings.Join(p.Classes, " × "), p.NModelos, strings.Join(p.Modelos, ", "))
			if i == m.cursor {
				rows = append(rows, theme.SelectedRow.Render("▸ "+linha)+"\n"+theme.SubtitleStyle.Render(det))
			} else {
				rows = append(rows, "  "+theme.NormalRow.Render(linha)+"\n"+theme.SubtitleStyle.Render(det))
			}
		}
		body = strings.Join(rows, "\n\n")
	}
	hints := "  " + strings.Join([]string{
		theme.Hint("↑/↓", "navegar"),
		theme.Hint("Enter", "usar este pacote"),
		theme.Hint("Esc", "voltar"),
	}, "   ")
	return lipgloss.JoinVertical(lipgloss.Left, "", header, "", theme.ActiveCardStyle.Width(w).Render(body), "", hints)
}

// ---------------------------------------------------------------- painel da validação

// ValidationModel acompanha uma validação externa em andamento.
type ValidationModel struct {
	pkg        bridge.ModelPackage
	dataDir    string
	running    bool
	done       bool
	errMsg     string
	stage      string
	nSpectra   int
	labeled    *bool
	alerts     []string
	rows       []bridge.RunEvent
	reportPath string

	evCh  <-chan bridge.RunEvent
	errCh <-chan error
}

func (a App) startValidation(dataDir string) (App, tea.Cmd) {
	a.validation.dataDir = dataDir
	a.validation.running = true
	a.validation.stage = "Iniciando..."
	a.screen = ScreenValidation
	opts := bridge.ValidateOpts{Package: a.validation.pkg.Pasta, DataDir: dataDir, OutDir: "saidas"}
	return a, func() tea.Msg {
		if a.client == nil {
			return runStreamErrMsg(fmt.Errorf("bridge Python não disponível"))
		}
		evCh, errCh := a.client.ValidateStream(opts)
		return runStartedMsg{evCh: evCh, errCh: errCh}
	}
}

func (a App) updateValidation(msg tea.Msg) (App, tea.Cmd) {
	v := &a.validation
	switch msg := msg.(type) {
	case runStartedMsg:
		v.evCh, v.errCh = msg.evCh, msg.errCh
		return a, waitNextEventCmd(msg.evCh, msg.errCh)
	case runEventMsg:
		ev := bridge.RunEvent(msg)
		switch ev.Event {
		case "stage":
			v.stage = ev.Stage
			if ev.NEspectros > 0 {
				v.nSpectra = ev.NEspectros
			}
			if ev.Rotulado != nil {
				v.labeled = ev.Rotulado
			}
		case "alert":
			v.alerts = append(v.alerts, ev.Alerta)
		case "model_done":
			v.rows = append(v.rows, ev)
		case "complete":
			v.running, v.done = false, true
			v.reportPath = ev.Report
			v.stage = "concluída"
			return a, nil
		case "error":
			v.running, v.done = false, true
			v.errMsg = ev.Error
			return a, nil
		}
		return a, waitNextEventCmd(v.evCh, v.errCh)
	case runStreamErrMsg:
		v.running, v.done = false, true
		if v.errMsg == "" {
			v.errMsg = msg.Error()
		}
		return a, nil
	case runStreamClosedMsg:
		v.running, v.done = false, true
		return a, nil
	case tea.KeyMsg:
		switch msg.String() {
		case "esc", "q":
			a.screen = ScreenHome
		case "o":
			if v.reportPath != "" {
				_ = bridge.OpenInOS(v.reportPath)
			}
		}
	}
	return a, nil
}

func pct(p *float64) string {
	if p == nil {
		return "   —  "
	}
	return fmt.Sprintf("%5.1f%%", *p*100)
}

func (v ValidationModel) View(width int, spin string) string {
	w := minInt(96, width-2)
	status := theme.PillInfo.Render(spin + " VALIDANDO")
	if v.errMsg != "" {
		status = theme.PillError.Render("ERRO")
	} else if v.done {
		status = theme.PillSuccess.Render("CONCLUÍDA")
	}
	header := theme.HeaderBar.Width(w).Render(
		theme.TitleStyle.Render("◆ VALIDAÇÃO EXTERNA") + "   " + status + "\n" +
			theme.SubtitleStyle.Render("Pacote: "+v.pkg.Nome+"   |   Dados: "+v.dataDir),
	)
	info := fmt.Sprintf("Etapa: %s", v.stage)
	if v.nSpectra > 0 {
		info += fmt.Sprintf("   |   Espectros: %d", v.nSpectra)
	}
	if v.labeled != nil {
		if *v.labeled {
			info += "   |   com rótulos (acurácia × CV)"
		} else {
			info += "   |   sem rótulos (só predições)"
		}
	}

	var lines []string
	lines = append(lines, theme.TitleStyle.Render("Modelos"))
	if len(v.rows) == 0 {
		lines = append(lines, theme.SubtitleStyle.Render("  Aguardando predições..."))
	} else if v.rows[0].AbExterna != nil {
		lines = append(lines, theme.SubtitleStyle.Render(fmt.Sprintf("  %-22s %-14s %-9s %-9s %s", "Tarefa", "Modelo", "Externa", "CV", "Diferença")))
		for _, r := range v.rows {
			d := ""
			if r.AbExterna != nil && r.AbCV != nil {
				d = fmt.Sprintf("%+5.1f pp", (*r.AbExterna-*r.AbCV)*100)
			}
			lines = append(lines, fmt.Sprintf("  %-22s %-14s %-9s %-9s %s", r.Tarefa, r.Model, pct(r.AbExterna), pct(r.AbCV), d))
		}
	} else {
		lines = append(lines, theme.SubtitleStyle.Render(fmt.Sprintf("  %-22s %-14s %s", "Tarefa", "Modelo", "Classe prevista")))
		for _, r := range v.rows {
			var parts []string
			for c, p := range r.Previstos {
				parts = append(parts, fmt.Sprintf("%s %.0f%%", c, p*100))
			}
			lines = append(lines, fmt.Sprintf("  %-22s %-14s %s", r.Tarefa, r.Model, strings.Join(parts, ", ")))
		}
	}
	sections := []string{"", header, "", "  " + info, "", theme.CardStyle.Width(w).Render(strings.Join(lines, "\n"))}
	if len(v.alerts) > 0 {
		var al []string
		for _, a := range v.alerts {
			al = append(al, theme.PillWarn.Render("AVISO")+" "+a)
		}
		sections = append(sections, "", theme.CardStyle.Width(w).Render(strings.Join(al, "\n")))
	}
	if v.errMsg != "" {
		sections = append(sections, "", "  "+theme.PillError.Render("ERRO")+" "+v.errMsg)
	} else if v.reportPath != "" {
		sections = append(sections, "", "  "+theme.PillSuccess.Render("Relatório: "+v.reportPath))
	}
	hints := "  " + strings.Join([]string{theme.Hint("o", "abrir relatório"), theme.Hint("Esc", "voltar")}, "   ")
	return lipgloss.JoinVertical(lipgloss.Left, append(sections, "", hints)...)
}
