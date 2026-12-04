package tui

import (
	"os"
	"path/filepath"
	"sort"
	"strings"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"
	"raman/internal/theme"
)

type PickerEntry struct {
	Name  string
	Path  string
	IsDir bool
	Badge string
}

type PickerModel struct {
	cwd     string
	purpose PickerPurpose
	entries []PickerEntry
	cursor  int
	offset  int
	errMsg  string
}

func NewPickerModel(startDir string, purpose PickerPurpose) PickerModel {
	p := PickerModel{
		cwd:     absPath(startDir),
		purpose: purpose,
	}
	p.loadDir()
	return p
}

func (p *PickerModel) loadDir() {
	p.entries = nil
	p.cursor = 0
	p.offset = 0
	p.errMsg = ""

	parent := filepath.Dir(p.cwd)
	if parent != p.cwd {
		p.entries = append(p.entries, PickerEntry{
			Name:  "..",
			Path:  parent,
			IsDir: true,
			Badge: "subir",
		})
	}

	items, err := os.ReadDir(p.cwd)
	if err != nil {
		p.errMsg = err.Error()
		return
	}

	var dirs, files []PickerEntry
	for _, it := range items {
		name := it.Name()
		if strings.HasPrefix(name, ".") {
			continue
		}
		full := filepath.Join(p.cwd, name)
		if it.IsDir() {
			badge := classifyFolder(full)
			dirs = append(dirs, PickerEntry{Name: name + "/", Path: full, IsDir: true, Badge: badge})
		} else {
			ext := strings.ToLower(filepath.Ext(name))
			if ext == ".yaml" || ext == ".yml" || ext == ".csv" || ext == ".txt" || ext == ".dat" || ext == ".asc" {
				files = append(files, PickerEntry{Name: name, Path: full, IsDir: false, Badge: strings.TrimPrefix(ext, ".")})
			}
		}
	}
	sort.Slice(dirs, func(i, j int) bool { return dirs[i].Name < dirs[j].Name })
	sort.Slice(files, func(i, j int) bool { return files[i].Name < files[j].Name })
	p.entries = append(p.entries, dirs...)
	p.entries = append(p.entries, files...)
}

func classifyFolder(dir string) string {
	sub, err := os.ReadDir(dir)
	if err != nil {
		return ""
	}
	classDirs := 0
	hasSpectra := false
	for _, s := range sub {
		if s.IsDir() && !strings.HasPrefix(s.Name(), ".") {
			classDirs++
		}
		ext := strings.ToLower(filepath.Ext(s.Name()))
		if ext == ".txt" || ext == ".csv" || ext == ".dat" || ext == ".asc" {
			hasSpectra = true
		}
	}
	if classDirs >= 2 {
		return "dataset"
	}
	if hasSpectra {
		return "espectros"
	}
	return ""
}

func (a App) updatePicker(msg tea.Msg) (App, tea.Cmd) {
	switch msg := msg.(type) {
	case tea.KeyMsg:
		switch msg.String() {
		case "esc", "q":
			if a.picker.purpose == PurposeValidate {
				a.screen = ScreenModels
			} else {
				a.screen = ScreenHome
			}
			return a, nil
		case "up", "k":
			if a.picker.cursor > 0 {
				a.picker.cursor--
				if a.picker.cursor < a.picker.offset {
					a.picker.offset = a.picker.cursor
				}
			}
		case "down", "j":
			if a.picker.cursor < len(a.picker.entries)-1 {
				a.picker.cursor++
				if a.picker.cursor >= a.picker.offset+14 {
					a.picker.offset++
				}
			}
		case "s":
			// Select current directory
			return a.selectPickerTarget(a.picker.cwd, true)
		case "enter":
			if len(a.picker.entries) == 0 {
				return a, nil
			}
			ent := a.picker.entries[a.picker.cursor]
			if ent.IsDir {
				a.picker.cwd = ent.Path
				a.picker.loadDir()
				return a, nil
			}
			return a.selectPickerTarget(ent.Path, false)
		}
	}
	return a, nil
}

func (a App) selectPickerTarget(path string, isDir bool) (App, tea.Cmd) {
	switch a.picker.purpose {
	case PurposeWizard:
		a.wizard = NewWizardModel(path, !isDir)
		a.screen = ScreenWizard
		if isDir {
			return a, a.inspectDirCmd(path, "")
		}
		return a, nil
	case PurposeValidate:
		if !isDir {
			path = filepath.Dir(path)
		}
		return a.startValidation(path)
	case PurposePlotter:
		if !isDir {
			a.plotter = NewPlotterModelForFile(filepath.Dir(path), filepath.Base(path))
		} else {
			a.plotter = NewPlotterModel(path)
		}
		a.screen = ScreenPlotter
		return a, a.loadPreviewCmd(a.plotter.opts())
	}
	return a, nil
}

func (p PickerModel) View(width int) string {
	w := minInt(96, width-2)
	title := "Selecionar Pasta de Espectros ou Config YAML"
	if p.purpose == PurposePlotter {
		title = "Selecionar Pasta de Espectros para Plotagem"
	} else if p.purpose == PurposeValidate {
		title = "Selecionar Pasta de Dados Externos (s = validar esta pasta)"
	}

	header := theme.HeaderBar.Width(w).Render(
		theme.TitleStyle.Render("◆ "+title) + "\n" +
			theme.SubtitleStyle.Render(p.cwd),
	)

	var rows []string
	maxShow := 14
	end := minInt(len(p.entries), p.offset+maxShow)
	for i := p.offset; i < end; i++ {
		e := p.entries[i]
		prefix := "  "
		name := theme.NormalRow.Render(e.Name)
		if i == p.cursor {
			prefix = theme.SelectedRow.Render("▸ ")
			name = theme.SelectedRow.Render(e.Name)
		}
		badge := ""
		if e.Badge == "dataset" {
			badge = " " + theme.PillSuccess.Render("DATASET")
		} else if e.Badge == "espectros" {
			badge = " " + theme.PillInfo.Render("ESPECTROS")
		} else if e.Badge == "yaml" || e.Badge == "yml" {
			badge = " " + theme.PillViolet.Render("YAML")
		} else if e.Badge != "" {
			badge = " " + theme.BadgeMuted.Render(e.Badge)
		}
		rows = append(rows, prefix+name+badge)
	}
	if len(rows) == 0 {
		rows = append(rows, theme.SubtitleStyle.Render("  (pasta vazia ou sem arquivos compatíveis)"))
	}

	card := theme.ActiveCardStyle.Width(w).Render(strings.Join(rows, "\n"))

	hints := "  " + strings.Join([]string{
		theme.Hint("↑/↓", "navegar"),
		theme.Hint("Enter", "abrir pasta / selecionar arquivo"),
		theme.Hint("s", "selecionar esta pasta"),
		theme.Hint("Esc", "voltar"),
	}, "   ")

	return lipgloss.JoinVertical(lipgloss.Left, "", header, "", card, "", hints)
}
