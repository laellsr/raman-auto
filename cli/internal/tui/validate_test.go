package tui

import (
	"strings"
	"testing"

	tea "github.com/charmbracelet/bubbletea"
	"raman/internal/bridge"
)

func f64(v float64) *float64 { return &v }

func TestValidationFlow(t *testing.T) {
	a := NewApp(nil)
	a, _ = a.openModels()
	if a.screen != ScreenModels {
		t.Fatalf("esperava ScreenModels, veio %v", a.screen)
	}
	res := &bridge.ModelsResponse{Pacotes: []bridge.ModelPackage{
		{Nome: "a_01-01-2026_10h00", Pasta: "/m/a", Base: "a", Classes: []string{"X", "Y"}, NModelos: 2, Modelos: []string{"LDA", "SVM-RBF"}},
		{Nome: "b_02-01-2026_10h00", Pasta: "/m/b", Base: "b"},
	}}
	a, _ = a.updateModels(modelsDoneMsg{res: res})
	if !strings.Contains(a.models.View(100, ""), "a_01-01-2026_10h00") {
		t.Fatal("lista de pacotes não mostra o nome do pacote")
	}
	a, _ = a.updateModels(tea.KeyMsg{Type: tea.KeyDown})
	a, _ = a.updateModels(tea.KeyMsg{Type: tea.KeyEnter})
	if a.screen != ScreenPicker || a.picker.purpose != PurposeValidate || a.validation.pkg.Pasta != "/m/b" {
		t.Fatalf("esperava picker de validação com o 2º pacote; screen=%v pkg=%q", a.screen, a.validation.pkg.Pasta)
	}
	// Esc no picker volta para a lista de pacotes
	a2, _ := a.updatePicker(tea.KeyMsg{Type: tea.KeyEsc})
	if a2.screen != ScreenModels {
		t.Fatalf("Esc no picker de validação deveria voltar à lista de pacotes")
	}

	a, _ = a.startValidation("/dados/ext")
	if a.screen != ScreenValidation || !a.validation.running {
		t.Fatal("validação não iniciou")
	}
	rot := true
	for _, ev := range []bridge.RunEvent{
		{Event: "stage", Stage: "preprocessamento", NEspectros: 48, Rotulado: &rot},
		{Event: "alert", Alerta: "dados diferentes"},
		{Event: "model_done", Tarefa: "X × Y", Model: "LDA", AbExterna: f64(0.8), AbCV: f64(1.0)},
		{Event: "complete", Report: "/s/relatorio.html"},
	} {
		a, _ = a.updateValidation(runEventMsg(ev))
	}
	v := a.validation.View(110, "")
	for _, want := range []string{"LDA", "80.0%", "-20.0 pp", "dados diferentes", "relatorio.html", "CONCLUÍDA"} {
		if !strings.Contains(v, want) {
			t.Errorf("painel da validação não contém %q", want)
		}
	}
}

func TestValidateOptsArgs(t *testing.T) {
	got := strings.Join(bridge.ValidateOpts{Package: "ultimo", DataDir: "d", Models: "LDA,PLS-DA"}.BuildArgs(), " ")
	if got != "validate --modelos ultimo --dados d --modelos-usar LDA,PLS-DA" {
		t.Fatalf("args inesperados: %s", got)
	}
	if !strings.Contains(strings.Join(bridge.RunOpts{DataDir: "d", SaveModels: "modelos"}.BuildArgs(), " "), "--salvar-modelos modelos") {
		t.Fatal("RunOpts não passa --salvar-modelos")
	}
}
