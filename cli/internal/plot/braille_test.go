package plot

import (
	"strings"
	"testing"

	"raman/internal/theme"
)

func TestBrailleSpectrumRendersBrailleAndLegend(t *testing.T) {
	wavenumbers := []float64{400, 600, 800, 1000, 1200, 1400, 1600, 1800}
	series := []Series{
		{
			Name:   "Controle",
			Values: []float64{0.1, 0.3, 0.8, 0.5, 0.2, 0.9, 0.4, 0.1},
			Color:  theme.SeriesColors[0],
		},
		{
			Name:   "Tratado",
			Values: []float64{0.2, 0.4, 0.6, 0.7, 0.3, 0.5, 0.2, 0.1},
			Color:  theme.SeriesColors[1],
		},
	}

	out := BrailleSpectrum(wavenumbers, series, 50, 10)
	if !strings.Contains(out, "cm⁻¹") {
		t.Fatalf("expected X-axis cm⁻¹ label in output")
	}
	if !strings.Contains(out, "Controle") || !strings.Contains(out, "Tratado") {
		t.Fatalf("expected legend labels in output")
	}
	hasBraille := false
	for _, r := range out {
		if r >= 0x2800 && r <= 0x28FF {
			hasBraille = true
			break
		}
	}
	if !hasBraille {
		t.Fatalf("expected Unicode Braille characters in output")
	}
}

func TestHorizontalBars(t *testing.T) {
	items := []BarItem{
		{Label: "PLS-DA", Value: 0.92, Extra: "92.0%", Color: theme.Cyan},
		{Label: "RandomForest", Value: 0.85, Extra: "85.0%", Color: theme.Emerald},
	}
	out := HorizontalBars(items, 20)
	if !strings.Contains(out, "PLS-DA") || !strings.Contains(out, "92.0%") {
		t.Fatalf("unexpected HorizontalBars output: %s", out)
	}
}
