package plot

import (
	"fmt"
	"math"
	"strings"

	"github.com/charmbracelet/lipgloss"
	"raman/internal/theme"
)

// Braille dot bitmask per (dx, dy) inside a 2x4 cell:
// (0,0)=0x01, (0,1)=0x02, (0,2)=0x04, (0,3)=0x40
// (1,0)=0x08, (1,1)=0x10, (1,2)=0x20, (1,3)=0x80
var brailleBits = [4][2]rune{
	{0x01, 0x08},
	{0x02, 0x10},
	{0x04, 0x20},
	{0x40, 0x80},
}

// Series represents a single curve to plot on the Braille canvas.
type Series struct {
	Name   string
	Values []float64
	Color  lipgloss.AdaptiveColor
}

// BrailleSpectrum renders a multi-series Raman spectrum using Unicode Braille characters.
func BrailleSpectrum(wavenumbers []float64, series []Series, widthCells, heightCells int) string {
	if widthCells < 20 {
		widthCells = 20
	}
	if heightCells < 6 {
		heightCells = 6
	}
	if len(wavenumbers) == 0 || len(series) == 0 {
		return theme.SubtitleStyle.Render("  Sem dados espectrais para plotar.")
	}

	// Reserve left margin for Y-axis labels (8 chars)
	yLabelWidth := 8
	plotCellsW := widthCells - yLabelWidth
	if plotCellsW < 10 {
		plotCellsW = 10
	}
	plotCellsH := heightCells

	pxW := plotCellsW * 2
	pxH := plotCellsH * 4

	// Compute global min/max
	minY, maxY := math.Inf(1), math.Inf(-1)
	for _, s := range series {
		for _, v := range s.Values {
			if math.IsNaN(v) || math.IsInf(v, 0) {
				continue
			}
			if v < minY {
				minY = v
			}
			if v > maxY {
				maxY = v
			}
		}
	}
	if math.IsInf(minY, 1) || math.IsInf(maxY, -1) {
		return theme.SubtitleStyle.Render("  Valores espectrais inválidos.")
	}
	if maxY == minY {
		maxY = minY + 1.0
	}

	minX, maxX := wavenumbers[0], wavenumbers[len(wavenumbers)-1]
	if maxX == minX {
		maxX = minX + 1.0
	}

	// Grid of braille runes and color index (-1 = empty)
	grid := make([][]rune, plotCellsH)
	colorGrid := make([][]int, plotCellsH)
	for r := 0; r < plotCellsH; r++ {
		grid[r] = make([]rune, plotCellsW)
		colorGrid[r] = make([]int, plotCellsW)
		for c := 0; c < plotCellsW; c++ {
			colorGrid[r][c] = -1
		}
	}

	setPixel := func(px, py, sIdx int) {
		if px < 0 || px >= pxW || py < 0 || py >= pxH {
			return
		}
		cx := px / 2
		cy := py / 4
		dx := px % 2
		dy := py % 4
		grid[cy][cx] |= brailleBits[dy][dx]
		colorGrid[cy][cx] = sIdx
	}

	drawLine := func(x0, y0, x1, y1, sIdx int) {
		dx := int(math.Abs(float64(x1 - x0)))
		dy := -int(math.Abs(float64(y1 - y0)))
		sx := -1
		if x0 < x1 {
			sx = 1
		}
		sy := -1
		if y0 < y1 {
			sy = 1
		}
		err := dx + dy
		for {
			setPixel(x0, y0, sIdx)
			if x0 == x1 && y0 == y1 {
				break
			}
			e2 := 2 * err
			if e2 >= dy {
				err += dy
				x0 += sx
			}
			if e2 <= dx {
				err += dx
				y0 += sy
			}
		}
	}

	// Plot each series
	for sIdx, s := range series {
		n := len(s.Values)
		if len(wavenumbers) < n {
			n = len(wavenumbers)
		}
		if n == 0 {
			continue
		}
		prevPX, prevPY := -1, -1
		for i := 0; i < n; i++ {
			v := s.Values[i]
			if math.IsNaN(v) || math.IsInf(v, 0) {
				prevPX = -1
				continue
			}
			nx := (wavenumbers[i] - minX) / (maxX - minX)
			ny := (v - minY) / (maxY - minY)
			px := int(math.Round(nx * float64(pxW-1)))
			py := (pxH - 1) - int(math.Round(ny*float64(pxH-1)))
			if prevPX >= 0 {
				drawLine(prevPX, prevPY, px, py, sIdx)
			} else {
				setPixel(px, py, sIdx)
			}
			prevPX, prevPY = px, py
		}
	}

	// Render rows with Y-axis ticks
	var sb strings.Builder
	axisStyle := lipgloss.NewStyle().Foreground(theme.TextDim)

	for r := 0; r < plotCellsH; r++ {
		var yLabel string
		if r == 0 {
			yLabel = fmt.Sprintf("%6.2g ┤", maxY)
		} else if r == plotCellsH/2 {
			midY := (maxY + minY) / 2
			yLabel = fmt.Sprintf("%6.2g ┤", midY)
		} else if r == plotCellsH-1 {
			yLabel = fmt.Sprintf("%6.2g ┤", minY)
		} else {
			yLabel = "       │"
		}
		sb.WriteString(axisStyle.Render(yLabel))

		for c := 0; c < plotCellsW; c++ {
			mask := grid[r][c]
			if mask == 0 {
				sb.WriteRune(' ')
				continue
			}
			ch := string(rune(0x2800 + mask))
			sIdx := colorGrid[r][c]
			if sIdx >= 0 && sIdx < len(series) {
				st := lipgloss.NewStyle().Foreground(series[sIdx].Color)
				sb.WriteString(st.Render(ch))
			} else {
				sb.WriteString(ch)
			}
		}
		sb.WriteByte('\n')
	}

	// X-axis line
	sb.WriteString(axisStyle.Render("       └" + strings.Repeat("─", plotCellsW)))
	sb.WriteByte('\n')

	// X-axis ticks (Raman shift cm-1)
	leftLbl := fmt.Sprintf("%.0f", minX)
	midLbl := fmt.Sprintf("%.0f cm⁻¹", (minX+maxX)/2)
	rightLbl := fmt.Sprintf("%.0f", maxX)
	padLeft := (plotCellsW - len(leftLbl) - len(midLbl) - len(rightLbl)) / 2
	if padLeft < 1 {
		padLeft = 1
	}
	padRight := plotCellsW - len(leftLbl) - len(midLbl) - len(rightLbl) - padLeft
	if padRight < 1 {
		padRight = 1
	}
	xTicks := "        " + leftLbl + strings.Repeat(" ", padLeft) + midLbl + strings.Repeat(" ", padRight) + rightLbl
	sb.WriteString(axisStyle.Render(xTicks))
	sb.WriteByte('\n')

	// Legend
	var legendParts []string
	for _, s := range series {
		swatch := lipgloss.NewStyle().Foreground(s.Color).Bold(true).Render("━━")
		legendParts = append(legendParts, swatch+" "+theme.NormalRow.Render(s.Name))
	}
	sb.WriteString("        " + strings.Join(legendParts, "   "))

	return sb.String()
}

// BarItem represents a row in a horizontal bar chart.
type BarItem struct {
	Label   string
	Value   float64 // 0.0 to 1.0
	Extra   string
	Color   lipgloss.AdaptiveColor
}

// HorizontalBars renders a crisp horizontal bar chart for model accuracies.
func HorizontalBars(items []BarItem, barWidth int) string {
	if len(items) == 0 {
		return ""
	}
	if barWidth < 10 {
		barWidth = 10
	}
	maxLabel := 0
	for _, it := range items {
		if len(it.Label) > maxLabel {
			maxLabel = len(it.Label)
		}
	}
	if maxLabel > 22 {
		maxLabel = 22
	}

	var sb strings.Builder
	for _, it := range items {
		lbl := it.Label
		if len(lbl) > maxLabel {
			lbl = lbl[:maxLabel-1] + "…"
		}
		lblStr := fmt.Sprintf("%-*s", maxLabel, lbl)

		val := it.Value
		if val < 0 {
			val = 0
		}
		if val > 1 {
			val = 1
		}
		filled := int(math.Round(val * float64(barWidth)))
		empty := barWidth - filled

		bar := lipgloss.NewStyle().Foreground(it.Color).Render(strings.Repeat("█", filled)) +
			lipgloss.NewStyle().Foreground(theme.Border).Render(strings.Repeat("░", empty))

		sb.WriteString(fmt.Sprintf("  %s  %s  %s\n",
			theme.NormalRow.Render(lblStr),
			bar,
			theme.SubtitleStyle.Render(it.Extra),
		))
	}
	return sb.String()
}
