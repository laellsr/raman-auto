package theme

import "github.com/charmbracelet/lipgloss"

var (
	// Core palette — Claude Code / OpenCode / Antigravity inspired
	BgDark   = lipgloss.AdaptiveColor{Light: "#F8FAFC", Dark: "#0F111A"}
	BgCard   = lipgloss.AdaptiveColor{Light: "#FFFFFF", Dark: "#161926"}
	BgSubtle = lipgloss.AdaptiveColor{Light: "#F1F5F9", Dark: "#1E2233"}
	Border   = lipgloss.AdaptiveColor{Light: "#CBD5E1", Dark: "#2D334D"}
	BorderHi = lipgloss.AdaptiveColor{Light: "#6366F1", Dark: "#7C3AED"}

	TextMain  = lipgloss.AdaptiveColor{Light: "#0F172A", Dark: "#E2E8F0"}
	TextMuted = lipgloss.AdaptiveColor{Light: "#64748B", Dark: "#94A3B8"}
	TextDim   = lipgloss.AdaptiveColor{Light: "#94A3B8", Dark: "#64748B"}

	Cyan    = lipgloss.AdaptiveColor{Light: "#0284C7", Dark: "#38BDF8"}
	Violet  = lipgloss.AdaptiveColor{Light: "#7C3AED", Dark: "#A78BFA"}
	Emerald = lipgloss.AdaptiveColor{Light: "#059669", Dark: "#34D399"}
	Amber   = lipgloss.AdaptiveColor{Light: "#D97706", Dark: "#FBBF24"}
	Rose    = lipgloss.AdaptiveColor{Light: "#E11D48", Dark: "#FB7185"}

	// Series colors for Braille plots
	SeriesColors = []lipgloss.AdaptiveColor{
		{Light: "#0284C7", Dark: "#38BDF8"}, // Cyan
		{Light: "#7C3AED", Dark: "#A78BFA"}, // Violet
		{Light: "#059669", Dark: "#34D399"}, // Emerald
		{Light: "#D97706", Dark: "#FBBF24"}, // Amber
		{Light: "#E11D48", Dark: "#FB7185"}, // Rose
		{Light: "#0D9488", Dark: "#2DD4BF"}, // Teal
	}

	// Reusable styles
	TitleStyle = lipgloss.NewStyle().
			Bold(true).
			Foreground(Cyan)

	SubtitleStyle = lipgloss.NewStyle().
			Foreground(TextMuted)

	CardStyle = lipgloss.NewStyle().
			Border(lipgloss.RoundedBorder()).
			BorderForeground(Border).
			Padding(1, 2)

	ActiveCardStyle = lipgloss.NewStyle().
			Border(lipgloss.RoundedBorder()).
			BorderForeground(BorderHi).
			Padding(1, 2)

	PillBase = lipgloss.NewStyle().
			Padding(0, 1).
			Bold(true)

	PillSuccess = PillBase.
			Foreground(lipgloss.Color("#052E16")).
			Background(Emerald)

	PillWarn = PillBase.
			Foreground(lipgloss.Color("#451A03")).
			Background(Amber)

	PillError = PillBase.
			Foreground(lipgloss.Color("#4C0519")).
			Background(Rose)

	PillInfo = PillBase.
			Foreground(lipgloss.Color("#082F49")).
			Background(Cyan)

	PillViolet = PillBase.
			Foreground(lipgloss.Color("#2E1065")).
			Background(Violet)

	BadgeMuted = lipgloss.NewStyle().
			Foreground(TextMuted).
			Background(BgSubtle).
			Padding(0, 1)

	KeyHintKey = lipgloss.NewStyle().
			Bold(true).
			Foreground(Cyan)

	KeyHintDesc = lipgloss.NewStyle().
			Foreground(TextMuted)

	HeaderBar = lipgloss.NewStyle().
			Border(lipgloss.RoundedBorder()).
			BorderForeground(BorderHi).
			Padding(0, 2).
			Bold(true)

	SelectedRow = lipgloss.NewStyle().
			Bold(true).
			Foreground(Cyan)

	NormalRow = lipgloss.NewStyle().
			Foreground(TextMain)
)

// Hint formats a keyboard shortcut hint like "↑/↓ navegar".
func Hint(key, desc string) string {
	return KeyHintKey.Render(key) + " " + KeyHintDesc.Render(desc)
}
