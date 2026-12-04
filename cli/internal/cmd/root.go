package cmd

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/spf13/cobra"
	"raman/internal/bridge"
	"raman/internal/plot"
	"raman/internal/theme"
	"raman/internal/tui"
)

func launchTUI() error {
	client, err := bridge.NewClient()
	if err != nil {
		// Allow TUI to open even if python/bridge isn't found yet; screens will show helpful error
		client = nil
	}
	app := tui.NewApp(client)
	p := tea.NewProgram(app, tea.WithAltScreen())
	_, err = p.Run()
	return err
}

func printJSON(v any) error {
	b, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return err
	}
	fmt.Println(string(b))
	return nil
}

// NewRootCmd builds the Cobra CLI command tree.
func NewRootCmd() *cobra.Command {
	root := &cobra.Command{
		Use:   "raman",
		Short: "Raman Studio — Automação Científica para Espectroscopia Raman",
		Long:  "CLI e TUI interativa para inspeção, plotagem e classificação de espectros Raman.",
		RunE: func(cmd *cobra.Command, args []string) error {
			return launchTUI()
		},
	}

	root.AddCommand(
		newUICmd(),
		newDoctorCmd(),
		newInspectCmd(),
		newPlotCmd(),
		newResultsCmd(),
		newInitCmd(),
		newRunCmd(),
		newValidateCmd(),
		newModelsCmd(),
	)
	return root
}

func newUICmd() *cobra.Command {
	return &cobra.Command{
		Use:   "ui",
		Short: "Abrir o Raman Studio (TUI interativa)",
		RunE: func(cmd *cobra.Command, args []string) error {
			return launchTUI()
		},
	}
}

func newDoctorCmd() *cobra.Command {
	var asJSON bool
	cmd := &cobra.Command{
		Use:   "doctor",
		Short: "Verificar Python, GPU/CUDA e pacotes científicos",
		RunE: func(cmd *cobra.Command, args []string) error {
			client, err := bridge.NewClient()
			if err != nil {
				return err
			}
			res, err := client.Doctor()
			if err != nil {
				return err
			}
			if asJSON {
				return printJSON(res)
			}
			fmt.Println(theme.TitleStyle.Render("◆ Diagnóstico do Ambiente"))
			fmt.Printf("  Python: %s\n", res.Python)
			if res.CudaAvailable {
				fmt.Printf("  GPU:    %s\n", theme.PillSuccess.Render(res.GPUName))
			} else {
				fmt.Printf("  GPU:    %s\n", theme.PillInfo.Render("CPU"))
			}
			for k, v := range res.Packages {
				fmt.Printf("  - %-16s %s\n", k, v)
			}
			return nil
		},
	}
	cmd.Flags().BoolVar(&asJSON, "json", false, "Saída em JSON")
	return cmd
}

func newInspectCmd() *cobra.Command {
	var regex string
	var asJSON bool
	cmd := &cobra.Command{
		Use:   "inspect <pasta>",
		Short: "Inspecionar pasta de espectros Raman",
		Args:  cobra.ExactArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			client, err := bridge.NewClient()
			if err != nil {
				return err
			}
			res, err := client.Inspect(args[0], regex)
			if err != nil {
				return err
			}
			if asJSON {
				return printJSON(res)
			}
			fmt.Println(theme.TitleStyle.Render("◆ Inspeção de Dataset Raman"))
			fmt.Printf("  Pasta:      %s\n", res.Pasta)
			fmt.Printf("  Espectros:  %d (%d classes, %d grupos/doadores)\n", res.NArquivos, len(res.Classes), len(res.Grupos))
			if len(res.FaixaCM1) >= 2 {
				fmt.Printf("  Faixa:      %.0f–%.0f cm⁻¹ (%d pontos)\n", res.FaixaCM1[0], res.FaixaCM1[1], res.NCanais)
			}
			fmt.Printf("  Pedestal:   %.2f\n", res.PedestalMediano)
			for _, r := range res.Recommendations {
				pill := theme.PillInfo.Render(strings.ToUpper(r.Level))
				if strings.EqualFold(r.Level, "warn") || strings.EqualFold(r.Level, "warning") {
					pill = theme.PillWarn.Render("AVISO")
				}
				fmt.Printf("  %s %s — %s\n", pill, r.Title, r.Detail)
			}
			return nil
		},
	}
	cmd.Flags().StringVar(&regex, "regex", "", "Regex para extração de doador/grupo")
	cmd.Flags().BoolVar(&asJSON, "json", false, "Saída em JSON")
	return cmd
}

func newPlotCmd() *cobra.Command {
	var file, mode string
	var openPNG, preprocessed bool
	cmd := &cobra.Command{
		Use:   "plot <pasta>",
		Short: "Plotar espectros Raman no terminal (Braille 2D) e opcionalmente abrir PNG",
		Args:  cobra.ExactArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			client, err := bridge.NewClient()
			if err != nil {
				return err
			}
			res, err := client.Preview(bridge.PreviewOpts{
				DataDir:      args[0],
				Mode:         mode,
				File:         file,
				Preprocessed: preprocessed,
				SavePNG:      openPNG,
			})
			if err != nil {
				return err
			}
			var series []plot.Series
			for i, s := range res.Series {
				series = append(series, plot.Series{
					Name:   s.Name,
					Values: s.Y,
					Color:  theme.SeriesColors[i%len(theme.SeriesColors)],
				})
			}
			fmt.Println(plot.BrailleSpectrum(res.WN, series, 84, 18))
			if openPNG && res.PNGPath != "" {
				_ = bridge.OpenInOS(res.PNGPath)
			}
			return nil
		},
	}
	cmd.Flags().StringVar(&file, "arquivo", "", "Arquivo específico (modo single)")
	cmd.Flags().StringVar(&mode, "mode", "means", "Modo de plotagem: means ou single")
	cmd.Flags().BoolVar(&preprocessed, "preprocessado", false, "Exibir espectros pré-processados")
	cmd.Flags().BoolVar(&openPNG, "open", false, "Gerar e abrir PNG no visualizador padrão")
	return cmd
}

func newResultsCmd() *cobra.Command {
	var outDir string
	var openReport, asJSON bool
	cmd := &cobra.Command{
		Use:   "results",
		Short: "Listar resultados de experimentos concluídos",
		RunE: func(cmd *cobra.Command, args []string) error {
			client, err := bridge.NewClient()
			if err != nil {
				return err
			}
			res, err := client.Results(outDir)
			if err != nil {
				return err
			}
			if asJSON {
				return printJSON(res)
			}
			fmt.Println(theme.TitleStyle.Render("◆ Resultados em " + res.Saida))
			for _, r := range res.Bases {
				fmt.Printf("\n  %s (%s)\n", theme.SelectedRow.Render(r.Nome), r.ExecutadoEm)
				var bars []plot.BarItem
				for i, m := range r.Resultados {
					if i >= 5 {
						break
					}
					lbl := m.Model
					if m.Tarefa != "" {
						lbl = m.Model + " (" + m.Tarefa + ")"
					}
					bars = append(bars, plot.BarItem{
						Label: lbl,
						Value: m.BalAcc,
						Extra: fmt.Sprintf("%.2f%% [%s]", m.BalAcc*100, m.Family),
						Color: theme.SeriesColors[i%len(theme.SeriesColors)],
					})
				}
				fmt.Print(plot.HorizontalBars(bars, 20))
				if openReport && r.RelatorioHTML != "" {
					_ = bridge.OpenInOS(r.RelatorioHTML)
				}
			}
			return nil
		},
	}
	cmd.Flags().StringVar(&outDir, "saida", "saidas", "Diretório de saídas")
	cmd.Flags().BoolVar(&openReport, "open", false, "Abrir relatorio.html no navegador")
	cmd.Flags().BoolVar(&asJSON, "json", false, "Saída em JSON")
	return cmd
}

func newInitCmd() *cobra.Command {
	var dataDir, outYAML, regex string
	var noNN bool
	cmd := &cobra.Command{
		Use:   "init",
		Short: "Gerar arquivo de configuração YAML a partir de uma pasta de dados",
		RunE: func(cmd *cobra.Command, args []string) error {
			client, err := bridge.NewClient()
			if err != nil {
				return err
			}
			res, err := client.Init(dataDir, outYAML, regex, noNN)
			if err != nil {
				return err
			}
			fmt.Printf("%s Configuração salva em: %s\n", theme.PillSuccess.Render("OK"), res.Path)
			return nil
		},
	}
	cmd.Flags().StringVar(&dataDir, "dados", "", "Pasta com subpastas de classes")
	cmd.Flags().StringVar(&outYAML, "out", "cfgs/raman_config.yaml", "Caminho do YAML de saída")
	cmd.Flags().StringVar(&regex, "regex", "", "Regex de doador/grupo")
	cmd.Flags().BoolVar(&noNN, "sem-redes", false, "Desativar redes neurais")
	_ = cmd.MarkFlagRequired("dados")
	return cmd
}

func newRunCmd() *cobra.Command {
	var opts bridge.RunOpts
	var asJSON bool
	cmd := &cobra.Command{
		Use:   "run",
		Short: "Executar pipeline completo de classificação Raman",
		Args:  cobra.NoArgs,
		RunE: func(cmd *cobra.Command, args []string) error {
			if opts.DataDir == "" && opts.ConfigYAML == "" {
				return fmt.Errorf("informe --dados <pasta> ou --config <yaml>")
			}
			if opts.SaveModels != "" && opts.SaveModels != "modelos" {
				if abs, err := filepath.Abs(opts.SaveModels); err == nil {
					opts.SaveModels = abs
				}
			}
			cmd.SilenceUsage = true
			client, err := bridge.NewClient()
			if err != nil {
				return err
			}
			evCh, errCh := client.RunStream(opts)
			falhou := false
			for ev := range evCh {
				if asJSON {
					b, _ := json.Marshal(ev)
					fmt.Println(string(b))
					continue
				}
				switch ev.Event {
				case "stage":
					fmt.Printf("%s %s\n", theme.PillInfo.Render(strings.ToUpper(ev.Stage)), ev.Message)
				case "model_done":
					fmt.Printf("  %-22s %-12s %6.2f%% (%.1fs)\n", ev.Model, ev.Family, ev.BalAcc*100, ev.TimeSec)
				case "model_saved":
					fmt.Printf("  %-22s modelo final salvo (%.1fs)\n", ev.Model, ev.TimeSec)
				case "models_saved":
					fmt.Printf("\n%s %d modelos em: %s\n", theme.PillSuccess.Render("MODELOS SALVOS"), ev.NModelos, ev.PacoteDir)
				case "base_done":
					fmt.Printf("\n%s Relatório: %s\n", theme.PillSuccess.Render("BASE CONCLUÍDA"), ev.Report)
				case "complete":
					fmt.Printf("\n%s Pipeline finalizado.\n", theme.PillSuccess.Render("CONCLUÍDO"))
				case "error":
					errText := ev.Error
					if errText == "" {
						errText = ev.Message
					}
					falhou = true
					fmt.Printf("%s %s\n", theme.PillError.Render("ERRO"), errText)
				}
			}
			if err := <-errCh; err != nil {
				if falhou || asJSON {
					cmd.SilenceErrors = true
				}
				return err
			}
			return nil
		},
	}
	cmd.Flags().StringVar(&opts.DataDir, "dados", "", "Pasta com subpastas de classes")
	cmd.Flags().StringVar(&opts.ConfigYAML, "config", "", "Arquivo YAML de configuração")
	cmd.Flags().StringVar(&opts.Bases, "bases", "", "Bases de pré-processamento")
	cmd.Flags().BoolVar(&opts.NoNN, "sem-redes", false, "Desativar redes neurais")
	cmd.Flags().StringVar(&opts.OutDir, "saida", "saidas", "Diretório de saída")
	cmd.Flags().StringVar(&opts.Regex, "regex", "", "Regex de doador/grupo")
	cmd.Flags().StringVar(&opts.Normalization, "normalizacao", "", "Normalização (area, l2, max, snv, nenhuma)")
	cmd.Flags().StringVar(&opts.Baseline, "linha-base", "", "Linha de base (auto, airpls, nenhuma)")
	cmd.Flags().BoolVar(&opts.NoXAI, "sem-explicabilidade", false, "Desativar a etapa de explicabilidade")
	cmd.Flags().BoolVar(&opts.Retrain, "retreino", false, "Ativar o retreino ROAR/KAR")
	cmd.Flags().StringVar(&opts.SaveModels, "salvar-modelos", "", "Salvar os modelos finais; --salvar-modelos (em modelos/ do raman-auto) ou --salvar-modelos=PASTA")
	cmd.Flags().Lookup("salvar-modelos").NoOptDefVal = "modelos"
	cmd.Flags().BoolVar(&asJSON, "json", false, "Emitir eventos NDJSON brutos")
	return cmd
}

func fmtPct(v *float64) string {
	if v == nil {
		return "   —  "
	}
	return fmt.Sprintf("%5.1f%%", *v*100)
}

func newValidateCmd() *cobra.Command {
	var opts bridge.ValidateOpts
	var asJSON, openReport bool
	cmd := &cobra.Command{
		Use:   "validate",
		Short: "Validar dados externos com um pacote de modelos salvo",
		Long: "Recarrega os modelos de um pacote salvo por `raman run --salvar-modelos`, aplica o mesmo pré-processamento\n" +
			"do treino aos espectros de --dados e gera um relatório. Com subpastas com os nomes das classes do treino,\n" +
			"calcula a acurácia e compara com a CV; sem elas, mostra só as predições.\n\n" +
			"--modelos aceita o caminho do pacote, só o nome da pasta em modelos/ ou \"ultimo\".",
		RunE: func(cmd *cobra.Command, args []string) error {
			cmd.SilenceUsage = true
			client, err := bridge.NewClient()
			if err != nil {
				return err
			}
			evCh, errCh := client.ValidateStream(opts)
			falhou := false
			var report string
			for ev := range evCh {
				if asJSON {
					b, _ := json.Marshal(ev)
					fmt.Println(string(b))
					continue
				}
				switch ev.Event {
				case "stage":
					fmt.Printf("%s %s\n", theme.PillInfo.Render(strings.ToUpper(ev.Stage)), ev.Message)
				case "alert":
					fmt.Printf("%s %s\n", theme.PillWarn.Render("AVISO"), ev.Alerta)
				case "model_done":
					if ev.AbExterna != nil {
						d := ""
						if ev.AbCV != nil {
							d = fmt.Sprintf("Δ %+5.1f pp", (*ev.AbExterna-*ev.AbCV)*100)
						}
						fmt.Printf("  %-10s %-26s %-14s externa %s   CV %s   %s\n", ev.Cenario, ev.Tarefa, ev.Model, fmtPct(ev.AbExterna), fmtPct(ev.AbCV), d)
					} else {
						var parts []string
						for c, v := range ev.Previstos {
							parts = append(parts, fmt.Sprintf("%s %.0f%%", c, v*100))
						}
						fmt.Printf("  %-10s %-26s %-14s previstos: %s\n", ev.Cenario, ev.Tarefa, ev.Model, strings.Join(parts, ", "))
					}
				case "complete":
					report = ev.Report
					fmt.Printf("\n%s Relatório: %s\n", theme.PillSuccess.Render("VALIDAÇÃO CONCLUÍDA"), ev.Report)
				case "error":
					falhou = true
					fmt.Printf("%s %s\n", theme.PillError.Render("ERRO"), ev.Error)
				}
			}
			if err := <-errCh; err != nil {
				if falhou || asJSON {
					cmd.SilenceErrors = true
				}
				return err
			}
			if openReport && report != "" {
				_ = bridge.OpenInOS(report)
			}
			return nil
		},
	}
	cmd.Flags().StringVar(&opts.Package, "modelos", "ultimo", "Pacote de modelos: caminho, nome em modelos/ ou \"ultimo\"")
	cmd.Flags().StringVar(&opts.DataDir, "dados", "", "Pasta com os espectros a validar")
	cmd.Flags().StringVar(&opts.OutDir, "saida", "saidas", "Diretório de saída")
	cmd.Flags().StringVar(&opts.Cenarios, "cenarios", "", "Cenários do pacote a usar (separados por vírgula)")
	cmd.Flags().StringVar(&opts.Tarefas, "tarefas", "", "Tarefas do pacote a usar (separadas por vírgula)")
	cmd.Flags().StringVar(&opts.Models, "usar", "", "Modelos do pacote a usar (separados por vírgula)")
	cmd.Flags().BoolVar(&openReport, "open", false, "Abrir relatorio.html ao terminar")
	cmd.Flags().BoolVar(&asJSON, "json", false, "Emitir eventos NDJSON brutos")
	_ = cmd.MarkFlagRequired("dados")
	return cmd
}

func newModelsCmd() *cobra.Command {
	var dir string
	var asJSON bool
	cmd := &cobra.Command{
		Use:   "models",
		Short: "Listar pacotes de modelos salvos",
		RunE: func(cmd *cobra.Command, args []string) error {
			client, err := bridge.NewClient()
			if err != nil {
				return err
			}
			if dir != "" {
				if abs, err := filepath.Abs(dir); err == nil {
					dir = abs
				}
			}
			res, err := client.Models(dir)
			if err != nil {
				return err
			}
			if asJSON {
				return printJSON(res)
			}
			fmt.Println(theme.TitleStyle.Render("◆ Pacotes de modelos em " + res.Pasta))
			if len(res.Pacotes) == 0 {
				fmt.Println("  Nenhum pacote. Gere um com: raman run --dados <pasta> --salvar-modelos")
				return nil
			}
			for _, p := range res.Pacotes {
				fmt.Printf("\n  %s  %s\n", theme.SelectedRow.Render(p.Nome), theme.SubtitleStyle.Render(p.CriadoEm))
				fmt.Printf("    base: %s | classes: %s | %d modelos: %s\n", p.Base, strings.Join(p.Classes, ", "), p.NModelos, strings.Join(p.Modelos, ", "))
			}
			return nil
		},
	}
	cmd.Flags().StringVar(&dir, "pasta", "", "Pasta dos pacotes (padrão: modelos/ do raman-auto)")
	cmd.Flags().BoolVar(&asJSON, "json", false, "Saída em JSON")
	return cmd
}

func Execute() {
	if err := NewRootCmd().Execute(); err != nil {
		os.Exit(1)
	}
}
