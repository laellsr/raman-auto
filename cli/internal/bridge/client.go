package bridge

import (
	"bufio"
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
)

// Client wraps calls to the Python bridge.py (raman-auto/bridge.py).
type Client struct {
	PythonPath string
	BridgePath string
}

// NewClient discovers Python and bridge.py automatically.
func NewClient() (*Client, error) {
	py, err := findPython()
	if err != nil {
		return nil, err
	}
	br, err := findBridge()
	if err != nil {
		return nil, err
	}
	return &Client{
		PythonPath: py,
		BridgePath: br,
	}, nil
}

func findPython() (string, error) {
	candidates := []string{"python", "python3", "py"}
	for _, c := range candidates {
		if p, err := exec.LookPath(c); err == nil {
			return p, nil
		}
	}
	return "", fmt.Errorf("Python não encontrado no PATH (tentado: python, python3, py)")
}

func findBridge() (string, error) {
	var candidates []string

	if exe, err := os.Executable(); err == nil {
		exeDir := filepath.Dir(exe)
		candidates = append(candidates,
			filepath.Join(exeDir, "bridge.py"),
			filepath.Join(exeDir, "..", "bridge.py"),
		)
	}
	if cwd, err := os.Getwd(); err == nil {
		candidates = append(candidates,
			filepath.Join(cwd, "bridge.py"),
			filepath.Join(cwd, "..", "bridge.py"),
			filepath.Join(cwd, "raman-auto", "bridge.py"),
		)
	}

	for _, c := range candidates {
		abs, err := filepath.Abs(c)
		if err != nil {
			continue
		}
		if info, err := os.Stat(abs); err == nil && !info.IsDir() {
			return abs, nil
		}
	}
	return "", fmt.Errorf("bridge.py (raman-auto) não encontrado próximo ao executável ou diretório atual")
}

func (c *Client) runJSON(args []string, out any) error {
	fullArgs := append([]string{c.BridgePath}, args...)
	cmd := exec.Command(c.PythonPath, fullArgs...)
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr

	if err := cmd.Run(); err != nil {
		var errObj struct {
			Error string `json:"error"`
		}
		if json.Unmarshal(stdout.Bytes(), &errObj) == nil && strings.TrimSpace(errObj.Error) != "" {
			return fmt.Errorf("%s", strings.TrimSpace(errObj.Error))
		}
		errMsg := strings.TrimSpace(stderr.String())
		if errMsg == "" {
			errMsg = strings.TrimSpace(stdout.String())
		}
		return fmt.Errorf("erro ao executar bridge (%s): %w — %s", strings.Join(args, " "), err, errMsg)
	}

	if err := json.Unmarshal(stdout.Bytes(), out); err != nil {
		return fmt.Errorf("erro ao decodificar JSON do bridge: %w\nsaída: %s", err, stdout.String())
	}
	return nil
}

// Doctor runs `bridge.py doctor`.
func (c *Client) Doctor() (*DoctorResponse, error) {
	var res DoctorResponse
	if err := c.runJSON([]string{"doctor"}, &res); err != nil {
		return nil, err
	}
	return &res, nil
}

// Inspect runs `bridge.py inspect`.
func (c *Client) Inspect(dataDir, regex string) (*InspectResponse, error) {
	args := []string{"inspect", "--dados", dataDir}
	if regex != "" {
		args = append(args, "--regex", regex)
	}
	var res InspectResponse
	if err := c.runJSON(args, &res); err != nil {
		return nil, err
	}
	return &res, nil
}

// PreviewOpts configures `bridge.py preview`.
type PreviewOpts struct {
	DataDir      string
	Mode         string // "means" or "single"
	File         string
	Preprocessed bool
	SavePNG      bool
	OutPNG       string
}

// Preview runs `bridge.py preview`.
func (c *Client) Preview(opts PreviewOpts) (*PreviewResponse, error) {
	args := []string{"preview", "--dados", opts.DataDir}
	if opts.Mode != "" {
		args = append(args, "--mode", opts.Mode)
	}
	if opts.File != "" {
		args = append(args, "--arquivo", opts.File)
	}
	if opts.Preprocessed {
		args = append(args, "--stage", "proc")
	} else {
		args = append(args, "--stage", "raw")
	}
	if opts.OutPNG != "" {
		args = append(args, "--save-png", opts.OutPNG)
	} else if opts.SavePNG {
		args = append(args, "--png")
	}
	var res PreviewResponse
	if err := c.runJSON(args, &res); err != nil {
		return nil, err
	}
	return &res, nil
}

// Results runs `bridge.py results`.
func (c *Client) Results(outDir string) (*ResultsResponse, error) {
	if outDir == "" {
		outDir = "saidas"
	}
	args := []string{"results", "--saida", outDir}
	var res ResultsResponse
	if err := c.runJSON(args, &res); err != nil {
		return nil, err
	}
	return &res, nil
}

// Init runs `bridge.py init`.
func (c *Client) Init(dataDir, outYAML, regex string, noNN bool) (*InitResponse, error) {
	args := []string{"init", "--dados", dataDir}
	if outYAML != "" {
		args = append(args, "--out", outYAML)
	}
	if regex != "" {
		args = append(args, "--regex", regex)
	}
	if noNN {
		args = append(args, "--sem-redes")
	}
	var res InitResponse
	if err := c.runJSON(args, &res); err != nil {
		return nil, err
	}
	return &res, nil
}

// RunOpts configures `bridge.py run`.
type RunOpts struct {
	DataDir       string
	ConfigYAML    string
	Bases         string
	NoNN          bool
	OutDir        string
	Regex         string
	Normalization string
	Baseline      string
	NoXAI         bool
	Retrain       bool
	SaveModels    string // "" = não salva; senão, pasta dos pacotes (relativa ao raman-auto ou absoluta)
}

// BuildRunArgs builds the CLI arguments for `bridge.py run`.
func (o RunOpts) BuildArgs() []string {
	args := []string{"run"}
	if o.ConfigYAML != "" {
		args = append(args, "--config", o.ConfigYAML)
	}
	if o.DataDir != "" {
		args = append(args, "--dados", o.DataDir)
	}
	if o.Bases != "" {
		args = append(args, "--bases", o.Bases)
	}
	if o.NoNN {
		args = append(args, "--sem-redes")
	}
	if o.OutDir != "" {
		args = append(args, "--saida", o.OutDir)
	}
	if o.Regex != "" {
		args = append(args, "--regex", o.Regex)
	}
	if o.NoXAI {
		args = append(args, "--sem-explicabilidade")
	}
	if o.Retrain {
		args = append(args, "--retreino")
	}
	if o.Normalization != "" {
		args = append(args, "--normalizacao", o.Normalization)
	}
	if o.Baseline != "" {
		args = append(args, "--linha-base", o.Baseline)
	}
	if o.SaveModels != "" {
		args = append(args, "--salvar-modelos", o.SaveModels)
	}
	return args
}

// ValidateOpts configures `bridge.py validate`.
type ValidateOpts struct {
	Package  string // caminho do pacote, nome de uma pasta em modelos/ ou "ultimo"
	DataDir  string
	OutDir   string
	Cenarios string // listas separadas por vírgula (opcionais)
	Tarefas  string
	Models   string
}

// BuildArgs builds the CLI arguments for `bridge.py validate`.
func (o ValidateOpts) BuildArgs() []string {
	args := []string{"validate", "--modelos", o.Package, "--dados", o.DataDir}
	if o.OutDir != "" {
		args = append(args, "--saida", o.OutDir)
	}
	if o.Cenarios != "" {
		args = append(args, "--cenarios", o.Cenarios)
	}
	if o.Tarefas != "" {
		args = append(args, "--tarefas", o.Tarefas)
	}
	if o.Models != "" {
		args = append(args, "--modelos-usar", o.Models)
	}
	return args
}

// Models runs `bridge.py models` (pasta vazia = raman-auto/modelos).
func (c *Client) Models(dir string) (*ModelsResponse, error) {
	args := []string{"models"}
	if dir != "" {
		args = append(args, "--pasta", dir)
	}
	var res ModelsResponse
	if err := c.runJSON(args, &res); err != nil {
		return nil, err
	}
	return &res, nil
}

// ValidateStream executes `bridge.py validate` and streams NDJSON events.
func (c *Client) ValidateStream(opts ValidateOpts) (<-chan RunEvent, <-chan error) {
	return c.stream(opts.BuildArgs())
}

// RunStream executes `bridge.py run` and streams NDJSON events to a channel.
func (c *Client) RunStream(opts RunOpts) (<-chan RunEvent, <-chan error) {
	return c.stream(opts.BuildArgs())
}

func (c *Client) stream(bridgeArgs []string) (<-chan RunEvent, <-chan error) {
	events := make(chan RunEvent, 32)
	errs := make(chan error, 1)

	go func() {
		defer close(events)
		defer close(errs)

		args := append([]string{c.BridgePath}, bridgeArgs...)
		cmd := exec.Command(c.PythonPath, args...)
		stdout, err := cmd.StdoutPipe()
		if err != nil {
			errs <- err
			return
		}
		var stderr bytes.Buffer
		cmd.Stderr = &stderr

		if err := cmd.Start(); err != nil {
			errs <- err
			return
		}

		scanner := bufio.NewScanner(stdout)
		scanner.Buffer(make([]byte, 0, 64*1024), 4*1024*1024)
		for scanner.Scan() {
			line := bytes.TrimSpace(scanner.Bytes())
			if len(line) == 0 {
				continue
			}
			if ev, err := ParseRunEvent(line); err == nil {
				events <- ev
			}
		}

		if err := cmd.Wait(); err != nil {
			errMsg := strings.TrimSpace(stderr.String())
			if errMsg != "" {
				errs <- fmt.Errorf("%w: %s", err, errMsg)
			} else {
				errs <- err
			}
		}
	}()

	return events, errs
}

// OpenInOS opens a file or URL in the OS default application.
func OpenInOS(path string) error {
	switch runtime.GOOS {
	case "windows":
		return exec.Command("cmd", "/c", "start", "", path).Start()
	case "darwin":
		return exec.Command("open", path).Start()
	default:
		return exec.Command("xdg-open", path).Start()
	}
}
