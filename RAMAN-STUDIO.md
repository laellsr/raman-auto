# Raman Studio — CLI/TUI em Go

Interface de terminal do `raman-auto`. O código fica em `cli/` e o binário compilado é `raman` (`raman.exe` no Windows). A CLI não reimplementa nada: ela chama o núcleo Python (`core/`) pela ponte `bridge.py` e transforma o log em eventos para o painel. Os resultados são os mesmos do `executar.py` (ver [RAMAN-AUTO.md](RAMAN-AUTO.md)).

## Requisitos

- **Para usar:** Python 3 no PATH (`python`, `python3` ou `py`) com as dependências de `requirements.txt`, e o binário dentro de `raman-auto/` (ou em uma subpasta dele), pois ele procura `bridge.py` ao lado do executável, na pasta acima ou na pasta atual.
- **Para compilar:** Go 1.26 ou superior (`go version`). O projeto é Go puro (sem cgo), então um único computador compila para os três sistemas.

## Compilar

Todos os comandos partem da pasta `raman-auto/cli/`.

### Windows (PowerShell)

```powershell
cd cli
go test ./...
go build -o ..\raman.exe .
```

### Linux

```bash
cd cli
go test ./...
go build -o ../raman .
chmod +x ../raman
```

### macOS (MacBook)

```bash
cd cli
go test ./...
go build -o ../raman .          # Apple Silicon (M1–M4) ou Intel, conforme a máquina
```

Na primeira execução, se o macOS bloquear o binário baixado de outra máquina: `xattr -d com.apple.quarantine ../raman`.

### Compilação cruzada (de qualquer sistema para outro)

Defina `GOOS`/`GOARCH` e desligue o cgo:

| Destino | `GOOS` | `GOARCH` | Saída sugerida |
|---|---|---|---|
| Windows x64 | `windows` | `amd64` | `raman.exe` |
| Linux x64 | `linux` | `amd64` | `raman` |
| macOS Apple Silicon | `darwin` | `arm64` | `raman` |
| macOS Intel | `darwin` | `amd64` | `raman` |

Bash (Linux, macOS ou Git Bash):

```bash
CGO_ENABLED=0 GOOS=darwin GOARCH=arm64 go build -o ../raman .
```

PowerShell:

```powershell
$env:CGO_ENABLED="0"; $env:GOOS="linux"; $env:GOARCH="amd64"; go build -o ../raman .
Remove-Item Env:GOOS, Env:GOARCH          # volta a compilar para o próprio Windows
```

## Uso

Exemplos com `./raman` (no Windows, `.\raman.exe`). Rode a partir de `raman-auto/` para que os caminhos padrão (`cfgs/`, `saidas/`) funcionem.

```bash
./raman                        # abre a TUI (o mesmo que ./raman ui)
./raman doctor [--json]        # verifica Python, GPU/CUDA e pacotes
./raman inspect <pasta> [--regex <padrao>] [--json]
./raman plot <pasta> [--mode means|single] [--arquivo <rel>] [--preprocessado] [--open]
./raman init --dados <pasta> [--out cfgs/raman_config.yaml] [--regex <padrao>] [--sem-redes]
./raman run (--dados <pasta> | --config <yaml>) [opções]
./raman results [--saida saidas] [--open] [--json]
./raman models [--pasta <pasta>] [--json]
./raman validate --dados <pasta> [--modelos ultimo|<nome>|<caminho>] [--usar <modelos>] [--cenarios ...] [--tarefas ...] [--open] [--json]
```

| Comando | O que faz |
|---|---|
| `ui` (padrão) | TUI interativa: assistente, painel em tempo real, plotagem, editor de configurações e resultados. `/` abre a paleta de comandos. |
| `doctor` | Diagnóstico do ambiente: Python, PyTorch/CUDA e pacotes científicos. |
| `inspect` | Lista classes, grupos (doadores/sessões), faixa espectral e arquivos ilegíveis de uma pasta. |
| `plot` | Desenha os espectros no terminal (Braille); `--open` gera e abre um PNG. |
| `init` | Gera um YAML de configuração a partir de uma pasta de dados. |
| `run` | Executa o pipeline completo e mostra o progresso no painel. |
| `results` | Lista as execuções concluídas em `saidas/` (e as validações externas); `--open` abre o `relatorio.html`. |
| `models` | Lista os pacotes de modelos salvos (padrão: `modelos/` do raman-auto). |
| `validate` | Recarrega um pacote de modelos e valida uma pasta de espectros nova; gera `saidas/validacao_<pasta>_DD-MM-AAAA_HHhMM/`. |

### Opções do `run`

| Opção | Efeito |
|---|---|
| `--dados <pasta>` / `--config <yaml>` | Base de dados direta ou arquivo de configuração (um dos dois) |
| `--bases <nomes>` | Executa só as bases indicadas do YAML |
| `--sem-redes` | Pula as redes profundas (minutos em vez de ~1 h) |
| `--sem-explicabilidade` | Pula a etapa de explicabilidade |
| `--retreino` | Liga o retreino ROAR/KAR |
| `--normalizacao <area\|l2\|max\|snv\|nenhuma>` | Sobrescreve a normalização |
| `--linha-base <auto\|airpls\|nenhuma>` | Sobrescreve a linha de base |
| `--regex <padrao>` | Regex do doador/sessão no nome do arquivo |
| `--saida <pasta>` | Pasta de saída (padrão: `saidas`) |
| `--salvar-modelos[=PASTA]` | Salva os modelos finais em `modelos/<base>_DD-MM-AAAA_HHhMM` (ou em `PASTA`; use o `=`) |
| `--json` | Emite os eventos NDJSON brutos em vez do painel |

### Validação externa

```bash
./raman run --config cfgs/fenilmercurio.yaml --salvar-modelos     # treina e salva o pacote
./raman models                                                     # lista os pacotes
./raman validate --dados <pasta nova>                              # usa o pacote mais recente
./raman validate --modelos A2_treino_28-11-2026_22h07 --dados <pasta> --usar PLS-DA,SVM-RBF --open
```

`--modelos` aceita o caminho do pacote, só o nome da pasta em `modelos/` ou `ultimo` (padrão). Com subpastas com os
nomes das classes do treino, a saída mostra a acurácia externa, a da CV e a diferença de cada modelo; sem elas, a
classe prevista. Avisos (dados de outra origem, linha de base diferente, classe ausente, poucos doadores) aparecem
destacados. Na TUI: menu **Validar Dados Externos** (ou `/validar`) → escolher o pacote → escolher a pasta (`s`
seleciona a pasta atual) → painel com os resultados (`o` abre o relatório). O Wizard tem a opção **Salvar modelos**
e o editor de configurações, a seção **Salvar Modelos**. Detalhes em [RAMAN-AUTO.md](RAMAN-AUTO.md).

## Estrutura de `cli/`

| Pasta | Conteúdo |
|---|---|
| `main.go` | Ponto de entrada |
| `internal/cmd/` | Comandos (Cobra) |
| `internal/bridge/` | Cliente da ponte `bridge.py` e tipos dos eventos |
| `internal/tui/` | Telas da TUI (Bubble Tea): início, assistente, painel, configurações, plotagem, resultados |
| `internal/plot/` | Gráfico Braille no terminal |
| `internal/theme/` | Cores e estilos (Lip Gloss) |
