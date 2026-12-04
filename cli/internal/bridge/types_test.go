package bridge

import (
	"reflect"
	"testing"
)

func TestParseRunEvent(t *testing.T) {
	line := []byte(`{"event":"model_done","modelo":"PLS-DA","familia":"Linear","bacc":0.915,"tempo_s":1.23}`)
	ev, err := ParseRunEvent(line)
	if err != nil {
		t.Fatalf("ParseRunEvent failed: %v", err)
	}
	if ev.Event != "model_done" || ev.Model != "PLS-DA" || ev.BalAcc != 0.915 {
		t.Fatalf("unexpected event: %+v", ev)
	}
}

func TestRunOptsBuildArgs(t *testing.T) {
	opts := RunOpts{
		DataDir:       "dados",
		NoNN:          true,
		OutDir:        "saidas",
		Normalization: "snv",
		Baseline:      "airpls",
	}
	got := opts.BuildArgs()
	want := []string{"run", "--dados", "dados", "--sem-redes", "--saida", "saidas", "--normalizacao", "snv", "--linha-base", "airpls"}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("BuildArgs() = %v, want %v", got, want)
	}
}
