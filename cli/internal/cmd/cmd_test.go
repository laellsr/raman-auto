package cmd

import "testing"

func TestRootCommandHasExpectedSubcommands(t *testing.T) {
	root := NewRootCmd()
	expected := []string{"ui", "doctor", "inspect", "plot", "results", "init", "run", "validate", "models"}
	for _, name := range expected {
		c, _, err := root.Find([]string{name})
		if err != nil || c == nil || c.Name() != name {
			t.Fatalf("expected subcommand %q to exist, got err=%v", name, err)
		}
	}
}
