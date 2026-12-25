package core

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
)

func TestValidateSessions(t *testing.T) {
	valid := []SessionProfile{
		{Name: "facebook", LoginURL: "https://www.facebook.com/login", UserDataDir: "/tmp/fb"},
		{Name: "instagram-1", LoginURL: "https://www.instagram.com/accounts/login/", UserDataDir: "~/.local/share/openserp/sessions/instagram"},
	}
	if err := ValidateSessions(valid); err != nil {
		t.Fatalf("valid sessions rejected: %v", err)
	}

	cases := map[string][]SessionProfile{
		"bad name":      {{Name: "Face Book", LoginURL: "https://example.com", UserDataDir: "/tmp/x"}},
		"duplicate":     {valid[0], valid[0]},
		"bad login URL": {{Name: "x", LoginURL: "ftp://example.com", UserDataDir: "/tmp/x"}},
		"missing dir":   {{Name: "x", LoginURL: "https://example.com", UserDataDir: " "}},
	}
	for name, sessions := range cases {
		if err := ValidateSessions(sessions); err == nil {
			t.Errorf("%s: expected validation error", name)
		}
	}
}

func TestSessionHelpers(t *testing.T) {
	dir := t.TempDir()
	if SessionHasProfile(dir) {
		t.Fatal("empty dir must not count as a profile")
	}
	if err := os.WriteFile(filepath.Join(dir, "BrowserMetrics-spare.pma"), []byte("x"), 0o600); err != nil {
		t.Fatal(err)
	}
	if SessionHasProfile(dir) {
		t.Fatal("dir with launch debris but no Cookies must not count as a profile")
	}
	if err := os.WriteFile(filepath.Join(dir, "Cookies"), []byte("x"), 0o600); err != nil {
		t.Fatal(err)
	}
	if !SessionHasProfile(dir) {
		t.Fatal("non-empty dir must count as a profile")
	}

	home, err := os.UserHomeDir()
	if err != nil || home == "" {
		t.Skip("no home dir")
	}
	if got := ExpandSessionDir("~/profiles/fb"); got != filepath.Join(home, "profiles", "fb") {
		t.Errorf("ExpandSessionDir = %q", got)
	}
	if got := ExpandSessionDir("/abs/path"); got != "/abs/path" {
		t.Errorf("absolute dir changed: %q", got)
	}
}

func TestSessionsEndpointAndHeaderRouting(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "Cookies"), []byte("x"), 0o600); err != nil {
		t.Fatal(err)
	}
	var seenSession string
	engine := &engineMock{name: "google", initialized: true, searchFn: func(_ context.Context, q Query) ([]SearchResult, error) {
		seenSession = q.SessionName
		return []SearchResult{{Rank: 1, URL: "https://example.com/", Title: "ok"}}, nil
	}}
	opts := DefaultServerOptions()
	opts.Sessions = []SessionProfile{
		{Name: "facebook", LoginURL: "https://www.facebook.com/login", UserDataDir: dir},
		{Name: "instagram", LoginURL: "https://www.instagram.com/accounts/login/", UserDataDir: filepath.Join(dir, "missing")},
	}
	srv := NewServerWithOptions("127.0.0.1", 7131, opts, engine)

	resp := request(t, srv, "/sessions")
	if resp.StatusCode != 200 {
		t.Fatalf("/sessions status = %d", resp.StatusCode)
	}
	var payload struct {
		Sessions []struct {
			Name       string `json:"name"`
			HasProfile bool   `json:"has_profile"`
		} `json:"sessions"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&payload); err != nil {
		t.Fatalf("decode /sessions: %v", err)
	}
	if len(payload.Sessions) != 2 || !payload.Sessions[0].HasProfile || payload.Sessions[1].HasProfile {
		t.Fatalf("unexpected /sessions payload: %+v", payload.Sessions)
	}

	// Unknown session header is rejected before the engine runs.
	resp = requestWithHeader(t, srv, "/google/search?text=golang", useSessionHeader, "nope")
	if resp.StatusCode != 400 {
		t.Fatalf("unknown session status = %d, want 400", resp.StatusCode)
	}
	if seenSession != "" {
		t.Fatalf("engine ran with session %q for a rejected header", seenSession)
	}

	// Known session header reaches the engine query.
	resp = requestWithHeader(t, srv, "/google/search?text=golang", useSessionHeader, "facebook")
	if resp.StatusCode != 200 {
		t.Fatalf("known session status = %d", resp.StatusCode)
	}
	if seenSession != "facebook" {
		t.Fatalf("engine saw session %q, want facebook", seenSession)
	}
}
