package cmd

import (
	"testing"

	"github.com/karust/openserp/core"
)

func TestFindConfiguredSession(t *testing.T) {
	previous := config.Sessions
	defer func() { config.Sessions = previous }()
	config.Sessions = []core.SessionProfile{
		{Name: "facebook", LoginURL: "https://www.facebook.com/login", UserDataDir: "/tmp/fb"},
	}

	session, err := findConfiguredSession("facebook")
	if err != nil {
		t.Fatalf("findConfiguredSession: %v", err)
	}
	if session.LoginURL != "https://www.facebook.com/login" {
		t.Errorf("login URL = %q", session.LoginURL)
	}
	if _, err := findConfiguredSession("myspace"); err == nil {
		t.Fatal("unknown session must error")
	}
}
