package core

import (
	"fmt"
	"net/url"
	"os"
	"path/filepath"
	"regexp"
	"strings"
)

// SessionProfile is a named, persistent Chromium profile for a platform
// that requires an interactive human login (e.g. a social network).
// The user signs in once in a headed browser (`session login`); the
// cookies persist in UserDataDir and later requests reuse them.
// OpenSERP never stores passwords: only Chromium's own profile state.
type SessionProfile struct {
	Name        string `json:"name" mapstructure:"name"`
	LoginURL    string `json:"login_url" mapstructure:"login_url"`
	UserDataDir string `json:"user_data_dir" mapstructure:"user_data_dir"`
}

var sessionNamePattern = regexp.MustCompile(`^[a-z0-9][a-z0-9_-]{0,31}$`)

// ValidateSessions checks session definitions from configuration:
// unique well-formed names, http(s) login URLs, explicit profile dirs.
func ValidateSessions(sessions []SessionProfile) error {
	seen := map[string]bool{}
	for _, session := range sessions {
		name := strings.TrimSpace(session.Name)
		if !sessionNamePattern.MatchString(name) {
			return fmt.Errorf("invalid session name %q: use 1-32 chars of [a-z0-9_-], starting alphanumeric", session.Name)
		}
		if seen[name] {
			return fmt.Errorf("duplicate session name %q", name)
		}
		seen[name] = true
		parsed, err := url.Parse(strings.TrimSpace(session.LoginURL))
		if err != nil || (parsed.Scheme != "http" && parsed.Scheme != "https") || parsed.Host == "" {
			return fmt.Errorf("session %q: login_url must be an http(s) URL", name)
		}
		if strings.TrimSpace(session.UserDataDir) == "" {
			return fmt.Errorf("session %q: user_data_dir is required", name)
		}
	}
	return nil
}

// SessionByName finds a configured session by exact name.
func SessionByName(sessions []SessionProfile, name string) (SessionProfile, bool) {
	for _, session := range sessions {
		if session.Name == name {
			return session, true
		}
	}
	return SessionProfile{}, false
}

// ExpandSessionDir expands a leading "~" or "~/" against the user home.
func ExpandSessionDir(userDataDir string) string {
	dir := strings.TrimSpace(userDataDir)
	if dir == "~" || strings.HasPrefix(dir, "~/") {
		if home, err := os.UserHomeDir(); err == nil && home != "" {
			if dir == "~" {
				return home
			}
			return home + dir[1:]
		}
	}
	return dir
}

// SessionHasProfile reports whether a Chromium profile with a cookies
// store exists. A merely non-empty dir is not enough: Chromium creates
// profile files on any launch, including failed/abandoned sign-ins.
func SessionHasProfile(userDataDir string) bool {
	for _, candidate := range []string{
		filepath.Join(userDataDir, "Default", "Cookies"),
		filepath.Join(userDataDir, "Cookies"),
	} {
		if info, err := os.Stat(candidate); err == nil && info.Size() > 0 {
			return true
		}
	}
	return false
}

// SessionProfileInUse reports whether another Chromium process appears to
// own the profile (SingletonLock present and recent).
func SessionProfileInUse(userDataDir string) bool {
	for _, name := range []string{"SingletonLock", "SingletonCookie", "SingletonSocket"} {
		if _, err := os.Lstat(filepath.Join(userDataDir, name)); err == nil {
			return true
		}
	}
	return false
}
