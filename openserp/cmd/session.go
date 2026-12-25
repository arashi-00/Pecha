package cmd

import (
	"bufio"
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/karust/openserp/core"
	"github.com/spf13/cobra"
)

// Session commands manage persistent logged-in browser profiles.
//
//	login  opens a headed browser on the platform login page; the human
//	       signs in (password + 2FA stay human) and presses Enter.
//	list   shows configured sessions and whether a profile exists.
//	logout deletes a session's profile directory (requires --yes).
//
// OpenSERP never sees credentials: Chromium stores the session itself.

var sessionCMD = &cobra.Command{
	Use:   "session",
	Short: "Manage logged-in platform sessions (persistent browser profiles)",
}

var sessionLoginCMD = &cobra.Command{
	Use:   "login <name>",
	Short: "Open a headed browser to sign in to a configured session",
	Args:  cobra.ExactArgs(1),
	RunE:  runSessionLogin,
}

var sessionListCMD = &cobra.Command{
	Use:   "list",
	Short: "List configured sessions and profile status",
	Args:  cobra.NoArgs,
	RunE:  runSessionList,
}

var sessionLogoutYes bool

var sessionLogoutCMD = &cobra.Command{
	Use:   "logout <name>",
	Short: "Delete a session's persistent browser profile (requires --yes)",
	Args:  cobra.ExactArgs(1),
	RunE:  runSessionLogout,
}

func findConfiguredSession(name string) (core.SessionProfile, error) {
	session, ok := core.SessionByName(config.Sessions, name)
	if !ok {
		names := make([]string, 0, len(config.Sessions))
		for _, configured := range config.Sessions {
			names = append(names, configured.Name)
		}
		return core.SessionProfile{}, fmt.Errorf(
			"unknown session %q (configured: %s); add it under `sessions:` in config.yaml",
			name, strings.Join(names, ", "),
		)
	}
	return session, nil
}

func runSessionLogin(cmd *cobra.Command, args []string) error {
	session, err := findConfiguredSession(args[0])
	if err != nil {
		return err
	}
	dir := filepath.Clean(core.ExpandSessionDir(session.UserDataDir))
	if core.SessionProfileInUse(dir) {
		return fmt.Errorf(
			"profile %s is in use by another browser (close it, or stop the running server/session browser first)",
			dir,
		)
	}
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return fmt.Errorf("create session profile dir: %w", err)
	}
	_ = os.Chmod(dir, 0o700) // best effort; no-op semantics on Windows

	opts := buildFingerprintBrowserOptions()
	opts.IsHeadless = false // a human must see and drive the login page
	opts.UserDataDir = dir
	opts.PersistentProfile = true
	opts.ProxyURL = "" // session identity is the profile, not a proxy lane
	opts.Timeout = time.Duration(config.App.Timeout) * time.Second

	browser, err := core.NewBrowser(opts)
	if err != nil {
		return fmt.Errorf("launch browser: %w", err)
	}
	defer browser.Close()

	// No deadline: the human may take minutes to sign in, and rod ties the
	// page lifetime to this context.
	ctx := context.Background()
	page, err := browser.Navigate(ctx, session.LoginURL)
	if err != nil {
		return fmt.Errorf("open login page: %w", err)
	}

	_, _ = fmt.Fprintf(cmd.ErrOrStderr(),
		"Sign in to %s in the browser window (password and 2FA are yours).\n"+
			"When the platform home/search page is loaded, press Enter here to finish.\n", session.Name)

	// GUI launchers pipe stdin: a newline written by the host app finishes
	// the login the same way pressing Enter in a terminal does. EOF (closed
	// stdin) also finishes, so automated harnesses cannot hang forever.
	// Closing the browser window manually finishes too: poll page liveness
	// while stdin is being read.
	done := make(chan struct{})
	go func() {
		_, _ = bufio.NewReader(os.Stdin).ReadString('\n')
		close(done)
	}()
	ticker := time.NewTicker(500 * time.Millisecond)
	defer ticker.Stop()
loginWait:
	for {
		select {
		case <-done:
			break loginWait
		case <-ticker.C:
			if _, err := page.Info(); err != nil {
				_, _ = fmt.Fprintln(cmd.ErrOrStderr(), "Browser window closed; finishing sign-in.")
				break loginWait
			}
		}
	}

	_ = browser.ClosePage(ctx, page, 2*time.Second)
	if !core.SessionHasProfile(dir) {
		return fmt.Errorf("session profile %s is empty after login; sign-in may not have completed", dir)
	}
	_, _ = fmt.Fprintf(cmd.ErrOrStderr(), "Session %q saved to %s\n", session.Name, dir)
	return nil
}

func runSessionList(cmd *cobra.Command, _ []string) error {
	if len(config.Sessions) == 0 {
		_, _ = fmt.Fprintln(cmd.ErrOrStderr(), "No sessions configured. Add a `sessions:` section to config.yaml.")
		return nil
	}
	for _, session := range config.Sessions {
		status := "no profile (never signed in)"
		if core.SessionHasProfile(core.ExpandSessionDir(session.UserDataDir)) {
			status = "signed-in profile present"
		}
		_, _ = fmt.Fprintf(cmd.OutOrStdout(), "%s\t%s\t%s\n", session.Name, session.LoginURL, status)
	}
	return nil
}

func runSessionLogout(cmd *cobra.Command, args []string) error {
	session, err := findConfiguredSession(args[0])
	if err != nil {
		return err
	}
	if !sessionLogoutYes {
		return fmt.Errorf("refusing to delete %s without --yes", session.UserDataDir)
	}
	dir := filepath.Clean(core.ExpandSessionDir(session.UserDataDir))
	if dir == "" || dir == "." || dir == string(filepath.Separator) {
		return fmt.Errorf("refusing to delete unsafe session dir %q", session.UserDataDir)
	}
	if err := os.RemoveAll(dir); err != nil {
		return fmt.Errorf("delete session profile: %w", err)
	}
	_, _ = fmt.Fprintf(cmd.ErrOrStderr(), "Session %q profile deleted.\n", session.Name)
	return nil
}

func init() {
	sessionLogoutCMD.Flags().BoolVar(&sessionLogoutYes, "yes", false, "Confirm deleting the persistent profile directory")
	sessionCMD.AddCommand(sessionLoginCMD, sessionListCMD, sessionLogoutCMD)
	RootCmd.AddCommand(sessionCMD)
}
