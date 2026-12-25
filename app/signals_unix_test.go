//go:build !windows

package app

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"io"
	"log"
	"net"
	"net/http"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"strings"
	"syscall"
	"testing"
	"time"
)

func fetchPipeStatsMode(t *testing.T, client *http.Client, baseURL string) string {
	t.Helper()
	resp, err := client.Get(baseURL + "/stats")
	if err != nil {
		t.Fatalf("GET /stats error = %v", err)
	}
	defer resp.Body.Close()
	var stats struct {
		CloudMode string `json:"cloud_mode"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&stats); err != nil {
		t.Fatalf("decode /stats: %v", err)
	}
	return stats.CloudMode
}

func TestHangupStopsServerCleanly(t *testing.T) {
	// Keep an early SIGHUP from terminating the test binary before runWithDeps
	// installs its own handler.
	hupGuard := make(chan os.Signal, 1)
	signal.Notify(hupGuard, syscall.SIGHUP)
	defer signal.Stop(hupGuard)

	var logBuf bytes.Buffer
	log.SetOutput(&logBuf)
	defer log.SetOutput(os.Stderr)

	pl := newPipeListener(45701)
	ready := &readyNoticeWriter{ready: make(chan struct{}), trigger: "Point your tools at"}

	h := newTestHarness(t, nil, http.DefaultTransport)
	h.deps.stderr = ready
	h.deps.stdout = io.Discard
	h.deps.listen = func(string, string) (net.Listener, error) { return pl, nil }

	reqCtx, cancelReq := context.WithCancel(context.Background())
	defer cancelReq()
	var runErr error
	exited := make(chan struct{})
	go func() {
		runErr = runWithDeps([]string{
			"-listen", "127.0.0.1:0", "-no-autodetect",
			"-tr-api-key", "k", "-tr-base-url", "http://127.0.0.1:1/v1", "-tr-catalog-url", "http://127.0.0.1:1/v1",
			"-state-file", "", "-config-file", "",
		}, "v1", h.deps)
		cancelReq()
		close(exited)
	}()

	<-ready.ready
	client := &http.Client{Transport: &http.Transport{DialContext: pl.DialContext, DisableKeepAlives: true}}
	for {
		if err := syscall.Kill(os.Getpid(), syscall.SIGHUP); err != nil {
			t.Fatal(err)
		}
		<-hupGuard
		select {
		case <-exited:
			if runErr != nil {
				t.Fatalf("runWithDeps() error = %v", runErr)
			}
			if strings.Contains(logBuf.String(), "SIGHUP") {
				t.Fatalf("unexpected SIGHUP cloud-toggle log: %s", logBuf.String())
			}
			return
		default:
			req, _ := http.NewRequestWithContext(reqCtx, http.MethodGet, "http://127.0.0.1:45701/stats", nil)
			if resp, err := client.Do(req); err == nil {
				var stats struct {
					Mode string `json:"cloud_mode"`
				}
				_ = json.NewDecoder(resp.Body).Decode(&stats)
				resp.Body.Close()
				if stats.Mode == "off" {
					t.Fatal("SIGHUP toggled cloud off instead of stopping the server")
				}
			}
		}
	}
}

func TestIgnoredHangupUnderNohupKeepsServerRunning(t *testing.T) {
	signal.Ignore(syscall.SIGHUP)
	defer signal.Reset(syscall.SIGHUP)

	termGuard := make(chan os.Signal, 1)
	signal.Notify(termGuard, syscall.SIGTERM)
	defer signal.Stop(termGuard)

	pl := newPipeListener(45702)
	ready := &readyNoticeWriter{ready: make(chan struct{}), trigger: "Point your tools at"}

	h := newTestHarness(t, nil, http.DefaultTransport)
	h.deps.stderr = ready
	h.deps.stdout = io.Discard
	h.deps.listen = func(string, string) (net.Listener, error) { return pl, nil }

	done := make(chan error, 1)
	go func() {
		done <- runWithDeps([]string{
			"-listen", "127.0.0.1:0", "-no-autodetect",
			"-tr-api-key", "k", "-tr-base-url", "http://127.0.0.1:1/v1", "-tr-catalog-url", "http://127.0.0.1:1/v1",
			"-state-file", "", "-config-file", "",
		}, "v1", h.deps)
	}()

	<-ready.ready
	if err := syscall.Kill(os.Getpid(), syscall.SIGHUP); err != nil {
		t.Fatal(err)
	}

	client := &http.Client{Transport: &http.Transport{DialContext: pl.DialContext}}
	if mode := fetchPipeStatsMode(t, client, "http://127.0.0.1:45702"); mode != "auto" {
		t.Fatalf("cloud_mode after ignored SIGHUP = %q, want auto", mode)
	}
	select {
	case err := <-done:
		t.Fatalf("server exited after ignored SIGHUP: %v", err)
	default:
	}

	for {
		if err := syscall.Kill(os.Getpid(), syscall.SIGTERM); err != nil {
			t.Fatal(err)
		}
		<-termGuard
		select {
		case err := <-done:
			if err != nil {
				t.Fatalf("runWithDeps() shutdown error = %v", err)
			}
			return
		default:
		}
	}
}

func TestSIGUSR1TogglesCloudEgress(t *testing.T) {
	usr1Guard := make(chan os.Signal, 1)
	signal.Notify(usr1Guard, syscall.SIGUSR1)
	defer signal.Stop(usr1Guard)

	termGuard := make(chan os.Signal, 1)
	signal.Notify(termGuard, syscall.SIGTERM)
	defer signal.Stop(termGuard)

	pl := newPipeListener(45703)
	toggle := func() {
		if err := syscall.Kill(os.Getpid(), syscall.SIGUSR1); err != nil {
			t.Error(err)
			return
		}
		<-usr1Guard
	}
	// The first signal comes as soon as the start message can be read. One signal
	// for each change: one too many would undo it.
	ready := &readyNoticeWriter{ready: make(chan struct{}), trigger: "Point your tools at", hold: toggle}

	h := newTestHarness(t, nil, http.DefaultTransport)
	h.deps.stderr = ready
	h.deps.stdout = io.Discard
	h.deps.listen = func(string, string) (net.Listener, error) { return pl, nil }

	done := make(chan error, 1)
	go func() {
		done <- runWithDeps([]string{
			"-listen", "127.0.0.1:0", "-no-autodetect",
			"-tr-api-key", "k", "-tr-base-url", "http://127.0.0.1:1/v1", "-tr-catalog-url", "http://127.0.0.1:1/v1",
			"-state-file", "", "-config-file", "",
		}, "v1", h.deps)
	}()

	<-ready.ready
	client := &http.Client{Transport: &http.Transport{DialContext: pl.DialContext}}

	hung := time.After(time.Minute) // only a guard against a signal that got lost
	waitFor := func(mode string) {
		for fetchPipeStatsMode(t, client, "http://127.0.0.1:45703") != mode {
			select {
			case err := <-done:
				t.Fatalf("server exited on SIGUSR1: %v", err)
			case <-hung:
				t.Fatalf("cloud_mode never became %q", mode)
			default:
			}
		}
	}
	waitFor("off")
	toggle()
	waitFor("auto")

	for {
		if err := syscall.Kill(os.Getpid(), syscall.SIGTERM); err != nil {
			t.Fatal(err)
		}
		<-termGuard
		select {
		case err := <-done:
			if err != nil {
				t.Fatalf("runWithDeps() shutdown error = %v", err)
			}
			return
		default:
		}
	}
}

func TestLauncherHangupCleansUpSettingsAndRespectsNohup(t *testing.T) {
	if mode := os.Getenv("ALLROUTER_HUP_HELPER"); mode != "" {
		if mode == "ignored" {
			signal.Ignore(syscall.SIGHUP)
		}
		script := filepath.Join(t.TempDir(), "fake-claude.sh")
		body := "#!/bin/sh\necho \"READY:$2\"\nexec cat\n"
		if mode == "ignored" {
			body = "#!/bin/sh\necho \"READY:$2\"\nread line\necho \"GOT:$line\"\n"
		}
		if err := os.WriteFile(script, []byte(body), 0o700); err != nil {
			t.Fatal(err)
		}
		h := newTestHarness(t, nil, ollamaSingleModelRT("qwen3:32b", 65536, 131072, []string{"completion", "tools"}))
		h.deps.stdin = os.Stdin
		h.deps.stdout = os.Stdout
		h.deps.stderr = io.Discard
		h.deps.runTool = defaultRunTool
		h.deps.lookPath = func(string) (string, error) { return script, nil }
		_ = runWithDeps([]string{"claude"}, "v1", h.deps)
		return
	}

	startHelper := func(t *testing.T, mode string) (*exec.Cmd, io.WriteCloser, *bufio.Scanner, string) {
		t.Helper()
		if mode == "default" {
			// If the test runner started with SIGHUP ignored, Notify installs a Go
			// handler so exec resets SIGHUP to SIG_DFL in the child helper.
			hup := make(chan os.Signal, 1)
			signal.Notify(hup, syscall.SIGHUP)
			defer signal.Stop(hup)
		}
		cmd := exec.Command(os.Args[0], "-test.run=^TestLauncherHangupCleansUpSettingsAndRespectsNohup$")
		cmd.Env = append(os.Environ(), "ALLROUTER_HUP_HELPER="+mode)
		stdin, err := cmd.StdinPipe()
		if err != nil {
			t.Fatal(err)
		}
		stdout, err := cmd.StdoutPipe()
		if err != nil {
			t.Fatal(err)
		}
		if err := cmd.Start(); err != nil {
			t.Fatal(err)
		}
		scanner := bufio.NewScanner(stdout)
		for scanner.Scan() {
			if path, ok := strings.CutPrefix(scanner.Text(), "READY:"); ok {
				return cmd, stdin, scanner, path
			}
		}
		t.Fatalf("helper(%s) exited before READY (scan err=%v, wait=%v)", mode, scanner.Err(), cmd.Wait())
		return nil, nil, nil, ""
	}

	t.Run("SIGHUP waits for tool and deletes temporary settings file", func(t *testing.T) {
		cmd, stdin, _, settingsPath := startHelper(t, "default")
		defer stdin.Close()
		t.Cleanup(func() { _ = os.RemoveAll(filepath.Dir(settingsPath)) })

		if _, err := os.Stat(settingsPath); err != nil {
			t.Fatalf("settings file %s missing before SIGHUP: %v", settingsPath, err)
		}
		if err := cmd.Process.Signal(syscall.SIGHUP); err != nil {
			t.Fatal(err)
		}
		if err := cmd.Wait(); err != nil {
			t.Fatalf("helper wait err = %v, want clean exit after handling SIGHUP", err)
		}
		if _, err := os.Stat(settingsPath); !os.IsNotExist(err) {
			t.Fatalf("settings file %s still exists after SIGHUP: stat err=%v", settingsPath, err)
		}
	})

	t.Run("ignored SIGHUP under nohup stays ignored", func(t *testing.T) {
		cmd, stdin, scanner, settingsPath := startHelper(t, "ignored")
		t.Cleanup(func() { _ = os.RemoveAll(filepath.Dir(settingsPath)) })

		if err := cmd.Process.Signal(syscall.SIGHUP); err != nil {
			t.Fatal(err)
		}
		if _, err := io.WriteString(stdin, "still-alive\n"); err != nil {
			t.Fatal(err)
		}
		_ = stdin.Close()

		var gotLine bool
		for scanner.Scan() {
			if scanner.Text() == "GOT:still-alive" {
				gotLine = true
				break
			}
		}
		if err := cmd.Wait(); err != nil {
			t.Fatalf("helper wait err = %v", err)
		}
		if !gotLine {
			t.Fatal("tool did not survive ignored SIGHUP under nohup")
		}
		if _, err := os.Stat(settingsPath); !os.IsNotExist(err) {
			t.Fatalf("settings file %s still exists after exit: stat err=%v", settingsPath, err)
		}
	})
}
