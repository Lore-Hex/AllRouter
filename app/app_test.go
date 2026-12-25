package app

import (
	"bytes"
	"context"
	"errors"
	"io"
	"log"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"sync"
	"testing"

	"github.com/Lore-Hex/AllRouter/internal/autodetect"
	"github.com/Lore-Hex/AllRouter/internal/config"
	"github.com/Lore-Hex/AllRouter/internal/proxy"
)

func TestPrintBootBannerGolden(t *testing.T) {
	var out bytes.Buffer
	printBootBanner(&out, "v1.2.3", config.Config{
		TRAPIKey:           "tr-key",
		TRBaseURL:          "https://api.quillrouter.com/v1",
		Cloud:              config.CloudExplicit,
		MaxCloudSpendMicro: 1_250_000,
	}, []localBannerInfo{{
		URL:             "http://127.0.0.1:11434/v1",
		Flavor:          "Ollama",
		ModelCount:      3,
		ModelCountKnown: true,
		Autodetected:    true,
	}}, proxy.SavingsTotals{
		SavedUSDMicro:      12_345_678,
		CloudSpendUSDMicro: 123_456,
		TopReference:       "gpt-4o",
		HasHistory:         true,
	})

	got := out.String()
	for _, want := range []string{
		"AllRouter v1.2.3",
		"local: detected Ollama at http://127.0.0.1:11434/v1 (3 models)",
		"cloud: api.quillrouter.com",
		"mode: cloud=explicit, max-cloud-spend=$1.250000/day",
		"savings: saved $12.345678 (ref: gpt-4o), cloud spend $0.123456",
		"Point your tools at http://127.0.0.1:8383/v1",
	} {
		if !strings.Contains(got, want) {
			t.Fatalf("banner missing %q:\n%s", want, got)
		}
	}
	if lines := strings.Count(strings.TrimSpace(got), "\n") + 1; lines > 10 {
		t.Fatalf("banner has %d lines, want <= 10:\n%s", lines, got)
	}
}

func TestClientBaseURLUsesConfiguredListener(t *testing.T) {
	for _, test := range []struct {
		listen string
		want   string
	}{
		{listen: ":8383", want: "http://localhost:8383/v1"},
		{listen: "0.0.0.0:9000", want: "http://localhost:9000/v1"},
		{listen: "127.0.0.1:18383", want: "http://127.0.0.1:18383/v1"},
		{listen: "[::1]:8383", want: "http://[::1]:8383/v1"},
	} {
		if got := clientBaseURL(test.listen); got != test.want {
			t.Fatalf("clientBaseURL(%q) = %q, want %q", test.listen, got, test.want)
		}
	}
}

func TestConfiguredLocalInfoDoesNotRequireProbe(t *testing.T) {
	info := configuredLocalInfo("127.0.0.1:11434")
	if info.URL != "http://127.0.0.1:11434/v1" {
		t.Fatalf("URL = %q", info.URL)
	}
	if info.Flavor != "Ollama" {
		t.Fatalf("Flavor = %q", info.Flavor)
	}
	if info.ModelCountKnown {
		t.Fatal("ModelCountKnown = true, want false")
	}
}

func TestModeDisplayBackupRouter(t *testing.T) {
	got := modeDisplay(config.Config{
		Preset:       config.PresetBackupRouter,
		BackupModels: []string{"moonshotai/kimi-k3", "z-ai/glm-5.2"},
		Cloud:        config.CloudAuto,
	})
	want := "preset=backuprouter, backups=moonshotai/kimi-k3,z-ai/glm-5.2"
	if got != want {
		t.Fatalf("modeDisplay() = %q, want %q", got, want)
	}
}

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(req *http.Request) (*http.Response, error) { return f(req) }

func TestAutodetectProbeReturnsModelIDsForStartupSeed(t *testing.T) {
	client := &http.Client{Transport: roundTripFunc(func(req *http.Request) (*http.Response, error) {
		rec := httptest.NewRecorder()
		rec.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(rec, `{"object":"list","data":[{"id":"small"},{"id":"big"}]}`)
		resp := rec.Result()
		resp.Request = req
		return resp, nil
	})}
	res, err := autodetect.ProbeServer(context.Background(), autodetect.Probe{Name: "Ollama", URL: "http://127.0.0.1:11434"}, 0, client)
	if err != nil {
		t.Fatalf("ProbeServer() error = %v", err)
	}
	want := []string{"small", "big"}
	if !reflect.DeepEqual(res.Models, want) {
		t.Fatalf("Models = %v, want %v", res.Models, want)
	}
	seeded := startupModels([]localBannerInfo{
		{URL: res.URL, ModelCountKnown: true, Models: res.Models},
		{URL: "http://127.0.0.1:1234/v1", ModelCountKnown: false},
	})
	if len(seeded) != 1 || !reflect.DeepEqual(seeded[res.URL], want) {
		t.Fatalf("startupModels = %#v", seeded)
	}
}

func TestPrintBootBannerRedactsLocalCredentials(t *testing.T) {
	var out bytes.Buffer
	printBootBanner(&out, "v1.0.0", config.Config{}, []localBannerInfo{{
		URL:             "http://me:secret@host:11434/v1",
		Flavor:          "Ollama",
		ModelCount:      2,
		ModelCountKnown: true,
	}}, proxy.SavingsTotals{})
	got := out.String()
	if strings.Contains(got, "me") || strings.Contains(got, "secret") {
		t.Fatalf("banner leaked credentials:\n%s", got)
	}
	if !strings.Contains(got, "http://host:11434/v1") {
		t.Fatalf("banner missing redacted URL:\n%s", got)
	}
}

func TestBackupRouterPresetSkipsAutodetectWithoutLocalURL(t *testing.T) {
	cfg, err := config.Parse(
		[]string{"-preset", "backuprouter"},
		func(k string) (string, bool) {
			if k == "TRUSTEDROUTER_API_KEY" {
				return "tr-key", true
			}
			return "", false
		},
		&bytes.Buffer{},
	)
	if err != nil {
		t.Fatalf("Parse() error = %v", err)
	}
	if !cfg.NoAutodetect {
		t.Fatal("cfg.NoAutodetect = false, want true")
	}
	if locals, _ := discoverLocalServers(context.Background(), &cfg, 0, false, defaultDeps()); len(locals) != 0 || cfg.HasLocal() {
		t.Fatalf("discoverLocalServers() found %v / LocalURL=%q, want none", locals, cfg.LocalURL)
	}
}

type readyNoticeWriter struct {
	mu      sync.Mutex
	buf     bytes.Buffer
	ready   chan struct{}
	marked  bool
	trigger string
	hold    func() // called before the write with the trigger returns
}

func (w *readyNoticeWriter) Write(p []byte) (int, error) {
	w.mu.Lock()
	defer w.mu.Unlock()
	w.buf.Write(p)
	if !w.marked && strings.Contains(w.buf.String(), w.trigger) {
		w.marked = true
		close(w.ready)
		if w.hold != nil {
			w.hold()
		}
	}
	return len(p), nil
}

type failAcceptListener struct {
	addr   *net.TCPAddr
	failCh chan error
	closed chan struct{}
	once   sync.Once
}

func newFailAcceptListener(port int) *failAcceptListener {
	return &failAcceptListener{
		addr:   &net.TCPAddr{IP: net.IPv4(127, 0, 0, 1), Port: port},
		failCh: make(chan error, 1),
		closed: make(chan struct{}),
	}
}

func (l *failAcceptListener) Accept() (net.Conn, error) {
	select {
	case err := <-l.failCh:
		return nil, err
	case <-l.closed:
		return nil, net.ErrClosed
	}
}

func (l *failAcceptListener) Close() error {
	l.once.Do(func() { close(l.closed) })
	return nil
}

func (l *failAcceptListener) Addr() net.Addr { return l.addr }

func TestFailingListenerExitsAndClosesProxy(t *testing.T) {
	var logBuf bytes.Buffer
	log.SetOutput(&logBuf)
	defer log.SetOutput(os.Stderr)

	ln := newFailAcceptListener(45750)
	ready := &readyNoticeWriter{ready: make(chan struct{}), trigger: "Point your tools at"}

	h := newTestHarness(t, nil, http.DefaultTransport)
	h.deps.stderr = ready
	h.deps.stdout = io.Discard
	h.deps.listen = func(string, string) (net.Listener, error) { return ln, nil }

	boom := errors.New("listener failed permanently")
	stateFile := filepath.Join(t.TempDir(), "state.json")
	done := make(chan error, 1)
	go func() {
		done <- runWithDeps([]string{
			"-listen", "127.0.0.1:0", "-no-autodetect",
			"-tr-api-key", "k", "-tr-base-url", "http://127.0.0.1:1/v1", "-tr-catalog-url", "http://127.0.0.1:1/v1",
			"-state-file", stateFile, "-config-file", "",
		}, "v1", h.deps)
	}()

	<-ready.ready
	ln.failCh <- boom

	if err := <-done; !errors.Is(err, boom) {
		t.Fatalf("runWithDeps() error = %v, want %v", err, boom)
	}
	if want := "Point your tools at http://127.0.0.1:45750/v1\n"; !strings.Contains(ready.buf.String(), want) {
		t.Errorf("no %q for a port that the system chose:\n%s", want, ready.buf.String())
	}
	if !strings.Contains(logBuf.String(), "savings: served") {
		t.Fatalf("proxy Close() did not run on listener failure:\n%s", logBuf.String())
	}
}
