package proxy

import (
	"log"
	"sync"
	"time"

	"github.com/Lore-Hex/AllRouter/internal/config"
)

type cloudControl struct {
	mu               sync.Mutex
	configured       config.CloudMode
	effective        config.CloudMode
	disabledBySignal bool
	budgetLogDay     string
}

func newCloudControl(mode config.CloudMode) *cloudControl {
	return &cloudControl{
		configured: mode,
		effective:  mode,
	}
}

func (c *cloudControl) EffectiveMode() config.CloudMode {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.effective
}

func (c *cloudControl) ToggleCloud() config.CloudMode {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.effective == config.CloudOff && c.disabledBySignal {
		c.effective = c.configured
		c.disabledBySignal = false
		log.Printf("cloud egress restored via SIGUSR1")
		return c.effective
	}
	c.effective = config.CloudOff
	c.disabledBySignal = true
	log.Printf("cloud egress DISABLED via SIGUSR1")
	return c.effective
}

func (c *cloudControl) LogBudgetBlockOnce(now time.Time, capMicro int64) {
	c.mu.Lock()
	defer c.mu.Unlock()
	day := utcDay(now.UTC())
	if c.budgetLogDay == day {
		return
	}
	c.budgetLogDay = day
	logf("cloud: daily cloud spend budget exhausted for %s (cap $%s; unpriced cloud usage counts $0 toward the cap)", day, formatUSDLog(capMicro))
}
