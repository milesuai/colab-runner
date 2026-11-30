//go:build !windows

package watchdog

import (
	"os"
	"os/signal"
	"syscall"
)

func subscribeWakeSignal() (<-chan os.Signal, func()) {
	ch := make(chan os.Signal, 1)
	signal.Notify(ch, syscall.SIGUSR1)
	return ch, func() {
		signal.Stop(ch)
	}
}
