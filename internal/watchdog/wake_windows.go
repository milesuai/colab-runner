//go:build windows

package watchdog

import "os"

func subscribeWakeSignal() (<-chan os.Signal, func()) {
	return nil, func() {}
}
