BINARY := colab-runner
INSTALL_DIR := $(HOME)/.local/bin
VERSION ?= $(shell git describe --tags --exact-match 2>/dev/null || echo 0.3.4-dev)
COMMIT ?= $(shell git rev-parse --short HEAD 2>/dev/null || echo none)
DATE ?= $(shell date -u +%Y-%m-%dT%H:%M:%SZ)
LDFLAGS := -s -w -X main.version=$(VERSION) -X main.commit=$(COMMIT) -X main.date=$(DATE)

.PHONY: build install test vet clean release-local

build:
	go build -ldflags "$(LDFLAGS)" -o bin/$(BINARY) ./cmd/colab-runner

install: build
	mkdir -p $(INSTALL_DIR)
	cp bin/$(BINARY) $(INSTALL_DIR)/$(BINARY).tmp
	chmod 755 $(INSTALL_DIR)/$(BINARY).tmp
	mv -f $(INSTALL_DIR)/$(BINARY).tmp $(INSTALL_DIR)/$(BINARY)

test:
	go test -race -v ./...

vet:
	go vet ./...

clean:
	rm -rf bin dist
