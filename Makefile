BINARY := colab-runner
INSTALL_DIR := $(HOME)/.local/bin

.PHONY: build install test vet clean

build:
	go build -o bin/$(BINARY) ./cmd/colab-runner

install: build
	mkdir -p $(INSTALL_DIR)
	cp bin/$(BINARY) $(INSTALL_DIR)/$(BINARY)

test:
	go test -race -v ./...

vet:
	go vet ./...

clean:
	rm -rf bin
