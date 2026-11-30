#!/bin/sh
# colab-runner installer (macOS & Linux)
# Usage:
#   curl -fsSL https://milesuai.github.io/colab-runner/install.sh | sh
#   curl -fsSL https://milesuai.github.io/colab-runner/install.sh | VERSION=v0.1.0 sh
#   curl -fsSL https://milesuai.github.io/colab-runner/install.sh | INSTALL_DIR=/usr/local/bin sh

set -eu

REPO="milesuai/colab-runner"
BINARY="colab-runner"
INSTALL_DIR="${INSTALL_DIR:-$HOME/.local/bin}"
VERSION="${VERSION:-}"

need_cmd() {
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "error: required command '$1' not found" >&2
    exit 1
  fi
}

need_cmd curl
need_cmd tar

OS="$(uname -s | tr '[:upper:]' '[:lower:]')"
case "$OS" in
  darwin) OS="darwin" ;;
  linux) OS="linux" ;;
  *)
    echo "error: unsupported OS '$OS' (use Windows zip from GitHub Releases or 'go install')" >&2
    exit 1
    ;;
esac

ARCH="$(uname -m)"
case "$ARCH" in
  x86_64|amd64) ARCH="amd64" ;;
  arm64|aarch64) ARCH="arm64" ;;
  *)
    echo "error: unsupported architecture '$ARCH'" >&2
    exit 1
    ;;
esac

if [ -z "$VERSION" ]; then
  # Resolve latest release tag via redirect (avoids unauthenticated GitHub API rate limits)
  LATEST_URL="$(curl -fsSI -o /dev/null -w '%{url_effective}' -L "https://github.com/${REPO}/releases/latest")"
  VERSION="${LATEST_URL##*/}"
  case "$VERSION" in
    v[0-9]*) ;;
    *)
      echo "error: could not resolve latest release tag from ${LATEST_URL}" >&2
      echo "tip: install via Go instead: go install github.com/${REPO}/cmd/${BINARY}@latest" >&2
      exit 1
      ;;
  esac
fi

case "$VERSION" in
  v*) TAG="$VERSION"; VER="${VERSION#v}" ;;
  *)  TAG="v$VERSION"; VER="$VERSION" ;;
esac

ARCHIVE="${BINARY}_${VER}_${OS}_${ARCH}.tar.gz"
BASE_URL="https://github.com/${REPO}/releases/download/${TAG}"

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT INT TERM

echo "Downloading ${BINARY} ${TAG} (${OS}/${ARCH})..."
curl -fsSL "${BASE_URL}/${ARCHIVE}" -o "${TMP_DIR}/${ARCHIVE}"
curl -fsSL "${BASE_URL}/checksums.txt" -o "${TMP_DIR}/checksums.txt"

EXPECTED="$(awk -v f="$ARCHIVE" '$2 == f { print $1 }' "${TMP_DIR}/checksums.txt")"
if [ -z "$EXPECTED" ]; then
  echo "error: checksum entry for ${ARCHIVE} not found in checksums.txt" >&2
  exit 1
fi

if command -v sha256sum >/dev/null 2>&1; then
  ACTUAL="$(sha256sum "${TMP_DIR}/${ARCHIVE}" | awk '{ print $1 }')"
elif command -v shasum >/dev/null 2>&1; then
  ACTUAL="$(shasum -a 256 "${TMP_DIR}/${ARCHIVE}" | awk '{ print $1 }')"
else
  echo "error: neither sha256sum nor shasum found to verify download" >&2
  exit 1
fi

if [ "$EXPECTED" != "$ACTUAL" ]; then
  echo "error: SHA-256 mismatch for ${ARCHIVE}" >&2
  echo "  expected: ${EXPECTED}" >&2
  echo "  actual:   ${ACTUAL}" >&2
  exit 1
fi
echo "SHA-256 verified."

tar -xzf "${TMP_DIR}/${ARCHIVE}" -C "${TMP_DIR}"
mkdir -p "${INSTALL_DIR}"
install -m 0755 "${TMP_DIR}/${BINARY}" "${INSTALL_DIR}/${BINARY}.tmp"
mv -f "${INSTALL_DIR}/${BINARY}.tmp" "${INSTALL_DIR}/${BINARY}"

echo "Installed to ${INSTALL_DIR}/${BINARY}"
"${INSTALL_DIR}/${BINARY}" version

case ":${PATH}:" in
  *":${INSTALL_DIR}:"*) ;;
  *)
    echo ""
    echo "Note: ${INSTALL_DIR} is not in your PATH. Add this to ~/.zshrc or ~/.bashrc:"
    echo "  export PATH=\"${INSTALL_DIR}:\$PATH\""
    ;;
esac
