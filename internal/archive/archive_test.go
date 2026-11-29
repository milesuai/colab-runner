package archive

import (
	"archive/tar"
	"compress/gzip"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"testing"
)

func listTarEntries(t *testing.T, path string) map[string]string {
	t.Helper()
	f, err := os.Open(path)
	if err != nil {
		t.Fatalf("open tar: %v", err)
	}
	defer f.Close()
	gz, err := gzip.NewReader(f)
	if err != nil {
		t.Fatalf("gzip: %v", err)
	}
	defer gz.Close()
	tr := tar.NewReader(gz)
	got := map[string]string{}
	for {
		hdr, err := tr.Next()
		if err == io.EOF {
			break
		}
		if err != nil {
			t.Fatalf("tar next: %v", err)
		}
		if hdr.Typeflag == tar.TypeReg {
			b, _ := io.ReadAll(tr)
			got[hdr.Name] = string(b)
		}
	}
	return got
}

func runGit(t *testing.T, dir string, args ...string) {
	t.Helper()
	cmd := exec.Command("git", append([]string{"-C", dir}, args...)...)
	cmd.Env = append(os.Environ(),
		"GIT_AUTHOR_NAME=Test",
		"GIT_AUTHOR_EMAIL=test@example.com",
		"GIT_COMMITTER_NAME=Test",
		"GIT_COMMITTER_EMAIL=test@example.com",
	)
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("git %v failed: %v\n%s", args, err, string(out))
	}
}

func TestCreateGitArchiveAtCommitAndHEAD(t *testing.T) {
	repo := t.TempDir()
	runGit(t, repo, "init", "-b", "main")
	_ = os.WriteFile(filepath.Join(repo, ".gitignore"), []byte("ignored.dat\n"), 0o644)
	_ = os.WriteFile(filepath.Join(repo, "app.py"), []byte("v1\n"), 0o644)
	_ = os.WriteFile(filepath.Join(repo, "ignored.dat"), []byte("secret\n"), 0o644)
	runGit(t, repo, "add", ".gitignore", "app.py")
	runGit(t, repo, "commit", "-m", "v1")

	cmd := exec.Command("git", "-C", repo, "rev-parse", "HEAD")
	sha1Bytes, _ := cmd.Output()
	sha1 := string(sha1Bytes[:len(sha1Bytes)-1])

	// Second commit + untracked file
	_ = os.WriteFile(filepath.Join(repo, "app.py"), []byte("v2\n"), 0o644)
	_ = os.WriteFile(filepath.Join(repo, "untracked.tmp"), []byte("junk\n"), 0o644)
	runGit(t, repo, "add", "app.py")
	runGit(t, repo, "commit", "-m", "v2")

	// Export at commit 1
	out1 := filepath.Join(t.TempDir(), "c1.tar.gz")
	res1, err := CreateGitArchive(repo, sha1, out1)
	if err != nil {
		t.Fatalf("CreateGitArchive sha1: %v", err)
	}
	if res1.CommitSHA != sha1 {
		t.Fatalf("sha mismatch: got %q want %q", res1.CommitSHA, sha1)
	}
	entries1 := listTarEntries(t, out1)
	if entries1["app.py"] != "v1\n" {
		t.Fatalf("expected v1, got %q", entries1["app.py"])
	}
	if _, ok := entries1["ignored.dat"]; ok {
		t.Fatalf("ignored file leaked into git archive")
	}
	if _, ok := entries1["untracked.tmp"]; ok {
		t.Fatalf("untracked file leaked into git archive")
	}

	// Export at HEAD (v2)
	out2 := filepath.Join(t.TempDir(), "head.tar.gz")
	if _, err := CreateGitArchive(repo, "HEAD", out2); err != nil {
		t.Fatalf("CreateGitArchive HEAD: %v", err)
	}
	entries2 := listTarEntries(t, out2)
	if entries2["app.py"] != "v2\n" {
		t.Fatalf("expected v2 at HEAD, got %q", entries2["app.py"])
	}
}

func TestPackLocalDirRespectsGitignoreAndExcludes(t *testing.T) {
	dir := t.TempDir()
	runGit(t, dir, "init", "-b", "main")
	_ = os.WriteFile(filepath.Join(dir, ".gitignore"), []byte("secret_cache/\n"), 0o644)
	_ = os.MkdirAll(filepath.Join(dir, "secret_cache"), 0o755)
	_ = os.WriteFile(filepath.Join(dir, "secret_cache", "x.bin"), []byte("nope"), 0o644)
	_ = os.MkdirAll(filepath.Join(dir, "src"), 0o755)
	_ = os.WriteFile(filepath.Join(dir, "src", "main.py"), []byte("print(1)\n"), 0o644)
	_ = os.WriteFile(filepath.Join(dir, "draft.py"), []byte("uncommitted\n"), 0o644)

	out := filepath.Join(t.TempDir(), "local.tar.gz")
	count, size, err := PackLocalDir(dir, out, []string{"*.tmp"})
	if err != nil {
		t.Fatalf("PackLocalDir: %v", err)
	}
	if count < 2 || size == 0 {
		t.Fatalf("unexpected count=%d size=%d", count, size)
	}
	entries := listTarEntries(t, out)
	if entries["src/main.py"] != "print(1)\n" || entries["draft.py"] != "uncommitted\n" {
		t.Fatalf("missing expected files: %+v", entries)
	}
	if _, ok := entries["secret_cache/x.bin"]; ok {
		t.Fatalf("gitignored file should be excluded")
	}
}
