package archive

import (
	"archive/tar"
	"compress/gzip"
	"fmt"
	"io"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
)

// GitArchiveResult describes a created git archive tarball.
type GitArchiveResult struct {
	ArchivePath string
	CommitSHA   string
	SizeBytes   int64
}

// CreateGitArchive exports a tracked snapshot of repoDir at ref (default HEAD)
// into outPath as a .tar.gz using `git archive`. Automatically excludes untracked
// and gitignored files as well as .git metadata.
func CreateGitArchive(repoDir, ref, outPath string) (*GitArchiveResult, error) {
	if ref == "" {
		ref = "HEAD"
	}
	absRepo, err := filepath.Abs(repoDir)
	if err != nil {
		return nil, fmt.Errorf("resolve repo dir: %w", err)
	}

	shaCmd := exec.Command("git", "-C", absRepo, "rev-parse", "--verify", ref+"^{commit}")
	shaOut, err := shaCmd.CombinedOutput()
	if err != nil {
		return nil, fmt.Errorf("resolve git ref %q in %s: %w: %s", ref, absRepo, err, strings.TrimSpace(string(shaOut)))
	}
	sha := strings.TrimSpace(string(shaOut))

	if err := os.MkdirAll(filepath.Dir(outPath), 0o755); err != nil {
		return nil, fmt.Errorf("mkdir archive dir: %w", err)
	}
	archCmd := exec.Command("git", "-C", absRepo, "archive", "--format=tar.gz", "-o", outPath, sha)
	if out, err := archCmd.CombinedOutput(); err != nil {
		return nil, fmt.Errorf("git archive failed: %w: %s", err, strings.TrimSpace(string(out)))
	}

	fi, err := os.Stat(outPath)
	if err != nil {
		return nil, err
	}
	return &GitArchiveResult{
		ArchivePath: outPath,
		CommitSHA:   sha,
		SizeBytes:   fi.Size(),
	}, nil
}

// PackLocalDir packs localDir into a single .tar.gz at outPath.
// If localDir is inside a git repository, it uses `git ls-files --cached --others --exclude-standard`
// so .gitignore rules are respected automatically while still including uncommitted work.
// Otherwise it walks the directory applying the provided exclude patterns.
func PackLocalDir(localDir, outPath string, excludes []string) (int, int64, error) {
	absDir, err := filepath.Abs(localDir)
	if err != nil {
		return 0, 0, fmt.Errorf("resolve local dir: %w", err)
	}
	info, err := os.Stat(absDir)
	if err != nil || !info.IsDir() {
		return 0, 0, fmt.Errorf("local-dir %q is not a directory", absDir)
	}

	relFiles, usedGit := gitVisibleFiles(absDir)
	if !usedGit {
		var walkErr error
		relFiles, walkErr = walkFilteredFiles(absDir, excludes)
		if walkErr != nil {
			return 0, 0, walkErr
		}
	}

	if err := os.MkdirAll(filepath.Dir(outPath), 0o755); err != nil {
		return 0, 0, err
	}
	f, err := os.Create(outPath)
	if err != nil {
		return 0, 0, err
	}
	defer f.Close()

	gz := gzip.NewWriter(f)
	tw := tar.NewWriter(gz)

	count := 0
	for _, rel := range relFiles {
		rel = filepath.ToSlash(strings.TrimPrefix(rel, "./"))
		if rel == "" || rel == "." {
			continue
		}
		if matchesAnyExclude(rel, excludes) {
			continue
		}
		full := filepath.Join(absDir, filepath.FromSlash(rel))
		linfo, err := os.Lstat(full)
		if err != nil {
			continue
		}
		if linfo.IsDir() {
			continue
		}
		var linkTarget string
		if linfo.Mode()&os.ModeSymlink != 0 {
			linkTarget, err = os.Readlink(full)
			if err != nil {
				return 0, 0, err
			}
		}
		hdr, err := tar.FileInfoHeader(linfo, linkTarget)
		if err != nil {
			return 0, 0, err
		}
		hdr.Name = rel
		if err := tw.WriteHeader(hdr); err != nil {
			return 0, 0, err
		}
		if linfo.Mode().IsRegular() {
			src, err := os.Open(full)
			if err != nil {
				return 0, 0, err
			}
			if _, err := io.Copy(tw, src); err != nil {
				_ = src.Close()
				return 0, 0, err
			}
			_ = src.Close()
		}
		count++
	}

	if err := tw.Close(); err != nil {
		return 0, 0, err
	}
	if err := gz.Close(); err != nil {
		return 0, 0, err
	}
	if err := f.Close(); err != nil {
		return 0, 0, err
	}
	fi, err := os.Stat(outPath)
	if err != nil {
		return 0, 0, err
	}
	return count, fi.Size(), nil
}

func gitVisibleFiles(dir string) ([]string, bool) {
	chk := exec.Command("git", "-C", dir, "rev-parse", "--is-inside-work-tree")
	if out, err := chk.Output(); err != nil || strings.TrimSpace(string(out)) != "true" {
		return nil, false
	}
	cmd := exec.Command("git", "-C", dir, "ls-files", "-z", "--cached", "--others", "--exclude-standard")
	out, err := cmd.Output()
	if err != nil {
		return nil, false
	}
	var files []string
	for _, entry := range strings.Split(string(out), "\x00") {
		if entry != "" {
			files = append(files, entry)
		}
	}
	return files, true
}

func walkFilteredFiles(root string, excludes []string) ([]string, error) {
	var files []string
	err := filepath.WalkDir(root, func(p string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		rel, err := filepath.Rel(root, p)
		if err != nil || rel == "." {
			return nil
		}
		rel = filepath.ToSlash(rel)
		if d.IsDir() {
			if d.Name() == ".git" || matchesAnyExclude(rel+"/", excludes) {
				return filepath.SkipDir
			}
			return nil
		}
		if !matchesAnyExclude(rel, excludes) {
			files = append(files, rel)
		}
		return nil
	})
	return files, err
}

func matchesAnyExclude(rel string, patterns []string) bool {
	parts := strings.Split(strings.TrimSuffix(rel, "/"), "/")
	base := parts[len(parts)-1]
	for _, raw := range patterns {
		pat := strings.TrimSpace(raw)
		if pat == "" || strings.HasPrefix(pat, "#") {
			continue
		}
		// Handle directory globs like ".venv/**" or "node_modules/**"
		if strings.HasSuffix(pat, "/**") {
			prefix := strings.TrimSuffix(pat, "/**")
			if rel == prefix || strings.HasPrefix(rel, prefix+"/") {
				return true
			}
			for _, seg := range parts {
				if seg == prefix {
					return true
				}
			}
			continue
		}
		if ok, _ := filepath.Match(pat, rel); ok {
			return true
		}
		if ok, _ := filepath.Match(pat, base); ok {
			return true
		}
	}
	return false
}
