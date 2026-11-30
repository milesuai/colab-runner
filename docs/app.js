(function () {
  const REPO = "milesuai/colab-runner";
  const RELEASE_API = `https://api.github.com/repos/${REPO}/releases/latest`;
  const RELEASES_URL = `https://github.com/${REPO}/releases`;

  // --- Theme Toggle ---
  const root = document.documentElement;
  const savedTheme = localStorage.getItem("colab-runner-theme");
  if (savedTheme === "light" || savedTheme === "dark") {
    root.setAttribute("data-theme", savedTheme);
  } else if (window.matchMedia && window.matchMedia("(prefers-color-scheme: light)").matches) {
    root.setAttribute("data-theme", "light");
  }

  const themeBtn = document.getElementById("theme-toggle");
  function syncThemeLabel() {
    if (!themeBtn) return;
    const isLight = root.getAttribute("data-theme") === "light";
    themeBtn.textContent = isLight ? "Dark" : "Light";
    themeBtn.setAttribute("aria-label", isLight ? "Switch to dark mode" : "Switch to light mode");
  }
  syncThemeLabel();

  if (themeBtn) {
    themeBtn.addEventListener("click", () => {
      const next = root.getAttribute("data-theme") === "light" ? "dark" : "light";
      root.setAttribute("data-theme", next);
      localStorage.setItem("colab-runner-theme", next);
      syncThemeLabel();
    });
  }

  // --- Audience Switcher (Human vs AI Agent) ---
  const audienceBtns = document.querySelectorAll("[data-audience]");
  const humanPanel = document.getElementById("panel-human");
  const agentPanel = document.getElementById("panel-agent");

  function setAudience(mode) {
    audienceBtns.forEach((b) => b.classList.toggle("active", b.dataset.audience === mode));
    if (humanPanel) humanPanel.classList.toggle("hidden", mode !== "human");
    if (agentPanel) agentPanel.classList.toggle("hidden", mode !== "agent");
  }

  audienceBtns.forEach((btn) => {
    btn.addEventListener("click", () => setAudience(btn.dataset.audience));
  });

  if (window.location.hash === "#agents") {
    setAudience("agent");
  }

  // --- Generic Tab Groups ---
  document.querySelectorAll("[data-tab-group]").forEach((group) => {
    const buttons = group.querySelectorAll("[data-tab]");
    const panes = group.querySelectorAll("[data-tab-pane]");
    buttons.forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = btn.dataset.tab;
        buttons.forEach((b) => b.classList.toggle("active", b === btn));
        panes.forEach((p) => p.classList.toggle("hidden", p.dataset.tabPane !== target));
      });
    });
  });

  // --- Copy Buttons ---
  document.querySelectorAll(".code-block").forEach((block) => {
    const pre = block.querySelector("pre");
    if (!pre) return;
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "copy-btn";
    btn.textContent = "Copy";
    btn.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(pre.innerText.trim());
        btn.textContent = "Copied";
        btn.classList.add("copied");
        setTimeout(() => {
          btn.textContent = "Copy";
          btn.classList.remove("copied");
        }, 1600);
      } catch (_) {
        btn.textContent = "Select & Copy";
      }
    });
    block.appendChild(btn);
  });

  // --- Interactive Command Builder ---
  const elSession = document.getElementById("b-session");
  const elGpu = document.getElementById("b-gpu");
  const elCodeMode = document.getElementById("b-code-mode");
  const elSetup = document.getElementById("b-setup");
  const elCmd = document.getElementById("b-cmd");
  const elDetach = document.getElementById("b-detach");
  const elRetryInf = document.getElementById("b-retry-inf");
  const elMinVram = document.getElementById("b-min-vram");
  const elIdleHold = document.getElementById("b-idle-hold");
  const elOutput = document.getElementById("builder-output");

  function shellQuote(s) {
    return `"${s.replace(/\\/g, "\\\\").replace(/"/g, '\\"')}"`;
  }

  function updateBuilder() {
    if (!elOutput) return;
    const session = (elSession.value || "myjob").trim();
    const gpu = elGpu.value;
    const codeMode = elCodeMode.value;
    const setup = elSetup.value.trim();
    const cmd = (elCmd.value || "python3 -u train.py").trim();

    const lines = [`colab-runner start -s ${session}`];
    if (gpu && gpu !== "CPU") {
      lines.push(`  --gpu ${gpu}`);
    }
    if (elMinVram && elMinVram.checked) {
      lines.push("  --min-vram-gb 70");
    }
    if (elRetryInf && elRetryInf.checked) {
      lines.push("  --acquire-retries 0 --acquire-interval 30");
    }
    if (elIdleHold && elIdleHold.checked) {
      lines.push("  --idle-timeout 30m");
    }
    if (codeMode === "git") {
      lines.push("  --git-repo . --git-ref HEAD");
    } else if (codeMode === "local") {
      lines.push("  --local-dir .");
    }
    if (setup) {
      lines.push(`  --setup ${shellQuote(setup)}`);
    }
    lines.push(`  --cmd ${shellQuote(cmd)}`);
    if (elDetach && elDetach.checked) {
      lines.push("  --detach");
    }

    elOutput.textContent = lines.join(" \\\n");
  }

  [elSession, elGpu, elCodeMode, elSetup, elCmd, elDetach, elRetryInf, elMinVram, elIdleHold].forEach((el) => {
    if (el) el.addEventListener("input", updateBuilder);
    if (el) el.addEventListener("change", updateBuilder);
  });
  updateBuilder();

  // --- Searchable CLI Flag Filter ---
  const flagSearch = document.getElementById("flag-search");
  const flagRows = document.querySelectorAll("#start-flags-table tbody tr");
  if (flagSearch) {
    flagSearch.addEventListener("input", () => {
      const q = flagSearch.value.trim().toLowerCase();
      flagRows.forEach((row) => {
        const match = !q || row.textContent.toLowerCase().includes(q);
        row.classList.toggle("hidden", !match);
      });
    });
  }

  // --- Live GitHub Releases Loader ---
  const versionBadge = document.getElementById("latest-version-badge");
  const releaseMeta = document.getElementById("release-meta-text");
  const downloadCards = document.querySelectorAll("[data-asset-suffix]");

  async function loadLatestRelease() {
    try {
      const res = await fetch(RELEASE_API, { headers: { Accept: "application/vnd.github+json" } });
      if (!res.ok) return;
      const data = await res.json();
      const tag = data.tag_name;
      if (!tag) return;

      if (versionBadge) {
        versionBadge.textContent = `Latest: ${tag}`;
      }
      if (releaseMeta) {
        const pub = data.published_at ? new Date(data.published_at).toISOString().slice(0, 10) : "";
        releaseMeta.innerHTML = `Showing release <strong>${tag}</strong>${pub ? ` (${pub})` : ""} · <a href="${data.html_url || RELEASES_URL}" target="_blank" rel="noopener">Release notes &amp; all versions →</a>`;
      }

      const assets = Array.isArray(data.assets) ? data.assets : [];
      downloadCards.forEach((card) => {
        const suffix = card.dataset.assetSuffix;
        const asset = assets.find((a) => a.name && a.name.endsWith(suffix));
        if (asset && asset.browser_download_url) {
          card.href = asset.browser_download_url;
          const label = card.querySelector("span");
          if (label) {
            const mb = asset.size ? ` · ${(asset.size / (1024 * 1024)).toFixed(1)} MB` : "";
            label.textContent = `${asset.name}${mb}`;
          }
        }
      });
    } catch (_) {
      // Graceful fallback: cards already point to GitHub Releases.
    }
  }

  loadLatestRelease();
})();
