import { escapeHtml } from "./escape";
import { computeRanks, rankBadge } from "./rank";

const $ = (s: string, r: ParentNode = document) => r.querySelector<HTMLElement>(s);
const $$ = (s: string, r: ParentNode = document) => Array.from(r.querySelectorAll<HTMLElement>(s));

const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

function initThemeToggle() {
  $("#theme-toggle")?.addEventListener("click", () => {
    const dark = !document.documentElement.classList.contains("dark");
    document.documentElement.classList.toggle("dark", dark);
    try {
      localStorage.setItem("lb-theme", dark ? "dark" : "light");
    } catch {
      /* storage unavailable */
    }
    window.dispatchEvent(new CustomEvent("lb-theme", { detail: dark }));
  });
}

function countUp(el: HTMLElement) {
  if (el.dataset.counted === "true") return;
  el.dataset.counted = "true";
  const target = parseFloat(el.dataset.countTo || "0");
  const isInt = el.dataset.format === "int";
  const render = (v: number) => {
    el.textContent = isInt ? Math.round(v).toLocaleString("en-US") : v.toFixed(1);
  };
  if (reduceMotion) {
    render(target);
    return;
  }
  const dur = 950;
  const start = performance.now();
  const ease = (x: number) => 1 - Math.pow(1 - x, 3);
  const step = (now: number) => {
    const p = Math.min(1, (now - start) / dur);
    render(target * ease(p));
    if (p < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

function triggerReveal(el: HTMLElement) {
  el.classList.add("in");
  $$(".bar > i", el).forEach((b) => {
    if (b.dataset.w) b.style.width = b.dataset.w;
  });
  $$("[data-count-to]", el).forEach(countUp);
}

function initReveals() {
  const els = $$(".reveal");
  if (reduceMotion) {
    els.forEach(triggerReveal);
    return;
  }
  const io = new IntersectionObserver(
    (entries) => {
      for (const e of entries) {
        if (!e.isIntersecting) continue;
        triggerReveal(e.target as HTMLElement);
        io.unobserve(e.target);
      }
    },
    { threshold: 0.05 },
  );
  els.forEach((el) => {
    io.observe(el);
    const rect = el.getBoundingClientRect();
    if (rect.top < window.innerHeight && rect.bottom > 0) {
      triggerReveal(el);
      io.unobserve(el);
    }
  });
  $$("[data-count-to]").forEach((el) => {
    const rect = el.getBoundingClientRect();
    if (rect.top < window.innerHeight && rect.bottom > 0) {
      countUp(el);
    }
  });
}

function initLeaderboard() {
  const tbody = $("#lb-body");
  if (!tbody) return;

  const rows = () => $$(".lb-row", tbody);
  const detailFor = (row: HTMLElement) =>
    row.nextElementSibling?.classList.contains("lb-detail") ? row.nextElementSibling : null;

  const searchInput = $("#lb-search") as HTMLInputElement | null;
  const providerSelect = $("#lb-provider-select") as HTMLSelectElement | null;
  const countIndicator = $("#lb-count-indicator");

  function filterRows() {
    const query = searchInput?.value.trim().toLowerCase() || "";
    const selectedProvider = providerSelect?.value.toLowerCase() || "";
    let visibleCount = 0;
    const totalCount = rows().length;

    rows().forEach((row) => {
      const name = row.dataset.name || "";
      const provider = row.dataset.provider || "";
      const modelId = row.dataset.modelId || "";
      const detail = detailFor(row);

      const matchesSearch = !query || name.includes(query) || provider.includes(query) || modelId.includes(query);
      const matchesProvider = !selectedProvider || provider === selectedProvider;

      if (matchesSearch && matchesProvider) {
        row.style.display = "";
        visibleCount++;
      } else {
        row.style.display = "none";
        if (detail) detail.style.display = "none";
        row.classList.remove("open");
      }
    });

    if (countIndicator) {
      countIndicator.textContent = `Showing ${visibleCount} of ${totalCount} models`;
    }
  }

  searchInput?.addEventListener("input", filterRows);
  providerSelect?.addEventListener("change", filterRows);

  function sortRows(key: string, dir: 1 | -1) {
    const attr = `data-${key}`;
    const pairs = rows().map((row) => {
      const raw = row.getAttribute(attr);
      const v = raw == null || raw === "" ? null : parseFloat(raw);
      return { row, detail: detailFor(row), v };
    });
    pairs.sort((a, b) => {
      if (a.v == null && b.v == null) return 0;
      if (a.v == null) return 1;
      if (b.v == null) return -1;
      return (b.v - a.v) * dir;
    });
    // Ranks come from the metric values themselves, never from display order,
    // so sorting a column ascending cannot hand the medals to the worst models.
    const ranks = computeRanks(pairs.map((p) => p.v));
    pairs.forEach((p, i) => {
      tbody.appendChild(p.row);
      if (p.detail) tbody.appendChild(p.detail);
      const rank = $(".lb-rank", p.row);
      if (rank) {
        const place = ranks[i];
        rank.textContent = rankBadge(place);
        const medal = place != null && place <= 3;
        rank.classList.toggle("font-bold", medal);
        rank.classList.toggle("text-accent", medal);
        rank.classList.toggle("text-muted", !medal);
      }
    });
  }

  $$(".lb-tab").forEach((tab) =>
    tab.addEventListener("click", () => {
      $$(".lb-tab").forEach((x) => x.setAttribute("data-active", "false"));
      tab.setAttribute("data-active", "true");
      sortRows(tab.dataset.tab ?? "overall", 1);
    }),
  );

  const dirs: Record<string, 1 | -1> = {};
  $$(".lb-sort").forEach((th) =>
    th.addEventListener("click", () => {
      const key = th.dataset.sort ?? "overall";
      dirs[key] = dirs[key] === 1 ? -1 : 1;
      $$(".lb-sort").forEach((o) => o.removeAttribute("data-dir"));
      th.setAttribute("data-dir", dirs[key] === 1 ? "desc" : "asc");
      sortRows(key, dirs[key]);
    }),
  );

  rows().forEach((row) =>
    row.addEventListener("click", () => {
      const d = detailFor(row);
      if (!d) return;
      const open = d.classList.toggle("lb-open");
      row.classList.toggle("open", open);
      if (open) d.style.display = "table-row";
      else d.style.display = "none";
    }),
  );
}

function initNavigation() {
  const sections = $$("section[id]");
  const navLinks = $$(".nav-link");

  const io = new IntersectionObserver(
    (entries) => {
      for (const entry of entries) {
        if (entry.isIntersecting) {
          const id = entry.target.getAttribute("id");
          navLinks.forEach((link) => {
            const href = link.getAttribute("href");
            if (href === `#${id}`) {
              link.classList.add("active");
            } else {
              link.classList.remove("active");
            }
          });
        }
      }
    },
    { threshold: 0.25 },
  );

  sections.forEach((sec) => io.observe(sec));

  // Back to Top Button (throttled via rAF to avoid scroll jank)
  const btt = $("#back-to-top");
  if (btt) {
    let ticking = false;
    window.addEventListener(
      "scroll",
      () => {
        if (ticking) return;
        ticking = true;
        requestAnimationFrame(() => {
          if (window.scrollY > 400) {
            btt.classList.remove("opacity-0", "pointer-events-none");
            btt.classList.add("opacity-100", "pointer-events-auto");
          } else {
            btt.classList.add("opacity-0", "pointer-events-none");
            btt.classList.remove("opacity-100", "pointer-events-auto");
          }
          ticking = false;
        });
      },
      { passive: true },
    );

    btt.addEventListener("click", () => {
      window.scrollTo({ top: 0, behavior: "smooth" });
    });
  }

  // Mobile Menu Toggle
  const mobileBtn = $("#mobile-menu-toggle");
  const mobileMenu = $("#mobile-menu");
  if (mobileBtn && mobileMenu) {
    mobileBtn.addEventListener("click", () => {
      const hidden = mobileMenu.classList.toggle("hidden");
      mobileBtn.setAttribute("aria-expanded", String(!hidden));
    });
    $$(".mobile-nav-link").forEach((link) => {
      link.addEventListener("click", () => {
        mobileMenu.classList.add("hidden");
      });
    });
  }
}

function initChartExpansion() {
  $$("[data-expand-chart]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const chartId = btn.dataset.expandChart;
      if (!chartId) return;
      const chartEl = $(`[data-chart="${chartId}"]`);
      if (!chartEl) return;

      const backdrop = document.createElement("div");
      backdrop.className = "chart-modal-backdrop";
      backdrop.setAttribute("role", "dialog");
      backdrop.setAttribute("aria-modal", "true");

      const modal = document.createElement("div");
      modal.className = "relative w-full max-w-5xl rounded-2xl border border-edge bg-panel p-6 shadow-2xl";

      const title = btn.getAttribute("aria-label")?.replace(/^Expand\s+/, "") ?? "Chart";
      modal.innerHTML = `
        <div class="flex items-center justify-between pb-4 border-b border-edge">
          <h3 class="font-display text-lg font-semibold tracking-tight">${escapeHtml(title)}</h3>
          <button type="button" aria-label="Close dialog" class="close-modal text-muted hover:text-fg font-mono text-xl p-1">\u2715</button>
        </div>
        <div class="modal-chart-container h-[70vh] w-full mt-4"></div>
      `;

      backdrop.appendChild(modal);
      document.body.appendChild(backdrop);

      const modalContainer = modal.querySelector(".modal-chart-container") as HTMLElement;

      import("./charts").then(({ initCharts }) => {
        chartEl.setAttribute("data-expanded", "true");
        const clonedEl = document.createElement("div");
        clonedEl.className = "w-full h-full";
        clonedEl.setAttribute("data-chart", chartId);
        modalContainer.appendChild(clonedEl);
        initCharts();
      });

      const closeModal = () => {
        backdrop.remove();
        document.removeEventListener("keydown", onKey);
        (btn as HTMLElement).focus();
      };

      const onKey = (e: KeyboardEvent) => {
        if (e.key === "Escape") closeModal();
      };
      document.addEventListener("keydown", onKey);

      modal.querySelector(".close-modal")?.addEventListener("click", closeModal);
      backdrop.addEventListener("click", (e) => {
        if (e.target === backdrop) closeModal();
      });
    });
  });
}

initThemeToggle();
initReveals();
initLeaderboard();
initNavigation();

function initCategoryArenas() {
  const tabs = $$("[data-cat-tab]");
  if (tabs.length === 0) return;

  tabs.forEach((tab) => {
    tab.addEventListener("click", () => {
      const catKey = tab.dataset.catTab;
      if (!catKey) return;

      tabs.forEach((t) => {
        t.setAttribute("aria-selected", "false");
        t.className = "flex items-center gap-2 rounded-md px-3.5 py-1.5 font-mono text-xs font-medium transition-all text-muted hover:text-fg hover:bg-panel-2";
      });

      tab.setAttribute("aria-selected", "true");
      tab.className = "flex items-center gap-2 rounded-md px-3.5 py-1.5 font-mono text-xs font-semibold transition-all bg-accent text-[#0e131f] shadow-xs";

      // Toggle panels
      $$("[id^='cat-panel-']").forEach((p) => {
        if (p.id === `cat-panel-${catKey}`) {
          p.classList.remove("hidden");
          p.classList.add("block");
          const chart = p.querySelector<HTMLElement>("[data-chart]");
          if (chart) {
            import("./charts").then(({ build }) => build(chart));
          }
        } else {
          p.classList.remove("block");
          p.classList.add("hidden");
        }
      });
    });
  });
}

function initBenchmarkDeepDive() {
  const select = $("#bench-select") as HTMLSelectElement | null;
  const pills = $$("[data-bench-pill]");
  const chartEl = $("#active-bench-chart");
  if (!chartEl) return;

  // Import benchmark metadata
  import("./data").then(({ summary, CATEGORY_HUES }) => {
    const benchMap = new Map(summary.benchmarks.map((b) => [b.key, b]));

    function switchBenchmark(benchKey: string) {
      const b = benchMap.get(benchKey);
      if (!b) return;

      // Update Select
      if (select && select.value !== benchKey) {
        select.value = benchKey;
      }

      // Update Pills styling
      pills.forEach((p) => {
        if (p.dataset.benchPill === benchKey) {
          p.className = "rounded-md px-3 py-1 font-mono text-xs font-semibold bg-accent text-[#0e131f] shadow-xs";
        } else {
          p.className = "rounded-md px-3 py-1 font-mono text-xs border border-edge bg-panel text-muted hover:text-fg hover:border-edge-strong";
        }
      });

      // Update Meta card
      const badge = $("#bench-cat-badge");
      const sample = $("#bench-sample-badge");
      const title = $("#bench-title");
      const desc = $("#bench-desc");
      const full = $("#bench-full");
      const verif = $("#bench-verif");
      const paper = $("#bench-paper");
      const heading = $("#bench-chart-heading");

      if (badge) {
        badge.textContent = b.category.toUpperCase();
        const hue = CATEGORY_HUES[b.category] || "var(--accent)";
        badge.style.background = `color-mix(in srgb, ${hue} 15%, transparent)`;
        badge.style.color = hue;
      }
      if (sample) sample.textContent = `${b.sampled} samples (seed ${summary.seed})`;
      if (title) title.textContent = b.display;
      if (desc) desc.textContent = b.description;
      if (full) full.textContent = `${b.full_dataset} items`;
      if (verif) verif.textContent = b.verification;
      if (paper) paper.textContent = b.paper || "N/A";
      if (heading) heading.textContent = `${b.display} · Accuracy Breakdown`;

      // Update chart
      import("./charts").then(({ updateChart }) => {
        updateChart(chartEl, `bench:${benchKey}`);
      });
    }

    select?.addEventListener("change", (e) => {
      const val = (e.target as HTMLSelectElement).value;
      switchBenchmark(val);
    });

    pills.forEach((p) => {
      p.addEventListener("click", () => {
        const val = p.dataset.benchPill;
        if (val) switchBenchmark(val);
      });
    });
  });
}

initChartExpansion();
initCategoryArenas();
initBenchmarkDeepDive();

if (document.querySelector("[data-chart]")) {
  import("./charts").then(({ initCharts }) => initCharts());
}

