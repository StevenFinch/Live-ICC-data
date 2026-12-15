async function fetchJson(path) {
  const response = await fetch(path, { cache: "no-store" });
  if (!response.ok) throw new Error(`HTTP ${response.status}: ${path}`);
  return await response.json();
}

function $(id) {
  return document.getElementById(id);
}

function pageName() {
  return document.body.dataset.page || "overview";
}

function setStatus(message, isError = false) {
  const el = $("status");
  if (!el) return;
  el.textContent = message || "";
  el.className = isError ? "status error" : "status";
}

function fmtPct(value) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return "";
  return `${(Number(value) * 100).toFixed(2)}%`;
}

function fmtNum(value) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return "";
  return Number(value).toLocaleString();
}

function fmtText(value) {
  if (value === null || value === undefined) return "";
  return String(value);
}

function escapeHTML(value) {
  return String(value === null || value === undefined ? "" : value)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function safeHref(value) {
  const url = fmtText(value).trim();
  if (!url || /[\u0000-\u001f]/.test(url)) return "";
  return /^(https?:\/\/|\.\.?\/|\/|#)/i.test(url) ? url : "";
}

const COUNTRY_ALIASES = {
  "uk": "United Kingdom",
  "u.k.": "United Kingdom",
  "u.k": "United Kingdom",
  "great britain": "United Kingdom",
  "britain": "United Kingdom",
  "united kingdom": "United Kingdom",
  "united kingdom of great britain and northern ireland": "United Kingdom",
  "england": "United Kingdom",
  "south korea": "South Korea",
  "korea, south": "South Korea",
  "republic of korea": "South Korea",
  "korea republic of": "South Korea",
  "korea": "South Korea",
  "people's republic of china": "China",
  "prc": "China",
  "china mainland": "China",
  "mainland china": "China",
  "hong kong sar": "Hong Kong",
  "hong kong sar china": "Hong Kong",
  "hong kong, china": "Hong Kong",
  "taiwan province of china": "Taiwan",
  "taiwan, china": "Taiwan",
  "russian federation": "Russia",
  "viet nam": "Vietnam",
  "u.a.e.": "United Arab Emirates",
  "uae": "United Arab Emirates",
  "czech republic": "Czechia",
  "slovak republic": "Slovakia",
  "macau": "Macao",
  "macao sar china": "Macao"
};

function normalizeCountryRegionName(value) {
  const text = fmtText(value).trim();
  if (!text) return "";
  const key = text.replace(/_/g, " ").replace(/\s+/g, " ").toLowerCase();
  return COUNTRY_ALIASES[key] || text;
}

function isUnavailableCountryRow(row) {
  const method = fmtText(row.method || row.Method || row.status).toLowerCase();
  const icc = row.icc ?? row.daily_icc ?? row["ICC"] ?? row["Monthly ICC"];
  return method.includes("unavailable") || icc === null || icc === undefined || Number.isNaN(Number(icc));
}

function countryRowScore(row) {
  const method = fmtText(row.method || row.Method || row.status).toLowerCase();
  const icc = row.icc ?? row.daily_icc ?? row["ICC"] ?? row["Monthly ICC"];
  const n = Number(row.n_icc_available ?? row.n_available ?? row.n_selected ?? row["Available ADRs"] ?? 0) || 0;
  const coverage = Number(row.coverage_mktcap ?? row.coverage_weight ?? row.coverage ?? 0) || 0;
  let score = 0;
  if (icc !== null && icc !== undefined && !Number.isNaN(Number(icc))) score += 1000;
  if (!method.includes("unavailable")) score += 500;
  if (method.includes("adr top-10") || method.includes("icc calculation")) score += 100;
  if (method.includes("partial")) score += 50;
  score += Math.min(Math.max(n, 0), 100);
  score += Math.min(Math.max(coverage, 0), 1) * 10;
  return score;
}

function cleanCountryRows(rows) {
  if (!rows || !Array.isArray(rows)) return [];
  const cleaned = rows
    .map(row => ({ ...row, country: normalizeCountryRegionName(row.country ?? row.country_region ?? row["Country / Region"] ?? row.Country) }))
    .filter(row => row.country && !isUnavailableCountryRow(row));

  const best = new Map();
  for (const row of cleaned) {
    const date = row.date || row.month_end_date || row.asof_date || "";
    const key = `${row.country}||${date}`;
    const existing = best.get(key);
    if (!existing || countryRowScore(row) > countryRowScore(existing)) best.set(key, row);
  }

  return Array.from(best.values()).sort((a, b) => {
    const c = String(a.country).localeCompare(String(b.country));
    if (c !== 0) return c;
    return String(b.date || b.month_end_date || "").localeCompare(String(a.date || a.month_end_date || ""));
  });
}

function table(id, rows, columns) {
  const el = $(id);
  if (!el) return;
  if (!rows || rows.length === 0) {
    el.innerHTML = '<div class="empty">No data available.</div>';
    return;
  }
  const head = '<thead><tr>' + columns.map(c => '<th>' + escapeHTML(c.label) + '</th>').join("") + '</tr></thead>';
  const body = rows.map(row => '<tr>' + columns.map(c => {
    const raw = row[c.key];
    const value = c.format ? c.format(raw, row) : fmtText(raw);
    return '<td>' + (c.html ? String(value) : escapeHTML(value)) + '</td>';
  }).join("") + '</tr>').join("");
  el.innerHTML = '<div class="table-scroll"><table>' + head + '<tbody>' + body + '</tbody></table></div>';
}

function methodBadge(method) {
  const full = fmtText(method).trim();
  if (!full) return "";
  const lower = full.toLowerCase();
  let cls = "neutral";
  let label = full;
  if (lower.includes("yfinance") && lower.includes("backcast")) {
    cls = "backcast";
    label = "Historical backcast";
  } else if (lower.includes("p/e") || lower.includes("pe estimate")) {
    cls = "estimate";
    label = "P/E estimate";
  } else if (lower.includes("partial")) {
    cls = "partial";
    label = "Partial ADR estimate";
  } else if (lower.includes("unavailable")) {
    cls = "unavailable";
    label = "Unavailable";
  } else if (lower.includes("per-series methodology")) {
    cls = "neutral";
    label = "Per-series methods";
  } else if (lower.includes("adr top-10")) {
    cls = "icc";
    label = "ADR Top-10 ICC";
  } else if (lower.includes("icc calculation")) {
    cls = "icc";
    label = "ICC calculation";
  }
  return '<span class="badge ' + cls + '" title="' + escapeHTML(full) + '">' + escapeHTML(label) + '</span>';
}

function downloadCards(id, downloads) {
  const el = $(id);
  if (!el) return;
  if (!downloads) {
    el.innerHTML = '<div class="empty">No downloads available.</div>';
    return;
  }
  const cards = [
    ["Latest", downloads.latest_csv, "Latest observation CSV", true],
    ["Daily history", downloads.daily_history_csv, "All daily observations", false],
    ["Monthly history", downloads.monthly_history_csv, "Month-end observations", false],
    ["All standard files", downloads.all_zip, "ZIP: latest + daily + monthly", false]
  ];
  const html = cards.map(item => {
    const url = safeHref(item[1]);
    if (!url) return "";
    return '<a class="download-card' + (item[3] ? ' primary' : '') + '" href="' + escapeHTML(url) + '"><strong>' +
      escapeHTML(item[0]) + '</strong><span>' + escapeHTML(item[2]) + '</span></a>';
  }).join("");
  el.innerHTML = html ? '<div class="download-grid">' + html + '</div>' : '<div class="empty">No downloads available.</div>';
}

function archiveZipLink(item, period) {
  const url = safeHref(item && (item.download_all_zip || item.zip));
  return url
    ? '<a class="archive-zip-link" href="' + escapeHTML(url) + '" onclick="event.stopPropagation()">Download ' + escapeHTML(period) + ' ZIP</a>'
    : "";
}

function renderArchiveTreeHtml(tree, rawGroup = false) {
  if (!tree || !tree.length) return '<div class="empty">No archive yet.</div>';
  return tree.map(year => {
    const months = (year.months || []).map(month => {
      const days = (month.days || []).map(day => {
        const label = rawGroup
          ? (day.date || "") + " · " + (day.universe || "") + " · " + fmtNum(day.n_firms) + " firms"
          : (day.date || "") + " · " + fmtNum(day.n_rows) + " rows";
        const url = safeHref(day.csv || day.download_path || day.path);
        return '<div class="archive-file"><span>' + escapeHTML(label) + '</span>' +
          (url ? '<a href="' + escapeHTML(url) + '">CSV</a>' : '') + '</div>';
      }).join("");
      return '<details class="archive-level nested"><summary class="archive-summary">' +
        '<span class="archive-label">' + escapeHTML(month.month || "") + '</span>' +
        '<span class="archive-count">' + fmtNum(month.n_files || (month.days || []).length) + ' files</span>' +
        archiveZipLink(month, "month") +
        '</summary><div class="archive-children">' + days + '</div></details>';
    }).join("");
    return '<details class="archive-level"><summary class="archive-summary">' +
      '<span class="archive-label">' + escapeHTML(year.year || "") + '</span>' +
      '<span class="archive-count">' + fmtNum(year.n_files || (year.months || []).reduce((n, m) => n + (m.days || []).length, 0)) + ' files</span>' +
      archiveZipLink(year, "year") +
      '</summary><div class="archive-children">' + months + '</div></details>';
  }).join("");
}

function archiveTree(id, tree) {
  const el = $(id);
  if (!el) return;
  el.innerHTML = renderArchiveTreeHtml(tree || [], false);
}

function rawTree(id, rawGroup) {
  const el = $(id);
  if (!el) return;
  if (!rawGroup || !rawGroup.years || rawGroup.years.length === 0) {
    el.innerHTML = '<div class="empty">No raw snapshots in this group.</div>';
    return;
  }
  el.innerHTML = renderArchiveTreeHtml(rawGroup.years, true);
}

function seriesLabel(value) {
  const key = fmtText(value).toLowerCase();
  const labels = {
    all_market: "All market",
    sp500: "S&P 500",
    sp100: "S&P 100",
    sp400: "S&P 400",
    sp600: "S&P 600",
    dow30: "Dow 30",
    ndx100: "Nasdaq 100",
    rut1000: "Russell 1000"
  };
  return labels[key] || fmtText(value);
}

function industryLabel(value) {
  return fmtText(value) === "Unknown" ? "Unclassified" : fmtText(value);
}

function familyColumns(family, monthly = false) {
  const dateKey = monthly ? "month_end_date" : "date";
  const methodColumn = { key: "method", label: "Method", format: methodBadge, html: true };
  if (family === "marketwide") {
    return [
      { key: "family", label: "Series", format: seriesLabel },
      { key: dateKey, label: monthly ? "Month-end date" : "Date" },
      { key: "daily_icc", label: "ICC", format: fmtPct },
      { key: "ew_icc", label: "EW ICC", format: fmtPct },
      { key: "n_firms", label: "N firms", format: fmtNum },
      methodColumn
    ];
  }
  if (family === "value") {
    return [
      { key: dateKey, label: monthly ? "Month-end date" : "Date" },
      { key: "value_icc", label: "Value ICC", format: fmtPct },
      { key: "growth_icc", label: "Growth ICC", format: fmtPct },
      { key: "ivp", label: "IVP", format: fmtPct },
      { key: "n_firms", label: "N firms", format: fmtNum },
      methodColumn
    ];
  }
  if (family === "industry") {
    return [
      { key: "group", label: "Industry", format: industryLabel },
      { key: dateKey, label: monthly ? "Month-end date" : "Date" },
      { key: "daily_icc", label: "ICC", format: fmtPct },
      { key: "ew_icc", label: "EW ICC", format: fmtPct },
      { key: "n_firms", label: "N firms", format: fmtNum },
      methodColumn
    ];
  }
  if (family === "indices") {
    return [
      { key: "family", label: "Index", format: seriesLabel },
      { key: dateKey, label: monthly ? "Month-end date" : "Date" },
      { key: "daily_icc", label: "ICC", format: fmtPct },
      { key: "ew_icc", label: "EW ICC", format: fmtPct },
      { key: "n_firms", label: "N firms", format: fmtNum },
      methodColumn
    ];
  }
  if (family === "etf") {
    return [
      { key: "ticker", label: "ETF" },
      { key: "label", label: "Name" },
      { key: dateKey, label: monthly ? "Month-end date" : "Date" },
      { key: "icc", label: "ICC", format: fmtPct },
      { key: "coverage_weight", label: "Coverage", format: fmtPct },
      methodColumn,
      { key: "holding_source", label: "Holdings source" }
    ];
  }
  if (family === "country") {
    return [
      { key: "country", label: "Country / Region" },
      { key: dateKey, label: monthly ? "Month-end date" : "Date" },
      { key: "icc", label: "ICC", format: fmtPct },
      { key: "n_icc_available", label: "Available ADRs", format: fmtNum },
      { key: "coverage_mktcap", label: "Coverage", format: fmtPct },
      methodColumn
    ];
  }
  return [];
}

function renderFamilyDownloadPanel(data) {
  downloadCards("family-downloads", data.downloads);
  archiveTree("family-archive-tree", data.downloads ? data.downloads.tree : []);
}

function overviewMetric(value, row) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) {
    return '<span class="muted-cell">Not aggregated</span>';
  }
  return '<span class="metric-value">' + fmtPct(value) + '</span><small class="metric-label">' +
    escapeHTML(row.metric_label || "Value") + '</small>';
}

function overviewMonth(value, row, number) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) {
    return '<span class="muted-cell">—</span>';
  }
  const date = row["month_" + number + "_date"] || "";
  return '<span class="month-cell"><strong>' + escapeHTML(date) + '</strong><span>' + fmtPct(value) + '</span></span>';
}

function renderOverviewStats(rows) {
  const el = $("overview-stats");
  if (!el) return;
  const find = name => rows.find(row => row.dataset === name);
  const all = find("All market");
  const sp = find("S&P 500");
  const value = find("Value premium ICC");
  const groups = rows.filter(row => row.latest_value === null || row.latest_value === undefined);
  const separateSummary = groups.map(row => row.series_label).join(" · ");
  const cards = [
    { label: "All-market ICC", value: all ? fmtPct(all.latest_value) : "—", meta: all ? all.latest_date : "No observation" },
    { label: "S&P 500 ICC", value: sp ? fmtPct(sp.latest_value) : "—", meta: sp ? sp.latest_date : "No observation" },
    { label: "Value premium (IVP)", value: value ? fmtPct(value.latest_value) : "—", meta: value ? value.latest_date : "No observation" },
    { label: "Separate component series", value: String(groups.length) + " families", meta: separateSummary || "See dataset pages" }
  ];
  el.innerHTML = cards.map(card =>
    '<div class="stat-card"><span>' + escapeHTML(card.label) + '</span><strong>' +
    escapeHTML(card.value) + '</strong><small>' + escapeHTML(card.meta) + '</small></div>'
  ).join("");
}

async function renderOverview() {
  const data = await fetchJson("./data/overview.json");
  const rows = data.rows || [];
  renderOverviewStats(rows);
  const asof = $("overview-asof");
  const all = rows.find(row => row.dataset === "All market");
  if (asof) asof.textContent = all ? (all.latest_date || "—") : "—";
  table("overview-table", rows, [
    { key: "dataset", label: "Dataset" },
    { key: "latest_date", label: "Latest observation" },
    { key: "latest_value", label: "Latest metric", format: overviewMetric, html: true },
    { key: "series_label", label: "Series" },
    { key: "method", label: "Method", format: methodBadge, html: true },
    { key: "month_1_value", label: "Latest month", format: (v, r) => overviewMonth(v, r, 1), html: true },
    { key: "month_2_value", label: "Previous month", format: (v, r) => overviewMonth(v, r, 2), html: true },
    { key: "month_3_value", label: "Third month", format: (v, r) => overviewMonth(v, r, 3), html: true },
    { key: "page_url", label: "Explore", format: url => {
      const href = safeHref(url);
      return href ? '<a class="small-link" href="' + escapeHTML(href) + '">Open</a>' : "";
    }, html: true }
  ]);
  const el = $("overview-downloads");
  if (el && data.families) {
    el.innerHTML = Object.keys(data.families).map(key => {
      const item = data.families[key];
      const href = safeHref(item.all_zip);
      if (!href) return "";
      return '<a class="download-card" href="' + escapeHTML(href) + '"><strong>' +
        escapeHTML(item.label || key) + '</strong><span>Download all standard files</span></a>';
    }).join("");
  }
  return data;
}

async function renderFamily(family) {
  const data = await fetchJson("./data/" + family + ".json");
  const title = $("family-title");
  const note = $("family-note");
  if (title) title.textContent = data.label || "";
  if (note) note.textContent = data.note || "";

  let latestRows = data.latest || [];
  let monthlyRows = data.monthly || [];
  if (family === "country") {
    latestRows = cleanCountryRows(latestRows);
    monthlyRows = cleanCountryRows(monthlyRows);
  }

  table("latest-table", latestRows, familyColumns(family, false));
  table("monthly-table", monthlyRows, familyColumns(family, true));
  renderFamilyDownloadPanel(data);

  if (note && !$("method-legend")) {
    const legend = document.createElement("div");
    legend.id = "method-legend";
    legend.className = "method-legend";
    legend.innerHTML =
      '<span><span class="badge icc">ICC calculation</span> Original ICC calculation</span>' +
      '<span><span class="badge backcast">Historical backcast</span> Historical Close with frozen seed fundamentals</span>' +
      '<span><span class="badge estimate">P/E estimate</span> Separate from ICC</span>';
    note.insertAdjacentElement("afterend", legend);
  }
  return data;
}

async function renderDownloads() {
  const data = await fetchJson("./data/downloads_catalog.json");
  const familyBox = $("category-downloads");
  if (familyBox) {
    const families = data.families || {};
    familyBox.innerHTML = Object.keys(families).map(key => {
      const item = families[key];
      const links = [
        ["Latest", item.latest_csv, "Latest CSV"],
        ["Daily history", item.daily_history_csv, "Full daily CSV"],
        ["Monthly history", item.monthly_history_csv, "Month-end CSV"],
        ["Download all", item.all_zip, "ZIP package"]
      ].map(link => {
        const href = safeHref(link[1]);
        if (!href) return "";
        return '<a class="download-card" href="' + escapeHTML(href) + '"><strong>' +
          escapeHTML(link[0]) + '</strong><span>' + escapeHTML(link[2]) + '</span></a>';
      }).join("");
      return '<section class="download-section"><h3>' + escapeHTML(item.label || key) +
        '</h3><p>' + escapeHTML(item.note || "") + '</p><div class="download-grid">' + links +
        '</div><h4>Open year / month / day archive</h4>' +
        renderArchiveTreeHtml(item.tree || [], false) + '</section>';
    }).join("");
  }
  setupRawTabs(data.raw_snapshots || {});
  return data;
}

function setupRawTabs(raw) {
  const buttons = document.querySelectorAll("[data-raw-tab]");
  const draw = group => rawTree("raw-tree", raw[group]);
  buttons.forEach(button => {
    button.addEventListener("click", () => {
      buttons.forEach(other => {
        other.classList.remove("active");
        other.setAttribute("aria-pressed", "false");
      });
      button.classList.add("active");
      button.setAttribute("aria-pressed", "true");
      draw(button.dataset.rawTab);
    });
  });
  buttons.forEach(button => button.setAttribute("aria-pressed", button.classList.contains("active") ? "true" : "false"));
  draw("usall");
}

function activateNavigation() {
  const page = pageName();
  const fileByPage = {
    overview: "index.html",
    marketwide: "marketwide.html",
    value: "value.html",
    industry: "industry.html",
    etf: "etf.html",
    country: "country.html",
    indices: "indices.html",
    downloads: "downloads.html"
  };
  const current = "./" + (fileByPage[page] || "index.html");
  document.querySelectorAll("header nav a").forEach(link => {
    const active = link.getAttribute("href") === current;
    link.classList.toggle("active", active);
    if (active) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  });
}

function pageStatus(page, data) {
  if (page === "overview") {
    const rows = data.rows || [];
    const all = rows.find(row => row.dataset === "All market");
    const etf = rows.find(row => row.dataset === "ETF ICC");
    const country = rows.find(row => row.dataset === "Country / Region Level ICC");
    const coreDate = all ? all.latest_date : "—";
    const optionalDates = [etf && etf.latest_date, country && country.latest_date].filter(Boolean);
    const optionalDate = optionalDates.length ? optionalDates.sort().slice(-1)[0] : "—";
    return "Core market data: " + coreDate + " · ETF / Country latest available: " + optionalDate;
  }
  if (page === "downloads") return "Historical downloads · organized by dataset, year, month and trading date";
  const latest = data.latest || [];
  const dates = latest.map(row => row.date).filter(Boolean).sort();
  const date = dates.length ? dates[dates.length - 1] : "No observations";
  return "Latest available observation: " + date + " · " + latest.length + " series";
}

(async function main() {
  activateNavigation();
  try {
    const page = pageName();
    let data;
    if (page === "overview") data = await renderOverview();
    else if (page === "downloads") data = await renderDownloads();
    else data = await renderFamily(page);
    setStatus(pageStatus(page, data));
  } catch (error) {
    console.error(error);
    setStatus("Failed to load page data: " + error.message, true);
  }
})();


  try {
    const page = pageName();
    if (page === "overview") await renderOverview();
    else if (page === "downloads") await renderDownloads();
    else await renderFamily(page);
    setStatus("");
  } catch (error) {
    console.error(error);
    setStatus(`Failed to load page data: ${error.message}`, true);
  }
})();

