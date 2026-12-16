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

const TREND_COLORS = [
  "#2563eb", "#0f766e", "#7c3aed", "#d97706", "#dc2626", "#0891b2",
  "#4f46e5", "#65a30d", "#c026d3", "#ea580c", "#475569", "#14b8a6"
];

function trendDateMs(value) {
  const time = Date.parse(String(value) + "T00:00:00Z");
  return Number.isFinite(time) ? time : null;
}

function trendDisplayName(value) {
  const key = fmtText(value).toLowerCase();
  const names = {
    all_market: "All market", sp500: "S&P 500", sp100: "S&P 100",
    sp400: "S&P 400", sp600: "S&P 600", dow30: "Dow 30",
    ndx100: "Nasdaq 100", rut1000: "Russell 1000", sp1500: "S&P 1500",
    "value icc": "Value ICC", "growth icc": "Growth ICC", ivp: "IVP"
  };
  return names[key] || (value === "Unknown" ? "Unclassified" : fmtText(value));
}

function trendRowsFromPayload(trend) {
  return (trend && Array.isArray(trend.rows) ? trend.rows : [])
    .map(row => ({
      date: String(row[0] || "").slice(0, 10),
      time: trendDateMs(row[0]),
      series: fmtText(row[1]),
      value: Number(row[2]),
      method: fmtText(row[3] || "ICC calculation"),
      metric: fmtText(row[4] || "ICC")
    }))
    .filter(row => row.time !== null && row.series && Number.isFinite(row.value))
    .sort((a, b) => a.time - b.time || a.series.localeCompare(b.series));
}

function trendDefaultSelection(family, series, bySeries) {
  if (family === "overview" || family === "marketwide") {
    return series.filter(name => name === "all_market" || name === "sp500");
  }
  if (family === "value" || family === "industry" || family === "indices") return series.slice();
  return series.slice().sort((a, b) => {
    const aRows = bySeries.get(a) || [];
    const bRows = bySeries.get(b) || [];
    const av = aRows.length ? aRows[aRows.length - 1].value : -Infinity;
    const bv = bRows.length ? bRows[bRows.length - 1].value : -Infinity;
    return bv - av;
  }).slice(0, 6);
}

function trendFormatBps(value) {
  if (!Number.isFinite(value)) return "—";
  const rounded = Math.round(value);
  return (rounded > 0 ? "+" : "") + rounded.toLocaleString() + " bps";
}

function renderTrendChart(trend, family) {
  const controls = $("trend-controls");
  const chart = $("trend-chart");
  const stats = $("trend-stats");
  const note = $("trend-note");
  if (!controls || !chart || !stats) return;

  const rows = trendRowsFromPayload(trend);
  const bySeries = new Map();
  rows.forEach(row => {
    if (!bySeries.has(row.series)) bySeries.set(row.series, []);
    bySeries.get(row.series).push(row);
  });
  const series = (trend && Array.isArray(trend.series) && trend.series.length
    ? trend.series
    : Array.from(bySeries.keys())).filter(name => bySeries.has(name));
  if (!rows.length || !series.length) {
    controls.innerHTML = "";
    chart.innerHTML = '<div class="empty">No historical observations are available for this dataset yet.</div>';
    stats.innerHTML = "";
    if (note) note.textContent = "Historical chart will appear when archived daily observations are available.";
    return;
  }

  const allTimes = rows.map(row => row.time);
  const minTime = Math.min(...allTimes);
  const maxTime = Math.max(...allTimes);
  const startDate = new Date(minTime).toISOString().slice(0, 10);
  const endDate = new Date(maxTime).toISOString().slice(0, 10);
  const selected = new Set(trendDefaultSelection(family, series, bySeries));
  let activeRange = "3Y";
  let customStart = "";
  let customEnd = "";
  let searchText = "";

  controls.innerHTML =
    '<div class="trend-toolbar">' +
      '<div class="range-control" role="group" aria-label="Historical time range">' +
        ["1Y", "3Y", "5Y", "ALL"].map(range =>
          '<button type="button" class="range-button' + (range === activeRange ? ' active' : '') +
          '" data-trend-range="' + range + '">' + range + '</button>'
        ).join("") +
      '</div>' +
      '<div class="custom-date-control">' +
        '<label>From <input id="trend-start-date" type="date" min="' + startDate + '" max="' + endDate + '" value=""></label>' +
        '<label>To <input id="trend-end-date" type="date" min="' + startDate + '" max="' + endDate + '" value=""></label>' +
      '</div>' +
      '<div class="trend-export-actions">' +
        '<button type="button" id="trend-export-csv" class="trend-export-button">Export selected CSV</button>' +
        '<span id="trend-export-status" aria-live="polite"></span>' +
      '</div>' +
    '</div>' +
    '<div class="series-filter">' +
      '<div class="series-filter-heading">' +
        '<div><strong>Compare series</strong><span id="trend-selection-count"></span></div>' +
        '<div class="series-filter-actions"><button type="button" id="trend-select-all">Select all</button><button type="button" id="trend-clear-all">Clear</button></div>' +
      '</div>' +
      '<input id="trend-series-search" class="series-search" type="search" placeholder="Search sectors, indices, ETFs or countries…" aria-label="Search series">' +
      '<div id="trend-series-options" class="series-options"></div>' +
    '</div>';

  const options = $("trend-series-options");
  const search = $("trend-series-search");
  const startInput = $("trend-start-date");
  const endInput = $("trend-end-date");
  const countLabel = $("trend-selection-count");
  const exportButton = $("trend-export-csv");
  const exportStatus = $("trend-export-status");

  function renderSeriesOptions() {
    if (!options) return;
    const filtered = series.filter(name => trendDisplayName(name).toLowerCase().includes(searchText));
    options.innerHTML = filtered.map(name => {
      const checked = selected.has(name) ? " checked" : "";
      const color = TREND_COLORS[series.indexOf(name) % TREND_COLORS.length];
      return '<label class="series-option"><input type="checkbox" data-trend-series="' +
        escapeHTML(name) + '"' + checked + '><span class="series-color" style="--series-color:' +
        color + '"></span><span>' + escapeHTML(trendDisplayName(name)) + '</span></label>';
    }).join("") || '<span class="empty">No series match your search.</span>';
    if (countLabel) countLabel.textContent = selected.size + " of " + series.length + " selected";
  }

  function visibleRows() {
    let cutoff = minTime;
    if (activeRange !== "ALL" && activeRange !== "CUSTOM") {
      const years = Number(activeRange.replace("Y", ""));
      cutoff = maxTime - years * 365.25 * 24 * 60 * 60 * 1000;
    }
    if (activeRange === "CUSTOM" && customStart) {
      const customTime = trendDateMs(customStart);
      if (customTime !== null) cutoff = customTime;
    }
    let upper = maxTime;
    if (activeRange === "CUSTOM" && customEnd) {
      const customTime = trendDateMs(customEnd);
      if (customTime !== null) upper = customTime + 24 * 60 * 60 * 1000 - 1;
    }
    return rows.filter(row => selected.has(row.series) && row.time >= cutoff && row.time <= upper);
  }

  function renderStats(filteredRows) {
    if (!filteredRows.length) {
      stats.innerHTML = '<div class="empty">Select at least one series with observations in this date range.</div>';
      return;
    }
    const grouped = new Map();
    filteredRows.forEach(row => {
      if (!grouped.has(row.series)) grouped.set(row.series, []);
      grouped.get(row.series).push(row);
    });
    stats.innerHTML = Array.from(grouped.entries()).map(([name, points]) => {
      points.sort((a, b) => a.time - b.time);
      const first = points[0];
      const last = points[points.length - 1];
      const values = points.map(point => point.value);
      const low = Math.min(...values);
      const high = Math.max(...values);
      const change = (last.value - first.value) * 10000;
      const color = TREND_COLORS[series.indexOf(name) % TREND_COLORS.length];
      return '<div class="trend-stat-card"><span class="trend-stat-name"><i style="--series-color:' +
        color + '"></i>' + escapeHTML(trendDisplayName(name)) + '</span><strong>' +
        fmtPct(last.value) + '</strong><small>' +
        (points.length > 1 ? trendFormatBps(change) + " over period" : "One archived observation") +
        ' · Range ' + fmtPct(low) + '–' + fmtPct(high) +
        '</small></div>';
    }).join("");
  }

  function renderSvg(filteredRows) {
    if (!filteredRows.length) {
      chart.innerHTML = '<div class="empty">No observations in the selected time window.</div>';
      return;
    }
    const width = 1000;
    const height = 360;
    const margin = { left: 76, right: 24, top: 22, bottom: 48 };
    const plotWidth = width - margin.left - margin.right;
    const plotHeight = height - margin.top - margin.bottom;
    const times = filteredRows.map(row => row.time);
    let xMin = Math.min(...times);
    let xMax = Math.max(...times);
    if (xMin === xMax) {
      xMin -= 12 * 60 * 60 * 1000;
      xMax += 12 * 60 * 60 * 1000;
    }
    const values = filteredRows.map(row => row.value);
    let yMin = Math.min(...values);
    let yMax = Math.max(...values);
    if (yMin === yMax) {
      const pad = Math.max(Math.abs(yMin) * 0.08, 0.005);
      yMin -= pad;
      yMax += pad;
    } else {
      const pad = (yMax - yMin) * 0.12;
      yMin -= pad;
      yMax += pad;
    }
    const x = time => margin.left + ((time - xMin) / (xMax - xMin)) * plotWidth;
    const y = value => margin.top + ((yMax - value) / (yMax - yMin)) * plotHeight;
    const ticks = [];
    for (let i = 0; i <= 4; i++) {
      const value = yMax - (yMax - yMin) * i / 4;
      const yy = y(value);
      ticks.push('<line x1="' + margin.left + '" y1="' + yy + '" x2="' +
        (width - margin.right) + '" y2="' + yy + '" class="chart-grid-line"></line>' +
        '<text x="' + (margin.left - 12) + '" y="' + (yy + 4) +
        '" text-anchor="end" class="chart-axis-label">' + fmtPct(value) + '</text>');
    }
    const xTicks = [];
    for (let i = 0; i <= 4; i++) {
      const time = xMin + (xMax - xMin) * i / 4;
      const label = new Date(time).toISOString().slice(0, 7);
      const xx = x(time);
      xTicks.push('<line x1="' + xx + '" y1="' + margin.top + '" x2="' + xx +
        '" y2="' + (height - margin.bottom) + '" class="chart-grid-vertical"></line>' +
        '<text x="' + xx + '" y="' + (height - 16) +
        '" text-anchor="middle" class="chart-axis-label">' + label + '</text>');
    }

    const selectedNames = series.filter(name => selected.has(name));
    const filteredBySeries = new Map();
    filteredRows.forEach(row => {
      if (!filteredBySeries.has(row.series)) filteredBySeries.set(row.series, []);
      filteredBySeries.get(row.series).push(row);
    });
    const paths = selectedNames.map(name => {
      const points = filteredBySeries.get(name) || [];
      if (!points.length) return "";
      const color = TREND_COLORS[series.indexOf(name) % TREND_COLORS.length];
      const path = points.map((point, index) =>
        (index === 0 ? "M" : "L") + x(point.time).toFixed(2) + "," + y(point.value).toFixed(2)
      ).join(" ");
      const last = points[points.length - 1];
      const title = escapeHTML(trendDisplayName(name) + " · " + last.date + " · " + fmtPct(last.value));
      const point = '<circle cx="' + x(last.time) + '" cy="' + y(last.value) +
        '" r="4" fill="' + color + '" stroke="#fff" stroke-width="2"><title>' + title + '</title></circle>';
      return '<path d="' + path + '" fill="none" stroke="' + color +
        '" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" opacity="0.94"></path>' + point;
    }).join("");

    chart.innerHTML = '<div class="trend-chart-wrap"><svg class="trend-svg" viewBox="0 0 ' +
      width + ' ' + height + '" role="img" aria-label="Historical ICC time series">' +
      ticks.join("") + xTicks.join("") + paths +
      '<line id="trend-crosshair" x1="' + margin.left + '" y1="' + margin.top +
      '" x2="' + margin.left + '" y2="' + (height - margin.bottom) +
      '" class="chart-crosshair" visibility="hidden"></line>' +
      '</svg><div id="trend-tooltip" class="trend-tooltip" hidden></div></div>' +
      '<div class="trend-chart-footer"><span>' + filteredRows.length.toLocaleString() +
      ' observations shown</span><span>' + escapeHTML(new Date(Math.min(...times)).toISOString().slice(0, 10)) +
      ' to ' + escapeHTML(new Date(Math.max(...times)).toISOString().slice(0, 10)) + '</span></div>';

    const svg = chart.querySelector(".trend-svg");
    const tooltip = $("trend-tooltip");
    const crosshair = $("trend-crosshair");
    const wrap = chart.querySelector(".trend-chart-wrap");
    if (!svg || !tooltip || !crosshair || !wrap) return;
    const uniqueTimes = Array.from(new Set(times)).sort((a, b) => a - b);
    svg.addEventListener("pointermove", event => {
      const rect = svg.getBoundingClientRect();
      const relativeX = (event.clientX - rect.left) / rect.width * width;
      const boundedX = Math.max(margin.left, Math.min(width - margin.right, relativeX));
      const targetTime = xMin + ((boundedX - margin.left) / plotWidth) * (xMax - xMin);
      let nearestTime = uniqueTimes[0];
      for (const candidate of uniqueTimes) {
        if (Math.abs(candidate - targetTime) < Math.abs(nearestTime - targetTime)) nearestTime = candidate;
      }
      const crossX = x(nearestTime);
      crosshair.setAttribute("x1", crossX);
      crosshair.setAttribute("x2", crossX);
      crosshair.setAttribute("visibility", "visible");
      const date = new Date(nearestTime).toISOString().slice(0, 10);
      const tooltipRows = selectedNames.map(name => {
        const points = filteredBySeries.get(name) || [];
        if (!points.length) return "";
        let nearest = points[0];
        for (const point of points) {
          if (Math.abs(point.time - nearestTime) < Math.abs(nearest.time - nearestTime)) nearest = point;
        }
        const color = TREND_COLORS[series.indexOf(name) % TREND_COLORS.length];
        return '<div class="tooltip-row"><i style="--series-color:' + color +
          '"></i><span>' + escapeHTML(trendDisplayName(name)) + '</span><small>' +
          escapeHTML(nearest.date) + '</small><strong>' + fmtPct(nearest.value) + '</strong></div>';
      }).join("");
      const methods = selectedNames.map(name => {
        const points = filteredBySeries.get(name) || [];
        if (!points.length) return null;
        let nearest = points[0];
        for (const point of points) {
          if (Math.abs(point.time - nearestTime) < Math.abs(nearest.time - nearestTime)) nearest = point;
        }
        return nearest.method;
      }).filter(Boolean);
      const uniqueMethods = Array.from(new Set(methods));
      tooltip.innerHTML = '<strong class="tooltip-date">' + date + '</strong>' + tooltipRows +
        '<small>' + escapeHTML(uniqueMethods.join(" · ")) + '</small>';
      const wrapRect = wrap.getBoundingClientRect();
      const left = Math.max(8, Math.min(event.clientX - wrapRect.left + 12, wrapRect.width - 270));
      tooltip.style.left = left + "px";
      tooltip.style.top = "14px";
      tooltip.hidden = false;
    });
    svg.addEventListener("pointerleave", () => {
      tooltip.hidden = true;
      crosshair.setAttribute("visibility", "hidden");
    });
  }

  function update() {
    renderSeriesOptions();
    const filteredRows = visibleRows();
    if (exportButton) exportButton.disabled = filteredRows.length === 0;
    if (exportStatus && !filteredRows.length) exportStatus.textContent = "No observations to export";
    else if (exportStatus) exportStatus.textContent = "";
    renderSvg(filteredRows);
    renderStats(filteredRows);
    if (note) {
      const dateLabel = filteredRows.length
        ? new Date(Math.min(...filteredRows.map(row => row.time))).toISOString().slice(0, 10) +
          " to " + new Date(Math.max(...filteredRows.map(row => row.time))).toISOString().slice(0, 10)
        : "No observations in selected range";
      note.textContent = dateLabel + " · " + filteredRows.length.toLocaleString() +
        " daily observations · " + selected.size + " selected series. Hover over the chart for date-level values and methodology.";
    }
  }

  controls.querySelectorAll("[data-trend-range]").forEach(button => {
    button.addEventListener("click", () => {
      activeRange = button.dataset.trendRange;
      customStart = "";
      customEnd = "";
      if (startInput) startInput.value = "";
      if (endInput) endInput.value = "";
      controls.querySelectorAll("[data-trend-range]").forEach(item => item.classList.toggle("active", item === button));
      update();
    });
  });
  if (startInput) startInput.addEventListener("change", () => {
    customStart = startInput.value;
    activeRange = "CUSTOM";
    controls.querySelectorAll("[data-trend-range]").forEach(item => item.classList.remove("active"));
    update();
  });
  if (endInput) endInput.addEventListener("change", () => {
    customEnd = endInput.value;
    activeRange = "CUSTOM";
    controls.querySelectorAll("[data-trend-range]").forEach(item => item.classList.remove("active"));
    update();
  });
  if (search) search.addEventListener("input", () => {
    searchText = search.value.trim().toLowerCase();
    renderSeriesOptions();
  });
  if (options) options.addEventListener("change", event => {
    const input = event.target.closest("[data-trend-series]");
    if (!input) return;
    if (input.checked) selected.add(input.dataset.trendSeries);
    else selected.delete(input.dataset.trendSeries);
    update();
  });
  if (exportButton) exportButton.addEventListener("click", () => {
    const exportRows = visibleRows();
    try {
      if (!window.ICCTrendExport) throw new Error("CSV export module did not load. Refresh the page and try again.");
      const downloaded = window.ICCTrendExport.download(exportRows, family);
      if (exportStatus) {
        const seriesCount = new Set(exportRows.map(row => row.series)).size;
        exportStatus.textContent = downloaded
          ? "Exported " + exportRows.length.toLocaleString() + " rows across " + seriesCount + " series."
          : "No observations to export.";
      }
    } catch (error) {
      if (exportStatus) exportStatus.textContent = error.message || "CSV export failed.";
    }
  });
  const selectAll = $("trend-select-all");
  const clearAll = $("trend-clear-all");
  if (selectAll) selectAll.addEventListener("click", () => {
    series.forEach(name => selected.add(name));
    update();
  });
  if (clearAll) clearAll.addEventListener("click", () => {
    selected.clear();
    update();
  });
  update();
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
  renderTrendChart(data.trend, "overview");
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
  renderTrendChart(data.trend, family);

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
