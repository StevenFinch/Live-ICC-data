(function attachTrendExport(root, factory) {
  const api = factory();
  if (root) root.ICCTrendExport = api;
  if (typeof module === "object" && module.exports) module.exports = api;
})(typeof window !== "undefined" ? window : globalThis, function createTrendExport() {
  "use strict";

  function csvCell(value, protectFormula) {
    let text = value === null || value === undefined ? "" : String(value);
    if (protectFormula && /^[\s]*[=+\-@]/.test(text)) text = "'" + text;
    return '"' + text.replace(/"/g, '""') + '"';
  }

  function hasFiniteValue(row) {
    return !!row && row.value !== null && row.value !== undefined && row.value !== "" &&
      Number.isFinite(Number(row.value));
  }

  function safeSlug(value) {
    return String(value || "icc")
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "-")
      .replace(/^-+|-+$/g, "") || "icc";
  }

  function buildCsv(rows) {
    const header = ["date", "series", "metric", "value_decimal", "value_percent", "method"];
    const sorted = (Array.isArray(rows) ? rows : []).filter(hasFiniteValue).slice().sort((a, b) =>
      String(a.date || "").localeCompare(String(b.date || "")) ||
      String(a.series || "").localeCompare(String(b.series || ""))
    );
    const lines = [header.map(value => csvCell(value, false)).join(",")];
    for (const row of sorted) {
      const value = Number(row.value);
      const fields = [
        row.date,
        row.series,
        row.metric || "ICC",
        String(value),
        (value * 100).toFixed(6) + "%",
        row.method || "ICC calculation"
      ];
      lines.push(fields.map((field, index) =>
        csvCell(field, index === 0 || index === 1 || index === 2 || index === 5)
      ).join(","));
    }
    return lines.join("\r\n") + "\r\n";
  }

  function buildFilename(rows, family) {
    const valid = (Array.isArray(rows) ? rows : []).filter(row =>
      hasFiniteValue(row) && /^\d{4}-\d{2}-\d{2}$/.test(String(row.date || ""))
    );
    if (!valid.length) return safeSlug(family) + "_icc_empty.csv";
    const dates = valid.map(row => String(row.date)).sort();
    const seriesCount = new Set(valid.map(row => String(row.series || ""))).size;
    return safeSlug(family) + "_icc_" + dates[0] + "_to_" + dates[dates.length - 1] +
      "_" + seriesCount + "series.csv";
  }

  function download(rows, family) {
    const valid = (Array.isArray(rows) ? rows : []).filter(row =>
      hasFiniteValue(row) && /^\d{4}-\d{2}-\d{2}$/.test(String(row.date || ""))
    );
    if (!valid.length) return false;
    if (typeof Blob === "undefined" || typeof URL === "undefined" ||
        typeof document === "undefined" || typeof URL.createObjectURL !== "function") {
      throw new Error("CSV download is not supported in this browser.");
    }
    const blob = new Blob(["\uFEFF", buildCsv(valid)], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = buildFilename(valid, family);
    anchor.style.display = "none";
    document.body.appendChild(anchor);
    anchor.click();
    anchor.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    return true;
  }

  return { buildCsv, buildFilename, download };
});
