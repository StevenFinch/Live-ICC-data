"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const { buildCsv, buildFilename } = require("../docs/trend-export.js");

test("exports selected observations in stable date and series order", () => {
  const csv = buildCsv([
    { date: "2026-12-14", series: "S&P 500", metric: "ICC", value: 0.0848683, method: "Historical backcast" },
    { date: "2026-12-11", series: "All market", metric: "ICC", value: 0.09, method: "ICC calculation" },
    { date: "2026-12-11", series: "S&P 500", metric: "ICC", value: 0.08, method: "ICC calculation" }
  ]);
  const lines = csv.trim().split("\r\n");
  assert.equal(lines.length, 4);
  assert.equal(lines[0], '"date","series","metric","value_decimal","value_percent","method"');
  assert.match(lines[1], /^"2026-12-11","All market","ICC","0\.09","9\.000000%"/);
  assert.match(lines[2], /^"2026-12-11","S&P 500"/);
  assert.match(lines[3], /^"2026-12-14","S&P 500","ICC","0\.0848683","8\.486830%","Historical backcast"$/);
});

test("quotes commas and embedded quotes correctly", () => {
  const csv = buildCsv([
    { date: "2026-12-14", series: 'Consumer, "Cyclical"', metric: "ICC", value: 0.1, method: 'Source says "backcast, frozen fundamentals"' }
  ]);
  assert.match(csv, /"Consumer, ""Cyclical"""/);
  assert.match(csv, /"Source says ""backcast, frozen fundamentals"""/);
});

test("protects spreadsheet formula injection in text fields", () => {
  const csv = buildCsv([
    { date: "2026-12-14", series: "=HYPERLINK(\"https://bad.example\")", metric: "ICC", value: 0.1, method: "+cmd|' /C calc'!A0" }
  ]);
  assert.match(csv, /"'=HYPERLINK\(""https:\/\/bad\.example""\)"/);
  assert.match(csv, /"'\+cmd\|' \/C calc'!A0"/);
});

test("skips invalid numeric observations and returns a header for no rows", () => {
  const csv = buildCsv([
    { date: "2026-12-14", series: "All market", value: null, method: "Unavailable" }
  ]);
  assert.equal(csv.trim().split("\r\n").length, 1);
});

test("builds a descriptive, filesystem-safe filename", () => {
  const filename = buildFilename([
    { date: "2026-12-11", series: "All market", value: 0.09 },
    { date: "2026-12-14", series: "S&P 500", value: 0.08 }
  ], "marketwide");
  assert.equal(filename, "marketwide_icc_2026-12-11_to_2026-12-14_2series.csv");
});

test("does not start a browser download when no observations are selected", () => {
  const { download } = require("../docs/trend-export.js");
  assert.equal(download([], "marketwide"), false);
});
