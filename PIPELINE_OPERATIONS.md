# ICC pipeline operations

The standard scheduler collects only after the current NYSE session has
completed, in New York time. It never labels today's live quote as an earlier
close. A separate, explicitly labelled yfinance backcast can repair a short
recent gap using Yahoo's historical daily Close and the last valid seed-date
fundamentals. It is not point-in-time analyst consensus and must not be
described as an original historical ICC observation.

- The two required raw universes are US-all and S&P 500, with conservative
  minimum usable firm counts (1,000 and 250 respectively). Existing valid raw
  snapshots are preserved, and invalid files are never silently overwritten.
- The yfinance backfill is limited to gaps no more than 10 NYSE sessions after
  an original seed snapshot, requires at least 80% ticker-price coverage, and
  stores its own SHA-256 reconstruction manifest. It freezes FE1, growth,
  dividend, shares and membership at the seed date; every generated row carries
  `data_status=reconstructed_backcast`, `fundamentals_asof` and a method label.
  Seeds older than the limit are skipped rather than silently carried forward.
- Extra indices remain optional when a source is unavailable. Their last
  actual observation date is displayed. New panels use matching same-session
  US-all observations and request only missing constituent estimates.
  Dow 30, Nasdaq-100 and Russell 1000 now read their dedicated Wikipedia
  `List of ... companies` pages after the lists moved off the index articles.
  Missing historical memberships must not be filled with today's constituents.
- ETF and country data are collected once using the former website-build
  methodology, validated and archived with constituent files. The build stage
  never requests live holdings, ADRs or quotes. A historical raw-price backcast
  does not reconstruct historical ETF holdings or ADR membership; their actual
  latest observation dates remain visible until a proper same-session rebuild.
- A manual run with `rebuild_only` rebuilds the last complete archived session
  from local input files, independent of the market hours. Before today's
  close, a standard manual run also falls back to this safe offline mode if
  the prior completed session is already archived. A morning reconciliation
  schedule (including Saturday for Friday) or production push repairs a missing
  prior-session core snapshot via the labelled yfinance backcast, subject to
  the 10-session seed-age limit and 80% coverage floor. The explicit manual
  rebuild-only mode never contacts live or historical data providers. Failed
  reconciliation cannot publish a missing or invalid core session.
- The 1,184 pre-fix published raw source selections are frozen in
  `config/legacy_snapshot_manifest.json` with their Git blob digests. Six
  legacy filename/row-date disagreements retain their already-published
  row dates and are explicitly identified; new snapshots cannot do this.
- Source data are committed before site generation. The site catalog links raw
  files to that immutable commit, and `docs/data/source_manifest.json` records
  input checksums. Monthly ZIPs use canonical data and are cached by source
  digest; duplicate annual ZIP bundles are omitted because individual CSVs and
  monthly archives remain available. A generated site larger than 850 MiB is
  stopped, not published.
- The three obsolete generated download directories under docs are pruned
  during the published build. The canonical `data/YYYYMM` and
  `data/derived` archives and their git history remain untouched.
- Workflow test job and full archive regression must pass; production data
  validation and site validation must pass before Pages deployment. Raw
  source data may be checkpointed before a later stage fails; retry preserves
  valid raw snapshots and completes missing same-day derived data.

- Coverage diagnostics and universe-candidate audit files are written to a
  runner-temporary directory and appended to the `icc-coverage-archive` branch.
  Its `coverage_manifest.json` records immutable Git blob IDs, SHA-256 digests
  and sizes. These audit files are not part of the production branch checkout
  or website build; canonical ICC raw snapshots remain in `data/YYYYMM`.
  Coverage summaries use logical `data/coverage/...` paths independent of
  the temporary runner location. Valid raw files are checkpointed before the
  diagnostic archive or optional source stages, including after partial collection.

This is an incremental storage optimization inside the existing public
repository. The yfinance backcast is a clearly separated estimate layer, not a
replacement for point-in-time historical consensus. A separate archival
repository/object store remains a future migration; do not delete canonical
archives or rewrite git history.

## Recovery and publication checks

- Live collection archives the validated S&P 500 member list under
  `data/membership/YYYYMM/sp500_YYYY-MM-DD.csv`. Prior-session recovery
  reads only the exact session's list and original firm rows. Without both,
  recovery uses the labelled historical-close path. The raw file floors still
  apply, and new live S&P 500 panels require 80% of the member list.
- The live collector requests index members early, slows down on quota
  errors, and makes one delayed pass for transient failures and unattempted
  symbols. A sweep interrupted before all candidates are attempted cannot
  become the US-all snapshot. An independently complete S&P 500 snapshot
  can still be saved. Diagnostics count each ticker once and record retries.
- ETF coverage is measured against actual portfolio weights. The collector
  no longer rescales a short holdings list to 100% or guesses the weights
  from unrelated columns. Country estimates reuse original same-day firm
  data where available. Each derived panel can finish independently.
- Raw snapshots are checkpointed before an outage repair and again before
  optional collection. A repaired US-all snapshot cannot feed live derived
  estimates. After validation the daily job deploys Pages before committing
  the website manifest. A scheduled reconciliation rebuilds a lagging
  manifest from archived inputs even if the core files already exist.
- Production history repair and daily publication share a concurrency group.
  An older repair end date cannot move the website behind its published date.
  Use `--dry-run` for a read-only reconstruction preview.

## Session continuity

- A dated run rejects quotes without a regular market timestamp or with a
  different New York session date. A second pass visits unattempted tickers
  first, then temporary errors, then missing or stale prices. All backoff
  sleeps respect the remaining collection budget.
- Index list requests identify this project and stop retrying a refused
  request. The Dow 30, Nasdaq-100 and S&P 500 can use a second constituent
  table from Slickcharts. The same ticker normalization and count checks
  apply to both sources.
- Once the latest close has been published, scheduled reconciliation checks
  the preceding ten NYSE sessions after the frozen cutoff. It checks both
  core archives against the published manifest. A saved but unpublished
  observation triggers a rebuild at the latest close. Missing observations
  use only dated inputs from the gap or earlier. Each new backcast still
  requires 80% coverage and an original seed at most ten sessions old.
  A missing previously published file stops recovery for review.
- Run **ICC read-only provider check** manually or add `[provider-check]` to
  a same-repository PR description before pushing. It checks recent archives,
  current ticker lists, matching alternate lists, dated quotes, historical
  closes and reported weights for two ETFs. It has read-only permissions,
  writes diagnostics outside the checkout and verifies that the archived
  data and website remain unchanged. It never publishes a market session.
