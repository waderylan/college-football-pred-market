# Saturday Labs | Live football and paper trading

Milestone count = 8

## Execution contract

Build a laptop-hosted workflow that records public game and market observations, displays our win forecasts, replays what the system knew, and evaluates hypothetical strategies. Trace every fill back to an observed book, forecast, policy and contract. Collection continues when the browser closes. The dashboard stays on localhost.

This is the active queue. The [original plan](archive/OG_PLAN.md) preserves the completed platform work, [local archive setup](archive/OG_PLAN.md#local-research-data) and [model zoo](archive/OG_PLAN.md#batch-1-and-local-dashboard). The [research reference](research/PROJECT_SPEC.md) holds hypotheses. Start with M00 and stop after M07. The gate distinguishes active and archived tests by filename.

| Phase | Deliverable |
|---|---|
| [M00](#phase-0--make-plays-easy-to-read) | At-a-glance possession, play type and official result |
| [M01](#phase-1--record-games-and-books) | Recoverable recorder and feed status |
| [M02](#phase-2--forecast-live-games) | Live play-by-play and versioned forecasts |
| [M03](#phase-3--replay-a-recording) | Deterministic replay and offline export |
| [M04](#phase-4--simulate-decisions-and-fills) | Paper strategies and depth-aware fills |
| [M05](#phase-5--reconcile-positions-and-cash) | Simulated cash, positions and settlement |
| [M06](#phase-6--compare-experiments) | Reproducible model and strategy comparisons |
| [M07](#phase-7--run-capture-on-google-cloud) | Scheduled capture while the laptop is off |

### Agent workflow

From the repository root use `python -B .agents/skills/next-milestone/scripts/milestone.py next` and follow [the skill](../.agents/skills/next-milestone/SKILL.md). Pin the first unchecked goal. Its file is `tests/acceptance/test_live_mNN.py`. Implement each named test as a top-level pytest function. Exercise the actual parser, store, model, simulator or UI. Fake transport and clocks at the boundary. Show each test catches a plausible defect. Preserve archived tests and public interfaces. Verify offline with locked dependencies, run the phase's CLI and browser flow, then use `verify MNN` and `finish MNN`. Only the reviewer calls `finish` on coordinated builds. Update changed facts here. Use no parallel progress tracker.

### Decisions shared by all phases

- Use Python 3.12 and uv, SQLite WAL with one writer for active records, immutable Parquet snapshots and DuckDB for analytical scans in M06. Keep browser code in the existing dashboard. Keep artifacts under `SATLAB_HOME` or ignored `.local/` by default. Preserve current `--base` and `--output` behavior.
- Reuse `core/store.py` and `core/replay.py` for availability semantics. Keep transport, scheduling, reduction, prediction, strategy, execution and accounting separate. Domain and venue adapters translate their inputs before crossing the shared boundary. A forecaster never reads a market order book unless a later experiment explicitly declares those features. The initial models use football only.
- An observation includes stable provider identity, revision, UTC event time, provider publication or book time, first receipt time and validated availability. Preserve missing provider times as null. Effective visibility is the latest required availability time including processing and known later publication. Use `(known_at, seq)`, with a persisted monotonic sequence per recording. A decision records the exact prefix, including the sequence boundary for timestamp ties. Corrections append evidence and affect only subsequent views.
- Label input provenance observed, reconstructed or synthetic. Label an analysis as originally recorded, reproduced from original decisions, or a hypothetical rerun. Reconstructed timing and invented books cannot qualify as observed execution evidence. Store provider rights, parser versions and checksums. Keep permission to collect, retain, display and redistribute distinct. Publish invented fixtures and approved aggregates. The live workflow uses read-only public endpoints and simulated execution.
- Add commands under `uv run --locked satlab`. Finite commands return one JSON document with content IDs and reason counts. Use existing exit codes and send diagnostics to stderr. Honor `SATLAB_OFFLINE=1` at external transport boundaries. Offline demos use invented provider-shaped packets and a deterministic clock. They run without private archives or remote services. Give each phase a CLI path and a loopback browser flow.
- Use model states and metrics from `core/zoo.py`, `models/portable.py` and the existing training outputs. Freeze exact model and feature versions for each paper session. Record every decision, abstention, training attempt and result. Collection, inference, simulation and training have separate bounded queues. ML jobs can use the existing CPU/GPU workflows. Recording and replay run on CPU.
- Start at **Overview** with data availability and links to **Games**, **Models**, **Data** and **Experiments**. Games includes past games, live games and recording replay. Open the field after explicit matchup selection. Models includes catalog, saved models and training runs. Data includes feature definitions and recording inventory. Experiments includes practice trading and comparisons. Keep the game and play in the URL when navigating the archive. Put technical details behind a disclosure, show units and the reason for missing data, and retain play position and keyboard focus on updates.
- Bind to `127.0.0.1` and keep the current host, origin and mutation token checks. Escape feed text. Accept validated IDs and typed options. Test desktop at 1360×900 and mobile at 375×812 in headless Chromium against the real loopback API. Provision the locked browser with `uv run --locked playwright install chromium` before the offline gate if it is missing. Check displayed values, keyboard interaction, no horizontal overflow and no external browser requests.

## Phase 0 — Make plays easy to read

- [x] M00 Show possession, play type and official result at a glance

**Goal** Understand any play from the feed row or selected-play panel without reading the provider's full description. See how the play changed the offense's chance to win the game. Apply the change to historical games first. Reuse the same presentation in Live and Replay.

**Spec** Read `src/satlab/domains/cfb/replay.py`, `src/satlab/static/lab.js` and `src/satlab/static/lab.css`. Keep the field and Win chances visible. Preserve original descriptions and source fields so an ambiguous result can be checked.

**Build**

1. Give each row a consistent hierarchy. Show quarter and clock, possession at the snap with team abbreviation and direction, play type, and official result. Include down/distance and starting spot in the compact context line. Use ordinary labels such as **Rush**, **Pass incomplete**, **Sack**, **Punt**, **Touchdown**, **Turnover**, and **No play**. Use team labels and text alongside color. Show explicit possession changes, for example **MIA → VT · Interception**. A kicking team and receiving team are roles separate from ordinary offensive possession. If the source cannot establish a field, show it as unknown. Do not guess from the last team mentioned in the text.
2. Separate the attempted action from the enforced result. For the request's example, display **MIA · Rush · No play**, then **Holding on MIA · 10 yd · ball at VT 34** when those facts are supported. Preserve the attempted 5-yard gain in the full description, never as credited yardage. A nullified play gets no gain arrow and no turnover or score badge from the nullified action. Show the enforced spot when known. A declined penalty leaves the credited result visible. Offsetting penalties, uncertain enforcement, and administrative entries get their own labels. Never advance the score or possession based on text alone.
3. Prefer structured provider fields. Add one small normalizer if the archive lacks reliable result fields. Use narrowly scoped text markers for cases such as an explicit “NO PLAY” and a clearly marked penalty. Record which values are inferred from text. Keep the original description in a **Full description** disclosure. Escape it. Keep separate before and after fields so M02 can reuse the schema without creating new inference inputs.
4. Keep the feed visually scannable on desktop and mobile. Keep the current play, focus, filters and model selection when opening the description. Render each row from its normalized data once per list change. Advancing updates the current row, field and selected-play summary without refetching the game or rebuilding the entire feed. Review possession and result order at both required viewport sizes.
5. In the selected play show **[Offense] win chance**, the current pre-snap estimate and the estimate before the immediately following snap in the original feed, and the signed difference in percentage points. Show the team and a compact delta in the feed row. For both values use the same in-game model and the team that had the ball at the start of the selected play. Convert home probability to its complement for the away offense, including on turnovers. Keep the fixed pregame model separate. Use the original ordered plays even when the view is filtered. When offense or either estimate is missing, a snap is missing, or the next source row has no eligible state, show that the change is unavailable. Do not skip ahead and attribute multiple plays to one. Label the comparison **Before play → Next snap** so users know it compares two recorded states.

**Verify** Use `tests/acceptance/test_live_m00.py` with a tiny historical game fixture served through the actual loopback API. Provision the browser in this phase under the shared dashboard contract.

- `test_play_summary_nullified_rush` Feed the quoted Miami rush and holding example. Verify MIA possession, attempted rush, no credited gain, enforced spot at VT 34, and unchanged score. The preserved source description still contains the attempted gain.
- `test_play_summary_result_variants` Cover a declined penalty with a credited gain, a live interception, a nullified turnover, a kickoff, and unknown possession. Verify displayed sides, labels, field markers and credit match the official result.
- `test_play_summary_dashboard` On desktop and mobile, compare normal runs and passes with the no-play penalty. Verify concise rows, keyboard disclosure, no added game fetch when stepping, and preserved cursor and model selection. Use an away turnover with home probability moving from 25% to 65%. The row must show the away offense's 75% to 35% change of −40 percentage points, even when a filter hides the next snap. Check the unavailable case when either estimate is missing.

## Phase 1 — Record games and books

- [x] M01 Record one slate and recover a stopped recorder

**Goal** Start collection once, discover eligible games and matched markets, and see gaps without opening a game.

**Spec** Research sections 5, 7 and 8. Read `core/store.py`, `core/publication.py`, `markets/contracts.py`, `markets/archive.py` and `lab.py`. For the earlier provider, inspect `Desktop/CS599-AAI/HW1/src/market_agent/providers/game_state.py` if present. Relevant entry points are `SportsStateClient`, `_football_situation` and `_espn_play`. The second checkout is optional. Implement the data adapter inside Saturday Labs.

**Build**

1. Add `core/journal.py` and `core/recording.py`. Separate capture envelope, parser output and event commit. Under `<home>/recordings/<id>/` store SQLite tables for sessions, packets, events, cursors and issues. Save packet source, request/connection ID, receipt, readiness, status and content digest. Store permitted raw bytes by digest. Events include local sequence, kind, source, entity key, optional game, revision, upstream sequence if present, times, payload, digest and tombstone. Index by game, contract and visibility. Validate local paths and schema versions.
2. Commit packet events, issues and cursor in one transaction under a single writer lease. Record health for identical polls without adding duplicate plays or executable inventory. On restart acquire the lease and resume at the committed cursor. Reconnect with a full snapshot. Record gaps on backpressure, timeout, rate limiting, disconnect, disk failure or malformed data. Invalidate affected projections until resynchronized. Bound queues and bytes with visible counters.
3. Add `domains/cfb/espn.py`. Discover via the public ESPN college-football scoreboard. Use local date, timezone default America/Denver, adjacent UTC dates, and groups 80/81 to reconcile FBS/FCS cross-listings. Detect truncated replies. Store scheduled/active/halftime/final/postponed/cancelled lifecycle. Preserve football season across January bowls. Forecast coverage starts with two verified FBS teams. Use one `summary?event=<discovered_id>` request for state and drives. Confirm event and participant IDs, sides and kickoff. Preserve numeric `start` and `end` positions, score, clock and original play ID. Deduplicate overlapping snapshots. Append content revisions when a play changes. Missing plays in a partial window remain. An explicit removal or two complete snapshots confirming removal can append a tombstone.
4. Add read-only adapters under `markets/feeds/`. Use public REST books for Kalshi and the public market stream for Polymarket. Start from a full snapshot. Apply documented level updates, handling zero size as removal for absolute sizes. Sequence or checksum gaps invalidate the book until resync. Retain bids, asks, sizes, timestamps, suspensions, trades and settlement revisions. A trade supplies no displayed depth. Use Decimal. For complementary Kalshi binary books, derive the YES ask and size from the best NO bid and its size. Preserve the original offer identity. Confirm current schemas at implementation time. [Kalshi public data](https://docs.kalshi.com/getting_started/quick_start_market_data) · [Kalshi books](https://docs.kalshi.com/getting_started/orderbook_responses) · [Polymarket real-time data](https://docs.polymarket.com/market-data/realtime-data)
5. Match using canonical team crosswalk, exact participants, football season and scheduled kickoff within a configured 30-minute tolerance. Crosswalk IDs come from upstream, never guessed from names. Require a unique match and verify full-game winner terms, team side, overtime, push/void rules, payout currency and settlement authority. Preserve source rule evidence and mapping revision. Quarantine conflicts and display unmatched games.
6. Use explicit start/stop. Initial settings are 60-second discovery, 5-second polling for active football and REST books, four concurrent requests per host, 10-second timeout and bounded retry honoring provider limits and Retry-After. Cover the discovered slate subject to configured limits. Record missed polls. End active collection on finals after a short reconciliation window. Keep unresolved settlement tracking independent. Implement `record start --config PATH --date YYYY-MM-DD`, `record status --id ID`, `record stop --id ID` and `record demo --scenario saturday --id demo01`. The demo IDs and event boundaries are deterministic.
7. Put **Feed status** in the dashboard. Show active game count, matched markets, latest receipt and source errors. Start or stop explicitly. Two tabs share one recorder. An offline demo (`python -m satlab.lab --demo --base PATH --port 0` under locked uv) serves fixture data through the real API and cannot start external collection.

**Verify** Use `tests/acceptance/test_live_m01.py`. Demonstrate that blindly appending overlapping drives fails the revision test.

- `test_live_record_slate` Deduplicate a 13-game slate across adjacent dates, keep a January bowl and reject a market with swapped sides. Preserve unmatched football games.
- `test_live_record_recovery` Save a play, its duplicate and a correction. Replay old and new values. A partial window preserves the play. Kill a write between event and cursor operations and recover without duplicated rows.
- `test_live_record_books` Derive 0.58 ask for three from a complementary 0.42 bid. Delete an absolute-size level at zero. Drop actionable quotes after a gap, then restore after a valid full snapshot.
- `test_live_record_dashboard` A timeout or 429 leaves a visible reason and valid scores from the other feed. Start and stop from two tabs and verify counters after restart. Reject cross-origin commands. Assert no external calls in offline mode.

**Local operation** Use `uv run --locked satlab record demo --scenario saturday --id demo01` to record 13 invented games, one matched book and a simulated provider rate limit. Use `uv run --locked python -m satlab.lab --demo --base PATH --port 0` for the Feed status controls. For collection, start from [the example config](../configs/recording.example.yaml). The recorder scans ESPN's slate and verifies market candidates supplied with a provider ID crosswalk and rule evidence. Configure permission for the source before capture. Pass that config to the CLI or start the archived dashboard with `--record-config PATH`. The recorded venue snapshots and fixture delay cannot establish live timing.

## Phase 2 — Forecast live games

- [x] M02 Show a selectable live matchup with frozen model forecasts

**Goal** Display the field, clock and our probabilities. Identify when each estimate was produced and the evidence behind it.

**Spec** Read `domains/cfb/strength.py`, `in_game.py`, `cohorts.py`, `scoring.py` and `replay.py`. Historical `predict_game` ties the game season to its fit and joins archived rows. Live inference needs an explicit pinned artifact and schedule-only context.

**Build**

1. Add a pure `domains/cfb/live.py` reducer and forecast adapter. Retain last completed play separately from current situation. Store score, period, clock, possession, down, distance, yards to goal, absolute spot, drive/snap identity, availability and parent event IDs. Home attacks right, so a home offense with `y` yards to goal is at `100-y` and an away offense is at `y`. Verify coordinates, especially after turnovers.
2. Prefer a coherent current situation from the same response as its state. Use a completed play end for the upcoming snap only when clock, possession, score and drive agree. Backfilled states are retrospective. Never use the scoring play's after-score as its before-score. Skip administrative plays, kickoffs, conversions, review, conflicting state and overtime. Resolve zero distance to goal-to-go only when confirmed by context. Use the existing in-game input bounds. Do not interpolate the clock for decisions.
3. Pin the exact zoo ID, state digest, feature schema, calibration and fit availability per session. Pick the fit independently of the live season. The latest existing in-game fit is labeled 2025, with training through 2024. Reuse it only after checking compatibility. Derive pregame Elo and home-field context by exact game/participant ID or replay strength with a schedule-only row at kickoff minus 90 minutes. Preserve pending schedule rows in the ordered replay and mask later outcomes. Historical reconstructed context retains its documented delay and provenance. A late computation cannot become an original pregame prediction.
4. Share the historical feature transformation and model coefficients. Use `portable.predict` and the original margin-to-probability transform for pregame odds. Use the separate logistic model in regulation. Persist per state revision, horizon, model digest and context digest. Store decision cursor, feature hash, processing completion and output time. Deduplicate repeated snaps. Keep stale async outputs out of the current view. Log forecast omissions with reasons.
5. Add local Live games and game detail APIs with cursor-based updates. Select a game explicitly. Display **Pregame**, **Before next snap**, model version and last valid update. When disconnected, inconsistent or over 15 seconds from the last valid active response, pause forecasts and show the last estimate as history. Unknown provider lag stays visible. Changing the displayed model preserves the current play.
6. For actual live qualification, capture an active game from pregame through final and measure usable-state coverage, corrections, receipt lag where source time is verifiable, and time from receipt to ready forecast. Report p50/p95 and denominators. An HTTP roundtrip measures request time. Keep **Live timing unverified** until active evidence supports it. Allow offline acceptance without an active game.

**Verify** Run `satlab record demo --id demo01` in a fresh home, then `satlab live inspect --demo --recording demo01 --game 81000001 --at-seq N` under locked uv. Use the `last_seq` from the recorder output for N. In the dashboard use **Games → Live**. **In progress** is the default and no matchup is selected until clicked. Unconfirmed games stay available under their own filter. Use `tests/acceptance/test_live_m02.py`.

- `test_live_context_cutoff` A delayed 42–7 result affects ratings only after availability. Compare a rebuilt context with historical features at the same cutoff, including pending schedule rows.
- `test_live_presnap_model` A 2026 fixture uses a frozen earlier model and logit ln(3) gives 0.75. Changing the upcoming play result leaves the estimate identical. Corrupted weights or a future fit cannot score.
- `test_live_state_freshness` Verify both field directions and Q2 10:00 equals 2,400 seconds remaining. Exercise turnover, missing score, stale response and overtime. A slow earlier forecast cannot replace the current one.
- `test_live_game_dashboard` Select a fixture game, switch model, then advance one snap. Verify scores and probabilities change at the intended boundaries. Disconnect the feed and verify the reason and recovery.

## Phase 3 — Replay a recording

- [x] M03 Reproduce visible game and market state at any cursor

**Goal** Read a sealed recording offline. Pause, step, speed up and seek without changing later results.

**Spec** Reuse `core/store.py`, `core/replay.py` and the M02 reducer. The historical dashboard's joined finals and play text are retrospective.

**Build**

1. Add `record seal --id demo01`. Freeze a committed prefix, export immutable Parquet partitions by date/kind, and atomically publish a manifest pinning schema, parser/reducer versions, provenance, gap intervals, file hashes, sequence bounds and logical input digest. Training takes immutable input IDs. Preserve nullable source times and original bytes where allowed. Check file integrity before reading. Keep logical hashes independent of file layout.
2. Add a domain-independent dispatcher with virtual clock, `step`, `advance_to`, `seek` and immutable consumer state. Live tailing and replay share reducers and timers. Tied observations obey local sequence. Recorded decisions use their recorded boundaries. In hypothetical mode process ready observations at a timestamp before timers at that time. Schedule forecast completion with pinned delay and deterministic secondary order. Timers expire during quiet intervals. UI playback speed changes rendering only.
3. Store checkpoints by recording digest, cursor, config and code version. Include reducer, revisions, timers and each consumer's state. Restore the nearest earlier compatible checkpoint and replay forward. A corrupt checkpoint can be rebuilt. Corrupt recording data stops execution. Independent viewers and forks have independent cursors.
4. Add **Replay** with explicit recording and game, **As recorded** or **What if**, pause/play, snap stepping, 1×/10×/60× and seek. Chart model probability and observed prices across time, with labelled axes and breaks for gaps. Clicking a point restores the cursor. Hide future text, score and settlement. Offer return to live for an active capture.
5. Add `replay verify --recording demo01 --snapshot DIGEST`. Compare semantic hashes across processes and report first differing cursor or field. Record hypothetical outputs under separate IDs.

**Verify** Use `tests/acceptance/test_live_m03.py` and an offline sealed demo.

- `test_live_replay_ties` Score 7–3 at sequence 10 and corrected 6–3 at sequence 11 with the same timestamp. A decision between them sees 7–3. A stale revision cannot undo a tombstone.
- `test_live_replay_invariance` Same reducer outputs and forecast hashes at all speeds and after backward seek. Expiry fires during silence. Two viewers can pause at different states.
- `test_live_replay_integrity` Export while new rows arrive and prove only the pinned prefix was read. Alter one Parquet value and require rejection. Seek before final and confirm no final or settlement is exposed.
- `test_live_replay_dashboard` Step across a touchdown and rewind via its chart. Check score, clock, text and prices at each position. Missing prices leave a usable field.

**Local operation** Set `SATLAB_HOME` to the same base used by the dashboard. Run `uv run --locked satlab record seal --id demo01`, then verify the returned snapshot with `uv run --locked satlab replay verify --recording demo01 --snapshot DIGEST`. Open **Games → Replay** and select that recording, or open it from **Data → Recordings & feeds**. **Past games** opens downloaded historical games. An as-recorded view may have no forecast until the original inference was recorded and became visible. A What if view only scores with a compatible fit and context.

To try seeking, record `uv run --locked satlab record demo --scenario replay --id seek-demo` and seal `seek-demo`. Select **Example School 2 at Example School 1** in Replay. Drag from the opening score to the touchdown and back. Games with only a schedule observation show why seeking is unavailable.

## Phase 4 — Simulate decisions and fills

- [x] M04 Simulate strategies against delayed, finite books

**Goal** Select a recording, model and strategy, then explain each abstention, cancellation and simulated fill.

**Spec** Extend `markets/paper.py` and `contracts.py`. Existing paper replay is pregame-only and stops at kickoff. Preserve that path and its tests. Add explicit in-game eligibility.

**Build**

1. A pure strategy emits a buy intent or a reason. Execution consumes that intent on the replay clock. Start with `no_action`, `fixed_edge` and `agreement`. Restrict to matched full-game binary winners including overtime, $1 unit payout, known void and settlement rules. Hold to settlement. Exclude passive orders, shorts and borrowing. Use forecast probability for the purchased side, taking the complement only when supported by binary rules. Reject drive, pace and passer forecasts as winner forecasts.
2. Pin config, fee rule/effective time, limits, model versions, rule digest, venue, account, game scope and exact data prefix. Default strategies disabled. Fixed edge uses strictly `p > ask + fee + threshold`. Agreement uses the lower of two independent compatible probabilities that favor the same side. Count distinct weight digests. With missing or stale inputs, abstain. Evaluate at most once per strategy, model configuration, contract and confirmed pregame checkpoint or snap, even after a retry or correction. Keep original decisions.
3. Reserve cash and exposure at intent. Arrival is decision plus configured delay. For pregame, decision, arrival and fill must precede kickoff. For in-game require active eligible regulation throughout. Cancel on a new snap, interruption, suspension, revision affecting inputs, unhealthy feed, expiry or venue book reset. For prospective live simulation require qualified timing from M02. Default to replay.
4. Fill using the first trustworthy displayed offer after arrival and through the wait deadline. Require both source and receipt/visibility times at or after arrival. Recheck price against original ask as limit, fees, edge, freshness and remaining caps. Use best-level depth, floor fractional units, immediately cancel remainder. Reject missing depth and unknown source time. Do not skip an unfavorable first valid quote in search of a better one. Repeated unchanged depth does not refill consumed capacity. Pool capacity across order attempts sharing the same physical venue offer, including complementary representations. Independent counterfactual accounts each get independent capacity.
5. Use Decimal. Pin fee precision and rounding. If the true fee is unknown, only an explicitly hypothetical fee experiment can run. Fixture policy uses 0.66 probability, $0.58 limit, $0.01 per-unit fee, 0.02 edge threshold, size five, two seconds delay and five seconds wait. A valid ask for three after arrival costs $1.77. Reject equality at 0.61 and reject $0.59 after arrival even though edge remains. Include intent, decision quote, fill quote, model/state digest, event times, partial size, costs and reason in output.
6. Expose **Start simulation** and **Stop simulation** with **Simulated** visible. Model cards show task, training period and inputs. Preview price, fee, estimated difference, maximum cost and delay. Stopping releases pending reservations without stopping collection. Show timeline markers with expandable explanations. Never change running policy pins when selecting a display model.

**Verify** Implement `paper run --recording demo01 --snapshot DIGEST --config configs/paper/demo.yaml`. Run the original pregame demo unchanged. Use `tests/acceptance/test_live_m04.py`.

**Local operation** Run `satlab record demo --scenario paper --id paper-demo`, then `satlab record seal --id paper-demo`, using `uv run --locked` for both commands. Select the sealed recording in **Experiments → Practice trading** or pass its digest and [demo config](../configs/paper/demo.yaml) to `paper run`. The demo uses an invented game, a fixed winner forecast and an explicitly hypothetical flat fee. Recorded Kalshi REST books have no source timestamp and cannot produce simulated fills.

- `test_live_paper_horizons` A pregame arrival at kickoff rejects. A qualified in-game arrival after kickoff can fill. Reject stale, OT, swapped side and incompatible forecast.
- `test_live_paper_arrival` Get exactly three units for $1.77. Reject an old source quote received late, $0.59 followed by $0.56, and a market suspended then reopened during the wait.
- `test_live_paper_depth` Simulate consuming three of five twice across repeated snapshots. Total stays at five or less. A separate account retains independent capacity. Seek and retry cannot duplicate fills.
- `test_live_paper_dashboard` Start and stop a simulation, inspect partial and rejected fills, verify the forecast pins stay fixed, and check that normal game collection continues.

## Phase 5 — Reconcile positions and cash

- [x] M05 Account for every simulated cash change and settlement

**Goal** Read cash, reserved amount, open cost, realized P&L and exposure. Inspect the source decision and settlement for any line.

**Spec** Read `markets/paper.py`, `contracts.py` and M04 intents. Settlement comes from the pinned venue authority. A football final supplies game evidence.

**Build**

1. Add `markets/ledger.py`. Append balanced entries for funding, reservations, release, fills, fees, settlement and correction. Use exact decimals and unique operation IDs. In one transaction enforce cash and exposure limits and write projections. Pending orders reserve cash. Reject overspend across simultaneous games. Restart rebuilds projections from ledger and restores pending intents. One currency per account. Keep experiment accounts independent.
2. Include provenance and effective time on every settlement. For each revision reverse the previous settlement entries and apply the new payout at its own availability. For a $1 winner pay quantity, for a loss pay zero, and for a confirmed refund follow pinned refund terms. Preserve previous reports as of their own cutoff. An unresolved or mismatched settlement has an explicit reason and remains pending.
3. Verify at each cursor that initial cash plus posted cash flows equals cash balance, reservations never exceed cash, and summed fills equal position quantities net of settlement. Define realized P&L as settled payouts minus settled cost including fees. Default to displaying open cost without estimating value. An optional liquidation estimate uses fresh bids and supported depth, with unknown coverage visible. Separate it from cash and realized P&L.
4. Practice trading results include Portfolio with cash, reserved, open cost and realized P&L. Filter by account, time and game. Positions show pending settlement, costs and size. Clicking a row opens its proof chain through quote, forecast, field and rule. Add `paper account --id ID --through-seq N` and a local ledger export with the pinned cursor.

**Verify** Use `tests/acceptance/test_live_m05.py`.

**Local operation** Record and seal the `portfolio` demo scenario for a synthetic partial fill and venue settlement. After running it, use the Portfolio cursor to inspect balances before and after settlement. Use `paper account --id ID --through-seq N --export PATH` for a local JSON export. The cursor is a ledger entry number.

- `test_live_cash_conservation` A $10 account buying three at total $1.77 has $8.23 cash and open cost $1.77. A win pays $3 and yields $11.23 cash and $1.23 realized profit. Loss yields $8.23 and −$1.77.
- `test_live_settlement_revision` Preserve the prior report after a winning settlement is revised to a full refund. New cash equals $10. A repeated revision posts nothing. A football final alone leaves the position pending.
- `test_live_portfolio_recovery` Race two intents against one cash limit. Restart between reservation and fill and verify exact balances and one fill. Stop releases unfilled cash.
- `test_live_portfolio_dashboard` Check values before and after settlement, then open proof links. A missing bid or unresolved settlement displays a reason separate from realized return.

## Phase 6 — Compare experiments

- [x] M06 Run a reproducible comparison

**Goal** Pick recordings, forecasts and policies, preview the number of runs, and compare results on the same observations.

**Spec** Research sections 4–7. Reuse `core/tracking.py`, `core/studies.py`, `core/metrics.py`, `core/splits.py` and the zoo. Keep a portable experiment definition for local and existing training compute workflows.

**Build**

1. Add a validated config for immutable snapshots, models, policy versions, timing and fee scenarios, budgets, split, seed and metrics. Preview combinations and estimated workload. Bound the worker pool and allow cancel/resume. Record failed attempts and all tested variants. Deduplicate equivalent inputs by canonical config digest. Key each account by input hashes and run settings. Failed attempts never appear as complete results.
2. Use chronological disjoint development and evaluation groups. Keep all plays, markets and related outcomes for each game together. Training labels must be available before fit. Record a frozen future test window before model selection. Keep observed, reconstructed and synthetic cohorts separate. Compare the same game/decision support and report missing coverage separately. Include a no-action strategy, a football baseline and a same-time market reference when available. Retain games without quotes in football quality reports.
3. Scan sealed data through DuckDB using generated paths and typed filters. Report Brier score, log loss and calibration alongside net paper P&L, costs, fill rate, exposure, max drawdown when valuation coverage supports it, and no-action reasons. Use game/weekly clustered paired intervals and include denominators. Report latency and fee sensitivity from the same recorded data. Keep cash history distinct from valuation. Record assumptions and reject unsupported metrics explicitly. Candidate hypotheses include market response after a score, opportunity decay with lag and calibration by game state. Keep new studies out of the queue.
4. Experiments → Compare experiments shows a step-by-step form, models from the selected recordings and strategy settings. Preview coverage and run count. Show simulated results. Plot P&L by time, compare forecast quality separately, and offer drill-down to a fill, no-fill or excluded observation. Save the configuration, metrics and explainable tables locally. Use `paper experiment --config PATH` and `paper verify --run ID`, with a reproducible demo config that starts from the M01 recording.

**Verify** Use `tests/acceptance/test_live_m06.py`. Start from a fresh temporary home, run each prior demo command and compare independent CLI and browser views of the same experiment. **Experiments → Saved results** opens saved comparisons after a refresh and verifies the completed variant checksums.

**Local operation** In a fresh `SATLAB_HOME` run `satlab record demo --scenario experiment --id demo01`, then `satlab record seal --id demo01`. Run `satlab paper experiment --config configs/paper/experiment.yaml` and pass the returned ID to `satlab paper verify --run ID`. Prefix each command with `uv run --locked`. The example compares two fixture models and two strategies. In **Experiments → Compare experiments**, choose recordings, recorded winner models, strategies, dates and trading assumptions. Preview before starting. A model evaluation's **Use in an experiment** link checks that the same model digest occurs in a sealed recording. Saving or evaluating a model does not create recorded forecasts. Re-submit the same inputs to resume completed variants after cancellation.

- `test_live_experiment_alignment` Compare two model-policy pairs across identical input boundaries. Reject games split across training and testing. Keep unquoted games in forecast metrics and never count them as fills.
- `test_live_experiment_sensitivity` The worked $1.23 case fills at the short delay and expires at a longer delay after all offers pass. Vary fees and prove forecast scores stay equal. Do not pool independent accounts.
- `test_live_experiment_reproduction` Repeat with a fresh process and verify semantic hashes of scores, decisions and ledger. Abort a run midway, then resume with no duplicate completed attempts. An input hash change produces a new ID.
- `test_live_experiment_dashboard` Select two models and two strategies, preview four combinations, start and inspect the comparison. Trace a simulated fill to its exact play and book. Show a cancelled run distinctly from a losing strategy.

## Phase 7 — Run capture on Google Cloud

- [x] M07 Schedule a bounded cloud recorder and import captures locally

**Goal** Collect a scheduled slate while the laptop is off. Import sealed observations into the localhost dashboard and replay them with the existing models.

**Spec** Use the M01 recorder and M03 snapshots. Use the Education billing account, a CPU-only Cloud Run Job, Cloud Scheduler and a private Cloud Storage bucket. Use a dedicated project or separately named and permissioned resources in an existing project approved by the owner. Rylan Wade confirmed $28 in Education credit, authorized the ESPN recording, and requested a postseason cutoff in place of checking credit expiry. The operator defaults to the end of the postseason. Confirm the gross pilot estimate and schedule before deployment. [Cloud Run job scheduling](https://cloud.google.com/run/docs/execute/jobs-on-schedule) · [Job timeouts](https://cloud.google.com/run/docs/configuring/task-timeout) · [Billing budgets](https://cloud.google.com/billing/docs/how-to/budgets)

**Build**

1. Package the recorder without private datasets, model archives or local credentials. Use the same provider adapters and persisted observation schema. Run one job task per configured slate, with explicit time window, task timeout and bounded retry. Key capture and leases by slate, reject overlaps, and resume from a verified checkpoint. Store checkpoints and immutable Parquet segments in the bucket. Publish a manifest last using conditional object writes. Keep SQLite on local job storage during execution and commit/export at a consistent boundary. Incomplete uploads never appear as sealed recordings.
2. Give the scheduled invoker and recorder only their required permissions. Keep the bucket private and the dashboard on localhost. Provide checked-in deployment templates and explicit dry-run, start, stop and teardown commands. The offline test suite provisions no resources. Show the planned capture windows, max invocations, retry allowance, provisioned CPU/memory runtime, storage, request, logging and download assumptions in the dry run.
3. Plan one short pilot first, then expand to selected Saturdays before expiry if usable. Use a proposed total gross ceiling of $20 or the verified remaining balance if lower. Include storage and shutdown in the estimate and leave the rest of the reported credit as headroom. Treat this ceiling as a scheduling and configuration constraint. Set project-scoped gross-spend alerts below it. Alerts can lag and do not enforce an alerts-only budget. Bound job duration, retries and allowed dates separately. Set an explicit final trigger date before credit expiry and disable or remove the schedule after the last window. Preserve local data before applying retention or teardown.
4. Add `record import` for verified manifests and segments. Check checksums and schema, preserve original receipt order and make repeat imports idempotent. Feed status shows **Cloud capture**, last synced segment, last receipt and whether data is live, delayed or sealed. An on-demand local sync can load a completed capture. If active segments are synced, show their actual age. The browser never reads Cloud Storage directly. Keep inference and analysis on the laptop for this phase.

**Local operation** Run `infra/cloud/recorder.ps1 -Action dry-run` to see the example pilot. **Start** creates the private storage, recorder, and scheduler. **Pause** prevents scheduled starts. **Stop** also asks the running job to finish and save its recording. **Arm** sets the next non-overlapping slate on the same job and leaves its schedule paused. **Resume** enables the configured schedule. **Status** shows upcoming and recent runs. Stop or pause the scheduler after the final slate. The job accepts only its approved window and allows one retry. Recorder checkpoints, the saved snapshot, and its final manifest remain in private storage. `uv run --locked satlab record import --bucket BUCKET --id RECORDING_ID` downloads and verifies a completed recording for **Games → Replay**. The importer reports the capture's latest receipt and the laptop's sync time separately. **Teardown** verifies the imported recording before removing the schedule, job, and image repository. The private bucket is retained for review.

**Postseason season** `infra/cloud/recorder.ps1 -Action season -ExistingProject -Approved -Project ID -ProviderConfig BASE -First YYYY-MM-DD -Last YYYY-MM-DD` records every FBS postseason game as its own capture. It reserves one plan per game in `season-plan.json`, from 15 minutes before kickoff to 4 hours 15 minutes after, and rejects a season over the $20 gross allowance. The `satlab-season` job runs every 15 minutes in game hours with two workers. A worker leases one open game, resumes its own game first on retry, and stops 20 minutes after the final whistle. At lease time it matches the game's Kalshi and Polymarket winner contracts with the reviewed team table in `domains/cfb/market_teams.json`, copied from sportswatch. A label must name exactly one team and a Kalshi team ID must agree with its label. Polymarket also needs a start within 30 minutes. The capture saves its settings and any unmatched venues in `markets.json`. Use `-Season` with **Pause**, **Resume**, **Stop** or **Status**. Import each game with `record import --id SLATE-GAMEID`.

Use synthetic mode to check deployment and import. Provider mode requires the private source configuration, including exact game and exchange contract identities. Kalshi trade collection begins at the capture window to preserve capacity for current data. If the journal approaches its storage limit, the recorder stops early and saves what it collected. The cloud capture state records the execution, finish time, stop reason if applicable, and observed source usage. The recorder accepts capture-only mappings for full-game contracts with different settlement rules, such as fair-price or 50/50 cancellation. The simulator excludes those markets from simulated execution and its price preview. Unavailable source timestamps and missing books stay missing.

**Verify** Use `tests/acceptance/test_live_m07.py`. Test locally with a fake object-store boundary and the real recorder/exporter/importer. Show one actual bounded capture and import before checking the milestone, using the approved postseason cutoff and spend allowance. Verify resource IDs, stop time and observed usage in the cloud capture state alongside the saved snapshot.

- `test_cloud_capture_resume` Interrupt after one committed segment and retry the same slate. Only missing data is published. An overlapping scheduler invocation cannot create a second writer or duplicate observations.
- `test_cloud_capture_limits` Reject a projected schedule exceeding the configured gross allowance or the expiry cutoff. Verify timeout, retry and date limits. After stop, no new capture begins. Offline tests can invoke no cloud provider.
- `test_cloud_capture_dashboard` Import a sealed remote fixture, verify exact hashes and timestamps, and open it in the local replay. Repeat import without duplicates. A corrupt segment fails with a visible reason. Feed status distinguishes last receipt from last sync.

After M07 the reviewer runs the full audit and the offline demo flow. Stop the queue here.
