# Saturday Labs implementation plan

Milestone count = 12

## Execution contract

- **Scope.** Deliver a reusable research platform with CPU, GPU, Colab and HPC execution that can replay data, compare models, reproduce predictions in another process, run a second domain unchanged, and evaluate a paper decision. The final proof is an offline CLI run. Include a portable Colab runner. Cloud deployment, external uploads, paid compute use, and order submission are outside the automated acceptance run.
- **Offline demo.** From the repository root run `uv run --locked satlab demo all --seed 42`. Set `SATLAB_HOME` to choose the output directory. The demo uses synthetic inputs and executes locally on CPU. For GPU, Colab and Slurm setup, see M09. For the separate regulation simulator, see M10.
- **State.** Only checked boxes denote verified capabilities. All commands and paths below are deliverables for the indicated step. Execute in order, one box per invocation. Every earlier box is a prerequisite. Stop after M12. Model ideas in [the research reference](../research/PROJECT_SPEC.md) do not extend this queue.
- **Entry point.** From the repository root run `python -B .agents/skills/next-milestone/scripts/milestone.py next`. Follow [the skill](../../.agents/skills/next-milestone/SKILL.md). This prints just the contract and active step. Use `check` for progress, `audit` for a fresh run, and `finish M01` with the current ID to verify and advance. No additional state file.
- **Build rule.** Each step owns one public behavior. Implement required modules when first used. Keep earlier CLI examples working. Update the existing contract and executable examples together if reality changes. User instructions take precedence. Never turn a failed check into a weaker requirement.
- **Evidence.** For M01 create `tests/acceptance/test_m01.py`, for M02 use `test_m02.py`, and so on. Each named test below is a real top-level test with the exact name. Use pytest's normal import mode, one unique test filename per suite, a fresh temporary workspace, and no network. Test the happy path and adversarial variants. A broken implementation must produce a wrong value, invalid state, or actionable error that the test detects. Verify an intentional fault in isolation. Do not commit it.
- **Success criterion.** A losing model or a rejected paper decision can pass. Silent data loss, information from the future, a false completion claim, and irreproducible metrics cannot. Record exclusions with counts and reason codes. Separate reconstructed data, observed data, and synthetic examples in all results.

## Shared interfaces

| Owner | Boundary |
|---|---|
| `src/satlab/core/` | IDs, contracts, data snapshots, temporal joins, features, splits, predictions, scoring, experiment runner, artifacts. Never import `domains`, `markets`, or the CLI. No game IDs, seasons, teams, price logic or provider field names in this package. |
| `src/satlab/models/` | Generic estimators and serialization. Depend only on core types and model libraries. Implement each estimator once per task family. |
| `src/satlab/domains/cfb/` | Football source mappings, IDs, horizons, labels, ratings, score simulation. `src/satlab/domains/demand/` proves portability. A domain exports builders via explicit registration. |
| `src/satlab/markets/` | Contract semantics, odds normalization, paper fills and accounting. Accept normalized data and predictions. No calls from the training loop. |
| `src/satlab/cli.py` and `catalog.py` | Parse commands and assemble registered components. Resolve trusted names only. No dynamic import paths or executable config. |
| `configs/`, `fixtures/`, `tests/` | Versioned inputs, small invented examples, unit and acceptance tests. Store raw downloads, caches, fitted weights, and reports only under `SATLAB_HOME` (default `.local/`). |

- **Rows.** Use UTF-8 string keys. A decision has `row_id, group_id, subject_id, decision_at, horizon, task`. Group identifies the indivisible evaluation unit. Labels live separately as `row_id, target, label_available_at` with revisions. A prediction has `row_id, model_id, fold_id, prediction, status` plus run lineage. Numeric predictions are finite float64. Binary predictions are probabilities of class 1. Distribution predictions use a separate samples table.
- **Time.** Require timezone-aware inputs, convert to UTC microseconds, retain original offsets in raw records. A fact may be effective in the future, e.g. tomorrow's forecast. Its availability controls visibility. Predictions at `t` see features available by `t`. Training labels must be available strictly before the fold cutoff. Never backdate a correction.
- **CLI.** Prefix examples with `uv run --locked satlab`. Emit one JSON object to stdout, diagnostics to stderr. Exit 0 on success, 2 for invalid input, 3 for insufficient data, 4 for integrity or storage errors. Include a stable error code and offending key. No secrets in outputs. Do not write a success manifest after failure.
- **Reproducibility.** Use seed 42, stable ID sorting, and single-threaded CPU baselines. Use the same experiment definitions on CPU and GPU. Record device and precision. Verify GPU claims separately on hardware. Hash canonical UTF-8 JSON with SHA-256, sorted keys, compact separators, UTC ISO timestamps and no NaN. Compare semantic results after sorting, not Parquet bytes across library versions. Exclude run times and machine paths from content identities.
- **Quality gate.** Run locked Ruff format and lint checks on `src`, `tests`, and any `scripts` and `fixtures` folders, then the full locked pytest suite. The helper rejects missing required tests, failures, skips and concurrent source changes. From M09 it also runs the accelerator integration in `.venv-gpu`. Dependency installation may require network access. Tests use local data. Do not use checks that only inspect filenames, source strings, object types, HTTP status, mocked calls or row counts.

## Historical football evaluation

Research design for the [hypothesis catalog](../research/PROJECT_SPEC.md#3-model-and-hypothesis-catalog). The completed build below uses synthetic fixtures. M05 supports separated evaluation windows but includes eligible earlier games by default. Historical runs must also filter training membership explicitly.

**Use noncontiguous seasons for training and evaluation.** For each evaluation season, refit from scratch on the earlier members of the training pool. Freeze parameters before the first decision. Use the source football season for membership, including postseason games played in January of the next calendar year.

| Role | Football seasons | Use |
|---|---|---|
| Training and internal validation | 2004–06, 2008–09, 2011–12, 2014–15, 2017–18, 2021, 2023–24 | Tune only on earlier training seasons using chronological splits. |
| Historical evaluation | 2007, 2010, 2013, 2016, 2019, 2022, 2025 | Score each season separately. Keep these seasons out of fitting and tuning in every fold. |
| Pandemic stress test | 2020 | Evaluate separately using the same cutoff rule. Exclude from training and the primary mean. |
| Pipeline validation | 2026 | Check coverage and replay timing while the season is incomplete. |
| Prospective evaluation | 2027 | Freeze the protocol before kickoff and record predictions before outcomes arrive. |

- **Example.** The 2016 fold trains on 2004–06, 2008–09, 2011–12 and 2014–15. The 2025 fold adds 2017–18, 2021 and 2023–24. Never fit on later games to score an earlier era. Historical scores are exploratory given the [prior analysis](../research/PROJECT_SPEC.md#appendix-a-exploratory-postseason-quarterback-study).
- **What can update.** Apply the training mask to estimators, preprocessing, calibration, ensemble weights and fitted priors. Keep the full chronological event log for features. A frozen update rule may use earlier results known at decision time, including earlier weeks of the evaluation season, for Elo, form and player usage. Save the input cutoff separately from the fitting cutoff.
- **Era comparisons.** Report paired improvement (baseline loss minus model loss) by season and the equal-weight mean across covered evaluation seasons. Break out the [2023 first-down clock change](https://www.ncaa.org/news/media-center-football-timing-rules-approved-for-divisions-i-ii/) for pace and [2014 and 2024 playoff changes](https://collegefootballplayoff.com/sports/2026/8/10/cfp-history) for postseason studies. Compare the full eligible training pool with the last three eligible training seasons on identical games. Flag single-season evidence.
- **Coverage.** Predeclare the fields and timestamp quality each hypothesis requires. Report missing seasons and game counts by reason. Preserve unquoted games in football metrics. Do not replace missing years after seeing performance or use reconstructed times as proof of live availability.
- **Verification.** Persist training and evaluation game IDs and seasons for every fold. Assert exact season membership, disjoint game IDs across roles, and training labels available strictly before the cutoff. Check that January bowls stay with their season. Changing a held-out result must leave fitted parameters and all earlier forecasts unchanged. Verify that a later forecast can reflect that result once it becomes visible.

### Local research data

Run from the repository root with the existing private archive. A fresh clone includes the fitted research models and aggregate scores in [the zoo](../../zoo/). Keep downloaded data, provider manifests, generated tables and custom runs under ignored `.local/`. Use `--base PATH` for a separate workspace with the same `data/` layout.

1. After acquisition or a code change, run `uv run --locked python -m satlab.domains.cfb.research build`. Inspect changed source manifests before rebuilding. It checks recorded hashes, publisher digests where present, file formats and table constraints. Each successful build publishes a version under `.local/verified/` and updates `CURRENT` last. A failed build leaves the previous version intact.
2. Before an experiment, run `uv run --locked python -m satlab.domains.cfb.research verify` or call `from satlab.domains.cfb.research import verified_tables` and `tables = verified_tables()`. Use the returned directory and record `tables.parent.name` with the experiment. Verification rechecks input bytes, table hashes and schemas, manifest ID and build code. Investigate drift before rebuilding. The version's `manifest.json` contains counts, checksums and exclusions.
3. Read only the required Parquet columns. Treat the archive as reconstructed. Hash equality establishes file identity. Each study still needs join, availability and coverage checks at its own prediction horizon.

| Directory | Keys and safe use |
|---|---|
| `football/` | Join `games`, `labels` and `coverage` on `season, game_id`. Games require two FBS teams and a final. Conflicting NCAA finals go to `quarantine`. Filter `ncaa_confirmed` to require agreement. Coverage and labels are retrospective. Play and drive keys extend the game key with `game_play_number` and `drive_id` respectively. Missing events do not remove a valid game. |
| `football/folds.parquet` | Select one `evaluation_season`, then `role` (`train`, `evaluation`, `stress`). Use `recent_training_pool` for the shorter fit. Membership alone cannot certify label availability. Exclude unconfirmed timing from live claims. |
| `box/` | `team_box` adds `team_id`. Offensive `player_box` adds `athlete_id, category` to the team key. Check for partial boxes and inspect `quarantine`. Use earlier games only for pregame features. |
| `markets/` | Join Polymarket winner marks to references by `token_id`. Preserve resolution and side. Verify a separate game mapping before comparing forecasts. Marks lack executable depth and receipt times. ESPN home spreads exclude defaults, missing values and inconsistent signs. They have no quote time. |
| `weather/` | ASOS observations and GFS MOS forecasts use different station IDs. Check venue, distance, historical station coverage and publication delay before joining. Observations describe realized conditions. Forecast runtime alone cannot prove availability. |

Source files outside these exports, including recruiting, transfers, rankings and depth charts, remain research inputs. Inventory checks do not certify their identities, dates or fitness for a model. Review [SportsDataverse attribution and upstream conditions](https://github.com/sportsdataverse/sportsdataverse-data/blob/main/DATA-USE.md) and each source's terms before redistribution.

#### Optional news features

- Put each source batch under `.local/news/data/<batch>/` with `pregame_headlines.parquet` and `manifest.json` containing `sha256` and `rows`. See [the football adapter](../../src/satlab/domains/cfb/news.py) for required fields. Preserve the publisher, canonical URL, retrieval time, match evidence and original timestamp with timezone. Match the exact participants and kickoff to one game within 30 days. Exclude ambiguous, undated and postgame content at acquisition. The validator rejects conflicting records. Treat the retrieved headline as reconstructed even with an original publication time.
- Run `uv run --locked python -m satlab.domains.cfb.news build`, then use the same command with `verify` or `replay --minutes 90`. Replay includes all games in sampled seasons, saves the feature partition and reports visible coverage. The news version pins its football input. A new football version requires a new news build.
- For an existing CFB experiment, use `attach --home PATH --snapshot ID` on the news command. Supply the returned child snapshot to the experiment. Use `features: [form, elo, news]` and compare against `[form, elo]` on the same child, games, model and splits. The adapter requires matching schedule keys, provider team IDs and kickoff times. Keep news out of default models until it improves held-out results. Compare coverage-only columns against coverage plus tone to detect publisher selection effects.
- The [shared feature](../../src/satlab/core/news.py) uses only visible stories published in the seven days before each decision. It deduplicates normalized headlines per subject and group. The football adapter excludes game-day guides. For each side, count visible previews, average English VADER compound tone, and measure hours since the latest publication. Zero articles yields missing tone and age. A neutral headline scores zero. A disclosed edit delays availability until the edit time. Unknown receipt and headline history prevent live claims. Team communications can reflect promotional language. Never call a network model inside replay or fitting.

### Batch 1 and local dashboard

- **Check the published models** with `uv run --locked python -m satlab.domains.cfb.batch verify --output .`. This verifies the catalog, archive and individual fitted states without football data. The 24 variants across eight seasons and two training pools produce 384 runs. Identical states share an archive entry. These research versions have no production alias.
- **Rebuild with the local archive** using `uv run --locked python -m satlab.domains.cfb.batch run`. The default destination is `.local/batch1`. Training refuses to overwrite existing output. To test a longer publication delay, append `--output .local/batch24 --delay-hours 24`. The runner checks every saved model against its held-out predictions before publishing. Repeat that check with `uv run --locked python -m satlab.domains.cfb.batch replay`. Pass the same `--output` for an alternate batch.
- **Open the dashboard** with `uv run --locked python -m satlab.lab` and visit [127.0.0.1:8765](http://127.0.0.1:8765/). The loopback server requires the matching private archive and local batch. It checks the input hashes at startup. Use `--output` to select another batch. Choose a task, metric, pool and season under **Models**. **Features** shows input distributions and missingness by team and season.
- **Games** opens a matchup picker. Search by school or filter by season, home team, away team, play coverage and neutral site. **All games** opens the paginated schedule. **Inspect games** from a model or completed job limits the choices to evaluated games. Select a matchup to load the field and play feed. Use **Change game** to browse without leaving the replay. Home attacks right. The field shows recorded spots. Play descriptions, EPA and final scores are retrospective.
- **Change model** in **Win chances** compares pregame forecasts for the selected matchup. Compare models within the same training history and evaluation season. Margin error measures the average miss in points. Use the Brier score under **Models** to compare win probabilities. Lower values are better for both metrics.
- **Win chances** converts the pregame margin and fitted residual scale to a fixed win probability. Changing models preserves the selected play. A separate logistic model estimates the home win probability before eligible regulation snaps using the score, clock, possession, field position, down, distance, venue and pregame Elo. Drive probabilities refer to the outcome of the selected drive. A missing estimate is never treated as 50%.
- **Fit the in-game models** after the batch with `uv run --locked python -m satlab.domains.cfb.in_game`. This builds one model per evaluation or stress season in `.local/batch1/zoo/in_game/` from earlier eligible seasons. The reported log loss and Brier score weight games equally. No estimate is shown for overtime, kickoffs or incomplete states. These retrospective estimates do not use the current play's outcome. Verify the eight published versions separately with `zoo.verify(Path("zoo/in_game"))`. For inference, `in_game.predict_game` takes the local batch path, season, game ID, home team ID and verified game plays. It returns home win probabilities keyed by play number.
- **Train & evaluate** queues a background fit with the selected feature set, estimator, parameters, seed, holdout and history. The worker scores the registered control on identical rows and reports the change in primary loss after shuffling each input. Repeated tuning on a holdout makes that season exploratory. Keep the server running until jobs finish. Interrupted jobs show as failed on restart.
- **Save to zoo** copies a completed job into `.local/batch1/zoo/custom/<job_id>/` with its fitted states, settings, diagnostics and held-out predictions. **Saved models** reopens it in the matching season and pool. Single-season fits stay out of historical means. **Save CSV to zoo** writes the leaderboard under `.local/batch1/zoo/exports/`. Only reviewed `catalog.js` and `models.zip` belong in the repository's `zoo/`.

Load a published model in Python with a Polars frame containing the named numeric inputs. For a passer model, include all candidates for each `game_id, team_id` group, including candidate 0.

```python
from pathlib import Path
from satlab.core import zoo
from satlab.models import portable

state = zoo.load(Path("zoo"), "margin/t02/2025/full")
features = state["columns"]
predictions = portable.predict(state, frame)
```

**Evaluation details.** The pregame cutoff is 90 minutes before scheduled kickoff. Prior game results become visible 12 hours after kickoff by assumption. For margin and regulation totals, the latest eligible training season supplies forward residuals for uncertainty estimates. The margin ensemble fits normalized nonnegative weights on that same inner split and refits the five component models on all eligible training rows. Gains use 2,000 paired resamples of weeks and equal weight per game within season. The historical mean weights each primary season equally and excludes 2020.

| Task | What the score measures |
|---|---|
| Margin (T01, T02) | Absolute error in home points minus away points against an Elo baseline. |
| Pace (D01) | Regulation total points CRPS versus fixed pace. The models combine predicted possessions with historical scoring rates. |
| Drives (D02) | Eight-class log loss conditioned on observed regulation drive starts. These inputs become known during the game. |
| Passer (R01) | Log loss for the first-half pass-attempt leader. Candidates come from the previous eight team games within 400 days plus an unseen option. This target cannot establish lineup or injury knowledge. |

Historical scores measure predictive performance. Profitability requires separate evidence on executable prices, timing, fees and fills. Football inputs include ESPN data from [SportsDataverse](https://github.com/sportsdataverse/sportsdataverse-data) (sportsdataverse.org, CC BY 4.0) and NCAA score checks. The pipeline filters, joins and transforms the source records into features, fitted models and aggregate statistics.

## Phase 1 — Establish trustworthy inputs

- [x] M01 Run a real baseline from the command line

**Goal** From an empty workspace, load a small regression dataset, learn a prediction on earlier rows, and score later rows. No football code required.

**Spec** Sections 1 and 9 of the [research reference](../research/PROJECT_SPEC.md). Use Python 3.12 and uv. The installed system Python may differ.

**Build**

1. Create `pyproject.toml` with hatchling, package `src/satlab`, script `satlab = "satlab.cli:main"`, `requires-python = ">=3.12,<3.13"`, and dev dependencies pytest and Ruff. Set pytest testpaths to `tests`. Use argparse, pathlib and json from the standard library. Add Polars for tabular IO. Generate `.python-version` with `uv python pin 3.12`, then `uv lock` and `uv sync --locked`. Track `uv.lock`. Ignore `.venv/`, `.local/`, `.env`, build outputs, bytecode and tool caches. Keep the skill tracked.
2. In `core/contracts.py` implement key, UTC, uniqueness and finite-number validation. In `models/baselines.py` implement a fitted constant mean regressor. In `core/metrics.py` implement `mae(actual, predicted)` with equal non-empty lengths. The baseline CLI passes only training targets to fit. Keep IO out of both functions.
3. Create `fixtures/baseline.csv` with columns `row_id,decision_at,label_available_at,target`. Use IDs a,b,c,d on consecutive days January 1–4, 2025 at 12:00Z with labels at 13:00Z on the same day. Targets 2, 6, 9, 3. Command `baseline fixtures/baseline.csv --cutoff 2025-01-03T00:00:00Z`. Train on rows with both decision and label before cutoff. Score decisions at or after it. Return `{"train_ids":["a","b"],"evaluation_ids":["c","d"],"mean":4,"predictions":{"c":4,"d":4},"mae":3,"exclusions":{}}`. Count unavailable training labels under `late_label`. Error envelope `{"error":code,"key":key}` uses `duplicate_id`, `invalid_time`, `invalid_number`, `empty_training` or `empty_evaluation` and the ID, ID.field or cutoff as applicable.
4. Use subprocess tests with `sys.executable -m satlab.cli` as well as the installed command. Exercise paths containing spaces. Do not generate a guessed answer from the example filename.

**Verify**

- `test_baseline_future_labels` expects mean 4, c=4, d=4 and MAE 3. Change c to 19. Predictions must be identical and MAE must become 8. Mixing both sets during fitting must fail.
- `test_baseline_late_label` sets b's label time exactly at cutoff. Fit only a, predict 2, exclude b from evaluation, and get MAE 4. Reverse the input order and compare keyed results.
- `test_baseline_invalid_input` runs independent duplicate-ID, naive timestamp, nonfinite target and empty-training examples. Confirm specific errors and exit codes 2, 2, 2 and 3 with no fabricated score.

- [x] M02 Persist immutable data and replay corrections

**Goal** A data revision can change the next decision without altering an earlier replay.

**Spec** Section 5. One local writer. Use Polars and standard file APIs. Add DuckDB only if a measured join warrants it.

**Build**

1. Implement `core/store.py`. Normalize facts as `source, key, revision, event_at, published_at?, received_at, ready_at, payload, provenance`. Revision is a nonnegative source order within a key. Record observed receipt and processing separately, require `ready_at >= received_at`. Use `max(ready_at, published_at)` for visibility, ignoring null publication. Quarantine inconsistent or ambiguous revisions. Reconstructed inputs use an explicit assumed availability and separate provenance. No silent fallback.
2. Validate `(source,key,revision)` uniqueness. Exact repeat is a no-op, differing content for the same identity is an integrity conflict. Canonicalize payload, sort, hash logical rows plus schema and parser versions. Write Parquet into a temporary sibling folder, validate on read, and publish a manifest last with row count, content ID, byte checksum, provenance and parent IDs. Readers accept only complete, checksum-valid manifests. Reject path traversal and unsupported schema versions.
3. In `core/replay.py` implement `as_of(snapshot, requests)` for `row_id, source, key, decision_at`. Filter visible revisions per request first, then choose the highest visible source revision. Retain unmatched rows and a reason. An explicit tombstone yields missing, never a revived old value. Preserve the selected fact ID and known time. Use a slow per-request reference in tests against the vectorized implementation.
4. Provide `snapshot import fixtures/revisions.jsonl` and `snapshot replay --id ID --at 2025-01-01T10:05:00Z`. The fixture has key x, revision 1 value 7 ready at 10:00Z, revision 2 value 11 published at 10:01Z but ready at 10:06Z. Use a different source with the same key as a distractor. Replace ID with returned snapshot ID.

**Verify**

- `test_revision_visibility` queries before 10:00, exactly 10:00, 10:05, 10:06 and after a new tombstone. Expect missing, 7, 7, 11, missing for x. A join on publication alone fails.
- `test_snapshot_integrity` imports the same facts reversed and with exact duplicates. Assert identical logical ID and values. Change one byte in a copied data file and require a checksum failure before replay. Also reject a conflicting revision.
- `test_replay_matches_reference` compares shuffled multi-key requests with a simple independent Python loop over at least 100 seeded generated histories. Include delayed lower revisions, unknown keys and identical timestamps from distinct sources.

- [x] M03 Adapt football data without polluting the core

**Goal** Import an explicitly supplied play file and schedule, map teams, build pregame decisions, and keep labels and exclusions separate.

**Spec** Sections 4–5, 8 and Appendix A. Support a local SportsDataverse-style Parquet input and normalized schedule CSV. Files in the reference are candidates. Test with invented data. Never download during tests.

**Build**

1. Add `domains/cfb/source.py`, `identity.py` and `decisions.py`. Map `game_id, game_play_number, homeTeamId, awayTeamId, homeFinalScore, awayFinalScore, period, wallclock`. Retain raw source IDs and parser version. Validate one consistent final score pair per completed game. Do not sum final scores by play. Deduplicate identical play identities, quarantine disagreements, and account for missing fields and missing games.
2. Use a schedule with `game_id, revision, ready_at, kickoff_at, home_id, away_id, home_division, away_division, neutral, status`, and separate outcome availability. Canonical alias table keyed by provider, raw ID and effective interval. Use exact IDs, flag overlaps. Primary cohort is two FBS teams, with mixed or unknown divisions reported separately. A neutral field disables the home bonus. Quarantine reversed participants unless explicitly mapped.
3. Generate `pregame_margin` rows with group = game, subject = home, target = home final minus away final. Derive `row_id` from domain, game, subject, task, horizon, scheduled revision and decision time. At each revision emit only checkpoints falling in its validity interval [ready, next ready). Preserve already issued forecasts through postponements. Never create retroactive decisions. Use horizons 4320, 1440, 90, 30, 5 minutes. Label unresolved and canceled games explicitly. For historical final-only data require `--reconstructed` plus a documented delay assumption. Exclude such records from observed performance.
4. Add `cfb import --plays PATH --schedule PATH --outcomes PATH --aliases PATH` and `cfb decisions --id ID --minutes 90`. Return snapshot IDs and counts by reason. Include a deterministic `fixtures/cfb/` generator, with a small hand-worked case and an expandable season fixture. Use no market columns in model features. Verify source permissions before adapting a real sample. An absent provider key cannot prevent local development.

**Verify**

- `test_margin_and_cohort` uses 4 plays with a 31–17 final, one duplicate, a mixed-division matchup and a conflicting final elsewhere. Expect one eligible label +14 and exact exclusion reasons. Swap home, away and scores consistently and require −14.
- `test_postponed_decisions` moves a 20:00 game to 22:00 at 18:45 UTC. Retain the 18:30 checkpoint and emit 20:30 for the new revision. Moving the revision to 18:00 must remove the old checkpoint. No duplicate group across train and evaluation later.
- `test_missing_identity_and_result` introduces overlapping aliases, an unfinished game, and a record without receipt time. Confirm alias quarantine, a forecastable row with no final target, and explicit separation of reconstructed data from observed data.

## Phase 2 — Build the research loop

- [x] M04 Calculate reusable features as of each decision

**Goal** Use the same feature functions for historical training and single-row inference. Reject unavailable inputs and preserve why a value is missing.

**Spec** Sections 3 (T01, T04) and 5. Reuse M02 visibility and M03 keys. Keep features independent of target assembly.

**Build**

1. In `core/features.py` define a frozen `FeatureSpec(name, version, inputs, outputs, compute)`. Resolve a dependency graph by depth-first traversal with cycle detection and stable ordering. Each function gets decision keys, declared visible fact views and upstream features only. Require explicit output names and dtypes. Reject extra columns, duplicate or lost keys, future input timestamps, and output collisions. Never pass the label table into a feature callback.
2. Implement `build_features(decisions, snapshot, names)` returning one keyed row per request, feature values, missing flags, and maximum availability of each input group. Restrict the model matrix to declared numeric outputs. Use the same entry point for one decision and a batch. A missing feature retains its row. Model-specific imputation happens after splitting.
3. In `domains/cfb/features.py` emit signed margins from each team's perspective for completed prior games. Sort by event time then stable game ID, choose latest visible revision per game, exclude the current game, and use the last five. Define `form_diff` = home mean margin minus away mean, `prior_count_home`, `prior_count_away` and `home_edge` = 0 neutral or 1 home. Cold starts have null means and count zero. Team form is a baseline, not an opponent-adjusted rating.
4. Compute chronological Elo with initial 1500, home adjustment 55 unless neutral, K=20, `p=1/(1+10^(-(home+adjustment-away)/400))`. Update both ratings from pregame values by ±20 times (home result minus p), ties 0.5. Respect known results only. Recompute visible history after corrections in the reference path. Expose adjusted rating delta and probability. These constants are versioned starting assumptions.
5. Cache immutable partitions by source snapshot, decision IDs including times, feature versions, implementation hash, sorted parameters and schema version. Reuse M02 checksums. No cache hit across changed inputs. Command `features --id ID --task pregame_margin --groups form,elo` returns materialized feature ID and coverage by feature.

**Verify**

- `test_form_as_of` uses visible home margins +7 and −3 and away +6. Expect −4. Add a future +50 result and alter the current final. Earlier form stays −4. Delay the −3 result and expect +1. Check nulls for an unseen opponent.
- `test_elo_replay` gives equal teams one neutral home win, expecting 1510 and 1490. A later correction reversing that winner swaps those values only after it is ready. Equal-time decisions cannot observe each other's unresolved outcomes.
- `test_feature_batch_parity` compares keyed single and batch outputs on shuffled requests, including nulls and lineage. Change feature version or source revision and require a cache miss. Reject a cyclic pair and a feature returning a future fact.

- [x] M05 Create leakage-resistant folds and trustworthy scores

**Goal** Produce fold membership and independently checkable scores for regression, binary outcomes and sampled distributions.

**Spec** Sections 5–6. All comparisons use the same eligible keys, horizon and outcome version.

**Build**

1. In `core/splits.py` accept a decision frame, versioned labels, ordered non-overlapping UTC intervals `[start,end)` and `score_as_of`. A group trains only if all of its selected decisions precede start and training labels are available strictly before start. Use only revisions visible then. A test group must fit entirely in the interval. Exclude groups straddling boundaries with reason `cross_boundary`. Score later using labels available by score_as_of. Retain unresolved predictions. Reject empty usable folds and an overlapping schedule.
2. In `core/metrics.py` align by row ID before arithmetic. Reject duplicates, out-of-range probabilities, target mismatches and missing predicted IDs without explicit abstentions. Compute MAE, Brier, natural-log loss (clip for logarithms only to [1e-12, 1−1e-12]), and empirical CRPS = mean absolute error of draws relative to truth minus half the mean absolute difference of all ordered draw pairs including self. Use a sorted O(n log n) calculation for CRPS and a brute-force test oracle.
3. Average losses within each group first, then across groups. Report own coverage and paired coverage, reasons for exclusions and paired baseline loss minus challenger loss. Positive improvement favors the challenger. Compare like tasks only. Bootstrap paired group differences with replacement, seed 42, 2,000 replicates, 2.5th and 97.5th percentiles. Mark fewer than two groups insufficient for intervals. Use block resampling by week for highly dependent studies.
4. Return train, evaluation and exclusion tables with fold, row and group IDs, label revision and cutoff. Save explicit fold assignments for all candidate models. Add `split --id ID --windows configs/windows.json` using a committed three-window example synchronized with the season fixture.

**Verify**

- `test_group_embargo` places two horizons of one group across a boundary, a finalized earlier group, and another result ready exactly at start. Only the earlier finalized group trains. Move the result one microsecond earlier to include it. Future corrections cannot change training labels.
- `test_scoring_oracles` scores y=[1,0], p=[0.8,0.25] for Brier 0.05125 and log loss −log(0.6)/2. CRPS at y=1 for [0,2] is 0.5. Compare seeded examples to the quadratic oracle. Reject p=1.1 rather than clipping it into validity.
- `test_paired_group_weight` gives 100 repeated observations with absolute error 0 in group A and one with error 10 in B. Expect 5. Remove one candidate prediction via explicit abstention, check changed paired coverage and equal matched keys. Identical candidates have zero paired interval.

- [x] M06 Run an experiment from one versioned config

**Goal** One command must fit competing models on the same folds and write enough information to reproduce the result without a notebook.

**Spec** Sections 2, 4 and 6. T01 starts with Elo versus learned margin estimates. Keep the Bayesian variant in the research reference until separately selected.

**Build**

1. Add scikit-learn, NumPy, PyYAML and Pydantic via uv. In `core/config.py` validate YAML with safe loading, duplicate-key rejection, strict fields and forbidden unknowns. In `catalog.py` bind trusted task, feature, metric and estimator names. Reject unknown keys, incompatible metrics, unsupported parameters and repeated model IDs before opening output paths. Never evaluate strings as Python.
2. Use this executable `configs/cfb_margin.yaml` example. M03's generator must produce at least two earlier rounds and games in both evaluation windows with visible prior final scores. Store all resolved defaults including decision policy and data provenance. Runtime `--snapshot` selects an immutable ID. UTC windows are data, not hardcoded season logic.

```yaml
version: 1
experiment: T01
variant: "001"
domain: cfb
task: pregame_margin
minutes_before: 90
features: [form, elo]
models:
  - {id: mean, estimator: mean}
  - {id: elo_line, estimator: ridge, columns: [elo_delta], alpha: 1.0}
  - {id: combined, estimator: ridge, alpha: 1.0}
  - {id: catboost, estimator: catboost}
metric: mae
baseline: elo_line
windows:
  - ["2025-09-15T00:00:00Z", "2025-09-22T00:00:00Z"]
  - ["2025-09-22T00:00:00Z", "2025-09-29T00:00:00Z"]
score_as_of: "2025-10-15T00:00:00Z"
seed: 42
```

3. Define `fit(X, y, *, seed) -> fitted` and `fitted.predict(X)` in `core/model.py`. X contains ordered, whitelisted features. Keep identity columns outside X. Attach predictions to the exact input keys, reject wrong lengths and invalid values. Implement mean, Ridge and logistic regression. Use a fitted median imputer with missing indicators, standardized numeric columns, and explicit all-null handling. Fit these only on each training partition. A one-class training set must abstain with reason or use a registered smoothed prior. Define `pregame_win` as home final greater than away, exclude ties, and predict class 1 explicitly.
4. In `core/runner.py` call the domain builder, feature pipeline, splitter, estimator factory and scorer in that order. Instantiate fresh estimators per fold. Save `config.json`, `folds.parquet`, `predictions.parquet`, `scores.json`, `exclusions.parquet` and a manifest referencing training IDs, model versions, source and lock digests, seed, feature schema and artifact checksums. Finish atomically. Keep failed attempts distinguishable from complete runs. Store output under `SATLAB_HOME/runs/<run_id>/`.
5. `run configs/cfb_margin.yaml --snapshot ID` returns run ID, primary score by model, paired differences and counts. Add `configs/cfb_win.yaml` with smoothed prevalence baseline `(wins+1)/(n+2)` and logistic contender, log loss, and Brier diagnostic. A smoke run must actually fit both learned estimators.

**Verify**

- `test_fit_is_fold_local` injects extreme values and missingness only after the first cutoff. Compare first-fold fitted statistics and coefficients against a fit on the training slice alone. Changing all test targets leaves first-fold predictions unchanged but alters scores.
- `test_cli_reproduces_predictions` runs each YAML from a subprocess twice in clean homes using the same invented history. Keyed predictions agree within 1e-10 and manually recomputed losses match output. A signal-bearing fixture must yield different mean and learned predictions.
- `test_config_fails_before_fit` gives a misspelled feature, duplicate YAML key, bad alpha, future label column, and binary metric on regression. Assert individual diagnostic codes and no complete result. A valid config with a single changed parameter must change its experiment identity.

## Phase 3 — Prove reuse and portable training

- [x] M07 Compare feature groups, tune models, and track failures

**Goal** A researcher can answer which inputs helped on which games and reproduce the comparison. Adding a feature group to an experiment changes configuration only if its builder already exists.

**Spec** Sections 3 (T01, M08) and 6. Treat exploratory comparisons as exploratory. No minimum winning score is required.

**Build**

1. Add `core/studies.py` and `core/tracking.py`. A `study` config references a base experiment, one challenger, a list of removable groups, and a finite parameter grid. Provide `configs/form_study.yaml` using combined Ridge, `alpha=[0.1,1,10]`, removing form or Elo separately. Add one CPU CatBoost challenger for nonlinear tabular prediction with 50 iterations, depth 4, learning rate 0.05, one thread and no side files. Bound trials per fold in config. No network or automatic remote reporting.
2. Materialize identical outer fold IDs for all runs. Within each training partition reserve its last eligible chronological block for tuning. Inner training labels must be available before the inner cutoff. Use deterministic candidate order, lowest inner loss, then simplest candidate for ties. Report insufficient inner history and use the predeclared default without searching. Refuse trial grids exceeding budget. Never choose using the outer test.
3. Refit the selected pipeline on outer training rows, freeze its parameters and retrain once per feature group removed. Score on matched IDs. Hold the baseline prediction table fixed across ablations. Loss delta = ablated minus full. Keep full prediction, ablated prediction, group ID, both losses, and paired interval. Include one within-week shuffled feature placebo on an invented dataset. Preserve all attempted trials, including failed and negative results.
4. Use a local SQLite index with one transaction per attempt and status `running, succeeded, failed`. Store experiment hash separately from attempt ID. Keep authoritative artifacts in M06 manifests. Implement `Tracker` as a thin event sink so an MLflow adapter can be added later without changing training. Avoid two independent registries. Provide `study configs/form_study.yaml --snapshot ID` and `compare RUN_A RUN_B`. Reject comparison if target definition, horizon, evaluation label snapshot or grouping differs.

**Verify**

- `test_ablation_finds_signal` generates independent balanced blocks where y=3x, with x and a distractor spanning all four ±1 combinations equally. Removing x must increase held-out MAE by over 2 with Ridge alpha 0.1 and 40+ training rows. Removing the orthogonal distractor changes MAE by less than 1e-8. Compare per-row errors, not importance scores.
- `test_inner_search_isolation` perturbs only outer evaluation targets. Chosen parameters and inner losses stay fixed. Outer losses move. Include a late inner label, a deterministic tie, and the default path for insufficient history.
- `test_trial_recovery` interrupts one real fit with malformed data. Reopen the index from a second process. Verify failed attempt attribution, recovery on corrected input, persistence of earlier completed scores, and refusal to pair different label sets.

- [x] M08 Run the same platform on retail demand

**Goal** Train a forecasting model with no football inputs or football imports. This is the acceptance test for platform reuse.

**Spec** Sections 1, 4 and 9. The second domain is a small portability test only. It has no product roadmap.

**Build**

1. Add `domains/demand/`, one catalog registration, `configs/demand.yaml` and a deterministic generator. Represent an observation as store, product, UTC sales day, units sold and receipt time. Predict next-day units at midnight UTC. Group all rows for the same target day to keep products together. Use subject = store/product and horizon = one day. Have at least two stores, two products and 42 days, with repeated weekly patterns. No actual retail data required.
2. Use the M02 ledger and M04 feature interface. Add same-weekday lag of seven days, trailing mean of the last seven known daily totals, day of week and count of visible days. Exclude the target day. Missing days are unknown. Preserve true zero sales. Corrections become known on receipt. Reuse MAE, mean and Ridge, M05 folds, M06 CLI, M07 comparisons and the same manifest format.
3. Keep domain selection in the composition root. If shared code assumes a season, game, score, fixed horizon, or binary outcome, replace the assumption with the smallest domain-neutral contract and rerun all football checks. Register builders lazily so demand can run without importing CFB. No copied training, cache, split or metric implementation.
4. Provide `demo demand --seed 42` returning snapshot and run IDs. Execute `run configs/demand.yaml --snapshot ID` using the returned ID without regeneration. The demo is a thin wrapper around the ordinary commands.

**Verify**

- `test_demand_lag_by_entity` uses distinct products with the same dates. One has lag 0 and the other 12. Delay receipt of 12 past the cutoff and expect null only on that key. Change current-day sales and require unchanged inputs.
- `test_domain_independence` runs demand in a clean interpreter with a Python import hook rejecting CFB imports. Recompute MAE by day from emitted predictions and raw labels and confirm real nonconstant predictions. Then run CFB under the reverse restriction.
- `test_domain_cache_separation` reuses an identical raw ID, timestamp and feature name in two domains with different calculations. Execute in both orders against one cache. Assert exact independent outputs and no reuse of another domain's fitted artifacts.

- [x] M09 Train on CPU, GPU, Colab or HPC from one experiment definition

**Goal** Run a small neural regressor on an available device, export a portable bundle, resume training, and compare predictions on CPU. The same command and schema must work without an accelerator.

**Spec** Sections 4 and 9. At planning time the laptop reported an NVIDIA RTX 3070 Laptop GPU with 8 GiB. Detect runtime capability. Do not infer CUDA support from the device name. Colab with education credits is optional.

**Build**

1. Use the optional `gpu` extra for PyTorch. Check the [PyTorch wheel matrix](https://pytorch.org/get-started/previous-versions/) against the Python, OS and driver before changing the lock. Keep heavy imports lazy. In a dedicated PowerShell session set `$env:UV_PROJECT_ENVIRONMENT = '.venv-gpu'`, then run `uv sync --locked --extra gpu` and `uv run --locked --extra gpu python scripts/check_accelerator.py --device auto`. Keep ordinary pytest independent of CUDA. Implement a CPU reference forward pass in NumPy for exported weights.
2. In `core/device.py` accept `auto|cpu|cuda`, runtime precision, seed, batch size and memory budget. Explicit CUDA requests must fail clearly when unavailable. Auto may select CPU with a recorded reason. Record actual tensor device, Python/library versions, GPU name, driver, peak allocated memory, wall time, rows/sec and seed. Exclude timings from model identity. Do not modify machine drivers or global Python.
3. Implement a tabular neural regressor in `models/mlp.py` with training-only normalization, dense widths 32 and 16, ReLU, linear output, MSE, Adam at 0.001, 20 epochs, batch 128, FP32 initially. Use the same data splits as Ridge. Save weights and biases as non-object NumPy arrays plus schema, scaling, epoch, RNG and optimizer state for trusted local resumption. Never deserialize arbitrary downloaded Python objects. On a memory error retry the same epoch from its checkpoint with half batches down to 16, then return a measured failure. Log every change.
4. Add `bundle export RUN_ID --out PATH` and `bundle verify PATH`. Package only a manifest, locked config, code digest, permitted projected features, labels, fold IDs and checksums. Default to synthetic exports. Exclude credentials and restricted artifacts. Reject absolute paths, traversal, unexpected links and mismatched hashes. Use an explicit versioned CLI in `scripts/train_bundle.py` for local and Colab runs. Load a matching checkout and dependencies first. Bring the bundle to the runtime through an authorized channel, run `python scripts/train_bundle.py --bundle PATH --device auto --out RESULT`, then verify locally before ingest. No notebook-specific model logic.
5. For HPC provide `scripts/train.slurm` as a single-node batch template that calls the same runner. Accept input/output paths and a unique trial ID, honor scheduler-provided GPU visibility and thread limits. Use scratch for intermediates, stage checksummed results back atomically, and resume on preemption. No site-specific account, partition or credentials in code. Exercise the launcher with local subprocesses and simulated job IDs, including two trials writing separate results. Document any unverified cluster-specific behavior in the final response. Do not submit jobs automatically.
6. Put real PyTorch integration exercises in `scripts/check_accelerator.py` outside default pytest discovery. Run with `uv run --locked --extra gpu python scripts/check_accelerator.py --device auto`. It must train on a deterministic synthetic linear signal, checkpoint, resume in a fresh process, and verify exported predictions on CPU. Require a passing real PyTorch CPU or CUDA run before closure. Run CUDA when available. Compare two forward passes using the same weights, not two independently trained devices. Absolute and relative FP32 tolerances 1e-5. Colab availability is separate from local success. Do not spend credits to pass a test.

**Verify**

- `test_device_policy_and_runner` exercises an actual CPU experiment, then an injected unavailable-device probe. Explicit CUDA errors and auto fallback must differ. Verify the prediction values from an exported small network with hand-selected weights, including negative inputs clipped by ReLU.
- `test_bundle_roundtrip` exports a trained M06 run and scores it in a clean directory with original storage inaccessible. Verify identical row IDs and matching values. Mutate a feature byte, add a traversal entry, and attempt a restricted export. Each must fail before evaluation.
- `test_checkpoint_restart` interrupts a seeded CPU training loop using a real incremental estimator, persists numeric state, resumes in a second process and compares with uninterrupted predictions. Using the wrong feature order or snapshot must reject the checkpoint. Also run the required PyTorch integration above through the completion gate, including an equivalent local batch invocation.

## Phase 4 — Use the platform for football research

- [x] M10 Compare possession models through joint score simulation

**Goal** Fit two competing simulations to historical drives and derive consistent winner, margin and total forecasts. Answer D01 and D02 on the available cohort, including uncertainty.

**Spec** Sections 2–4. This release models completed possessions and regulation outcomes. Report regulation ties separately. Do not price a market including overtime with a regulation-only forecast.

**Build**

1. In `domains/cfb/drives.py` extend ingestion with possession team, starting field position, remaining game seconds, drive ID, terminal event, points scored by each side and duration. Split on game boundaries. Exclude incomplete drives with reasons. For the season fixture use one summary per possession in `plays.parquet` with the existing play fields plus `drive_id, possession_team_id, start_field_position, remaining_game_seconds, drive_duration_seconds, terminal_event, home_points, away_points, next_field_position, drive_complete`. Points are increments. Use only completed previous games as of each fold. Keep terminal event and end state out of pre-drive features.
2. In `domains/cfb/simulation.py` fit a smoothed empirical baseline by field-position bin, then CatBoost multiclass using team ratings, starting position, score difference, period and time. Start with outcomes touchdown, field goal, empty possession, defensive score, safety and expiration. Sample conversion points and next position from matching training outcomes. Fall back from sparse bins to league counts with additive smoothing. Record every fallback.
3. Estimate possessions per team on training games and allocate that many total drives per half. Possession changes can give the teams unequal counts. Benchmark this fixed pace against a conditional duration model using empirical positive durations by outcome, period and leading/trailing. Keep the scoring model and initial state constant for the pace comparison. Compare scoring variants separately at fixed pace. Advance the clock, enforce half boundaries, resolve possession changes, and cap at 200 possessions with an error. Use regulation labels derived from period 4, never an overtime final.
4. Add `simulate --id ID --draws 1000 --seed 42` using the imported season snapshot and the M05 folds in `configs/windows.json`. Override with `--windows PATH`. Emit paired home and away integer scores per draw, group and seed. Derive P(home leads), P(tied), P(away leads), distributions and CRPS from the same samples. Report binomial Monte Carlo standard error separately from uncertainty across games. Use 50,000 draws only for larger research runs when convergence warrants it.

**Verify**

- `test_possession_transitions` replays a scripted 7-point home score followed by a 3-point away score, elapsed time and a half boundary. Expect 7–3, correct possession and remaining time. Test a defensive touchdown, safety, period expiration and invalid zero-duration cycle.
- `test_joint_sample_math` injects draws (7,3), (0,3), (7,7), (10,7). Expect home 0.5, tie 0.25, away 0.25, margins [4,−3,0,3] and totals [10,3,14,17]. Recompute losses independently. Reject full-game joins against this forecast.
- `test_pace_counterfactual` fits the actual estimators to synthetic histories with equal scoring mix but very different durations. Under identical seeds, faster histories produce more possessions. Holding pace fixed removes that difference. Future drive edits must not change prior fitted rates.

- [x] M11 Replay frozen models and evaluate shadow forecasts

**Goal** A fresh process can load a selected model, predict with the same inputs as training, and evaluate immutable forecasts after delayed outcomes arrive.

**Spec** Sections 4–6 and 9. Local batch job only. Keep the reference and challenger separate. No automatic promotion on a favorable score.

**Build**

1. In `core/registry.py` register a completed fit by model digest, feature schema and order, task, training cutoff, environment, supported precision and preprocessing state. Persist numeric transformations and fitted linear coefficients in checked JSON/NumPy arrays, CatBoost in its native format, and neural weights per M09. Reject missing or incompatible metadata. Do not load untrusted pickles.
2. Define `register RUN_ID --model MODEL --fold FOLD --alias NAME`, `predict --alias NAME --snapshot ID --at UTC`, `score --as-of UTC` and `monitor --alias NAME`. Aliases select immutable versions. `rollback --alias NAME` restores the preceding mapping. For a checked M09 regression result run `register RUN_ID --model mlp --fold FOLD --alias NAME --bundle PATH --neural-result RESULT` with the original export and matching run. A forecast is keyed by model version, row ID, horizon and snapshot. Record inference time and input lineage. Never overwrite an issued forecast when an alias or schedule changes.
3. Route predictions through M04 on one decision or a batch. Reject a model trained after the requested time. Use M02 for input and label visibility. Use `score --as-of UTC --snapshot ID` to supply a later label snapshot. Store pending, resolved, revised and excluded outcomes distinctly. One retry cannot add exposure or duplicate evaluation weight.
4. Report per-feature missing fractions, shifts in mean relative to training standard deviation where nonzero, sample count, abstention rate and rolling probability calibration or MAE. Use the latest 100 settled forecasts in decision order for rolling metrics. `monitor --alias NAME --challenger OTHER` compares paired outcomes only after both predictions and labels exist. Match on snapshot, row and horizon. Use the reference cohort as the coverage denominator. Require explicit review before changing aliases. For ensembles, accept only chronologically out-of-fold inputs for training and disallow in-sample features.

**Verify**

- `test_reload_parity` reloads Ridge and logistic models in a subprocess with no in-memory training frame. Recompute the original held-out predictions within 1e-10. Swap columns and verify safe reordering by schema or explicit rejection. Reject a modified weight and a future-trained version.
- `test_shadow_settlement` issues two versions for one row, repeats one request, delays the result and then corrects it. Expect two forecasts, no early scores, and two distinct score vintages with unchanged original forecasts. Roll back and confirm subsequent decisions use the prior version.
- `test_drift_and_pairing` shifts one feature by two training standard deviations and removes half the observations of another. Expect normalized shift 2 and missing fraction 0.5. A challenger with missing forecasts changes paired coverage. Reject a stacking input trained on its evaluation row.

- [x] M12 Reproduce a complete paper decision and stop

**Goal** From a clean directory, exercise the full platform on invented data, inspect one paper fill or rejection, reproduce its result and prove the second domain still works. This closes the release.

**Spec** Sections 6–8. No trading credentials, real orders, or network adapters. Keep the simulation separate from live or prospective performance.

**Build**

1. Implement `markets/contracts.py`, `consensus.py`, `paper.py`. Accept explicit contract ID, group, period, line, side, overtime policy, push/void terms, settlement authority, venue, currency and event start. Reject ambiguous, stale, suspended or mismatched records. Begin with equivalent two-way, no-push winner contracts and M11 win forecasts. Keep M10 regulation distributions out of this path.
2. Use three or more matching fresh books, removing margin within each book via normalized reciprocal decimal odds. Take the median probability, excluding the target venue. Require source and receipt timestamps, age ≤120 seconds at decision, both sides and matching rules. Keep missing-quote games in football metrics. For M01 in the research catalog, evaluate a 30-minute price movement only when both timestamps have valid consensus. Distinguish this research ID from build milestone M01.
3. Use integer fixed-point money or Decimal. A simulated buy requires a forecast exceeding the observed ask plus stated fee and threshold. Initial test policy uses threshold 0.02, size 5, fee 0.01 per filled unit, decision latency 2 seconds, maximum wait 5 seconds past arrival, cap 5 per game and 20 per week. Treat these as synthetic parameters. Process chronologically, use the first eligible displayed depth at or after arrival, enforce the original ask as the maximum price, recheck the edge, consume depth once, and cancel residual quantity. Do not infer fills from midpoints. Reject unknown depth. Record times, sizes, costs, no-action reason, settlement and signed net P&L. Avoid counting the spread twice.
4. Provide `demo all --seed 42`. Generate invented inputs, import, replay corrections, emit coverage, run the football comparison and demand regression, reload the chosen win model, score delayed outcomes and replay paper decisions. The seed controls synthetic demand and regulation draws. Model fits use the seeds in `configs/`. Store each demo under `SATLAB_HOME/demo/<seed>-<edition>` where the edition hashes the source, lockfile, fixture and configuration. Resolve returned artifact paths relative to `SATLAB_HOME`. Use fixed synthetic prices keyed by game. The first game has three units of depth after latency at $0.34. A corrected full-game label arrives 14 days after the initial result. Keep all four evaluation games in the football metrics, including the fourth game without quotes. Include a deterministic rejection. Return run IDs, portable digests, exclusions, paired scores, forecast keys and paper ledger totals. Never fabricate favorable model results. Keep all outputs inside the selected home. The path must work without CUDA, remote access or any private files.
5. Run the clean demo twice with isolated stores. Inspect emitted predictions, reconstruct one result numerically and review the code diff. Use `audit` after completion. Keep the research catalog available for future user-directed work. No automatic new milestones, deployment or real-money activity.

**Verify**

- `test_normalized_quotes` uses three fresh books quoting 1.80 and 2.20. Expect 0.55 for side one. A stale book, same venue, reversed side without mapping, and differing overtime rules cannot change that value. Remove one fresh eligible book and require insufficient coverage.
- `test_partial_paper_fill` uses a 0.66 forecast, 0.58 ask, and only three units available after arrival. Ignore earlier depth. A winning payout nets 3 × (1 − 0.58 − 0.01) = 1.23 and a loss nets −1.77. Verify worse post-delay prices reject, repeat requests cannot consume depth twice, and late settlement cannot alter an earlier report.
- `test_clean_end_to_end` runs the actual CLI twice in distinct new homes without credentials. Verify equal sorted predictions, matched metrics, and deterministic ledger economics by independent arithmetic. Inject a late correction and a missing quote, verify earlier decisions remain fixed and the football cohort retains the unquoted game. Confirm both domains trained and scored through the shared code.
