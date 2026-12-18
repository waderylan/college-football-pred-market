# Saturday Labs | College football quantitative research

- **Owner** Rylan Wade
- **Research baseline** December 16, 2026
- **Role** Research reference. [The build plan](../PLAN.md) owns scope, verification, and current progress. The ideas below are candidates, not queued work.
- **Scope** NCAA FBS football. Pilot collection during the 2026–27 postseason, then run a prospective study throughout the 2027 regular season. Saturday Labs is a working name.

## 1. Research objective

Which information improves a college football forecast, when does it become available, and how much of it is already reflected in prices?

Build a research platform where a new hypothesis can reuse the same historical games, decision times, baselines, evaluation code, and paper trading simulator. A researcher should be able to replace a feature group or model and see exactly which forecasts changed, by how much, and why.

The project has three independently useful deliverables.

- **Dataset.** Reconstruct what a researcher could have known about a game at a given time. Preserve original observations, subsequent revisions, missing coverage, model forecasts, and eventual outcomes.
- **Forecasting system.** Estimate distributions over final scores, individual player usage, possession outcomes, and future market prices. Measure the incremental contribution of each model.
- **Market research.** Test which disagreements survive realistic costs and delays. Paper trade prospectively. Profitability remains unproven. Real-money execution is outside this specification.

Use all eligible games for football research. Report results on the subset with matched markets separately. Preserve games without quotes so the study can measure how much selection by liquidity or popularity changes performance.

## 2. First research cycle

Begin collecting time-sensitive data immediately where permitted. Run these five experiments on the shared benchmark as coverage becomes available. Each tests a different source of predictive information.

| ID | First experiment | Primary comparison | Decision it informs |
|---|---|---|---|
| T01 | Estimate changing offensive and defensive strength | Next-game margin MAE against Elo | Which ratings should drive the simulator? |
| D01 | Model the number of possessions from both teams' pace | Total-points CRPS against a fixed-pace simulator | Does modeling tempo improve the full distribution? |
| R01 | Forecast changes in primary passer and replacement quality | First-half passer log loss against carrying forward the previous leader | Can pregame information predict usage changes? |
| W01 | Estimate the effect of wind forecast revisions | Total-points CRPS with and without the weather update | Are forecast revisions useful once venue and offenses are known? |
| M01 | Forecast the next move after sportsbooks disagree | 30-minute price-change MAE against zero change | Does disagreement predict convergence at observable times? |

MAE measures mean absolute error. CRPS, the continuous ranked probability score, evaluates an entire predictive distribution. Lower values are better for all three primary metrics above.

Start T01 and D01 with historical data. Reproduce the retrospective R01 observation separately from its pregame test. Queue W01 and M01 until timestamped inputs exist. Missing historical observations must stay missing.

## 3. Model and hypothesis catalog

Each ID represents a distinct empirical question. Algorithms, hyperparameters, alternative cutoffs, and sample filters are variants under that ID. Register every variant tried. Promote a result only after it survives an evaluation on later games.

### Team strength and schedule

| ID | Hypothesis and target | Candidate method | Control |
|---|---|---|---|
| T01 | Opponent-adjusted passing and rushing strength improve margin forecasts | Dynamic hierarchical Bayesian offense and defense ratings | Elo with home field |
| T02 | Opponent networks carry information across conferences with few shared games | Regularized graph ratings, then graph neural networks | T01 on interconference games |
| T03 | Coaching changes alter pace and play selection faster than rolling averages capture | Bayesian change points with coach histories | Exponentially weighted team history |
| T04 | Travel, rest, elevation, and kickoff time change home advantage | Partial pooling by venue and travel distance | Constant home advantage |
| T05 | Returning production and recruiting improve forecasts in weeks 1–4 | Shrunk preseason priors with age and continuity features | Regress last season's rating toward average |

### Players, rosters, and availability

| ID | Hypothesis and target | Candidate method | Control |
|---|---|---|---|
| R01 | Status revisions and prior usage predict the primary passer and resulting scoring distribution | Player-choice probabilities plus hierarchical replacement estimates | Previous leader with smoothed fallback probabilities |
| R02 | Transfer performance depends on opponent quality and fit with the destination offense | Cross-team player effects and learned player embeddings | Previous production adjusted for playing time |
| R03 | Multiple absences in one position group have nonlinear effects on efficiency | CatBoost interactions over expected missing usage and depth | Sum of individual losses |
| R04 | A player's designation and its revision history predict usage conditional on playing | Two-stage participation and workload model | Position-specific status averages |
| R05 | Offensive line continuity changes pressure and rushing efficiency | Regularized lineup effects where participation data exists | Team-level efficiency history |

Estimate player effects with uncertainty. A little-used backup should have a wider predictive distribution than a multi-year starter. Combine scenario forecasts using the estimated probability of each lineup. Track transfers across schools with stable player IDs. Distinguish a missing report, an unlisted player, a confirmed absence, and zero observed touches.

### Possessions, scoring, and strategy

| ID | Hypothesis and target | Candidate method | Control |
|---|---|---|---|
| D01 | Pace interactions and score effects improve possession counts and totals | Duration model conditioned on both teams and game state | Fixed possessions per team |
| D02 | Field position and opponent matchups change drive outcomes | Multiclass boosted trees for scoring, punts, turnovers, and end of half | Empirical rates by starting field position |
| D03 | Explosive plays produce heavier scoring tails than a simple count model predicts | Mixture model for ordinary and explosive drives | Negative binomial scoring model |
| D04 | Fourth-down and two-point decisions vary predictably by coach and score | Hierarchical action-choice model | League-average decisions in the same state |
| D05 | Field goal range, punt returns, and field position explain close-game outcomes | Kick success and next-drive starting position models | Average special teams by distance |
| D06 | Two teams' scores remain dependent after adjusting for strength | Joint score model with shared pace and game effects | Independent team score models |

### Weather, timing, and forecast uncertainty

| ID | Hypothesis and target | Candidate method | Control |
|---|---|---|---|
| W01 | Wind revisions affect pass-heavy outdoor matchups more than indoor games | Nonlinear forecast changes interacted with venue and pass rate | Same model without revisions, indoor placebo |
| W02 | Heat and short rest predict late-game efficiency changes | Quarter-level model conditioned on pace and depth | Pregame strength plus current score |
| W03 | Roster turnover and uncertain lineups widen preseason score distributions | Distributional regression for conditional variance | Constant variance at the same expected margin |
| W04 | Models become overconfident when data coverage deteriorates | Calibration model using feature age and missingness | Global recalibration |

### Live football and sequence learning

| ID | Hypothesis and target | Candidate method | Control |
|---|---|---|---|
| L01 | Actual pace and field position improve forecasts of remaining points | Update the simulator at halftime and possession boundaries | Pregame strength, clock, score, and possession |
| L02 | Play sequences reveal tendencies beyond rolling summary statistics | Causal transformer trained on multiple play and drive tasks | CatBoost with identical information cutoff |
| L03 | Turnover type helps distinguish repeatable pressure from random bounces | Hierarchical model of next-drive efficiency | Score and field position after turnover |
| L04 | Early-game evidence should update pregame team ratings at different rates | Bayesian online updating of pace and efficiency | Fixed pregame ratings |
| L05 | The remaining possession count predicts comeback probability late in games | Time-to-event model coupled to score simulation | Logistic win probability model |

### Market behavior and execution

| ID | Hypothesis and target | Candidate method | Control |
|---|---|---|---|
| M01 | Disagreement among fresh books predicts subsequent movement | Lagged consensus and dispersion regression | Unchanged price |
| M02 | Football forecasts add signal beyond current market probabilities | Regularized residual model with market log odds as an offset | Recalibrated market alone |
| M03 | Availability announcements have predictable adjustment paths | Event study at 5, 15, 30, and 60 minutes with matched controls | Similar games without announcements |
| M04 | Favorite or brand-related bias persists within liquidity bands | Hierarchical calibration by popularity and price | Global market calibration |
| M05 | Winner, spread, and total prices imply inconsistent scoring distributions | Fit a joint distribution while withholding the target contract | Direct quote for the held-out contract |
| M06 | Prices overshoot after turnovers or defensive touchdowns | Forecast reversal after the first observable post-event quote | Similar score changes from offensive drives |
| M07 | Thin books and old quotes create apparent opportunities that disappear before execution | Model quote survival and executable size at measured delays | Immediate fill at displayed ask |
| M08 | Different models work best at different times before kickoff | Regularized stacking on chronological out-of-fold predictions | Equal blend and strongest single model |

Use cross-sport expansion only after the football benchmark works. Reuse the event ledger, model evaluation, and contract matching interfaces. Keep sport-specific features and simulators separate.

## 4. Shared modeling system

### Batch 2 historical runs

- **Win chance and play sequence.** Compare the existing pre-play logistic model, CatBoost, a state-only neural network, an LSTM, win-only and multi-task Transformers, and a calibrated blend. The sequence models see up to 12 play states, with prior play results shifted back one row within each game. The multi-task model predicts the current play's recorded type, scrimmage yards when known, and recorded turnovers alongside the final winner. Historical rates by down provide the play-outcome comparison.
- **Possessions and points.** Compare fixed pace, a Weibull time-to-next-possession fit with right censoring at halftime and the end of regulation, and a Bayesian update from observed opportunities and points. Remaining possession counts use the archived drive IDs. Remaining points are measured to the final score, including overtime when it occurred.
- **Leading passer.** Compare the existing Batch 1 fits, a team-history network, cross-team history features, and learned player identities. Candidate membership stays identical to Batch 1. A first-time starter at a destination can be assigned to the unseen-player category. Prior appearances at another school do not confirm a transfer report.
- **Tests.** Pre-play tests use 2010, 2016, 2022 and 2025, with 2020 reported separately. Passer tests reuse all eight Batch 1 evaluation seasons and both training histories. Training uses earlier eligible seasons. The blend reserves the last eligible training season to fit its weights and calibration. Pre-play scores weight games equally and report paired ranges from resampling weeks. Historical play sequences are reconstructed, so these runs do not measure live feed timing or trading performance.
- **Local artifacts.** In order, run `python -m satlab.domains.cfb.batch2_features`, `python -m satlab.domains.cfb.batch2_tabular`, `python -m satlab.domains.cfb.batch2_players`, `python -m satlab.domains.cfb.batch2_sequences --device cuda`, and `python -m satlab.domains.cfb.batch2 publish` from the repository root. Use the locked `gpu` extra for the neural training and for `python -m satlab.domains.cfb.batch2 replay`. The sequence runner also accepts `--device cpu`. The published model zoo and held-out forecasts are under `.local/batch2/`. Open **Models → Batch 2 results** on the localhost dashboard for the scores and game-level predictions.
- **2026 price-mark replay.** Run `uv run --locked --extra gpu python -m satlab.domains.cfb.market_backtest` to compare the frozen 2025 Batch 2 win model, the previous logistic model, a 50/50 market–model blend, and Polymarket's historical 30-minute marks. Match both outcomes and scheduled kickoff, and compare at 45, 90, and 135 minutes after the first archived play. The main run adds 30 minutes to the mark time and one minute to the ordered play prefix. The sensitivity report allows marks at their recorded bucket time and repeats the comparison on identical games and checkpoints. Archived timestamps do not give receipt times or executable prices. The report and the exact scored rows are under `.local/batch2/market-backtest/`.

### Batch 3 line-informed runs

- **Archived spreads.** Read Prediction Tracker's season files directly after checking each SHA-256 against the market manifest. Positive lines favor the home team, and the files give season and week only, with no quote time or sportsbook. Map names to ESPN teams with explicit rules for abbreviations and 16-character truncations, match by season and team pair, order repeated pairs by week, and flip the sign when the listed home team differs. A row is kept only if it reproduces the verified final score. 16,203 of 16,408 rows match; the rest are unmapped names (141), unclear repeat pairs (38), games outside the verified table (12), and score mismatches (13). Final margin minus the closing line averages −0.03 points with a 15.5-point standard deviation.
- **Line-informed win chance.** Add `line / 10 × √time` and `line × time / 14` to the Batch 2 pre-play logistic inputs, and fit shallow CatBoost corrections on its log-odds as a second model. Use Batch 2's rows and seasons, and score Batch 2's saved predictions again on the same plays from games with a line. Average log loss over 2010, 2016, 2022 and 2025 is 0.377 for the line logistic, 0.382 with tree corrections, 0.388 for the state network, 0.390 for the calibrated blend and 0.406 for the pre-play logistic. The line logistic beats the blend in every season; its week-block interval excludes zero in 2010 and 2022. Deep trees on these inputs overfit because every play in a game shares one label.
- **Joint score distribution.** Set expected margin from the line and expected regulation total from a regression on Batch 1 scoring ratings. Simulate each team's quarter scoring chances with a shared gamma pace factor, touchdown or field-goal outcomes, and a normal margin shock; regulation ties draw an overtime margin from training games. Tune touchdown share, chances per team, pace shape and shock on the last training season. Over seven held-out seasons the simulator ties a normal approximation on winners (0.508), alternate spreads (0.582) and quarter winners (0.617), edges it on first-half winners (0.554 vs 0.555), and trails on totals (0.600 vs 0.594), first-half spreads and covers.
- **Sportsbook bias.** Predict whether the favorite covers from spread size, a 21-point favorite flag, home field, stadium capacity, power-conference membership, line movement and the postseason, against a constant cover rate. No held-out season shows a gain whose interval excludes zero, and 2025 is significantly worse. Favorites covered 49.6% of 15,080 non-push games from 2004 to 2025; every situation bucket stays within about two standard errors of that rate.
- **Polymarket against the spread.** For 674 matched 2026 games, compare Polymarket's last mark within six hours before kickoff with the spread's win chance from a logistic fit on 2004–2025. Log loss is 0.527 for both and for their average; no difference has an interval that excludes zero, and favorites win about as often as their price implies.
- **Local artifacts.** Run `python -m satlab.domains.cfb.batch3 publish` after Batch 2, then `python -m satlab.domains.cfb.batch3 verify`. Matched lines, held-out predictions and the model zoo are under `.local/batch3/`. Prediction Tracker files have no redistribution grant, so they stay local. Open **Learn** on the localhost dashboard for one lesson per model family, with demos that use the saved coefficients and the held-out scores from Batches 1–3.

### Forecast interface

- Require a game ID, decision timestamp, forecast horizon, model version, and input snapshot ID. Return a distribution, uncertainty estimate, and reason for any missing prediction.
- Maintain separate football-only, market-only, and combined forecasts. This isolates the value of original information and avoids feeding a quote back into its own benchmark.
- Default pregame checkpoints are 72 hours, 24 hours, 90 minutes, 30 minutes, and 5 minutes before scheduled kickoff. Also capture event-triggered predictions on report revisions. Use the schedule version known at the time and record actual kickoff separately.
- For live research, start at halftime and completed possessions. Preserve the game clock, provider timestamp, local receipt time, and inference completion time.

### Score simulation

1. Sample team strength, player availability, weather, and shared game conditions from the pregame distributions.
2. Initialize possession, field position, score, and clock. Predict touchdown, field goal attempt, punt, turnover, turnover on downs, defensive score, safety, or period expiration.
3. Sample duration and next field position conditional on the outcome. Resolve conversions, kickoffs, clock rules, and overtime using season-specific rules.
4. Repeat through game end. Derive winner, margin, total, exact score, overtime, and comeback probabilities from the same simulated games.
5. Start with small runs for development. Target 50,000 simulations per matchup for reporting, subject to convergence checks. Store seeds and Monte Carlo error separately from model uncertainty.

Test clock monotonicity, valid possession transitions, legal scoring, overtime termination, and agreement between simulated scores and derived contract outcomes. Use common random seeds when comparing lineup or weather scenarios. Label those comparisons as model-based scenarios unless a causal design supports stronger claims.

### Sequence model

- Encode offense, defense, known personnel, down, distance, field position, score, clock, and preceding plays. Mask future tokens. Use only identifiers observable at inference time.
- Train jointly on next play type, yards gained, conversion, turnover, drive outcome, next score, remaining points, and final outcome. Separate pre-snap features from post-play labels.
- Compare against simpler models on identical games and cutoffs. Track inference latency, calibration, and improvement per task. Use Colab GPUs after the tabular benchmark is reproducible.

## 5. Dataset and replay

The fundamental unit of research is a prediction made for one game or contract at one recorded time. Preserve the underlying events so researchers can create different decision schedules later.

| Table | Grain and key fields |
|---|---|
| `entities` | Canonical teams, players, coaches, venues, source IDs, aliases, effective dates, and match confidence |
| `games` | Versioned schedule, home and away IDs, venue, neutral site, season, division, actual start, and final status |
| `plays` / `drives` | Ordered observations, game state before and after, participants, sequence IDs, revisions, and time of receipt |
| `roster_events` | Transfers, eligibility, depth charts, recruiting, coaching changes, and effective dates |
| `availability_events` | Player, game, old and new status, source URL, publication time, first observation, extraction confidence, and revision |
| `weather_forecasts` | Venue, issue time, valid time, wind, gusts, temperature, precipitation, and roof status |
| `contracts` | Provider IDs, game, side, line, period, settlement source, overtime, push, void, and cancellation rules |
| `quotes` / `trades` | Book or venue, bid, ask, size, depth where allowed, trade price, provider time, receipt time, and suspension state |
| `forecasts` | Decision time, input snapshot, model and calibration versions, scenario weights, predicted usage, score distribution, and confidence |
| `outcomes` | Observed participation, workloads, scores, and provider-specific settlement with correction history |
| `experiments` / `paper_orders` | Run configuration, sample, predictions, decisions, latency, simulated fills, costs, rejections, and realized results |

### Point-in-time rules

- Store UTC timestamps for event occurrence, publication, first receipt, and processing completion where available. Preserve source time zones and raw values. Never substitute retrieval time for an unknown source timestamp.
- Keep revisions as new records. A historical replay can use an input only after it was available to the system. Label reconstructed historical estimates separately when receipt times do not exist.
- Save permitted raw payloads with checksums, parser versions, source rights, and retention rules. Keep restricted inputs separate from publishable artifacts.
- Use deterministic parsers for structured reports. For unstructured announcements, extract candidate facts with source evidence, validate identities, and queue ambiguous cases for review. Track precision and recall against a hand-labeled sample.
- Exclude final scores, future plays, eventual drive results, postgame participation, full-season statistics, later forecast revisions, and built-in predictions from feature construction. Allow explicit benchmark predictions only at verified observation times.
- Maintain a coverage report by season, division, game, source, market, and checkpoint. Measure missingness, duplicate rows, revision rates, ambiguous joins, latency, and quote age. Report exclusions with reasons.

Proposed replay interface

```python
state = replay.load(game_id).as_of(decision_time_utc)
roster = state.available_players()
consensus = state.sportsbook_consensus()
quotes = state.market_quotes()
prior_forecasts = state.model_predictions()
forecast = state.simulate(n=50_000, seed=42)
```

Acceptance test — inject a correction after a decision, replay both sides of the correction, and verify that only the later snapshot changes. Replaying the same snapshot, model, and seed must reproduce the forecast.

## 6. Quantitative research protocol

### Experiment record

Create one versioned record before running each test. Keep rejected ideas and all attempted variants in the registry.

```yaml
id: M01
variant: 001
status: proposed
hypothesis: Fresh cross-book disagreement predicts movement in consensus probability.
population: FBS pregame moneylines with at least three matched books
decision: 90 minutes before scheduled kickoff
target: Change in no-vig consensus probability over the next 30 minutes
primary_metric: paired MAE improvement over zero predicted change
features: [current_consensus, dispersion, prior_moves, quote_age]
controls: [unchanged_price, lagged_momentum]
placebo: shuffle dispersion within week and price band
split: rolling chronological folds with a frozen prospective evaluation
failure_rule: Drop if improvement disappears on later folds or with stale quotes removed.
```

Attach the data manifest, code revision, feature definitions, random seeds, training window, tuning budget, exact filters, sample counts, metrics, uncertainty intervals, runtime, and final decision. Record assumptions about missing quotes at the target timestamp before evaluation.

### Evaluation order

1. **Reproduce baselines.** Use Elo, regularized logistic or linear regression, empirical rates, and CatBoost. Add a same-time bookmaker consensus and venue midpoint when available.
2. **Split by time.** Train through a cutoff and predict later weeks. Keep a game's plays, related contracts, and repeated forecasts together. Exclude unresolved training labels at the cutoff. Fit imputers, encoders, calibrators, and ensemble weights inside training folds.
3. **Measure incremental value.** Evaluate the full model and the same model with the tested feature group removed on identical observations. Compare against the strongest eligible baseline. Report both common-sample performance and coverage.
4. **Challenge the result.** Shift inputs later to simulate delay, shuffle features within comparable games, remove one season at a time, and test performance without the largest gains. Investigate any placebo that also wins.
5. **Account for repeated testing.** Define one primary outcome and horizon per experiment. Group related variants and apply a false discovery rate adjustment to formal discovery tests. Report all attempted hypotheses. Reserve fresh data for confirmation.
6. **Freeze promising models.** Save forecasts before outcomes arrive. Treat 2021–2025 as exploratory given Appendix A. Use the remaining 2026 postseason for pipeline validation. Lock the 2027 model definitions, retraining schedule, and evaluation rules before the season. Changes start a separate evaluation cohort.

### Scorecard and promotion decisions

| Question | Primary evidence | Additional diagnostics |
|---|---|---|
| Are outcome probabilities better? | Log loss against the same-time baseline | Brier score, reliability plots, calibration slope |
| Are score distributions better? | CRPS for margin and total | MAE, interval coverage, tail errors, joint score log loss |
| Can we predict market movement? | MAE of change at a fixed horizon | Directional accuracy, closing-line value, adverse movement |
| Would a decision have been executable? | Net paper result at plausible size and latency | Fill rate, turnover, capacity, exposure, drawdown, concentration |
| Can others reproduce the result? | Identical forecasts on a pinned snapshot | Data lineage, missingness, build time, compute cost |

- Weight games equally for the primary game forecast comparison. Show results by horizon, season, conference, liquidity, and data coverage. Avoid counting 100 quotes on one game as 100 independent outcomes.
- Estimate uncertainty on paired differences with game or week block bootstraps. Report counts of games, weeks, and independent events. Define the minimum worthwhile improvement and estimate required sample size before each confirmatory test.
- **Advance to prospective testing** when the improvement survives later folds, relevant controls, and realistic input delays. Reject leakage and irreproducible gains. Mark underpowered results inconclusive.
- **Promote a forecasting model** when a frozen prospective test exceeds the registered improvement threshold with a confidence interval supporting the claim and acceptable calibration. Keep simpler models when extra complexity adds little.
- **Advance a strategy for separate review** only after prospective paper results survive fees, adverse fills, realistic size, and concentration checks across multiple periods. A better forecast or favorable closing price alone cannot establish profitability.

## 7. Market comparison and paper execution

- Match teams, date, market type, direction, line, period, overtime treatment, settlement source, and cancellation rules. Quarantine ambiguous matches. Keep platform and jurisdiction variants separate.
- For a two-way market without pushes, convert each decimal price to `q_i = 1 / odds_i`, then remove the margin within each book using `p_i = q_i / sum(q)`. Take the median across eligible fresh books. Test alternative adjustments and leave the target venue out of its own reference.
- Use explicit win, loss, push, and void probabilities where relevant. For integer spreads and totals, model the probability of landing exactly on the line.
- For a binary contract paying $1 or $0, gross expected value per contract is `p_win - executable_ask`. Deduct the applicable fees and incremental slippage. Avoid charging the bid-ask spread twice. Use the bid for a simulated sale.
- Example only — a model probability of 66% against a 58¢ ask implies 8¢ gross expected value per contract. The estimate can disappear after model error, delay, fees, and available size.
- Simulate orders against the first eligible book after processing and transmission delay. Respect depth, partial fills, unavailable markets, suspensions, fee schedules, and settlement revisions. Leave passive orders unfilled without a defensible queue model.
- Keep historical price studies, historical execution simulations, and prospective paper orders in separate reports. Candles and last trades cannot establish an executable fill. If depth is missing, label capacity unknown.
- Use fixed small hypothetical sizes for comparison. Define exposure caps per game, team, and week before the test. Log every accepted and rejected decision, including no-quote cases. Reprice at several delays and sizes.

For M03, study the pre-announcement trend and the first observed report revision. Match controls by kickoff distance, initial price, liquidity, and competition level. A price move before the report suggests anticipation or a faster source. Measure response from both publication and receipt where possible.

## 8. Data acquisition and rights

These are research notes from December 16, 2026. Verify terms, quotas, field coverage, and actual access before implementation. Track permission to collect, retain, train, display, and redistribute separately for each source.

| Source | Candidate use | Constraint or validation |
|---|---|---|
| [SportsDataverse release](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_pbp) and [Python loader](https://py.sportsdataverse.org/docs/cfb/reference/loaders/pbp) | Historical plays and drives | Listing had 23 season Parquet files for 2004–2026, roughly 1.16 GB compressed. Audit completeness, revisions, division mix, and rule changes. |
| [CollegeFootballData](https://collegefootballdata.com/api-tiers) | Schedules, recruiting, historical lines, team and player statistics | Notes list 1,000 free calls/month or 3,000 with eligible academic access. Live play-by-play was paid. Verify timestamps on historical lines. |
| [The Odds API](https://the-odds-api.com/) and [quota guide](https://the-odds-api.com/liveapi/guides/v4/) | Multi-book odds | 500 free credits/month at review. One region and three markets cost three credits per standard slate request. Budget 150 such pulls plus 50 reserve credits. Historical access was paid. |
| [OddsPapi](https://oddspapi.io/en/docs/get-historical-odds) | Candidate backfill for settled games since January 2026 | Notes list three books per historical request, three-second spacing, and ordinary quota remaining even for exempt history. Check [limits](https://oddspapi.io/en/docs/errors), 250 monthly free requests, and [NCAA coverage](https://oddspapi.io/sports/american-football/ncaaf) on actual samples. |
| [Kalshi](https://docs.kalshi.com/getting_started/quick_start_market_data) and [history](https://docs.kalshi.com/getting_started/historical_data) | Contract metadata, books, trades, candles | Public REST availability does not grant research rights. WebSockets require authentication. Apply the restrictions below before collection. |
| [Polymarket](https://docs.polymarket.com/market-data/overview) | Additional venue for market observations | Verify terms and access independently for US and international platforms. Compare contract rules before matching. |
| [Jon Becker's market archive](https://github.com/Jon-Becker/prediction-market-analysis) | Potential historical market and trade sample | Verify football coverage, timestamp semantics, rights, and whether any depth exists before relying on it. |
| [ESPN through SportsDataverse](https://py.sportsdataverse.org/docs/cfb/reference/loaders) | Candidate schedule, score, play-state, and benchmark feeds | Measure coverage, stability, revisions, and receipt lag. Check permitted use before live collection. |
| [CFP reports](https://collegefootballplayoff.com/sports/2026/12/8/reports) and [SEC reports](https://www.secsports.com/reports) | Player availability snapshots | Both describe reporting beginning three days before applicable football games and final reports 90 minutes before kickoff. CFP coverage excludes other bowls. Verify actual publication times. |
| Team releases, depth charts, weather forecast archives | Additional roster and venue evidence | Select sources after verifying rights, publication history, forecast issue times, and reliable player or venue mapping. |

- [Kalshi Developer Agreement §3](https://assets.kalshi.com/Kalshi-Developer-Agreement.pdf) limits API use and storage to facilitating a member's own trading and requires prior written authorization for sharing. Obtain appropriate permission for broader research or commercial use before ingesting restricted data. Continue the independent football and permitted odds work if unavailable.
- [The Odds API terms](https://the-odds-api.com/terms-and-conditions.html) permit commercial analytical applications within their conditions and prohibit standalone raw data redistribution. Review each proposed export against all upstream terms.
- Start with free sources, Google Cloud credits, and existing Colab access. Spend scarce calls around lineup revisions and kickoff. Measure missed checkpoints explicitly. Require a documented coverage gap and expected research benefit before adding subscriptions.

## 9. Engineering plan

| Component | Initial choice |
|---|---|
| Local development | Python 3.12, uv, Polars, DuckDB, partitioned Parquet |
| Storage and jobs | Google Cloud Storage, Cloud Run Jobs, Cloud Scheduler, billing alerts |
| Statistical models | Regularized regression, CatBoost or LightGBM, PyMC or NumPyro with JAX |
| Sequence experiments | PyTorch on Colab |
| Tracking | Versioned manifests and MLflow for runs, metrics, models, and failures |
| Application | FastAPI, PostgreSQL when concurrent writes require it, Next.js, TypeScript, Plotly or ECharts |

Keep the local path operational without cloud credentials. Separate ingestion, identity matching, replay, feature calculation, models, evaluation, paper execution, and presentation. Run the same feature functions offline and prospectively. Build small synthetic fixtures for corrections, postponed games, unmatched contracts, partial fills, and score changes.

The dashboard should support a game timeline, a score distribution and scenario explorer, a model leaderboard, a market comparison view, a paper ledger, and a source coverage report. Show the timestamp and uncertainty beside each forecast. Restrict public views to cleared fields.

## 10. Original research windows

These were planning assumptions on December 16, 2026. They do not determine completion, trigger deployments, or extend the build plan.

| Window | Work | Exit evidence |
|---|---|---|
| Remaining 2026–27 postseason | Map games, capture authorized reports and odds, preserve forecasts and revisions, measure latency | Replay one game around a real information change and report missing checkpoints |
| Weeks 1–2 | Ingest seasons, audit coverage, build identity mapping, implement chronological splits, reproduce Appendix A | Pinned data manifest, passing replay tests, and baseline scorecard |
| Weeks 3–5 | Run T01, D01, and D02. Build joint score simulations and scenario tests | Walk-forward margin, total, and winner forecasts with calibration plots |
| Weeks 6–8 | Run player, transfer, weather, and uncertainty studies as coverage permits | Compare multiple independent feature families with their controls and record failures |
| Weeks 9–12 | Match contracts, run M01–M03 where permitted, add cost-aware paper simulation and dashboard | Reproduce a decision from timestamped inputs through settlement or rejection |
| Spring and summer 2027 | Test sequence models, live updates, roster forecasts, and ensembles | Publish cleared methods and freeze the prospective benchmark before kickoff |
| 2027 regular season | Store weekly forecasts, monitor coverage and drift, evaluate the frozen cohort | Season report separating model quality, execution evidence, and product demand |

## 11. Commercial experiments

- **Analytics subscription.** Prototype a weekly matchup report with uncertainty, lineup scenarios, and forecast revisions. Test repeat use and willingness to pay with analysts and sports media.
- **Simulation API.** Offer versioned score distributions and scenario queries. Measure demand, latency, and cost per request with a small pilot.
- **Research dataset.** Publish schemas, reproducible benchmarks, coverage statistics, and cleared samples. Explore licensing original annotations and permitted historical snapshots only after rights review.
- **Transfer evaluation.** Forecast performance after a change in school, competition level, or offensive scheme. Validate on later transfer cohorts before offering recruiting tools.
- **Trading research.** Evaluate net prospective paper performance and realistic capacity independently of subscription revenue. Record a negative result if pricing or costs absorb the predictive gains.

The dataset and model benchmark remain useful if no strategy passes. Prioritize products by evidence of repeat use, rights clearance, and operating cost.

## Appendix A. Exploratory postseason quarterback study

The initial in-memory analysis used five [SportsDataverse season files](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_pbp). Game counts reflect the files' contents, including mixed divisions. They do not establish complete FBS coverage.

| Season | Games | Play rows | Postseason games | Eligible team-seasons | Changes entering finale | Changes entering postseason | Mean points vs. listed spread for postseason changes |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2021 | 842 | 147,264 | 38 | 73 | 5 | 11 | −2.8 |
| 2022 | 861 | 149,445 | 42 | 81 | 9 | 9 | −7.2 |
| 2023 | 903 | 153,867 | 43 | 83 | 10 | 28 | −1.1 |
| 2024 | 946 | 163,543 | 48 | 84 | 4 | 19 | −8.0 |
| 2025 | 956 | 166,352 | 45 | 79 | 4 | 12 | −3.4 |
| **Total or pooled mean** | **4,508** | **780,471** | **216** | **400** | **32** | **79** | **−4.03** |

- Compare the same team's final two regular-season games and first postseason game. Identify the player with the most first-half pass attempts with a recorded passer ID in each game. Exclude missing leaders and ties. The rates were 32/400 (8.0%) entering the finale and 79/400 (19.75%) entering the postseason.
- Compute home performance as home final score minus away final score minus the file's `homeTeamSpread` using its margin convention. Reverse the sign for the away team. Verify sign, provider, and observation time independently before any price study.
- Across 207 distinct postseason games, the 79 changed team observations averaged −4.03 points relative to the supplied spread and 14.39 points of absolute error. The 321 unchanged observations averaged +0.80 and 11.44 respectively. Of the changed teams, 35 covered.
- Using first recorded passer instead gave 81 changes averaging roughly −3.0 points. The result depends on the proxy. Both proxies use information revealed during the game, including possible injuries, substitutions, or poor performance. Opposing observations can share the same game.
- The original analysis saved no script or immutable snapshot. Reproduce it against pinned files, audit missing timestamps and game order, and explain discrepancies. The spread observation time is unverified. These descriptive results establish neither a causal replacement effect nor an executable edge.
- The prospective R01 test must predict usage before kickoff, score that prediction separately, and measure whether adding predicted lineup scenarios improves a same-time game forecast. Actual usage belongs in the labels.
