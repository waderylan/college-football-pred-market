"use strict";
window.MODEL_INFO = Object.fromEntries([
  ["league_mean","League mean","Predict the average home scoring margin from the training games."],
  ["elo","Elo + home field","Regress the margin on a running Elo difference and home advantage. This is the margin benchmark."],
  ["rolling5","Five-game form","Compare each team's average margin over its last five games and account for neutral sites."],
  ["linear","Team form + efficiency","Combine Elo, recent margins and unadjusted passing and rushing efficiency with ridge regression."],
  ["t01a","Bayesian team ratings","Update separate offensive and defensive estimates after each available result. Shrink uncertain teams toward league priors."],
  ["t01b","Adjusted efficiency","Add opponent-adjusted passing and rushing estimates and their interactions to Bayesian scoring ratings."],
  ["t01b_raw","Raw efficiency","Replace opponent-adjusted passing and rushing estimates with moving averages. Keep the same ridge model."],
  ["t01b_main","Adjusted · additive","Fit the adjusted ridge model without explicit passing and rushing interaction terms."],
  ["t01c","Adjusted · CatBoost","Fit boosted trees to adjusted team efficiency, scoring ratings and matchup interactions."],
  ["t01c_raw","Raw · CatBoost","Use the same tree budget with unadjusted efficiency features."],
  ["t01c_main","Adjusted · trees only","Remove explicit products and let boosted trees learn interactions directly."],
  ["t02","Graph + factors","Combine adjusted ratings, a regularized schedule network and a rank-three representation of team matchups."],
  ["t02_graph","Schedule graph","Add a schedule graph rating to the adjusted ridge model without matchup factors."],
  ["stack","Margin ensemble","Blend five models using normalized nonnegative weights learned from forward predictions in the last eligible training season."],
  ["d01_fixed_pace","Fixed pace","Use the training average number of possessions. All pace models use the same scoring-rate inputs to estimate regulation points."],
  ["d01_poisson_pace","Poisson pace","Estimate both teams’ combined possessions with a log-link count model using prior pace, scoring rates and game context."],
  ["d01_catboost_pace","Pace · CatBoost","Predict combined possession count with boosted trees. Compare the resulting regulation total distribution with fixed pace."],
  ["d02_field_empirical","Field position","Estimate eight drive outcome frequencies by starting field-position decile with one smoothing count per outcome."],
  ["d02_drive_logistic","Drive · logistic","Use start position, clock, score differential and prior team rates to estimate eight possible outcomes."],
  ["d02_drive_catboost","Drive · CatBoost","Use boosted trees on the same drive-start and prior team information as the logistic model."],
  ["carry","Recent leaders","Favor recent first-half passing leaders with smoothed probability for other candidates, including an unseen player."],
  ["passer_logistic","Passer usage","Predict the first-half attempts leader from past passing volume, recency and prior starts. Normalize across each team's candidates."],
  ["replacement_logistic","Replacement quality","Add shrunk yards per attempt, completion rates and a comparison with the alternative passers."],
  ["replacement_catboost","Passer · CatBoost","Use boosted trees to combine usage and replacement quality, including a candidate for unseen passers."]
].map(([id,label,description]) => [id,{label,description}]));

const modelPurpose = {
  league_mean:"Average home margin across all teams",
  elo:"Overall team strength and home advantage",
  rolling5:"Each team’s last five scoring margins",
  linear:"Team ratings, recent results and efficiency",
  t01a:"Separate offense and defense ratings",
  t01b:"Passing and rushing adjusted for opponents",
  t01b_raw:"Recent passing and rushing averages",
  t01b_main:"Adjusted passing and rushing added separately",
  t01c:"Trees that combine adjusted matchup stats",
  t01c_raw:"Trees using unadjusted team efficiency",
  t01c_main:"Trees using individual adjusted stats",
  t02:"Team strength, schedule and matchup patterns",
  t02_graph:"Team strength and common opponents",
  stack:"A weighted blend of five forecasts",
  d01_fixed_pace:"Average possessions across games",
  d01_poisson_pace:"Past pace, scoring rates and game context",
  d01_catboost_pace:"Trees combining pace and scoring patterns",
  d02_field_empirical:"Outcomes by starting field position",
  d02_drive_logistic:"Field position, time, score and team rates",
  d02_drive_catboost:"Trees combining drive and team stats",
  carry:"Who led recent games in attempts",
  passer_logistic:"Passing volume, recent games and starts",
  replacement_logistic:"Usage and efficiency versus other passers",
  replacement_catboost:"Trees comparing likely starters and backups"
};
for (const [id,purpose] of Object.entries(modelPurpose)) {
  if (window.MODEL_INFO[id]) window.MODEL_INFO[id].purpose = purpose;
}

window.FEATURE_INFO = {
  home_field:["Home-field advantage","Indicator: 1 for a home site, 0 for a neutral site."],
  elo_margin:["Elo rating difference","Home minus away team Elo rating, divided by 20."],
  rolling5_margin:["Recent scoring margin difference","Difference between the teams’ average scoring margins over their last five games (points)."],
  bayes_home_points:["Expected home points (ratings)","Estimated home scoring from team offense and opposing defense ratings (points)."],
  bayes_away_points:["Expected away points (ratings)","Estimated away scoring from team offense and opposing defense ratings (points)."],
  bayes_margin:["Expected scoring margin (ratings)","Expected home points minus expected away points."],
  graph_margin:["Schedule-based margin","Margin estimated from past results across the schedule network."],
  matrix_factor_margin:["Matchup-based margin","Margin estimated from a low-rank model of past matchups."],
  neutral:["Neutral site","Indicator for a game played at a neutral site."],
  interconference:["Different conferences","Indicator that teams come from different conferences."],
  field_position:["Starting field position","Yards from the offense’s own goal line at the start of the drive."],
  field_bucket:["Starting field-position band","Ten-yard band of the starting field position, counted from the offense’s own goal line."],
  period:["Starting quarter","Quarter at the start of the drive."],
  game_seconds_remaining:["Game time remaining","Seconds left in regulation at the start of the drive."],
  home_on_offense:["Home team on offense","Indicator that the home team starts the drive on offense."],
  offense_lead:["Offense scoring lead","Offense score minus opponent score at drive start (points)."],
  carry_probability:["Recent-leader probability","Baseline probability based on past first-half passing leaders."],
  unknown_candidate:["Previously unseen passer","Indicator for the candidate representing passers outside the known history."],
  first_half_attempt_share:["First-half attempt share","Candidate’s share of past team first-half passing attempts (0–1)."],
  prior_attempts:["Prior first-half attempts","Count of the candidate’s first-half passing attempts in the available history."],
  recent_primary_count:["Previous games as leading passer","Count of games in the history in which the candidate led first-half attempts."],
  days_since_attempt:["Days since last pass attempt","Elapsed days since the candidate’s last recorded attempt, or the configured age limit."],
  observed_team_games:["Team games in history","Number of observed team games in the player-history window."],
  yards_per_attempt_shrunk:["Estimated yards per attempt","Candidate’s prior passing yards per attempt, smoothed towards a league prior."],
  completion_rate_shrunk:["Estimated completion rate","Candidate’s prior completion rate, smoothed towards a league prior (0–1)."],
  replacement_yards_per_attempt:["Other passers’ yards per attempt","Weighted average estimated yards per attempt of other candidates."],
  replacement_completion_rate:["Other passers’ completion rate","Weighted average estimated completion rate of other candidates (0–1)."],
  yards_per_attempt_above_replacement:["Yards per attempt above other passers","Candidate’s estimated yards per attempt minus the weighted estimate for alternatives."]
};
for (const side of ["home","away"]) {
  const team=side==="home"?"Home":"Away";
  for(const [family,description] of [["raw","Recent offensive and opposing defensive moving averages"],["adjusted","Opponent-adjusted offensive and defensive ratings"]]) {
    const title=family==="raw"?"Raw":"Adjusted";
    window.FEATURE_INFO[`${family}_pass_${side}`]=[`${team} ${title.toLowerCase()} passing efficiency`,`${description} for passing (yards per attempt).`];
    window.FEATURE_INFO[`${family}_rush_${side}`]=[`${team} ${title.toLowerCase()} rushing efficiency`,`${description} for rushing (yards per attempt).`];
    window.FEATURE_INFO[`${family}_pass_rush_${side}`]=[`${team} ${title.toLowerCase()} passing × rushing`,`Product of passing and rushing efficiency deviations from their respective priors.`];
  }
}
for(const [side,title] of [["home","Home"],["away","Away"],["offense","Offense"],["defense","Opponent"]]) {
  window.FEATURE_INFO[`${side}_prior_pace`]=[`${title} prior game pace`,"Average combined possessions per regulation game in the available history."];
  window.FEATURE_INFO[`${side}_points_per_drive`]=[`${title} points per drive`,"Average regulation points scored per offensive drive in the available history."];
  window.FEATURE_INFO[`${side}_allowed_per_drive`]=[`${title} points allowed per drive`,"Average regulation points allowed per defensive drive in the available history."];
  window.FEATURE_INFO[`${side}_prior_games`]=[`${title} prior games`,"Count of complete regulation games in the available history."];
}
window.featureLabel = key => window.FEATURE_INFO[key]?.[0] || key.replaceAll("_"," ");
