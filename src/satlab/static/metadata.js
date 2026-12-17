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
