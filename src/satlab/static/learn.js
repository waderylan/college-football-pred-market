"use strict";

// Learn tab: one lesson per model family, with demos that use saved coefficients
// and score tables read from the same catalogs as the Models tab.
window.SatlabLearn = async (pane, api, meta) => {
  const esc = v => String(v ?? "—").replace(/[&<>"']/g, c =>
    ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"})[c]);
  const num = (v, d=3) => Number.isFinite(v) ? Number(v).toFixed(d) : "—";
  const pct = v => Number.isFinite(v) ? (100*v).toFixed(1)+"%" : "—";
  const sigmoid = z => 1/(1+Math.exp(-z));
  const erf = x => { // Abramowitz-Stegun 7.1.26
    const t = 1/(1+0.3275911*Math.abs(x));
    const y = 1-(((((1.061405429*t-1.453152027)*t)+1.421413741)*t-0.284496736)*t+0.254829592)*t*Math.exp(-x*x);
    return x >= 0 ? y : -y;
  };
  const phi = z => 0.5*(1+erf(z/Math.SQRT2));
  const table = (head, rows) => rows.length ? `<div class="scroll" tabindex="0"><table><thead><tr>${
    head.map(h=>`<th>${esc(h)}</th>`).join("")}</tr></thead><tbody>${
    rows.map(r=>`<tr>${r.map(c=>`<td>${c}</td>`).join("")}</tr>`).join("")}</tbody></table></div>` : "";
  const done = new Set(JSON.parse(localStorage.getItem("satlabLearnDone") || "[]"));
  const save = () => localStorage.setItem("satlabLearnDone", JSON.stringify([...done]));

  let data = {batch2:null, batch3:null, states:{}}, dataError = "";
  try { data = await api("learn"); } catch (e) { dataError = e.message; }
  const zoo = window.ZOO;

  // ---------- Score tables ----------
  const label = m => window.MODEL_INFO?.[m]?.label || ({
    state_mlp:"Game-state network", play_lstm:"Recent plays (LSTM)", win_transformer:"Win chance Transformer",
    multitask_transformer:"Multi-task Transformer", calibrated_ensemble:"Calibrated blend",
    prior_logistic:"Pre-snap logistic", historical_play_rates:"Historical play rates", catboost:"Game-state CatBoost",
    fixed_pace:"Fixed pace", possession_survival:"Possession survival", bayesian_online:"Bayesian scoring updates",
    r02_team_neural:"Team history network", r02_cross_history:"Prior teams network", r02_player_embedding:"Player identity network",
    line_logistic:"Line-informed logistic", line_residual_trees:"Line logistic + tree corrections",
    joint_simulator:"Joint score simulator", normal:"Normal approximation", cover_bias:"Cover bias model", constant:"Constant cover rate"
  })[m] || m;

  function batch1Scores(task, models) {
    if (!zoo?.runs) return `<p class="learn-note">Batch 1 scores load from catalog.js. Start the local server to see them.</p>`;
    const metric = zoo.tasks[task].primary, lower = zoo.metrics[metric]?.lower !== false;
    const runs = zoo.runs.filter(r => r.task === task && r.pool === "full" && models.includes(r.model));
    const seasons = [...new Set(runs.map(r => r.season))].sort();
    const rows = models.filter(m => runs.some(r => r.model === m)).map(m => {
      const own = runs.filter(r => r.model === m);
      const kept = own.filter(r => !r.stress);
      const mean = kept.reduce((s,r)=>s+r.metrics[metric],0)/kept.length;
      return {m, mean, cells: seasons.map(s => num(own.find(r=>r.season===s)?.metrics[metric], 3))};
    }).sort((a,b)=> lower ? a.mean-b.mean : b.mean-a.mean);
    return `<p class="learn-note">${esc(zoo.metrics[metric]?.label)} on held-out seasons (${lower?"lower":"higher"} is better). The average leaves out the 2020 stress season. The baseline is ${esc(label(zoo.tasks[task].baseline))}.</p>` +
      table(["Model","Average",...seasons.map(s=>s===2020?"2020*":String(s))],
        rows.map((r,i)=>[`${i===0?'<b class="learn-best">Best</b> ':""}${esc(label(r.m))}`, `<b>${num(r.mean,3)}</b>`, ...r.cells]));
  }

  function batch2Scores(task, models, metric="log_loss") {
    if (!data.batch2) return `<p class="learn-note">Batch 2 results are not saved in this workspace.</p>`;
    const rows = data.batch2.summary.filter(r => r.task === task && (r.pool ?? "full") === "full" && models.includes(r.model)
      && Number.isFinite(r.metrics[metric])).sort((a,b)=>a.metrics[metric]-b.metrics[metric]);
    return `<p class="learn-note">${metric==="log_loss"?"Win chance log loss":metric.replaceAll("_"," ")} averaged over held-out seasons ${esc((rows[0]?.seasons||[]).join(", "))} (lower is better).</p>` +
      table(["Model", metric.replaceAll("_"," "), "Accuracy", "Calibration error"],
        rows.map((r,i)=>[`${i===0?'<b class="learn-best">Best</b> ':""}${esc(label(r.model))}`, `<b>${num(r.metrics[metric],4)}</b>`,
          pct(r.metrics.accuracy), num(r.metrics.ece,3)]));
  }

  const ci = c => Array.isArray(c) ? `${num(c[0],4)} to ${num(c[1],4)}` : "—";
  const significant = c => Array.isArray(c) && (c[0] > 0 || c[1] < 0);
  const missing3 = `<p class="learn-note">Batch 3 results are not saved yet. Run <code>python -m satlab.domains.cfb.batch3 publish</code>.</p>`;

  function batch3InGame() {
    if (!data.batch3) return missing3;
    const runs = data.batch3.runs.filter(r => r.task === "in_game_line");
    const models = [...new Set(runs.map(r=>r.model))];
    const seasons = [...new Set(runs.map(r=>r.season))].sort();
    const rows = models.map(m => {
      const own = runs.filter(r=>r.model===m), kept = own.filter(r=>!r.stress);
      return {m, mean: kept.reduce((s,r)=>s+r.metrics.log_loss,0)/kept.length,
        gain: kept.reduce((s,r)=>s+r.gain_vs_calibrated_ensemble,0)/kept.length,
        cells: seasons.map(s=>{ const r = own.find(x=>x.season===s);
          return r ? `${num(r.metrics.log_loss,4)}${!r.control && significant(r.ci_vs_calibrated_ensemble)?(r.gain_vs_calibrated_ensemble>0?" ▲":" ▼"):""}` : "—"; })};
    }).sort((a,b)=>a.mean-b.mean);
    return `<p class="learn-note">Win chance log loss on every pre-snap state of games that have an archived spread. Batch 2 models are scored again on exactly the same plays. ▲ or ▼ marks a season where the 95% week-block interval against the calibrated blend excludes zero.</p>` +
      table(["Model","Average","Gain vs blend",...seasons.map(s=>s===2020?"2020*":String(s))],
        rows.map((r,i)=>[`${i===0?'<b class="learn-best">Best</b> ':""}${esc(label(r.m))}`, `<b>${num(r.mean,4)}</b>`, num(r.gain,4), ...r.cells]));
  }

  function batch3Scores() {
    if (!data.batch3) return missing3;
    const rows = data.batch3.summary.filter(r => r.task === "score_distribution");
    const families = [...new Set(rows.map(r=>r.outcome))];
    const names = {win:"Winner",cover:"Cover the spread",alt_spread:"Alternate spreads (±3 to ±14)",alt_total:"Totals (±0 to ±14)",
      half_winner:"First-half winner",half_spread:"First-half spread",quarter_winner:"Quarter winners"};
    const runs = data.batch3.runs.filter(r=>r.task==="score_distribution" && !r.stress);
    return `<p class="learn-note">Log loss per contract type, averaged over the seven held-out seasons (lower is better). "Wins" counts seasons where the simulator's 95% interval beats the normal approximation; "Losses" counts seasons where it trails.</p>` +
      table(["Contract","Simulator","Normal","Wins","Losses"], families.map(f => {
        const sim = rows.find(r=>r.outcome===f && r.model==="joint_simulator"), nor = rows.find(r=>r.outcome===f && r.model==="normal");
        const per = runs.map(r=>r.families[f]).filter(Boolean);
        return [esc(names[f]||f), `<b>${num(sim?.log_loss,4)}</b>`, num(nor?.log_loss,4),
          per.filter(v=>v.ci[0]>0).length, per.filter(v=>v.ci[1]<0).length];
      }));
  }

  function coverScores() {
    if (!data.batch3) return missing3;
    const runs = data.batch3.runs.filter(r=>r.task==="cover_bias").sort((a,b)=>a.season-b.season);
    const bias = data.batch3.market_bias;
    const buckets = Object.entries(bias.cover_rates).map(([k,v])=>[esc(k.replaceAll("_"," ")), v.games.toLocaleString(), pct(v.favorite_cover_rate), "± "+pct(1.96*v.standard_error)]);
    const coef = Object.entries(bias.standardized_coefficients).sort((a,b)=>Math.abs(b[1])-Math.abs(a[1]))
      .map(([k,v])=>[esc(k.replaceAll("_"," ")), num(v,3), v>0?"Favorite covers more":"Underdog covers more"]);
    return `<h4>Held-out seasons</h4>` + table(["Season","Games","Favorite cover rate","Model log loss","Constant log loss","Gain","95% interval"],
        runs.map(r=>[r.season===2020?"2020*":r.season, r.eval_games, pct(r.favorite_cover_rate), num(r.metrics.log_loss,4), num(r.constant_log_loss,4), num(r.gain,4), ci(r.ci)])) +
      `<h4>Favorite cover rate by situation, 2004–2025</h4>` + table(["Situation","Games","Favorite covered","95% margin"], buckets) +
      `<h4>Fitted coefficients (standardized)</h4>` + table(["Input","Coefficient","Direction"], coef);
  }

  function marketScores() {
    if (!data.batch3) return missing3;
    const p = data.batch3.market_bias.polymarket_2026;
    if (!p?.games) return `<p class="learn-note">No 2026 Polymarket games could be matched.</p>`;
    return `<p class="learn-note">${p.games} games from 2026. Polymarket uses the last mark within six hours before kickoff; the spread is converted with P(home win) = σ(${num(p.line_probability.intercept,3)} + ${num(p.line_probability.slope_per_point,4)} × spread), fitted on 2004–2025.</p>` +
      table(["Forecast","Log loss","Gain vs Polymarket","95% interval"], Object.entries(p.models).map(([m,v])=>[esc(m.replaceAll("_"," ")), num(v.metrics.log_loss,4), num(v.gain_vs_polymarket,4), ci(v.ci)])) +
      `<h4>Are Polymarket favorites priced right?</h4>` +
      table(["Favorite price","Games","Average price","Favorite won"], p.favorite_calibration.map(b=>[`${b.favorite_price[0]*100}–${b.favorite_price[1]*100}¢`, b.games, pct(b.mean_price), pct(b.favorite_win_rate)])) +
      `<p class="learn-note">Polymarket minus spread probability for the favorite: ${num(100*p.polymarket_minus_line_for_favorite.high_brand_favorites,2)} points for big-stadium favorites, ${num(100*p.polymarket_minus_line_for_favorite.other_favorites,2)} for the rest.</p>`;
  }

  // ---------- Demos ----------
  const slider = (id, text, min, max, step, value, unit="") =>
    `<label class="learn-slider">${esc(text)} <output id="${id}Out">${value}${unit}</output><input type="range" id="${id}" min="${min}" max="${max}" step="${step}" value="${value}"></label>`;
  const val = (root, id) => Number(root.querySelector("#"+id).value);
  const bind = (root, ids, update, units={}) => {
    for (const id of ids) root.querySelector("#"+id).addEventListener("input", () => {
      const out = root.querySelector("#"+id+"Out"); if (out) out.textContent = root.querySelector("#"+id).value + (units[id] ?? "");
      update();
    });
    update();
  };
  const bars = rows => `<div class="learn-bars">${rows.map(([name,p,tone])=>`<div><span>${esc(name)}</span><div><b class="${tone||""}" style="width:${Math.max(0,Math.min(100,100*p))}%"></b></div><strong>${pct(p)}</strong></div>`).join("")}</div>`;

  const demos = {
    logloss(root) {
      root.innerHTML = `<div class="learn-demo-grid"><div>${slider("llP","Forecast chance the home team wins",1,99,1,70,"%")}
        <p class="learn-note">Log loss = −ln(p) if the home team wins, −ln(1−p) if it loses. Brier = (p − outcome)².</p></div><div id="llOut"></div></div>`;
      bind(root, ["llP"], () => {
        const p = val(root,"llP")/100;
        root.querySelector("#llOut").innerHTML = table(["If…","Log loss","Brier"],[
          ["Home team wins", num(-Math.log(p),3), num((1-p)**2,3)],
          ["Home team loses", num(-Math.log(1-p),3), num(p**2,3)],
          ["Always say 50%", "0.693", "0.250"]]) +
          `<p class="learn-note">A forecast is graded on many games. Calling 99% and being wrong costs ${num(-Math.log(0.01),2)}, as much as ${Math.round(-Math.log(0.01)/-Math.log(0.9))} confident correct calls at 90% earn back.</p>`;
      }, {llP:"%"});
    },
    elo(root) {
      root.innerHTML = `<div class="learn-demo-grid"><div>${slider("eloH","Home team Elo",1100,2100,10,1600)}${slider("eloA","Away team Elo",1100,2100,10,1500)}
        <label class="learn-check"><input type="checkbox" id="eloN"> Neutral site</label>${slider("eloM","Final margin (home − away)",-42,42,1,7)}</div><div id="eloOut"></div></div>`;
      const update = () => {
        const h = val(root,"eloH"), a = val(root,"eloA"), m = val(root,"eloM"), neutral = root.querySelector("#eloN").checked;
        const home = neutral ? 0 : 2.5;
        const expected = 1/(1+10**(-(h-a+home*20)/400));
        const actual = (1 + (m>0) - (m<0))/2;
        const change = 24*(actual-expected)*Math.min(2.5, 1+Math.abs(m)/35);
        root.querySelector("#eloOut").innerHTML = bars([["Home win chance", expected], ["Away win chance", 1-expected, "alt"]]) +
          table(["Step","Value"],[["Rating gap + home field", `${h-a} + ${home*20} = ${h-a+home*20} Elo`],
            ["Points equivalent (÷ 20)", num((h-a+home*20)/20,1)+" pts"],
            ["Result score (win 1, tie ½, loss 0)", actual],
            ["Margin multiplier min(2.5, 1 + |m|/35)", num(Math.min(2.5,1+Math.abs(m)/35),2)],
            ["Home rating change 24 × (result − expected) × multiplier", (change>=0?"+":"")+num(change,1)]]);
      };
      root.querySelector("#eloN").addEventListener("change", update);
      bind(root, ["eloH","eloA","eloM"], update);
    },
    spread(root) {
      const fit = data.batch3?.market_bias?.polymarket_2026?.line_probability;
      const sd = data.states.joint_simulator?.normal_sd?.margin ?? 15.5;
      const a = fit?.intercept ?? -0.018, b = fit?.slope_per_point ?? 0.118;
      root.innerHTML = `<div class="learn-demo-grid"><div>${slider("spLine","Closing spread (positive = home favored)",-35,35,0.5,7," pts")}
        <p class="learn-note">${fit?"Coefficients fitted on 2004–2025 games.":"Showing typical coefficients; publish Batch 3 for fitted ones."} Margin spread around the line: σ = ${num(sd,1)} points.</p></div><div id="spOut"></div></div>`;
      bind(root, ["spLine"], () => {
        const line = val(root,"spLine");
        const logistic = sigmoid(a + b*line), normal = phi(line/sd);
        root.querySelector("#spOut").innerHTML = bars([["Logistic fit", logistic], ["Normal: Φ(spread ÷ σ)", normal, "alt"]]) +
          `<p class="learn-note">A ${Math.abs(line)}-point favorite wins about ${pct(Math.max(logistic,1-logistic))} of the time. Each point of spread is worth roughly ${num(100*b*logistic*(1-logistic),1)} percentage points of win chance here.</p>`;
      }, {spLine:" pts"});
    },
    ingame(root) {
      const prior = data.states.prior_logistic, line = data.states.line_logistic;
      if (!prior) { root.innerHTML = `<p class="learn-note">Needs saved Batch 2 models.</p>`; return; }
      root.innerHTML = `<div class="learn-demo-grid"><div>
        ${slider("igLead","Home lead (points)",-28,28,1,-3," pts")}${slider("igMin","Minutes left",0,60,0.5,8," min")}
        ${slider("igElo","Pregame Elo edge for home (points)",-30,30,0.5,3," pts")}${slider("igLine","Closing spread (positive = home favored)",-35,35,0.5,10," pts")}
        ${slider("igYds","Yards to the end zone",1,99,1,45," yds")}
        <div class="row"><label>Ball<select id="igPos"><option value="1">Home</option><option value="-1">Away</option></select></label>
        <label>Down<select id="igDown"><option>1</option><option>2</option><option>3</option><option>4</option></select></label>
        <label>To go<input id="igDist" type="number" min="1" max="30" value="10"></label>
        <label class="learn-check"><input type="checkbox" id="igNeutral"> Neutral site</label></div></div>
        <div><div id="igOut"></div><svg id="igCurve" viewBox="0 0 400 180" class="learn-curve" role="img" aria-label="Home win chance as the clock runs"></svg>
        <p class="learn-note">Curve: home win chance if this lead and field position stay frozen as the clock runs down. Solid = pre-snap logistic, dashed = with the spread.</p></div></div>`;
      const features = (minutes) => {
        const R = minutes*60, lead = val(root,"igLead"), pos = Number(root.querySelector("#igPos").value);
        const down = Number(root.querySelector("#igDown").value), dist = Math.min(30, Math.max(1, Number(root.querySelector("#igDist").value)||10));
        const time = R/3600, spread = val(root,"igLine");
        return {lead_pressure: lead/Math.sqrt((R+90)/60), lead_linear: lead/14, elo_remaining: val(root,"igElo")/10*Math.sqrt(time),
          home_field: root.querySelector("#igNeutral").checked ? 0 : 1, time, possession: pos,
          field: pos*(50-val(root,"igYds"))/50, distance: pos*dist/10, down2: pos*(down===2), down3: pos*(down===3), down4: pos*(down===4),
          line_remaining: spread/10*Math.sqrt(time), line_time: spread*time/14};
      };
      const predict = (state, x) => {
        const w = Array.isArray(state.weights[0]) ? state.weights[0] : state.weights;
        const b = Array.isArray(state.intercept) ? state.intercept[0] : state.intercept;
        return sigmoid(state.columns.reduce((z,c,i)=> z + w[i]*(state.means ? (x[c]-state.means[i])/state.scales[i] : x[c]), b));
      };
      const update = () => {
        const x = features(val(root,"igMin"));
        const p1 = predict(prior, x), p2 = line ? predict(line, x) : NaN;
        const contrib = prior.columns.map((c,i)=>[c, prior.weights[i]*x[c]]).sort((a,b)=>Math.abs(b[1])-Math.abs(a[1])).slice(0,5);
        root.querySelector("#igOut").innerHTML = bars([["Pre-snap logistic (Batch 2)", p1], ...(line?[["Line-informed logistic (Batch 3)", p2, "alt"]]:[])]) +
          table(["Biggest pushes in the Batch 2 model","Log-odds"], contrib.map(([c,v])=>[esc(window.featureLabel?.(c) ?? c.replaceAll("_"," ")), (v>=0?"+":"")+num(v,2)]));
        const pts = (state, dash) => { const path = [];
          for (let m = 60; m >= 0; m -= 1) { const p = predict(state, features(m)); path.push(`${(60-m)/60*380+10},${170-p*160}`); }
          return `<polyline points="${path.join(" ")}" fill="none" stroke="${dash?"#ed4926":"#205dd7"}" stroke-width="2.5" ${dash?'stroke-dasharray="6 4"':""}/>`; };
        const now = (60-val(root,"igMin"))/60*380+10;
        root.querySelector("#igCurve").innerHTML = `<line x1="10" x2="390" y1="90" y2="90" stroke="#c9d1dc" stroke-dasharray="3 3"/>
          <line x1="${now}" x2="${now}" y1="10" y2="170" stroke="#9aa5b4"/>${pts(prior,false)}${line?pts(line,true):""}
          <text x="10" y="8" font-size="10" fill="#586475">100%</text><text x="10" y="178" font-size="10" fill="#586475">kickoff</text><text x="352" y="178" font-size="10" fill="#586475">final</text>`;
      };
      for (const id of ["igPos","igDown","igDist","igNeutral"]) root.querySelector("#"+id).addEventListener("input", update);
      bind(root, ["igLead","igMin","igElo","igLine","igYds"], update, {igLead:" pts",igMin:" min",igElo:" pts",igLine:" pts",igYds:" yds"});
    },
    simulator(root) {
      const s = data.states.joint_simulator;
      const params = s?.parameters ?? {touchdown_share:0.75, drives:14, pace_shape:48, margin_shock:4};
      const fractions = s?.quarter_fractions ?? [0.23,0.28,0.22,0.27];
      root.innerHTML = `<div class="learn-demo-grid"><div>${slider("smLine","Spread (positive = home favored)",-28,28,0.5,7," pts")}${slider("smTotal","Expected total points",30,80,0.5,54," pts")}
        ${slider("smShare","Share of points from touchdowns",0.5,0.95,0.05,params.touchdown_share)}${slider("smDrives","Scoring chances per team",8,16,1,params.drives)}
        ${slider("smShock","Game-level margin shock σ",0,14,1,params.margin_shock," pts")}
        <button class="primary" id="smRun">Simulate 4,000 games</button>
        <p class="learn-note">${s?`Starting values were tuned on ${s.tuning_season}.`:"Publish Batch 3 to load tuned values."} Quarter split of scoring: ${fractions.map(pct).join(", ")}.</p></div><div id="smOut"></div></div>`;
      const run = () => {
        let seed = 7; const rand = () => { seed |= 0; seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed);
          t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
        const normal = () => Math.sqrt(-2*Math.log(rand()||1e-12))*Math.cos(2*Math.PI*rand());
        const gamma = k => { const d = k-1/3, c = 1/Math.sqrt(9*d); for (;;) { let x, v; do { x = normal(); v = 1+c*x; } while (v <= 0);
          v = v*v*v; const u = rand(); if (Math.log(u) < 0.5*x*x + d - d*v + d*Math.log(v)) return d*v; } };
        const poisson = l => { const L = Math.exp(-l); let k = 0, p = 1; do { k++; p *= rand(); } while (p > L); return k-1; };
        const binom = (n,p) => { let c = 0; for (let i = 0; i < n; i++) if (rand() < p) c++; return c; };
        const line = val(root,"smLine"), total = val(root,"smTotal"), share = val(root,"smShare"), drives = val(root,"smDrives"), shockSd = val(root,"smShock");
        const ot = s?.overtime_weights ? s.overtime_weights.flatMap((w,m)=>Array(w).fill(m)).filter(m=>m>0) : [3,7,6,8];
        const margins = [], totals = []; let half = 0, halfTie = 0;
        for (let g = 0; g < 4000; g++) {
          const pace = gamma(params.pace_shape)/params.pace_shape, shock = normal()*shockSd;
          const score = {}, firstHalf = {};
          for (const [side, sign] of [["h",1],["a",-1]]) {
            const mean = Math.max(total + sign*line + sign*shock, 1)/2, perDrive = mean/drives;
            const td = Math.min(share*perDrive/7, 0.9), fg = Math.max(0, Math.min((1-share)*perDrive/3, 0.95-td));
            score[side] = 0; firstHalf[side] = 0;
            fractions.forEach((f,q) => { const n = poisson(drives*pace*f), t = binom(n, td), k = binom(n-t, fg/Math.max(1-td,1e-9));
              score[side] += 7*t+3*k; if (q < 2) firstHalf[side] += 7*t+3*k; });
          }
          let m = score.h - score.a;
          if (m === 0) m = ot[Math.floor(rand()*ot.length)] * (rand() < 0.5 ? -1 : 1);
          margins.push(m); totals.push(score.h + score.a);
          if (firstHalf.h > firstHalf.a) half++; if (firstHalf.h === firstHalf.a) halfTie++;
        }
        const mean = a => a.reduce((x,y)=>x+y,0)/a.length;
        const win = mean(margins.map(m=>m>0)), cover = mean(margins.map(m=>m>line)), over = mean(totals.map(t=>t>total));
        const sd = Math.sqrt(mean(margins.map(m=>(m-mean(margins))**2)));
        const lo = -45, hi = 45, counts = Array(hi-lo+1).fill(0);
        for (const m of margins) if (m >= lo && m <= hi) counts[m-lo]++;
        const peak = Math.max(...counts);
        const hist = counts.map((c,i)=>`<rect x="${i*(400/counts.length)}" y="${150-140*c/peak}" width="${400/counts.length-0.5}" height="${140*c/peak}" fill="${[3,7,10,14].includes(Math.abs(i+lo))?"#ed4926":"#205dd7"}"/>`).join("");
        root.querySelector("#smOut").innerHTML = bars([["Home wins", win], ["Home covers the spread", cover, "alt"], ["Over the total", over], ["Home leads at half", half/4000]]) +
          `<svg viewBox="0 0 400 165" class="learn-curve" role="img" aria-label="Simulated home margin distribution">${hist}<line x1="${(line-lo)*(400/counts.length)}" x2="${(line-lo)*(400/counts.length)}" y1="0" y2="150" stroke="#18202c" stroke-dasharray="4 3"/>
          <text x="0" y="163" font-size="10" fill="#586475">−45</text><text x="195" y="163" font-size="10" fill="#586475">0</text><text x="378" y="163" font-size="10" fill="#586475">+45</text></svg>
          <p class="learn-note">Final home margin across 4,000 simulated games. Red bars are 3, 7, 10 and 14 points, the margins football scoring makes common. Margin σ = ${num(sd,1)} points; first half ends tied in ${pct(halfTie/4000)} of games.</p>`;
      };
      root.querySelector("#smRun").addEventListener("click", run);
      bind(root, ["smLine","smTotal","smShare","smDrives","smShock"], () => {}, {smLine:" pts",smTotal:" pts",smShock:" pts"});
      run();
    },
    blend(root) {
      root.innerHTML = `<div class="learn-demo-grid"><div>${slider("blA","Model A says",1,99,1,80,"%")}${slider("blB","Model B says",1,99,1,60,"%")}
        ${slider("blW","Weight on A",0,1,0.05,0.5)}${slider("blS","Calibration slope",0.5,2,0.05,1.1)}</div><div id="blOut"></div></div>`;
      bind(root, ["blA","blB","blW","blS"], () => {
        const a = val(root,"blA")/100, b = val(root,"blB")/100, w = val(root,"blW"), s = val(root,"blS");
        const mix = w*a + (1-w)*b, out = sigmoid(s*Math.log(mix/(1-mix)));
        root.querySelector("#blOut").innerHTML = bars([["Weighted average", mix], ["After calibration", out, "alt"]]) +
          `<p class="learn-note">Slope above 1 pushes forecasts away from 50% when the blend is too timid; below 1 pulls them in when it is overconfident. Weights and slope are fitted on the last training season, never on the test season.</p>`;
      }, {blA:"%",blB:"%"});
    }
  };

  // ---------- Lessons ----------
  const M = window.MODEL_INFO || {};
  const lessons = [
    {id:"testing", group:"Foundations", title:"How every model is tested",
      what:"The rules that make the scores trustworthy.",
      body:`<p>Every model is trained on earlier seasons and scored on a season it never saw. Pregame models are tested on 2007, 2010, 2013, 2016, 2019, 2022 and 2025; in-game models on 2010, 2016, 2022 and 2025. 2020 is scored separately as a stress test because of the short, conference-only COVID season.</p>
        <p>Each model is compared with a <b>baseline</b>, a simpler model for the same task. <b>Gain</b> is the baseline's error minus the model's error, so a positive gain means the model did better.</p>
        <p>The 95% interval comes from a <b>week-block bootstrap</b>: whole weeks of games are resampled thousands of times. Games in one week share weather, injuries and news, so resampling single games would make the interval too narrow. If the interval excludes zero, the gain probably isn't luck.</p>`,
      takeaways:["Training data always ends before the test season starts.","A positive gain whose interval excludes zero is a real improvement.","2020 is reported but left out of the averages."],
      quiz:{q:"A model's gain is +0.004 with a 95% interval of −0.002 to +0.010. What should you conclude?", options:["It is clearly better than the baseline","It may be no better than the baseline","It is worse than the baseline"], answer:1, why:"The interval includes zero, so the improvement could be noise."}},
    {id:"scoring", group:"Foundations", title:"Scoring a forecast", demo:"logloss",
      what:"Log loss, Brier score, MAE, CRPS and calibration.",
      body:`<p><b>Log loss</b> grades a probability. Saying 90% and being right costs 0.105; saying 90% and being wrong costs 2.303. It punishes confident mistakes hard, which is what matters when you bet on prices.</p>
        <p><b>Brier score</b> is the squared gap between the probability and what happened. <b>MAE</b> (mean absolute error) grades a number like a point margin: being off by 10 points counts 10. <b>CRPS</b> grades a whole predicted distribution; for a single number it reduces to MAE.</p>
        <p><b>Calibration</b> asks whether 70% forecasts happen about 70% of the time. Calibration error (ECE) is the average gap across probability bins.</p>`,
      takeaways:["Always saying 50% scores a log loss of 0.693.","Log loss rewards honest uncertainty.","A model can be accurate on average yet badly calibrated."],
      quiz:{q:"Which forecast has the worst log loss?", options:["60% on a team that wins","60% on a team that loses","95% on a team that loses"], answer:2, why:"−ln(0.05) = 3.0, far worse than −ln(0.4) = 0.92."}},
    {id:"families", group:"Foundations", title:"The model families used here",
      what:"Linear models, trees, neural networks, simulators and blends.",
      body:`<p><b>Ridge and logistic regression</b> add up inputs times weights. Ridge predicts a number; logistic turns the sum into a probability with the S-shaped function σ(z) = 1/(1+e<sup>−z</sup>). Both shrink weights toward zero so noisy inputs can't dominate.</p>
        <p><b>CatBoost</b> builds hundreds of small decision trees, each one fixing the errors of the trees before it. Trees find interactions (a 3rd-and-long late in a close game) without being told about them.</p>
        <p><b>Neural networks</b> (MLP, LSTM, Transformer) learn their own features. The LSTM and Transformers read the last 12 plays in order, so they can notice momentum or tempo.</p>
        <p><b>Simulators</b> describe how points happen and run the game thousands of times. <b>Ensembles</b> average several models and then recalibrate the result.</p>`,
      takeaways:["Simple models with good inputs often match complex ones.","Trees and nets need more data to beat a well-built logistic model.","Every family here is scored the same way, on the same held-out games."],
      quiz:{q:"Why do ridge and logistic models shrink weights?", options:["To train faster","So noisy inputs can't swing predictions","To make every input matter equally"], answer:1, why:"Shrinkage (regularization) trades a little bias for much less variance."}},

    {id:"league_mean", group:"Batch 1 · Pregame margin", title:"League average", models:["league_mean","elo"], task:"margin",
      what:M.league_mean?.description, body:`<p>Predict the same home margin for every game: the average from the training seasons. It knows nothing about the teams. It exists so every other model has a floor to beat.</p>`,
      takeaways:["Off by about 16.6 points per game on average.","Any useful model has to beat this easily."],
      quiz:{q:"What does the league-average model know about Alabama vs. a small FCS school?", options:["Alabama is much stronger","Only that the home team usually wins by a few points","Nothing at all"], answer:1, why:"It predicts the same average home margin for every game."}},
    {id:"elo", group:"Batch 1 · Pregame margin", title:"Elo ratings", demo:"elo", task:"margin", models:["elo","league_mean","rolling5"],
      what:M.elo?.description,
      body:`<p>Every team carries one number. Before a game, the rating gap plus a 2.5-point home edge (50 Elo) becomes an expected win chance: 1/(1+10<sup>−gap/400</sup>). After the game, the winner takes points from the loser. Upsets move ratings more than expected wins, and blowouts move them more than close games, capped at 2.5×.</p>
        <p>The model then regresses the margin on the rating gap. Every 20 Elo is worth about one point of margin. Elo is the baseline for the margin task.</p>`,
      takeaways:["Ratings move by 24 × (result − expected) × a margin multiplier.","It uses only scores, no box-score stats.","Every pregame model is judged by its gain over Elo."],
      quiz:{q:"A heavy favorite wins by 3. What happens to its Elo?", options:["Rises a lot","Rises a little","Falls"], answer:1, why:"It won, so the change is positive, but it was expected to win, so (1 − expected) is small."}},
    {id:"rolling5", group:"Batch 1 · Pregame margin", title:"Five-game form", task:"margin", models:["rolling5","elo"],
      what:M.rolling5?.description, body:`<p>Compare each team's average margin over its last five games. It reacts quickly but ignores who those games were against: beating three weak teams looks the same as beating three good ones. It loses to Elo, which is a useful lesson. Recent results without schedule strength are a noisy signal.</p>`,
      takeaways:["Short windows are noisy.","Schedule strength matters more than recency here."],
      quiz:{q:"Why does five-game form lose to Elo?", options:["Five games is too much history","It ignores opponent strength","It uses box-score stats"], answer:1, why:"A 30-point win over a weak team counts the same as one over a top-10 team."}},
    {id:"ridge", group:"Batch 1 · Pregame margin", title:"Ridge on team form and efficiency", task:"margin", models:["linear","elo"],
      what:M.linear?.description, body:`<p>Combine Elo, recent margins and raw yards per pass and per rush in one ridge regression. Efficiency stats carry information the final score hides: a team that outgains opponents but loses close games is likely better than its record. This is the first model to clearly beat Elo, by about 0.7 points per game.</p>`,
      takeaways:["Yards per play adds signal on top of scores.","Ridge keeps correlated inputs from fighting each other."],
      quiz:{q:"What does efficiency add beyond the final score?", options:["Weather","How well a team actually moved the ball","Betting lines"], answer:1, why:"Yards per play is less noisy than points, which swing on turnovers and close calls."}},
    {id:"bayes", group:"Batch 1 · Pregame margin", title:"Bayesian offense and defense ratings", task:"margin", models:["t01a","t01b","t01b_raw","t01b_main","elo"],
      what:M.t01a?.description,
      body:`<p>Each team gets separate offense and defense ratings for points, passing and rushing. Each rating is a belief with uncertainty. Early in a season the uncertainty is wide, so the rating stays close to the league prior. Each game narrows it. Expected home points = home offense vs. away defense, and likewise for the away team.</p>
        <p>The <b>adjusted</b> versions (t01b) account for opponents: 7 yards per pass against the best defense counts for more than against the worst. Comparing t01b with t01b_raw (moving averages) isolates the value of that adjustment.</p>`,
      takeaways:["Uncertain teams lean toward the league average.","Opponent adjustment beats raw averages, though by a small margin.","Interaction terms (t01b vs. t01b_main) barely matter."],
      quiz:{q:"Why shrink a new team's rating toward the league average?", options:["One or two games tell you little","To make all teams equal","Because home field matters"], answer:0, why:"With little evidence the prior dominates; with more games the data takes over."}},
    {id:"catboost_margin", group:"Batch 1 · Pregame margin", title:"Boosted trees on matchups", task:"margin", models:["t01c","t01c_raw","t01c_main","t01b"],
      what:M.t01c?.description, body:`<p>The same inputs as the adjusted ridge model, given to CatBoost so it can learn interactions on its own. With about 750 games a season and noisy outcomes, trees find little that the linear model misses, and they slightly trail it. More flexibility doesn't help when the signal is mostly additive.</p>`,
      takeaways:["Trees tie or trail ridge on pregame margins.","Flexible models need either more data or a richer signal."],
      quiz:{q:"Why didn't trees beat ridge here?", options:["Trees can't predict numbers","Most of the signal is additive, and data is limited","CatBoost was misconfigured"], answer:1, why:"When effects mostly add up, a linear model already captures them with less variance."}},
    {id:"graph", group:"Batch 1 · Pregame margin", title:"Schedule graph and matchup factors", task:"margin", models:["t02","t02_graph","t01b","stack"],
      what:M.t02?.description,
      body:`<p>Treat the schedule as a network: if A beat B by 10 and B beat C by 7, that says something about A vs. C even if they never met. A regularized least-squares fit over all games gives every team a margin rating consistent with the whole network.</p>
        <p>The full model (t02) adds a rank-3 matrix factorization: each team gets three hidden traits, and matchups are scored by how those traits line up. The graph rating carries almost all the gain; the factors add little. This is the best single pregame model.</p>`,
      takeaways:["Common opponents connect teams that never play.","Best single pregame model: about 1.1 points better than Elo per game."],
      quiz:{q:"What does the schedule graph add?", options:["Player injuries","Information passed through common opponents","Weather"], answer:1, why:"Results flow through the network, linking teams across conferences."}},
    {id:"stack", group:"Batch 1 · Pregame margin", title:"Margin ensemble", task:"margin", models:["stack","t02","t02_graph","elo"],
      what:M.stack?.description, body:`<p>Blend five models with nonnegative weights that sum to one. The weights are fitted on forward predictions from the last training season, so the blend never sees the test season. It lands between its best members and the graph model; when one member is clearly best, blending adds little.</p>`,
      takeaways:["Blends reduce risk more than they raise the ceiling.","Weights must be fitted on data the members did not train on."],
      quiz:{q:"Why fit blend weights on forward predictions?", options:["It is faster","In-sample predictions look better than they are","To use more data"], answer:1, why:"Members fit their own training data too well; forward predictions show their real accuracy."}},

    {id:"pace", group:"Batch 1 · Totals and drives", title:"Pace and total points", task:"pace", models:["d01_fixed_pace","d01_poisson_pace","d01_catboost_pace"],
      what:"How many possessions a game will have, and what that means for total points.",
      body:`<p>Total points ≈ possessions × points per possession. All three models use the same scoring rates and differ only in how they predict possessions: a training average, a Poisson count model on prior pace and context, or CatBoost. The result is a distribution of regulation totals, graded with CRPS.</p>
        <p>The gains are small. Pace is fairly stable, and most of the uncertainty in totals comes from scoring luck, not possession counts.</p>`,
      takeaways:["Better pace estimates barely move total-points accuracy.","CRPS grades the whole distribution, not just the mean."],
      quiz:{q:"Where does most of the uncertainty in a game total come from?", options:["Number of possessions","What happens on each possession","Overtime"], answer:1, why:"Possession counts vary a little; whether drives end in touchdowns, field goals or nothing varies a lot."}},
    {id:"drives", group:"Batch 1 · Totals and drives", title:"Drive outcomes", task:"drive", models:["d02_field_empirical","d02_drive_logistic","d02_drive_catboost"],
      what:"Predict how a drive ends: touchdown, field goal, punt, turnover and four other outcomes.",
      body:`<p>The baseline counts how drives starting in each 10-yard band ended in past seasons. The logistic model adds clock, score and each team's prior rates. CatBoost uses the same inputs with trees, and here trees clearly win: field position, time and score interact (late in a half, teams settle for field goals).</p>`,
      takeaways:["Starting field position is the strongest single input.","Trees beat logistic here because the inputs interact."],
      quiz:{q:"Why do trees help on drives but not pregame margins?", options:["There are far more drives, and strong interactions","Drives are simpler","Trees always win"], answer:0, why:"Tens of thousands of drives per season and real interactions give trees something to learn."}},
    {id:"passer", group:"Batch 1 · Totals and drives", title:"Who throws the most passes", task:"passer", models:["carry","passer_logistic","replacement_logistic","replacement_catboost"],
      what:"Pick each team's first-half passing leader from its candidates.",
      body:`<p>The baseline favors whoever led recent games. The logistic models score each candidate on passing volume, recency and starts, then normalize across the team so the chances sum to one. A slot for an "unseen passer" covers new starters. Replacement-quality inputs compare a candidate's efficiency with the backups. Batch 2 added neural networks over team and player history; the team-history network scores slightly better than CatBoost on log loss.</p>`,
      takeaways:["Usage history does most of the work.","Each team's probabilities are normalized across its candidates."],
      quiz:{q:"Why include an 'unseen passer' candidate?", options:["To pad the list","Starters change and new players appear","To lower log loss artificially"], answer:1, why:"Without it, the model would give zero chance to a freshman or transfer starting for the first time."},
      extra:()=>batch2Scores("passer",["carry","passer_logistic","replacement_logistic","replacement_catboost","r02_team_neural","r02_cross_history","r02_player_embedding"])},

    {id:"presnap", group:"Batch 2 · During the game", title:"Pre-snap win probability", demo:"ingame", b2:["prior_logistic","historical_play_rates","catboost"],
      what:"Home win chance before every snap, from score, clock, field position and pregame strength.",
      body:`<p>Eleven inputs describe the moment before a snap. The lead enters twice: once divided by the square root of time left (a 7-point lead matters more with 2 minutes left than with 50), and once plainly. Pregame Elo fades with the square root of the time left. Possession, field position, down and distance are signed: positive when the home team has the ball.</p>
        <p>Every game gets equal weight in training, whatever its play count. The demo uses the saved 2025 coefficients.</p>`,
      takeaways:["Lead ÷ √time is the strongest input late in games.","Pregame strength matters early and fades.","Simple and well built: hard to beat."],
      quiz:{q:"Why divide the lead by √(time left)?", options:["To keep numbers small","A lead's value grows as time runs out","Because of overtime"], answer:1, why:"Scoring over the remaining time spreads roughly with √time, so the same lead is safer later."}},
    {id:"tempo", group:"Batch 2 · During the game", title:"Pace, possessions and scoring updates", b2:["fixed_pace","possession_survival","bayesian_online","prior_logistic"],
      what:"Forecast remaining possessions and points, then turn them into a win chance.",
      body:`<p><b>Possession survival</b> fits a Weibull time-to-event model for when the next possession starts. <b>Bayesian updates</b> start from pregame scoring rates and revise them as the game shows its own pace (Gamma-Poisson updating). <b>Fixed pace</b> assumes average tempo.</p>
        <p>These models forecast remaining points well, but their win chances trail the pre-snap logistic model. Updating on in-game scoring overreacts: a fast start is partly luck.</p>`,
      takeaways:["Good at remaining points, weaker at win chance.","In-game updating can chase noise."],
      quiz:{q:"Why can updating scoring rates during a game hurt?", options:["Early scoring is partly random","Rates never change","It ignores the clock"], answer:0, why:"A couple of early touchdowns say less about true strength than the update assumes."}},
    {id:"neural", group:"Batch 2 · During the game", title:"Neural networks over plays", b2:["state_mlp","play_lstm","win_transformer","multitask_transformer","prior_logistic"],
      what:"Learn the win chance directly from the game state, or from the last 12 plays.",
      body:`<p>The <b>state MLP</b> reads only the current state, like the logistic model, but can bend the relationships. The <b>LSTM</b> and <b>Transformers</b> read the last 12 plays in order. The multitask versions also predict the next play type, yards and turnovers, which can teach them useful structure.</p>
        <p>The plain state MLP scores best. Play history adds almost nothing, so the game state already captures nearly everything the sequence knows.</p>`,
      takeaways:["The state MLP beats the logistic by about 0.018 log loss.","Sequences barely help; the state is nearly sufficient.","Multitask training helps play-type prediction, not win chance."],
      quiz:{q:"The LSTM sees the last 12 plays but doesn't beat the state MLP. Why?", options:["LSTMs can't learn","Score, clock and field position already summarize what matters","Too much data"], answer:1, why:"For the final result, how you got here matters far less than where you are."}},
    {id:"blend", group:"Batch 2 · During the game", title:"Calibrated blend", demo:"blend", b2:["calibrated_ensemble","state_mlp","win_transformer","play_lstm"],
      what:"Average the neural models, then fix how confident the average is.",
      body:`<p>Averaged probabilities tend to bunch toward 50%. The blend learns member weights, then a slope and intercept on the log-odds scale to restore the right confidence. All of it is fitted on the last training season. It nearly ties the state MLP and is the main control for Batch 3.</p>`,
      takeaways:["Blending plus recalibration is a safe default.","Calibration is fitted on data the members didn't train on."],
      quiz:{q:"What does a calibration slope of 1.3 do?", options:["Pulls forecasts toward 50%","Pushes forecasts away from 50%","Adds a home edge"], answer:1, why:"Multiplying the log-odds by more than 1 makes every forecast more extreme."}},

    {id:"lines", group:"Batch 3 · Betting lines", title:"Archived spreads as an input", demo:"spread",
      what:"The closing point spread for 16,203 games, matched to verified results.",
      body:`<p>Prediction Tracker archives each season's spreads. Every file is checked against its saved SHA-256 hash, team names are mapped to ESPN teams (abbreviations like "Miami (Ohio)" and 16-character cuts like "Louisiana-Lafaye" need explicit rules), and each row must reproduce the verified final score or it is dropped.</p>
        <p>The spread is the market's best guess at the margin. It misses by about 15.5 points per game, but it already has team news, injuries and weather baked in. Turning it into a win chance takes one fitted slope: about 0.118 per point on the log-odds scale.</p>`,
      takeaways:["About 98% of archived rows match a verified game.","The spread is nearly unbiased: margin minus spread averages −0.03 points.","Any model that ignores the spread starts behind."],
      quiz:{q:"Why require each archived line to reproduce the final score?", options:["To check the line is attached to the right game","To compute the spread","To remove ties"], answer:0, why:"A name mapping error would attach a line to the wrong game; the score check catches it."},
      extra:()=>data.batch3 ? table(["Season","Archived rows","Matched","Name not mapped","Repeat pair unclear","Score mismatch"],
        Object.entries(data.batch3.lines.coverage).map(([s,c])=>[s,c.source_rows,c.matched,c.unresolved_team||0,c.ambiguous_repeat_pair||0,c.score_mismatch||0])) : missing3},
    {id:"line_ingame", group:"Batch 3 · Betting lines", title:"Line-informed win probability", demo:"ingame",
      what:"The Batch 2 pre-snap model plus the closing spread, fading as the game goes on.",
      body:`<p>Two inputs are added: spread ÷ 10 × √time and spread × time ÷ 14. Both shrink to zero at the final whistle, so the spread drives the forecast at kickoff and the scoreboard drives it at the end.</p>
        <p>A second version adds shallow CatBoost trees that only correct the logistic model's log-odds. A first attempt with deep trees overfit badly: every play in a game shares one outcome, so deep trees memorize games instead of learning football.</p>
        <p>Every model, including the Batch 2 controls, is scored on the same plays from games that have a spread.</p>`,
      takeaways:["The spread is the single biggest improvement in Batch 3.","Deep trees on game-level inputs memorize training games.","Compare on identical rows, or the comparison means nothing."],
      quiz:{q:"Why does the spread's weight shrink with time?", options:["Spreads go stale","The current score increasingly decides the result","To save computation"], answer:1, why:"Late in a game, the remaining uncertainty is small and the scoreboard dominates."},
      extra:batch3InGame},
    {id:"simulator", group:"Batch 3 · Betting lines", title:"Joint score simulator", demo:"simulator",
      what:"One simulated score distribution that prices every contract on a game at once.",
      body:`<p>Instead of a separate model per bet, simulate the whole game. The spread sets each team's expected points, and a regression on Batch 1 scoring ratings sets the expected total. Each team gets a number of scoring chances per quarter, scaled by a shared pace factor; each chance ends in a touchdown (7), a field goal (3) or nothing. A game-level shock widens the margin. Regulation ties draw an overtime margin from past overtime games.</p>
        <p>From 4,000 simulated games you can read off the winner, cover, alternate spreads, totals, half and quarter results. The control is a normal distribution centered on the spread with a fitted spread of outcomes.</p>
        <p>Result: the simulator ties the normal model on winners, alternate spreads and quarters, edges it on first-half winners, and trails on totals. A normal curve around the market spread is hard to beat, and lumpy 3- and 7-point scoring barely changes the probabilities that matter.</p>`,
      takeaways:["One distribution keeps every contract price consistent.","It didn't beat simple normal approximations on accuracy.","Its value is consistency across contracts, not extra accuracy."],
      quiz:{q:"What does the simulator get that a normal curve can't?", options:["Higher accuracy","Common margins like 3 and 7, and consistent prices across contracts","Injury news"], answer:1, why:"Discrete scoring creates spikes at key numbers, and all contracts come from one distribution."},
      extra:batch3Scores},
    {id:"cover", group:"Batch 3 · Betting lines", title:"Do favorites cover?",
      what:"Search for predictable bias in sportsbook spreads.",
      body:`<p>If casual bettors overpay for big names, favorites, or home teams, the spread would be shaded and one side would cover more than half the time. The model predicts whether the favorite covers from the spread size, home field, stadium capacity (a stand-in for fan base), conference, line movement and the postseason. It is tested against a constant cover rate.</p>
        <p>None of these inputs predicts covers out of sample. Archived closing spreads show no exploitable bias of this kind.</p>`,
      takeaways:["Closing spreads are close to fair on every input tested.","Cover rates by situation stay within a few points of 50%."],
      quiz:{q:"The model's gain over a constant is about zero. What does that mean?", options:["The model is broken","None of the inputs predict covers better than chance","Favorites always cover"], answer:1, why:"A market that prices these inputs correctly leaves nothing for them to explain."},
      extra:coverScores},
    {id:"polymarket", group:"Batch 3 · Betting lines", title:"Polymarket vs. the sportsbook",
      what:"Compare Polymarket's last pregame price with the spread's implied win chance.",
      body:`<p>Polymarket prices are crowd forecasts. For 2026 games, the last price mark before kickoff is compared with the win chance implied by the closing spread, and with their average.</p>
        <p>They are almost identical. Neither beats the other by a measurable amount, and favorites win about as often as their price says. Polymarket follows the sportsbook closely before kickoff.</p>`,
      takeaways:["Polymarket and the spread agree closely before kickoff.","Any edge would have to come from in-game speed, not pregame mispricing."],
      quiz:{q:"If Polymarket and the spread agree, where could a model find an edge?", options:["Pregame prices","Reacting faster than prices during the game","Nowhere"], answer:1, why:"Batch 2 beat stale in-game Polymarket marks but not fresh ones, so speed is what matters."},
      extra:marketScores},
  ];

  // ---------- Layout ----------
  const groups = [...new Set(lessons.map(l=>l.group))];
  pane.innerHTML = `<div class="headline"><h1>Learn the models</h1><p>What each model predicts, how it works, how it was tested and how it scored. Try the demos, then check yourself.</p></div>
    ${dataError?`<p class="learn-note" role="status">Saved results unavailable: ${esc(dataError)}. Lessons and simple demos still work.</p>`:""}
    <div class="learn-layout"><nav class="learn-rail" aria-label="Lessons"><p id="learnProgress"></p>${groups.map(g=>`<h3>${esc(g)}</h3>${
      lessons.filter(l=>l.group===g).map(l=>`<a href="#learn?lesson=${l.id}" data-lesson="${l.id}">${esc(l.title)}</a>`).join("")}`).join("")}</nav>
    <article id="learnLesson" tabindex="-1"></article></div>`;

  function progress() {
    pane.querySelector("#learnProgress").textContent = `${[...done].filter(id=>lessons.some(l=>l.id===id)).length} of ${lessons.length} lessons checked`;
    pane.querySelectorAll("[data-lesson]").forEach(a=>a.classList.toggle("learn-done", done.has(a.dataset.lesson)));
  }

  function show(id) {
    const index = Math.max(0, lessons.findIndex(l=>l.id===id));
    const lesson = lessons[index], prev = lessons[index-1], next = lessons[index+1];
    pane.querySelectorAll("[data-lesson]").forEach(a=>a.toggleAttribute("aria-current", a.dataset.lesson===lesson.id));
    const results = lesson.extra ? lesson.extra() : lesson.task ? batch1Scores(lesson.task, lesson.models) : lesson.b2 ? batch2Scores("in_game", lesson.b2) : "";
    const root = pane.querySelector("#learnLesson");
    root.innerHTML = `<section><p class="learn-kicker">${esc(lesson.group)}</p><h2>${esc(lesson.title)}</h2>
      <p class="learn-lede">${esc(lesson.what)}</p>${lesson.body}
      ${lesson.models?`<p class="learn-note">Models in this lesson: ${lesson.models.map(m=>`<b>${esc(label(m))}</b>${M[m]?.purpose?` (${esc(M[m].purpose.toLowerCase())})`:""}`).join(", ")}.</p>`:""}</section>
      ${lesson.demo?`<section><h3>Try it</h3><div id="learnDemo"></div></section>`:""}
      ${results?`<section><h3>How it scored</h3>${results}</section>`:""}
      <section><h3>Key points</h3><ul>${lesson.takeaways.map(t=>`<li>${esc(t)}</li>`).join("")}</ul></section>
      <section><h3>Check yourself</h3><p>${esc(lesson.quiz.q)}</p><div class="learn-quiz">${lesson.quiz.options.map((o,i)=>`<button type="button" data-answer="${i}">${esc(o)}</button>`).join("")}</div><p id="learnFeedback" role="status"></p></section>
      <div class="row learn-steps">${prev?`<a href="#learn?lesson=${prev.id}">← ${esc(prev.title)}</a>`:""}${next?`<a class="primary right" href="#learn?lesson=${next.id}">${esc(next.title)} →</a>`:""}</div>`;
    if (lesson.demo) demos[lesson.demo](root.querySelector("#learnDemo"));
    root.querySelectorAll("[data-answer]").forEach(button => button.addEventListener("click", () => {
      const right = Number(button.dataset.answer) === lesson.quiz.answer;
      root.querySelectorAll("[data-answer]").forEach(b => b.classList.remove("learn-right","learn-wrong"));
      button.classList.add(right ? "learn-right" : "learn-wrong");
      root.querySelector("#learnFeedback").textContent = (right ? "Correct. " : "Not quite. ") + lesson.quiz.why;
      if (right) { done.add(lesson.id); save(); progress(); }
    }));
    progress();
  }

  pane.restoreRoute = () => show(new URLSearchParams(location.hash.split("?")[1]).get("lesson"));
  pane.restoreRoute();
};
