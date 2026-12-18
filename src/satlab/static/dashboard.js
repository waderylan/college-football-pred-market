"use strict";

if (window.ZOO?.runs?.length) explore(window.ZOO);

function explore(data) {
  const $ = selector => document.querySelector(selector);
  const esc = value => String(value ?? "").replace(/[&<>"']/g, c =>
    ({"&":"&amp;", "<":"&lt;", ">":"&gt;", '"':"&quot;", "'":"&#39;"})[c]);
  const unique = list => [...new Set(list)];
  const num = (value, digits = 4) => Number.isFinite(value)
    ? value.toLocaleString("en-US", {maximumFractionDigits: digits}) : "—";
  const signed = n => (n > 0 ? "+" : "") + num(n);
  const palette = ["#205dd7","#d84a17","#008373","#8c41c2","#a16b04","#c02e80",
    "#0984bb","#587634","#574dd5","#965334","#42757d","#383d48",
    "#bc3932","#116eaf","#ac458c","#116446","#6c5273","#db7605"];
  const tasks = Object.keys(data.tasks).filter(key => data.runs.some(r => r.task === key));
  const label = key => data.metrics[key]?.label ?? key;
  const meanings = {
    accuracy:"Share of predictions that picked the right outcome.",
    brier:"Average squared difference between predicted probabilities and actual outcomes.",
    ece:"Average gap between predicted chances and observed frequencies across probability groups.",
    interconference_mae:"Average margin error in points for games between conferences.",
    log_loss:"Measures how much probability the model gave the actual outcome. Confident misses cost more.",
    mae:"Average distance between predicted and actual scoring margins, in points.",
    total_crps:"Measures how closely the predicted range of totals matches actual totals.",
    total_mae:"Average distance between predicted and actual totals."
  };
  let task, metric, pool, season, models, selected, runs, years, rows, current;

  let saved = [];
  function refreshRuns() {
    runs = [...data.runs,...saved].filter(r => r.task === task);
    models = unique(runs.map(r => r.model));
    years = unique(runs.map(r => r.season)).sort((a,b) => a-b);
  }
  function start(key, focusRun) {
    task = key;
    metric = data.tasks[key].primary;
    refreshRuns();
    pool = focusRun?.pool ?? (runs.some(r => r.pool === "full") ? "full" : runs[0].pool);
    season = focusRun?.season ?? "";
    selected = null;
    current = focusRun ?? null;
    $("#taskNav").innerHTML = tasks.map(t =>
      `<button data-task="${esc(t)}" aria-pressed="${t === key}">${esc(data.tasks[t].label)}</button>`).join("");
    render();
  }

  function select(id, title, values, value, display = String) {
    return `<label>${esc(title)}<select id="${id}">${values.map(v =>
      `<option value="${esc(v)}" ${v === value ? "selected" : ""}>${esc(display(v))}</option>`
    ).join("")}</select></label>`;
  }

  const both = () => pool === "*";
  const series = row => runs.filter(r => r.pool === row.pool && r.model === row.model)
    .sort((a,b) => a.season-b.season);
  const info = model => data.model_info?.[model] ?? window.MODEL_INFO?.[model];
  const title = model => info(model)?.label || saved.find(r=>r.model===model)?.name || model;
  const name = row => esc(title(row.model)) + (row.saved_id ? " · saved" : "") + (both() ? " · " + esc(row.pool) : "");
  const key = row => JSON.stringify([row.model,row.pool]);
  const color = row => palette[models.indexOf(row.model) % palette.length];
  const dashed = row => both() && row.pool === "recent";
  const swatch = row => `<i style="border-color:${color(row)};border-top-style:${dashed(row) ? "dashed" : "solid"}"></i>`;
  const stress = year => runs.some(r => r.season === year && r.stress);
  const yearName = year => year ? year + (stress(year) ? " · Stress" : "") : "Historical mean";
  const poolName = key => ({full:"Full history",recent:"Last three seasons","*":"Compare both"})[key] ?? key;
  const lower = () => data.metrics[metric]?.lower !== false;

  function render() {
    const pools = unique(runs.map(r => r.pool));
    if (pools.length > 1) pools.push("*");
    $("#count").textContent = `${models.length} models   /   ${runs.length} runs`;
    rows = (season ? runs.filter(r => r.season === season) : data.summary.filter(r => r.task === task))
      .filter(r => both() || pool === r.pool);
    const metrics = unique(rows.flatMap(r => Object.keys(r.metrics)));
    if (metrics.length && !metrics.includes(metric)) metric = data.tasks[task].primary;
    rows.sort((a,b) => {
      const x = a.metrics[metric], y = b.metrics[metric];
      if (!Number.isFinite(x)) return Number.isFinite(y) ? 1 : 0;
      if (!Number.isFinite(y)) return -1;
      return lower() ? x-y : y-x;
    });
    if (!selected) {
      const top = unique([rows[0]?.model,data.tasks[task].baseline,...rows.map(r=>r.model)]).slice(0,3);
      selected = new Set(runs.filter(r => top.includes(r.model)).map(key));
      if (current?.saved_id) selected.add(key(current));
    }
    const meaning = task==="pace" && metric==="mae"
      ? "Average error in the two teams’ combined possession count." : meanings[metric] || label(metric);
    $("#metricHelp").textContent = meaning + " Select a model to see its games.";
    $("#filters").innerHTML = select("metric","Evaluation metric",metrics,metric,label)
      + select("pool","Training seasons",pools,pool,poolName)
      + select("season","Test season",["",...years],season,yearName)
      + '<button id="reset" class="right">↺ Reset</button>';
    $("#results").innerHTML = `<section id="rank">
      <div class="row pad"><h2>Leaderboard</h2><button id="all" class="right">Plot all</button><button id="none">Clear plot</button><button id="export">Export scores</button></div>
      <div class="scroll"><table><thead><tr><th>Plot</th><th>Model</th><th>${esc(label(metric))} ${lower()?"↓":"↑"}</th><th>Gain</th></tr></thead>
      <tbody>${rows.map((r,i) => `<tr>
      <td><input type="checkbox" data-model="${i}" aria-label="Plot ${name(r)}"></td>
      <td><button data-row="${i}" title="${esc(r.model)}">${name(r)}${r.model===data.tasks[task].baseline?" · baseline":""}
        <small>${esc(window.MODEL_INFO?.[r.model]?.purpose || r.algorithm || "")}</small></button></td>
      <td>${num(r.metrics[metric])}</td><td class="${r.gain > 0 ? "positive":""}">${signed(r.gain)}</td></tr>`).join("")}</tbody></table></div>
      <footer>Gain in ${esc(label(data.tasks[task].primary))} vs. ${esc(title(data.tasks[task].baseline))}. Positive is better.</footer></section><section id="trend"></section>`;
    draw();
    const match = rows.find(r => r.model === current?.model && r.pool === current?.pool)
      ?? rows.find(r => r.model === current?.model) ?? rows[0];
    inspect(match);
  }

  function draw() {
    const visible = rows.filter(r => selected.has(key(r)));
    document.querySelectorAll("[data-model]").forEach(input => {
      const row = rows[input.dataset.model];
      input.checked = selected.has(key(row));
      input.style.accentColor = color(row);
    });
    const values = visible.flatMap(row => series(row).map(r => r.metrics[metric])).filter(Number.isFinite);
    const chart = $("#trend");
    chart.innerHTML = `<div class="row pad"><h2>${esc(label(metric))}</h2>
      <span class="right">${lower() ? "↓ Lower" : "↑ Higher"} is better</span></div>
      <div class="legend">${visible.map(r => `<button data-row="${rows.indexOf(r)}">${swatch(r)}${name(r)}</button>`).join("")}</div>
      <div class="plot"></div><footer>${both() ? "Each color identifies a model. Solid lines show full history and dashed lines show recent history. " : ""}Choose a point to inspect its run. * Stress seasons are excluded from aggregate scores.</footer>`;
    if (!values.length) {
      $(".plot").textContent = visible.length ? "No scores for this metric." : "Select models in the leaderboard to plot their scores.";
      return;
    }
    const min = Math.min(...values), max = Math.max(...values);
    const spread = max-min || Math.abs(min)*0.1 || 1;
    const lo = min - spread*0.12, hi = max + spread*0.12;
    const x = year => 100*(years.indexOf(year)+0.5)/years.length;
    const y = value => 100*(hi-value)/(hi-lo);
    let marks = "", lines = "";
    for (let i=0;i<=5;i++) {
      marks += `<div class="tick" style="top:${20*i}%"><span>${num(hi-i*(hi-lo)/5,Math.min(10, Math.max(1,2-Math.floor(Math.log10(spread)))))}</span></div>`;
    }
    for (const year of years) {
      marks += `<div class="year ${stress(year)?"stress":""} ${year===season?"active":""}"
        style="left:${x(year)}%;width:${100/years.length}%"><span>${esc(year)}${stress(year)?"*":""}</span></div>`;
    }
    for (const row of visible) {
      let path = "", last = -2;
      for (const run of series(row)) {
        const score = run.metrics[metric];
        if (!Number.isFinite(score)) continue;
        const index = years.indexOf(run.season);
        path += (index === last+1 ? "L":"M") + x(run.season) + " " + y(score);
        last = index;
        const tip = `${name(run)} · ${esc(run.season)} · ${num(score,7)}`;
        marks += `<button class="point ${x(run.season)>75?"last":""}" data-run="${runs.indexOf(run)}" aria-label="${tip}"
          style="left:${x(run.season)}%;top:${y(score)}%;color:${color(run)}"><span>${tip}</span></button>`;
      }
      lines += `<path d="${path}" stroke="${color(row)}" stroke-dasharray="${dashed(row)?"6 5":"none"}" vector-effect="non-scaling-stroke"/>`;
    }
    $(".plot").innerHTML = marks + `<svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">${lines}</svg>`;
  }

  function stats(entries) {
    return `<dl>${entries.map(([k,v]) => `<div><dt>${esc(k)}</dt><dd>${esc(v)}</dd></div>`).join("")}</dl>`;
  }

  function calibration(bins) {
    if (!bins?.length) return "";
    const percent = v => num(v*100,2)+"%";
    return `<h3>Calibration</h3><div class="calibration">
      <svg viewBox="-10 -4 119 116" role="img" aria-label="Predicted probability on the horizontal axis and observed frequency on the vertical axis">
      <path d="M0 0V100H100" stroke="#bcc1ca" fill="none"/>
      <path d="M0 100L100 0" stroke="#9298a1" stroke-dasharray="3 3"/>
      <text x="-7" y="106">0</text><text x="95" y="106">1</text><text x="-7" y="4">1</text>
      ${bins.filter(b => b.n && Number.isFinite(b.predicted) && Number.isFinite(b.observed)).map(b =>
        `<circle cx="${100*b.predicted}" cy="${100-100*b.observed}" r="2" fill="#205dd7"/>`).join("")}</svg>
      <div class="scroll"><table><thead><tr><th>Predicted</th><th>Observed</th><th>Count</th></tr></thead>
      <tbody>${bins.map(b => `<tr><td>${percent(b.predicted)}</td><td>${percent(b.observed)}</td><td>${num(b.n)}</td></tr>`).join("")}</tbody></table></div></div>`;
  }

  function inspect(row, jump = false) {
    current = row;
    document.querySelectorAll("#rank [data-row]").forEach(button => {
      const active = Boolean(row && key(rows[button.dataset.row]) === key(row));
      button.setAttribute("aria-current",String(active));
      button.closest("tr").classList.toggle("chosen",active);
    });
    const panel = $("#details");
    if (!row) {
      panel.textContent = "No matching runs.";
      return;
    }
    const folds = series(row);
    const aggregate = data.summary.find(r => r.task === task && r.model === row.model && r.pool === row.pool);
    const run = row.season ? row : folds.filter(r => !r.stress).at(-1) ?? folds.at(-1);
    const gain = [["Gain vs. "+data.tasks[task].baseline,signed(row.gain)],
      ["95% gain interval",row.ci?.map(signed).join(" to ") ?? "—"]];
    panel.innerHTML = `<div class="row"><h2>${swatch(row)}${esc(title(row.model))}</h2><span>${esc(poolName(row.pool))}</span>
      ${select("fold","Scores",aggregate ? ["",...folds.map(r => r.season)] : folds.map(r => r.season),row.season ?? "",yearName)}</div>
      <p>${esc(info(row.model)?.description || run.algorithm)}</p>
      <div class="row foldActions"><strong>${esc(label(metric))} · ${num(row.metrics[metric])}</strong>
      <button class="primary right" data-inspect="${esc(JSON.stringify({season:run.season,name:title(run.model),params:run.saved_id?{saved:run.saved_id}:{task,model:run.model,pool:run.pool}}))}">Inspect ${esc(run.season)} games →</button></div>
      <div class="row model-actions"><a href="#data?task=${encodeURIComponent(task)}">Explore features</a><a href="#train?task=${encodeURIComponent(task)}">Train a model</a><a href="#paper?${esc(new URLSearchParams({model:run.sha256||"",name:title(run.model),task}))}">Use in an experiment</a></div>
      <details><summary>All scores and uncertainty</summary>
      ${stats([...Object.entries(row.metrics).map(([k,v]) => [label(k),num(v,7)]),...gain])}
      <p>Gain measures the reduction in ${esc(label(data.tasks[task].primary))} against the baseline. The interval uses paired bootstrap samples.</p></details>
      <details><summary>${esc(run.season)} training and evaluation</summary>
      ${stats([["Algorithm",run.algorithm],["Training seasons",run.train_seasons.join(", ")],["Cutoff",run.cutoff],
        ["Training rows",num(run.train_rows)],["Training games",num(run.train_games)],["Evaluation rows",num(run.eval_rows)],
        ["Evaluation games",num(run.eval_games)],["Duration",num(run.seconds,6)+" s"],["Bytes",num(run.bytes)],["Seed",run.seed ?? data.seed]])}
      ${calibration(run.calibration)}</details>
      ${run.importance?.length ? `<details><summary>Permutation importance</summary>${stats(run.importance.map(item=>[item.name,signed(item.value)]))}</details>` : ""}
      <details><summary>Features (${run.features.length})</summary><ul>${run.features.map(key=>`<li><a href="#data?task=${encodeURIComponent(task)}&amp;feature=${encodeURIComponent(key)}">${esc(window.featureLabel(key))}</a></li>`).join("")}</ul></details>
      <details><summary>Parameters</summary><pre>${esc(JSON.stringify(run.parameters,null,2))}</pre></details>
      <details><summary>Model ID, run ID and SHA-256</summary><pre>${esc(row.model)}\n${esc(run.id)}\n${esc(run.sha256)}</pre></details>`;
    if (jump) panel.focus();
    if (jump) updateURL();
  }

  function updateURL() {
    if (location.hash.split("?")[0]!=="#models") return;
    const query = new URLSearchParams({task,metric,pool,season:season||"",model:current?.model||"",rowPool:current?.pool||"",fold:current?.season||""});
    history.replaceState(null,"","#models?"+query);
  }

  function restoreURL() {
    if (!location.hash.startsWith("#models?")) return;
    const query = new URLSearchParams(location.hash.split("?")[1]);
    if (tasks.includes(query.get("task")) && query.get("task")!==task) start(query.get("task"));
    if (Object.hasOwn(data.metrics,query.get("metric"))) metric=query.get("metric");
    const pools=unique(runs.map(r=>r.pool));
    if (pools.includes(query.get("pool")) || query.get("pool")==="*") pool=query.get("pool");
    season=years.includes(Number(query.get("season")))?Number(query.get("season")):"";
    const rowPool=query.get("rowPool")||pool;
    const match=runs.find(r=>r.model===query.get("model") && r.pool===rowPool && r.season===Number(query.get("fold")));
    current=match || runs.find(r=>r.model===query.get("model") && (rowPool==="*"||r.pool===rowPool));
    selected=null;
    render();
    if (match) inspect(match);
  }

  function exportScores() {
    const metrics = unique(rows.flatMap(row => Object.keys(row.metrics)));
    const records = [
      ["task","model","label","pool","season","plotted","primary","baseline","gain","ci_low","ci_high",...metrics],
      ...rows.map(row => [task,row.model,title(row.model),row.pool,yearName(season),selected.has(key(row)),
        data.tasks[task].primary,data.tasks[task].baseline,row.gain,row.ci?.[0],row.ci?.[1],...metrics.map(k => row.metrics[k])])
    ];
    function cell(value) {
      const prefix = typeof value === "string" && /^\s*[=+@-]/.test(value) ? "'" : "";
      return '"' + prefix + String(value ?? "").replaceAll('"','""') + '"';
    }
    const csv = records.map(record => record.map(cell).join(",")).join("\r\n");
    document.dispatchEvent(new CustomEvent("saveScores",{detail:csv}));
  }

  document.addEventListener("savedRuns",e=>{
    saved = e.detail;
    refreshRuns();
    render();
    restoreURL();
  });
  document.addEventListener("viewSaved",e=>{
    const run = e.detail;
    start(run.task,run);
    updateURL();
    requestAnimationFrame(()=>{
      $("#rank .chosen button")?.focus({preventScroll:true});
      $("#rank .chosen")?.scrollIntoView({block:"nearest"});
    });
  });
  $("#models").addEventListener("change", event => {
    const el = event.target;
    if (el.hasAttribute("data-model")) {
      const model = key(rows[el.dataset.model]);
      if (el.checked) selected.add(model);
      else selected.delete(model);
      draw();
      return;
    }
    if (el.id === "fold") {
      inspect(el.value ? series(current).find(r => r.season === Number(el.value))
        : data.summary.find(r => r.task === task && r.model === current.model && r.pool === current.pool));
    } else {
      if (el.id === "metric") metric = el.value;
      if (el.id === "season") season = el.value && Number(el.value);
      if (el.id === "pool") pool = el.value;
      render();
    }
    document.getElementById(el.id)?.focus({preventScroll:true});
    updateURL();
  });

  document.addEventListener("click", event => {
    const button = event.target.closest("button");
    if (!button) return;
    const d = button.dataset;
    if (d.task !== undefined) {
      start(d.task);
      $("#taskNav [aria-pressed=true]").focus();
      updateURL();
    }
    if (d.row !== undefined) inspect(rows[d.row],true);
    if (d.run !== undefined) inspect(runs[d.run],true);
    if (button.id === "reset") start(task);
    if (button.id === "export") exportScores();
    if (["all","none"].includes(button.id)) {
      for (const row of rows) {
        if (button.id === "all") selected.add(key(row));
        else selected.delete(key(row));
      }
      draw();
    }
    if (button.id === "notes") {
      $("article").innerHTML = `<h2>${esc(data.title)}</h2>
        ${data.notes.map(note => `<p>${esc(note)}</p>`).join("")}
        <pre>${esc(JSON.stringify({snapshot:data.snapshot,seed:data.seed,runtime:data.runtime,
          source_sha256:data.source_sha256,archive_sha256:data.archive_sha256},null,2))}</pre>`;
      $("#catalogDialog").showModal();
    }
  });
  start(tasks.includes("margin") ? "margin" : tasks[0]);
  window.addEventListener("hashchange",restoreURL);
  restoreURL();
}
