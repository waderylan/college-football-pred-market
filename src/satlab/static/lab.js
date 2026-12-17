"use strict";

(() => {
  const $ = selector => document.querySelector(selector);
  const esc = v => String(v ?? "—").replace(/[&<>"']/g, c =>
    ({"&":"&amp;", "<":"&lt;", ">":"&gt;", '"':"&quot;", "'":"&#39;"})[c]);
  const fmt = value => typeof value === "number"
    ? value.toLocaleString("en-US",{maximumFractionDigits:5}) : esc(value);
  const readable = s => s.replaceAll("_"," ");
  const kickoff = value => esc(String(value).replace("T"," ").replace(/:00\+00:00$/," UTC"));
  const taskLabel = key => window.ZOO?.tasks?.[key]?.label || readable(key);
  const modelLabel = key => window.ZOO?.model_info?.[key]?.label || window.MODEL_INFO?.[key]?.label || key;
  const stats = entries => `<dl>${entries.map(([k,v]) =>
    `<div><dt>${esc(k)}</dt><dd>${fmt(v)}</dd></div>`).join("")}</dl>`;
  const select = (id,label,list,chosen,display=String) =>
    `<label>${esc(label)}<select id="${id}">${list.map(v =>
      `<option value="${esc(v)}" ${String(chosen)===String(v)?"selected":""}>${esc(display(v))}</option>`
    ).join("")}</select></label>`;
  const loading = '<p role="status">Loading…</p>';
  const error = e => `<p role="alert">${esc(e.message)}</p>`;
  const table = (columns,rows) => rows.length ?
    `<div class="scroll" tabindex="0"><table><thead><tr>${columns.map(k => `<th>${esc(k)}</th>`).join("")}</tr></thead>
    <tbody>${rows.map(row => `<tr>${row.map(cell => `<td>${cell}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`
    : "<p>No matching records.</p>";
  function records(rows) {
    const keys = [...new Set(rows.flatMap(row => Object.keys(row)))];
    const order = k => k === "athlete_name" ? -2 : k === "team" ? -1 : k.endsWith("_id") ? 1 : 0;
    keys.sort((a,b)=>order(a)-order(b));
    return table(keys.map(readable), rows.map(row => keys.map(k =>
      k==="season" || k.endsWith("_id") ? esc(row[k]) :
        typeof row[k] === "object" && row[k] !== null ? esc(JSON.stringify(row[k])) : fmt(row[k]))));
  }

  let meta;
  const pending = new Map();
  async function api(path,params={},body) {
    const query = new URLSearchParams(Object.entries(params).filter(([,v])=>v !== ""));
    const response = await fetch("/api/"+path+(query.size ? "?"+query : ""), body ? {
      method:"POST",headers:{"Content-Type":"application/json","X-Lab-Token":meta.token},body:JSON.stringify(body)
    } : {});
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || response.statusText);
    return result;
  }
  async function load(id,path,params,render) {
    const pane = $(id);
    pane.innerHTML = loading;
    const request = api(path,params);
    pending.set(id,request);
    try {
      const data = await request;
      if (pending.get(id) === request) {
        pane.innerHTML = render(data);
        return data;
      }
    } catch(e) {
      if (pending.get(id) === request) pane.innerHTML = error(e);
    }
  }
  const teamFilter = id => select(id,"Team",["",...meta.teams.map(t => t.id)],"",
    value => value === "" ? "All teams" : meta.teams.find(t => t.id === value).name);
  const taskFilter = id => select(id,"Prediction task",Object.keys(meta.tasks),"margin",taskLabel);
  const heading = title => `<div class="headline"><h1>${title}</h1></div>`;

  function features() {
    $("#data").innerHTML = heading("Feature explorer") +
      `<div class="row filters">${taskFilter("profileTask")}<div id="variable"></div>
      ${select("profileYear","Season",["",...meta.seasons.slice().reverse()],"",v=>v||"All seasons")}
      ${teamFilter("profileTeam")}</div><div id="profile"></div>`;
    function refresh(reset) {
      const task = $("#profileTask").value;
      if (reset) $("#variable").innerHTML = select("feature","Feature",meta.tasks[task].features,null,readable);
      load("#profile","profile",{task,feature:$("#feature").value,season:$("#profileYear").value,
        team:$("#profileTeam").value},profile);
    }
    $("#data").onchange = e => refresh(e.target.id === "profileTask");
    $("#data").onclick = e => {
      if (e.target.dataset.feature) {
        $("#feature").value = e.target.dataset.feature;
        refresh(false);
        $("#feature").focus();
      }
    };
    refresh(true);
  }

  function bars(rows) {
    const max = Math.max(1,...rows.map(r => r.n));
    return `<div class="bars">${rows.map(r =>
      `<div><span>${esc(r.label)}</span><div><b style="width:${100*r.n/max}%"></b></div><strong>${fmt(r.n)}</strong></div>`
    ).join("")}</div>`;
  }

  function profile(p) {
    const bins = p.histogram.map(b => ({label:fmt(b.low)+" – "+fmt(b.high),n:b.n}));
    const max = Math.max(1,...bins.map(r => r.n));
    const variable = $("#feature").value;
    return stats([["Rows",p.rows],["Games",p.games],["Missing",p.missing],["Mean",p.mean],["Median",p.median],
      ["Std. deviation",p.std],["Minimum",p.min],["5th percentile",p.p05],["95th percentile",p.p95],["Maximum",p.max],
      ["Target correlation",p.correlation]]) +
      `<div class="split">
      <section><h2>${esc(readable(variable))}</h2><p>Rows per bin</p>
      ${bins.length ? `<div class="hist">${bins.map((b,i) =>
        `<button aria-label="${esc(b.label)} · ${fmt(b.n)} rows" style="height:${Math.max(1,b.n*100/max)}%"><span style="left:${i<bins.length/2?"0":"auto"}">${esc(b.label)} · ${fmt(b.n)}</span></button>`
      ).join("")}</div><div class="row"><span>${fmt(p.histogram[0].low)}</span><span class="right">${fmt(p.histogram.at(-1).high)}</span></div>
      <details><summary>Bin counts</summary>${bars(bins)}</details>` : "<p>No observations.</p>"}</section>
      <section><h2>Season breakdown</h2>${records(p.by_season)}</section>
      <section><h2>Feature statistics</h2><p>Select a feature to plot its distribution.</p>
      ${table(["Feature","Missing","Mean","Std. dev.","Target correlation"],p.features.map(f =>
        [`<button data-feature="${esc(f.name)}">${esc(readable(f.name))}</button>`,fmt(f.missing),fmt(f.mean),fmt(f.std),fmt(f.correlation)]))}</section>
      <section><h2>Target · ${esc(targets[$("#profileTask").value])}</h2>${p.target_counts.length?bars(p.target_counts):"<p>Continuous target. See target correlations in the feature statistics.</p>"}</section></div>`;
  }

  // Absolute yard coordinates keep both end zones fixed across possessions.
  function field(play,teams,dir) {
    const x = pos => 100+10*Math.max(0,Math.min(100,pos));
    const startSpot = play.before.spot;
    const endSpot = play.after.spot;
    const start = Number.isFinite(startSpot) ? x(startSpot) : null;
    const end = Number.isFinite(endSpot) ? x(endSpot) : null;
    const first = start !== null && dir && play.down && Number.isFinite(play.distance)
      ? x(startSpot+dir*play.distance) : null;
    let art = "";
    for (const [i,team] of teams.entries()) {
      art += `<rect x="${1100*i}" width="100" height="534" fill="${team.color}"/>
        <rect x="${1100*i}" width="100" height="534" fill="url(#chevron)"/>
        <text transform="translate(${i?1130:70},267) rotate(${i?90:-90})" font-size="60"
          stroke="#0006" stroke-width="5" paint-order="stroke" letter-spacing="7">${esc(team.abbr.slice(0,6))}</text>`;
    }
    for (let yard=0;yard<=100;yard+=5) {
      const pos = x(yard);
      if (yard%10===0 && yard<100) art+=`<rect x="${pos}" width="50" height="534" fill="#000" opacity=".075"/>`;
      art+=`<path d="M${pos} 0v534" stroke="white" stroke-width="${yard%10 ? 1.5 : 3}" opacity="${yard%10 ? .5 : .9}"/>`;
      if (yard>0 && yard<100 && yard%10===0) {
        const value = Math.min(yard,100-yard);
        const arrow = yard===50 ? "" : `<path d="M${pos+(yard<50?-40:40)} 445l${yard<50?12:-12} -7v14z"/>`;
        art+=`<g opacity=".9" font-size="44"><text x="${pos}" y="460">${value}</text>${arrow}
          <text transform="translate(${pos},74) rotate(180)">${value}</text></g>`;
      }
    }
    const line = (pos,color,marker) => `<g data-marker="${marker}"><path d="M${pos} 0v534" stroke="#0e201866" stroke-width="10"/>
      <path d="M${pos} 0v534" stroke="${color}" stroke-width="6"/></g>`;
    if (first !== null) art+=line(first,"#ffdb31","first-down");
    if (start !== null) art+=line(start,"#56bcff","scrimmage");
    if (!play.no_play && Number.isFinite(play.gain) && play.gain!==0 && start !== null && end !== null && start!==end) {
      const sign = Math.sign(end-start);
      const width = Math.abs(end-start);
      const head = Math.min(25,width);
      art+=`<path data-marker="gain" transform="translate(${start},267) scale(${sign},1)" d="M0 -15H${width-head}V-28L${width} 0L${width-head} 28V15H0Z"
        stroke="white" stroke-width="2" fill="${dir && dir!==sign?"#e24b32":"#89efb8"}"/>`;
    }
    const marker = end ?? start;
    if (marker!==null) {
      art+=`<g data-marker="ball" data-spot="${endSpot ?? startSpot}" transform="translate(${marker},267) rotate(-32)">
        <path d="M-33 0Q0 -42 33 0Q0 42 -33 0Z" fill="#7a351f" stroke="white" stroke-width="4"/>
        <path d="M-13 0h26M-8 -6v12M0 -6v12M8 -6v12" stroke="#fff" stroke-width="3"/></g>`;
    }
    return `<svg class="turf" viewBox="0 0 1200 534" role="img" aria-label="${esc(teams[0].abbr)} left end zone, ${esc(teams[1].abbr)} right. Start ${fmt(startSpot)}, end ${fmt(endSpot)} yards from home goal line.">
      <defs>
        <linearGradient id="grass" x2="0" y2="1"><stop stop-color="#195e44"/><stop offset=".5" stop-color="#287c4c"/><stop offset="1" stop-color="#18593e"/></linearGradient>
        <pattern id="ticks" width="10" height="534" patternUnits="userSpaceOnUse"><path d="M0 9v14M0 193v14M0 327v14M0 511v14" stroke="#fff" stroke-width="3"/></pattern>
        <pattern id="chevron" width="20" height="20" patternUnits="userSpaceOnUse" patternTransform="rotate(35)"><rect width="9" height="20" fill="#0002"/></pattern>
      </defs>
      <rect width="1200" height="534" fill="url(#grass)"/>
      <rect width="1000" x="100" height="534" fill="url(#ticks)"/>
      <g fill="white" text-anchor="middle" font-family="Arial, sans-serif" font-weight="900">${art}</g>
      <rect x="2" y="2" width="1196" height="530" fill="none" stroke="white" stroke-width="5"/>
      </svg>`;
  }

  let preferredModel;
  const algorithms = {
    ridge:["Linear regression","Add up weighted inputs. Regularization limits how much each input can affect the result."],
    poisson:["Count regression","Estimate the number of possessions from game and team statistics."],
    logistic:["Logistic regression","Estimate the chance of each outcome using weighted inputs."],
    catboost:["Boosted trees","Combine many small decision trees to capture interactions between inputs."],
    mean:["Simple average","Use the training average for every matchup."],
    empirical:["Field position rates","Count past outcomes from similar starting positions."],
    carry:["Recent leaders","Use recent first-half passing leaders to estimate who leads next."]
  };
  function gameTeams(game,data=game) {
    return ["home","away"].map((side,i)=>{
      const hex = data[side+"_color"];
      return {id:game[side+"_id"],name:(game[side] ?? game[side+"_name"]),abbr:data[side+"_abbr"] || (game[side] ?? game[side+"_name"]).slice(0,4).toUpperCase(),
        color:/^#[a-f0-9]{6}$/i.test(hex)?hex:(i?"#aa4024":"#2053a0")};
    });
  }
  const quarter = n => !Number.isInteger(n) ? "—" : n>4 ? "OT"+(n-4) : "Q"+n;
  function playPresentation(teams) {
    const teamFor = id => id==null ? undefined : teams.find(t=>String(t.id)===String(id));
    const direction = team => team ? (team===teams[0] ? 1 : -1) : 0;
    const down = p => p.down>0 ? (["","1st","2nd","3rd","4th"][p.down]||p.down)+" & "+(p.distance??"unknown") : "Down unknown";
    const spot = pos => !Number.isFinite(pos) ? "unknown" : pos===50 ? "50" :
      teams[pos<50?0:1].abbr+" "+fmt(Math.abs(pos<50?pos:100-pos));
    const signed = n => (n>0?"+":"")+fmt(n);
    const possession = team => team ? (direction(team)<0 ? "← "+team.abbr : team.abbr+" →") : "Possession unknown";
    const teamLabel = (text,team) => `<span class="play-side"${team ? ` style="--team-color:${team.color}"` : ""}>${esc(text)}</span>`;
    function penaltyLine(penalty) {
      if (!penalty) return "";
      const team = teamFor(penalty.team_id);
      const name = penalty.name || "Penalty";
      const offense = team ? `${name} on ${team.abbr}` : name;
      const status = {declined:"declined",offsetting:"offsetting penalties",unknown:"enforcement unknown"}[penalty.status];
      if (penalty.status!=="accepted") {
        if (penalty.status==="offsetting" && !penalty.name) return "Offsetting penalties";
        return [offense,status].filter(Boolean).join(" · ");
      }
      return [offense,Number.isFinite(penalty.yards) ? `${fmt(penalty.yards)} yd` : "",
        Number.isFinite(penalty.spot) ? `ball at ${spot(penalty.spot)}` : ""].filter(Boolean).join(" · ");
    }
    function playSummary(play) {
      const p = play.summary;
      const team = teamFor(p.before.team_id);
      const nextTeam = teamFor(p.after.team_id);
      const kickoff = p.action==="Kickoff";
      const kicker = teamFor(p.kicking_team_id);
      const receiver = teamFor(p.receiving_team_id);
      const kickRoles = `Kicking ${kicker?.abbr ?? "unknown"} · Receiving ${receiver?.abbr ?? "unknown"}`;
      const change = !p.no_play && !kickoff && team && nextTeam && team!==nextTeam;
      const side = kickoff ? kickRoles : possession(team);
      const result = p.result===p.action ? "" : p.result;
      const action = !change && result.startsWith(p.action+" ") ? "" : p.action;
      const creditedYards = !p.no_play && Number.isFinite(p.gain) ? `${signed(p.gain)} yd` : "";
      const context = [kickoff ? "" : down(p),`Start ${spot(p.before.spot)}`,p.action==="Punt" ? kickRoles : ""].filter(Boolean).join(" · ");
      const consequence = penaltyLine(p.penalty) || (p.no_play && Number.isFinite(p.after.spot) ? `Ball at ${spot(p.after.spot)}` : "");
      const credit = creditedYards && p.gain!==0 && creditedYards!==result ? `<span class="play-credit">${creditedYards}</span>` : "";
      const resultClass = creditedYards===result || result==="No gain" ? "play-credit" : "play-result";
      return `<span class="play-meta">${quarter(play.period)} ${esc(play.clock ?? "Clock unknown")}</span>
        <span class="play-headline">${teamLabel(side,kickoff ? kicker : team)}${action ? ` · ${esc(action)}` : ""}
          ${!change && result ? ` · <strong class="${resultClass}"${p.no_play ? ' data-no-play' : ''}>${esc(result)}</strong>` : ""}${credit ? ` ${credit}` : ""}</span>
        ${change ? `<strong class="play-change">${esc(team.abbr)} → ${esc(nextTeam.abbr)}${result ? ` · ${esc(result)}` : ""}</strong>` : ""}
        <span class="play-context">${esc(context)}</span>
        ${consequence ? `<span class="play-consequence">${esc(consequence)}</span>` : ""}`;
    }
    return {teamFor,direction,down,spot,signed,possession,playSummary};
  }

  function playByPlay(game,data) {
    const {plays,forecast} = data;
    const player = $("#player");
    if (!plays?.length) {
      player.innerHTML = "<p>No play-by-play records for this game.</p>" +
        (forecast?.rows?.length ? table(["Target","Prediction","Actual"],forecast.rows.map(r=>
          [esc(r.label),esc(r.prediction),esc(r.actual)])) : "");
      return;
    }
    const teams = gameTeams(game,data);
    const distinct = key => [...new Set(plays.map(p=>p[key]).filter(v=>v!=null))];
    const nextPlay = new Map(plays.map((p,i)=>[p,plays[i+1]]));
    const drives = distinct("drive_id");
    const driveName = id => {
      if (!id) return "All drives";
      const p = plays.find(p=>p.drive_id===id);
      const team = teams.find(t=>t.id===p.team_id);
      return "#"+(drives.indexOf(id)+1)+" · "+quarter(p.period)+" "+(team?.abbr||"");
    };
    const {teamFor,direction,signed,playSummary} = playPresentation(teams);
    function winChange(play,selected) {
      const team = teamFor(play.summary.before.team_id);
      const next = nextPlay.get(play);
      const label = team ? `${team.abbr} win chance` : "Offensive win chance";
      const reason = !team ? "Snap possession unknown" : !Number.isFinite(play.home_win) ? "No before-play estimate" :
        !next ? "Last recorded play" : next.number!==play.number+1 ? "Gap in play records" :
        !Number.isFinite(next.home_win) ? "No estimate for the next recorded play" : "";
      if (reason) return selected ? `<span class="play-win-change">${esc(label)} unavailable · ${reason}</span>` : "";
      const percent = home => 100 * (team===teams[0] ? home : 1-home);
      const before = percent(play.home_win);
      const after = percent(next.home_win);
      const delta = Math.round((after-before)*10)/10;
      const change = `${delta>0 ? "+" : delta<0 ? "−" : ""}${Math.abs(delta).toFixed(1)} pp`;
      const values = `${before.toFixed(1)}% → ${after.toFixed(1)}%`;
      return `<span class="play-win-change">${esc(label)} · ${selected ? "Before play → Next snap · " : ""}${values} · <b>${change}</b></span>`;
    }
    const options = [...(data.pregame || [])];
    const params = comparison?.params;
    const modelName = m => m.inspected ? m.name : m.saved_id ? m.name+" · saved" :
      window.MODEL_INFO?.[m.model]?.label || m.name || m.model;
    const identity = m=>JSON.stringify([m.saved_id||m.model,m.pool]);
    const history = pool=>pool==="full"?"Full history":"Last three seasons";
    let chosen = options.findIndex(m=>identity(m)===preferredModel);
    if (chosen<0) chosen = options.findIndex(m=>m.model==="t02" && m.pool==="full");
    if (forecast?.task==="margin") {
      const savedID = params?.saved || params?.job;
      chosen = options.findIndex(m=>savedID ? m.saved_id===savedID :
        (m.model===params?.model && m.pool===params?.pool));
      if (chosen===-1) {
        chosen = options.length;
        options.push({name:comparison.name,home_win:forecast.home_win,inspected:true,
          model:params.job, pool:comparison.spec?.pool || params.pool || "full"});
      }
    }
    chosen = Math.max(chosen,0);
    const runFor = m=>m.inspected ? comparison.spec : m.saved_id ?
      meta.saved.find(r=>r.saved_id===m.saved_id) : window.ZOO.runs.find(r=>
        r.task==="margin" && r.pool===m.pool && r.model===m.model && r.season===game.season);
    const leaders = (pool,metric)=>window.ZOO.summary.filter(r=>r.task==="margin" &&
      r.pool===pool && Number.isFinite(r.metrics[metric])).sort((a,b)=>a.metrics[metric]-b.metrics[metric])[0]?.model;
    const details = options.map(m=>{
      const run = runFor(m);
      const info = window.MODEL_INFO?.[m.model];
      const inputs = (run?.features || []).map(readable);
      const algorithm = algorithms[run?.algorithm]?.[0] || run?.algorithm || "Custom";
      const purpose = info?.purpose || algorithm+" · "+(inputs.slice(0,3).join(", ") || "no inputs")+
        (inputs.length>3?" +"+(inputs.length-3):"");
      const mae = run?.metrics?.mae;
      const tags = [];
      if (m.model==="elo") tags.push("Baseline");
      if (m.model===leaders(m.pool,"mae")) tags.push("Lowest historical margin error");
      if (m.model===leaders(m.pool,"brier")) tags.push("Lowest historical probability error");
      return {purpose,inputs,tag:tags.join(" · "),error:Number.isFinite(mae)?mae.toFixed(2)+" pts":"Unavailable"};
    });
    function selection() {
      const m = options[chosen];
      $("#before").innerHTML = chance("Pregame",m?.home_win);
      if (!m) return;
      $("#currentModel").innerHTML = `<div class="row"><b>${esc(modelName(m))}</b>
        <button id="changeModel" class="right" aria-haspopup="dialog">Change model</button></div>
        <p>${esc(details[chosen].purpose)}</p><small>${history(m.pool)} · ${esc(game.season)} margin error ${details[chosen].error}</small>`;
      $("#changeModel").onclick = ()=>{
        $("#modelHistory").value = m.pool;
        $("#modelSearch").value = "";
        $("#showAllModels").checked = false;
        choices();
        $("#modelDialog").showModal();
        $("#modelChoices").scrollTop = 0;
      };
    }
    function choices() {
      const query = $("#modelSearch").value.trim().toLowerCase();
      const all = $("#showAllModels").checked || query;
      const historyPool = $("#modelHistory").value;
      const order = options.map((m,i)=>({i,priority:i===chosen?0:
        m.model===leaders(historyPool,"mae")?1:m.model===leaders(historyPool,"brier")?2:m.model==="elo"?3:4}));
      const cards = order.sort((a,b)=>a.priority-b.priority).map(({i})=>{
        const m = options[i];
        if (m.pool!==historyPool) return "";
        const {purpose,inputs,tag,error} = details[i];
        if (!all && !m.saved_id && !m.inspected && i!==chosen && !tag && !["rolling5","stack","t02","t02_graph"].includes(m.model)) return "";
        if (query && ![modelName(m),m.model,purpose,tag,...inputs].join(" ").toLowerCase().includes(query)) return "";
        const pct = Number.isFinite(m.home_win) ?
          `${esc(teams[0].abbr)} ${(100*m.home_win).toFixed(1)}% · ${esc(teams[1].abbr)} ${(100*(1-m.home_win)).toFixed(1)}%` : "No prediction";
        return `<button data-choice="${i}" data-key="${esc(m.model)}" aria-pressed="${chosen===i}">
          <b>${esc(modelName(m))}${chosen===i?" ✓":""}</b>
          <span>${esc(purpose)}</span>
          ${tag?`<small>${esc(tag)}</small>`:""}
          <strong>${pct}</strong><span>${esc(game.season)} margin error · ${error}</span></button>`;
      });
      $("#modelChoices").innerHTML = cards.join("") || "<p>No matches. Try another name or training history.</p>";
    }
    function chance(title,probability) {
      if (!Number.isFinite(probability)) {
        return `<div class="chance"><b>${title}</b><p>${title==="Pregame"?"No pregame prediction for this game." :
          live?"No estimate for this play. The model skips kickoffs, conversions, overtime and plays without a usable game state." :
          "The in-game model is unavailable for this game."}</p></div>`;
      }
      const home = Math.round(probability*1000)/10;
      const favorite = home===50 ? "Even" : esc(teams[home>50?0:1].abbr)+" favored";
      return `<div class="chance"><div class="row"><b>${title}</b><span class="right">${favorite}</span></div>
        <div class="percent"><div>${esc(teams[0].abbr)} <strong>${home.toFixed(1)}%</strong></div>
        <div><strong>${(100-home).toFixed(1)}%</strong> ${esc(teams[1].abbr)}</div></div>
        <div class="bar" style="background:${teams[1].color}"><div style="width:${home}%;background:${teams[0].color}"></div></div></div>`;
    }
    const live = data.in_game;
    let filtered, index;
    player.innerHTML = `<div class="replayGrid">
      <div class="fieldColumn"><div id="stepper" class="row"><button id="prev">← Previous</button><span id="position"></span><button id="next">Next →</button></div>
      <div id="board"></div>
      <div id="moment"><div id="fieldView"></div>
        <div id="selectedPlay" aria-live="polite"></div>
        <details id="fullDescription"><summary>Full description</summary><p></p><small id="playEpa" hidden></small></details>
      </div></div><div class="sideColumn">
      <div id="odds">
        <h2>Win chances</h2>
        <div id="currentModel"></div>
        <div id="before"></div><div id="live" aria-live="polite"></div>
        <details><summary>How these chances work</summary>
        <p>The pregame forecast stays fixed. A separate model trained on historical plays updates the estimate before each play in regulation.</p>
        <p>Play changes compare consecutive recorded plays from the snap offense’s perspective. Percentage points measure the difference between the two estimates.</p>
        ${live?`<p>Training seasons · ${esc(live.train_seasons.join(", "))}</p>${stats([["Test games",live.eval_games],["Log loss",live.log_loss],["Brier score",live.brier]])}`:""}
        </details>
        <div id="projection"></div>
      </div>
      <div id="playList">
      <details><summary>Filter plays</summary><div class="row filters">
      ${select("period","Quarter",["",...distinct("period")],"",n=>n?quarter(n):"All quarters")}
      ${select("drive","Drive",["",...drives],"",driveName)}
      ${select("possession","Possession",["",...teams.map(t=>t.id)],"",v=>teams.find(t=>t.id===v)?.name||"Both teams")}
      ${select("kind","Plays",["","Scores","Turnovers","10+ yards",...new Set(plays.map(p=>p.summary.action))],"",v=>v||"All plays")}
      <button id="clearPlays">Reset</button></div></details>
      <div id="feed" aria-label="Play feed"></div></div></div></div>
      <dialog id="modelDialog" aria-labelledby="pickTitle"><form method="dialog"><button>Close ×</button></form>
      <h2 id="pickTitle">Choose a pregame model</h2>
      <p>Compare win chances for this game. Margin error measures how far the predicted scoring margin was off, on average, in ${esc(game.season)}. Lower is better.</p>
      <div class="row" id="choiceFilters">${select("modelHistory","Training history",[...new Set(options.map(m=>m.pool))],null,history)}
      <label>Search all models<input type="search" id="modelSearch" placeholder="Name or input"></label>
      <label><input type="checkbox" id="showAllModels"> Show all</label></div>
      <div id="modelChoices"></div>
      <small>Historical labels compare average margin error and Brier score across evaluation seasons, excluding the stress test. They describe past results. Your choice only changes the pregame forecast.</small>
      </dialog>`;
    selection();
    $("#choiceFilters").oninput = choices;
    $("#modelChoices").onclick = e=>{
      const button = e.target.closest("[data-choice]");
      if (!button) return;
      chosen = Number(button.dataset.choice);
      if (!options[chosen].inspected) preferredModel = identity(options[chosen]);
      $("#modelDialog").close();
      selection();
      $("#changeModel").focus({preventScroll:true});
    };
    let activeRow;
    function draw(i) {
      index = i;
      const p = filtered[i];
      $("#position").textContent = p ? "Play "+(i+1)+" of "+filtered.length : "0 plays";
      $("#prev").setAttribute("aria-disabled",String(i<=0));
      $("#next").setAttribute("aria-disabled",String(i>=filtered.length-1));
      $("#projection").innerHTML = "";
      $("#live").innerHTML = p ? chance("Before play · In-game model",p.home_win) : "";
      $("#fullDescription").hidden = !p;
      if (!p) {
        $("#board").innerHTML = "";
        $("#fieldView").innerHTML = "";
        $("#selectedPlay").textContent = "No matching plays. Try another filter.";
        return;
      }
      const summary = p.summary;
      const dir = direction(teamFor(summary.before.team_id));
      const score = (t,n) => `<div style="border-color:${t.color}"><span>${esc(t.name)}</span><b>${fmt(n)}</b></div>`;
      $("#board").innerHTML = `<div class="scoreboard">${score(teams[0],summary.before.home_score)}
        <div><small>${quarter(p.period)}</small><b>${esc(p.clock)}</b></div>${score(teams[1],summary.before.away_score)}</div>`;
      $("#fieldView").innerHTML = `${field(summary,teams,dir)}
        <div class="row fieldKey"><span>Scrimmage</span><span>First down</span><span>Ball at end or last known spot</span></div>`;
      $("#selectedPlay").innerHTML = playSummary(p) + winChange(p,true) + (!summary.no_play && summary.scoring ?
        `<b>After play · ${esc(teams[0].abbr)} ${fmt(summary.after.home_score)} – ${esc(teams[1].abbr)} ${fmt(summary.after.away_score)}</b>` : "");
      $("#fullDescription p").textContent = p.text || "Description unavailable.";
      const epa = $("#playEpa");
      epa.hidden = summary.no_play || !Number.isFinite(p.epa);
      epa.textContent = epa.hidden ? "" : `Provider EPA ${signed(Number(p.epa.toFixed(2)))}`;
      if (forecast && forecast.task!=="margin") {
        const predictions = forecast.rows.filter(r=>forecast.task!=="drive" ||
          (p.drive_id!=null && String(r.drive_id)===String(p.drive_id)));
        $("#projection").innerHTML = `<div class="modelCard"><strong>${esc(comparison?.name || forecast.name)}</strong>
          <p>${forecast.task==="drive"?"Drive start":"Pregame"} · ${esc(taskLabel(forecast.task))}</p>
          ${predictions.length ? predictions.map(r=>`<div><b>${esc(r.label)} · ${esc(r.prediction)}</b>
            <details><summary>Outcome and details</summary><p>Actual · ${esc(r.actual)}</p>
            ${r.probabilities?.length?table(["Result","Chance"],r.probabilities.map(o=>[esc(o.label),(o.probability*100).toFixed(1)+"%"])):""}</details></div>`).join("") : "<p>No prediction for this drive.</p>"}</div>`;
      }
      const feed = $("#feed");
      activeRow?.removeAttribute("aria-current");
      activeRow = feed.children[i];
      activeRow.setAttribute("aria-current","step");
      if (activeRow.offsetTop < feed.scrollTop || activeRow.offsetTop+activeRow.offsetHeight > feed.scrollTop+feed.clientHeight)
        feed.scrollTop = activeRow.offsetTop-feed.clientHeight/3;
    }
    function filter(initial=false) {
      const current = filtered?.[index];
      const period = $("#period").value;
      const drive = $("#drive").value;
      const team = $("#possession").value;
      const kind = $("#kind").value;
      filtered = plays.filter(p=>
        (!period || String(p.period)===period) &&
        (!drive || String(p.drive_id)===drive) &&
        (!team || String(p.summary.before.team_id)===team) &&
        (!kind || (kind==="Scores"?p.summary.scoring:kind==="Turnovers"?p.summary.turnover:kind==="10+ yards"?p.summary.gain>=10:p.summary.action===kind)));
      $("#feed").innerHTML = filtered.map((p,i)=>
        `<button data-play="${i}">${playSummary(p)}${winChange(p,false)}</button>`).join("");
      const match = initial ? filtered.findIndex(p=>Number.isFinite(p.home_win)) : filtered.indexOf(current);
      draw(Math.max(0,match));
    }
    player.onchange = e=>{
      if (!e.target.matches("#playList select")) return;
      if (e.target.id==="period") $("#drive").value="";
      if (e.target.id==="drive") $("#period").value="";
      filter();
    };
    $("#clearPlays").onclick = () => {
      player.querySelectorAll("#playList select").forEach(el=>el.value="");
      filter();
    };
    $("#prev").onclick = ()=>{ if (index>0) draw(index-1); };
    $("#next").onclick = ()=>{ if (index<filtered.length-1) draw(index+1); };
    $("#feed").onclick = e=>{
      const button=e.target.closest("button");
      if (button) draw(Number(button.dataset.play));
    };
    filter(true);
  }

  let comparison;
  document.addEventListener("click",e=>{
    const button = e.target.closest("[data-inspect]");
    if (!button) return;
    comparison = JSON.parse(button.dataset.inspect);
    delete $("#games").dataset.ready;
    location.hash = "games";
  });

  function liveGames(root) {
    const el = id => root.querySelector("#"+id);
    root.innerHTML = `<section>
      <div class="row"><h2>Live games</h2><button id="liveChangeGame" class="right" hidden>Change game</button></div>
      <p id="liveTiming">Live timing unverified</p>
      <p id="liveStatus" role="status"></p>
      <div id="livePicker"><label>Game status
        <select id="liveGameFilter"><option value="active">In progress</option><option value="scheduled">Scheduled</option>
          <option value="final">Final</option><option value="unconfirmed">Unconfirmed</option><option value="">All games</option></select>
      </label><button id="liveOpenFeed" class="right" hidden>Open Feed status</button><div id="liveMatchups"></div></div>
      <div id="liveMatch" hidden>
        <h3 id="liveTitle"></h3>
        <div class="replayGrid">
          <div><div class="row"><b id="liveView">Current situation</b><button class="right" id="followLive" aria-disabled="true">Follow live</button></div>
            <div id="liveField"></div><div id="livePlaySummary" hidden></div>
            <details id="liveDescription" hidden><summary>Full play description</summary><p></p></details>
          </div>
          <div><div id="liveOdds"><h2>Current game win chances</h2>
            <label>Change model<select id="liveModel"></select></label>
            <div id="livePregame"></div><div id="liveNextSnap"></div>
            <div id="liveFreshness"></div>
            <details id="liveEvidence"><summary>Forecast evidence</summary><div></div></details>
          </div><h3>Completed plays</h3><div id="livePlayList" aria-label="Completed plays"></div></div>
        </div>
      </div>
    </section>`;
    let game, detail, cursor = 0, model = "", selected = null, active = false, generation = 0, timer;
    let matchups = [], listMarkup, modelMarkup, fieldMarkup;
    const history = new Map();
    const sec = value => Number.isFinite(value) ? `${fmt(Math.max(0,Math.floor(value)))} s` : "unknown";
    const age = time => (Date.now()-Date.parse(time))/1000;
    const stamp = time => time ? kickoff(time) : "unknown";
    const gameStatus = value => !value ? "Game status unknown" : value==="active" ? "In progress" :
      readable(value[0].toUpperCase()+value.slice(1));
    const reasonText = reason => ({
      stale_response:"Last valid update is over 15 seconds old",
      disconnected:"Feed disconnected",
      inconsistent:"Game state is inconsistent",
      conflicting_situation:"Game state and situation disagree",
      no_model:"No compatible pinned model",
      pregame:"Waiting for the game to start",
      overtime:"Overtime",
      final:"Game final"
    })[reason] || (reason ? readable(reason) : "Estimate unavailable");
    const score = (team,value) => `<div style="border-color:${team.color}"><span>${esc(team.name)}</span><b>${fmt(value)}</b></div>`;
    const playID = play => String(play.play_id ?? play.number);
    function drawField() {
      if (!detail) return;
      const teams = gameTeams(detail.game);
      const {teamFor,direction,down,spot,possession,playSummary} = playPresentation(teams);
      const play = detail.plays.find(p=>playID(p)===selected);
      const state = detail.state;
      el("followLive").setAttribute("aria-disabled",String(selected===null));
      el("liveView").textContent = play ? "Completed play" : "Current situation";
      el("liveDescription").hidden = el("livePlaySummary").hidden = !play;
      if (play) {
        el("livePlaySummary").innerHTML = playSummary(play);
        el("liveDescription").querySelector("p").textContent = play.text || "Description unavailable.";
      }
      const current = state ? {before:{spot:state.spot},after:{},down:state.down,distance:state.distance} : null;
      const board = play?.summary.before || state;
      if (!board) {
        el("liveField").textContent = "Waiting for a game update.";
        fieldMarkup = undefined;
        return;
      }
      const team = teamFor(play ? play.summary.before.team_id : state.possession_id);
      const markup = `<div class="scoreboard">${score(teams[0],board.home_score)}
        <div><small>${quarter(play?.period ?? state?.period)}</small><b>${esc(play?.clock ?? state?.clock)}</b></div>
        ${score(teams[1],board.away_score)}</div>
        ${field(play?.summary || current,teams,direction(team))}
        ${play ? "" : `<p class="play-context">${esc(possession(team))} · ${esc(down(state))} · Ball at ${esc(spot(state.spot))}</p>`}`;
      if (fieldMarkup!==markup) {
        fieldMarkup = markup;
        el("liveField").innerHTML = markup;
      }
      for (const button of el("livePlayList").children) {
        if (button.dataset.livePlay===selected) button.setAttribute("aria-current","step");
        else button.removeAttribute("aria-current");
      }
    }
    function forecastMarkup(title,forecast,teams) {
      const value = forecast?.probability;
      return `<div class="chance"><b>${title}</b>
        ${Number.isFinite(value) ? `<div class="percent"><span>${esc(teams[0].abbr)} <strong>${(value*100).toFixed(1)}%</strong></span>
        <span><strong>${((1-value)*100).toFixed(1)}%</strong> ${esc(teams[1].abbr)}</span></div>` :
        `<p>${esc(reasonText(forecast?.reason))}</p>`}
        <small>Model ${esc(forecast?.model_id ?? "unknown")} · Produced ${stamp(forecast?.produced_at)}</small>
        ${forecast?.retrospective ? "<p>Calculated retrospectively</p>" : ""}</div>`;
    }
    function drawOdds(disconnected=false) {
      if (!detail) return;
      const {pregame,in_game: nextSnap,state} = detail;
      const teams = gameTeams(detail.game);
      const ready = disconnected ? {reason:"disconnected",model_id:nextSnap?.model_id} : nextSnap;
      const key = nextSnap?.model_id || "";
      if (Number.isFinite(ready?.probability)) history.set(key,ready);
      const previous = nextSnap?.last_valid || history.get(key);
      el("livePregame").innerHTML = forecastMarkup("Pregame",pregame,teams);
      const paused = !Number.isFinite(ready?.probability) && (state?.lifecycle==="active" || disconnected);
      el("liveNextSnap").innerHTML = forecastMarkup(paused ? "Before next snap · paused" : "Before next snap",ready,teams) +
        (!Number.isFinite(ready?.probability) && Number.isFinite(previous?.probability) ?
          forecastMarkup("Last valid estimate · history",previous,teams) : "");
      el("liveFreshness").innerHTML = `<p>Last valid update ${stamp(state?.updated_at)} · age ${sec(state?.age_seconds ?? age(state?.updated_at))}<br>
        Provider lag ${sec(state?.provider_lag_seconds)}</p>`;
      const evidence = ready?.decision_seq!=null ? ready : previous;
      el("liveEvidence").hidden = evidence?.decision_seq==null;
      el("liveEvidence").querySelector("div").innerHTML = evidence ? stats([
        ["Decision cursor",evidence.decision_seq],["Snap ID",evidence.snap_id],
        ["Observation provenance",evidence.provenance],["Feature hash",evidence.feature_hash],
        ["Model digest",evidence.model_digest]
      ].filter(([,value])=>value!=null)) : "";
    }
    function drawDetail(updatePlays) {
      const teams = gameTeams(detail.game);
      const {playSummary} = playPresentation(teams);
      const choices = detail.models || [];
      const names = {pregame:"Pregame",presnap:"Before next snap"};
      const options = choices.map(m=>`<option value="${esc(m.id)}">${esc(m.name)}${names[m.horizon] ? " · "+names[m.horizon] : ""}</option>`).join("");
      const chooser = el("liveModel");
      if (options!==modelMarkup) {
        modelMarkup = options;
        chooser.innerHTML = options;
        chooser.value = model || detail.in_game?.model_id || choices[0]?.id || "";
        chooser.disabled = choices.length<2;
      }
      const rows = updatePlays ? detail.plays.map(p=>`<button data-live-play="${esc(playID(p))}">${playSummary(p)}</button>`).join("") : listMarkup;
      if (updatePlays && rows!==listMarkup) {
        listMarkup = rows;
        const list = el("livePlayList");
        const focused = list.contains(document.activeElement) ? document.activeElement.dataset.livePlay : null;
        const scroll = list.scrollTop;
        list.innerHTML = rows;
        list.scrollTop = selected===null ? list.scrollHeight : scroll;
        [...list.children].find(button=>button.dataset.livePlay===focused)?.focus({preventScroll:true});
      }
      drawField();
      drawOdds();
    }
    const matchID = game => JSON.stringify([game.recording_id,game.game_id]);
    function drawMatchups() {
      const filter = el("liveGameFilter").value;
      const shown = matchups.filter(g=>!filter || g.lifecycle===filter || (filter==="active" && g.lifecycle==="halftime"));
      const markup = shown.map(g=>`<button data-live-game="${esc(matchID(g))}">
        <b>${esc(g.away_name)} at ${esc(g.home_name)}</b>
        <span>${esc(gameStatus(g.lifecycle))}${g.last_known_lifecycle ? " · Last seen "+esc(gameStatus(g.last_known_lifecycle).toLowerCase()) : ""}
          · ${fmt(g.away_score)}–${fmt(g.home_score)} · ${quarter(g.period)} ${esc(g.clock)}</span>
        <small>Update age <span data-update-age="${esc(g.updated_at ?? "")}"></span></small></button>`).join("");
      const list = el("liveMatchups");
      if (markup!==listMarkup) {
        listMarkup = markup;
        const focused = list.contains(document.activeElement) ? document.activeElement.dataset.liveGame : null;
        list.innerHTML = markup;
        [...list.children].find(button=>button.dataset.liveGame===focused)?.focus({preventScroll:true});
      }
      list.querySelectorAll("[data-update-age]").forEach((update,i)=>{
        update.textContent = sec(shown[i].age_seconds ?? age(update.dataset.updateAge));
      });
      el("liveOpenFeed").hidden = !!shown.length;
      const status = shown.length ? "" : matchups.length ?
        (filter==="active" ? "No confirmed games in progress. Check other statuses for recorded games." : "No recorded games with this status.") :
        "No recorded games. Open Feed status to start a recording.";
      if (el("liveStatus").textContent!==status) el("liveStatus").textContent = status;
    }
    async function poll(ticket) {
      if (!active || ticket!==generation || !root.isConnected) return;
      if (root.closest("#games").hidden) {
        timer = setTimeout(()=>poll(ticket),2000);
        return;
      }
      try {
        const response = game ? await api("live/game",{recording:game.recording_id,game:game.game_id,after:cursor,model}) :
          await api("live/games");
        if (!active || ticket!==generation || !root.isConnected) return;
        el("liveTiming").hidden = response.timing_verified===true;
        if (game) {
          if (response.game) {
            const updatePlays = !detail || response.changed!==false;
            detail = response;
            cursor = response.cursor;
            drawDetail(updatePlays);
          }
          const status = response.state?.lifecycle ? gameStatus(response.state.lifecycle) : "Waiting for a game update.";
          if (el("liveStatus").textContent!==status) el("liveStatus").textContent = status;
        } else {
          matchups = response.games;
          drawMatchups();
        }
      } catch (error) {
        if (!active || ticket!==generation || !root.isConnected) return;
        el("liveStatus").textContent = "Feed disconnected · "+error.message;
        drawOdds(true);
      }
      if (active && ticket===generation) timer = setTimeout(()=>poll(ticket),2000);
    }
    function refresh() {
      clearTimeout(timer);
      if (active) poll(++generation);
    }
    el("liveMatchups").onclick = event=>{
      const button = event.target.closest("[data-live-game]");
      if (!button) return;
      game = matchups.find(match=>matchID(match)===button.dataset.liveGame);
      detail = null;
      cursor = 0;
      model = "";
      selected = null;
      listMarkup = modelMarkup = fieldMarkup = undefined;
      history.clear();
      for (const id of ["livePlayList","liveNextSnap","livePregame","liveFreshness","liveModel"]) el(id).innerHTML = "";
      el("livePlaySummary").hidden = el("liveDescription").hidden = true;
      el("liveEvidence").hidden = true;
      el("liveEvidence").open = false;
      el("liveDescription").open = false;
      el("livePicker").hidden = true;
      el("liveMatch").hidden = el("liveChangeGame").hidden = false;
      el("liveTitle").textContent = game.away_name+" at "+game.home_name;
      el("liveField").textContent = "Waiting for a game update.";
      el("liveChangeGame").focus();
      refresh();
    };
    el("liveChangeGame").onclick = ()=>{
      game = detail = null;
      el("liveMatch").hidden = el("liveChangeGame").hidden = true;
      el("livePicker").hidden = false;
      el("liveMatchups").querySelector("button")?.focus();
      refresh();
    };
    el("liveGameFilter").onchange = drawMatchups;
    el("liveOpenFeed").onclick = ()=>$("#feedStatus").click();
    el("liveModel").onchange = event=>{
      model = event.target.value;
      cursor = 0;
      refresh();
    };
    el("livePlayList").onclick = event=>{
      const button = event.target.closest("[data-live-play]");
      if (!button) return;
      selected = button.dataset.livePlay;
      drawField();
    };
    el("followLive").onclick = ()=>{
      selected = null;
      drawField();
    };
    return visible=>{
      active = visible;
      generation++;
      refresh();
    };
  }

  function games() {
    const root = $("#games");
    root.innerHTML = `<nav class="row" id="gameModes" aria-label="Game mode">
      <button id="liveGames" aria-pressed="false">Live</button><button id="replayGames" aria-pressed="true">Archive</button>
      <button id="recordingReplay" aria-pressed="false">Replay</button></nav>
      <div id="liveMode" hidden></div><div id="replayMode"></div><div id="sealedMode" hidden></div>`;
    let showLive;
    function mode(live, sealed=false) {
      $("#liveMode").hidden = !live;
      $("#replayMode").hidden = live || sealed;
      $("#sealedMode").hidden = !sealed;
      $("#liveGames").setAttribute("aria-pressed",String(live));
      $("#replayGames").setAttribute("aria-pressed",String(!live && !sealed));
      $("#recordingReplay").setAttribute("aria-pressed",String(sealed));
      if (live) showLive ??= liveGames($("#liveMode"));
      if (sealed && !$("#sealedMode").dataset.ready) {
        window.mountRecordingReplay($("#sealedMode"));
        $("#sealedMode").dataset.ready = "true";
      }
      showLive?.(live);
    }
    $("#liveGames").onclick = ()=>mode(true);
    $("#replayGames").onclick = ()=>mode(false);
    $("#recordingReplay").onclick = ()=>mode(false,true);
    replayGames();
  }

  window.drawRecordedField = (target,data) => {
    const state=data.state;
    const teams=gameTeams(data.game);
    const dir = state.possession_id == null ? 0 : String(state.possession_id)===String(teams[0].id) ? 1 : -1;
    target.innerHTML=field({before:{spot:state.spot},after:{},down:state.down,distance:state.distance},teams,dir);
  };

  function replayGames() {
    if (meta.demo) {
      $("#replayMode").innerHTML = heading("Recording demo") +
        '<section><p>The demo uses invented game packets. Open <strong>Feed status</strong> to start recording.</p></section>';
      return;
    }
    const years = meta.seasons.slice().sort((a,b)=>b-a);
    const season = comparison?.season ?? (years.includes(2025)?2025:years[0]);
    $("#replayMode").innerHTML = '<div id="comparison"></div>' +
      `<div id="welcome">
      <div class="welcomeBanner">
        <svg viewBox="0 0 420 240" aria-hidden="true">
          <defs><pattern id="yardGrid" width="100" height="260" patternUnits="userSpaceOnUse">
            <path d="M0 0V260M50 0V260" stroke="white" stroke-width="2" opacity=".28"/>
            <path d="M0 68H100M0 190H100" stroke="white" stroke-width="10" stroke-dasharray="1 9" opacity=".65"/>
          </pattern></defs>
          <g transform="translate(35 -10) skewX(-14)"><rect width="500" height="260" fill="url(#yardGrid)"/>
          <g fill="#ffffff88" font-size="40" font-weight="900" text-anchor="middle">
          <text x="100" y="236">40</text><text x="200" y="236">50</text><text x="300" y="236">40</text></g>
          <g stroke="#fff" stroke-width="4" fill="none"><circle cx="100" cy="126" r="11"/>
          <circle cx="100" cy="166" r="11"/><circle cx="100" cy="91" r="11"/>
          <path d="M148 80l20 20m0 -20-20 20M191 145l20 20m0-20-20 20M272 111l20 20m0-20-20 20"/></g>
          <path d="M116 126h100q12 0 20 -10l63 -78" stroke="#ffac51" stroke-width="5" fill="none" stroke-dasharray="10 6"/>
          <path d="M278 40l28 -11 -5 30z" fill="#ffac51"/></g>
        </svg>
        <div><b>COLLEGE FOOTBALL</b><h1>Choose a game</h1>
        <p>Explore play-by-play, final scores and model win chances.</p></div>
      </div>
      <div class="finder"><div id="scheduleFilters">
        <div class="searchControls">${select("gameYear","Season",years,season)}
          <div id="homeOptions"></div><div id="awayOptions"></div>
          <label class="query">School or matchup<input id="gameSearch" type="search" autocomplete="off" placeholder="Type one or both school names"></label>
          <button class="primary" id="allGames">All games →</button>
        </div>
        <div class="row gameOptions">
          <label><input id="playsOnly" type="checkbox"> Play-by-play only</label>
          <label><input id="neutralOnly" type="checkbox"> Neutral sites</label>
          <button id="resetSearch" class="right">Reset</button>
        </div>
      </div>
      <div id="searchNote" role="status"></div><div id="matches"></div></div></div>
      <div id="gamePicker" class="row filters" hidden><button id="backGames">← Choose a game</button><div id="matchPicker"></div><button id="browse">Change game ▾</button></div>
      <div id="replay"></div><dialog id="scores"><form method="dialog"><button>Close ×</button></form><h2>All games</h2>
      <div id="dialogFilters"></div><div id="schedule"></div></dialog>
      <div id="game"></div>`;
    // Move the same inputs between surfaces so selection and search always agree.
    $("#allGames").onclick = $("#browse").onclick = ()=>{
      $("#dialogFilters").append($("#scheduleFilters"));
      $("#scores").showModal();
    };
    $("#scores").onclose = ()=>$("#welcome .finder").prepend($("#scheduleFilters"));
    $("#backGames").onclick = ()=>{
      welcome();
      $("#gameSearch").focus();
    };
    if (comparison) {
      $("#gameYear").value = comparison.season;
      $("#gameYear").disabled = true;
      $("#comparison").innerHTML = `<section class="row"><strong>${esc(comparison.name)}</strong>
        <span>${esc(comparison.season)} holdout · ${esc(comparison.params.pool || "custom")} · games with predictions</span>
        <button class="right">Show all games ×</button></section>`;
      $("#comparison button").onclick = () => {
        comparison = null;
        $("#comparison").innerHTML = "";
        $("#gameYear").disabled = false;
        welcome();
        refresh();
      };
    }
    let schedule, page = 0, request = 0;
    function welcome() {
      $("#welcome").hidden = false;
      $("#gamePicker").hidden = true;
      for (const id of ["#game","#replay"]) {
        pending.delete(id);
        $(id).innerHTML = "";
      }
    }
    function teamOptions(side,previous) {
      const teams = new Map(schedule.map(g=>[String(g[side+"_id"]),g[side]]));
      const ids = [...teams.keys()].sort((a,b)=>teams.get(a).localeCompare(teams.get(b)));
      $("#"+side+"Options").innerHTML = select(side+"Team",side==="home"?"Home team":"Away team",
        ["",...ids],previous,id=>teams.get(id)||"Any team");
    }
    function search() {
      if (!schedule) return;
      const clean = s=>s.toLowerCase().replace(/[^a-z0-9]+/g," ").trim();
      const terms = clean($("#gameSearch").value).split(" ").filter(word=>word && !["vs","v","at","versus"].includes(word));
      const home = $("#homeTeam").value, away = $("#awayTeam").value;
      const plays = $("#playsOnly").checked, neutral = $("#neutralOnly").checked;
      const filtered = home || away || plays || neutral || terms.length || Number($("#gameYear").value)!==season;
      const hits = schedule.filter(game=>{
        if (home && String(game.home_id)!==home || away && String(game.away_id)!==away) return false;
        if (plays && !(game.plays>0) || neutral && !game.neutral) return false;
        const names = clean(game.home+" "+game.away);
        return terms.every(word=>names.includes(word));
      });
      const size = 6;
      const pages = Math.ceil(hits.length/size);
      page = Math.max(0,Math.min(page,pages-1));
      const start = page*size;
      const rows = hits.slice(start,start+size);
      const count = !hits.length ? "No games found. Try another team or season." :
        fmt(hits.length)+(hits.length===1?" game":" games")+" in "+esc($("#gameYear").value);
      const controls = pages>1 ? `<div class="row paging">
        <button data-step="-1" ${page===0?"disabled":""}>← Previous</button>
        <span>Page ${page+1} of ${pages}</span>
        <button data-step="1" ${page===pages-1?"disabled":""}>Next →</button></div>` : "";
      $("#searchNote").innerHTML = count;
      $("#matches").innerHTML = !filtered ? "" : rows.map(g=>
        `<button data-game="${esc(g.game_id)}"><span>${esc(g.kickoff.slice(0,10))}</span><b>${esc(g.away)} at ${esc(g.home)}</b> →</button>`).join("")+controls;
      $("#schedule").innerHTML = `<p role="status">${count}</p>` + (rows.length ?
        table(["Kickoff","Away at home","Score","Neutral","Plays","Drives","NCAA confirmed"],rows.map(g =>
          [kickoff(g.kickoff),`<button data-game="${esc(g.game_id)}">▶ ${esc(g.away)} at ${esc(g.home)}</button>`,
            `<strong>${fmt(g.away_score)} – ${fmt(g.home_score)}</strong>`,g.neutral?"Yes":"No",fmt(g.plays),fmt(g.drives),g.ncaa_confirmed?"Yes":"No"])) : "")+controls;
    }
    $("#scheduleFilters").oninput = e=>{
      page = 0;
      if (e.target.id==="gameYear") refresh();
      else search();
    };
    $("#resetSearch").onclick = ()=>{
      $("#gameSearch").value="";
      $("#playsOnly").checked = $("#neutralOnly").checked = false;
      $("#homeTeam").value = $("#awayTeam").value = "";
      $("#gameYear").value = season;
      refresh();
    };
    async function refresh() {
      const ticket = ++request;
      const home = $("#homeTeam")?.value, away = $("#awayTeam")?.value;
      page = 0;
      schedule = [];
      teamOptions("home");
      teamOptions("away");
      schedule = null;
      $("#searchNote").textContent = "Loading schedule…";
      $("#schedule").innerHTML = loading;
      $("#matches").innerHTML = "";
      try {
        const list = await api("games",{season:$("#gameYear").value,...comparison?.params});
        if (ticket!==request || !root.isConnected) return;
        schedule = list;
        teamOptions("home",home);
        teamOptions("away",away);
        search();
      } catch(e) {
        if (ticket===request && root.isConnected) $("#schedule").innerHTML = $("#searchNote").innerHTML = error(e);
      }
    }
    const root = $("#scheduleFilters");
    let forecasts = [];
    const predictionTable = pool => table(["Model","Pool","Home margin","Home win probability","Error"],
      forecasts.filter(p=>!pool || p.pool===pool).map(p=>[esc(modelLabel(p.model)),esc(p.pool),fmt(p.predicted_margin),
        Number.isFinite(p.win_probability) ? fmt(p.win_probability*100)+"%" : "—",fmt(p.error)]));
    $("#game").onchange = e => {
      if (e.target.id === "gamePool") $("#forecasts").innerHTML = predictionTable(e.target.value);
    };
    $("#matches").onclick = $("#schedule").onclick = e => {
      const step = e.target.closest("[data-step]");
      if (step) {
        page += Number(step.dataset.step);
        search();
        return;
      }
      const button = e.target.closest("[data-game]");
      if (!button) return;
      const game = schedule.find(g=>String(g.game_id)===button.dataset.game);
      $("#matchPicker").textContent = game.away+" at "+game.home+" · "+game.kickoff.slice(0,10);
      $("#scores").close();
      showGame(game);
    };
    function showGame(game) {
      $("#welcome").hidden = true;
      $("#gamePicker").hidden = false;
      window.scrollTo(0,0);
      load("#replay","plays",{game_id:game.game_id,...comparison?.params},()=>'<section id="player"></section>')
        .then(data=>{
          if (data) playByPlay(game,data);
        });
      load("#game","game",{game_id:game.game_id},({game:g,box,players,features,drives,predictions}) => {
        forecasts = predictions || [];
        return `<details><summary>Final score and team totals</summary><h2>${esc(g.away)} ${fmt(g.away_score)}　·　${esc(g.home)} ${fmt(g.home_score)}</h2>
        <p>${esc(g.kickoff)} · Game ${esc(g.game_id)} · ${g.neutral?"Neutral site":"Home site"}</p>
        ${records(box)}</details>
        <details><summary>All pregame forecasts</summary>
        ${forecasts.length ? select("gamePool","Training pool",["","full","recent"],"",v=>v||"Both pools") +
          `<div id="forecasts">${predictionTable("")}</div>` : "<p>No out-of-sample forecasts for this season.</p>"}
        </details><details><summary>Offensive players</summary>${records(players)}</details>
        <details><summary>Drives</summary>${records(drives)}</details>
        <details><summary>Pregame margin features</summary>${stats(Object.entries(features).map(([k,v])=>[readable(k),v]))}</details>`;
      });
    }
    refresh();
  }

  const targets = {margin:"Home scoring margin",pace:"Regulation possessions",drive:"Drive result",passer:"First-half passing leader"};
  function train() {
    $("#train").innerHTML = heading("Train &amp; evaluate") + `<div class="split">
      <section><form id="builder">
      <h2>New model</h2>
      <div class="inputs">
      <label>Model name<input name="name" required maxlength="50" pattern="[A-Za-z0-9 ._\\-]+" title="Letters, numbers, spaces, dots, underscores and hyphens" placeholder="My first model"></label>
      ${taskFilter("trainTask")}<div id="algorithm"></div>
      ${select("holdout","Holdout season",meta.holdouts.slice().reverse(),Math.max(...meta.holdouts))}
      ${select("history","Training history",["full","recent"],"full",v=>v==="full"?"Full history":"Last three seasons")}
      </div>
      <p id="algorithmHint"></p>
      <details><summary>Advanced settings</summary>
      <label>Random seed<input type="number" name="seed" min="0" max="2147483647" required value="42"></label>
      <div class="inputs" id="params"></div></details>
      <div class="row" id="inputHead"><h3>Input features</h3><button class="right" type="button" id="every">All</button><button id="empty" type="button">Clear</button></div>
      <div id="choices"></div>
      <button class="primary">Train and evaluate</button>
      <p id="trainStatus" role="status"></p></form></section>
      <section><h2>Training history</h2><div id="jobs"></div></section></div>
      <div id="job" tabindex="-1"></div>`;
    const form = $("#builder");
    const choices = $("#choices");
    const jobs = meta.jobs.slice();
    const fixed = {mean:[],carry:["carry_probability"],empirical:["field_bucket"]};
    function algorithm() {
      const method = $("#estimator").value;
      $("#algorithmHint").textContent = algorithms[method]?.[1] || "";
      for (const id of ["inputHead","choices"]) $("#"+id).hidden = Boolean(fixed[method]);
      if (fixed[method]) {
        $("#params").innerHTML = `<p>Fixed inputs · ${fixed[method].join(", ") || "No features"}</p>`;
        return;
      }
      $("#params").innerHTML = method === "catboost"
        ? `<label>Iterations<input type="number" name="iterations" min="1" max="200" required value="100"></label>
        <label>Depth<input type="number" name="depth" min="2" max="8" required value="5"></label>
        <label>Learning rate<input type="number" name="learning_rate" min=".01" max=".3" step="any" required value=".05"></label>`
        : '<label>Regularization (alpha)<input type="number" name="alpha" min=".00001" max="10000" step="any" required value="1"></label>';
    }
    function taskChanged() {
      const t = meta.tasks[$("#trainTask").value];
      $("#algorithm").innerHTML = select("estimator","Algorithm",t.algorithms,null,k=>
        algorithms[k] ? algorithms[k][0]+" ("+k+")" : readable(k));
      $("#estimator").onchange = algorithm;
      algorithm();
      choices.innerHTML = t.features.map(f =>
        `<label><input type="checkbox" name="features" value="${esc(f)}" checked>${esc(readable(f))}</label>`).join("");
    }
    $("#trainTask").onchange = taskChanged;
    taskChanged();
    for (const id of ["every","empty"]) {
      $("#"+id).onclick = () => choices.querySelectorAll("input").forEach(el => el.checked = id==="every");
    }

    const update = () => $("#jobs").innerHTML = table(["Model","Task","Holdout","Status"],jobs.map(j => [
      `<button data-job="${esc(j.id)}">${esc(j.spec.name)}</button>`,esc(taskLabel(j.spec.task)),esc(j.spec.season),esc(j.status)]));
    update();
    let selected;
    const tracking = new Set();
    async function show(id) {
      selected = id;
      $("#job").innerHTML = loading;
      $("#job").focus();
      if (!tracking.has(id)) poll(id);
      else $("#job").textContent = "Training in progress…";
    }
    async function poll(id) {
      tracking.add(id);
      try {
        const job = await api("job",{id});
        jobs[jobs.findIndex(j=>j.id===id)] = job;
        update();
        if (id === selected) $("#job").innerHTML = result(job);
        if (["running","queued"].includes(job.status)) {
          setTimeout(()=>poll(id),1800);
          return;
        }
      } catch(e) {
        if (id === selected) $("#job").innerHTML = error(e);
      }
      tracking.delete(id);
    }
    $("#jobs").onclick = e => {
      if (e.target.dataset.job) show(e.target.dataset.job);
    };
    jobs.filter(j=>["running","queued"].includes(j.status)).forEach(j=>poll(j.id));
    form.onsubmit = async e => {
      e.preventDefault();
      const values = new FormData(form);
      const spec = {name:values.get("name").trim(),task:$("#trainTask").value,
        algorithm:$("#estimator").value,season:Number($("#holdout").value),pool:$("#history").value,
        seed:Number(values.get("seed")),features:values.getAll("features"),
        parameters:Object.fromEntries([...form.querySelectorAll("#params input")].map(el=>[el.name,Number(el.value)]))};
      const status = $("#trainStatus");
      if (fixed[spec.algorithm]) spec.features = fixed[spec.algorithm];
      else if (!spec.features.length) {
        status.textContent = "Select at least one input feature.";
        return;
      }
      form.querySelector(".primary").disabled = true;
      status.textContent = "Submitting…";
      try {
        const job = await api("train",{},spec);
        jobs.unshift(job);
        update();
        status.textContent = "Submitted "+spec.name+".";
        show(job.id);
      } catch(e) {
        status.textContent = e.message;
      } finally {
        form.querySelector(".primary").disabled = false;
      }
    };
  }

  function ranking(spec,run,primary) {
    if (!primary || !Number.isFinite(run.metrics[primary])) return "";
    const peers = window.ZOO.runs.filter(r => r.task===spec.task && r.pool===spec.pool &&
      r.season===spec.season && Number.isFinite(r.metrics[primary]));
    const direction = window.ZOO.metrics[primary]?.lower === false ? -1 : 1;
    const sorted = [run,...peers].sort((a,b)=>direction*(a.metrics[primary]-b.metrics[primary]));
    const rank = row => sorted.findIndex(r=>r.metrics[primary]===row.metrics[primary])+1;
    return `<h3>Rank ${rank(run)} of ${sorted.length} · ${esc(spec.season)} · ${esc(spec.pool)} history</h3>
      <p>Positive gain means lower loss than the registered baseline.</p>
      ${table(["Rank","Model",esc(window.ZOO.metrics[primary]?.label ?? primary),"Gain"],
        sorted.map(r=>[rank(r),r===run?`<mark>${esc(spec.name)} · custom</mark>`:esc(modelLabel(r.model)),
          fmt(r.metrics[primary]),(r.gain>0?"+":"")+fmt(r.gain)]))}`;
  }

  function result(job) {
    const {spec,status} = job;
    const overview = `<div class="row"><h2>${esc(spec.name)}</h2><span role="status">${esc(status)}</span>
      ${job.result?`<button class="right primary" data-inspect="${esc(JSON.stringify({name:spec.name,season:spec.season,params:{job:job.id},spec:{...spec,metrics:job.result.run.metrics}}))}">Inspect games →</button>
      ${saveAction(job.id)}`:""}</div>
      <div role="status" id="saveStatus"></div>
      <p>${esc(taskLabel(spec.task))} · ${esc(spec.algorithm)} · ${esc(spec.pool)} history · ${esc(spec.season)} holdout · ${esc(job.created_at)}</p>
      <details><summary>Training configuration</summary><pre>${esc(JSON.stringify(spec,null,2))}</pre></details>`;
    if (!job.result) return `<section>${overview}${job.error ? error({message:job.error}) : ""}</section>`;
    const {run,baseline,importance} = job.result;
    const max = Math.max(Number.EPSILON,...importance.map(item=>Math.abs(item.value)));
    const label = k => window.ZOO?.metrics?.[k]?.label || readable(k);
    const primary = window.ZOO?.tasks?.[spec.task]?.primary;
    return `<section>${overview}
      ${stats([["Training seasons",run.train_seasons.join(", ")],["Training rows",run.train_rows],
        ["Training games",run.train_games],["Evaluation rows",run.eval_rows],["Evaluation games",run.eval_games],
        ["Training cutoff",run.cutoff],["Seconds",run.seconds],["Gain",run.gain],
        ["95% gain interval",run.ci?.map(fmt).join(" to ")]])}
      <div class="split"><div><h3>Holdout scores</h3>
      ${table(["Metric","Model",baseline.model ? esc(baseline.model) : "Baseline"],
        Object.entries(run.metrics).map(([k,v])=>[esc(label(k)),fmt(v),fmt(baseline.metrics[k])]))}
      </div><div><h3>Permutation importance</h3>
      <p>Change in ${primary?esc(label(primary)):"primary loss"} after shuffling each feature. Positive values mean the model performed worse.</p>
      <div class="bars signed">${importance.map(item =>
        `<div><span>${esc(readable(item.name))}</span><div><b class="${item.value<0?"negative":""}" style="width:${50*Math.abs(item.value)/max}%"></b></div><strong>${fmt(item.value)}</strong></div>`
      ).join("")}</div></div></div>
      ${ranking(spec,run,primary)}
      <details><summary>Full evaluation and artifact metadata</summary><pre>${esc(JSON.stringify({run,baseline},null,2))}</pre></details>
      </section>`;
  }

  const pages = {data:features,games,train,paper:()=>window.SatlabPaper($("#paper"),api)};
  let setup;
  async function initialize() {
    meta = await api("meta");
    meta.teams.sort((a,b)=>a.name.localeCompare(b.name));
    meta.saved ??= [];
    publishSaved();
  }
  function publishSaved() {
    $("#savedModels").textContent = "Saved models ("+meta.saved.length+")";
    document.dispatchEvent(new CustomEvent("savedRuns",{detail:meta.saved}));
  }
  function saveAction(id) {
    return meta.saved.some(r=>r.saved_id===id)
      ? `<button class="primary" data-view="${esc(id)}">View in zoo →</button>`
      : `<button class="primary" data-save="${esc(id)}">Save to zoo</button>`;
  }
  $("#savedModels").onclick = async () => {
    const pane = $("article");
    pane.innerHTML = loading;
    $("#catalogDialog").showModal();
    try {
      await (setup ??= initialize());
      pane.innerHTML = `<h2>Saved models</h2>
        <p>Choose a model to open its holdout season and training pool. Single-season models are excluded from historical means.</p>` +
        (meta.saved.length ? table(["Model","Task","Season","History","Seed"],meta.saved.map(r=>[
          `<button data-view="${esc(r.saved_id)}">${esc(r.name)}</button>`,esc(taskLabel(r.task)),esc(r.season),esc(r.pool),esc(r.seed)]))
          : "<p>Open a completed run under Train &amp; evaluate and select Save to zoo.</p>");
    } catch(e) {
      setup = null;
      pane.innerHTML = error(e);
    }
  };
  document.addEventListener("click",async e=>{
    const button = e.target.closest("[data-save],[data-view]");
    if (!button) return;
    if (button.dataset.view) {
      const run = meta.saved.find(r=>r.saved_id===button.dataset.view);
      $("#catalogDialog").close();
      location.hash = "models";
      document.dispatchEvent(new CustomEvent("viewSaved",{detail:run}));
      return;
    }
    const status = $("#saveStatus");
    button.disabled = true;
    status.textContent = "Saving model…";
    try {
      const {run,path} = await api("save",{},{id:button.dataset.save});
      meta.saved = [run,...meta.saved.filter(r=>r.saved_id!==run.saved_id)];
      publishSaved();
      button.outerHTML = saveAction(run.saved_id);
      status.textContent = "Saved to "+path;
    } catch(e) {
      button.disabled = false;
      status.textContent = e.message;
    }
  });
  document.addEventListener("saveScores",async e=>{
    const status = $("#csvStatus");
    const button = $("#export");
    button.disabled = true;
    status.textContent = "Saving scores…";
    try {
      await (setup ??= initialize());
      const {path} = await api("export",{},{csv:e.detail});
      status.textContent = "Saved to "+path;
    } catch(e) {
      status.textContent = e.message;
    } finally {
      button.disabled = false;
    }
  });
  async function route() {
    const page = Object.hasOwn(pages,location.hash.slice(1)) ? location.hash.slice(1) :
      location.hash === "#models" ? "models" : "games";
    document.querySelectorAll("#workspace a").forEach(a => {
      const active = a.hash === "#"+page;
      $(a.hash).hidden = !active;
      a.setAttribute("aria-current",active ? "page" : "false");
    });
    window.scrollTo(0,0);
    if (page === "models") return;
    const pane = $("#"+page);
    if (pane.dataset.ready) return;
    pane.innerHTML = loading;
    try {
      await (setup ??= initialize());
      if (pane.dataset.ready) return;
      pages[page]();
      pane.dataset.ready = "true";
    } catch(e) {
      setup = null;
      pane.innerHTML = `<section>${error(e)}<p>Start the local server and open its localhost address.</p>
        <pre>uv run --locked python -m satlab.lab</pre></section>`;
    }
  }
  window.addEventListener("hashchange",route);
  setup = initialize().catch(e=>{
    setup = null;
    $("#csvStatus").textContent = "Could not load local models. "+e.message;
  });
  route();
})();
