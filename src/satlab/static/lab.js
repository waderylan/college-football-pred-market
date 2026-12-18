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

  const routeParts = () => {
    const [page,query=""] = location.hash.slice(1).split("?",2);
    return {page,query:new URLSearchParams(query)};
  };
  const href = (page,params={}) => "#"+page+(Object.keys(params).length?"?"+new URLSearchParams(params):"");
  const viewNav = (items,active) => `<div class="section-nav">${items.map(([key,label])=>
    `<a href="#${key}" ${key===active?'aria-current="page"':""}>${label}</a>`).join("")}</div>`;
  const modelNav = active => viewNav([["models","Catalog"],["batch2","Batch 2 results"],["library","Saved models"],["train","Training runs"]],active);
  const dataNav = active => viewNav([["data","Features"],["recordings","Recordings & feeds"]],active);

  async function overview() {
    const root = $("#overview");
    root.innerHTML = `<div class="headline"><h1>Research workspace</h1><p>Explore games, evaluate forecasts and simulate trading strategies.</p></div>
      <div class="overview-grid">
        <section><h2>Games</h2><p>${meta.demo?"Explore synthetic game recordings.":"Find historical matchups, inspect plays and follow win chances."}</p><a class="primary" href="${meta.demo?"#games?mode=replay":"#games"}">${meta.demo?"Replay recorded games":"Browse games"}</a></section>
        <section><h2>Models</h2><p>Compare test scores and inspect trained models.</p><a class="primary" href="#models">Compare models</a><a class="text-link" href="#train">Train a model</a></section>
        <section><h2>Experiments</h2><p>Test trading strategies using recorded games and prices.</p><a class="primary" href="#paper">Run an experiment</a></section>
      </div><section class="coverage"><div class="row"><h2>Data availability</h2><a class="text-link right" href="#recordings">Manage recordings &amp; feeds</a></div>
      <div id="overviewCoverage" role="status">Loading coverage…</div></section>`;
    try {
      const [feed,sealed] = await Promise.all([api("recordings"),api("replay/recordings")]);
      const seasons = meta.seasons || [];
      const archive = meta.demo ? "Demo only" : seasons.length ? `${Math.min(...seasons)}–${Math.max(...seasons)}` : "Unavailable";
      const active = feed.sessions.find(row=>row.running);
      $("#overviewCoverage").innerHTML = stats([["Past game seasons",archive],["Saved models",meta.saved.length],
        ["Live recorder",active?"Recording":feed.enabled?"Ready":"Needs setup"],["Recordings ready to replay",sealed.recordings.length]])+
        (!sealed.recordings.length?'<p>Experiments need recorded winner forecasts and market prices. <a href="#recordings">View recording setup</a>.</p>':"");
    } catch(e) { $("#overviewCoverage").innerHTML = error(e); }
  }

  async function recordingInventory() {
    const root = $("#recordings");
    root.innerHTML = heading("Data")+dataNav("recordings")+`<section><div class="row"><h2>Recordings &amp; feeds</h2><button id="inventoryFeed" class="primary right">Open feed status</button></div>
      <p>Capture observations, seal a recording, then replay the same information available at each moment.</p><div id="recordingInventory" role="status">Loading recordings…</div></section>`;
    $("#inventoryFeed").onclick = ()=>$("#feedStatus").click();
    try {
      const [feed,sealed] = await Promise.all([api("recordings"),api("replay/recordings")]);
      $("#recordingInventory").innerHTML = `<h3>Capture sessions</h3>${feed.enabled?"":'<p>Live capture requires a recording configuration when starting the local dashboard.</p>'}`+
        (feed.sessions.length?table(["Recording","Status","Observations","Latest receipt"],feed.sessions.map(s=>[esc(s.id),esc(s.state),fmt(s.event_count),esc(s.latest_receipt)])):"<p>No capture sessions.</p>")+
        `<h3>Recordings ready to replay</h3>${sealed.recordings.length?table(["Recording","Coverage","Actions"],sealed.recordings.map((s,index)=>[
          esc(s.recording),`<button data-coverage="${index}">View coverage</button><div id="coverage-${index}" role="status"></div><details><summary>Version details</summary><code>${esc(s.snapshot)}</code></details>`,`<a href="${esc(href("games",{mode:"replay",recording:s.recording,snapshot:s.snapshot}))}">Replay</a> · <a href="${esc(href("paper",{recording:s.recording,snapshot:s.snapshot}))}">Experiment</a>`])):
        '<p>No recordings ready to replay. Prepare a completed recording with <code>uv run --locked satlab record seal --id RECORDING_ID</code>.</p>'}`+
        (!feed.demo && !sealed.recordings.length?`<details><summary>Try a separate synthetic experiment demo</summary><p>These PowerShell commands create invented game and price data in a separate local folder. Open the localhost address printed by the last command.</p><pre>$env:SATLAB_HOME = ".local/experiment-demo"
uv run --locked satlab record demo --scenario experiment --id demo01
uv run --locked satlab record seal --id demo01
uv run --locked python -m satlab.lab --demo --base .local/experiment-demo --port 0</pre></details>`:"");
      $("#recordingInventory").onclick=async event=>{
        const index=event.target.dataset.coverage;
        if(index===undefined) return;
        const info=$("#coverage-"+index);
        info.textContent="Loading…";
        try {
          const details=await api("paper/models",sealed.recordings[index]);
          info.textContent=`${fmt(details.games)} games · ${details.models.length} winner models · ${details.provenance.join(", ")}`;
        } catch(e) { info.textContent=e.message; }
      };
    } catch(e) { $("#recordingInventory").innerHTML = error(e); }
  }

  function library() {
    $("#library").innerHTML = heading("Models")+modelNav("library")+`<section><div class="row"><h2>Saved models</h2><a class="primary right" href="#train">New model</a></div>
      <p>Each saved model has a fixed test season and training configuration.</p>${meta.saved.length?table(["Model","Task","Test season","Training seasons","Actions"],meta.saved.map(r=>[
        esc(r.name),esc(taskLabel(r.task)),esc(r.season),esc(r.pool==="recent"?"Last three seasons":"Full history"),`<button data-view="${esc(r.saved_id)}">View evaluation</button> · <a href="${esc(href("paper",{model:r.sha256||"",name:r.name,task:r.task}))}">Use in an experiment</a>`])):
        '<p>Save a completed training run to add it to this library.</p><a href="#train">Open training runs</a>'}</section>`;
  }

  function features() {
    if (meta.demo) { $("#data").innerHTML=heading("Data")+dataNav("data")+'<section><h2>Features</h2><p>The demo contains synthetic recorded games. Feature analysis requires the historical archive.</p><a href="#recordings">View recorded games</a></section>'; return; }
    $("#data").innerHTML = heading("Data") + dataNav("data") + `<h2>Feature explorer</h2><p>Inspect feature coverage and distributions for a prediction target.</p>`+
      `<div class="row filters">${taskFilter("profileTask")}<div id="variable"></div>
      ${select("profileYear","Season",["",...meta.seasons.slice().reverse()],"",v=>v||"All seasons")}
      ${teamFilter("profileTeam")}</div><div id="profile"></div>`;
    function refresh(reset) {
      const task = $("#profileTask").value;
      if (reset) $("#variable").innerHTML = select("feature","Feature",meta.tasks[task].features,null,window.featureLabel);
      return load("#profile","profile",{task,feature:$("#feature").value,season:$("#profileYear").value,
        team:$("#profileTeam").value},profile);
    }
    function rememberFeature() {
      const params={task:$("#profileTask").value,feature:$("#feature").value};
      if($("#profileYear").value) params.season=$("#profileYear").value;
      if($("#profileTeam").value) params.team=$("#profileTeam").value;
      history.replaceState(null,"",href("data",params));
    }
    $("#data").onchange = async e => {
      const request=refresh(e.target.id === "profileTask"); rememberFeature();
      if (e.target.id==="feature" && innerWidth<=800) { await request; $("#featureDetail")?.scrollIntoView({block:"start"}); }
    };
    $("#data").onclick = async e => {
      if (e.target.dataset.feature) {
        $("#feature").value = e.target.dataset.feature;
        const request=refresh(false);
        rememberFeature();
        await request;
        $("#featureDetail")?.focus({preventScroll:true});
        if(innerWidth<=800) $("#featureDetail")?.scrollIntoView({block:"start"});
      }
    };
    const query = routeParts().query;
    if (meta.tasks[query.get("task")]) $("#profileTask").value = query.get("task");
    if(meta.seasons.includes(Number(query.get("season")))) $("#profileYear").value=query.get("season");
    if(meta.teams.some(t=>String(t.id)===query.get("team"))) $("#profileTeam").value=query.get("team");
    refresh(true);
    if (meta.tasks[$("#profileTask").value].features.includes(query.get("feature"))) {
      $("#feature").value = query.get("feature");
      refresh(false);
    }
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
    const description = window.FEATURE_INFO[variable]?.[1] || "";
    const directory = `<section id="featureDirectory"><h2>Available features</h2><p>Select a feature to inspect its values and coverage.</p>
      ${table(["Feature","Missing","Mean","Std. dev.","Target correlation"],p.features.map(f =>
        [`<button data-feature="${esc(f.name)}" ${f.name===variable?'aria-current="true"':""}>${esc(window.featureLabel(f.name))}</button>`,fmt(f.missing),fmt(f.mean),fmt(f.std),fmt(f.correlation)]))}</section>`;
    return `<div class="feature-profile"><div>${directory}</div><div><section id="featureDetail" tabindex="-1"><h2>${esc(window.featureLabel(variable))}</h2><p>${esc(description)}</p>
      <p>Target: ${esc(targets[$("#profileTask").value])}. Features use information available at the prediction time.</p>
      <details><summary>Technical feature key</summary><code>${esc(variable)}</code></details>`+
      stats([["Rows",p.rows],["Games",p.games],["Missing",p.missing],["Mean",p.mean],["Median",p.median],
      ["Std. deviation",p.std],["Minimum",p.min],["5th percentile",p.p05],["95th percentile",p.p95],["Maximum",p.max],
      ["Target correlation",p.correlation]]) +
      `<h3>Distribution</h3><p>Rows per bin</p>
      ${bins.length ? `<div class="hist">${bins.map((b,i) =>
        `<button aria-label="${esc(b.label)} · ${fmt(b.n)} rows" style="height:${Math.max(1,b.n*100/max)}%"><span style="left:${i<bins.length/2?"0":"auto"}">${esc(b.label)} · ${fmt(b.n)}</span></button>`
      ).join("")}</div><div class="row"><span>${fmt(p.histogram[0].low)}</span><span class="right">${fmt(p.histogram.at(-1).high)}</span></div>
      <details><summary>Bin counts</summary>${bars(bins)}</details>` : "<p>No observations.</p>"}</section>
      <section><h2>Season breakdown</h2>${records(p.by_season)}</section>
      <section><h2>Target · ${esc(targets[$("#profileTask").value])}</h2>${p.target_counts.length?bars(p.target_counts):"<p>Continuous target. See target correlations in the feature statistics.</p>"}</section></div></div>`;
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
    let chosen = options.findIndex(m=>identity(m)===(routeParts().query.get("pregame")||preferredModel));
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
      return {purpose,inputs,tag:tags.join(" · "),error:Number.isFinite(mae)?mae.toFixed(2)+" pts":"Unavailable",
        brier:Number.isFinite(run?.metrics?.brier)?run.metrics.brier.toFixed(3):"Unavailable"};
    });
    function selection() {
      const m = options[chosen];
      $("#before").innerHTML = chance("Pregame",m?.home_win);
      if (!m) return;
      $("#currentModel").innerHTML = `<small class="forecast-label">Pregame model</small><div class="row"><b>${esc(modelName(m))}</b>
        <button id="changeModel" class="right" aria-haspopup="dialog">Change model</button></div>
        <p>${esc(details[chosen].purpose)}</p><small>${history(m.pool)} · ${esc(game.season)} Brier ${details[chosen].brier} · Margin MAE ${details[chosen].error}</small>`;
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
          <strong>${pct}</strong><span>${esc(game.season)} Brier · ${details[i].brier} · Margin MAE · ${error}</span></button>`;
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
      <div class="fieldColumn"><div id="stepper" class="row"><button id="prev">← Previous</button><span id="position"></span><label class="play-seek-label">Jump to play<input id="playSeek" type="range" min="0" max="${plays.length-1}" value="0"></label><button id="next">Next →</button></div>
      <div id="board"></div>
      <div id="moment"><div id="fieldView"></div>
        <div id="selectedPlay" aria-live="polite"></div>
        <details id="fullDescription"><summary>Full description</summary><p></p><small id="playEpa" hidden></small></details>
        <div id="winTimeline" class="win-timeline"><div class="row"><h3>Win probability by play</h3><span class="right">${esc(teams[0].abbr)} · in-game model</span></div>
        <svg viewBox="0 0 300 88" role="img" aria-label="Home win probability over recorded plays"></svg></div>
      </div></div><div class="sideColumn">
      <div id="odds">
        <h2>Win chances</h2>
        <div id="currentModel"></div>
        <div id="before"></div><small class="forecast-label">Separate model · updated each eligible snap</small><div id="live" aria-live="polite"></div>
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
      <p>Compare fixed pregame win chances. Brier score measures probability error; margin MAE measures scoring-margin error. Lower is better for both.</p>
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
      const query = routeParts().query;
      query.set("pregame",identity(options[chosen]));
      window.history.replaceState(null,"","#games?"+query);
      $("#modelDialog").close();
      selection();
      $("#changeModel").focus({preventScroll:true});
    };
    let activeRow;
    const timelineX = i=>10 + 280*i/Math.max(1,plays.length-1);
    let timelinePath = "", preceding = false;
    for (const [i,p] of plays.entries()) {
      if (!Number.isFinite(p.home_win)) { preceding=false; continue; }
      timelinePath += `${preceding?" L":" M"}${timelineX(i)} ${78-70*p.home_win}`;
      preceding = true;
    }
    $("#winTimeline svg").innerHTML = `<path d="M10 8H290 M10 43H290 M10 78H290" stroke="#dfe5ec" fill="none"/>
      <text x="10" y="7">100%</text><text x="10" y="42">50%</text><text x="10" y="87">0%</text>
      <path d="${timelinePath}" stroke="#205dd7" fill="none" stroke-width="1.5"/><line id="timelineCursor" y1="8" y2="78" stroke="#ed4926" stroke-width="1.5"/>`;
    $("#playSeek").oninput = event=>{
      const target = plays[Number(event.target.value)];
      const match = filtered.indexOf(target);
      if (match>=0) draw(match);
      else { player.querySelectorAll("#playList select").forEach(el=>el.value=""); filter(); draw(plays.indexOf(target)); }
    };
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
      const absolute = plays.indexOf(p);
      $("#playSeek").value = absolute;
      $("#timelineCursor").setAttribute("x1",timelineX(absolute));
      $("#timelineCursor").setAttribute("x2",timelineX(absolute));
      const query = routeParts().query;
      if (routeParts().page==="games" && query.get("game")===String(game.game_id)) {
        query.set("play",String(absolute));
        window.history.replaceState(null,"","#games?"+query);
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
      const requested = routeParts().query.get("play");
      const match = initial ? requested!==null && plays[Number(requested)]?filtered.indexOf(plays[Number(requested)]):filtered.findIndex(p=>Number.isFinite(p.home_win)) : filtered.indexOf(current);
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
    location.hash = href("games",{mode:"archive",season:comparison.season,compare:JSON.stringify(comparison)});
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
    let comparisonKey;
    root.innerHTML = `<nav class="row" id="gameModes" aria-label="Game mode">
      <button id="replayGames" aria-pressed="true">Past games</button><button id="liveGames" aria-pressed="false">Live</button>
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
      if(!sealed) $("#sealedMode").pauseReplay?.();
    }
    root.suspend=()=>{ showLive?.(false); $("#sealedMode")?.pauseReplay?.(); };
    root.restoreRoute = ()=>{
      const query = routeParts().query;
      if (query.get("mode")==="live") { mode(true); return; }
      if (query.get("mode")==="replay") {
        mode(false,true);
        $("#sealedMode").restoreRoute?.(query);
        return;
      }
      mode(false);
      const key = query.get("compare") || "";
      if (comparisonKey !== key) {
        comparisonKey = key;
        try { comparison = key ? JSON.parse(key) : null; } catch { comparison = null; }
        replayGames();
      } else root.restoreArchive?.();
    };
    $("#liveGames").onclick = ()=>location.hash=href("games",{mode:"live"});
    $("#replayGames").onclick = ()=>location.hash=href("games",{mode:"archive"});
    $("#recordingReplay").onclick = ()=>location.hash=href("games",{mode:"replay"});
    root.restoreRoute();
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
      <div class="archive-heading"><h1>Choose a game</h1>
        <p>Explore historical matchups, play-by-play and model win chances.</p></div>
      <div class="finder"><div id="scheduleFilters">
        <div class="searchControls">${select("gameYear","Season",years,season)}
          <div id="homeOptions"></div><div id="awayOptions"></div>
          <label class="query">School or matchup<input id="gameSearch" type="search" autocomplete="off" placeholder="Type one or both school names"></label>
        </div>
        <div class="row gameOptions">
          <label><input id="playsOnly" type="checkbox"> Play-by-play only</label>
          <label><input id="neutralOnly" type="checkbox"> Neutral sites</label>
          <button id="resetSearch" class="right">Reset</button>
        </div>
      </div>
      <div id="searchNote" role="status"></div><div id="matches"></div></div></div>
      <div id="gamePicker" class="row filters" hidden><button id="backGames">← Past games</button><div id="matchPicker"></div><button id="gameDetails">Game details</button><button id="browse">Change game</button></div>
      <div id="replay"></div><div id="game"></div>`;
    $("#browse").onclick = $("#backGames").onclick = ()=>{
      history.pushState(null,"",href("games",archiveParams()));
      welcome();
      $("#gameSearch").focus();
    };
    $("#gameDetails").onclick = ()=>{
      const first=$("#game details");
      if(first) { first.open=true; first.scrollIntoView({block:"start"}); }
    };
    if (comparison) {
      $("#gameYear").value = comparison.season;
      $("#gameYear").disabled = true;
      $("#comparison").innerHTML = `<section class="row"><strong>${esc(comparison.name)}</strong>
        <span>${esc(comparison.season)} test season · games with predictions</span>
        <button class="right">Show all games ×</button></section>`;
      $("#comparison button").onclick = () => {
        location.hash = href("games",{mode:"archive",season:$("#gameYear").value});
      };
    }
    let schedule, selectedGame, page = 0, request = 0;
    function archiveParams() {
      const values = {mode:"archive",season:$("#gameYear").value};
      if ($("#gameSearch").value) values.q = $("#gameSearch").value;
      if ($("#homeTeam")?.value) values.home = $("#homeTeam").value;
      if ($("#awayTeam")?.value) values.away = $("#awayTeam").value;
      if ($("#playsOnly").checked) values.plays = "1";
      if ($("#neutralOnly").checked) values.neutral = "1";
      if (comparison) values.compare = JSON.stringify(comparison);
      return values;
    }
    function archiveURL(game) {
      const params = archiveParams();
      if (game) params.game = game.game_id;
      return href("games",params);
    }
    function updateArchiveRoute() {
      const query = routeParts().query;
      const nextSeason = query.get("season");
      if (!comparison && years.includes(Number(nextSeason))) $("#gameYear").value = nextSeason;
      $("#gameSearch").value = query.get("q") || "";
      $("#playsOnly").checked = query.has("plays");
      $("#neutralOnly").checked = query.has("neutral");
      if (schedule && String(scheduleSeason) === $("#gameYear").value) {
        restoreTeams(query);
        search();
        restoreGame(query);
      } else refresh(query);
    }
    function restoreTeams(query) {
      $("#homeTeam").value = query.get("home") || "";
      $("#awayTeam").value = query.get("away") || "";
    }
    function restoreGame(query) {
      const game = schedule?.find(g=>String(g.game_id)===query.get("game"));
      if (game && selectedGame?.game_id!==game.game_id) showGame(game);
      else if (!game && selectedGame) welcome();
    }
    let scheduleSeason;
    function welcome() {
      selectedGame = null;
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
      const hits = schedule.filter(game=>{
        if (home && String(game.home_id)!==home || away && String(game.away_id)!==away) return false;
        if (plays && !(game.plays>0) || neutral && !game.neutral) return false;
        const names = clean(game.home+" "+game.away);
        return terms.every(word=>names.includes(word));
      });
      const size = 12;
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
      $("#matches").innerHTML = (rows.length ? table(
        ["Kickoff","Matchup","Final score","Plays","Site"],rows.map(g=>[
          kickoff(g.kickoff),`<button data-game="${esc(g.game_id)}">${esc(g.away)} at ${esc(g.home)} →</button>`,
          `<strong>${fmt(g.away_score)} – ${fmt(g.home_score)}</strong>`,fmt(g.plays),g.neutral?"Neutral":"Home"])) : "<p>Try another search or season.</p>")+controls;
    }
    $("#scheduleFilters").oninput = e=>{
      page = 0;
      history.replaceState(null,"",archiveURL());
      if (e.target.id==="gameYear") refresh();
      else search();
    };
    $("#resetSearch").onclick = ()=>{
      $("#gameSearch").value="";
      $("#playsOnly").checked = $("#neutralOnly").checked = false;
      $("#homeTeam").value = $("#awayTeam").value = "";
      $("#gameYear").value = season;
      history.replaceState(null,"",archiveURL());
      refresh();
    };
    async function refresh(query) {
      const ticket = ++request;
      const home = $("#homeTeam")?.value, away = $("#awayTeam")?.value;
      page = 0;
      schedule = [];
      teamOptions("home");
      teamOptions("away");
      schedule = null;
      $("#searchNote").textContent = "Loading schedule…";
      $("#matches").innerHTML = loading;
      try {
        const list = await api("games",{season:$("#gameYear").value,...comparison?.params});
        if (ticket!==request || !root.isConnected) return;
        schedule = list;
        scheduleSeason = $("#gameYear").value;
        teamOptions("home",home);
        teamOptions("away",away);
        if (query) restoreTeams(query);
        search();
        if (query) restoreGame(query);
      } catch(e) {
        if (ticket===request && root.isConnected) $("#matches").innerHTML = $("#searchNote").innerHTML = error(e);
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
    $("#matches").onclick = e => {
      const step = e.target.closest("[data-step]");
      if (step) {
        page += Number(step.dataset.step);
        search();
        return;
      }
      const button = e.target.closest("[data-game]");
      if (!button) return;
      const game = schedule.find(g=>String(g.game_id)===button.dataset.game);
      history.pushState(null,"",archiveURL(game));
      showGame(game);
    };
    function showGame(game) {
      selectedGame = game;
      $("#matchPicker").innerHTML = `<b>${esc(game.away)} at ${esc(game.home)}</b><small>${esc(game.kickoff.slice(0,10))} · Final ${fmt(game.away_score)}–${fmt(game.home_score)} (away–home)</small>`;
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
        ${forecasts.length ? select("gamePool","Training seasons",["","full","recent"],"",v=>v==="full"?"Full history":v==="recent"?"Last three seasons":"Both histories") +
          `<div id="forecasts">${predictionTable("")}</div>` : "<p>No out-of-sample forecasts for this season.</p>"}
        </details><details><summary>Offensive players</summary>${records(players)}</details>
        <details><summary>Drives</summary>${records(drives)}</details>
        <details><summary>Pregame margin features</summary>${stats(Object.entries(features).map(([k,v])=>[readable(k),v]))}</details>`;
      });
    }
    $("#games").restoreArchive = updateArchiveRoute;
    updateArchiveRoute();
  }

  const targets = {margin:"Home scoring margin",pace:"Regulation possessions",drive:"Drive result",passer:"First-half passing leader"};
  function train() {
    if (meta.demo) { $("#train").innerHTML=heading("Models")+modelNav("train")+'<section><h2>Training runs</h2><p>Training requires the historical archive. The demo uses synthetic forecasts.</p><a href="#paper">Try a simulated experiment</a></section>'; return; }
    $("#train").innerHTML = heading("Models") + modelNav("train") + `<div class="split train-layout">
      <section><form id="builder">
      <h2>Train &amp; evaluate</h2><p>Choose the prediction task, training seasons and test season.</p>
      <div class="inputs">
      <label>Model name<input name="name" required maxlength="50" pattern="[A-Za-z0-9 ._\\-]+" title="Letters, numbers, spaces, dots, underscores and hyphens" placeholder="My first model"></label>
      ${taskFilter("trainTask")}<div id="algorithm"></div>
      ${select("holdout","Test season",meta.holdouts.slice().reverse(),Math.max(...meta.holdouts))}
      ${select("history","Training seasons",["full","recent"],"full",v=>v==="full"?"Full history":"Last three seasons")}
      </div>
      <p id="algorithmHint"></p>
      <details><summary>Advanced settings</summary>
      <label>Random seed<input type="number" name="seed" min="0" max="2147483647" required value="42"></label>
      <div class="inputs" id="params"></div></details>
      <details id="featureChoices"><summary>Input features · <span id="featureCount"></span></summary>
      <div class="row" id="inputHead"><a id="inspectInputs" href="#data">Explore feature definitions</a><button class="right" type="button" id="every">All</button><button id="empty" type="button">Clear</button></div>
      <div id="choices"></div></details>
      <button class="primary">Train and evaluate</button>
      <p id="trainStatus" role="status"></p></form></section>
      <section><h2>Training runs</h2><div id="jobs"></div><div id="job" tabindex="-1"></div></section></div>
      `;
    const form = $("#builder");
    const choices = $("#choices");
    const jobs = meta.jobs.slice();
    const fixed = {mean:[],carry:["carry_probability"],empirical:["field_bucket"]};
    function algorithm() {
      const method = $("#estimator").value;
      $("#algorithmHint").textContent = algorithms[method]?.[1] || "";
      $("#featureChoices").hidden = Boolean(fixed[method]);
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
      $("#inspectInputs").href = href("data",{task:$("#trainTask").value});
      $("#algorithm").innerHTML = select("estimator","Algorithm",t.algorithms,null,k=>
        algorithms[k] ? algorithms[k][0]+" ("+k+")" : readable(k));
      $("#estimator").onchange = algorithm;
      algorithm();
      choices.innerHTML = t.features.map(f =>
        `<label title="${esc(window.FEATURE_INFO[f]?.[1]||"")}"><input type="checkbox" name="features" value="${esc(f)}" checked>${esc(window.featureLabel(f))}</label>`).join("");
      countFeatures();
    }
    const countFeatures = ()=>$("#featureCount").textContent = `${choices.querySelectorAll("input:checked").length} of ${choices.querySelectorAll("input").length} selected`;
    $("#trainTask").onchange = taskChanged;
    choices.onchange = countFeatures;
    if(meta.tasks[routeParts().query.get("task")]) $("#trainTask").value=routeParts().query.get("task");
    taskChanged();
    for (const id of ["every","empty"]) {
      $("#"+id).onclick = () => { choices.querySelectorAll("input").forEach(el => el.checked = id==="every"); countFeatures(); };
    }

    const update = () => $("#jobs").innerHTML = table(["Model","Task","Test season","Status"],jobs.map(j => [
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
      <p>${esc(taskLabel(spec.task))} · ${esc(algorithms[spec.algorithm]?.[0]||spec.algorithm)} · ${esc(spec.pool==="recent"?"Last three seasons":"Full history")} · Test season ${esc(spec.season)}</p>
      ${job.result?`<p><a href="${esc(href("data",{task:spec.task}))}">Inspect input features</a> · <a href="${esc(href("paper",{model:job.result.run.sha256||"",name:spec.name,task:spec.task}))}">Use in an experiment</a></p>`:""}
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
      <div class="split"><div><h3>Test scores</h3>
      ${table(["Metric","Model",baseline.model ? esc(baseline.model) : "Baseline"],
        Object.entries(run.metrics).map(([k,v])=>[esc(label(k)),fmt(v),fmt(baseline.metrics[k])]))}
      </div><div><h3>Permutation importance</h3>
      <p>Change in ${primary?esc(label(primary)):"primary loss"} after shuffling each feature. Positive values mean the model performed worse.</p>
      <div class="bars signed">${importance.map(item =>
        `<div><span>${esc(window.featureLabel(item.name))}</span><div><b class="${item.value<0?"negative":""}" style="width:${50*Math.abs(item.value)/max}%"></b></div><strong>${fmt(item.value)}</strong></div>`
      ).join("")}</div></div></div>
      ${ranking(spec,run,primary)}
      <details><summary>Full evaluation and artifact metadata</summary><pre>${esc(JSON.stringify({run,baseline},null,2))}</pre></details>
      </section>`;
  }

  async function batch2() {
    const pane=$("#batch2");
    pane.innerHTML=heading("Models")+modelNav("batch2")+`<section><h2>Batch 2 results</h2>
      <p>Tests on past games and plays. Each model was fitted on earlier seasons. The 2020 season is reported separately.</p>
      <div id="batch2Body">${loading}</div></section>`;
    if(meta.demo) {
      $("#batch2Body").innerHTML="<p>Batch 2 was trained on the historical archive. Open the main dashboard to see its results.</p>";
      return;
    }
    const catalog=await api("batch2");
    const labels={
      state_mlp:"Game-state neural network",play_lstm:"Recent plays (LSTM)",win_transformer:"Win chance Transformer",
      multitask_transformer:"Multi-task Transformer",calibrated_ensemble:"Calibrated model blend",
      prior_logistic:"Existing win chance model",historical_play_rates:"Historical play averages",
      catboost:"Game-state CatBoost",fixed_pace:"Fixed pace",possession_survival:"Time until next possession",
      bayesian_online:"Updated pace and scoring rates",r02_team_neural:"Team history network",
      r02_cross_history:"Prior teams network",r02_player_embedding:"Player identity network"
    };
    const name=code=>labels[code]||modelLabel(code);
    const metrics={
      log_loss:"Win chance log loss",brier:"Brier score",ece:"Calibration error",
      play_type_log_loss:"Play type log loss",yards_mae:"Yards error",turnover_average_precision:"Turnover average precision",
      next_drive_brier:"Next possession Brier score",remaining_drives_mae:"Remaining possessions error",
      remaining_total_mae:"Remaining points error"
    };
    if(!catalog.runs.length) {
      $("#batch2Body").innerHTML="<p>No Batch 2 results have been saved in this workspace.</p>";
      return;
    }
    $("#batch2Body").innerHTML=`<div class="row filters">
      ${select("batch2Task","Prediction",["in_game","passer"],"in_game",v=>v==="in_game"?"Win chances and plays":"First-half leading passer")}
      ${select("batch2Season","Test season",["",...new Set(catalog.runs.map(r=>r.season).sort((a,b)=>b-a))],"",v=>v===""?"Average across eras":v===2020?"2020 (stress test)":v)}
      ${select("batch2Metric","Score",Object.keys(metrics),"log_loss",v=>metrics[v])}</div>
      <p id="batch2MetricHelp"></p><div id="batch2Scores"></div><div id="batch2Run"></div>`;
    let generation=0;
    function show() {
      generation++;
      const task=$("#batch2Task").value, season=$("#batch2Season").value, metric=$("#batch2Metric").value;
      $("#batch2MetricHelp").textContent=metric==="turnover_average_precision"?
        "Higher is better. This score measures how well the model ranks rare turnovers.":
        metric==="log_loss"||metric==="brier"?"Lower is better. These scores penalize inaccurate probabilities.":"Lower is better.";
      const rows=(season?catalog.runs:catalog.summary).filter(row=>row.task===task &&
        (!season||row.season===Number(season)) && Number.isFinite(row.metrics[metric]))
        .sort((a,b)=>(metric==="turnover_average_precision"?-1:1)*(a.metrics[metric]-b.metrics[metric]));
      $("#batch2Scores").innerHTML=table(["Model","Training history",task==="passer"&&metric==="log_loss"?"Passer log loss":metrics[metric],season?"Games":"Test seasons"], rows.map(row=>[
        row.id?`<button data-batch2-run="${esc(row.id)}">${esc(name(row.model))}</button>`:esc(name(row.model)),
        row.pool==="recent"?"Last three eligible seasons":"Full history",
        Number(row.metrics[metric]).toFixed(4),season?fmt(row.eval_games):esc(row.seasons.join(", "))
      ]));
      $("#batch2Run").replaceChildren();
    }
    $("#batch2Task").onchange=()=>{
      const passer=$("#batch2Task").value==="passer";
      for(const option of $("#batch2Metric").options) {
        option.disabled=passer && !["log_loss","brier","ece"].includes(option.value);
        if(option.value==="log_loss") option.textContent=passer?"Passer log loss":metrics.log_loss;
      }
      $("#batch2Metric").value="log_loss";
      show();
    };
    $("#batch2Season").onchange=$("#batch2Metric").onchange=show;
    $("#batch2Scores").onclick=async event=>{
      const button=event.target.closest("[data-batch2-run]");
      if(!button) return;
      const ticket=++generation;
      const row=catalog.runs.find(run=>run.id===button.dataset.batch2Run);
      const target=$("#batch2Run");
      target.innerHTML=`<h3>${esc(name(row.model))} · ${row.season}</h3>${stats([
        ["Training seasons",row.train_seasons.join(", ")],["Test games",row.eval_games],
        ["Test observations",row.eval_rows],["Training device",row.device||"CPU"]
      ])}${row.task==="in_game"&&row.ci?`<p>Log loss compared with the existing model: ${Number(-row.gain).toFixed(4)} change.
        The range from resampling weeks was ${[-row.ci[1],-row.ci[0]].map(x=>Number(x).toFixed(4)).join(" to ")}.</p>`:""}
        <details><summary>Training settings and scores</summary><pre>${esc(JSON.stringify({inputs:row.features,settings:row.parameters,scores:row.metrics,coverage:row.coverage},null,2))}</pre></details>
        ${row.situations?`<details><summary>Scores by game situation</summary>${table(["Situation","Games","Plays","Win chance log loss"],
          Object.entries(row.situations).map(([code,value])=>[
            {first_half:"First half",second_half:"Second half",final_five_close:"Final five minutes, within one score"}[code],
            fmt(value.games),fmt(value.plays),value.log_loss.toFixed(4)
          ]))}</details>`:""}
        <div id="batch2GamePicker"></div><div id="batch2Predictions"></div>`;
      if(row.task!=="in_game") return;
      try {
        const games=(await api("games",{season:row.season})).filter(g=>g.plays>0);
        if(ticket!==generation || !games.length) return;
        $("#batch2GamePicker").innerHTML=select("batch2Game","Game",["",...games.map(g=>g.game_id)],"",
          id=>id===""?"Choose a game":games.find(g=>g.game_id===id).away+" at "+games.find(g=>g.game_id===id).home);
        $("#batch2Game").onchange=async event=>{
          const game=event.target.value, current=++generation, detail=$("#batch2Predictions");
          detail.replaceChildren();
          if(!game) return;
          try {
            const result=await api("batch2/game",{run:row.id,game_id:game});
            if(current!==generation) return;
            const extra=[
              ["predicted_yards","Expected yards",v=>Number(v).toFixed(1)],
              ["turnover_probability","Turnover chance",v=>(100*v).toFixed(1)+"%"],
              ["prediction_drives","Remaining possessions",v=>Number(v).toFixed(1)],
              ["prediction_home_points","Home points left",v=>Number(v).toFixed(1)],
              ["prediction_away_points","Away points left",v=>Number(v).toFixed(1)]
            ].filter(([key])=>result.rows.length && key in result.rows[0]);
            detail.innerHTML=`<p><a href="${esc(href("games",{mode:"archive",season:row.season,game}))}">Open the play-by-play viewer</a></p>`+
              table(["Play","Home win chance",...extra.map(([,label])=>label)],result.rows.map(play=>[
                play.game_play_number,(100*play.probability).toFixed(1)+"%",...extra.map(([key,,format])=>format(play[key]))
              ]));
          } catch(e) { if(current===generation) detail.innerHTML=error(e); }
        };
      } catch(e) { if(ticket===generation) $("#batch2GamePicker").innerHTML=error(e); }
    };
    show();
  }

  const pages = {overview,data:features,recordings:recordingInventory,library,batch2,games,train,paper:()=>window.SatlabPaper($("#paper"),api),learn:()=>window.SatlabLearn($("#learn"),api,meta)};
  let setup;
  async function initialize() {
    meta = await api("meta");
    meta.teams.sort((a,b)=>a.name.localeCompare(b.name));
    meta.saved ??= [];
    $("#appMode").textContent = meta.demo ? "Synthetic demo" : "Local research";
    if(meta.demo && !window.ZOO?.runs?.length) $("#results").innerHTML='<section class="pad"><p>Model comparison requires the historical archive. This demo uses synthetic forecasts.</p><a href="#paper">Try a simulated experiment</a></section>';
    publishSaved();
  }
  function publishSaved() {
    document.dispatchEvent(new CustomEvent("savedRuns",{detail:meta.saved}));
    delete $("#library").dataset.ready;
    delete $("#overview").dataset.ready;
  }
  function saveAction(id) {
    return meta.saved.some(r=>r.saved_id===id)
      ? `<button class="primary" data-view="${esc(id)}">View saved model →</button>`
      : `<button class="primary" data-save="${esc(id)}">Save model</button>`;
  }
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
    const requested = routeParts().page;
    const page = Object.hasOwn(pages,requested) || requested === "models" ? requested : "overview";
    const group = ["library","train","batch2"].includes(page)?"models":page==="recordings"?"data":page;
    if(page!=="games") $("#games").suspend?.();
    document.querySelectorAll("main > div").forEach(pane=>pane.hidden=pane.id!==page);
    document.querySelectorAll("#workspace a").forEach(a => {
      const active = a.hash === "#"+group;
      a.setAttribute("aria-current",active ? "page" : "false");
    });
    window.scrollTo(0,0);
    if (page === "models") return;
    const pane = $("#"+page);
    if (pane.dataset.ready && !["overview","recordings"].includes(page)) {
      if (page==="games") pane.restoreRoute?.();
      if (page==="paper"||page==="learn") pane.restoreRoute?.();
      if (page==="data" && routeParts().query.size) features();
      if (page==="train" && routeParts().query.has("task") && $("#trainTask")) {
        const task=routeParts().query.get("task");
        if(meta.tasks[task]) { $("#trainTask").value=task; $("#trainTask").dispatchEvent(new Event("change")); }
      }
      return;
    }
    pane.innerHTML = loading;
    try {
      await (setup ??= initialize());
      if (pane.dataset.ready && !["overview","recordings"].includes(page)) return;
      await pages[page]();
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
