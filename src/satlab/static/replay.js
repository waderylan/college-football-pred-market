"use strict";

window.mountRecordingReplay = function(root) {
  root.innerHTML = '<section><h2>Replay recorded games</h2><p>Choose a recording and matchup to see what was known at each moment.</p>' +
    '<div class="row"><label>Recording<select id="replayRecording"></select></label>' +
    '<label>Game<select id="replayGame"></select></label></div>' +
    '<p id="replayStatus" role="status"></p><div id="replayControls" hidden>' +
    '<div class="row"><button id="replayRun">Play</button><button id="replayPrev">Previous play</button>' +
    '<button id="replayNext">Next play</button><label>Speed<select id="replaySpeed"><option value="1">1×</option>' +
    '<option value="10">10×</option><option value="60">60×</option></select></label>' +
    '<label>Forecast<select id="replayMode"><option value="recorded">As recorded</option>' +
    '<option value="what_if">What if</option></select></label><label id="replayModels" hidden>Model<select id="replayModel"></select></label></div>' +
    '<label>Seek through observations<input id="replayCursor" type="range" min="0" step="1" value="0" aria-describedby="replaySeekPosition"></label>' +
    '<p id="replaySeekPosition"></p>' +
    '<div class="row"><strong id="replayScore"></strong><span id="replayClock"></span><span id="replayTime"></span></div>' +
    '<p id="replayForecast"></p><p id="replayPrice"></p><div id="replayField"></div>' +
    '<div id="replayTrend" aria-label="Forecast and observed price history"></div>' +
    '<ul id="replayPlays"></ul></div></section>';
  const $ = id => root.querySelector("#" + id);
  let sessions = [], frames = [], index = 0, generation = 0, timer, playing = false;
  let restore = null;
  let seekTimer, pendingView;
  const visited = new Map();
  async function fetchJSON(path, args = {}, signal) {
    const query = new URLSearchParams(args);
    const response = await fetch("/api/replay/" + path + "?" + query, {signal});
    const value = await response.json();
    if (!response.ok) throw new Error(value.error || "Replay request failed");
    return value;
  }
  function select(el, first, items) {
    el.replaceChildren(new Option(first,""), ...items.map(([id,name])=>new Option(name,id)));
  }
  function scope() {
    const session = sessions[Number($("replayRecording").value)];
    return {recording:session.recording,snapshot:session.snapshot};
  }
  function updateURL() {
    if (!$("replayRecording").value || !location.hash.startsWith("#games?")) return;
    const query=new URLSearchParams({mode:"replay",...scope()});
    if ($("replayGame").value) query.set("game",$("replayGame").value);
    history.replaceState(null,"","#games?"+query);
  }
  root.restoreRoute = async query=>{
    restore=query;
    const match=sessions.findIndex(s=>s.recording===query.get("recording") && s.snapshot===query.get("snapshot"));
    if(match<0) return;
    if ($("replayRecording").value!==String(match)) {
      $("replayRecording").value=String(match);
      await $("replayRecording").onchange();
    }
    if(query.has("game") && $("replayGame").value!==query.get("game")) {
      $("replayGame").value=query.get("game");
      if($("replayGame").value) await $("replayGame").onchange();
    }
  };
  function stop() {
    playing = false;
    $("replayRun").textContent = "Play";
    clearTimeout(timer);
  }
  root.pauseReplay=stop;
  function cancelSeek() {
    clearTimeout(seekTimer);
    pendingView?.abort();
    generation++;
  }
  function showPosition(position) {
    const text = frames.length === 1 ? "Only one observation was recorded for this game." :
      "Observation "+(position+1)+" of "+frames.length+" · "+frames[position].known_at.slice(11,19)+" UTC";
    $("replaySeekPosition").textContent = text;
    $("replayCursor").setAttribute("aria-valuetext",text);
  }
  function display(data) {
    const s = data.state;
    $("replayScore").textContent = data.game.away_name + " " + (s.away_score ?? "—") + " · " +
      data.game.home_name + " " + (s.home_score ?? "—");
    $("replayClock").textContent = s.period ? "Q" + s.period + " " + (s.clock ?? "") : "";
    $("replayTime").textContent = "As of " + data.as_of;
    const odds = Number.isFinite(data.forecast.probability) ?  (100*data.forecast.probability).toFixed(1)+"%" : null;
    $("replayForecast").textContent = odds ? data.game.home_name+" win chance "+odds+" · "+data.forecast.model_id :
      "Win chance unavailable · " + data.forecast.reason.replaceAll("_"," ");
    const book = data.books.at(-1);
    $("replayPrice").textContent = book && book.status==="open" && (book.bid!=null || book.ask!=null) ?
      book.source+" · Bid "+(book.bid ?? "—")+" · Ask "+(book.ask ?? "—")+" dollars per $1 payout" :
      "No usable price at this point.";
    const modelSelect = $("replayModel");
    const choices = data.models.map(m=>[m.id,m.name]);
    const saved = modelSelect.value;
    if (modelSelect.options.length!==choices.length+1) {
      select(modelSelect,"Default model",choices);
      if ([...modelSelect.options].some(o=>o.value===saved)) modelSelect.value=saved;
    }
    $("replayModels").hidden = $("replayMode").value!=="what_if" || !choices.length;
    const plays = data.plays.map(p=>{
      const li=document.createElement("li");
      li.textContent = p.clock+" · "+p.summary.action+" · "+p.summary.result;
      const more=document.createElement("details");
      const label=document.createElement("summary");
      label.textContent="Full description";
      more.append(label,p.text);
      li.append(more);
      return li;
    });
    $("replayPlays").replaceChildren(...plays.reverse());
    if (window.drawRecordedField) window.drawRecordedField($("replayField"),data);
    visited.set(index,{odds:odds,ask:book?.status==="open"?book.ask:null});
    const series=[...visited.entries()].sort(([a],[b])=>a-b);
    const svg=document.createElementNS("http://www.w3.org/2000/svg","svg");
    svg.setAttribute("viewBox","0 0 640 150");
    svg.style.width="100%";
    svg.setAttribute("aria-label","Win chance and ask price by observed time");
    const start=Date.parse(frames[0].known_at);
    const end=Date.parse(frames.at(-1).known_at);
    const x=i=>35+580*(Date.parse(frames[i].known_at)-start)/Math.max(1,end-start);
    for (const [field,color] of [["odds","#1675cb"],["ask","#b54e07"]]) {
      let d="",last=-2;
      for (const [i,value] of series) {
        const v=value[field];
        if (v==null) {last=-2;continue;}
        const probability=field==="odds"?parseFloat(v)/100:Number(v);
        if (!Number.isFinite(probability)) continue;
        const y=125-105*probability;
        d+=(i===last+1?" L":" M")+x(i)+" "+y;
        last=i;
        const point=document.createElementNS(svg.namespaceURI,"circle");
        point.setAttribute("cx",x(i));point.setAttribute("cy",y);point.setAttribute("r","4");
        point.setAttribute("fill",color);
        point.addEventListener("click",()=>{stop();seek(i);});
        svg.append(point);
      }
      const line=document.createElementNS(svg.namespaceURI,"path");
      line.setAttribute("d",d);line.setAttribute("fill","none");line.setAttribute("stroke",color);
      svg.prepend(line);
    }
    const legend=document.createElement("p");
    legend.textContent="Win chance (blue) · Ask as share of $1 payout (orange)";
    const points=[...visited.entries()].sort(([a],[b])=>a-b).map(([i,v])=>{
      const b=document.createElement("button");
      b.textContent=frames[i].known_at.slice(11,19)+" · "+(v.odds ?? "No estimate")+
        " · Ask "+(v.ask ?? "—");
      b.onclick=()=>{stop();seek(i);};
      return b;
    });
    $("replayTrend").replaceChildren(legend,svg,...points.slice(-40));
  }
  async function seek(next) {
    if (!frames.length) return;
    cancelSeek();
    index=Math.min(frames.length-1,Math.max(0,next));
    $("replayCursor").value=String(index);
    showPosition(index);
    const ticket=generation;
    pendingView = new AbortController();
    try {
      const data=await fetchJSON("view",{...scope(),game:$("replayGame").value,seq:frames[index].seq,
        mode:$("replayMode").value,model:$("replayModel").value,at:frames[index].known_at},pendingView.signal);
      if (ticket!==generation || !root.isConnected) return;
      $("replayStatus").textContent="";
      display(data);
      if (playing) {
        if (index+1>=frames.length) {stop();return;}
        const gap=Date.parse(frames[index+1].known_at)-Date.parse(frames[index].known_at);
        timer=setTimeout(()=>seek(index+1),Math.max(0,gap/Number($("replaySpeed").value)));
      }
    } catch(e) {if (ticket===generation) {$("replayStatus").textContent=e.message;stop();}}
  }
  function step(dir) {
    stop();
    let n=index+dir;
    while (n>0 && n<frames.length-1 && frames[n].kind!=="play") n+=dir;
    seek(n);
  }
  $("replayRun").onclick=()=>{
    if (playing) return stop();
    playing=true;
    $("replayRun").textContent="Pause";
    seek(index);
  };
  $("replayPrev").onclick=()=>step(-1);
  $("replayNext").onclick=()=>step(1);
  $("replayCursor").oninput=event=>{
    stop();
    cancelSeek();
    const target=Number(event.target.value);
    showPosition(target);
    $("replayStatus").textContent="Seeking…";
    seekTimer=setTimeout(()=>seek(target),80);
  };
  $("replayCursor").onchange=event=>{stop();seek(Number(event.target.value));};
  $("replayMode").onchange=$("replayModel").onchange=()=>{stop();visited.clear();seek(index);};
  $("replayRecording").onchange=async()=>{
    stop(); cancelSeek(); frames=[]; visited.clear(); index=0;
    const ticket=++generation;
    $("replayControls").hidden=true;
    select($("replayGame"),"Choose a game",[]);
    if ($("replayRecording").value==="") return;
    updateURL();
    try {
      const data=await fetchJSON("games",scope());
      if(ticket!==generation) return;
      select($("replayGame"),"Choose a game",data.games.map(g=>[g.game_id,g.away_name+" at "+g.home_name]));
    } catch(e) { if(ticket===generation) $("replayStatus").textContent=e.message; }
  };
  $("replayGame").onchange=async()=>{
    stop(); cancelSeek(); frames=[]; visited.clear(); index=0;
    const ticket=++generation;
    $("replayControls").hidden=true;
    if (!$("replayGame").value) return;
    updateURL();
    try {
      const data=await fetchJSON("frames",{...scope(),game:$("replayGame").value});
      if(ticket!==generation) return;
      frames=data.frames;
      $("replayCursor").max=String(Math.max(0,frames.length-1));
      for (const id of ["replayCursor","replayRun","replayPrev","replayNext"]) $(id).disabled=frames.length<2;
      $("replayControls").hidden=!frames.length;
      if (!frames.length) $("replayStatus").textContent="No seekable observations for this game.";
      seek(0);
    } catch(e) {if(ticket===generation) $("replayStatus").textContent=e.message;}
  };
  fetchJSON("recordings").then(data=>{
    sessions=data.recordings;
    select($("replayRecording"),"Choose a recording",sessions.map((s,i)=>[String(i),s.recording+(sessions.filter(r=>r.recording===s.recording).length>1?" · version "+s.snapshot.slice(0,8):"")]));
    select($("replayGame"),"Choose a game",[]);
    if (!sessions.length) $("replayStatus").innerHTML='No recordings ready to replay. <a href="#recordings">Open recording setup</a>.';
    else if (restore) root.restoreRoute(restore);
  }).catch(e=>{$("replayStatus").textContent=e.message;});
};
