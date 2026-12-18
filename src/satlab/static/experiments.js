"use strict";

window.SatlabExperiments = (panel, api, selection) => {
  const field = id => panel.querySelector("#experiment" + id);
  const escape = value => String(value ?? "Unavailable").replace(/[&<>"']/g, char =>
    ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"})[char]);
  let job = null, request=0, selectedModels=[];
  let mode="compare", historyRequest=0, latestResult=null;
  const modelNames=new Map();
  panel.innerHTML = `<section>
    <h2 id="experimentTitle">Compare experiments</h2>
    <p id="experimentIntro">Compare strategies over the same recorded games and model forecasts.</p>
    <form id="experimentForm">
      <h3>1. Recorded games</h3><label>Recordings <select multiple id="experimentRecordings" required></select></label>
      <p id="experimentCoverage" role="status"></p>
      <fieldset><legend>Models that predict the winner</legend><div id="experimentModels"></div></fieldset>
      <fieldset><legend>2. Strategies</legend>
        <label><input type="checkbox" name="policy" value="no_action" checked>Observe only</label>
        <label><input type="checkbox" name="policy" value="fixed_edge" checked>Fixed edge</label>
      </fieldset>
      <fieldset><legend>3. Test dates (UTC)</legend>
        <label>Test starts <input type="date" id="experimentStartDate" required></label>
        <label>Test ends before <input type="date" id="experimentEndDate" required></label>
      </fieldset>
      <fieldset><legend>4. Trading assumptions</legend><div class="row filters">
        <label>Fee per contract ($)<input id="experimentFee" type="number" min="0" max="1" step="0.001" required></label>
        <label>Minimum edge (0–1)<input id="experimentEdge" type="number" min="0" max="1" step="0.001" required></label>
        <label>Contracts per trade<input id="experimentSize" type="number" min="1" max="100" required></label>
        <label>Starting budget ($)<input id="experimentBudget" type="number" min="0.01" step="0.01" required></label>
        <label>Delay (seconds)<input id="experimentDelay" type="number" min="0" max="120" required></label></div></fieldset>
      <div class="row"><button type="submit" id="experimentPreviewButton" disabled>Preview combinations</button>
        <button type="button" class="primary" id="experimentRun" disabled>Start experiment</button>
        <button type="button" id="experimentStop" disabled>Cancel experiment</button></div>
    </form>
    <p id="experimentPreview" role="status"></p>
    <div id="experimentHistory" hidden>
      <label>Saved comparison <select id="experimentSaved"></select></label>
      <p id="experimentHistoryStatus" role="status"></p>
    </div>
    <div id="experimentResults"></div></section>`;
  let spec, revision=0;
  const invalidate=()=>{
    revision++;
    spec = null;
    field("Run").disabled = true;
    if (!job) field("Preview").textContent = "Preview the selected combinations before starting.";
  };
  field("Form").addEventListener("input",invalidate);
  field("Recordings").addEventListener("change",()=>loadModels());
  field("Form").addEventListener("submit", async event => {
    event.preventDefault();
    const picked = selection();
    const submitted = revision;
    const strategy = [...panel.querySelectorAll("input[name=policy]:checked")].map(input => input.value);
    const selected = [...field("Models").querySelectorAll("input:checked")].map(input=>input.value);
    const execution={fee:field("Fee").value,threshold:field("Edge").value,size:Number(field("Size").value),
      game_cap:Number(field("Size").value),starting_cash:field("Budget").value,latency_seconds:Number(field("Delay").value)};
    const draft = {
      snapshots: [...field("Recordings").selectedOptions].map(option => picked.recordings[option.value]),
      models: selected,
      policies: strategy.map(strategy => ({...execution, strategy})),
      seed: 42, metrics: ["brier", "log_loss"],
      split: {development_games: [], test_start: field("StartDate").value + "T00:00:00Z",
        test_end: field("EndDate").value + "T00:00:00Z"},
    };
    try {
      const result = await api("paper/experiment/preview", {}, draft);
      if(submitted!==revision) return;
      spec = draft;
      field("Run").disabled = Boolean(job);
      const counts = result.coverage.map(row => row.games + " games, " + row.aligned_decisions +
        " aligned decisions (" + row.cohort + ")").join(" · ");
      field("Preview").textContent = result.run_count + " combinations · " + counts;
    } catch (error) {
      field("Preview").textContent = error.message;
    }
  });
  field("Run").addEventListener("click", async () => {
    field("Run").disabled = true;
    try {
      ({job} = await api("paper/experiment/start", {}, spec));
      field("Stop").disabled = false;
      field("Preview").textContent = "Experiment running.";
      const timer = setInterval(async () => {
        try {
          const data = await api("paper/status", {job});
          if (data.status === "running") return;
          if (data.result) {
            latestResult=data.result;
            if(mode==="compare") draw(data.result);
          }
          field("Preview").textContent = data.error || "Experiment " + data.status + ".";
        } catch (error) {
          field("Preview").textContent = error.message;
        }
        job = null;
        clearInterval(timer);
        field("Run").disabled = !spec;
        field("Stop").disabled = true;
      }, 300);
    } catch (error) {
      field("Preview").textContent = error.message;
      field("Run").disabled = false;
    }
  });
  field("Stop").addEventListener("click", async () => {
    if (!job) return;
    try {
      await api("paper/stop", {}, {job});
      field("Stop").disabled = true;
    } catch (error) {
      field("Preview").textContent = error.message;
    }
  });

  const number = value => Number.isFinite(value) ? value.toFixed(3) : "Unavailable";
  const strategyName = value => ({no_action:"Observe only",fixed_edge:"Fixed edge",agreement:"Model agreement"})[value] || value.replaceAll("_"," ");
  function forecastTable(scores) {
    const rows=Object.entries(scores).flatMap(([horizon, data]) => ["brier","log_loss"]
      .filter(metric=>data[metric]).map(metric=>{
        const score=data[metric];
        return `<tr><td>${horizon==="pregame"?"Before game":"Before play"}</td><td>${metric==="brier"?"Brier score":"Log loss"}</td>
          <td>${number(score.challenger?.loss)}</td><td>${number(score.baseline?.loss)}</td><td>${score.challenger?.coverage?.scored_rows ?? 0}</td></tr>`;
      }));
    return rows.length?`<div class="scroll"><table><thead><tr><th>When</th><th>Score (lower is better)</th><th>Model</th><th>50% baseline</th><th>Predictions scored</th></tr></thead><tbody>${rows.join("")}</tbody></table></div>`:"<p>No outcomes available to score.</p>";
  }

  function draw(result) {
    const items = result.runs.map((run, i) => {
      if (run.status !== "complete") return `<li>Run ${i + 1} · ${escape(run.status)} ${escape(run.reason || "")}</li>`;
      const row = run.result;
      const rows = row.timeline.map(order => `<li>${escape(order.game_id)} ·
        ${escape(order.reason.replaceAll("_", " "))} · ${order.fill_size} units
        ${[["Exact field state", order.state_seq], ["Exact book", order.fill_quote_id || order.decision_quote_id]]
          .filter(([,seq]) => seq != null).map(([label,seq]) => `<button type="button" data-run="${i}"
          data-seq="${seq}">${label}</button>`).join("")}</li>`).join("");
      const names=row.config.models.map((id,index)=>modelNames.get(id)||`Saved model ${index+1}`);
      return `<li><details><summary>${escape(names.join(", "))} ·
        ${escape(strategyName(row.config.execution.strategy))} · Realized P&amp;L $${Number(row.realized_pnl).toFixed(2)}</summary>
        <p>${row.filled_orders} filled orders of ${row.orders} · ${row.coverage.unquoted_games.length} games without an actionable quote</p>
        <canvas height="72" width="360" data-series="${i}" aria-label="Realized profit by settlement time"></canvas>
        <h4>Prediction scores</h4>${forecastTable(row.forecast_scores)}
        <details><summary>Full evaluation details</summary><pre>${escape(JSON.stringify(row.forecast_scores, null, 2))}</pre></details>
        <ul>${rows || "<li>No compatible market decisions.</li>"}</ul>
      </details></li>`;
    }).join("");
    field("Results").innerHTML = `<h3>Run results</h3><p>Simulated profit and loss, forecast scores and recorded evidence for each run.</p><ul class="experiment-results">${items}</ul>
      <pre id="experimentProof" tabindex="0" hidden></pre>`;
    for (const canvas of field("Results").querySelectorAll("canvas")) {
      const history = result.runs[canvas.dataset.series].result.pnl_history;
      const values = [0, ...history.map(point => Number(point.pnl))];
      const max = Math.max(0.01, ...values) , min = Math.min(-0.01, ...values);
      const draw = canvas.getContext("2d");
      draw.strokeStyle = "#ed4926";
      draw.lineWidth = 2;
      draw.beginPath();
      values.forEach((value, i) => {
        const x = 5 + (canvas.width - 10) * i / Math.max(1, values.length - 1);
        const y = 5 + (canvas.height - 10) * (max - value) / (max - min);
        if (i) draw.lineTo(x, y); else draw.moveTo(x, y);
      });
      draw.stroke();
    }
    for (const link of field("Results").querySelectorAll("[data-seq]")) {
      link.addEventListener("click", async () => {
        const box = field("Proof");
        box.hidden = false;
        try {
          const event = await api("paper/proof", {...result.runs[link.dataset.run].result.source, seq: link.dataset.seq});
          box.textContent = JSON.stringify(event, null, 2);
        } catch (error) {
          box.textContent = error.message;
        }
      });
    }
  }

  async function loadModels() {
    const ticket=++request;
    const refs=selection().recordings;
    const previous=[...field("Models").querySelectorAll("input:checked")].map(input=>input.value);
    field("Models").innerHTML="";
    field("PreviewButton").disabled=true;
    field("Coverage").textContent="Checking recorded models…";
    invalidate();
    try {
      const options=[...field("Recordings").selectedOptions];
      const sources=await Promise.all(options.map(option=>api("paper/models",refs[option.value])));
      if(ticket!==request) return;
      const byDigest=new Map();
      for(const source of sources) for(const model of source.models) {
        byDigest.set(model.digest,model);
        modelNames.set(model.digest,model.name);
      }
      const wanted=previous.length?previous:selectedModels;
      field("Models").innerHTML=[...byDigest.values()].map(model=>`<label class="panel"><input type="checkbox" value="${escape(model.digest)}" ${wanted.includes(model.digest)?"checked":""}><strong>${escape(model.name)}</strong><span>${escape(model.training_period)} · ${escape(model.inputs)}</span></label>`).join("")||"<p>No winner forecasts in these recordings.</p>";
      field("PreviewButton").disabled=!byDigest.size;
      field("Coverage").textContent=sources.length?`${sources.reduce((n,s)=>n+s.games,0)} recorded games · Data source: ${[...new Set(sources.flatMap(s=>s.provenance))].join(", ")}`:"No recordings selected.";
      const starts=sources.map(s=>s.test_start).filter(Boolean).sort();
      const ends=sources.map(s=>s.test_end).filter(Boolean).sort();
      if(!field("StartDate").value && starts.length) field("StartDate").value=starts[0];
      if(!field("EndDate").value && ends.length) field("EndDate").value=ends.at(-1);
    } catch(error) { if(ticket===request) field("Coverage").textContent=error.message; }
  }

  async function openSaved(id) {
    const ticket=++historyRequest;
    field("HistoryStatus").textContent="Loading saved results…";
    field("Results").replaceChildren();
    if (!id) {
      field("HistoryStatus").textContent="Choose a saved comparison.";
      return;
    }
    try {
      const result=await api("paper/experiment",{id});
      const sources=await Promise.allSettled(result.plan.snapshots.map(ref=>api("paper/models",ref)));
      if(ticket!==historyRequest || mode!=="results" || !location.hash.startsWith("#paper")) return;
      for(const source of sources) if(source.status==="fulfilled") for(const model of source.value.models) modelNames.set(model.digest,model.name);
      const params=new URLSearchParams(location.hash.split("?")[1]);
      params.set("run",id);
      window.history.replaceState(null,"","#paper?"+params);
      field("HistoryStatus").textContent="Comparison "+result.status+".";
      draw(result);
    } catch(error) {
      if(ticket===historyRequest && mode==="results") field("HistoryStatus").textContent=error.message;
    }
  }
  field("Saved").addEventListener("change",()=>openSaved(field("Saved").value));

  return {
    deactivate() {
      mode="inactive";
      historyRequest++;
    },
    edit() {
      mode="compare";
      historyRequest++;
      field("Title").textContent="Compare experiments";
      field("Intro").textContent="Compare strategies over the same recorded games and model forecasts.";
      field("Form").hidden=false;
      field("Preview").hidden=false;
      field("History").hidden=true;
      if(latestResult) draw(latestResult);
      else field("Results").replaceChildren();
      this.recordings();
    },
    async history(id) {
      mode="results";
      const ticket=++historyRequest;
      field("Title").textContent="Saved results";
      field("Intro").textContent="Review previous comparisons and their simulated trading results.";
      field("Form").hidden=true;
      field("Preview").hidden=true;
      field("History").hidden=false;
      field("Saved").replaceChildren();
      field("Results").replaceChildren();
      field("HistoryStatus").textContent="Loading saved comparisons…";
      try {
        const {comparisons,unavailable}=await api("paper/experiments");
        if(ticket!==historyRequest || mode!=="results") return;
        const menu=field("Saved");
        for(const item of comparisons) {
          const option=new Option(
            `${item.recordings.join(", ")} · ${item.saved_at.slice(0,10)} · ${item.completed}/${item.runs} completed (${item.status})`,item.id);
          menu.add(option);
        }
        if(!comparisons.length) {
          field("HistoryStatus").textContent=unavailable?
            "Saved comparisons could not be read.":"No saved comparisons yet. Run a comparison to see its results here.";
          return;
        }
        if(id && !comparisons.some(row=>row.id===id)) {
          menu.selectedIndex=-1;
          field("HistoryStatus").textContent="This saved comparison is unavailable.";
          return;
        }
        menu.value=id||comparisons[0].id;
        await openSaved(menu.value);
      } catch(error) {
        if(ticket===historyRequest && mode==="results") field("HistoryStatus").textContent=error.message;
      }
    },
    invalidate() {
      invalidate();
    },
    recordings() {
      const menu = field("Recordings");
      if (menu.options.length) return;
      const picked = selection();
      selectedModels=picked.models;
      const {execution}=picked;
      for(const [fieldName,value] of Object.entries({Fee:execution.fee,Edge:execution.threshold,Size:execution.size,Budget:execution.starting_cash,Delay:execution.latency_seconds})) field(fieldName).value=value;
      menu.innerHTML = picked.recordings.map((row, index) =>
        `<option value="${index}" ${row === picked.base ? "selected" : ""}>
          ${escape(row.recording)}${picked.recordings.filter(ref=>ref.recording===row.recording).length>1?" · version "+escape(row.snapshot.slice(0,8)):""}
        </option>`).join("");
      if(!picked.recordings.length) field("Coverage").innerHTML='No recordings ready to replay. <a href="#recordings">Open recording setup</a>.';
      else loadModels();
    }
  };
};
