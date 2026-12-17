"use strict";

window.SatlabExperiments = (panel, api, selection) => {
  const field = id => panel.querySelector("#experiment" + id);
  const escape = value => String(value ?? "Unavailable").replace(/[&<>"']/g, char =>
    ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"})[char]);
  let job = null;
  panel.innerHTML = `<section>
    <h2>Compare experiments</h2>
    <p>Simulated runs use the winner models selected above.</p>
    <form id="experimentForm">
      <label>Sealed recordings <select multiple id="experimentRecordings" required></select></label>
      <fieldset><legend>1. Policies</legend>
        <label><input type="checkbox" name="policy" value="no_action" checked>Observe only</label>
        <label><input type="checkbox" name="policy" value="fixed_edge" checked>Fixed edge</label>
      </fieldset>
      <fieldset><legend>2. Evaluation window (UTC)</legend>
        <label>Test starts <input type="date" id="experimentStartDate" required></label>
        <label>Test ends before <input type="date" id="experimentEndDate" required></label>
      </fieldset>
      <div class="row"><button type="submit">Preview combinations</button>
        <button type="button" class="primary" id="experimentRun" disabled>Start experiment</button>
        <button type="button" id="experimentStop" disabled>Cancel experiment</button></div>
    </form>
    <p id="experimentPreview" role="status"></p>
    <div id="experimentResults"></div></section>`;
  let spec;
  field("Form").addEventListener("input", () => {
    spec = null;
    field("Run").disabled = true;
  });
  field("Form").addEventListener("submit", async event => {
    event.preventDefault();
    const picked = selection();
    const strategy = [...panel.querySelectorAll("input[name=policy]:checked")].map(input => input.value);
    const draft = {
      snapshots: [...field("Recordings").selectedOptions].map(option => picked.recordings[option.value]),
      models: picked.models,
      policies: strategy.map(strategy => ({...picked.execution, strategy})),
      seed: 42, metrics: ["brier", "log_loss"],
      split: {development_games: [], test_start: field("StartDate").value + "T00:00:00Z",
        test_end: field("EndDate").value + "T00:00:00Z"},
    };
    try {
      const result = await api("paper/experiment/preview", {}, draft);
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
          if (data.result) draw(data.result);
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

  function draw(result) {
    const items = result.runs.map((run, i) => {
      if (run.status !== "complete") return `<li>Run ${i + 1} · ${escape(run.status)} ${escape(run.reason || "")}</li>`;
      const row = run.result;
      const rows = row.timeline.map(order => `<li>${escape(order.game_id)} ·
        ${escape(order.reason.replaceAll("_", " "))} · ${order.fill_size} units
        ${[["Exact field state", order.state_seq], ["Exact book", order.fill_quote_id || order.decision_quote_id]]
          .filter(([,seq]) => seq != null).map(([label,seq]) => `<button type="button" data-run="${i}"
          data-seq="${seq}">${label}</button>`).join("")}</li>`).join("");
      return `<li><details><summary>${escape(row.config.models.join(", "))} ·
        ${escape(row.config.execution.strategy.replaceAll("_", " "))} · Realized P&amp;L $${Number(row.realized_pnl).toFixed(2)}</summary>
        <p>${row.filled_orders} filled orders of ${row.orders} · ${row.coverage.unquoted_games.length} games without an actionable quote</p>
        <canvas height="72" width="360" data-series="${i}" aria-label="Realized profit by settlement time"></canvas>
        <details><summary>Forecast quality</summary><pre>${escape(JSON.stringify(row.forecast_scores, null, 2))}</pre></details>
        <ul>${rows || "<li>No compatible market decisions.</li>"}</ul>
      </details></li>`;
    }).join("");
    field("Results").innerHTML = `<h3>Simulated experiment results</h3><ul>${items}</ul>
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

  return {
    invalidate() {
      spec = null;
      field("Run").disabled = true;
    },
    recordings() {
      const menu = field("Recordings");
      if (menu.options.length) return;
      const picked = selection();
      menu.innerHTML = picked.recordings.map((row, index) =>
        `<option value="${index}" ${row === picked.base ? "selected" : ""}>
          ${escape(row.recording)} · ${escape(row.snapshot.slice(0, 8))}
        </option>`).join("");
    }
  };
};
