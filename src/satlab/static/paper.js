"use strict";

window.SatlabPaper = async (pane, api) => {
  const field = name => pane.querySelector("#paper" + name);
  const escape = value => String(value ?? "Unavailable").replace(/[&<>"']/g, char =>
    ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"})[char]);
  const label = value => String(value).replaceAll("_", " ");
  const dollar = value => "$" + Number(value).toFixed(2);
  const base = () => recordings[field("Recording").value];
  let recordings = [], models = [], job, request = 0;

  pane.innerHTML = `
    <div class="headline"><h1>Paper trading</h1><strong>Simulated</strong></div>
    <section>
      <form id="paperForm">
        <div class="row filters">
          <label>Sealed recording <select id="paperRecording" required></select></label>
          <label>Strategy <select id="paperStrategy">
            <option value="no_action">Observe only</option>
            <option value="fixed_edge">Fixed edge</option>
            <option value="agreement">Model agreement</option>
          </select></label>
        </div>
        <fieldset><legend>Recorded winner models</legend><div id="paperModels"></div></fieldset>
        <p id="paperBasis"></p>
        <div class="row filters">
          <label>Hypothetical fee per unit ($) <input id="paperFee" type="number" min="0" max="1" step="0.001" value="0.01" required></label>
          <label>Minimum edge <input id="paperEdge" type="number" min="0" max="1" step="0.001" value="0.02" required></label>
          <label>Size <input id="paperSize" type="number" min="1" max="100" value="5" required></label>
          <label>Delay (seconds) <input id="paperDelay" type="number" min="0" max="120" value="2" required></label>
        </div>
        <p id="paperPreview"></p>
        <div class="row"><button class="primary" id="paperStart">Start simulation</button>
          <button type="button" id="paperStop" disabled>Stop simulation</button>
        </div>
      </form>
      <p id="paperStatus" role="status"></p>
    </section>
    <section id="paperResult"></section>`;

  function preview() {
    const max = Number(field("Size").value) * (1 + Number(field("Fee").value));
    field("Preview").textContent = "Maximum cost at a $1 ask " + dollar(max) +
      " · Delay " + field("Delay").value + "s · Minimum edge " +
      (Number(field("Edge").value) * 100).toFixed(1) + " points";
  }

  function show(result) {
    const rows = result.decisions.map(row => `
      <details><summary>${escape(row.game_id)} · ${escape(row.side)} ·
        ${escape(label(row.reason))} · ${row.fill_size} of ${row.size_requested} filled</summary>
        <dl>
          <dt>Decision</dt><dd>${escape(row.decision_at)}</dd>
          <dt>Order arrives</dt><dd>${escape(row.arrival_at)}</dd>
          <dt>Estimated chance</dt><dd>${row.probability == null ? "Unavailable" : (100 * row.probability).toFixed(1) + "%"}</dd>
          <dt>Limit price</dt><dd>${row.limit_price == null ? "Unavailable" : dollar(row.limit_price)}</dd>
          <dt>Filled cost</dt><dd>${dollar(row.cost)} including ${dollar(row.fee)} in hypothetical fees</dd>
          <dt>State observation</dt><dd>${escape(row.state_seq)}</dd>
          <dt>Decision quote</dt><dd>${escape(row.decision_quote_id)}</dd>
          <dt>Fill quote</dt><dd>${escape(row.fill_quote_id)}</dd>
          <dt>Recorded model pins</dt><dd>${escape(row.forecast_digests.join(", "))}</dd>
        </dl>
      </details>`).join("");
    field("Result").innerHTML = `<h2>Simulation timeline</h2>
      <p>Cash ${dollar(result.cash)} · Reserved ${dollar(result.reserved)}</p>
      ${rows || "<p>No compatible forecast and matched market checkpoints in this recording.</p>"}`;
  }

  async function choose() {
    const choice = ++request;
    field("Start").disabled = true;
    field("Models").replaceChildren();
    if (!base()) return;
    try {
      const result = await api("paper/models", base());
      if (choice !== request) return;
      models = result.models;
      field("Status").textContent = models.length ? "" : "No recorded winner models in this snapshot.";
      field("Basis").textContent = "Recording provenance · " + result.provenance.join(", ");
      field("Models").innerHTML = models.map((model, index) => `<label class="panel">
        <input type="checkbox" name="model" value="${index}" ${index === 0 ? "checked" : ""}>
        <strong>${escape(model.name)}</strong>
        <span>${escape(model.task)} · ${escape(model.training_period)} · Inputs ${escape(model.inputs)}</span>
      </label>`).join("");
      field("Start").disabled = !models.length || Boolean(job);
    } catch (error) {
      if (choice === request) field("Status").textContent = error.message;
    }
  }

  async function poll() {
    const status = await api("paper/status", {job});
    if (status.status === "running") return;
    job = null;
    field("Start").disabled = !models.length;
    field("Stop").disabled = true;
    field("Status").textContent = status.error || "Simulation " + status.status + ".";
    if (status.result) show(status.result);
  }

  field("Recording").addEventListener("change", choose);
  field("Form").addEventListener("input", preview);
  field("Form").addEventListener("submit", async event => {
    event.preventDefault();
    if (job) return;
    const selected = [...pane.querySelectorAll('input[name="model"]:checked')].map(input => models[input.value].digest);
    const config = {
      models: selected, fee_basis: "hypothetical",
      execution: {
        strategy: field("Strategy").value, fee: field("Fee").value, threshold: field("Edge").value,
        size: Number(field("Size").value), game_cap: Number(field("Size").value),
        latency_seconds: Number(field("Delay").value)
      }
    };
    field("Start").disabled = true;
    try {
      const result = await api("paper/start", {}, {...base(), config});
      job = result.job;
      field("Stop").disabled = false;
      field("Status").textContent = "Simulation running.";
      const timer = setInterval(async () => {
        try { await poll(); }
        catch (error) {
          field("Status").textContent = error.message;
          field("Stop").disabled = true;
          field("Start").disabled = false;
          job = null;
        }
        if (!job) clearInterval(timer);
      }, 300);
    } catch (error) {
      field("Status").textContent = error.message;
      field("Start").disabled = false;
    }
  });
  field("Stop").addEventListener("click", async () => {
    try {
      await api("paper/stop", {}, {job});
      field("Stop").disabled = true;
    } catch (error) {
      field("Status").textContent = error.message;
    }
  });
  try {
    ({recordings} = await api("replay/recordings"));
    field("Recording").innerHTML = recordings.map((row, index) =>
      `<option value="${index}">${escape(row.recording)} · ${escape(row.snapshot.slice(0, 8))}</option>`).join("");
    preview();
    if (!recordings.length) field("Status").textContent = "Seal a recording to run a simulation.";
    await choose();
  } catch (error) {
    field("Status").textContent = error.message;
    field("Start").disabled = true;
  }
};
