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
    <div class="headline"><h1>Paper trading</h1><strong>Simulated</strong>
      <button type="button" id="paperExperiments" aria-expanded="false">Experiments</button></div>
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
          <label>Starting budget ($) <input id="paperBudget" type="number" min="0.01" step="0.01" value="10" required></label>
          <label>Delay (seconds) <input id="paperDelay" type="number" min="0" max="120" value="2" required></label>
        </div>
        <p id="paperPreview"></p>
        <div class="row"><button class="primary" id="paperStart">Start simulation</button>
          <button type="button" id="paperStop" disabled>Stop simulation</button>
        </div>
      </form>
      <p id="paperStatus" role="status"></p>
    </section>
    <div id="paperExperimentPanel" hidden></div>
    <section id="paperResult"></section>
    <section id="paperPortfolio" hidden></section>`;

  function preview() {
    const modelsPicked = [...pane.querySelectorAll('input[name="model"]:checked')].map(input => models[input.value]);
    const reference = modelsPicked[0]?.preview;
    const sameQuote = reference && modelsPicked.every(model => model.preview?.market_quote_id === reference.market_quote_id);
    const fee = Number(field("Fee").value);
    let label = "Recorded price preview unavailable";
    if (sameQuote) {
      const ask = Number(reference.market_ask);
      const chance = Math.min(...modelsPicked.map(model => reference.market_side === "home"
        ? Number(model.preview.probability) : 1 - Number(model.preview.probability)));
      const edge = (chance - ask - fee) * 100;
      label = "Sample ask " + dollar(ask) + " · Fee " + dollar(fee) + " per unit · Estimated edge " +
        edge.toFixed(1) + " points · Maximum cost at this ask " + dollar((ask + fee) * Number(field("Size").value));
    }
    field("Preview").textContent = label + " · Delay " + field("Delay").value + "s · Minimum edge " +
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
    if (result.portfolio) portfolio(result);
  }

  function portfolio(result) {
    const panel = field("Portfolio");
    const account = result.portfolio.account;
    const inputs = result.inputs;
    const active = result.portfolio;
    panel.hidden = false;
    panel.innerHTML = `<h2>Portfolio</h2>
      <p>Account <code>${escape(account)}</code></p>
      <label>Through ledger entry <input id="paperCursor" type="number" min="0" max="${active.through_seq}" value="${active.through_seq}"></label>
      <label>Game <select id="paperPortfolioGame"><option value="">All games</option>
        ${[...new Set(Object.values(active.positions).map(row => row.game_id))].map(game =>
          `<option value="${escape(game)}">${escape(game)}</option>`).join("")}
      </select></label>
      <div id="paperBalances"></div><div id="paperPositions"></div>
      <pre id="paperProof" tabindex="0" hidden></pre>`;
    const draw = report => {
      field("Balances").innerHTML = `<dl><dt>Cash</dt><dd>${dollar(report.cash)}</dd>
        <dt>Reserved</dt><dd>${dollar(report.reserved)}</dd>
        <dt>Open cost</dt><dd>${dollar(report.open_cost)}</dd>
        <dt>Realized P&amp;L</dt><dd>${dollar(report.realized_pnl)}</dd></dl>`;
      field("Positions").innerHTML = Object.values(report.positions).map(position => {
        const proof = position.proof;
        const links = [["Field state", proof.state_seq], ["Decision quote", proof.decision_quote_id],
          ["Fill quote", proof.fill_quote_id], ["Venue settlement", position.settlement?.proof.event_seq]];
        return `<details><summary>${escape(position.game_id)} · ${position.quantity} units · ${dollar(position.cost)}</summary>
          <p>${escape(position.settlement?.outcome || position.settlement_reason || "Awaiting a confirmed venue settlement")}</p>
          <p>Liquidation value unavailable</p>
          <p>Model ${escape(proof.forecast_digests?.join(", "))}</p>
          <p>Rule digest <code>${escape(proof.rule_digest)}</code></p>
          <div class="row">${links.filter(([,seq]) => seq != null).map(([name,seq]) =>
            `<button type="button" data-paper-proof="${seq}">${name}</button>`).join("")}</div></details>`;
      }).join("") || "<p>No filled positions at this cursor.</p>";
      field("Proof").hidden = true;
      for (const button of field("Positions").querySelectorAll("[data-paper-proof]")) {
        button.addEventListener("click", async () => {
          const box = field("Proof");
          box.hidden = false;
          try {
            const observation = await api("paper/proof", {recording: inputs.recording,
              snapshot: inputs.snapshot, seq: button.dataset.paperProof});
            box.textContent = JSON.stringify(observation, null, 2);
          } catch (error) {
            box.textContent = error.message;
          }
        });
      }
    };
    const refresh = async () => {
      try {
        draw(await api("paper/account", {account, through: field("Cursor").value,
          game: field("PortfolioGame").value}));
      } catch (error) {
        field("Positions").textContent = error.message;
      }
    };
    field("Cursor").addEventListener("change", refresh);
    field("PortfolioGame").addEventListener("change", refresh);
    draw(active);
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
      preview();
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

  const selection = () => ({
    base: base(),
    recordings,
    models: [...pane.querySelectorAll('input[name="model"]:checked')].map(input => models[input.value].digest),
    execution: {fee: field("Fee").value, threshold: field("Edge").value,
      size: Number(field("Size").value), game_cap: Number(field("Size").value),
      starting_cash: field("Budget").value, latency_seconds: Number(field("Delay").value)}
  });
  const experiments = window.SatlabExperiments(field("ExperimentPanel"), api, selection);
  field("Experiments").addEventListener("click", () => {
    const panel = field("ExperimentPanel");
    panel.hidden = !panel.hidden;
    field("Experiments").setAttribute("aria-expanded", String(!panel.hidden));
    if (!panel.hidden) experiments.recordings();
  });
  field("Recording").addEventListener("change", choose);
  field("Form").addEventListener("input", preview);
  field("Form").addEventListener("input", experiments.invalidate);
  field("Form").addEventListener("submit", async event => {
    event.preventDefault();
    if (job) return;
    const selected = selection();
    const config = {
      models: selected.models, fee_basis: "hypothetical",
      execution: {...selected.execution, strategy: field("Strategy").value}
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
