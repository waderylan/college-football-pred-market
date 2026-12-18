"use strict";

(() => {
  const $ = id => document.getElementById(id);
  const dialog = $("recordingDialog");
  const message = $("recordingMessage");
  const start = $("startRecording");
  const stop = $("stopRecording");
  let timer, current, busy = false;
  let generation = 0;
  const reasons = {
    rate_limited:"Provider rate limit",
    timeout:"Provider timed out",
    transport_failure:"Provider disconnected",
    malformed_provider:"Invalid provider response",
    disk_budget:"Disk limit reached",
    oversized_response:"Response size limit reached",
    offline:"Offline",
  };
  const statusName = {
    running:"Recording", stopping:"Stopping", stopped:"Stopped",
    interrupted:"Interrupted", missing:"Waiting for recorder",
  };

  function element(tag, text) {
    const item = document.createElement(tag);
    item.textContent = text;
    return item;
  }

  async function request(path, body) {
    const headers = { Accept:"application/json" };
    if (body) {
      const response = await fetch("/api/meta");
      if (!response.ok) throw new Error("Local session unavailable");
      const meta = await response.json();
      headers["X-Lab-Token"] = meta.token;
      headers["Content-Type"] = "application/json";
    }
    const response = await fetch(path, body ? {method:"POST",headers,body:JSON.stringify(body)} : {headers});
    const value = await response.json();
    if (!response.ok) throw new Error(value.error || "Recorder request failed");
    return value;
  }

  function timestamp(value) {
    if (!value) return "No receipt yet";
    const time = new Date(value);
    return Number.isNaN(time.valueOf()) ? "Receipt time unavailable" : time.toLocaleString();
  }

  function render(state) {
    const rows = $("recordingRows");
    rows.replaceChildren();
    current = state.sessions.find(row=>row.running);
    const visible = current || state.sessions.at(-1);
    start.disabled = busy || !state.enabled || Boolean(current);
    stop.disabled = busy || !current || current.stop_requested;
    if (!busy) message.textContent = state.failure || (!state.enabled
      ? "Start the local dashboard with a recording config to enable live capture."
      : state.demo ? "Demo · invented data" : "Local recorder");
    for (const row of state.cloud || []) {
      rows.append(element("h3","Cloud capture · "+row.id+" · "+row.status));
      if (row.last_receipt) rows.append(element("p","Last receipt · "+timestamp(row.last_receipt)));
      if (row.synced_at) rows.append(element("p","Last sync · "+timestamp(row.synced_at)));
      if (row.last_segment != null) rows.append(element("p","Imported through observation "+row.last_segment));
      if (row.error) rows.append(element("p",row.error));
    }
    if (!visible) {
      if (!state.cloud?.length) rows.append(element("p","No recordings yet."));
      return;
    }
    rows.append(element("h3",(statusName[visible.state] || visible.state) + " · " + visible.id));
    rows.append(element("p",visible.packet_count + " packets · " + visible.event_count + " observations"));
    rows.append(element("p","Latest receipt · " + timestamp(visible.latest_receipt)));
    if (Number.isFinite(visible.active_games)) {
      rows.append(element("p",visible.active_games + " active games · " + visible.matched_markets + " matched markets"));
    }
    for (const [source,health] of Object.entries(visible.sources || {})) {
      const status = health.status === "ok" ? "Receiving" : reasons[health.status] || health.status;
      rows.append(element("p",source.toUpperCase() + " · " + status + " · " + timestamp(health.latest_receipt)));
    }
    for (const [reason,count] of Object.entries(visible.reason_counts || {})) {
      rows.append(element("p",(reasons[reason] || reason.replaceAll("_"," "))+" · "+count));
    }
  }

  async function refresh() {
    const ticket = ++generation;
    try {
      const state = await request("/api/recordings");
      if (ticket === generation && dialog.open) render(state);
    } catch (error) {
      if (ticket === generation && dialog.open) message.textContent = error.message;
    }
  }

  $("feedStatus").onclick = () => {
    dialog.showModal();
    refresh();
    timer = setInterval(refresh,1000);
  };
  dialog.addEventListener("close",()=>clearInterval(timer));

  async function mutate(path, body) {
    if (busy) return;
    busy = true;
    start.disabled = stop.disabled = true;
    try {
      await request(path,body);
      await refresh();
      busy = false;
      await refresh();
    } catch (error) {
      busy = false;
      await refresh();
      message.textContent = error.message;
    }
  }
  start.onclick = ()=>mutate("/api/recordings/start",{});
  stop.onclick = ()=>{ if (current) mutate("/api/recordings/stop",{id:current.id}); };
})();
