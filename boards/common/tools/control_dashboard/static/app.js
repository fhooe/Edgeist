"use strict";
// Edgeist Control: configure a test, give it a model, divide the layers over the boards, check the memory.
// The server (control_dashboard.py) computes every number; this page shows them and keeps the test.

const $ = (id) => document.getElementById(id);
const esc = (text) => String(text ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const NODE_COLORS = ["#9aa7b5", "#4cc2ff", "#38d0c5", "#7aa8ff", "#5fd38d", "#c792ea", "#82aaff", "#4dd0e1", "#aed581", "#90caf9", "#80cbc4", "#b39ddb", "#81d4fa", "#a5d6a7", "#ce93d8", "#9fa8da"];
const MODE_TITLES = { inference: "inference only", full: "retrains every layer", last_layer: "retrains the last layer", frozen_prefix: "retrains from a layer on" };

const ui = {
  lab: null,            // /api/state
  config: newConfig(),  // the test on the page
  model: null,          // meta of its model (with the description of edgeist-plan-model)
  check: null,          // /api/check of the config
  checkError: null,
  selected: null,       // name of the board shown in the node panel, or "PC"
  savedFile: null,      // file of the saved test this one was loaded from or saved as
  savedSnapshot: null,  // the config as saved: the page has unsaved changes when it differs
  storedModels: [],
  repoModels: [],
  checkSeq: 0,
};
ui.savedSnapshot = snapshot(ui.config);

function newConfig() {
  return { format: "edgeist-control-test", version: 1, name: "", notes: "", scope: "network", model: null,
           training: { mode: "full", frozen_prefix: 0, optimizer: "sgd", bptt_window: 0 }, lab: "", nodes: [] };
}
// The lab file is derived from the boards (the first file that has them all): it is not a change of its own.
function snapshot(config) { return JSON.stringify({ ...config, lab: undefined }); }
function dirty() { return snapshot(ui.config) !== ui.savedSnapshot; }

// --- Formatting -------------------------------------------------------------------------------------

function bytes(value) {
  if (value == null || isNaN(value)) return "–";
  return Number(value).toLocaleString("en") + " B";
}
function size(value) {
  if (value == null || isNaN(value)) return "–";
  const v = Number(value);
  if (Math.abs(v) >= 1e9) return (v / 1e9).toFixed(2) + " GB";
  if (Math.abs(v) >= 1024 * 1024) return (v / 1024 / 1024).toFixed(v % (1024 * 1024) ? 2 : 0) + " MiB";
  if (Math.abs(v) >= 1024) return (v / 1024).toFixed(v % 1024 ? 1 : 0) + " KiB";
  return v + " B";
}
function duration(seconds) {
  if (seconds == null || isNaN(seconds)) return "";
  seconds = Math.round(Number(seconds));
  if (seconds < 120) return seconds + " s";
  if (seconds < 7200) return Math.round(seconds / 60) + " min";
  return Math.round(seconds / 3600) + " h";
}
function shapeText(shape) {
  if (!shape) return "";
  const [c, h, w] = shape;
  if (c === 1 && h === 1) return String(w);
  if (c === 1) return `${h}×${w}`;
  return `${c}×${h}×${w}`;
}
function percent(part, whole) { return whole > 0 ? Math.round((100 * part) / whole) : 0; }
function source(src) { return src ? `<code>${esc(src.path)}${src.line ? ":" + src.line : ""}</code>` : ""; }

// --- Server -----------------------------------------------------------------------------------------

async function api(method, path, body) {
  const response = await fetch(path, {
    method, cache: "no-store",
    headers: body !== undefined ? { "Content-Type": "application/json" } : undefined,
    body: body !== undefined ? JSON.stringify(body) : undefined,
  });
  let value = null;
  try { value = await response.json(); } catch (error) { value = { error: `${response.status} ${response.statusText}` }; }
  if (!response.ok) {
    const error = new Error(value?.error || `${response.status} ${response.statusText}`);
    error.status = response.status;
    throw error;
  }
  return value;
}

// A question on the page (instead of the browser's prompt() and confirm()): resolves to the text
// typed (with `value`), true (without), or null when cancelled.
// It answers on the form's submit (OK, or Enter in the field), Cancel and Escape themselves: the
// dialog's own close event comes late or not at all in some embedded browsers.
function ask({ title, text = "", value = null, ok = "OK", danger = false }) {
  return new Promise((resolve) => {
    const dialog = $("ask-dialog"), form = $("ask-form"), input = $("ask-input"), okButton = $("ask-ok");
    $("ask-title").textContent = title;
    $("ask-text").textContent = text;
    $("ask-text").hidden = !text;
    input.hidden = value === null;
    input.value = value ?? "";
    okButton.textContent = ok;
    okButton.className = danger ? "danger" : "primary";
    let answered = false;
    const answer = (result) => {
      if (answered) return;
      answered = true;
      form.onsubmit = null;
      $("ask-cancel").onclick = null;
      dialog.onkeydown = null;
      if (dialog.open) dialog.close();
      resolve(result);
    };
    form.onsubmit = (event) => {
      event.preventDefault();
      answer(value === null ? true : input.value.trim() || null);
    };
    $("ask-cancel").onclick = () => answer(null);
    dialog.onkeydown = (event) => { if (event.key === "Escape") { event.preventDefault(); answer(null); } };
    dialog.showModal();
    (value === null ? okButton : input).focus();
    if (value !== null) input.select();
  });
}

let toastTimer = null;
function toast(text, kind = "") {
  const box = $("toast");
  box.textContent = text;
  box.className = "toast " + kind;
  box.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { box.hidden = true; }, kind === "bad" ? 9000 : 4500);
}

// --- Board helpers ----------------------------------------------------------------------------------

function boardByName(name) { return (ui.lab?.boards || []).find((board) => board.name === name); }
function nodeIndexOf(name) { return ui.config.nodes.findIndex((node) => node.board === name); }
function nodeColor(index) { return index === 0 ? "var(--coordinator)" : NODE_COLORS[index % NODE_COLORS.length]; }
function checkRow(index) { return ui.check?.nodes?.find((row) => row.node === index) || null; }
function nodeFindings(index) { return (ui.check?.findings || []).filter((item) => item.node === index); }
function trains() { return ui.config.training.mode !== "inference"; }

function trainedLayers() {
  const layers = ui.model?.description?.layers || [];
  const withParams = layers.filter((l) => l.weights_trainable + l.bias_trainable > 0).map((l) => l.index);
  const mode = ui.config.training.mode;
  if (mode === "full") return new Set(withParams);
  if (mode === "last_layer") return new Set(withParams.slice(-1));
  if (mode === "frozen_prefix") return new Set(withParams.filter((i) => i >= (ui.config.training.frozen_prefix || 0)));
  return new Set();
}

function rssiBars(rssi) {
  if (rssi == null) return "";
  const value = Number(rssi), on = value > -55 ? 4 : value > -65 ? 3 : value > -75 ? 2 : 1;
  return `<span class="rssi" title="${esc(rssi)} dBm">${[4, 7, 10, 12].map((h, i) => `<i style="height:${h}px" class="${i < on ? "on" : ""}"></i>`).join("")}</span>`;
}

// --- Left: the nodes --------------------------------------------------------------------------------

function nodeBadge(name) {
  const index = nodeIndexOf(name);
  if (index < 0) return "";
  const node = ui.config.nodes[index];
  const range = node.first != null && node.last != null ? ` [${node.first}, ${node.last})` : "";
  const errors = nodeFindings(index).filter((item) => item.level === "error");
  const status = !ui.check ? "" : errors.length
    ? `<span class="badge bad" title="${esc(errors.map((e) => e.message).join("\n"))}">${errors.some((e) => e.kind.endsWith("ram")) ? "RAM!" : "error"}</span>`
    : checkRow(index) ? '<span class="badge ok">fits</span>' : "";
  return `<span class="badge node" style="background:${nodeColor(index)}">node ${index}${range}</span>${status}`;
}

function boardCard(board) {
  const live = board.online, usb = board.usb;
  const dot = live ? (board.age > 6 ? "stale" : "online") : usb ? "usb" : "";
  const link = board.link === "wlan" ? "wlan" : "ethernet";
  let meta;
  if (live) meta = `${esc(board.ip)}${board.via ? " · " + esc(board.via) : ""}${board.uptime ? " · up " + duration(board.uptime) : ""}`;
  else if (usb) meta = "on USB, not in the network";
  else meta = board.ip ? `not in the network for ${duration(board.age)} (was ${esc(board.ip)})` : "not seen: not in the network, not on USB";
  const ram = board.budgets?.ram_alone ? ` · ${size(board.ram_total)} RAM, ${size(board.budgets.ram_alone)} for a node` : "";
  const badges = [
    usb ? '<span class="badge usb">USB</span>' : "",
    board.monitor ? '<span class="badge">display</span>' : "",
    board.unknown ? '<span class="badge">not in a lab file</span>' : "",
    board.ambiguous ? `<span class="badge bad" title="${board.unknown ? "This announcement is of a kind that several boards of the lab files have" : "Several boards of the lab files are of this kind"}: their announcements cannot be told apart. Give each of them its &quot;mac&quot; (as its announcement shows it) in the lab file.">which one?</span>` : "",
    !board.available ? `<span class="badge">${link === "wlan" ? "WLAN" : "Ethernet"}</span>` : "",
    nodeBadge(board.name),
  ].join("");
  return `<button class="card ${board.available ? "online" : "offline"} ${link} ${ui.selected === board.name ? "selected" : ""}" data-board="${esc(board.name)}">
    <span class="top"><span class="dot ${dot}"></span><span class="name">${esc(board.name)}</span>
      <span class="model">${esc(board.title || board.board || "")}${link === "wlan" && live ? rssiBars(board.rssi) : ""}</span>
      <span class="badges">${badges}</span></span>
    <span class="meta">${meta}${ram}</span></button>`;
}

function renderNodes() {
  const lab = ui.lab;
  if (!lab) return;
  const pc = lab.pc || {};
  $("pc").innerHTML = `<button class="card online ethernet ${ui.selected === "PC" ? "selected" : ""}" data-board="PC" style="border-left-color:var(--coordinator)">
    <span class="top"><span class="dot online"></span><span class="name">this PC</span><span class="model">${esc(pc.hostname)}</span>
      <span class="badges"><span class="badge">dashboard</span></span></span>
    <span class="meta">${(pc.interfaces || []).map((i) => `${esc(i.name)} ${esc(i.ip)}/${i.prefix} (${i.link === "wlan" ? "WLAN" : "Ethernet"})`).join(" · ") || "no IPv4 address"}</span></button>`;
  const order = (a, b) => (b.online - a.online) || (b.usb - a.usb) || a.name.localeCompare(b.name);
  const boards = [...(lab.boards || [])];
  const available = boards.filter((b) => b.available).sort(order);
  const offline = boards.filter((b) => !b.available).sort((a, b) => a.name.localeCompare(b.name));
  $("ethernet").innerHTML = available.filter((b) => b.link !== "wlan").map(boardCard).join("") || '<div class="empty">none available</div>';
  $("wlan").innerHTML = available.filter((b) => b.link === "wlan").map(boardCard).join("") || '<div class="empty">none available</div>';
  $("offline").innerHTML = offline.map(boardCard).join("") || '<div class="empty">none</div>';
  const inTest = offline.filter((b) => nodeIndexOf(b.name) >= 0).length;
  $("unavailable-title").textContent = `Not available now (${offline.length})${inTest ? ` · ${inTest} of them in this test` : ""}`;
  $("unavailable").hidden = offline.length === 0;
  $("nodes-note").textContent = `${boards.filter((b) => b.online).length} in the network, ${boards.filter((b) => b.usb).length} on USB, ${offline.length} not available`;
}

// --- Right: the node panel --------------------------------------------------------------------------

function select(name) {
  ui.selected = name;
  renderNodes();
  renderDetail();
  renderTestRows();
  $("detail-section").scrollIntoView({ block: "nearest", behavior: "smooth" });
}

function allowedEnds(index, first) {
  // The valid cuts node `index` may end at: behind its first layer, leaving one cut for every node
  // after it but the last (which ends with the model).
  const cuts = ui.model?.description?.cuts || [];
  const after = ui.config.nodes.length - 1 - index;
  const usable = cuts.filter((c) => c > first);
  return usable.slice(0, Math.max(0, usable.length - after + 1));
}
function layerOptions(index) { return allowedEnds(index, ui.config.nodes[index].first); }

function layerControl(index) {
  const node = ui.config.nodes[index];
  const count = ui.model?.description?.layers?.length;
  if (!count) return '<span class="hint">no model yet</span>';
  if (node.first == null || node.last == null) return '<span class="hint">not divided</span>';
  if (ui.config.scope === "single") return `all ${count} layers <span class="hint">[0, ${count})</span>`;
  if (index === ui.config.nodes.length - 1) return `${node.first} – ${count - 1} <span class="hint">[${node.first}, ${count})</span>`;
  const options = layerOptions(index);
  const choices = options.map((cut) => `<option value="${cut}" ${cut === node.last ? "selected" : ""}>${cut - 1}</option>`).join("");
  return `${node.first} – <select data-last="${index}" title="last layer of this node (the next node starts behind it)">${choices}</select>`;
}

function meter(need, max, color, label) {
  if (need == null) return '<span class="hint">–</span>';
  const over = need > max;
  const fill = Math.min(100, percent(need, max));
  return `<div class="meter" title="${esc(label)}: ${bytes(need)} of ${bytes(max)}"><div class="track"><div class="fill ${over ? "over" : ""}" style="width:${fill}%;--c:${color}"></div></div>
    <small class="${over ? "over" : ""}">${over ? "over by " + size(need - max) : size(need) + " of " + size(max)}</small></div>`;
}

function renderDetail() {
  const name = ui.selected;
  const box = $("detail");
  $("detail-close").hidden = !name;
  if (!name) {
    $("detail-note").textContent = "click a board on the left";
    box.innerHTML = '<div class="empty">The memory of a board (total, available, for inference, for training) shows here when you click it in the list on the left.</div>';
    return;
  }
  if (name === "PC") return renderPcDetail(box);
  const board = boardByName(name);
  if (!board) { box.innerHTML = '<div class="empty">This board is no longer in the lab files.</div>'; return; }
  const index = nodeIndexOf(name);
  const row = index >= 0 ? checkRow(index) : null;
  const count = ui.config.scope === "network" ? Math.max(ui.config.nodes.length, 1) : 1;
  const peers = index >= 0 && ui.config.scope === "network" ? ui.config.nodes.length - 1 : 0;
  const budgets = board.budgets || {};
  const alone = budgets.ram_alone || 0;
  const peerRam = (budgets.peer_ram || 0) * peers;
  const budget = row ? row.budget.ram : Math.max(0, alone - peerRam);
  const where = board.online ? `in the network at ${esc(board.ip)}` : board.usb ? "on USB, not in the network" : "not available now";
  $("detail-note").textContent = index >= 0 ? `node ${index} of the test` : "not in the test";
  if (!board.known) {
    box.innerHTML = `<div class="detail-head"><span class="title">${esc(board.name)}</span><span class="sub">${esc(board.board || "")} · ${where}</span></div>
      <div class="empty">No memory budget is known for this board: it is in no lab file, or cluster_test.py has no budget for its kind. It cannot be part of a test.</div>`;
    return;
  }
  const inf = row?.inference, tr = row?.training, flash = row?.flash;
  const nodeNeed = row ? Math.max(inf.ram, tr ? tr.ram : 0) : 0;
  const firmware = Math.max(0, board.ram_total - alone);
  const used = firmware + peerRam + nodeNeed;
  const segments = [
    { v: firmware, c: "var(--firmware)", t: "firmware, network, stacks, margin" },
    { v: peerRam, c: "var(--peers)", t: `buffers for ${peers} other node${peers === 1 ? "" : "s"}` },
    { v: inf ? Math.min(inf.ram, nodeNeed) : 0, c: "var(--infer)", t: "inference" },
    { v: tr ? Math.max(0, tr.ram - inf.ram) : 0, c: "var(--retrain)", t: "more for retraining" },
  ];
  const total = Math.max(board.ram_total, used);
  const bar = `<div class="ram-bar" title="total RAM ${bytes(board.ram_total)}">${segments.map((s) => s.v > 0 ? `<span style="width:${(100 * s.v) / total}%;background:${s.c}" title="${esc(s.t)}: ${bytes(s.v)}"></span>` : "").join("")}</div>
    <div class="ram-legend">${segments.filter((s) => s.v > 0).map((s) => `<span style="--c:${s.c}">${esc(s.t)} ${size(s.v)}</span>`).join("")}<span style="--c:var(--bg)">free ${size(Math.max(0, board.ram_total - used))}</span></div>`;
  const ramRegions = (board.regions || []).filter((r) => r.kind === "ram").map((r) => `${esc(r.name)} ${size(r.bytes)}`).join(" + ");
  const parts = (need) => need ? `<small>firmware arena ${bytes(need.firmware_arena)} + trainable image ${bytes(need.weights)} + tables ${bytes(need.tables)}</small>` : "";
  const freeCell = (free) => `<td class="free ${free < 0 ? "bad" : ""}">${free < 0 ? "− " + bytes(-free) : bytes(free)}</td>`;
  const rows = [
    `<tr><td>Total memory (RAM)<small>${ramRegions}</small></td><td>${bytes(board.ram_total)}</td><td>${bytes(used)}<small>firmware ${size(firmware)}${peerRam ? ` + other nodes ${size(peerRam)}` : ""}${nodeNeed ? ` + this node ${size(nodeNeed)}` : ""}</small></td>${freeCell(board.ram_total - used)}</tr>`,
    `<tr><td>Available for a node<small>budget of cluster_test.py${budgets.from_lab_file?.length ? " (from the lab file)" : ""}${peers ? `, minus ${bytes(budgets.peer_ram)} per other node` : ""}</small></td><td>${bytes(alone)}</td><td>${peers ? bytes(peerRam) + `<small>${peers} other node${peers === 1 ? "" : "s"}</small>` : "–"}</td><td>${bytes(budget)}</td></tr>`,
    `<tr class="${inf && !inf.fits ? "bad" : ""}"><td>For inference${parts(inf)}</td><td>${bytes(budget)}</td><td>${inf ? bytes(inf.ram) : "–"}</td>${inf ? freeCell(inf.free) : `<td>${bytes(budget)}</td>`}</tr>`,
    `<tr class="${tr && !tr.fits ? "bad" : ""}"><td>For training${tr ? parts(tr) : `<small>${row ? "the test does not retrain" : ""}</small>`}</td><td>${bytes(budget)}</td><td>${tr ? bytes(tr.ram) : "–"}</td>${tr ? freeCell(tr.free) : `<td>${bytes(budget)}</td>`}</tr>`,
    `<tr class="${flash && !flash.fits ? "bad" : ""}"><td>Flash for the model<small>${flash ? `model image ${bytes(flash.model)} + trainable image ${bytes(flash.trainable)}` : `${size(board.flash_total)} flash in total`}</small></td><td>${bytes(budgets.case)}</td><td>${flash ? bytes(flash.bytes) : "–"}</td>${flash ? freeCell(flash.free) : `<td>${bytes(budgets.case)}</td>`}</tr>`,
  ].join("");
  const action = index >= 0
    ? `<span class="hint">node ${index}${index === 0 && ui.config.scope === "network" ? " (coordinator)" : ""}, layers ${layerControl(index)}</span><button data-remove="${index}">Remove from the test</button>`
    : `<button class="primary" data-add="${esc(name)}">Add to the test</button>`;
  box.innerHTML = `<div class="detail-head"><span class="title">${esc(board.name)} · ${esc(board.title)}</span>
      <span class="sub">${esc(board.chip)} · ${esc(board.core)} · ${board.link === "wlan" ? "WLAN" : "Ethernet"} · ${where}</span></div>
    <div class="detail-actions">${action}</div>
    ${bar}
    <table class="resources"><thead><tr><th></th><th>Maximum</th><th>Taken</th><th>Available</th></tr></thead><tbody>${rows}</tbody></table>
    ${row ? breakdown(row) : ""}
    <div class="sources">${board.note ? `<div>${esc(board.note)}</div>` : ""}
      <div>Memory regions: ${(board.regions || []).map((r) => `${esc(r.name)} ${size(r.bytes)} (${esc(r.kind)}) ${source(r.source)}`).join("; ")}</div>
      <div>Budgets: RAM ${source(ui.lab.sources.ram_budget)}, other nodes ${source(ui.lab.sources.peer_ram)}, flash ${source(ui.lab.sources.case_budget)}; the rule ${source(ui.lab.sources.ram_rule)}</div>
      ${speedLine(board.board)}</div>`;
}

function speedLine(kind) {
  const speed = ui.lab?.speeds?.[kind], link = ui.lab?.links?.[kind];
  const speedText = speed
    ? `Speed: ${speed.ns_per_work.toFixed(1)} ns per unit of work (a multiply-accumulate, or an element of a layer without weights), from ${esc(speed.case)} alone: ${speed.inference_ms} ms inference per sample (${speed.line ? source({ path: speed.source, line: speed.line }) : `<code>${esc(speed.source)}</code>`})`
    : "Speed: no run of a whole model on this kind of board alone yet (a single-controller run of a case measures it)";
  const linkText = link ? `Network: UDP echo ${link.round_trip_ms} ms per round trip, TCP ${link.rate_kib_s.toLocaleString("en")} KiB/s ${source(link.source)}` : "Network: no measurement";
  return `<div>${speedText}</div><div>${linkText}</div>`;
}

function breakdown(row) {
  const lines = (need, title) => {
    if (!need) return "";
    const p = need.plan;
    const items = [["activations (two buffers)", p.activations], ["held activations", p.held_activations], ["saved activations", p.saved], ["gradients", p.gradients],
      ["held gradients", p.held_gradients], ["optimizer state", p.optimizer_state], ["temporaries", p.temporaries], ["recurrent state", p.recurrent_state], ["BPTT cache", p.bptt_cache]]
      .filter(([, v]) => v);
    return `<tr><td colspan="2"><b>${title}</b></td></tr>
      ${items.map(([label, v]) => `<tr><td>&nbsp;&nbsp;${label}</td><td class="n">${bytes(v)}</td></tr>`).join("")}
      <tr><td>planned peak (MemoryPlanner::estimate)</td><td class="n">${bytes(p.peak)}</td></tr>
      <tr><td>+ sample buffers (node 0), reserve, protocol buffers</td><td class="n">${bytes(row.sample_buffers + row.reserve + row.protocol_buffers)}</td></tr>
      <tr><td>= arena</td><td class="n">${bytes(need.arena)}</td></tr>
      <tr><td>firmware arena (+15 % and 2 KiB, whole KiB)</td><td class="n">${bytes(need.firmware_arena)}</td></tr>
      <tr><td>+ trainable image in SRAM</td><td class="n">${bytes(need.weights)}</td></tr>
      <tr><td>+ heap of the runtime's tables</td><td class="n">${bytes(need.tables)}</td></tr>
      <tr><td>= RAM of the node</td><td class="n">${bytes(need.ram)}</td></tr>`;
  };
  return `<details class="breakdown"><summary>How the RAM of this node is made up</summary><table>
    ${lines(row.inference, "Inference")}${lines(row.training, "With retraining")}
    <tr><td colspan="2">Protocol buffers: ${bytes(row.protocol_buffers)} on this PC, ${bytes(row.protocol_buffers_board)} on a 32-bit board (alignment 8 instead of 16). Sample buffers ${bytes(row.sample_buffers)}, reserve ${bytes(row.reserve)}.</td></tr>
    </table></details>`;
}

function renderPcDetail(box) {
  const pc = ui.lab?.pc || {};
  const memory = pc.memory || {};
  $("detail-note").textContent = "runs this dashboard";
  box.innerHTML = `<div class="detail-head"><span class="title">this PC · ${esc(pc.hostname)}</span><span class="sub">${(pc.interfaces || []).map((i) => `${esc(i.name)} ${esc(i.ip)}`).join(" · ")}</span></div>
    <table class="resources"><thead><tr><th></th><th>Maximum</th><th>Taken</th><th>Available</th></tr></thead><tbody>
      <tr><td>Total memory<small>${esc(memory.source || "")}: MemTotal, MemAvailable</small></td><td>${size(memory.total)}</td><td>${size(memory.total - memory.available)}</td><td>${size(memory.available)}</td></tr>
    </tbody></table>
    <div class="sources">The PC runs the dashboard and, later, the test runner. In this version it is not a node of a test: cluster_test.py runs every node on a board.</div>`;
}

// --- Right: the test --------------------------------------------------------------------------------

function renderTest() {
  const config = ui.config;
  if (document.activeElement !== $("name")) $("name").value = config.name;
  if (document.activeElement !== $("notes")) $("notes").value = config.notes;
  for (const button of $("scope").querySelectorAll("button")) button.setAttribute("aria-checked", String(button.dataset.scope === config.scope));
  $("mode").value = config.training.mode;
  $("prefix-field").hidden = config.training.mode !== "frozen_prefix";
  if (document.activeElement !== $("prefix")) $("prefix").value = config.training.frozen_prefix || 0;
  $("prefix").max = Math.max(0, (ui.model?.description?.layers?.length || 1) - 1);
  $("optimizer").value = config.training.optimizer;
  $("optimizer").disabled = config.training.mode === "inference";
  const recurrent = (ui.model?.description?.layers || []).some((l) => l.recurrent);
  $("bptt-field").hidden = !recurrent;
  if (document.activeElement !== $("bptt")) $("bptt").value = config.training.bptt_window || 0;
  $("test-title").textContent = (config.name || "new test") + (ui.savedFile ? ` · ${ui.savedFile}` : "");
  $("dirty").hidden = !dirty();
  const multi = config.scope === "network";
  $("divide-even").disabled = !multi || !ui.model || config.nodes.length < 2;
  $("divide-fit").disabled = !multi || !ui.model || config.nodes.length < 2;
  renderAddBoard();
  renderTestRows();
  const labFile = config.nodes.length ? ui.check?.lab_file || config.lab : "";
  $("test-note").textContent = `${config.scope === "single" ? "one controller" : `${config.nodes.length} node${config.nodes.length === 1 ? "" : "s"} in the network`}, ${MODE_TITLES[config.training.mode]}${labFile ? " · " + labFile : ""}`;
}

function renderAddBoard() {
  const boards = (ui.lab?.boards || []).filter((b) => nodeIndexOf(b.name) < 0);
  const option = (b) => `<option value="${esc(b.name)}" ${b.known ? "" : "disabled"}>${esc(b.name)} · ${esc(b.title || b.board || "")}${b.known ? "" : " (no budget)"}</option>`;
  const available = boards.filter((b) => b.available), offline = boards.filter((b) => !b.available);
  const full = ui.config.scope === "single" && ui.config.nodes.length >= 1;
  $("add-board").innerHTML = `<option value="">${full ? "one controller: remove the board first" : "choose…"}</option>`
    + (available.length ? `<optgroup label="available">${available.map(option).join("")}</optgroup>` : "")
    + (offline.length ? `<optgroup label="not available now">${offline.map(option).join("")}</optgroup>` : "");
  $("add-board").disabled = full;
}

// --- Time per sample (timing.py: compute from measured speeds, transfer from measured links) ---------

function ms(value) { return value == null ? "–" : value >= 100 ? value.toFixed(0) + " ms" : value.toFixed(value >= 10 ? 1 : 2) + " ms"; }

function timeCell(index) {
  const times = ui.check?.times;
  if (!times) return '<span class="hint">–</span>';
  const node = times.nodes[index];
  const link = index > 0 ? times.links[index - 1] : null;
  const key = trains() ? "training_ms" : "inference_ms";
  if (node?.[key] == null) return `<span class="hint" title="no run of a whole model alone on a ${esc(node?.kind || "")}: a test of a case on it alone calibrates it">no measured speed</span>`;
  return `${ms(node[key])}<small>${link ? `+ ${ms(link[key])} from node ${index - 1}` : "computing"}</small>`;
}

function renderTimeline() {
  const box = $("timeline");
  const times = ui.check?.times;
  if (!times || !ui.check.nodes?.length) { box.hidden = true; return; }
  box.hidden = false;
  if (!times.complete) {
    box.innerHTML = `<b>Time per sample</b>: not known: no measured speed for ${esc(times.missing.join(", "))}. A test of a case on such a board alone (Run on the boards) measures it.`;
    return;
  }
  const key = trains() ? "training_ms" : "inference_ms";
  const total = times[key];
  const parts = [];
  times.nodes.forEach((node, index) => {
    if (index > 0) parts.push({ v: times.links[index - 1][key], link: true, t: `frames node ${index - 1} ↔ ${index}` });
    parts.push({ v: node[key], c: nodeColor(index), t: `node ${index} (${node.kind})` });
  });
  const compute = times[trains() ? "compute_training_ms" : "compute_inference_ms"];
  box.innerHTML = `<b>Time per sample (model)</b>: ${trains() ? "training" : "inference"} ${ms(total)}: computing ${ms(compute)}, frames between the nodes ${ms(total - compute)}${trains() ? ` · inference ${ms(times.inference_ms)}` : ""}
    <div class="bars">${parts.map((p) => `<span class="${p.link ? "link" : ""}" style="width:${(100 * p.v) / total}%;${p.link ? "" : `background:${p.c}`}" title="${esc(p.t)}: ${ms(p.v)}"></span>`).join("")}</div>
    <small>Edgeist runs one sample after the other through the chain: the times add up. If samples were pipelined, the slowest node with its incoming frames (${ms(times.bottleneck_ms)}) would set the pace. Speeds per kind of board from measured runs of a whole model on one board, transfers from the measured round trips and TCP rates of the boards (timing.py).</small>`;
}

function renderTestRows() {
  const config = ui.config;
  if (!config.nodes.length) {
    $("node-rows").innerHTML = `<tr><td colspan="8" class="empty">No board yet: click a board on the left and add it${config.scope === "network" ? ", node 0 first (the coordinator)" : ""}.</td></tr>`;
    return;
  }
  const trained = trainedLayers();
  $("node-rows").innerHTML = config.nodes.map((node, index) => {
    const board = boardByName(node.board) || { name: node.board, title: "not in the lab files" };
    const row = checkRow(index);
    const budget = row?.budget?.ram;
    const nodeTrains = node.first != null && [...trained].some((l) => l >= node.first && l < node.last);
    const role = config.scope === "single" ? "alone" : index === 0 ? "coordinator" : "worker";
    return `<tr class="${ui.selected === node.board ? "selected" : ""}">
      <td><span class="nodeidx"><span class="swatch" style="background:${nodeColor(index)}"></span>${index} <span class="role">${role}</span></span></td>
      <td class="board-cell" data-board="${esc(node.board)}">${esc(node.board)}<small>${esc(board.title || "")}${board.available === false ? " · not available now" : ""}</small></td>
      <td class="layers-cell">${layerControl(index)}</td>
      <td>${row ? meter(row.inference.ram, budget, "var(--infer)", "RAM for inference") : '<span class="hint">–</span>'}</td>
      <td>${row && row.training ? meter(row.training.ram, budget, "var(--retrain)", "RAM with retraining") : `<span class="hint">${trains() && row ? "" : "–"}</span>`}${row && trains() && !nodeTrains ? '<small class="hint" title="the backward pass still runs through these layers"> (no parameters to train here)</small>' : ""}</td>
      <td>${row ? meter(row.flash.bytes, row.flash.budget, "#8fb3d9", "flash") : '<span class="hint">–</span>'}</td>
      <td class="time-cell">${timeCell(index)}</td>
      <td class="row-actions">${config.scope === "network" ? `<button data-up="${index}" ${index === 0 ? "disabled" : ""} title="earlier in the chain">↑</button><button data-down="${index}" ${index === config.nodes.length - 1 ? "disabled" : ""} title="later in the chain">↓</button>` : ""}<button data-remove="${index}" title="remove from the test">✕</button></td></tr>`;
  }).join("");
}

// --- Right: the model -------------------------------------------------------------------------------

function renderModel() {
  const meta = ui.model;
  const stored = ui.storedModels;
  $("stored-models").innerHTML = `<option value="">${stored.length ? "choose…" : "none yet"}</option>` + stored.map((m) =>
    `<option value="${esc(m.id)}" ${ui.config.model?.id === m.id ? "selected" : ""}>${esc(m.name)} · ${m.layers} layers · ${size(m.model_bytes + m.trainable_bytes)}</option>`).join("");
  $("repo-models").innerHTML = `<option value="">${ui.repoModels.length ? "choose…" : "none found"}</option>` + ui.repoModels.map((m) =>
    `<option value="${esc(m.path)}">${esc(m.path)} · ${size(m.bytes)}</option>`).join("");
  if (!meta) {
    $("model-note").textContent = ui.config.model ? `${ui.config.model.name}: not in the store of this dashboard, give it to the page again` : "none yet";
    $("strip").innerHTML = '<div class="empty">No model yet: give one to the page (above), or choose one that it already has.</div>';
    $("strip").style.gridTemplateColumns = "";
    return;
  }
  const d = meta.description;
  const layers = d.layers;
  const trainable = layers.reduce((s, l) => s + l.weights_trainable + l.bias_trainable, 0);
  const frozen = layers.reduce((s, l) => s + l.weights_frozen + l.bias_frozen, 0);
  $("model-note").textContent = `${meta.name} · ${layers.length} layers, input ${shapeText(d.input)}, output ${shapeText(d.output)} · ${(trainable + frozen).toLocaleString("en")} parameters (${trainable.toLocaleString("en")} in the trainable image) · model image ${size(d.model_bytes)}, trainable image ${size(d.trainable_bytes)} · layout ${d.layout}`
    + (meta.case ? ` · runnable: case ${meta.case} (${meta.recipe.mode}, ${meta.recipe.optimizer})` : " · no data set and recipe: checked, not runnable");
  const cuts = new Set(d.cuts);
  const trained = trainedLayers();
  let html = "";
  ui.config.nodes.forEach((node, index) => {
    if (node.first == null || node.last == null || node.last <= node.first) return;
    const errors = nodeFindings(index).some((f) => f.level === "error");
    const nodeTrains = [...trained].some((l) => l >= node.first && l < node.last);
    html += `<div class="span ${errors ? "over" : ""}" data-board="${esc(node.board)}" style="grid-row:1;grid-column:${node.first + 1}/${node.last + 1};background:${nodeColor(index)}" title="node ${index}: ${esc(node.board)}, layers [${node.first}, ${node.last})">
      <span>${index} · ${esc(node.board)}</span><small>${nodeTrains ? "retrains" : "infers"}</small></div>`;
  });
  for (const layer of layers) {
    const params = layer.weights_trainable + layer.bias_trainable + layer.weights_frozen + layer.bias_frozen;
    const isTrained = trained.has(layer.index);
    html += `<div class="layer ${isTrained ? "trained" : ""} ${cuts.has(layer.index + 1) ? "cut" : ""}" style="grid-row:2;grid-column:${layer.index + 1}" title="layer ${layer.index}: ${esc(layer.kind)}, ${shapeText(layer.input)} → ${shapeText(layer.output)}">
      <span class="lname">${esc(layer.kind)}</span><span class="lkind">#${layer.index} · ${shapeText(layer.output)}</span>
      <span class="lparams">${params ? params.toLocaleString("en") + (isTrained ? " trained" : " frozen") : "no parameters"}</span></div>`;
  }
  $("strip").style.gridTemplateColumns = `repeat(${layers.length}, minmax(62px, 1fr))`;
  $("strip").innerHTML = html;
}

// --- Right: the checks ------------------------------------------------------------------------------

function renderChecks() {
  const check = ui.check;
  const list = $("findings");
  const pill = $("verdict");
  if (ui.checkError) {
    list.innerHTML = `<li class="error">${esc(ui.checkError)}</li>`;
    pill.textContent = "not checked"; pill.className = "pill bad";
    return;
  }
  if (!check) { list.innerHTML = '<li class="empty">Nothing to check yet.</li>'; pill.textContent = "no model"; pill.className = "pill"; return; }
  const items = check.findings.map((item) => `<li class="${item.level}" ${item.board ? `data-board="${esc(item.board)}"` : ""}>${esc(item.message)}</li>`);
  if (check.ok && check.nodes.length) {
    const worst = Math.max(...check.nodes.map((row) => Math.max(row.inference.ram, row.training ? row.training.ram : 0) / row.budget.ram));
    items.unshift(`<li class="ok">Every node fits its board, for inference${trains() ? " and with retraining" : ""} and in flash: the fullest uses ${Math.round(100 * worst)} % of its RAM budget.</li>`);
  }
  list.innerHTML = items.join("") || '<li class="empty">Nothing to check yet.</li>';
  $("checks-note").textContent = `${check.errors} error${check.errors === 1 ? "" : "s"}, ${check.warnings} warning${check.warnings === 1 ? "" : "s"}`;
  const noModel = !ui.config.model;
  pill.textContent = noModel ? "no model" : check.errors ? `${check.errors} error${check.errors === 1 ? "" : "s"}` : check.warnings ? `fits · ${check.warnings} warning${check.warnings === 1 ? "" : "s"}` : "fits";
  pill.className = "pill " + (noModel ? "" : check.errors ? "bad" : check.warnings ? "warn" : "ok");
  const rule = ui.lab?.rule || {};
  renderTimeline();
  $("rule").innerHTML = `RAM of a node = <b>firmware arena</b> (arena + 15 % + 2 KiB, in whole KiB) + <b>trainable image</b> in SRAM + <b>tables</b> (${rule.heap_fixed?.toLocaleString("en")} B + ${rule.heap_per_layer} B per layer of the model); arena = the runtime's planned peak + sample buffers (node 0) + 256 B + protocol buffers (edgeist-plan-model). It must fit the board's budget of cluster_test.py minus the buffers for the other nodes. ${check.partition_images ? "Every node holds the partition image of its layers." : ui.config.scope === "network" && ui.model ? "Every node holds the complete images (layout-2 model)." : ""}`;
}

function renderAll() {
  renderNodes(); renderDetail(); renderTest(); renderModel(); renderChecks();
}

// --- Checking ---------------------------------------------------------------------------------------

let checkTimer = null;
function changed() {
  renderTest();
  renderModel();
  renderNodes();
  clearTimeout(checkTimer);
  checkTimer = setTimeout(runCheck, 120);
}

async function runCheck() {
  const seq = ++ui.checkSeq;
  try {
    const result = await api("POST", "/api/check", { config: ui.config });
    if (seq !== ui.checkSeq) return;
    ui.check = result;
    ui.checkError = result.model_error || null;
    if (result.lab_file) ui.config.lab = result.lab_file;
  } catch (error) {
    if (seq !== ui.checkSeq) return;
    ui.check = null;
    ui.checkError = `The check failed: ${error.message}`;
  }
  renderNodes(); renderDetail(); renderTest(); renderModel(); renderChecks();
  refreshReadiness();
}

// --- Editing the test -------------------------------------------------------------------------------

async function redivide(how = "even") {
  if (!ui.model || !ui.config.nodes.length) return;
  const count = ui.model.description.layers.length;
  if (ui.config.scope === "single" || ui.config.nodes.length === 1) {
    ui.config.nodes = ui.config.nodes.map((node) => ({ ...node, first: 0, last: count }));
    return;
  }
  try {
    const result = await api("POST", "/api/divide", { config: ui.config, how });
    if (result.error) {
      $("divide-note").textContent = result.error;
      $("divide-note").className = "hint bad";
      // Ranges of another model or of another set of boards would only mislead: clear them (the checks say why).
      if (how === "even") ui.config.nodes = ui.config.nodes.map((node) => ({ ...node, first: null, last: null }));
      return false;
    }
    ui.config.nodes = result.nodes;
    $("divide-note").textContent = how === "fit" ? "divided as cluster_test.py would (the fullest board least full)"
      : how === "time" ? `divided for the least time per sample that fits: ${result.estimate_ms?.toFixed(1)} ms (time model)` : "divided evenly on valid cuts";
    $("divide-note").className = "hint";
    return true;
  } catch (error) {
    $("divide-note").textContent = error.message; $("divide-note").className = "hint bad";
    return false;
  }
}

async function addBoard(name) {
  const board = boardByName(name);
  if (!board || !board.known || nodeIndexOf(name) >= 0) return;
  if (ui.config.scope === "single" && ui.config.nodes.length >= 1) {
    toast("A test on one controller has one board: remove it first, or switch to “the network”.", "bad");
    return;
  }
  ui.config.nodes.push({ board: name, kind: board.board, first: null, last: null });
  await redivide("even");
  changed();
}

async function removeNode(index) {
  ui.config.nodes.splice(index, 1);
  await redivide("even");
  changed();
}

function moveNode(index, delta) {
  const other = index + delta;
  const nodes = ui.config.nodes;
  if (other < 0 || other >= nodes.length) return;
  // The layers stay where they are; the boards change places.
  const a = nodes[index], b = nodes[other];
  nodes[index] = { ...a, board: b.board, kind: b.kind };
  nodes[other] = { ...b, board: a.board, kind: a.kind };
  changed();
}

function setLast(index, last) {
  const nodes = ui.config.nodes;
  nodes[index].last = last;
  // The next nodes keep their ends where they still can; the ranges stay on valid cuts.
  const count = ui.model.description.layers.length;
  for (let k = index + 1; k < nodes.length; k++) {
    nodes[k].first = nodes[k - 1].last;
    if (k === nodes.length - 1) { nodes[k].last = count; break; }
    const allowed = allowedEnds(k, nodes[k].first);
    if (!allowed.includes(nodes[k].last)) nodes[k].last = allowed.length ? allowed[0] : count;
  }
  changed();
}

async function setModel(meta) {
  ui.model = meta;
  ui.config.model = meta ? { id: meta.id, name: meta.name, model_bytes: meta.model_bytes, trainable_bytes: meta.trainable_bytes, layers: meta.description.layers.length } : null;
  if (meta?.recipe) {
    // A model with a train_compare case runs as its recipe says: the test takes its training.
    Object.assign(ui.config.training, { mode: meta.recipe.mode, optimizer: meta.recipe.optimizer, bptt_window: meta.recipe.bptt_window, frozen_prefix: 0 });
  }
  if (meta && ui.config.training.frozen_prefix >= meta.description.layers.length) ui.config.training.frozen_prefix = 0;
  await redivide("even");
  await loadModelLists();
  changed();
}

async function loadModelLists() {
  try { ui.storedModels = await api("GET", "/api/models"); } catch (error) { ui.storedModels = []; }
}

async function loadRepoModels() {
  try { ui.repoModels = await api("GET", "/api/repo-models"); } catch (error) { ui.repoModels = []; }
}

function readBase64(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result).split(",", 2)[1] || "");
    reader.onerror = () => reject(reader.error);
    reader.readAsDataURL(file);
  });
}

async function upload(modelFile, trainableFile) {
  if (!modelFile || !trainableFile) { toast("Choose both files: the model image and its trainable image.", "bad"); return; }
  const name = $("model-name").value.trim() || modelFile.name.replace(/\.(hex|bin|nmcf)$/i, "");
  $("upload").disabled = true;
  try {
    const [model, trainable] = await Promise.all([readBase64(modelFile), readBase64(trainableFile)]);
    const meta = await api("POST", "/api/models", { name, model, trainable });
    await setModel(meta);
    toast(`Model ${meta.name}: ${meta.description.layers.length} layers, ${meta.description.cuts.length} valid cuts.`, "ok");
    $("file-model").value = ""; $("file-trainable").value = ""; $("model-name").value = "";
  } catch (error) {
    toast(`The model was not taken: ${error.message}`, "bad");
  } finally {
    $("upload").disabled = false;
  }
}

// --- Saving and loading -----------------------------------------------------------------------------

async function loadConfig(config, file) {
  ui.config = Object.assign(newConfig(), config);
  ui.config.training = Object.assign(newConfig().training, config.training || {});
  ui.config.nodes = (config.nodes || []).map((node) => ({ ...node }));
  delete ui.config.saved;
  ui.model = null;
  if (ui.config.model?.id) {
    try { ui.model = await api("GET", `/api/models/${encodeURIComponent(ui.config.model.id)}`); } catch (error) {
      toast(`The model ${ui.config.model.name || ui.config.model.id} is not in the store of this dashboard: give it to the page again (same files, same id).`, "bad");
    }
  }
  ui.savedFile = file;
  ui.savedSnapshot = file ? snapshot(ui.config) : null;
  ui.check = null;
  ui.selected = null;
  await loadModelLists();
  renderAll();
  runCheck();
}

async function save(asNew) {
  if (!ui.config.name.trim() || asNew) {
    const suggestion = ui.config.name || (ui.model ? `${ui.model.name} on ${ui.config.nodes.map((n) => n.board).join(", ") || "…"}` : "test");
    const name = await ask({ title: asNew ? "Save the test as" : "Save the test", text: `Name of the test; it is saved in ${ui.lab?.data || "the data folder"}/tests.`,
                             value: suggestion, ok: "Save" });
    if (!name) return;
    ui.config.name = name;
    if (asNew) ui.savedFile = null;
  }
  try {
    let result;
    if (ui.savedFile && !asNew) {
      result = await api("PUT", `/api/tests/${encodeURIComponent(ui.savedFile)}`, ui.config);
    } else {
      try {
        result = await api("POST", "/api/tests", { test: ui.config, overwrite: false });
      } catch (error) {
        if (error.status !== 400 || !/exists already/.test(error.message)) throw error;
        if (!(await ask({ title: "Replace the saved test?", text: `${error.message}.`, ok: "Replace", danger: true }))) return;
        result = await api("POST", "/api/tests", { test: ui.config, overwrite: true });
      }
    }
    ui.savedFile = result.file;
    ui.savedSnapshot = snapshot(ui.config);
    refreshReadiness();
    const errors = ui.check?.errors || 0;
    toast(`Saved as ${result.file} in ${ui.lab?.data || "the data folder"}/tests${errors ? ` (with ${errors} error${errors === 1 ? "" : "s"} still open)` : ""}.`, errors ? "" : "ok");
    renderTest();
  } catch (error) {
    toast(`Not saved: ${error.message}`, "bad");
  }
}

async function openDialog() {
  let tests = [];
  try { tests = await api("GET", "/api/tests"); } catch (error) { toast(error.message, "bad"); return; }
  $("open-folder").textContent = `${ui.lab?.data || ""}/tests`;
  $("test-list").innerHTML = tests.length ? tests.map((t) => `<button class="test-item" data-file="${esc(t.file)}">
      <span class="t">${esc(t.name)}</span><span class="d">${esc((t.saved || "").replace("T", " ").slice(0, 16))}</span>
      <span class="m">${t.error ? esc(t.error) : `${t.scope === "single" ? "one controller" : "network"}: ${esc((t.nodes || []).join(", ") || "no board")} · ${esc(t.model || "no model")} · ${esc(MODE_TITLES[t.mode] || t.mode || "")} · ${esc(t.file)}`}</span></button>`).join("")
    : '<div class="empty">No saved test yet.</div>';
  $("open-dialog").showModal();
}

function download() {
  const blob = new Blob([JSON.stringify(ui.config, null, 2) + "\n"], { type: "application/json" });
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = (ui.savedFile || `${(ui.config.name || "test").replace(/[^A-Za-z0-9_.-]+/g, "-").toLowerCase()}.json`);
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}

async function menuAction(action) {
  $("menu-list").hidden = true;
  $("menu-button").setAttribute("aria-expanded", "false");
  const discard = async (what) => !dirty() || !!(await ask({ title: "Changes not saved", text: `The test on the page has changes that are not saved. ${what} anyway?`, ok: what, danger: true }));
  if (action === "new") {
    if (!(await discard("Start a new test"))) return;
    ui.savedFile = null;
    await loadConfig(newConfig(), null);
    ui.savedSnapshot = snapshot(ui.config);
    renderTest();
  } else if (action === "open") {
    if (!(await discard("Open another test"))) return;
    openDialog();
  } else if (action === "save") {
    save(false);
  } else if (action === "save-as") {
    save(true);
  } else if (action === "download") {
    download();
  } else if (action === "import") {
    $("import-file").click();
  } else if (action === "delete") {
    if (!ui.savedFile) { toast("This test is not saved: there is nothing to delete."); return; }
    if (!(await ask({ title: `Delete ${ui.savedFile}?`, text: `The saved test is moved to ${ui.lab?.data || ""}/trash; the page keeps it, unsaved.`, ok: "Delete", danger: true }))) return;
    try {
      const result = await api("DELETE", `/api/tests/${encodeURIComponent(ui.savedFile)}`);
      toast(`Deleted: moved to ${result.trash}.`);
      ui.savedFile = null;
      ui.savedSnapshot = null;
      renderTest();
    } catch (error) { toast(error.message, "bad"); }
  }
}

// --- Running a test ---------------------------------------------------------------------------------

const FINAL_PHASES = ["done", "built", "host done", "failed", "stopped", "lost"];
ui.run = { readiness: null, viewing: null, state: null, list: [], timer: null };

async function refreshReadiness() {
  try {
    ui.run.readiness = await api("POST", "/api/run-check", { config: ui.config, file: ui.savedFile });
  } catch (error) {
    ui.run.readiness = { build: [`The run check failed: ${error.message}`], boards: [], notes: [], lab_files: [], can_build: false, can_run: false };
  }
  renderRun();
}

function phaseClass(state) {
  if (!state) return "";
  if (!FINAL_PHASES.includes(state.phase)) return "running";
  if (state.phase === "done" || state.phase === "built" || state.phase === "host done") return state.pass === false ? "failed" : "passed";
  return "failed";
}

function resultBox(label, result, note) {
  if (!result) return `<div class="result"><div class="label">${esc(label)}</div><div class="value">–</div><small>${esc(note || "")}</small></div>`;
  const value = result.pass == null ? "–" : result.pass ? "PASS" : "FAIL";
  const loss = result.loss_per_step_abs != null ? `loss per step ±${Number(result.loss_per_step_abs).toExponential(1)}` : "";
  return `<div class="result"><div class="label">${esc(label)}</div><div class="value ${result.pass == null ? "" : result.pass ? "pass" : "fail"}">${value}</div>
    <small>${esc(result.verdict || "")}${loss ? " · " + loss : ""}</small></div>`;
}

function renderRun() {
  const ready = ui.run.readiness;
  const list = $("run-ready");
  const isDirty = dirty() || !ui.savedFile;
  const active = ui.lab?.run;
  if (ready) {
    const items = [];
    if (isDirty && ui.config.nodes.length) items.push(`<li class="warning">${ui.savedFile ? "The test has changes that are not saved: a run reads the saved file (Ctrl+S)." : "Save the test first: a run reads the saved file (Tests → Save)."}</li>`);
    for (const reason of ready.build || []) if (!/^Save the test first/.test(reason) || !isDirty) items.push(`<li class="error">${esc(reason)}</li>`);
    for (const reason of ready.boards || []) items.push(`<li class="warning">On the boards: ${esc(reason)}</li>`);
    for (const note of ready.notes || []) items.push(`<li>${esc(note)}</li>`);
    if (ready.case) items.unshift(`<li class="ok">Case <code>${esc(ready.case)}</code>: data set, recipe and PC reference; the run trains as its recipe (${esc(ready.recipe.mode)}, ${esc(ready.recipe.optimizer)}).</li>`);
    list.innerHTML = items.join("") || '<li class="empty">Nothing to run yet.</li>';
    const selected = $("run-lab").value;
    $("run-lab").innerHTML = (ready.lab_files || []).map((path) => `<option value="${esc(path)}" ${path === selected ? "selected" : ""}>${esc(path)}</option>`).join("")
      || '<option value="">no lab file holds all boards</option>';
  }
  const blocked = !ready || isDirty || !!active;
  $("run-build").disabled = blocked || !ready.can_build;
  $("run-boards").disabled = blocked || !ready.can_run;
  $("run-hint").textContent = active ? `the run ${active.id} is running` : "";
  // The run shown below: its phase, its nodes, its results.
  const state = ui.run.state;
  $("run-progress").hidden = !state;
  $("run-stop").hidden = !(state && !FINAL_PHASES.includes(state.phase));
  if (state) {
    $("run-phase").textContent = state.phase + (state.build_only ? " · build only" : "");
    $("run-phase").className = "pill " + phaseClass(state);
    $("run-message").textContent = `${(state.test || {}).name || ""}: ${state.error || state.message || ""}`;
    $("run-nodes").innerHTML = (state.nodes || []).map((node) => {
      const memory = Object.entries(node.memory || {}).filter(([, [used]]) => used).map(([name, [used, total]]) => `${esc(name)} ${size(used)} of ${size(total)} (${percent(used, total)} %)`).join("<br>");
      return `<tr><td><span class="nodeidx"><span class="swatch" style="background:${nodeColor(node.node)}"></span>${node.node}</span></td>
        <td>${esc(node.board)}<small>${esc(node.kind || "")}${node.ip ? " · " + esc(node.ip) : ""}</small></td>
        <td>[${esc(node.first)}, ${esc(node.last)})</td><td>${esc(node.status || "")}</td>
        <td>${node.arena_peak != null ? `${bytes(node.arena_peak)}<small>firmware arena ${bytes(node.arena)}</small>` : "–"}</td>
        <td>${memory || "–"}</td></tr>`;
    }).join("");
    $("run-results").innerHTML = resultBox("Device program on this PC, one device", state.host_local)
      + resultBox("On this PC as a cluster of these nodes", state.host_cluster, state.test?.scope === "single" ? "one controller: no cluster" : "")
      + resultBox("On the boards", state.boards, state.build_only ? "build only: no board touched" : "");
    const log = $("run-log");
    const atBottom = log.scrollTop + log.clientHeight >= log.scrollHeight - 4;
    log.textContent = (state.log || []).join("\n") || "no output yet";
    if (atBottom) log.scrollTop = log.scrollHeight;
    $("run-folder").innerHTML = `Folder: <code>${esc(state.folder || state.work || "")}</code>${state.lab ? ` · lab file <code>${esc(state.lab)}</code>` : ""}${state.restored?.length ? ` · default firmware back on ${esc(state.restored.join(", "))}` : ""}`;
  }
  $("run-history-title").textContent = `Earlier runs (${ui.run.list.length})`;
  $("run-list").innerHTML = ui.run.list.map((run) => `<button class="run-item" data-run="${esc(run.id)}">
      <span class="pill ${phaseClass(run)}">${esc(run.phase)}${run.pass === true ? " · PASS" : run.pass === false && ["done", "built", "host done"].includes(run.phase) ? " · FAIL" : ""}</span>
      <span>${esc(run.test || run.id)}${run.build_only ? " · build only" : ""}</span><span class="hint">${esc((run.started || "").replace("T", " ").slice(0, 16))}</span>
      <span class="m">${esc((run.boards || []).join(", "))}${run.error ? " · " + esc(run.error.slice(0, 140)) : ""}</span></button>`).join("")
    || '<div class="empty">none yet</div>';
  const pill = $("run-pill");
  pill.hidden = !active;
  if (active) { pill.textContent = `run: ${active.phase}`; pill.className = "pill run-pill running"; }
}

async function loadRuns() {
  try { ui.run.list = await api("GET", "/api/runs"); } catch (error) { ui.run.list = []; }
}

async function viewRun(id) {
  ui.run.viewing = id;
  clearTimeout(ui.run.timer);
  try {
    ui.run.state = await api("GET", `/api/runs/${encodeURIComponent(id)}`);
  } catch (error) {
    toast(error.message, "bad");
    return;
  }
  renderRun();
  if (!FINAL_PHASES.includes(ui.run.state.phase)) {
    ui.run.timer = setTimeout(() => viewRun(id), 1500);
  } else {
    await loadRuns();
    refreshLab();
    refreshReadiness();
  }
}

async function startRun(onBoards) {
  const ready = ui.run.readiness;
  if (!ready || dirty() || !ui.savedFile) return;
  const options = { file: ui.savedFile, lab: $("run-lab").value, subnet: $("run-subnet").value.trim() || null, gateway: $("run-gateway").value.trim() || null,
                    board_timeout: Number($("run-timeout").value) || 1200, keep: $("run-keep").checked, build_only: !onBoards };
  if (onBoards) {
    const boards = ui.config.nodes.map((node, index) => `${node.board} (node ${index}${index === 0 && ui.config.scope === "network" ? ", coordinator" : ""}, layers [${node.first}, ${node.last}))`).join("\n");
    const after = options.keep ? "They keep their nodes afterwards." : "Afterwards every board gets its default firmware back.";
    const text = `Flashes these boards and runs the test on them:\n${boards}\n\n${after}\n${(ready.notes || []).join("\n")}\nOther sessions use the same boards: run only when no one else does.`;
    if (!(await ask({ title: "Run on the boards?", text, ok: "Flash and run", danger: true }))) return;
    options.confirm = true;
  }
  try {
    const started = await api("POST", "/api/runs", options);
    toast(`${onBoards ? "Run" : "Build"} started: ${started.id}`, "ok");
    await refreshLab();
    viewRun(started.id);
    $("run-section").scrollIntoView({ block: "start", behavior: "smooth" });
  } catch (error) {
    toast(`Not started: ${error.message}`, "bad");
  }
}

$("run-build").addEventListener("click", () => startRun(false));
$("run-boards").addEventListener("click", () => startRun(true));
$("run-stop").addEventListener("click", async () => {
  if (!ui.run.viewing) return;
  if (!(await ask({ title: "Stop the run?", text: "Boards that already got a node get their default firmware back before the run ends.", ok: "Stop", danger: true }))) return;
  try { await api("POST", `/api/runs/${encodeURIComponent(ui.run.viewing)}/stop`); toast("Stopping: the boards get their default firmware back first."); } catch (error) { toast(error.message, "bad"); }
});
$("run-pill").addEventListener("click", () => { if (ui.lab?.run) { viewRun(ui.lab.run.id); $("run-section").scrollIntoView({ block: "start", behavior: "smooth" }); } });

// --- Events -----------------------------------------------------------------------------------------

document.addEventListener("click", (event) => {
  const target = event.target.closest("[data-board],[data-add],[data-remove],[data-up],[data-down],[data-action],[data-file],[data-run]");
  if (!target) {
    if (!event.target.closest("#menu")) { $("menu-list").hidden = true; $("menu-button").setAttribute("aria-expanded", "false"); }
    return;
  }
  if (target.dataset.action) return void menuAction(target.dataset.action);
  if (target.dataset.run) return void viewRun(target.dataset.run);
  if (target.dataset.file) {
    $("open-dialog").close();
    return void api("GET", `/api/tests/${encodeURIComponent(target.dataset.file)}`).then((config) => loadConfig(config, target.dataset.file)).catch((error) => toast(error.message, "bad"));
  }
  if (target.dataset.add) return void addBoard(target.dataset.add);
  if (target.dataset.remove != null) return void removeNode(Number(target.dataset.remove));
  if (target.dataset.up != null) return void moveNode(Number(target.dataset.up), -1);
  if (target.dataset.down != null) return void moveNode(Number(target.dataset.down), 1);
  if (target.dataset.board && !event.target.closest("select")) return void select(target.dataset.board);
});

document.addEventListener("change", (event) => {
  const target = event.target;
  if (target.dataset.last != null) setLast(Number(target.dataset.last), Number(target.value));
});

$("menu-button").addEventListener("click", (event) => {
  event.stopPropagation();
  const list = $("menu-list");
  list.hidden = !list.hidden;
  $("menu-button").setAttribute("aria-expanded", String(!list.hidden));
});
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape") { $("menu-list").hidden = true; $("menu-button").setAttribute("aria-expanded", "false"); }
  if ((event.ctrlKey || event.metaKey) && event.key === "s") { event.preventDefault(); save(false); }
});
$("detail-close").addEventListener("click", () => { ui.selected = null; renderNodes(); renderDetail(); renderTestRows(); });
$("open-cancel").addEventListener("click", () => $("open-dialog").close());

$("name").addEventListener("input", () => { ui.config.name = $("name").value; renderTest(); });
$("notes").addEventListener("input", () => { ui.config.notes = $("notes").value; $("dirty").hidden = !dirty(); });
$("scope").addEventListener("click", async (event) => {
  const scope = event.target.closest("button")?.dataset.scope;
  if (!scope || scope === ui.config.scope) return;
  if (scope === "single" && ui.config.nodes.length > 1) {
    if (!(await ask({ title: "One controller", text: `One controller runs the whole model: keep node 0 (${ui.config.nodes[0].board}) and take the other ${ui.config.nodes.length - 1} board(s) out of the test?`, ok: "Keep node 0 only" }))) return;
    ui.config.nodes = ui.config.nodes.slice(0, 1);
  }
  ui.config.scope = scope;
  await redivide("even");
  changed();
});
$("mode").addEventListener("change", () => { ui.config.training.mode = $("mode").value; changed(); });
$("optimizer").addEventListener("change", () => { ui.config.training.optimizer = $("optimizer").value; changed(); });
$("prefix").addEventListener("input", () => { ui.config.training.frozen_prefix = Math.max(0, parseInt($("prefix").value || "0", 10) || 0); changed(); });
$("bptt").addEventListener("input", () => { ui.config.training.bptt_window = Math.max(0, parseInt($("bptt").value || "0", 10) || 0); changed(); });
$("add-board").addEventListener("change", () => { const name = $("add-board").value; $("add-board").value = ""; if (name) addBoard(name); });
$("divide-even").addEventListener("click", async () => { if (await redivide("even")) changed(); });
$("divide-fit").addEventListener("click", async () => { if (await redivide($("fit-by").value)) changed(); });

$("upload").addEventListener("click", () => upload($("file-model").files[0], $("file-trainable").files[0]));
$("stored-models").addEventListener("change", async () => {
  const id = $("stored-models").value;
  if (!id) return;
  try { await setModel(await api("GET", `/api/models/${encodeURIComponent(id)}`)); } catch (error) { toast(error.message, "bad"); }
});
$("repo-models").addEventListener("change", async () => {
  const path = $("repo-models").value;
  if (!path) return;
  try {
    const meta = await api("POST", "/api/models/import", { path });
    await setModel(meta);
    toast(`Model ${meta.name}: ${meta.description.layers.length} layers.`, "ok");
  } catch (error) { toast(`The model was not taken: ${error.message}`, "bad"); }
  $("repo-models").value = "";
});
const drop = $("drop");
drop.addEventListener("dragover", (event) => { event.preventDefault(); drop.classList.add("over"); });
drop.addEventListener("dragleave", () => drop.classList.remove("over"));
drop.addEventListener("drop", (event) => {
  event.preventDefault();
  drop.classList.remove("over");
  const files = [...event.dataTransfer.files];
  const trainable = files.find((f) => /trainable/i.test(f.name));
  const model = files.find((f) => f !== trainable);
  if (files.length !== 2 || !trainable || !model) { toast("Drop two files: the model image and the trainable image (its name contains “trainable”).", "bad"); return; }
  upload(model, trainable);
});
$("import-file").addEventListener("change", async () => {
  const file = $("import-file").files[0];
  $("import-file").value = "";
  if (!file) return;
  try {
    const config = JSON.parse(await file.text());
    if (config.format !== "edgeist-control-test") throw new Error("not a test of this dashboard (format edgeist-control-test)");
    await loadConfig(config, null);
    toast(`Loaded ${file.name}: not saved in the data folder yet (Tests → Save).`);
  } catch (error) { toast(`Not loaded: ${error.message}`, "bad"); }
});
window.addEventListener("beforeunload", (event) => { if (dirty()) { event.preventDefault(); event.returnValue = ""; } });

// --- Start, and the lab every two seconds -----------------------------------------------------------

async function refreshLab() {
  try {
    ui.lab = await api("GET", "/api/state");
    $("clock").textContent = new Date(ui.lab.now * 1000).toLocaleTimeString();
    const banner = $("banner");
    banner.hidden = !ui.lab.planner?.error;
    if (ui.lab.planner?.error) banner.textContent = `edgeist-plan-model is not available, so nothing can be checked:\n${ui.lab.planner.error}`;
    renderNodes();
    if (!$("detail").contains(document.activeElement)) renderDetail();
    if (document.activeElement !== $("add-board")) renderAddBoard();
    if (ui.lab.run && ui.run.viewing !== ui.lab.run.id && !ui.run.state) viewRun(ui.lab.run.id);
    renderRun();
  } catch (error) {
    $("clock").textContent = "dashboard server not reachable";
  }
}

(async function start() {
  await refreshLab();
  await Promise.all([loadModelLists(), loadRepoModels(), loadRuns()]);
  renderAll();
  renderRun();
  runCheck();
  setInterval(refreshLab, 2000);
})();
