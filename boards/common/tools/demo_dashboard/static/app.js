// Edgeist Demos: the page of the demo dashboard (../demo_dashboard.py). No framework, no external
// resource: the page asks the server (/api/...) and draws what it answers.
"use strict";

const $ = (selector) => document.querySelector(selector);
const esc = (text) => String(text ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const numberFormat = new Intl.NumberFormat("en-US");
const fmt = (n) => (n == null ? "–" : numberFormat.format(Number(n)));
const NODE_COLORS = ["#ff9f43", "#4cc2ff", "#3fd18a", "#b48cff", "#f2c14e", "#ff6b6b", "#63a4ff", "#9aa7b5"];
const JOB_TITLES = { head: "head", alone: "runs the model", worker: "worker", source: "source", sink: "sink" };

const state = {
  server: null, // GET /api/state
  profile: null, file: null, dirty: false,
  check: null, checkError: null,
  models: [], repoModels: null, model: null,
  listing: null, showOpen: false,
  define: null, // the layer editor, while it is open: { layers, seed, preview, error }
  deploy: null, deploys: [], deployOptions: { sinks: false, keep_weights: false },
  live: null, liveOpen: false, teachStream: "",
  showMeasurements: false, showNumbers: false, // of what was taught: the list of the measurements, the channels as numbers
  open: "profile", // the section of the profile that is unfolded: one at a time (null: none)
  weights: null, weightsBusy: false,
};

async function api(path, body, method) {
  const options = { method: method || (body === undefined ? "GET" : "POST"), headers: {} };
  if (body !== undefined) {
    options.headers["Content-Type"] = "application/json";
    options.body = JSON.stringify(body);
  }
  const response = await fetch(path, options);
  const value = await response.json().catch(() => ({ error: `the server answered ${response.status}` }));
  if (!response.ok) throw new Error(value.error || `the server answered ${response.status}`);
  return value;
}

function banner(text) {
  const element = $("#banner");
  const fresh = !!text && element.textContent !== text; // a poll says the same every three seconds: scrolled to once
  element.hidden = !text;
  element.textContent = text || "";
  if (fresh) window.scrollTo({ top: 0, behavior: "smooth" });
}

// The dashboard is away (it is being restarted, or it was stopped): a poll says so, and the next poll that is
// answered takes exactly that message away again. The page goes on without being loaded anew.
const UNREACHABLE = "The dashboard does not answer";
const unreachable = (error) => banner(`${UNREACHABLE}: ${error.message.replace(/\.+$/, "")}. The page goes on as soon as it does.`);
const reachable = () => { if ($("#banner").textContent.startsWith(UNREACHABLE)) banner(""); };

// A question on the page, instead of the browser's confirm() and prompt(): a browser embedded in
// another program may answer those with "cancel" at once, without showing anything, and then the
// button that asked does nothing. Resolves to the text typed (with `value`), to true (without), or
// to null when cancelled. It answers on the form's submit (OK, or Enter in the field), on Cancel and
// on Escape itself: the dialog's own close event comes late or not at all in some embedded browsers.
function ask({ title, text = "", value = null, ok = "OK", danger = false }) {
  return new Promise((resolve) => {
    const dialog = $("#ask-dialog"), form = $("#ask-form"), input = $("#ask-input"), okButton = $("#ask-ok");
    $("#ask-title").textContent = title;
    $("#ask-text").textContent = text;
    $("#ask-text").hidden = !text;
    input.hidden = value === null;
    input.value = value ?? "";
    okButton.textContent = ok;
    okButton.className = danger ? "danger" : "primary";
    let answered = false;
    const answer = (result) => {
      if (answered) return;
      answered = true;
      form.onsubmit = null;
      $("#ask-cancel").onclick = null;
      dialog.onkeydown = null;
      if (dialog.open) dialog.close();
      resolve(result);
    };
    form.onsubmit = (event) => {
      event.preventDefault();
      answer(value === null ? true : input.value.trim() || null);
    };
    $("#ask-cancel").onclick = () => answer(null);
    dialog.onkeydown = (event) => { if (event.key === "Escape") { event.preventDefault(); answer(null); } };
    if (dialog.open) dialog.close(); // a question that was never answered
    dialog.showModal();
    (value === null ? okButton : input).focus();
    if (value !== null) input.select();
  });
}

async function attempt(work) {
  try {
    banner("");
    return await work();
  } catch (error) {
    banner(error.message);
    return undefined;
  }
}

// --- The profile ----------------------------------------------------------------------------------

const board = (name) => (state.server?.boards || []).find((entry) => entry.name === name);
const jobsOf = (name) => {
  const profile = state.profile;
  const jobs = [];
  if (!profile) return jobs;
  profile.nodes.forEach((node, index) => { if (node.board === name) jobs.push(profile.nodes.length === 1 ? "alone" : index === 0 ? "head" : "worker"); });
  if (profile.sources.some((source) => source.board === name)) jobs.push("source");
  if (profile.sinks.some((sink) => sink.board === name)) jobs.push("sink");
  return jobs;
};
const headName = () => state.profile?.nodes[0]?.board;
// Connected now: the board announces itself in the network or is on a USB port of this PC.
const connected = (name) => Boolean(board(name)?.available);
const notConnected = (name) => (connected(name) ? "" : ' <span class="badge off" title="Neither in the network nor on a USB port of this PC now">not connected</span>');
const streamChannels = () => {
  const counts = state.profile.sources.map((source) => source.channels.length);
  if (!counts.length) return 0;
  if (state.profile.fusion === "separate") return counts.every((count) => count === counts[0]) ? counts[0] : null;
  return counts.reduce((sum, count) => sum + count, 0);
};
const neededInputs = () => {
  const channels = streamChannels();
  if (channels == null) return null;
  return state.profile.input.kind === "statistics" ? 2 * channels : state.profile.input.window * channels;
};

let checkTimer = null;
function changed(markDirty = true) {
  if (markDirty) state.dirty = true;
  clearTimeout(checkTimer);
  checkTimer = setTimeout(runCheck, 60);
  if (state.define) refreshPreview(); // the sources, the input or the classes may have changed what the layers get
  render();
}

async function runCheck() {
  if (!state.profile) return;
  try {
    const result = await api("/api/check", { profile: state.profile });
    state.check = result;
    state.checkError = null;
    state.model = result.model;
    // The server names the model of a shipped profile by its id in the store.
    if (result.profile?.model?.id && state.profile.model.id !== result.profile.model.id) state.profile.model = result.profile.model;
  } catch (error) {
    state.check = null;
    state.checkError = error.message;
  }
  render();
}

function setProfile(profile, file, dirty) {
  state.profile = profile;
  state.file = file;
  state.dirty = dirty;
  state.check = null;
  state.weights = null;
  state.define = null;
  changed(false);
}

async function openProfile(file, example) {
  await attempt(async () => {
    const loaded = await api(`/api/profiles/${encodeURIComponent(file)}${example ? "?example=1" : ""}`);
    // A shipped profile is a starting point: it is saved under <data>, never written back.
    setProfile(loaded.profile, example ? null : loaded.file, false);
    state.showOpen = false;
    if (state.liveOpen) await closeLive();
  });
}

async function saveProfile(asNew) {
  if (!state.profile) return;
  let file = state.file;
  if (asNew || !file) {
    const name = await ask({ title: "Save the profile as", text: "Its name; the file in the data folder of this PC is named after it.", value: state.profile.name, ok: "Save" });
    if (!name) return;
    state.profile.name = name;
    file = null;
  }
  await attempt(async () => {
    const saved = await api("/api/profiles", { profile: state.profile, file, overwrite: true });
    state.profile = saved.profile;
    state.file = saved.file;
    state.dirty = false;
    state.listing = null;
    render();
  });
}

// --- Drawing --------------------------------------------------------------------------------------
// The page is drawn from the state as HTML, and the HTML is brought into the page by changing only what
// differs (morph()): an element that stays keeps its place, and with it the pointer over it, the focus,
// what is being typed, how far it was scrolled, and a bar that grows does so smoothly. A part whose
// HTML is the same as last time is not looked at again.

const drawnHtml = new WeakMap(); // element -> the HTML it shows

// Brings the children of `target` to those of `source` (a parsed fragment).
function morph(target, source) {
  let old = target.firstChild;
  let fresh = source.firstChild;
  while (fresh) {
    const next = fresh.nextSibling;
    if (!old) target.appendChild(fresh);
    else if (old.nodeType === fresh.nodeType && old.nodeName === fresh.nodeName) {
      bring(old, fresh);
      old = old.nextSibling;
    } else {
      const gone = old;
      old = old.nextSibling;
      target.replaceChild(fresh, gone);
    }
    fresh = next;
  }
  while (old) {
    const gone = old;
    old = old.nextSibling;
    target.removeChild(gone);
  }
}

// Brings one node to another of its kind: its text, or its attributes, what a field holds, its children.
function bring(old, fresh) {
  if (old.nodeType !== 1) {
    if (old.data !== fresh.data) old.data = fresh.data;
    return;
  }
  const have = old.attributes;
  for (let index = have.length - 1; index >= 0; index -= 1) {
    const name = have[index].name;
    // What the user unfolded stays unfolded.
    if (!fresh.hasAttribute(name) && !(name === "open" && old.nodeName === "DETAILS")) old.removeAttribute(name);
  }
  const want = fresh.attributes;
  for (let index = 0; index < want.length; index += 1) {
    if (old.getAttribute(want[index].name) !== want[index].value) old.setAttribute(want[index].name, want[index].value);
  }
  const busy = old === document.activeElement; // somebody is typing or choosing there
  switch (old.nodeName) {
    case "INPUT":
      if (old.type === "checkbox" || old.type === "radio") {
        if (old.checked !== fresh.hasAttribute("checked")) old.checked = fresh.hasAttribute("checked");
      } else if (old.type !== "file" && !busy) {
        const value = fresh.getAttribute("value") ?? "";
        if (old.value !== value) old.value = value;
      }
      return;
    case "TEXTAREA":
      if (!busy && old.value !== fresh.value) old.value = fresh.value;
      return;
    case "SELECT": {
      morph(old, fresh);
      const chosen = Math.max(0, [...old.options].findIndex((option) => option.hasAttribute("selected")));
      if (!busy && old.selectedIndex !== chosen) old.selectedIndex = chosen;
      return;
    }
    default: morph(old, fresh);
  }
}

// Shows `html` in `element`; returns whether anything had to change.
function put(element, html) {
  if (drawnHtml.get(element) === html) return false;
  if (!drawnHtml.has(element)) element.innerHTML = html;
  else {
    const template = document.createElement("template");
    template.innerHTML = html;
    morph(element, template.content);
  }
  drawnHtml.set(element, html);
  return true;
}

// A section drawn in parts ([[key, html], ...]): each part has an element of its own, so that a part
// that did not change (the pictures of what was taught, while the head sends a window) costs nothing.
function putParts(element, parts) {
  let at = element.firstElementChild;
  for (const [key, html] of parts) {
    if (!at || at.dataset.part !== key) {
      const made = document.createElement("div");
      made.dataset.part = key;
      element.insertBefore(made, at);
      at = made;
    }
    put(at, html);
    at = at.nextElementSibling;
  }
  while (at) {
    const gone = at;
    at = at.nextElementSibling;
    gone.remove();
  }
}

// The sections of a profile, in the order a profile is made in. One of them is unfolded at a time
// (state.open); the others show a line of what they hold, and are drawn when they are opened.
const SECTIONS = [
  { id: "profile", title: "Profile", body: "profile-body", draw: () => renderProfile(), summary: () => summaryProfile() },
  { id: "sources", title: "Data sources", body: "sources-body", draw: () => renderSources(), summary: () => summarySources() },
  { id: "model", title: "Model", body: "model-body", draw: () => renderModel(), summary: () => summaryModel() },
  { id: "nodes", title: "Processing nodes", body: "nodes-table", draw: () => renderNodes(), summary: () => summaryNodes() },
  { id: "sinks", title: "Data sinks", body: "sinks-body", draw: () => renderSinks(), summary: () => summarySinks() },
  { id: "checks", title: "Checks", body: "checks-body", draw: () => renderChecks(), summary: () => summaryChecks() },
  { id: "deploy", title: "Deploy", body: "deploy-body", draw: () => renderDeploy(), summary: () => summaryDeploy() },
  { id: "live", title: "Training", body: "live-body", draw: () => renderLive(), summary: () => summaryLive() },
  { id: "weights", title: "Weights", body: "weights-body", draw: () => renderWeights(), summary: () => summaryWeights() },
];

function buildSections() {
  const accordion = $("#accordion");
  accordion.innerHTML = SECTIONS.map((section, index) => `<section class="acc" data-section="${section.id}">
      <button class="acc-head" data-action="open-section" data-section="${section.id}" aria-expanded="false" aria-controls="${section.body}">
        <span class="acc-number">${index + 1}</span><span class="acc-title">${esc(section.title)}</span>
        <span class="acc-summary"></span><span class="acc-mark"></span><span class="acc-chevron" aria-hidden="true">›</span></button>
      <div class="acc-body" id="${section.body}" hidden></div></section>`).join("");
  for (const section of SECTIONS) {
    section.element = accordion.querySelector(`section[data-section="${section.id}"]`);
    section.head = section.element.querySelector(".acc-head");
    section.summaryElement = section.element.querySelector(".acc-summary");
    section.markElement = section.element.querySelector(".acc-mark");
    section.bodyElement = section.element.querySelector(".acc-body");
  }
  try {
    const remembered = localStorage.getItem("edgeist-demo-open");
    if (remembered === "" || SECTIONS.some((section) => section.id === remembered)) state.open = remembered || null;
  } catch (error) { /* a browser without storage: the first section */ }
}

function openSection(id, toggle = false) {
  state.open = toggle && state.open === id ? null : id;
  try { localStorage.setItem("edgeist-demo-open", state.open || ""); } catch (error) { /* not kept, then */ }
  render();
  const section = SECTIONS.find((entry) => entry.id === state.open);
  if (section) section.head.scrollIntoView({ block: "nearest" });
}

// One line of every section for when it is folded: { text, mark, level } (level: "", "ok", "warn", "bad").
const plainCount = (count, word, many) => `${count} ${count === 1 ? word : many || `${word}s`}`;
function summaryProfile() {
  return { text: `${state.profile.name} · ${state.file || "not saved"}`, mark: state.dirty ? "changed" : "", level: state.dirty ? "warn" : "" };
}
function summarySources() {
  const sources = state.profile.sources;
  if (!sources.length) return { text: "none yet", mark: "missing", level: "warn" };
  const several = sources.length > 1 ? ` · ${state.profile.fusion}` : "";
  return { text: sources.map((source) => `${source.board}: ${plainCount(source.channels.length, "channel")}`).join(" · ") + several, mark: "", level: "" };
}
function summaryModel() {
  const fit = modelFit();
  if (!fit.description) return { text: `${plainCount(state.profile.classes.length, "class", "classes")} · no model yet`, mark: "missing", level: "warn" };
  const text = `${fit.model.name} · ${fit.description.inputs} → ${fit.description.outputs}`;
  return fit.fits ? { text, mark: "", level: "" } : { text, mark: "has to be created again", level: "bad" };
}
function summaryNodes() {
  const nodes = state.profile.nodes;
  if (!nodes.length) return { text: "none yet", mark: "missing", level: "warn" };
  return { text: nodes.map((node) => `${node.board} [${node.first}, ${node.last})`).join(" · ") + (state.profile.training.mode === "inference" ? " · inference only" : ""), mark: "", level: "" };
}
function summarySinks() {
  return { text: ["this dashboard", ...state.profile.sinks.map((sink) => sink.board)].join(" · "), mark: "", level: "" };
}
function summaryChecks() {
  if (state.checkError) return { text: state.checkError, mark: "not checked", level: "bad" };
  const check = state.check;
  if (!check) return { text: "checking…", mark: "", level: "" };
  const first = check.findings.find((finding) => finding.level === "error") || check.findings.find((finding) => finding.level === "warning");
  if (check.errors) return { text: first?.message || "", mark: plainCount(check.errors, "error"), level: "bad" };
  if (check.warnings) return { text: first?.message || "", mark: plainCount(check.warnings, "warning"), level: "warn" };
  return { text: "the profile fits its boards", mark: "fits", level: "ok" };
}
function summaryDeploy() {
  const deploy = state.deploy;
  if (!deploy) return { text: "nothing was built from this page yet", mark: "", level: "" };
  const running = !["done", "built", "failed", "stopped", "lost"].includes(deploy.phase);
  const level = running ? "warn" : deploy.phase === "failed" || deploy.phase === "lost" ? "bad" : deploy.phase === "done" ? "ok" : "";
  return { text: `${deploy.profile || ""}: ${deploy.message || ""}`, mark: deploy.phase, level };
}
function summaryLive() {
  const live = state.live;
  const recorded = (state.liveOpen && live?.open ? live.recorded : state.check?.recorded) || null;
  const book = recorded && recorded.measurements ? ` · ${plainCount(recorded.measurements, "measurement")}, ${fmt(recorded.samples)} samples recorded` : "";
  if (!state.liveOpen || !live?.open) return { text: `not connected${book}`, mark: "", level: "" };
  const session = live.session;
  if (session.error) return { text: session.error, mark: "no answer", level: "bad" };
  const step = session.step;
  const stream = Object.values(session.streams || {})[0];
  const sees = stream ? ` · recognises ${live.classes[stream.class] ?? stream.class} ${Math.round(stream.p * 100)} %` : "";
  if (step) return { text: `${step.kind === "teach" ? "teaching" : step.kind === "check" ? "checking" : step.kind === "countdown" ? "next" : step.kind} ${step.name || ""}${book}`, mark: step.kind, level: "warn" };
  return { text: `connected to ${session.info?.board || headName() || "the head"}${sees}${book}`, mark: "connected", level: "ok" };
}
function summaryWeights() {
  const related = (state.model?.related || []).filter((entry) => entry.origin?.kind === "collected");
  if (state.weights && !state.weights.error) return { text: `collected: ${state.weights.model.name}`, mark: "", level: "" };
  return { text: related.length ? `${plainCount(related.length, "set")} of trained weights of this model in the store` : "nothing collected from the nodes yet", mark: "", level: "" };
}

// While a mouse button or a finger is down, the page is not drawn anew: a click needs the element it
// started on to be there when it ends. What was held back is drawn on release; a pointer that is never
// released (a list that opened) holds nothing back after a second and a half.
let pressedAt = 0; // when the pointer went down (performance.now()); 0: it is up
let drawOnRelease = false;
document.addEventListener("pointerdown", () => { pressedAt = performance.now(); }, true);
for (const type of ["pointerup", "pointercancel"]) {
  document.addEventListener(type, () => {
    pressedAt = 0;
    if (drawOnRelease) {
      drawOnRelease = false;
      setTimeout(render, 0); // after the click that this release makes
    }
  }, true);
}

// Draws the page from the state: the head line, the boards, a line of every section, and the section
// that is open.
function render() {
  if (!state.server || !state.profile) return;
  if (pressedAt && performance.now() - pressedAt < 1500) {
    drawOnRelease = true;
    return;
  }
  renderHeader();
  put($("#nodes-body"), renderBoards());
  for (const section of SECTIONS) {
    const open = state.open === section.id;
    const summary = section.summary();
    if (section.summaryElement.textContent !== summary.text) section.summaryElement.textContent = summary.text;
    const mark = section.markElement;
    if (mark.textContent !== summary.mark) mark.textContent = summary.mark;
    const markClass = `acc-mark ${summary.level}`;
    if (mark.className !== markClass) mark.className = markClass;
    if (section.element.classList.contains("open") !== open) {
      section.element.classList.toggle("open", open);
      section.head.setAttribute("aria-expanded", String(open));
      section.bodyElement.hidden = !open;
    }
    if (!open) continue;
    const drawn = section.draw();
    if (typeof drawn === "string") put(section.bodyElement, drawn);
    else putParts(section.bodyElement, drawn);
  }
  $("#open-panel").hidden = !state.showOpen;
  if (state.showOpen) put($("#open-body"), renderOpen());
}

function renderHeader() {
  $("#profile-title").textContent = `${state.profile.name}${state.file ? ` (${state.file})` : " (not saved)"}`;
  $("#dirty").hidden = !state.dirty;
  const pill = $("#check-pill");
  if (state.checkError) {
    pill.className = "pill bad";
    pill.textContent = "not checked";
    pill.title = state.checkError;
  } else if (!state.check) {
    pill.className = "pill";
    pill.textContent = "checking…";
  } else if (state.check.errors) {
    pill.className = "pill bad";
    pill.textContent = `${state.check.errors} error${state.check.errors === 1 ? "" : "s"}`;
  } else if (state.check.warnings) {
    pill.className = "pill warn";
    pill.textContent = `${state.check.warnings} warning${state.check.warnings === 1 ? "" : "s"}`;
  } else {
    pill.className = "pill ok";
    pill.textContent = "fits";
  }
  const deploy = state.deploy;
  const running = deploy && !["done", "built", "failed", "stopped", "lost"].includes(deploy.phase);
  const deployPill = $("#deploy-pill");
  deployPill.hidden = !running;
  if (running) {
    deployPill.className = "pill warn";
    deployPill.textContent = `deploy: ${deploy.phase}`;
  }
}

function jobBadges(name) {
  return jobsOf(name).map((job) => `<span class="badge job-${job}">${JOB_TITLES[job]}</span>`).join("");
}

function renderBoards() {
  const boards = state.server.boards.filter((entry) => !entry.unknown);
  const card = (entry) => {
    const online = entry.online;
    const where = online ? `${entry.ip}${entry.via ? ` (${entry.via})` : ""}` : entry.usb ? "on USB, not in the network" : "not connected";
    const sensors = (entry.sensors || []).map((sensor) => sensor.part).join(", ");
    return `<div class="card ${online ? "online" : entry.usb ? "" : "offline"} ${entry.link}">
      <div class="top"><span class="dot ${online ? "online" : entry.usb ? "usb" : ""}"></span><span class="name">${esc(entry.name)}</span>
        <span class="model">${esc(entry.title || entry.board)}</span><span class="badges">${jobBadges(entry.name)}${entry.usb ? '<span class="badge usb">USB</span>' : ""}</span></div>
      <div class="meta">${esc(where)}${entry.monitor ? " · has a display" : ""}</div>
      ${sensors ? `<div class="meta">sensors: ${esc(sensors)}</div>` : ""}</div>`;
  };
  const group = (title, colour, list) => (list.length ? `<div class="group"><div class="group-title"><span class="bar-mark" style="background:var(--${colour})"></span>${title}
    <span class="hint">${list.length}</span></div><div class="cards">${list.map(card).join("")}</div></div>` : "");
  const available = boards.filter((entry) => entry.available || jobsOf(entry.name).length);
  const rest = boards.filter((entry) => !available.includes(entry));
  const pc = state.server.pc;
  return `<div class="flow"><b>sources</b><span class="arrow">→</span><b>processing nodes</b><span class="arrow">→</span><b>sinks</b></div>
    <div class="card online"><div class="top"><span class="dot online"></span><span class="name">This PC</span><span class="model">${esc(pc.hostname)}</span>
      <span class="badges"><span class="badge job-sink">sink, always</span></span></div>
      <div class="meta">${esc((pc.interfaces || []).map((item) => `${item.name} ${item.ip}`).join(" · ") || "no network")} · computes nothing of the model</div></div>
    ${group("Ethernet", "ethernet", available.filter((entry) => entry.link === "ethernet"))}
    ${group("WLAN", "wlan", available.filter((entry) => entry.link !== "ethernet"))}
    ${rest.length ? `<details class="unavailable"><summary>Not available now <span class="hint">${rest.length}</span></summary><div class="cards">${rest.map(card).join("")}</div></details>` : ""}`;
}

function renderOpen() {
  const listing = state.listing;
  if (!listing) return '<div class="empty">Loading…</div>';
  const row = (entry) => `<tr><td><b>${esc(entry.name)}</b><br><span class="hint">${esc(entry.error || entry.notes || "")}</span></td>
    <td>${(entry.boards || []).map(esc).join(", ")}</td><td>${esc(entry.saved || "")}</td>
    <td><button data-action="open-profile" data-file="${esc(entry.file)}" data-example="${entry.example ? 1 : 0}" ${entry.error ? "disabled" : ""}>Open</button></td></tr>`;
  const table = (title, list, empty) => `<h3 class="hint">${title}</h3>${list.length ? `<table class="plain"><thead><tr><th>Profile</th><th>Boards</th><th>Saved</th><th></th></tr></thead>
    <tbody>${list.map(row).join("")}</tbody></table>` : `<div class="empty">${empty}</div>`}`;
  return table("Shipped with the repository (examples/gestures/profiles): a starting point, saved under a name of your own", listing.examples, "None.")
    + table(`Saved on this PC (${esc(state.server.data)}/profiles)`, listing.saved, "None yet: Profiles › Save.");
}

function renderProfile() {
  const profile = state.profile;
  return `<div class="form-row"><label class="field grow">Name<input type="text" class="wide" data-field="name" value="${esc(profile.name)}"></label></div>
    <label class="field">Notes<textarea data-field="notes" rows="2">${esc(profile.notes)}</textarea></label>`;
}

function renderSources() {
  const profile = state.profile;
  const head = headName();
  const withSensors = state.server.boards.filter((entry) => (entry.sensors || []).length && !profile.sources.some((source) => source.board === entry.name));
  const candidates = withSensors.filter((entry) => entry.available);
  const absent = withSensors.filter((entry) => !entry.available).map((entry) => entry.name);
  const items = profile.sources.map((source, index) => {
    const entry = board(source.board);
    const local = source.board === head;
    const how = local ? "the head reads these sensors itself" : head ? `sends every sample to ${esc(head)}; runs no model` : "sends every sample to the head";
    const sensors = (entry?.sensors || []).map((sensor) => {
      const names = sensor.channels.map((channel) => channel.name);
      const chosen = names.filter((name) => source.channels.includes(name)).length;
      return `<div class="sensor"><label><input type="checkbox" data-action="toggle-sensor" data-index="${index}" data-sensor="${esc(sensor.id)}"
          ${chosen === names.length ? "checked" : ""} ${chosen && chosen < names.length ? 'data-some="1"' : ""}>
          ${esc(sensor.part)} <small>${esc(sensor.measures)}</small></label>
        <div class="channels">${sensor.channels.map((channel) => `<label class="chip ${source.channels.includes(channel.name) ? "on" : ""}">
          <input type="checkbox" data-action="toggle-channel" data-index="${index}" data-channel="${esc(channel.name)}" ${source.channels.includes(channel.name) ? "checked" : ""}>
          ${esc(channel.name)} <small>${esc(channel.unit)}</small></label>`).join("")}</div></div>`;
    }).join("");
    return `<div class="item"><div class="item-head"><span class="title">${esc(source.board)}</span>${notConnected(source.board)}<span class="sub">${esc(entry?.title || source.kind)} · ${how}</span>
      <span class="sub">${source.channels.length} channel${source.channels.length === 1 ? "" : "s"}</span>
      <span class="tools">${index > 0 ? `<button data-action="source-up" data-index="${index}" title="Earlier in the model input">↑</button>` : ""}
        <button data-action="remove-source" data-index="${index}" title="Take this source out">×</button></span></div>
      ${sensors || '<div class="hint bad">This board has no sensors.</div>'}</div>`;
  }).join("");
  const channels = streamChannels();
  const fusion = profile.sources.length > 1 ? `<div class="form-row"><div class="field">Several sources
      <div class="segmented" role="radiogroup">
        <button role="radio" aria-checked="${profile.fusion === "fused"}" data-action="set" data-field="fusion" data-value="fused" title="Their channels side by side are one window: one class for all of them">fused</button>
        <button role="radio" aria-checked="${profile.fusion === "separate"}" data-action="set" data-field="fusion" data-value="separate" title="Every source has its own window; all go through the same model">separate</button>
      </div></div>
      <span class="hint">${profile.fusion === "fused" ? `one window of all sources: ${channels} channels, one class` : channels == null ? "every source needs the same number of channels" : `one window per source: ${channels} channels each, each classified on its own`}</span></div>` : "";
  return `${items || '<div class="empty">No source yet: add a board with sensors.</div>'}${fusion}
    <div class="form-row actions"><select data-action="add-source" ${candidates.length ? "" : "disabled"}><option value="">${candidates.length ? "Add a connected board with sensors…" : "No further board with sensors is connected"}</option>
      ${candidates.map((entry) => `<option value="${esc(entry.name)}">${esc(entry.name)}: ${esc((entry.sensors || []).map((sensor) => sensor.part).join(", "))}</option>`).join("")}</select>
      <span class="hint">At most ${state.server.limits.sources} sources. A source that is not node 0 sends raw values only.
        ${absent.length ? `Not connected now: ${esc(absent.join(", "))}.` : ""}</span></div>`;
}

function layerLine(description) {
  return description.layers.map((layer) => layer.kind).join(", ");
}

// The model of the profile against what the profile gives it and asks of it: the sources and the input
// give the number of its inputs, the classes the number of its outputs.
function modelFit() {
  const profile = state.profile;
  const model = state.model && state.model.id === profile.model.id ? state.model : null;
  const description = model?.description || null;
  const needed = neededInputs();
  const inputs = !description || description.inputs === needed;
  const outputs = !description || description.outputs === profile.classes.length;
  return { model, description, needed, inputs, outputs, fits: inputs && outputs };
}

// The classes of the profile as fields: their names, one more, one less. The model gives one output per class.
function classFields() {
  const profile = state.profile;
  return `${profile.classes.map((name, index) => `<span class="class"><span>${index}</span><input type="text" class="name" data-action="class-name" data-index="${index}" value="${esc(name)}" maxlength="40">
      ${profile.classes.length > 2 ? `<button data-action="remove-class" data-index="${index}" title="Remove this class">×</button>` : ""}</span>`).join("")}
    <button data-action="add-class" title="One more class: the model then needs one more output">+ class</button>`;
}

// What to do when the model does not fit the profile any more: said where the change was made.
function modelMisfit(fit) {
  if (fit.fits || !fit.description) return "";
  const profile = state.profile;
  const classes = profile.classes.length;
  const has = fit.description.outputs;
  const what = [];
  if (!fit.outputs) what.push(`it gives ${has} class${has === 1 ? "" : "es"}, the profile names ${classes} now`);
  if (!fit.inputs) what.push(`it reads ${fit.description.inputs} values, the sources and the input of the profile give ${fit.needed ?? "?"} now`);
  const target = `${fit.inputs ? "" : `${fit.needed ?? "?"} inputs`}${!fit.inputs && !fit.outputs ? " and " : ""}${fit.outputs ? "" : `${classes} classes`}`;
  const editable = Boolean(fit.model.editable_layers);
  return `<div class="finding error misfit"><b>The model has to be created again:</b> ${esc(what.join("; "))}.
      A model cannot ${fit.outputs ? "take another input" : "grow or lose a class"} by itself: its layers are made anew for ${esc(target)}, with weights that start anew.
      What the nodes learned stays with the model that is on them now, and the nodes need <b>Build and flash…</b> for the new one.
      <div class="form-row actions">
        ${editable ? `<button class="primary" data-action="recreate-model" title="The same layers, made for the profile as it is now, with new random start weights">Create it again for ${esc(target)}</button>
          <button data-action="edit-layers" ${state.define ? "disabled" : ""}>Edit its layers first…</button>`
    : `<button class="primary" data-action="define-model" ${state.define ? "disabled" : ""}>Define a model…</button>
          <span class="hint">The layers of this model cannot be read back from its files.</span>`}
        ${!fit.outputs && classes > has && has >= 2 ? `<button data-action="classes-back" title="Takes the classes that were added out again: the model then fits as it is">Back to its ${has} classes</button>` : ""}</div></div>`;
}

function renderModel() {
  const profile = state.profile;
  const fit = modelFit();
  const { needed, model, description } = fit;
  const channels = streamChannels();
  const inputRule = channels == null ? "the sources differ in their channels" : profile.input.kind === "statistics"
    ? `mean and standard deviation of ${channels} channel${channels === 1 ? "" : "s"}: ${needed} inputs`
    : `${profile.input.window} samples × ${channels} channel${channels === 1 ? "" : "s"}: ${needed} inputs`;
  let current = '<div class="empty">No model yet: define one for these sources, or choose one.</div>';
  if (description) {
    const fits = fit.fits;
    const parameters = description.layers.reduce((sum, layer) => sum + layer.weights_trainable + layer.bias_trainable, 0);
    const owner = (index) => profile.nodes.findIndex((node) => node.first <= index && index < node.last);
    current = `<div class="model-line"><span class="title">${esc(model.name)}</span>
        <span class="hint">${description.inputs} inputs, ${description.outputs} outputs, ${fmt(parameters)} parameters, ${fmt(description.trainable_bytes)} bytes of weights</span>
        <span class="hint ${fits ? "" : "bad"}">${fits ? "fits the sources and the classes" : `made for another profile: this one needs ${needed ?? "?"} inputs and ${profile.classes.length} outputs`}</span></div>
      <div class="hint">${esc(model.origin?.kind === "defined" ? model.origin.layers : layerLine(description))} · <code>${esc(model.id)}</code>
        · <a href="/api/models/${model.id}/model.hex">model.hex</a> · <a href="/api/models/${model.id}/model_trainable.hex">model_trainable.hex</a>
        ${model.origin?.kind === "collected" ? ` · weights collected ${esc(model.origin.collected)}` : ""}</div>
      <div class="strip-demo">${description.layers.map((layer) => {
        const node = owner(layer.index);
        return `<div class="layer" style="--c:${node >= 0 ? NODE_COLORS[node % NODE_COLORS.length] : "var(--line)"}"><span class="lname">${layer.index} ${esc(layer.kind)}</span>
          <small>${layer.output.join("×")}${layer.weights_trainable ? ` · ${fmt(layer.weights_trainable + layer.bias_trainable)} p` : ""}</small>
          <small>${node >= 0 ? `node ${node}: ${esc(profile.nodes[node].board)}` : "no node"}</small></div>`;
      }).join("")}</div>`;
  }
  const defineBox = state.define ? renderEditor(inputRule) : "";
  const define = state.define;
  const store = state.models.filter((entry) => entry.id !== profile.model.id);
  return `<div class="form-row">
      <div class="field">The model gets of a window
        <div class="segmented" role="radiogroup">
          <button role="radio" aria-checked="${profile.input.kind === "statistics"}" data-action="set" data-field="input.kind" data-value="statistics" title="Mean and standard deviation of every channel over the window: 2 × channels inputs">statistics</button>
          <button role="radio" aria-checked="${profile.input.kind === "samples"}" data-action="set" data-field="input.kind" data-value="samples" title="Every value of the window in time order: samples × channels inputs">samples</button>
        </div></div>
      <label class="field">Window (samples)<input type="number" data-field="input.window" value="${profile.input.window}" min="2" max="256"></label>
      <label class="field">Samples per second<input type="number" data-field="input.rate_hz" value="${profile.input.rate_hz}" min="1" max="200"></label>
      <span class="hint">${esc(inputRule)}; a window of ${(profile.input.window / profile.input.rate_hz).toFixed(2)} s, a prediction every ${(Math.max(1, Math.floor(profile.input.window / 2)) / profile.input.rate_hz).toFixed(2)} s</span></div>
    <div class="field">Classes <span class="hint">their names appear on the displays; up to ${state.server.limits.display_name} characters keep the letters of the smallest one large.
      The model gives one output per class: one more or one less class is a model that has to be created again</span></div>
    <div class="classes">${classFields()}</div>
    ${modelMisfit(fit)}
    ${current}
    <div class="form-row actions">
      <button class="primary" data-action="define-model" ${define ? "disabled" : ""} title="A new model for these sources and classes: its layers one by one">Define a model…</button>
      <button data-action="edit-layers" ${define || !model?.editable_layers ? "disabled" : ""} title="${model && !model.editable_layers ? "The settings of this model's layers cannot be read back from its files (a convolution, a recurrent layer): define a new one" : "The layers of this model, to change them; Create makes a new model with new random weights"}">Edit its layers…</button>
      <select data-action="choose-model"><option value="">Choose a model of the store…</option>
        ${store.map((entry) => `<option value="${esc(entry.id)}">${esc(entry.name)} (${entry.inputs} → ${entry.outputs}${entry.origin?.kind === "collected" ? ", trained" : ""})</option>`).join("")}</select>
      <select data-action="import-model"><option value="">From the repository…</option>
        ${(state.repoModels || []).map((entry) => `<option value="${esc(entry.path)}">${esc(entry.path)}</option>`).join("")}</select>
      <label class="hint">Load: model.hex <input type="file" id="model-file"> model_trainable.hex <input type="file" id="trainable-file">
        <button data-action="upload-model">Load</button></label></div>
    ${defineBox}`;
}

// --- The layer editor ---------------------------------------------------------------------------------
// A model is defined as a list of layers. The last layer with units gives the classes, and Softmax
// follows it: both are kept right by the page. The server says what every layer gives (preview).

const UNIT_TYPES = ["Linear", "GRU", "LSTM"];
const TEMPLATES = {
  mlp: [{ type: "Linear", units: 16 }, { type: "ReLU" }, { type: "Linear", units: 2 }],
  conv: [{ type: "Conv2d", filters: 8, kernel_time: 5, kernel_channels: 0, stride: 2 }, { type: "ReLU" }, { type: "AdaptiveAvgPool2d" }, { type: "Flatten" },
    { type: "Linear", units: 2 }],
  gru: [{ type: "GRU", units: 12, sequences: false }, { type: "Linear", units: 2 }],
  lstm: [{ type: "LSTM", units: 16, sequences: false }, { type: "Linear", units: 2 }],
};
const TYPE_NOTES = {
  Linear: "every input to every unit", ReLU: "activation", ReLU6: "activation", Sigmoid: "activation", Tanh: "activation", HardSigmoid: "activation",
  HardSwish: "activation", Conv2d: "kernels moved over time", AdaptiveAvgPool2d: "mean over time",
  Flatten: "everything as one vector", Dropout: "leaves values out while training", GRU: "recurrent, over the samples", LSTM: "recurrent, over the samples",
};

function outputLayer(layers) {
  for (let index = layers.length - 1; index >= 0; index -= 1) if (UNIT_TYPES.includes(layers[index].type)) return index;
  return -1;
}

function definitionOf(define) {
  const layers = define.layers.map((layer) => ({ ...layer }));
  const output = outputLayer(layers);
  if (output >= 0) layers[output].units = state.profile.classes.length;
  layers.push({ type: "Softmax" });
  return { kind: "layers", layers, seed: Number(define.seed) || 0 };
}

let previewTimer = null;
function refreshPreview() {
  clearTimeout(previewTimer);
  previewTimer = setTimeout(async () => {
    const define = state.define;
    if (!define) return;
    try {
      const result = await api("/api/models/preview", { definition: definitionOf(define), profile: state.profile });
      if (state.define !== define) return;
      define.preview = result;
      define.error = null;
    } catch (error) {
      if (state.define !== define) return;
      define.preview = null;
      define.error = error.message;
    }
    render();
  }, 80);
}

function openEditor(layers) {
  const list = layers.map((layer) => ({ ...layer }));
  if (list.length && list[list.length - 1].type === "Softmax") list.pop();
  state.define = { layers: list, seed: 1, preview: null, error: null };
  refreshPreview();
  render();
}

function layerFields(layer, index, isOutput) {
  const classes = state.profile.classes.length;
  const number = (key, label, min, max, title, step) => `<label class="lf" title="${esc(title)}">${label}
    <input type="number" class="small" data-layer="${index}" data-key="${key}" value="${layer[key]}" min="${min}" max="${max}" ${step ? `step="${step}"` : ""}></label>`;
  const locked = `<span class="lf locked" title="The layer in front of Softmax gives one value per class of the profile">units <b>${classes}</b> <small>= the classes</small></span>`;
  switch (layer.type) {
    case "Linear": return isOutput ? locked : number("units", "units", 1, 4096, "Values this layer gives");
    case "Conv2d": return number("filters", "filters", 1, 256, "Kernels of this layer: planes it gives")
      + number("kernel_time", "kernel: samples", 1, 256, "Samples a kernel covers in time")
      + number("kernel_channels", "× channels", 0, 64, "Channels a kernel covers; 0: all that come in")
      + number("stride", "stride", 1, 64, "Samples a kernel moves on");
    case "Dropout": return number("rate", "rate", 0, 0.9, "Share of the values left out in a training step", "0.05");
    case "GRU": case "LSTM": return `${isOutput ? locked : number("units", "units", 1, 512, "Size of its state")}
      <label class="lf" title="Give the state after every sample instead of the last one: for a recurrent layer behind this one">
        <input type="checkbox" data-layer="${index}" data-key="sequences" ${layer.sequences ? "checked" : ""}> state after every sample</label>`;
    default: return '<span class="hint">no settings</span>';
  }
}

function renderEditor(inputRule) {
  const define = state.define;
  const profile = state.profile;
  const preview = define.preview;
  const types = (state.server.layer_types || []).filter((name) => name !== "Softmax");
  const output = outputLayer(define.layers);
  const errorOf = (index) => (preview?.errors || []).find((item) => item.layer === index);
  const shape = (row) => (row ? row.output.join(" × ") : "–");
  const rows = define.layers.map((layer, index) => {
    const row = preview?.layers?.[index];
    const error = errorOf(index);
    return `<tr class="${error ? "bad-row" : ""}"><td class="n">${index}</td>
      <td><select data-action="layer-type" data-layer="${index}">${types.map((name) => `<option value="${name}" ${name === layer.type ? "selected" : ""}>${name}${TYPE_NOTES[name] ? `: ${TYPE_NOTES[name]}` : ""}</option>`).join("")}</select></td>
      <td><div class="fields">${layerFields(layer, index, index === output)}</div></td>
      <td>${shape(row)}</td><td class="n">${row && row.parameters ? fmt(row.parameters) : "–"}</td>
      <td class="row-actions"><button data-action="layer-insert" data-layer="${index}" title="A new layer in front of this one">+</button>
        <button data-action="layer-up" data-layer="${index}" ${index ? "" : "disabled"} title="Earlier in the model">↑</button>
        <button data-action="layer-down" data-layer="${index}" ${index + 1 < define.layers.length ? "" : "disabled"} title="Later in the model">↓</button>
        <button data-action="layer-remove" data-layer="${index}" title="Take this layer out">×</button></td></tr>
      ${error ? `<tr class="bad-row"><td></td><td colspan="5" class="bad-text">${esc(error.message)}</td></tr>` : ""}`;
  }).join("");
  const last = define.layers.length;
  const softmaxError = errorOf(last);
  const softmax = `<tr class="fixed ${softmaxError ? "bad-row" : ""}"><td class="n">${last}</td><td>Softmax</td>
      <td colspan="4"><div class="hint">always the last layer: one probability for each of the ${profile.classes.length} classes. Add or remove a class here; the layer in front of it follows.</div>
        <div class="classes">${classFields()}</div></td></tr>
      ${softmaxError ? `<tr class="bad-row"><td></td><td colspan="5" class="bad-text">${esc(softmaxError.message)}</td></tr>` : ""}`;
  const ready = preview && !preview.errors.length && !define.error;
  const current = modelFit();
  const replaces = current.description && !current.fits ? `The model of the profile was made for ${current.description.inputs} inputs and ${current.description.outputs} classes: creating this one replaces it in the profile. ` : "";
  const summary = define.error ? `<span class="bad-text">${esc(define.error)}</span>` : !preview ? "…"
    : `the model reads ${preview.input.length > 1 ? `${esc(preview.input.join(" × "))} (${fmt(preview.inputs)} values)` : `${fmt(preview.inputs)} values`} · ${fmt(preview.parameters)} parameters, ${fmt(preview.bytes)} bytes of weights`;
  return `<div class="box editor"><h3>Layers of a model for ${esc(inputRule)} and ${profile.classes.length} classes</h3>
      <div class="table-scroll"><table class="plain layers"><thead><tr><th class="n">#</th><th>Layer</th><th>Settings</th><th>Gives</th><th class="n">Parameters</th><th></th></tr></thead>
        <tbody>${rows}${softmax}</tbody></table></div>
      <div class="form-row actions">
        <button data-action="layer-add" title="A new layer in front of the last one that is there">+ Add a layer</button>
        <span class="hint">Start from</span>
        <button data-action="template" data-kind="mlp" title="Linear, ReLU, Linear: for the statistics of a window, or its samples">MLP</button>
        <button data-action="template" data-kind="conv" title="Conv2d over time across all channels, ReLU, the mean over time, Linear: reads the samples">Convolution</button>
        <button data-action="template" data-kind="gru" title="One GRU layer over the samples, Linear on its last state">GRU</button>
        <button data-action="template" data-kind="lstm" title="One LSTM layer over the samples, Linear on its last state">LSTM</button>
        <label class="lf" title="The random weights the model starts with are drawn from this number: the same layers and the same seed give the same model">seed of the weights
          <input type="number" class="small" data-define="seed" value="${define.seed}" min="0"></label></div>
      <div class="hint">${summary}</div>
      <div class="form-row actions"><button class="primary" data-action="create-model" ${ready ? "" : "disabled"}>Create the model for ${profile.classes.length} classes</button>
        <button data-action="cancel-define">Cancel</button>
        <span class="hint">${esc(replaces)}Creating draws random start weights on this PC (nothing is trained here); the boards train them. A change of the layers or of the classes is a new model.</span></div></div>`;
}

function meter(need, budget, title) {
  if (need == null) return '<span class="hint">–</span>';
  if (!budget) return `<span class="hint">${fmt(need)} B</span>`;
  const over = need > budget;
  return `<div class="meter" title="${esc(title)}"><div class="track"><div class="fill ${over ? "over" : ""}" style="width:${Math.min(100, (100 * need) / budget)}%"></div></div>
    <small class="${over ? "over" : ""}">${fmt(need)} of ${fmt(budget)} B</small></div>`;
}

function renderNodes() {
  const profile = state.profile;
  const description = state.model && state.model.id === profile.model.id ? state.model.description : null;
  const layers = description ? description.layers.length : 0;
  const cuts = description ? description.cuts : [];
  const numbers = state.check?.nodes || [];
  const used = new Set(profile.nodes.map((node) => node.board));
  const free = state.server.boards.filter((entry) => !entry.unknown && !used.has(entry.name) && !entry.monitor);
  const candidates = free.filter((entry) => entry.available);
  const absent = free.filter((entry) => !entry.available).map((entry) => entry.name);
  const rows = profile.nodes.map((node, index) => {
    const entry = board(node.board);
    const row = numbers[index] || {};
    const last = index + 1 === profile.nodes.length;
    const options = last ? [layers] : cuts.filter((cut) => cut > node.first && cut <= layers - (profile.nodes.length - 1 - index));
    const keeps = row.keeps_weights;
    const slot = row.checkpoint?.bytes;
    return `<tr><td><span class="nodeidx"><span class="swatch" style="background:${NODE_COLORS[index % NODE_COLORS.length]}"></span>${index}
        <span class="role">${profile.nodes.length === 1 ? "alone" : index === 0 ? "head" : "worker"}</span></span></td>
      <td class="board-cell">${esc(node.board)}${notConnected(node.board)}<small>${esc(entry?.title || node.kind)}${index === 0 && profile.sources.some((source) => source.board === node.board) ? " · reads its own sensors" : ""}</small></td>
      <td class="layers-cell">[${node.first}, ${description && !last && options.length ? `<select data-action="node-last" data-index="${index}">${options.map((cut) => `<option ${cut === node.last ? "selected" : ""}>${cut}</option>`).join("")}</select>` : node.last})</td>
      <td>${meter(row.ram, row.ram_budget, "RAM of its layers, its weights and the application's windows against what the board has for a node")}</td>
      <td>${keeps == null ? '<span class="hint">–</span>' : keeps ? `<span class="good">keeps them</span><br><small class="hint">slot ${slot == null ? "in a file" : `${fmt(slot)} B`}</small>`
        : `<span class="bad-text">cannot keep them</span><br><small class="hint">slot ${fmt(slot)} B</small>`}</td>
      <td class="row-actions">${index > 0 ? `<button data-action="node-up" data-index="${index}" title="Earlier in the chain">↑</button>` : ""}
        <button data-action="remove-node" data-index="${index}" title="Take this node out">×</button></td></tr>`;
  }).join("");
  const training = profile.training;
  const mode = training.mode;
  return `${profile.nodes.length ? `<div class="table-scroll"><table class="node-table"><thead><tr><th>Node</th><th>Board</th><th>Layers</th><th>RAM</th><th>Trained weights</th><th></th></tr></thead>
      <tbody>${rows}</tbody></table></div>` : '<div class="empty">No node yet: add the board that runs the model. Several boards share its layers.</div>'}
    <div class="form-row actions"><select data-action="add-node" ${candidates.length ? "" : "disabled"}><option value="">${candidates.length ? "Add a connected board…" : "No further board is connected"}</option>
        ${candidates.map((entry) => `<option value="${esc(entry.name)}">${esc(entry.name)}: ${esc(entry.title || entry.board)}</option>`).join("")}</select>
      <button data-action="divide" ${profile.nodes.length && description ? "" : "disabled"}>Divide evenly</button>
      <span class="hint">Node 0 takes the samples and leads the others; every node trains and keeps the weights of its layers.
        ${absent.length ? `Not connected now: ${esc(absent.join(", "))}.` : ""}</span></div>
    <div class="form-row" style="margin-top:12px">
      <label class="field">Training<select data-field="training.mode">
        <option value="full" ${mode === "full" ? "selected" : ""}>every layer</option>
        <option value="frozen_prefix" ${mode === "frozen_prefix" ? "selected" : ""}>from a layer on</option>
        <option value="last_layer" ${mode === "last_layer" ? "selected" : ""}>the last layer</option>
        <option value="inference" ${mode === "inference" ? "selected" : ""}>none (inference only)</option></select></label>
      <label class="field" ${mode === "frozen_prefix" ? "" : "hidden"}>First trained layer<input type="number" class="small" data-field="training.frozen_prefix" value="${training.frozen_prefix}" min="0"></label>
      <label class="field">Optimizer<select data-field="training.optimizer">${["sgd", "momentum", "adam"].map((name) => `<option ${training.optimizer === name ? "selected" : ""}>${name}</option>`).join("")}</select></label>
      <label class="field">Learning rate<input type="number" data-field="training.learning_rate" value="${training.learning_rate}" min="0.000001" max="10" step="any"></label>
      <label class="field">Micro batch<input type="number" class="small" data-field="training.batch" value="${training.batch}" min="1" max="64"></label>
      <label class="field">BPTT window<input type="number" class="small" data-field="training.bptt_window" value="${training.bptt_window}" min="0" max="256" title="Time steps the backward pass covers in LSTM and GRU layers (0: they cannot be trained)"></label>
      <label class="field">Gradient clip<input type="number" class="small" data-field="training.clip_norm" value="${training.clip_norm}" min="0" step="any" title="Largest norm of the gradient of a micro batch (0: not limited)"></label>
      <label class="field"><span>Rehearsal</span><span><input type="checkbox" data-field="training.rehearsal" ${training.rehearsal ? "checked" : ""}> keep windows of every taught class</span></label></div>`;
}

function renderSinks() {
  const profile = state.profile;
  const chosen = (name) => profile.sinks.some((sink) => sink.board === name);
  const displays = state.server.boards.filter((entry) => entry.monitor);
  const shown = displays.filter((entry) => entry.available || chosen(entry.name));
  const absent = displays.filter((entry) => !entry.available && !chosen(entry.name)).map((entry) => entry.name);
  return `<div class="channels" style="padding-left:0">
      <label class="chip on" title="This page shows what the head recognises, whatever else is chosen"><input type="checkbox" checked disabled> this dashboard <small>always</small></label>
      ${shown.map((entry) => `<label class="chip ${chosen(entry.name) ? "on" : ""}">
        <input type="checkbox" data-action="toggle-sink" data-board="${esc(entry.name)}" ${chosen(entry.name) ? "checked" : ""}>
        ${esc(entry.name)} <small>${esc(entry.title || entry.board)}${entry.available ? "" : ", not connected"}</small></label>`).join("")}</div>
    <div class="hint" style="margin-top:8px">A board with a display shows the class the model recognises (of every stream, with its probability) and nothing else: no status
      lines, no addresses. The head sends the class into its network when it changes and every two seconds; a display forgets it after ten seconds without news.
      ${displays.length ? (absent.length ? `Boards with a display that are not connected now: ${esc(absent.join(", "))}.` : "") : "No board of the lab files has a display."}</div>`;
}

function renderChecks() {
  if (state.checkError) return `<div class="finding error">${esc(state.checkError)}</div>`;
  if (!state.check) return '<div class="empty">Checking…</div>';
  const findings = state.check.findings.map((finding) => `<div class="finding ${finding.level}">${esc(finding.message)}</div>`).join("");
  const builds = state.check.builds || [];
  const table = builds.length ? `<details class="more"><summary>What is built for each board (${builds.length})</summary>
      <table class="plain"><thead><tr><th>Board</th><th>Job</th><th>Address</th><th>Settings of its firmware</th></tr></thead><tbody>
      ${builds.map((build) => `<tr><td><b>${esc(build.board)}</b><br><span class="hint">${esc(build.kind)}</span></td><td>${JOB_TITLES[build.job]}${build.node != null ? ` (node ${build.node})` : ""}</td>
        <td>${esc(build.address || "–")}</td><td><code>${Object.entries(build.settings).map(([key, value]) => `${esc(key.replace("EDGEIST_BOARD_", ""))}=${esc(value)}`).join(" ")}</code></td></tr>`).join("")}
      </tbody></table></details>` : "";
  return `<div class="findings">${findings || '<div class="finding note">Nothing to report.</div>'}</div>${table}`;
}

// Why a deploy cannot start now: { build, flash } (an empty text: it can).
function deployBlocked() {
  const deploy = state.deploy;
  const running = deploy && !["done", "built", "failed", "stopped", "lost"].includes(deploy.phase);
  const errors = state.check?.errors || 0;
  const build = running ? "A deploy is running: wait for it, or stop it."
    : state.checkError ? `The profile cannot be checked: ${state.checkError}`
      : !state.check ? "The profile is being checked…"
        : errors ? `The profile has ${errors} error${errors === 1 ? "" : "s"} (Checks): they have to go first.` : "";
  const sinks = new Set(state.profile.sinks.map((sink) => sink.board));
  const now = state.check?.connected || { missing: [], not_flashable: [] };
  const flashed = (name) => state.deployOptions.sinks || !sinks.has(name);
  const missing = now.missing.filter(flashed);
  const unreachable = now.not_flashable.filter(flashed);
  const flash = build || (missing.length ? `${missing.join(", ")}: not connected now. Connect ${missing.length === 1 ? "it" : "them"}, or take ${missing.length === 1 ? "it" : "them"} out of the profile.`
    : unreachable.length ? `${unreachable.join(", ")}: in the network, but not on a USB port of this PC, so ${unreachable.length === 1 ? "it" : "they"} cannot be flashed from here.` : "");
  return { build, flash, running };
}

// What "Build and flash…" asks before it touches a board: the boards, their jobs, and what happens to
// the weights the nodes hold.
function flashQuestion() {
  const builds = (state.check?.builds || []).filter((build) => build.job !== "sink" || state.deployOptions.sinks);
  const nodes = builds.some((build) => ["head", "alone", "worker"].includes(build.job));
  const weights = !nodes || state.profile.training.mode === "inference" ? ""
    : state.deployOptions.keep_weights ? "\nThe nodes then start from the last checkpoint they saved, if it is one of this model."
      : "\nThe nodes then take the factory weights of this firmware and save them: what they learned before is gone. To start from their last checkpoint instead, cancel and tick \"keep the weights the nodes hold\".";
  return {
    title: `Flash ${builds.length} board${builds.length === 1 ? "" : "s"}?`,
    text: `${builds.map((build) => `${build.board}: ${JOB_TITLES[build.job]}`).join("\n")}\n\n${builds.length === 1 ? "It gets" : "Each of them gets"} a new firmware over its USB port or debug probe.${weights}${state.file && !state.dirty ? "" : "\nThe profile is saved first."}`,
    ok: "Build and flash", danger: true,
  };
}

function renderDeploy() {
  const deploy = state.deploy;
  const blocked = deployBlocked();
  const running = blocked.running;
  const boards = (deploy?.boards || []).map((entry) => `<tr><td><b>${esc(entry.board)}</b></td><td>${JOB_TITLES[entry.job] || esc(entry.job)}</td>
      <td class="${entry.status === "failed" ? "bad-text" : entry.status === "running" ? "good" : ""}">${esc(entry.status)}</td><td>${esc(entry.address || "")}</td>
      <td class="hint">${esc(entry.note || "")}${entry.generation != null ? ` checkpoint generation ${entry.generation}` : ""}</td></tr>`).join("");
  const phaseClass = !deploy ? "" : deploy.phase === "failed" || deploy.phase === "lost" ? "bad-text" : deploy.phase === "done" || deploy.phase === "built" ? "good" : "warn-text";
  const builds = (state.check?.builds || []).filter((build) => build.job !== "sink" || state.deployOptions.sinks);
  const what = builds.length ? builds.map((build) => `${esc(build.board)} (${JOB_TITLES[build.job]})`).join(", ") : "";
  const saving = !state.file ? "The profile is saved under its name first." : state.dirty ? `The changes are saved to ${esc(state.file)} first.` : "";
  const reason = blocked.flash && blocked.flash !== blocked.build ? `<div class="finding warning">Build and flash: ${esc(blocked.flash)} Build only needs no board.</div>` : "";
  return `<div class="form-row actions">
      <button data-action="deploy-build" ${blocked.build ? "disabled" : ""} title="Builds the firmware of every board; touches no board">Build only</button>
      <button class="primary" data-action="deploy-flash" ${blocked.flash ? "disabled" : ""} title="Builds, flashes every board and waits until each runs its part">Build and flash…</button>
      <button data-action="deploy-stop" ${running ? "" : "disabled"} title="Ends the deploy that is running">Stop</button>
      <label class="hint"><input type="checkbox" data-action="deploy-option" data-option="sinks" ${state.deployOptions.sinks ? "checked" : ""}> also give the sinks their default firmware</label>
      <label class="hint" title="Without it the head takes the factory weights of the flashed firmware and saves them, so that a checkpoint of an earlier training is not what the nodes start with">
        <input type="checkbox" data-action="deploy-option" data-option="keep_weights" ${state.deployOptions.keep_weights ? "checked" : ""}> keep the weights the nodes hold</label></div>
    ${blocked.build ? `<div class="finding ${running ? "note" : "error"}">${esc(blocked.build)}</div>` : reason}
    ${!blocked.build && what ? `<div class="hint">Gets a firmware: ${what}. ${saving}</div>` : ""}
    ${deploy ? `<div class="kv" style="margin-top:10px"><span>Last run: <b>${esc(deploy.profile || "")}</b></span><span class="${phaseClass}"><b>${esc(deploy.phase)}</b></span><span>${esc(deploy.message || "")}</span></div>
      ${boards ? `<table class="plain"><thead><tr><th>Board</th><th>Job</th><th>Status</th><th>Address</th><th></th></tr></thead><tbody>${boards}</tbody></table>` : ""}
      <details class="more" ${deploy.phase === "failed" ? "open" : ""}><summary>Log</summary><pre class="log">${esc((deploy.log || []).join("\n"))}</pre></details>` : ""}`;
}

function sparkline(losses) {
  if (losses.length < 2) return "";
  const values = losses.map((entry) => entry.loss);
  const top = Math.max(...values, 0.1);
  const points = values.map((value, index) => `${((index / (values.length - 1)) * 300).toFixed(1)},${(44 - (Math.min(value, top) / top) * 40).toFixed(1)}`).join(" ");
  return `<div class="hint" style="margin-top:8px">Loss of the last ${values.length} micro batches (now ${values[values.length - 1].toFixed(3)}, scale to ${top.toFixed(2)})</div>
    <svg class="spark" viewBox="0 0 300 46" preserveAspectRatio="none"><polyline fill="none" stroke="#ff9f43" stroke-width="1.5" points="${points}"/></svg>`;
}

// --- What was taught: the book of the training (recordings.py) ------------------------------------------

const classColor = (k) => NODE_COLORS[(Number(k) || 0) % NODE_COLORS.length];
const duration = (seconds) => (seconds >= 90 ? `${Math.floor(seconds / 60)} min ${String(Math.round(seconds % 60)).padStart(2, "0")} s` : `${Number(seconds).toFixed(1)} s`);
// A value of a channel: about four digits, whatever its unit (0.0021 rad/s, 9.812 m/s2, 1013.3 hPa).
function num(value) {
  const size = Math.abs(value);
  return size >= 1000 ? value.toFixed(0) : size >= 100 ? value.toFixed(1) : size >= 10 ? value.toFixed(2) : size >= 1 ? value.toFixed(3) : value.toFixed(4);
}
const plural = (count, word, many) => `${fmt(count)} ${count === 1 ? word : many || `${word}s`}`;

// Every class of the profile with what was taken of it: the bar is its share of the samples.
function classBars(recorded, classes) {
  const taken = new Map(recorded.classes.map((one) => [one.class, one]));
  const known = classes.map((name, k) => taken.get(k) || { class: k, name, measurements: 0, samples: 0, windows: 0, seconds: 0, unsaved: 0 });
  const others = recorded.classes.filter((one) => !(one.class >= 0 && one.class < classes.length)); // of a profile with more classes
  const most = Math.max(...recorded.classes.map((one) => one.samples), 1);
  return [...known, ...others].map((one) => `<div class="class-bar"><span class="name"><i style="background:${classColor(one.class)}"></i>${esc(one.name)}</span>
      <div class="track"><div class="fill" style="width:${((100 * one.samples) / most).toFixed(1)}%;background:${classColor(one.class)}"></div></div>
      <span class="numbers">${one.measurements ? `<b>${fmt(one.samples)}</b> samples · ${plural(one.windows, "window")} · ${plural(one.measurements, "measurement")} · ${duration(one.seconds)}
        ${one.unsaved ? `· <span class="warn-text">${one.unsaved} not saved</span>` : ""}` : '<span class="hint">nothing yet</span>'}</span></div>`).join("");
}

// One bar per measurement, in the order they were taken: its height is its length, its colour its class.
function measurementBars(list, mean) {
  const width = 520, height = 150, left = 44, bottom = 20, top = 10;
  const longest = Math.max(...list.map((entry) => entry.seconds), 0.1);
  const slot = (width - left) / list.length;
  const bar = Math.max(1, Math.min(28, slot * 0.78));
  const y = (seconds) => top + (height - top - bottom) * (1 - seconds / longest);
  const bars = list.map((entry, index) => {
    const x = left + index * slot + (slot - bar) / 2;
    const color = classColor(entry.class);
    const title = `#${entry.number} ${entry.name}${entry.stream ? ` (${entry.stream} only)` : ""}: ${duration(entry.seconds)}, ${fmt(entry.samples)} samples, ${plural(entry.windows, "window")}`
      + `${entry.saved ? ", saved" : ", not saved yet"}${entry.counted === "head" ? "" : ", counted by this PC"}`;
    return `<rect x="${x.toFixed(1)}" y="${y(entry.seconds).toFixed(1)}" width="${bar.toFixed(1)}" height="${Math.max(1, height - bottom - y(entry.seconds)).toFixed(1)}" rx="1.5"
        fill="${color}" ${entry.saved ? "" : `fill-opacity="0.35" stroke="${color}" stroke-dasharray="3 2"`}><title>${esc(title)}</title></rect>
      ${list.length <= 30 ? `<text x="${(x + bar / 2).toFixed(1)}" y="${height - 5}" text-anchor="middle">${entry.number}</text>` : ""}`;
  }).join("");
  return `<svg class="chart" viewBox="0 0 ${width} ${height}" role="img" aria-label="The length of every measurement, in the order they were taken">
      <text x="${left - 5}" y="${top + 7}" text-anchor="end">${longest.toFixed(1)} s</text><text x="${left - 5}" y="${height - bottom}" text-anchor="end">0</text>
      <line class="axis" x1="${left}" y1="${height - bottom}" x2="${width}" y2="${height - bottom}"/>${bars}
      <line class="mean" x1="${left}" y1="${y(mean).toFixed(1)}" x2="${width}" y2="${y(mean).toFixed(1)}"><title>mean length ${duration(mean)}</title></line></svg>`;
}

// Every channel on an axis of its own (their units differ). Of every class: from its smallest to its largest
// sample (thin), its mean minus and plus its deviation (thick; no further than the samples go, which a
// channel that jumped between two values would otherwise do), its mean (dot).
function channelRows(recorded) {
  const classes = recorded.classes.filter((one) => one.channels.length);
  const several = new Set(recorded.channels.map((channel) => channel.stream)).size > 1;
  return recorded.channels.map((channel) => {
    const rows = classes.map((one) => ({ one, c: one.channels.find((entry) => entry.name === channel.name && entry.stream === channel.stream) })).filter((row) => row.c);
    let low = Math.min(...rows.map((row) => row.c.min));
    let high = Math.max(...rows.map((row) => row.c.max));
    if (!(high > low)) { // a channel that did not move
      const pad = Math.abs(low) * 0.1 || 1;
      low -= pad;
      high += pad;
    }
    const pad = (high - low) * 0.04;
    low -= pad;
    high += pad;
    const width = 360, step = 12, height = rows.length * step + 4;
    const x = (value) => (((Math.min(high, Math.max(low, value)) - low) / (high - low)) * width).toFixed(1);
    const marks = rows.map((row, index) => {
      const y = 2 + index * step + step / 2;
      const color = classColor(row.one.class);
      const c = row.c;
      return `<g><title>${esc(`${row.one.name}: mean ${num(c.mean)} ± ${num(c.dev)} ${channel.unit}, from ${num(c.min)} to ${num(c.max)}, ${fmt(c.samples)} samples`)}</title>
          <rect x="0" y="${y - step / 2}" width="${width}" height="${step}" fill="transparent"/>
          <line x1="${x(c.min)}" x2="${x(c.max)}" y1="${y}" y2="${y}" stroke="${color}" stroke-width="1.2" opacity="0.6"/>
          <line x1="${x(Math.max(c.min, c.mean - c.dev))}" x2="${x(Math.min(c.max, c.mean + c.dev))}" y1="${y}" y2="${y}" stroke="${color}" stroke-width="5" opacity="0.9"/>
          <circle cx="${x(c.mean)}" cy="${y}" r="3" fill="#0b0f14" stroke="${color}" stroke-width="1.6"/></g>`;
    }).join("");
    const zero = low < 0 && high > 0 ? `<line class="zero" x1="${x(0)}" x2="${x(0)}" y1="0" y2="${height}"><title>0</title></line>` : "";
    return `<div class="channel-row"><div class="name">${several && channel.stream ? `<small>${esc(channel.stream)}</small> ` : ""}${esc(channel.name)} <small>${esc(channel.unit)}</small></div>
        <div class="end">${num(low)}</div>
        <svg class="channel" viewBox="0 0 ${width} ${height}" preserveAspectRatio="none" style="height:${height}px" role="img"
          aria-label="${esc(channel.name)}: the samples of every class">${zero}${marks}</svg>
        <div class="end right">${num(high)}</div>
        <div class="all" title="Over all ${fmt(channel.samples)} samples of this channel">${num(channel.mean)} ± ${num(channel.dev)}</div></div>`;
  }).join("");
}

function channelNumbers(recorded) {
  const classes = recorded.classes.filter((one) => one.channels.length);
  const rows = recorded.channels.map((channel) => `<tr><td>${channel.stream ? `${esc(channel.stream)}: ` : ""}<b>${esc(channel.name)}</b></td><td>${esc(channel.unit)}</td>
      ${classes.map((one) => {
        const c = one.channels.find((entry) => entry.name === channel.name && entry.stream === channel.stream);
        return c ? `<td class="n" title="from ${num(c.min)} to ${num(c.max)}, ${fmt(c.samples)} samples">${num(c.mean)} ± ${num(c.dev)}</td>` : '<td class="n">–</td>';
      }).join("")}
      <td class="n">${num(channel.mean)} ± ${num(channel.dev)}</td><td class="n">${num(channel.min)}</td><td class="n">${num(channel.max)}</td></tr>`).join("");
  return `<table class="plain"><thead><tr><th>Channel</th><th>Unit</th>${classes.map((one) => `<th class="n"><i class="dot" style="background:${classColor(one.class)}"></i>${esc(one.name)}</th>`).join("")}
      <th class="n">All</th><th class="n">Smallest</th><th class="n">Largest</th></tr></thead><tbody>${rows}</tbody></table>`;
}

function measurementTable(list) {
  const rows = list.slice().reverse().map((entry) => `<tr><td class="n">${entry.number}</td><td>${entry.started ? new Date(entry.started * 1000).toLocaleTimeString() : ""}</td>
      <td><i class="dot" style="background:${classColor(entry.class)}"></i>${esc(entry.name)}${entry.stream ? ` <span class="hint">${esc(entry.stream)} only</span>` : ""}</td>
      <td class="n">${duration(entry.seconds)}</td><td class="n">${fmt(entry.samples)}</td><td class="n">${fmt(entry.windows)}</td>
      <td class="n">${entry.rehearsed == null ? "–" : fmt(entry.rehearsed)}</td>
      <td class="n">${entry.loss_first == null ? "–" : `${entry.loss_first.toFixed(2)} → ${entry.loss_last.toFixed(2)}`}</td>
      <td>${entry.saved ? '<span class="good">saved</span>' : '<span class="warn-text">not saved yet</span>'}${entry.counted === "head" ? "" : ' <span class="hint">counted by this PC</span>'}</td></tr>`).join("");
  return `<table class="plain"><thead><tr><th class="n">#</th><th>When</th><th>Class</th><th class="n">Length</th><th class="n">Samples</th><th class="n">Windows</th>
      <th class="n" title="Kept windows of the other classes that were trained along (rehearsal)">Kept ones along</th><th class="n">Loss</th><th></th></tr></thead><tbody>${rows}</tbody></table>`;
}

// What the nodes were taught: the numbers, and the pictures of them.
function renderRecorded(recorded, classes, session) {
  if (!recorded) return "";
  const old = session && session.counts_measurements === false ? `<div class="finding warning">The firmware of the head does not count its measurements (it is older than this page):
      the samples are estimated from the time, and there are no channels. Deploy the profile once (<b>Build and flash…</b>) to get them.</div>` : "";
  const notes = (recorded.notes || []).slice(-1).map((note) => `<div class="hint">${new Date(note.time * 1000).toLocaleString()}: ${esc(note.text)}</div>`).join("");
  const title = `<div class="recorded-head"><h3>Recorded so far</h3><span class="hint">what the nodes were taught with ${esc(recorded.head)} as the head and this model;
      the head counts it, this page keeps the book (${esc(recorded.file)})</span>
      ${recorded.measurements ? '<button data-action="clear-recorded" title="Empties the book; the weights on the nodes stay as they are">Empty the book…</button>' : ""}</div>`;
  if (!recorded.measurements) {
    return `<div class="recorded">${title}${old}<div class="empty">Nothing yet: teach a class, and its measurement appears here with its samples, its length and its channels.</div>${notes}</div>`;
  }
  const rate = session?.info?.rate;
  const longest = recorded.longest, shortest = recorded.shortest;
  const tiles = [
    [fmt(recorded.measurements), recorded.measurements === 1 ? "measurement" : "measurements", `of ${recorded.classes.length} of the ${plural(classes.length, "class", "classes")}`],
    [fmt(recorded.samples), "samples", rate ? `of the sensors, ${rate} per second` : "of the sensors"],
    [fmt(recorded.windows), "windows", `the model was trained with${recorded.rehearsed ? `; ${fmt(recorded.rehearsed)} kept ones along` : ""}`],
    [duration(recorded.seconds), "recorded", "all measurements together"],
    [duration(longest.seconds), "longest", `#${longest.number} ${longest.name}`],
    [duration(shortest.seconds), "shortest", `#${shortest.number} ${shortest.name}`],
    [duration(recorded.mean_seconds), "mean length", `± ${recorded.dev_seconds.toFixed(1)} s`],
  ].map(([value, what, more]) => `<div class="tile"><b>${esc(value)}</b><span>${esc(what)}</span><small>${esc(more)}</small></div>`).join("");
  const unsaved = recorded.unsaved ? `<div class="finding warning">${plural(recorded.unsaved, "measurement")} ${recorded.unsaved === 1 ? "is" : "are"} not saved on the nodes yet:
      <b>Save</b> keeps what they learned over a reset. A head that starts again before that loses it, and the book with it.</div>` : "";
  const estimated = recorded.estimated && !old ? `<div class="hint">${plural(recorded.estimated, "measurement")} ${recorded.estimated === 1 ? "was" : "were"} counted by this PC
      (the head did not report ${recorded.estimated === 1 ? "it" : "them"}): the samples are the time times the rate, and the channels are missing.</div>` : "";
  const legend = recorded.classes.map((one) => `<span><i class="dot" style="background:${classColor(one.class)}"></i>${esc(one.name)}</span>`).join("");
  const channels = recorded.channels.length ? `<div class="chart-box"><h4>The channels <span class="hint">of every class: from the smallest to the largest sample (thin), mean ± deviation (thick), mean (dot);
          right: over all samples</span> <button data-action="toggle-numbers">${state.showNumbers ? "As a picture" : "As numbers"}</button></h4>
        ${state.showNumbers ? channelNumbers(recorded) : `<div class="channel-rows">${channelRows(recorded)}</div>`}
        <div class="legend">${legend}</div></div>`
    : '<div class="hint">No channels: the head did not report what it measured (see above).</div>';
  return `<div class="recorded">${title}${old}
      <div class="tiles">${tiles}</div>${unsaved}${estimated}
      <div class="recorded-charts"><div class="chart-box"><h4>Every class <span class="hint">the bar is its share of the samples</span></h4>${classBars(recorded, classes)}</div>
        <div class="chart-box"><h4>Every measurement <span class="hint">its length, in the order they were taken; the line is the mean; pale: not saved yet</span>
            <button data-action="toggle-measurements">${state.showMeasurements ? "Hide the list" : "As a list"}</button></h4>
          ${measurementBars(recorded.list, recorded.mean_seconds)}<div class="legend">${legend}</div></div></div>
      ${state.showMeasurements ? measurementTable(recorded.list) : ""}
      ${channels}${notes}</div>`;
}

function renderLive() {
  const profile = state.profile;
  const live = state.live;
  const lines = (live?.status_lines || state.server.status_lines || []).slice(-12).reverse();
  const shown = (live?.display || state.server.display || {}).rows || [];
  const statusLines = `<div><div class="hint">What a display of this network shows now: the class the head sends, nothing else</div>
    <div class="display-rows ${shown.length ? "" : "idle"}">${shown.length ? shown.map((row) => `<div>${esc(row)}</div>`).join("") : "<div>nothing: no model reports a class</div>"}</div>
    <div class="hint" style="margin-top:8px">Status lines of the network (sources, cluster, steps of a session); the displays do not show them</div>
    <div class="lines">${lines.map((line) => `<div><span>${new Date(line.time * 1000).toLocaleTimeString()}</span>${esc(line.text)}</div>`).join("") || '<div class="hint">none yet</div>'}</div></div>`;
  const timing = `<div class="form-row"><label class="field">Teach a class (s)<input type="number" class="small" data-field="session.teach_seconds" value="${profile.session.teach_seconds}" min="1" max="600"></label>
      <label class="field">Check a class (s)<input type="number" class="small" data-field="session.check_seconds" value="${profile.session.check_seconds}" min="1" max="600"></label>
      <label class="field">Countdown (s)<input type="number" class="small" data-field="session.countdown_seconds" value="${profile.session.countdown_seconds}" min="0" max="30"></label></div>`;
  if (!state.liveOpen || !live?.open) {
    return [["controls", `<div class="form-row actions"><button class="primary" data-action="live-open" ${profile.nodes.length ? "" : "disabled"}>Connect to the head</button>
        <span class="hint">Asks node 0 (${esc(headName() || "none")}) what it recognises and tells it which class is shown. The boards do the learning.</span></div>`],
    ["timing", timing], ["recorded", renderRecorded(state.check?.recorded, profile.classes, null)], ["status", statusLines]];
  }
  const session = live.session;
  const info = session.info;
  const problems = (live.matches?.problems || []).map((text) => `<div class="finding error">${esc(text)}: deploy the profile.</div>`).join("");
  const classes = live.classes;
  const head = session.error ? `<div class="finding error">${esc(session.error)}</div>` : !info ? '<div class="empty">Asking the head…</div>'
    : `<div class="kv"><span>Head <b>${esc(info.board)}</b> at ${esc(session.address)}</span><span>${esc(info.role)}, layers [${info.first}, ${info.last}) of ${info.nodes} node(s)</span>
        <span>checkpoint generation <b>${info.generation}</b></span>
        <span class="${info.persistent ? "good" : "bad-text"}">${info.persistent ? "keeps the weights" : "cannot keep the weights"}</span>
        <span class="${info.cluster === "up" ? "" : "bad-text"}">${info.nodes > 1 ? `cluster ${esc(info.cluster)}` : ""}</span>
        <span>${info.updates} optimizer steps since its start</span>
        <span>kept windows: ${(info.kept || []).map((count, k) => `${esc(classes[k] ?? k)} ${count}`).join(", ") || "none"}</span></div>`;
  const sources = (session.sources || []).filter((source) => source.state !== "sensors").map((source) => `<span class="${source.state === "alive" ? "good" : "bad-text"}">${esc(source.name)}: ${esc(source.state)}
      <span class="hint">${fmt(source.received)} samples, ${fmt(source.lost)} lost, ${fmt(source.repeated)} repeated, ${fmt(source.skipped)} skipped</span></span>`).join("");
  const streamNames = Object.keys(session.streams);
  const streams = streamNames.map((name) => {
    const stream = session.streams[name];
    const stale = stream.age > 3;
    return `<div class="stream ${stale ? "stale" : ""} ${stream.label != null ? "taught" : ""}"><div class="who">${esc(name === "all" && streamNames.length === 1 ? "the model recognises" : name)}
        ${stream.label != null ? ` · is taught “${esc(classes[stream.label] ?? stream.label)}”` : ""}${stale ? " · no window for " + stream.age.toFixed(0) + " s" : ""}</div>
      <div class="class">${esc(classes[stream.class] ?? stream.class)}<small>${Math.round(stream.p * 100)} %</small></div>
      ${(stream.scores || []).map((score, k) => `<div class="score ${k === stream.class ? "best" : ""}"><span>${esc(classes[k] ?? k)}</span><div class="track"><div class="fill" style="width:${Math.round(score * 100)}%"></div></div><span>${Math.round(score * 100)} %</span></div>`).join("")}
      <div class="history" title="The last windows, oldest left">${stream.history.map((entry) => `<i style="background:${NODE_COLORS[entry.class % NODE_COLORS.length]}" title="${esc(classes[entry.class] ?? entry.class)} ${Math.round(entry.p * 100)} %"></i>`).join("")}</div>
      <div class="hint">${stream.us ? `${(stream.us / 1000).toFixed(1)} ms per window through the node(s)` : ""}</div></div>`;
  }).join("");
  const step = session.step;
  const stepBox = !step ? "" : `<div class="step ${step.kind}"><div class="what">${step.kind === "countdown" ? `Get ready: ${esc(step.name)}` : step.kind === "teach" ? `Now: ${esc(step.name)}` : step.kind === "check" ? `Show again: ${esc(step.name)}` : esc(step.kind)}
        <span class="hint">${step.remaining.toFixed(1)} s${step.kind === "teach" ? ` · ${step.windows || 0} windows trained` : ""}</span></div>
      <div class="bar"><span style="width:${step.seconds ? Math.max(0, Math.min(100, 100 - (100 * step.remaining) / step.seconds)) : 100}%"></span></div>
      <div class="hint">${session.waiting.length} step(s) follow</div></div>`;
  const busy = session.busy;
  const canTrain = info && info.training;
  const streamSelect = info && (info.streams || []).length > 1 ? `<label class="field">Teach with<select data-action="teach-stream"><option value="">every source</option>
      ${info.streams.map((stream) => `<option value="${esc(stream.name)}" ${state.teachStream === stream.name ? "selected" : ""}>${esc(stream.name)} only</option>`).join("")}</select></label>` : "";
  const buttons = classes.map((name, k) => `<div class="one"><div class="title">${esc(name)}<small>${info?.kept?.[k] != null ? `${info.kept[k]} kept` : ""}</small></div>
      <div class="row"><button data-action="teach" data-class="${k}" ${busy || !canTrain ? "disabled" : ""}>Teach ${profile.session.teach_seconds} s</button>
        <button data-action="check-class" data-class="${k}" ${busy ? "disabled" : ""}>Check ${profile.session.check_seconds} s</button></div></div>`).join("");
  const results = session.results.filter((result) => result.kind !== "countdown").slice(-12).reverse().map((result) => {
    let what = "";
    if (result.failed) what = `<span class="bad-text">${esc(result.failed)}</span>`;
    else if (result.kind === "teach") what = `${result.windows || 0} windows${result.losses?.length ? `, loss ${result.losses[0].toFixed(2)} → ${result.losses[result.losses.length - 1].toFixed(2)}` : ""}${result.stream ? `, ${esc(result.stream)} only` : ""}`;
    else if (result.kind === "check") what = `<span class="${result.windows && result.right === result.windows ? "good" : result.windows && result.right / result.windows < 0.8 ? "bad-text" : ""}">recognised in ${result.right} of ${result.windows} windows</span>
      ${Object.entries(result.streams || {}).length > 1 ? `(${Object.entries(result.streams).map(([name, tally]) => `${esc(name)} ${tally.right}/${tally.windows}`).join(", ")})` : ""}`;
    else what = esc(result.answer || "");
    return `<tr><td>${new Date(result.ended * 1000).toLocaleTimeString()}</td><td>${esc(result.kind)}</td><td>${esc(result.name || "")}</td><td>${what}</td></tr>`;
  }).join("");
  const nodes = Object.entries(live.nodes || {}).map(([name, node]) => `<tr><td><b>${esc(name)}</b></td><td>${esc(node.role || "")}</td>
      <td>${node.error ? `<span class="bad-text">${esc(node.error)}</span>` : node.role === "source" ? `sends ${(node.channels || []).length} channels to ${esc(node.target)}: ${fmt(node.sent)} sent, ${fmt(node.failed)} not sent`
        : `layers [${node.first}, ${node.last}), generation ${node.generation}, ${node.persistent ? "keeps the weights" : "cannot keep the weights"}`}</td><td>${esc(node.address || "")}</td></tr>`).join("");
  return [["controls", `<div class="form-row actions"><button data-action="live-close">Disconnect</button>
      <button class="primary" data-action="guided" ${busy || !canTrain ? "disabled" : ""}>Guided session: teach, check and save every class</button>
      <button data-action="save-weights" ${busy || !canTrain ? "disabled" : ""}>Save</button>
      <button data-action="forget" ${busy || !canTrain ? "disabled" : ""}>Forget…</button>
      <button data-action="stop-steps" ${busy ? "" : "disabled"}>Stop</button>${streamSelect}</div>
    ${problems}${head}${sources ? `<div class="kv" style="margin-top:6px">${sources}</div>` : ""}`],
  ["step", stepBox],
  ["streams", `<div class="streams">${streams || '<div class="empty">No window yet: the head sends one every half window.</div>'}</div>`],
  ["timing", timing],
  ["classes", `<div class="class-buttons">${buttons}</div>
    ${canTrain === false ? '<div class="hint">The firmware of the head was built without training (inference only).</div>' : ""}`],
  ["recorded", renderRecorded(live.recorded, classes, session)],
  ["results", `<div class="two"><div>${results ? `<table class="plain"><thead><tr><th>When</th><th>Step</th><th>Class</th><th>Result</th></tr></thead><tbody>${results}</tbody></table>` : '<div class="hint">No step yet.</div>'}
        ${sparkline(session.losses || [])}</div>
      <div>${statusLines}${nodes ? `<table class="plain"><thead><tr><th>Board</th><th>Job</th><th></th><th>Address</th></tr></thead><tbody>${nodes}</tbody></table>` : ""}</div></div>`]];
}

function renderWeights() {
  const profile = state.profile;
  const check = state.check;
  const persistent = check?.persistent;
  const intro = persistent == null ? '<div class="hint">The trained weights live on the nodes: each keeps the weights and biases of its layers.</div>'
    : persistent ? '<div class="finding note">Every node can keep the weights: <b>Save</b> (Training) writes a checkpoint on all of them. Collecting them here is a copy on this PC.</div>'
      : '<div class="finding warning">Not every node can keep the weights (Checks): the model is still trained on the nodes, in their RAM. Collect the weights here after a training; a reset loses them on the boards, and <b>Flash the nodes</b> brings them back.</div>';
  const weights = state.weights;
  let result = "";
  if (weights?.error) result = `<div class="finding error">${esc(weights.error)}</div>`;
  else if (weights) {
    const rows = weights.blocks.map((block) => `<tr><td>${esc(block.board)}</td><td>${block.layer} ${esc(block.kind)}</td><td>${block.part}</td><td class="n">${fmt(block.count)}</td>
        <td class="n">${block.min?.toFixed(3) ?? ""}</td><td class="n">${block.max?.toFixed(3) ?? ""}</td><td class="n">${block.mean_abs?.toFixed(3) ?? ""}</td>
        <td class="n">${fmt(block.changed)} of ${fmt(block.bytes)}</td></tr>`).join("");
    result = `<div class="kv" style="margin:10px 0 4px"><span>Collected: <b>${esc(weights.model.name)}</b></span><span><code>${esc(weights.model.id)}</code></span>
        <span>${weights.same_as_flashed ? "the same weights as flashed: nothing was trained since" : "kept in the store of this dashboard"}</span>
        <span><a href="/api/models/${weights.model.id}/model_trainable.hex">model_trainable.hex</a> · <a href="/api/models/${weights.model.id}/model.hex">model.hex</a></span></div>
      <table class="plain"><thead><tr><th>Node</th><th>Layer</th><th></th><th class="n">Values</th><th class="n">Smallest</th><th class="n">Largest</th><th class="n">Mean magnitude</th><th class="n">Bytes changed</th></tr></thead>
        <tbody>${rows}</tbody></table>
      <div class="hint">${weights.nodes.map((node) => `${esc(node.board)}: ${fmt(node.bytes)} bytes, CRC ${esc(node.crc)}, checkpoint generation ${node.generation}`).join(" · ")}</div>`;
  }
  const related = (state.model?.related || []).filter((entry) => entry.id !== profile.model.id);
  const list = related.length ? `<table class="plain"><thead><tr><th>Weights of this model in the store</th><th>From</th><th></th></tr></thead><tbody>
      ${related.map((entry) => `<tr><td><b>${esc(entry.name)}</b><br><code>${esc(entry.id)}</code></td>
        <td>${entry.origin?.kind === "collected" ? `collected ${esc(entry.origin.collected)} (${esc(entry.origin.profile)})` : esc(entry.origin?.kind || "")}</td>
        <td><button data-action="use-weights" data-id="${esc(entry.id)}" title="Make these weights the model of the profile: the next deploy flashes them">Use in the profile</button>
          <button data-action="flash-weights" data-id="${esc(entry.id)}" title="Build the nodes with these weights and flash them now">Flash the nodes…</button></td></tr>`).join("")}</tbody></table>` : "";
  return `${intro}<div class="form-row actions"><button class="primary" data-action="collect" ${profile.nodes.length && !state.weightsBusy ? "" : "disabled"}>Collect from the nodes</button>
      <span class="hint">Reads from every node the weights and biases of its layers over the network (its command port) and puts the model's weights together.</span></div>
    ${state.weightsBusy ? '<div class="empty">Reading…</div>' : result}${list}`;
}

// --- What the user does -----------------------------------------------------------------------------

function setPath(path, value) {
  const keys = path.split(".");
  let target = state.profile;
  for (const key of keys.slice(0, -1)) target = target[key];
  target[keys[keys.length - 1]] = value;
}

function addNode(name) {
  const entry = board(name);
  const profile = state.profile;
  const layers = state.model?.description?.layers.length || 0;
  profile.nodes.push({ board: name, kind: entry?.board || "", first: 0, last: layers });
  return divide();
}

async function divide() {
  if (!state.profile.model.id || !state.profile.nodes.length) return changed();
  await attempt(async () => {
    const result = await api("/api/divide", { profile: state.profile });
    state.profile.nodes = result.profile.nodes;
  });
  changed();
}

async function loadModels() {
  if (!state.repoModels) {
    state.repoModels = [];
    api("/api/repo-models").then((list) => { state.repoModels = list; render(); }).catch(() => {}); // a list for one menu: nothing waits for it
  }
  state.models = await api("/api/models").catch(() => []);
}

async function useModel(meta, suggested) {
  state.profile.model = { id: meta.id, name: meta.name };
  if (suggested && Object.keys(suggested).length) Object.assign(state.profile.training, suggested);
  state.define = null;
  await loadModels();
  if (state.profile.nodes.length) await divide();
  else changed();
}

// A deploy takes the profile as the page shows it: the server saves it first (in its file, or under a
// name made from the profile's name) and the run reads that file.
async function startDeploy(options) {
  await attempt(async () => {
    const started = await api("/api/deploys", { profile: state.profile, file: state.file, ...state.deployOptions, ...options });
    state.profile = started.profile;
    state.file = started.file;
    state.dirty = false;
    state.listing = null;
    state.deploy = await api(`/api/deploys/${started.id}`);
    openSection("deploy"); // where its progress is
  });
}

async function openLive() {
  await attempt(async () => {
    await api("/api/live/open", { profile: state.profile });
    state.liveOpen = true;
    await pollLive(true);
  });
}

async function closeLive() {
  state.liveOpen = false;
  state.live = null;
  await api("/api/live/close", {}).catch(() => {});
  render();
}

const steps = (body) => attempt(async () => { await api("/api/live/steps", { ...body, session: state.profile.session }); await pollLive(true); });

async function collect() {
  state.weightsBusy = true;
  render();
  try {
    state.weights = await api("/api/weights/collect", { profile: state.profile });
    await loadModels();
    state.model = await api(`/api/models/${state.profile.model.id}`).catch(() => state.model);
  } catch (error) {
    state.weights = { error: error.message };
  }
  state.weightsBusy = false;
  render();
}

function readFile(input) {
  return new Promise((resolve, reject) => {
    const file = input.files[0];
    if (!file) return reject(new Error("choose both files of the model"));
    const reader = new FileReader();
    reader.onload = () => resolve(btoa(String.fromCharCode(...new Uint8Array(reader.result))));
    reader.onerror = () => reject(new Error(`${file.name} cannot be read`));
    reader.readAsArrayBuffer(file);
  });
}

document.addEventListener("click", async (event) => {
  const menu = $("#menu-list");
  if (event.target.closest("#menu-button")) {
    menu.hidden = !menu.hidden;
    return;
  }
  const target = event.target.closest("[data-action]");
  if (!event.target.closest("#menu-list") || target) menu.hidden = true;
  if (!target || target.matches("select, input[type=checkbox], input[type=text]")) return;
  const profile = state.profile;
  const index = Number(target.dataset.index);
  switch (target.dataset.action) {
    case "new-profile":
      if (state.dirty && !(await ask({ title: "Changes not saved", text: "The profile on the page has changes that are not saved. Start a new one anyway?", ok: "New profile", danger: true }))) return;
      setProfile(JSON.parse(JSON.stringify(state.server.defaults)), null, false);
      break;
    case "open-menu":
      state.showOpen = true;
      state.listing = await api("/api/profiles").catch(() => ({ examples: [], saved: [] }));
      render();
      break;
    case "close-open": state.showOpen = false; render(); break;
    case "open-profile":
      if (state.dirty && !(await ask({ title: "Changes not saved", text: "The profile on the page has changes that are not saved. Open another one anyway?", ok: "Open", danger: true }))) return;
      await openProfile(target.dataset.file, target.dataset.example === "1");
      break;
    case "save": await saveProfile(false); break;
    case "save-as": await saveProfile(true); break;
    case "download": {
      const link = document.createElement("a");
      link.href = URL.createObjectURL(new Blob([JSON.stringify(profile, null, 2) + "\n"], { type: "application/json" }));
      link.download = `${profile.name.replace(/[^A-Za-z0-9_.-]+/g, "_")}.json`;
      link.click();
      break;
    }
    case "upload": $("#profile-file").click(); break;
    case "delete-profile":
      if (!state.file) return banner("This profile is not saved on this PC.");
      if (!(await ask({ title: `Delete ${state.file}?`, text: "The saved profile is moved to the trash folder of the data folder; the page keeps it, unsaved.", ok: "Delete", danger: true }))) return;
      await attempt(async () => { await api(`/api/profiles/${encodeURIComponent(state.file)}`, undefined, "DELETE"); state.file = null; state.dirty = true; render(); });
      break;
    case "set": setPath(target.dataset.field, target.dataset.value); changed(); break;
    case "remove-source": profile.sources.splice(index, 1); changed(); break;
    case "source-up": profile.sources.splice(index - 1, 0, profile.sources.splice(index, 1)[0]); changed(); break;
    case "open-section": openSection(target.dataset.section, target.classList.contains("acc-head")); break;
    case "add-class": profile.classes.push(`Klasse ${profile.classes.length}`); changed(); break;
    case "remove-class": profile.classes.splice(index, 1); changed(); break;
    case "classes-back": { // the classes that were added go again: the model fits as it is
      const outputs = modelFit().description?.outputs;
      if (outputs >= 2 && outputs < profile.classes.length) profile.classes.length = outputs;
      changed();
      break;
    }
    case "recreate-model": { // the layers of the model, made anew for the sources and the classes as they are now
      const layers = (state.model?.editable_layers || []).map((layer) => ({ ...layer }));
      if (!layers.length) return;
      if (layers[layers.length - 1].type === "Softmax") layers.pop();
      const definition = definitionOf({ layers, seed: state.model.definition?.seed ?? 1 });
      await attempt(async () => {
        const made = await api("/api/models/define", { definition, profile });
        await useModel(made.model, null); // the same layers: the training settings stay
      });
      break;
    }
    case "define-model": openEditor(TEMPLATES.mlp); break;
    case "edit-layers": if (state.model?.editable_layers) openEditor(state.model.editable_layers); break;
    case "template": openEditor(TEMPLATES[target.dataset.kind] || TEMPLATES.mlp); break;
    case "cancel-define": state.define = null; render(); break;
    case "layer-add": {
      // In front of the layer that gives the classes: what is added is a hidden layer.
      const layers = state.define.layers;
      const output = outputLayer(layers);
      layers.splice(output >= 0 ? output : layers.length, 0, { ...state.server.layer_defaults.Linear });
      refreshPreview();
      render();
      break;
    }
    case "layer-insert": state.define.layers.splice(Number(target.dataset.layer), 0, { ...state.server.layer_defaults.ReLU }); refreshPreview(); render(); break;
    case "layer-remove": state.define.layers.splice(Number(target.dataset.layer), 1); refreshPreview(); render(); break;
    case "layer-up": case "layer-down": {
      const layers = state.define.layers;
      const from = Number(target.dataset.layer);
      const to = from + (target.dataset.action === "layer-up" ? -1 : 1);
      if (to >= 0 && to < layers.length) layers.splice(to, 0, layers.splice(from, 1)[0]);
      refreshPreview();
      render();
      break;
    }
    case "create-model": {
      const definition = definitionOf(state.define);
      const before = state.model && state.model.id === profile.model.id ? state.model : null;
      await attempt(async () => {
        const made = await api("/api/models/define", { definition, profile });
        // The training settings follow a model of another family (a GRU after an MLP); a change of
        // the layers within a family keeps what is set.
        const was = before ? `${before.layer_family}/${before.origin?.input || profile.input.kind}` : null;
        await useModel(made.model, was === made.family ? null : made.suggested_training);
      });
      break;
    }
    case "upload-model":
      await attempt(async () => {
        const model = await readFile($("#model-file"));
        const trainable = await readFile($("#trainable-file"));
        await useModel(await api("/api/models", { name: $("#model-file").files[0].name.replace(/\.hex$/, ""), model, trainable }));
      });
      break;
    case "remove-node": profile.nodes.splice(index, 1); await divide(); break;
    case "node-up": profile.nodes.splice(index - 1, 0, profile.nodes.splice(index, 1)[0]); await divide(); break;
    case "divide": await divide(); break;
    case "deploy-build": await startDeploy({ build_only: true }); break;
    case "deploy-flash": {
      if (!(await ask(flashQuestion()))) return;
      await startDeploy({ build_only: false, confirm: true });
      break;
    }
    case "deploy-stop": if (state.deploy?.id) await api(`/api/deploys/${state.deploy.id}/stop`, {}).catch(() => {}); break;
    case "live-open": await openLive(); break;
    case "live-close": await closeLive(); break;
    case "teach": await steps({ steps: [{ kind: "teach", class: Number(target.dataset.class), seconds: profile.session.teach_seconds, stream: state.teachStream || undefined }] }); break;
    case "check-class": await steps({ steps: [{ kind: "check", class: Number(target.dataset.class), seconds: profile.session.check_seconds }] }); break;
    case "guided": await steps({ guided: true, save: state.check?.persistent !== false }); break;
    case "save-weights": await steps({ steps: [{ kind: "save" }] }); break;
    case "forget":
      if (!(await ask({ title: "Factory weights on every node?", text: "Every node takes the factory weights of its firmware again. What was learned since the last Save is lost; the checkpoints stay until the next Save.", ok: "Factory weights", danger: true }))) return;
      await steps({ steps: [{ kind: "forget" }] });
      break;
    case "stop-steps": await steps({ stop: true }); break;
    case "toggle-measurements": state.showMeasurements = !state.showMeasurements; render(); break;
    case "toggle-numbers": state.showNumbers = !state.showNumbers; render(); break;
    case "clear-recorded":
      if (!(await ask({ title: "Empty the book of this training?", text: "The measurements of this head and model are taken out of the book on this PC. The weights on the nodes stay as they are: what the nodes learned is still there, only its record is gone.", ok: "Empty the book", danger: true }))) return;
      await attempt(async () => {
        const cleared = await api("/api/recorded/clear", { profile: state.profile });
        if (state.check) state.check.recorded = cleared.recorded;
        if (state.live?.open) state.live.recorded = cleared.recorded;
        render();
      });
      break;
    case "collect": await collect(); break;
    case "use-weights": {
      const meta = await api(`/api/models/${target.dataset.id}`).catch(() => null);
      if (meta) { profile.model = { id: meta.id, name: meta.name }; changed(); }
      break;
    }
    case "flash-weights":
      if (deployBlocked().flash) return banner(deployBlocked().flash);
      if (!(await ask({ title: "Flash the nodes with these weights?", text: "Every node is built with these weights and flashed over its USB port or debug probe. The nodes then start from them, and save them where they can.", ok: "Build and flash", danger: true }))) return;
      await startDeploy({ build_only: false, confirm: true, model: target.dataset.id });
      break;
    default:
  }
});

document.addEventListener("change", async (event) => {
  const target = event.target;
  const profile = state.profile;
  if (!profile) return;
  if (target.id === "profile-file") {
    const file = target.files[0];
    if (!file) return;
    await attempt(async () => {
      const checked = await api("/api/check", { profile: JSON.parse(await file.text()) });
      setProfile(checked.profile, null, true);
    });
    target.value = "";
    return;
  }
  if (state.define && target.dataset.define) { // the seed
    state.define[target.dataset.define] = target.value;
    refreshPreview();
    return;
  }
  if (state.define && target.dataset.layer !== undefined && target.dataset.key) { // a setting of a layer
    const layer = state.define.layers[Number(target.dataset.layer)];
    if (layer) layer[target.dataset.key] = target.type === "checkbox" ? target.checked : Number(target.value);
    refreshPreview();
    return;
  }
  if (state.define && target.dataset.action === "layer-type") { // another type: its own settings, the units kept
    const index = Number(target.dataset.layer);
    const old = state.define.layers[index];
    const fresh = { ...state.server.layer_defaults[target.value] };
    if ("units" in fresh && old && "units" in old) fresh.units = Math.min(old.units, target.value === "Linear" ? 4096 : 512);
    state.define.layers[index] = fresh;
    refreshPreview();
    render();
    return;
  }
  if (target.dataset.field) {
    const value = target.type === "checkbox" ? target.checked : target.type === "number" ? Number(target.value) : target.value;
    setPath(target.dataset.field, value);
    return changed();
  }
  const index = Number(target.dataset.index);
  switch (target.dataset.action) {
    case "add-source": {
      const entry = board(target.value);
      if (entry) profile.sources.push({ board: entry.name, kind: entry.board, channels: entry.sensors.flatMap((sensor) => sensor.channels.map((channel) => channel.name)) });
      return changed();
    }
    case "toggle-sensor": {
      const sensor = board(profile.sources[index].board).sensors.find((item) => item.id === target.dataset.sensor);
      const names = sensor.channels.map((channel) => channel.name);
      const rest = profile.sources[index].channels.filter((name) => !names.includes(name));
      profile.sources[index].channels = target.checked ? [...rest, ...names] : rest;
      return changed();
    }
    case "toggle-channel": {
      const channels = profile.sources[index].channels.filter((name) => name !== target.dataset.channel);
      if (target.checked) channels.push(target.dataset.channel);
      profile.sources[index].channels = channels;
      return changed();
    }
    case "class-name": profile.classes[index] = target.value.trim() || `Klasse ${index}`; return changed();
    case "choose-model": if (target.value) await useModel(await api(`/api/models/${target.value}`)); return undefined;
    case "import-model": if (target.value) await attempt(async () => useModel(await api("/api/models/import", { path: target.value }))); return undefined;
    case "add-node": if (target.value) await addNode(target.value); return undefined;
    case "node-last": {
      const cut = Number(target.value);
      profile.nodes[index].last = cut;
      if (profile.nodes[index + 1]) {
        profile.nodes[index + 1].first = cut;
        for (let next = index + 1; next < profile.nodes.length; next += 1) {
          if (profile.nodes[next].last <= profile.nodes[next].first) profile.nodes[next].last = profile.nodes[next].first + 1;
          if (profile.nodes[next + 1]) profile.nodes[next + 1].first = profile.nodes[next].last;
        }
        profile.nodes[profile.nodes.length - 1].last = state.model.description.layers.length;
      }
      return changed();
    }
    case "toggle-sink": {
      const entry = board(target.dataset.board);
      profile.sinks = profile.sinks.filter((sink) => sink.board !== entry.name);
      if (target.checked) profile.sinks.push({ board: entry.name, kind: entry.board });
      return changed();
    }
    case "deploy-option": state.deployOptions[target.dataset.option] = target.checked; return render();
    case "teach-stream": state.teachStream = target.value; return render();
    default: return undefined;
  }
});

document.addEventListener("keydown", (event) => {
  if ((event.ctrlKey || event.metaKey) && event.key === "s") {
    event.preventDefault();
    saveProfile(false);
  }
});
window.addEventListener("beforeunload", (event) => { if (state.dirty) event.preventDefault(); });

// --- What changes by itself -------------------------------------------------------------------------

const DEPLOY_OVER = ["done", "built", "failed", "stopped", "lost"];

// The first picture: the boards and an empty profile as soon as the server said what there is, then
// the models, the profiles and the last run side by side, then the first shipped profile with its check.
async function start() {
  try {
    state.server = await api("/api/state");
    reachable();
    if (state.server.deploy) state.deploy = state.server.deploy;
    state.profile = JSON.parse(JSON.stringify(state.server.defaults));
    render();
    const [, listing, runs] = await Promise.all([loadModels(), api("/api/profiles").catch(() => ({ examples: [], saved: [] })), api("/api/deploys").catch(() => [])]);
    const first = listing.examples.find((entry) => !entry.error);
    const last = runs.length && !state.deploy ? api(`/api/deploys/${runs[0].id}`).catch(() => null) : null;
    if (first) await openProfile(first.file, true);
    else setProfile(JSON.parse(JSON.stringify(state.server.defaults)), null, false);
    clearTimeout(checkTimer);
    runCheck(); // at once, not after the pause that follows a change
    if (last) state.deploy = state.deploy || (await last);
    render();
  } catch (error) {
    unreachable(error);
    setTimeout(start, 3000);
  }
}

async function pollState() {
  if (!state.server || !state.profile || document.hidden) return; // a page nobody looks at asks nothing
  try {
    const fresh = await api("/api/state");
    reachable();
    state.server = fresh;
    if (fresh.deploy) state.deploy = fresh.deploy;
    else if (state.deploy && !DEPLOY_OVER.includes(state.deploy.phase)) state.deploy = await api(`/api/deploys/${state.deploy.id}`);
    render();
  } catch (error) {
    unreachable(error);
  }
}

let liveBusy = false;
async function pollLive(now = false) {
  if (!state.liveOpen || liveBusy || (document.hidden && !now)) return; // `now`: asked for by something the user did
  liveBusy = true; // one question at a time: an answer that takes long is not asked for again meanwhile
  try {
    state.live = await api("/api/live");
    if (!state.live.open) state.liveOpen = false;
  } catch (error) { /* the next poll tries again */ }
  liveBusy = false;
  render();
}

buildSections();
start();
setInterval(pollState, 3000);
setInterval(() => pollLive(), 500); // the head sends a window about twice a second
setInterval(() => { if (state.profile && state.server && !document.hidden) runCheck(); }, 6000); // boards come and go: that changes the checks and what can be flashed
document.addEventListener("visibilitychange", () => { if (!document.hidden) { pollState(); pollLive(true); } }); // back in view: what happened meanwhile
