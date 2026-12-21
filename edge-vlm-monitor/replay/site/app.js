"use strict";
// Plain static replay: fetches data/clips.json and data/summary.json (relative paths), no external requests.
const NOT_RUN = "not yet run";
const KINDS = {
  edge: "edge — small model on the Pi decided",
  escalated: "escalated — the laptop GPU model decided",
  unverified: "unverified — escalation failed or timed out, alerted anyway",
  overflow: "overflow — queue full, alerted without verification",
};
const COLORS = { edge: "#1b7f4c", escalated: "#1f5fbf", unverified: "#b26a00", overflow: "#8a2be2" };
const DASH = { edge: [], escalated: [10, 4], unverified: [3, 3], overflow: [14, 4, 3, 4] };

let clips = [], summary = {}, current = null, selected = null;
const $ = (id) => document.getElementById(id);

function el(tag, attrs, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (k === "class") e.className = v; else if (k === "text") e.textContent = v; else e.setAttribute(k, v);
  }
  for (const kid of kids) e.append(kid);
  return e;
}
const fmtMs = (x) => (typeof x === "number" ? x.toFixed(0) + " ms" : NOT_RUN);
const fmtTime = (t) => `${Math.floor(t / 60)}:${(t % 60).toFixed(1).padStart(4, "0")}`;
const conf = (c) => (typeof c === "number" ? c.toFixed(2) : "none reported");

function fmtCell(c) {
  if (!c || typeof c === "string") return NOT_RUN;
  if (c.status && c.status !== "ok") return c.text || NOT_RUN;
  if (c.value == null) return `undefined (n=${c.n}, pos=${c.pos})`;
  const ci = c.ci ? `[${c.ci[0].toFixed(2)}, ${c.ci[1].toFixed(2)}]` : "[CI undefined]";
  return `${c.value.toFixed(2)} ${ci} (n=${c.n}, pos=${c.pos})`;
}
function hostLine(hosts, want) {
  if (!Array.isArray(hosts)) return NOT_RUN;
  const pick = hosts.filter((h) => (h.machine === "aarch64") === want);
  return pick.length ? pick.map((h) => `${h.node} (${h.cpu}, ${h.machine})`).join("; ") : NOT_RUN;
}

function renderAbout() {
  const s = summary, box = $("about");
  box.replaceChildren(el("h2", { text: "About these numbers" }));
  const rows = [
    ["Cascade per-event F1", fmtCell(s.cascade_per_event_f1)],
    ["Escalation rate", typeof s.escalation_rate === "number" ? s.escalation_rate.toFixed(2) : NOT_RUN],
    ["Pi p50 latency", fmtMs(s.pi_p50_latency_ms)],
    ["Pi host", hostLine(s.hosts, true)],
    ["Laptop host", hostLine(s.hosts, false)],
  ];
  const dl = el("dl");
  for (const [k, v] of rows) dl.append(el("dt", { text: k }), el("dd", { text: v }));
  const t = s.small_test_set;
  const caveat = typeof t === "object" && t
    ? `Small test set: ${t.n_gt_events} ground-truth events in ${t.n_scenes} scenes (${t.n_candidates} labelled candidates). Intervals are wide; read these as indications, not benchmarks.`
    : `Small test set: counts ${NOT_RUN}. Intervals will be wide; read results as indications, not benchmarks.`;
  box.append(dl, el("p", { text: caveat }));
  box.append(el("p", { text: `${s.n_clips} clips, ${s.n_clips_with_video} with footage; ${s.n_events} events, ${s.n_alerts} alerts. Generated ${s.generated_at}.` }));
  if ((s.assumed_fps_clips || []).length) box.append(el("p", { class: "warn", text: `Frame rate assumed (30 fps) for: ${s.assumed_fps_clips.join(", ")}; times on these clips are approximate.` }));
  box.append(s.video_url ? el("p", {}, el("a", { href: s.video_url, text: "Recorded video of the Pi run" })) : el("p", { text: "Recorded video: video coming soon." }));
}

function renderList() {
  const ul = $("clip-list");
  ul.replaceChildren();
  for (const c of clips) {
    const alerts = c.events.filter((e) => e.alert).length;
    const b = el("button", { class: "clip-btn", type: "button", "data-clip": c.id },
      el("span", { text: c.id }),
      el("small", { text: `${c.dataset} · ${alerts} alert${alerts === 1 ? "" : "s"}` }),
      el("small", { text: c.video ? "footage" : "footage not redistributable — results only" }));
    b.addEventListener("click", () => openClip(c.id));
    ul.append(el("li", {}, b));
  }
}

function renderLegend() {
  const ul = $("legend");
  ul.replaceChildren();
  for (const [k, text] of Object.entries(KINDS)) ul.append(el("li", {}, el("span", { class: `swatch ${k}`, "aria-hidden": "true" }), el("span", { text })));
}

function setHash() {
  const h = current ? `#clip=${encodeURIComponent(current.id)}` + (selected != null ? `&event=${selected}` : "") : "";
  history.replaceState(null, "", location.pathname + location.search + h);
}

function openClip(id, eventIdx) {
  current = clips.find((c) => c.id === id) || null;
  selected = null;
  for (const b of document.querySelectorAll(".clip-btn")) b.setAttribute("aria-current", String(b.dataset.clip === id));
  $("notice").hidden = true;
  $("viewer").hidden = $("table-view").hidden = true;
  clearDetail();
  if (!current) return;
  if (current.video) {
    $("viewer").hidden = false;
    $("clip-title").textContent = `${current.id} (${current.dataset})`;
    $("citation").textContent = `Source: ${current.citation}`;
    const v = $("video");
    v.src = current.video;
    renderTimeline();
    v.onloadedmetadata = () => { renderTimeline(); sizeOverlay(); draw(); };
  } else {
    $("table-view").hidden = false;
    $("table-title").textContent = `${current.id} (${current.dataset})`;
    $("table-citation").textContent = `Source: ${current.citation}`;
    renderTable();
  }
  if (eventIdx != null && current.events[eventIdx]) select(eventIdx, true);
  else setHash();
}

function renderTable() {
  const t = $("events-table");
  t.replaceChildren(el("tr", {}, ...["time", "decided by", "alert", "edge", "GPU"].map((h) => el("th", { text: h }))));
  current.events.forEach((e, i) => {
    const tr = el("tr", { tabindex: "0" },
      el("td", { text: fmtTime(e.t) }), el("td", { text: e.decided_by }), el("td", { text: e.alert ? "yes" : "no" }),
      el("td", { text: verdictShort(e.edge) }), el("td", { text: verdictShort(e.gpu) }));
    tr.addEventListener("click", () => select(i));
    t.append(tr);
  });
}
const verdictShort = (v) => (v ? `${v.abandoned ? "abandoned" : "not abandoned"} (conf ${conf(v.confidence)})` : "—");

function duration() {
  const v = $("video");
  const d = isFinite(v.duration) && v.duration > 0 ? v.duration : 0;
  const last = Math.max(...current.events.map((e) => e.t - current.video_offset_s), 1);
  return d || last + 5;
}

function renderTimeline() {
  const tl = $("timeline");
  tl.replaceChildren();
  const d = duration();
  current.events.forEach((e, i) => {
    const pos = Math.min(100, Math.max(0, ((e.t - current.video_offset_s) / d) * 100));
    const b = el("button", { type: "button", class: `marker ${e.decided_by}${e.alert ? "" : " noalert"}`, style: `left:${pos}%`,
      "aria-pressed": String(selected === i),
      "aria-label": `${e.decided_by} ${e.alert ? "alert" : "no alert"} at ${fmtTime(e.t)}`, title: `${e.decided_by} at ${fmtTime(e.t)}` },
      el("span", { text: String(i + 1) }));
    b.addEventListener("click", () => select(i, true));
    tl.append(b);
  });
}

function sizeOverlay() {
  const v = $("video"), c = $("overlay");
  c.width = v.clientWidth; c.height = v.clientHeight;
  c.style.width = v.clientWidth + "px"; c.style.height = v.clientHeight + "px";
}

function draw() {
  const c = $("overlay"), g = c.getContext("2d");
  g.clearRect(0, 0, c.width, c.height);
  if (!current || !current.video || !current.frame_w) return;
  const sx = c.width / current.frame_w, sy = c.height / current.frame_h;
  const now = $("video").currentTime + current.video_offset_s;
  current.events.forEach((e, i) => {
    const live = now >= e.t - 0.5 && now <= e.t + 5;
    if (!live && selected !== i) return;
    g.strokeStyle = COLORS[e.decided_by]; g.lineWidth = selected === i ? 4 : 2.5; g.setLineDash(DASH[e.decided_by]);
    g.strokeRect(e.box.x * sx, e.box.y * sy, e.box.w * sx, e.box.h * sy);
    g.setLineDash([]);
    g.font = "bold 12px system-ui, sans-serif";
    const label = `${i + 1} ${e.decided_by}`, lx = e.box.x * sx, ly = Math.max(15, e.box.y * sy - 3);
    g.fillStyle = "rgba(255,255,255,0.9)"; g.fillRect(lx, ly - 13, g.measureText(label).width + 6, 16);
    g.fillStyle = COLORS[e.decided_by]; g.fillText(label, lx + 3, ly);
  });
}

function select(i, seek) {
  selected = i;
  const e = current.events[i];
  if (current.video && seek) {
    const v = $("video");
    v.currentTime = Math.max(0, e.t - current.video_offset_s);
    renderTimeline();
    draw();
  }
  showDetail(e, i);
  setHash();
}

function clearDetail() { $("detail-body").hidden = true; $("detail-empty").hidden = false; }

function verdictBlock(title, v) {
  const frag = document.createDocumentFragment();
  frag.append(el("h3", { text: title }));
  if (!v) { frag.append(el("p", { text: "not consulted" })); return frag; }
  const dl = el("dl");
  const rows = [["answer", v.abandoned ? "abandoned" : "not abandoned"], ["confidence", conf(v.confidence)],
    ["description", v.description], ["model", v.model], ["latency", fmtMs(v.latency_ms)]];
  for (const [k, val] of rows) dl.append(el("dt", { text: k }), el("dd", { text: val }));
  frag.append(dl);
  return frag;
}

function showDetail(e, i) {
  $("detail-empty").hidden = true;
  const b = $("detail-body");
  b.hidden = false;
  b.replaceChildren(
    el("p", {}, el("span", { class: `tag ${e.decided_by}`, text: e.decided_by }), document.createTextNode(` ${e.alert ? "alert" : "no alert"} · event ${i + 1} at ${fmtTime(e.t)}`)),
    el("p", { class: "note", text: KINDS[e.decided_by] }));
  if (e.crop) b.append(el("img", { src: e.crop, alt: `Crop of the candidate object, event ${i + 1}`, width: "128" }));
  else b.append(el("p", { class: "note", text: "crop not available" }));
  b.append(verdictBlock("Edge verdict", e.edge), verdictBlock("GPU verdict", e.gpu));
  b.append(el("h3", { text: "Timings" }));
  const dl = el("dl"), tm = Object.entries(e.timings || {});
  if (!tm.length) dl.append(el("dt", { text: "none recorded" }), el("dd", { text: "" }));
  for (const [k, val] of tm) dl.append(el("dt", { text: k }), el("dd", { text: typeof val === "number" ? val.toFixed(1) : String(val) }));
  b.append(dl);
}

function pickEvent(ev) {
  if (!current || !current.video || !current.frame_w) return;
  const c = $("overlay"), r = c.getBoundingClientRect();
  const x = ((ev.clientX - r.left) / r.width) * current.frame_w, y = ((ev.clientY - r.top) / r.height) * current.frame_h;
  const now = $("video").currentTime + current.video_offset_s;
  const hit = current.events.findIndex((e) => now >= e.t - 0.5 && now <= e.t + 5 && x >= e.box.x && x <= e.box.x + e.box.w && y >= e.box.y && y <= e.box.y + e.box.h);
  if (hit >= 0) select(hit);
}

async function load() {
  try {
    const [c, s] = await Promise.all([fetch("data/clips.json"), fetch("data/summary.json")]);
    if (!c.ok || !s.ok) throw new Error(`HTTP ${c.status}/${s.status}`);
    clips = await c.json(); summary = await s.json();
  } catch (err) {
    $("notice").textContent = `No replay data found (${err.message}). Build it with: edgewatch replay --out replay/site`;
    return;
  }
  renderAbout(); renderList(); renderLegend();
  $("about-btn").addEventListener("click", () => {
    const open = $("about").hidden;
    $("about").hidden = !open;
    $("about-btn").setAttribute("aria-expanded", String(open));
  });
  const v = $("video");
  v.addEventListener("timeupdate", draw); v.addEventListener("seeked", draw); v.addEventListener("pause", draw);
  window.addEventListener("resize", () => { sizeOverlay(); draw(); });
  $("player").addEventListener("click", pickEvent);
  const hash = new URLSearchParams(location.hash.slice(1));
  const first = clips.find((c) => c.video) || clips[0];
  const id = hash.get("clip") || (first && first.id);
  $("notice").textContent = clips.length ? "" : "No clips in the data.";
  if (hash.has("about")) { $("about").hidden = false; $("about-btn").setAttribute("aria-expanded", "true"); }
  if (id) openClip(id, hash.has("event") ? Number(hash.get("event")) : null);
}
load();
