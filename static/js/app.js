/* SensorField frontend: all data comes from the Flask backend (app.py). */
const $ = id => document.getElementById(id);
const AI = "#3dffb5", LE = "#ff7a3d", CY = "#5ad1ff";
const WORLD_W = 200, WORLD_H = 265, SINK = [100, 250];
let layout, sim, frame = 0, playing = false, lastT = 0, nFrames = 0;
const views = { ai: { cv: $("cvAi"), accent: AI }, le: { cv: $("cvLe"), accent: LE } };

const j = async u => { const r = await fetch(u); if (!r.ok) throw new Error(u); return r.json(); };
const dpr = () => Math.min(window.devicePixelRatio || 1, 2);
function fit(cv) {
  const d = dpr(), w = Math.round(cv.clientWidth * d), h = Math.round(cv.clientHeight * d);
  if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; }
  return cv.getContext("2d");
}
const hue = c => (c * 47 + 150) % 360;

/* ---------- network canvas ---------- */
function toScreen(cv, x, y) {
  const m = 12 * dpr(), s = Math.min((cv.width - 2 * m) / WORLD_W, (cv.height - 2 * m) / WORLD_H);
  return [m + x * s, m + (WORLD_H - y) * s];
}
function drawNet(key) {
  const v = views[key], net = sim[key === "le" ? "leach" : key], cv = v.cv, ctx = fit(cv), d = dpr();
  const f = net.frames[Math.min(Math.floor(frame), net.frames.length - 1)];
  v.f = f;
  ctx.clearRect(0, 0, cv.width, cv.height);
  // field border
  const a = toScreen(cv, 0, 0), b = toScreen(cv, WORLD_W, 0);
  ctx.strokeStyle = "rgba(120,160,255,.18)"; ctx.setLineDash([4 * d, 6 * d]);
  const top = toScreen(cv, 0, 200);
  ctx.strokeRect(a[0], top[1], b[0] - a[0], a[1] - top[1]); ctx.setLineDash([]);
  const hp = f.h.map(i => toScreen(cv, layout.nodes[i][0], layout.nodes[i][1]));
  // member -> head links
  ctx.lineWidth = d * .6;
  layout.nodes.forEach((p, i) => {
    const c = f.c[i];
    if (c < 0 || f.e[i] <= 0 || f.h[c] === i) return;
    const s = toScreen(cv, p[0], p[1]);
    ctx.strokeStyle = `hsla(${hue(c)},80%,60%,.13)`;
    ctx.beginPath(); ctx.moveTo(s[0], s[1]); ctx.lineTo(hp[c][0], hp[c][1]); ctx.stroke();
  });
  // head -> sink / relay links
  const sk = toScreen(cv, SINK[0], SINK[1]);
  ctx.strokeStyle = v.accent; ctx.globalAlpha = .75; ctx.lineWidth = 1.4 * d;
  f.l.forEach(([p, q]) => {
    const s = toScreen(cv, layout.nodes[p][0], layout.nodes[p][1]);
    const t = q < 0 ? sk : toScreen(cv, layout.nodes[q][0], layout.nodes[q][1]);
    ctx.beginPath(); ctx.moveTo(s[0], s[1]); ctx.lineTo(t[0], t[1]); ctx.stroke();
  });
  ctx.globalAlpha = 1;
  // sensors
  layout.nodes.forEach((p, i) => {
    const s = toScreen(cv, p[0], p[1]), e = f.e[i];
    if (e <= 0) { ctx.fillStyle = "rgba(90,100,125,.55)"; ctx.fillRect(s[0] - d, s[1] - d, 2 * d, 2 * d); return; }
    ctx.fillStyle = `hsla(${hue(f.c[i])},85%,${42 + e * .2}%,${.35 + .65 * e / 100})`;
    ctx.beginPath(); ctx.arc(s[0], s[1], 2.3 * d, 0, 7); ctx.fill();
  });
  // heads
  ctx.shadowBlur = 12 * d; ctx.shadowColor = "#fff"; ctx.fillStyle = "#fff";
  hp.forEach(s => { ctx.beginPath(); ctx.arc(s[0], s[1], 4 * d, 0, 7); ctx.fill(); });
  // sink
  ctx.shadowColor = v.accent; ctx.fillStyle = v.accent; ctx.shadowBlur = 18 * d;
  ctx.beginPath(); ctx.moveTo(sk[0], sk[1] - 8 * d); ctx.lineTo(sk[0] + 8 * d, sk[1]); ctx.lineTo(sk[0], sk[1] + 8 * d); ctx.lineTo(sk[0] - 8 * d, sk[1]); ctx.fill();
  ctx.shadowBlur = 0; ctx.font = `${10 * d}px monospace`; ctx.fillStyle = "#9fb0d6";
  ctx.fillText("SINK", sk[0] + 12 * d, sk[1] + 4 * d);
}

/* ---------- charts ---------- */
function chart(cv, series, o) {
  const ctx = fit(cv), d = dpr(), W = cv.width, H = cv.height, pl = 38 * d, pb = 22 * d, pt = 8 * d, pr = 10 * d;
  ctx.clearRect(0, 0, W, H); ctx.font = `${10 * d}px monospace`;
  const X = x => pl + x / o.xmax * (W - pl - pr), Y = y => H - pb - y / o.ymax * (H - pb - pt);
  ctx.strokeStyle = "rgba(120,160,255,.14)"; ctx.fillStyle = "#7e8db0"; ctx.lineWidth = d;
  for (let i = 0; i <= 4; i++) {
    const y = Y(o.ymax * i / 4); ctx.beginPath(); ctx.moveTo(pl, y); ctx.lineTo(W - pr, y); ctx.stroke();
    ctx.fillText(Math.round(o.ymax * i / 4), 4 * d, y + 3 * d);
  }
  for (let i = 0; i <= 5; i++) ctx.fillText(Math.round(o.xmax * i / 5), X(o.xmax * i / 5) - 8 * d, H - 6 * d);
  series.forEach(s => {
    ctx.strokeStyle = s.color; ctx.lineWidth = 2 * d; ctx.shadowColor = s.color; ctx.shadowBlur = 8 * d;
    ctx.beginPath();
    s.xs.forEach((x, i) => i ? ctx.lineTo(X(x), Y(s.ys[i])) : ctx.moveTo(X(x), Y(s.ys[i])));
    ctx.stroke(); ctx.shadowBlur = 0;
    if (s.dots) { ctx.fillStyle = s.color; s.xs.forEach((x, i) => { ctx.beginPath(); ctx.arc(X(x), Y(s.ys[i]), 3.5 * d, 0, 7); ctx.fill(); }); }
  });
  if (o.play != null) {
    ctx.strokeStyle = "rgba(255,255,255,.55)"; ctx.setLineDash([3 * d, 4 * d]); ctx.lineWidth = d;
    ctx.beginPath(); ctx.moveTo(X(o.play), pt); ctx.lineTo(X(o.play), H - pb); ctx.stroke(); ctx.setLineDash([]);
  }
}
const line = (arr, color) => ({ xs: arr.map((_, i) => i + 1), ys: arr, color });
function drawCharts() {
  const xmax = Math.max(sim.ai.last, sim.leach.last), play = (Math.floor(frame) + 1) * 10;
  const ext = a => a.concat([0]);        // drop to zero when the network ends
  chart($("ch1"), [line(ext(sim.leach.alive), LE), line(ext(sim.ai.alive), AI)], { xmax, ymax: 500, play });
  chart($("ch2"), [line(ext(sim.leach.energy), LE), line(ext(sim.ai.energy), AI)], { xmax, ymax: 100, play });
}

/* ---------- HUD ---------- */
function updateHud() {
  [["ai", "a"], ["le", "l"]].forEach(([k, p]) => {
    const net = sim[k === "ai" ? "ai" : "leach"], f = net.frames[Math.min(Math.floor(frame), net.frames.length - 1)];
    $(p + "A").textContent = f.e.filter(e => e > 0).length;
    $(p + "E").textContent = Math.round(f.e.reduce((s, e) => s + e, 0) / f.e.length) + "%";
    $(p + "H").textContent = f.h.length;
  });
  $("rv").textContent = "round " + (Math.floor(frame) + 1) * 10;
  $("scrub").value = Math.floor(frame);
}
function render() { drawNet("ai"); drawNet("le"); drawCharts(); updateHud(); }

/* ---------- animation loop ---------- */
function tick(t) {
  if (playing) {
    frame += (t - lastT) / 1000 * 5 * (+$("speed").value);
    if (frame >= nFrames - 1) { frame = nFrames - 1; setPlaying(false); }
    render();
  }
  lastT = t; requestAnimationFrame(tick);
}
function setPlaying(p) {
  playing = p; $("play").textContent = p ? "Pause" : (frame >= nFrames - 1 ? "Replay" : "Run");
}

/* ---------- results table + verdict ---------- */
function results() {
  const { ai, leach } = sim, row = (n, c) =>
    `<tr><td><b style="color:${c}">${n.name}</b></td><td>${n.first}</td><td>${n.half}</td><td>${n.last}</td><td>${n.delivered.at(-1).toLocaleString()}</td></tr>`;
  $("tbl").innerHTML = row(ai, AI) + row(leach, LE);
  $("verdict").textContent = `The AI framework keeps all sensors alive ${ai.first - leach.first} rounds longer (${(ai.first / leach.first).toFixed(1)}x) and delivers ${(ai.delivered.at(-1) / leach.delivered.at(-1)).toFixed(1)}x more readings.`;
}

/* ---------- hover tooltip ---------- */
Object.entries(views).forEach(([k, v]) => {
  v.cv.addEventListener("mousemove", ev => {
    if (!sim || !v.f) return;
    const r = v.cv.getBoundingClientRect(), d = dpr(), mx = (ev.clientX - r.left) * d, my = (ev.clientY - r.top) * d;
    let best = -1, bd = (12 * d) ** 2;
    layout.nodes.forEach((p, i) => { const s = toScreen(v.cv, p[0], p[1]), q = (s[0] - mx) ** 2 + (s[1] - my) ** 2; if (q < bd) { bd = q; best = i; } });
    const tip = $("tip");
    if (best < 0) { tip.style.display = "none"; return; }
    const e = v.f.e[best], role = e <= 0 ? "dead" : v.f.h.includes(best) ? "CLUSTER HEAD" : "member of cluster " + v.f.c[best];
    tip.innerHTML = `Sensor ${best} &middot; ${role}<br>Battery ${e}%`;
    tip.style.display = "block"; tip.style.left = ev.clientX + 14 + "px"; tip.style.top = ev.clientY + 14 + "px";
  });
  v.cv.addEventListener("mouseleave", () => $("tip").style.display = "none");
});

/* ---------- data / ML section ---------- */
function drawDataset(ds) {
  const s = ds.snapshots;
  chart($("ch3"), [{ xs: s.map(r => r.round), ys: s.map(r => r.alive), color: CY, dots: true }], { xmax: 1150, ymax: 500 });
  const kp = [[ds.nodes, "sensors"], [ds.rows.toLocaleString(), "dataset rows"], [s.length, "snapshots"], [ds.lifetime_rounds, "rounds recorded"]];
  $("kpis").innerHTML = kp.map(([a, b]) => `<div class="kpi"><b>${a}</b><span>${b}</span></div>`).join("");
}
function drawModel(m) {
  const names = { residual_energy_J: "residual energy", ch_history_load: "times as head", dist_to_bs_m: "distance to sink", neighbor_density: "neighbour density", x_m: "x position", y_m: "y position" };
  $("bars").innerHTML = m.importance.map(r => `<div class="bar"><span>${names[r.feature]}</span><div><i style="width:${r.value}%"></i></div><span>${r.value}%</span></div>`).join("");
  $("mlnote").textContent = `Trained on ${m.samples.toLocaleString()} sensor snapshots. Test accuracy ${m.accuracy}%, AUC ${m.auc}. Battery level dominates, which supports giving it the largest weight (50%) in the head-election score.`;
  $("kpis").insertAdjacentHTML("beforeend", `<div class="kpi"><b>${m.accuracy}%</b><span>ML test accuracy</span></div>`);
}

/* ---------- boot ---------- */
async function loadSim() {
  const st = $("status"); st.className = "pill"; st.lastElementChild.textContent = "simulating…";
  setPlaying(false);
  sim = await j("/api/simulate?k=" + $("k").value);
  nFrames = Math.max(sim.ai.frames.length, sim.leach.frames.length);
  $("scrub").max = nFrames - 1; frame = 0; setPlaying(false);
  results(); render();
  st.className = "pill ok"; st.lastElementChild.textContent = "backend online";
}
let deb;
$("k").oninput = e => { $("kv").textContent = e.target.value; clearTimeout(deb); deb = setTimeout(loadSim, 500); };
$("speed").oninput = e => $("sv").textContent = e.target.value + "x";
$("scrub").oninput = e => { frame = +e.target.value; render(); setPlaying(playing); };
$("play").onclick = () => { if (!playing && frame >= nFrames - 1) frame = 0; setPlaying(!playing); };
$("reset").onclick = () => { frame = 0; setPlaying(false); render(); };
addEventListener("resize", () => sim && render());

(async () => {
  try {
    layout = await j("/api/layout");
    const [ds, m] = await Promise.all([j("/api/dataset"), j("/api/model")]);
    drawDataset(ds); drawModel(m);
    await loadSim();
  } catch (e) { const st = $("status"); st.lastElementChild.textContent = "backend offline: run python app.py"; console.error(e); }
  requestAnimationFrame(tick);
})();
