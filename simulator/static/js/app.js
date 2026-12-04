/**
 * AMTEAD EVCI Security Console - client controller.
 * Receives live inference telemetry over WebSocket; all controls go through POST /api/control.
 */

const GROUP_ORDER = ['level', 'spread', 'shape', 'dynamics', 'spectral', 'ratio'];
// Display names follow the paper (Sec. III-F): THROTTLE x% removes x% of requests, BLOCK admits 10%.
const TIER_LABEL = {
  ALLOW: 'ALLOW', THROTTLE_75: 'THROTTLE 25%', THROTTLE_50: 'THROTTLE 50%', THROTTLE_25: 'THROTTLE 75%', RESTRICT_10: 'BLOCK',
};
const TIER_COLOR_VAR = {
  ALLOW: '--allow', THROTTLE_75: '--monitor', THROTTLE_50: '--throttle25', THROTTLE_25: '--throttle75', RESTRICT_10: '--block',
};
const MAX_LOG_ROWS = 300;
const Z_BAR_MAX = 10;

const $ = id => document.getElementById(id);

// One playback session per browser tab (kept across reloads of the same tab).
const CLIENT_ID = (() => {
  let id = sessionStorage.getItem('amtead-client');
  if (!id) {
    id = (crypto.randomUUID ? crypto.randomUUID() : `${Date.now()}-${Math.random()}`).replace(/[^a-zA-Z0-9-]/g, '');
    sessionStorage.setItem('amtead-client', id);
  }
  return id;
})();

const ui = {
  config: null,
  control: { is_running: false, speed: 1, filter: 'ALL' },
  sparks: {},
  trend: null,
  stats: null,
  hostLabel: {},
};

document.addEventListener('DOMContentLoaded', async () => {
  ui.sparks.cycles = new HpcSparkline($('sparkCycles'), '#4fb3b0');
  ui.sparks.instructions = new HpcSparkline($('sparkInstr'), '#8a7fd1');
  ui.sparks.branches = new HpcSparkline($('sparkBranch'), '#c9a227');
  ui.trend = new ScoreTrend($('trendChart'));

  bindControls();
  tickClock();
  setInterval(tickClock, 1000);

  await loadConfig();
  loadSequenceList();
  connect();
});

/* ---------------- Setup ---------------- */

async function loadConfig() {
  const cfg = await (await fetch('/api/config')).json();
  ui.config = cfg;
  const mc = cfg.model_config;
  cfg.stations.forEach(s => { ui.hostLabel[s.id] = s.label; });

  $('sysAlpha').textContent = `conformal, α = ${(mc.alpha * 100).toFixed(0)}% per host`;
  $('sysH').textContent = mc.cusum_h.toFixed(2);
  $('cusumHTick').textContent = `h = ${mc.cusum_h.toFixed(1)}`;
  $('cusumMaxTick').textContent = (2 * mc.cusum_h).toFixed(1);
  $('cusumFormula').textContent =
    `S_t = max(0, S_{t−1} + clip(z_t − τ_host, −5, 5) − ${mc.cusum_k}) · alarm when S_t > h = ${mc.cusum_h.toFixed(2)} (≤ 1 false alarm per hour on calibration data)`;

  // Speed segmented control
  $('speedGroup').innerHTML = cfg.speeds
    .map(s => `<button class="seg" role="radio" data-speed="${s}">${s}×</button>`).join('');
  $('speedGroup').querySelectorAll('.seg').forEach(btn =>
    btn.addEventListener('click', () => send('speed', btn.dataset.speed)));

  // Host filters
  const sel = $('filterSelect');
  cfg.stations.forEach(s => {
    const o = document.createElement('option');
    o.value = s.id;
    o.textContent = `Host ${s.label} (${s.role})`;
    sel.appendChild(o);
  });

  renderNodes(cfg.stations);
  renderTierLadder(cfg);
  renderFeatureGrid(cfg);
  renderMetricTable(cfg.benchmark);
  renderDistLegend();
  renderDistribution(null);

  const bm = cfg.benchmark;
  const lat = mc.latency || {};
  $('sbModel').textContent = `released model · ${mc.components.join(' + ')} · per-host scaling · no pickled code`;
  $('sbSplit').textContent = `${bm.n} held-out windows (${bm.normal_samples} normal / ${bm.attack_samples} attack) in ${bm.segments} segments`;
  $('sbNorm').textContent = lat.single_p50_ms ? `Offline latency p50 ${lat.single_p50_ms.toFixed(1)} ms · p99 ${lat.single_p99_ms.toFixed(1)} ms` : '';
}

async function loadSequenceList() {
  try {
    const list = await (await fetch('/api/sequences')).json();
    $('seqList').innerHTML = list
      .filter((_, i) => i % 5 === 0)
      .map(r => `<option value="${r.seq_id}">${r.true_label ? 'attack run' : 'normal run'} · ${TIER_LABEL[r.mitigation]}</option>`).join('');
  } catch (e) { console.error(e); }
}

function renderNodes(stations) {
  $('nodeList').innerHTML = stations.map(s => `
    <div class="node" id="node-${cssId(s.id)}">
      <div class="node-bar"></div>
      <div>
        <div class="node-name">${s.label} <span class="mono" style="color:var(--dim);font-size:11px">${s.id}</span></div>
        <div class="node-role">${s.role} · τ = ${s.threshold == null ? '--' : s.threshold.toFixed(2)}</div>
        <div class="node-stats" data-k="stats">0 windows · 0 over τ · 0 alarms</div>
      </div>
      <div class="node-right">
        <div class="node-tier" data-k="tier">STANDBY</div>
        <div class="node-score" data-k="score">--</div>
      </div>
    </div>`).join('');
}

function renderTierLadder(cfg) {
  $('tierLadder').innerHTML = cfg.tiers.map(t =>
    `<li data-tier="${t.id}"><i style="background:var(${TIER_COLOR_VAR[t.id]})"></i><b>${TIER_LABEL[t.id]}</b><span class="rng">${t.exceed}</span><span>${t.description}</span></li>`).join('');
}

function renderFeatureGrid(cfg) {
  const groups = {};
  cfg.feature_names.forEach((name, i) => {
    const g = cfg.feature_groups[i];
    (groups[g] = groups[g] || []).push({ name, i });
  });
  $('featureGrid').innerHTML = GROUP_ORDER.filter(g => groups[g]).map(g => `
    <div class="fcat">
      <h3>${cfg.group_labels[g] || g}<span>${groups[g].length}</span></h3>
      ${groups[g].map(f => `
        <div class="frow">
          <span class="fi">${String(f.i + 1).padStart(2, '0')}</span>
          <span class="fn" title="${f.name}">${f.name}</span>
          <span class="fv" id="fv${f.i}">--</span>
          <span class="fz" id="fz${f.i}">--</span>
          <span class="zbar"><i id="zb${f.i}"></i></span>
        </div>`).join('')}
    </div>`).join('');
}

const METRIC_ROWS = [
  ['False positive rate (target 1%)', 'false_positive_rate'],
  ['Attack windows over τ (TPR)', 'attack_recall'],
  ['Normal windows under τ (TNR)', 'normal_recall'],
  ['Precision', 'precision'],
  ['F1-score', 'f1'],
  ['Accuracy', 'accuracy'],
  ['CUSUM alarm share, normal', 'alarm_rate_normal'],
  ['CUSUM alarm share, attack', 'alarm_rate_attack'],
];

function renderMetricTable(bm) {
  const rows = METRIC_ROWS.map(([label, k]) =>
    `<tr><td>${label}</td><td id="ms-${k}">--</td><td class="ref">${(bm[k] * 100).toFixed(2)}%</td></tr>`);
  rows.push(`<tr><td>AUROC (fused score)</td><td>--</td><td class="ref">${bm.roc_auc.toFixed(3)}</td></tr>`);
  rows.push(`<tr><td>False alarms per hour, per host</td><td>--</td><td class="ref">${bm.fa_per_hour.toFixed(0)}</td></tr>`);
  rows.push(`<tr><td>Windows (normal / attack)</td><td id="ms-n">--</td><td class="ref">${bm.normal_samples} / ${bm.attack_samples}</td></tr>`);
  $('metricBody').innerHTML = rows.join('');
}

function renderDistLegend() {
  $('distLegend').innerHTML = Object.keys(TIER_LABEL)
    .map(t => `<span><i style="background:var(${TIER_COLOR_VAR[t]})"></i>${TIER_LABEL[t]}</span>`).join('');
}

function renderDistribution(session) {
  const bm = ui.config.benchmark.tiers_by_class;
  const tiers = Object.keys(TIER_LABEL);
  const stack = counts => {
    const tot = tiers.reduce((a, t) => a + (counts[t] || 0), 0);
    return tiers.map(t => {
      const c = counts[t] || 0;
      const pct = tot ? (100 * c) / tot : 0;
      return `<div class="${t}" style="flex-grow:${c}" title="${TIER_LABEL[t]}: ${c} (${pct.toFixed(1)}%)">${pct >= 9 ? pct.toFixed(0) + '%' : ''}</div>`;
    }).join('');
  };
  const block = (cls, title) => {
    const s = session ? session[cls] : {};
    const sTot = tiers.reduce((a, t) => a + (s[t] || 0), 0);
    const bTot = tiers.reduce((a, t) => a + bm[cls][t], 0);
    return `
      <div class="dist-class">
        <h3>${title}<span>session ${sTot} · all ${bTot}</span></h3>
        <div class="dist-row"><span>Session</span><div class="stack">${stack(s)}</div></div>
        <div class="dist-row"><span>All held-out</span><div class="stack">${stack(bm[cls])}</div></div>
        <table class="dist-table">
          <tr><th></th>${tiers.map(t => `<th>${TIER_LABEL[t].replace('THROTTLE ', 'THR ')}</th>`).join('')}</tr>
          <tr><td>Session</td>${tiers.map(t => `<td>${s[t] || 0}</td>`).join('')}</tr>
          <tr><td>All</td>${tiers.map(t => `<td>${bm[cls][t]}</td>`).join('')}</tr>
        </table>
      </div>`;
  };
  $('distBlock').innerHTML = block('normal', 'Normal runs') + block('attack', 'Attack runs');
}

/* ---------------- Transport ---------------- */

function connect() {
  const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
  const ws = new WebSocket(`${proto}//${location.host}/ws/telemetry?cid=${encodeURIComponent(CLIENT_ID)}`);
  ws.onopen = () => setLink(true);
  ws.onclose = () => { setLink(false); setTimeout(connect, 1500); };
  ws.onmessage = ev => {
    const msg = JSON.parse(ev.data);
    if (msg.control) applyControl(msg.control);
    if (msg.type === 'step') renderStep(msg);
    if (msg.type === 'evaluated') {
      renderStats(msg.stats);
      logSystem(`Stream evaluated: ${msg.stats.evaluated} windows · FPR ${msg.stats.false_positive_rate?.toFixed(2)}% · TPR ${msg.stats.attack_recall?.toFixed(2)}%`);
    }
  };
}

async function send(action, value = '') {
  try {
    const res = await fetch('/api/control', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ action, value: String(value), client: CLIENT_ID }),
    });
    return await res.json();
  } catch (e) {
    console.error('control failed', e);
    return null;
  }
}

function bindControls() {
  $('btnPlay').addEventListener('click', () => send('play'));
  $('btnPause').addEventListener('click', () => send('pause'));
  $('btnStep').addEventListener('click', () => send('step'));
  $('filterSelect').addEventListener('change', e => send('filter', e.target.value));
  $('btnJump').addEventListener('click', jump);
  $('jumpInput').addEventListener('keydown', e => { if (e.key === 'Enter') jump(); });
  $('btnReset').addEventListener('click', async () => {
    $('logBody').innerHTML = '';
    ui.trend.clear();
    await send('reset');
  });
  $('btnEvaluate').addEventListener('click', async () => {
    const btn = $('btnEvaluate');
    btn.disabled = true;
    btn.textContent = 'Evaluating…';
    await send('evaluate_all');
    btn.disabled = false;
    btn.textContent = 'Evaluate full stream';
  });
  $('alarmsOnly').addEventListener('change', applyLogFilter);

  document.addEventListener('keydown', e => {
    if (['INPUT', 'SELECT', 'TEXTAREA'].includes(e.target.tagName)) return;
    if (e.code === 'Space') { e.preventDefault(); send(ui.control.is_running ? 'pause' : 'play'); }
    if (e.code === 'ArrowRight') { e.preventDefault(); send('step'); }
  });
}

function jump() {
  const v = $('jumpInput').value.trim();
  if (v) send('jump', v);
}

function applyControl(c) {
  ui.control = c;
  $('btnPlay').classList.toggle('active', c.is_running);
  $('btnPause').classList.toggle('active', !c.is_running);
  $('speedGroup').querySelectorAll('.seg').forEach(b => {
    const on = Number(b.dataset.speed) === Number(c.speed);
    b.classList.toggle('active', on);
    b.setAttribute('aria-checked', on);
  });
  if ($('filterSelect').value !== c.filter) $('filterSelect').value = c.filter;
  if (c.progress) $('progressText').textContent = `Window ${Math.max(c.progress.position, 0)} / ${c.progress.total}`;
}

function setLink(up) {
  const el = $('linkState');
  el.className = `link-state ${up ? 'up' : 'down'}`;
  el.querySelector('b').textContent = up ? 'ONLINE' : 'RECONNECTING';
}

/* ---------------- Rendering ---------------- */

function renderStep(msg) {
  const r = msg.record;
  const tier = r.mitigation_action;
  const mc = ui.config.model_config;

  // Host tier chip
  const chip = $('plantState');
  chip.className = `state-chip ${tier}`;
  chip.textContent = TIER_LABEL[tier];

  // Active window
  $('winSeq').textContent = r.seq_id;
  $('winNode').textContent = `${r.station_label}`;
  $('winScenario').textContent = `${r.attack_type.replace(/_/g, ' ')} · ${r.gaussian === 'Gaussian_On' ? 'busy' : 'quiet'}`;
  $('winRange').textContent = `${r.start}–${r.window_idx - 1}`;
  setKv('winTruth', r.true_label ? 'Attack run' : 'Normal run', r.true_label ? 'is-attack' : 'is-normal');
  setKv('winPred', r.pred_label ? 'Over τ' : 'Under τ', r.pred_label ? 'is-attack' : 'is-normal');
  setKv('winOutcome', outcomeLabel(r), r.is_correct ? 'is-good' : 'is-bad');

  const sig = r.raw_signal;
  ui.sparks.cycles.setData(sig.cycles);
  ui.sparks.instructions.setData(sig.instructions);
  ui.sparks.branches.setData(sig.branches);
  $('hpcCyc').textContent = `μ ${fmt(mean(sig.cycles))}`;
  $('hpcIns').textContent = `μ ${fmt(mean(sig.instructions))}`;
  $('hpcBr').textContent = `μ ${fmt(mean(sig.branches))}`;

  // Admission tier and CUSUM
  $('tierDisplay').dataset.tier = tier;
  $('tierName').textContent = TIER_LABEL[tier];
  $('tierDesc').textContent = r.mitigation_reason;
  $('capacityVal').textContent = `${r.capacity_pct}%`;
  $('cusumVal').textContent = r.cusum.toFixed(3);
  const cf = $('cusumFill');
  cf.style.width = `${Math.min(100, (100 * r.cusum) / (2 * mc.cusum_h))}%`;
  cf.classList.toggle('alarm', r.alarm);
  const ac = $('alarmChip');
  ac.className = `alarm-chip ${r.alarm ? 'on' : ''}`;
  ac.textContent = r.alarm ? 'ALARM' : 'NO ALARM';
  document.querySelectorAll('#tierLadder li').forEach(li => li.classList.toggle('on', li.dataset.tier === tier));

  // Pipeline
  const L = r.stage_latency_ms;
  $('pvFeat').textContent = `${r.features.length} values`;
  $('pvScale').textContent = `max |x| ${Math.max(...r.scaled.map(Math.abs)).toFixed(2)}`;
  $('pvLof').textContent = `z = ${r.z.LOF.toFixed(3)}`;
  $('pvSeq').textContent = `|z| = ${r.z.SeqAE.toFixed(3)}`;
  $('pvFuse').textContent = `${r.score.toFixed(3)} ${r.score > r.threshold ? '>' : '≤'} τ ${r.threshold.toFixed(2)}`;
  $('plFeat').textContent = ms(L.features);
  $('plScale').textContent = ms(L.scaler);
  $('plLof').textContent = ms(L.LOF);
  $('plSeq').textContent = ms(L.SeqAE);
  $('plFuse').textContent = ms(L.fusion + (L.decision || 0));
  setMeter('mLof', 'mLofFill', r.z.LOF);
  setMeter('mSeq', 'mSeqFill', r.z.SeqAE);
  $('latVal').textContent = `${r.latency_ms.toFixed(1)} ms`;
  $('latFill').style.width = `${Math.min(100, r.latency_ms)}%`;
  $('latFill').classList.toggle('warn', r.latency_ms > 100);

  // Trend
  ui.trend.push({ s: r.excess, y: r.true_label, p: r.pred_label });

  // Features
  r.features.forEach((v, i) => {
    const z = r.scaled[i];
    const cls = Math.abs(z) >= 3 ? 'xhi' : Math.abs(z) >= 1.5 ? 'hi' : '';
    $(`fv${i}`).textContent = fmt(v);
    const fz = $(`fz${i}`);
    fz.textContent = (z >= 0 ? '+' : '') + z.toFixed(2);
    fz.className = `fz ${cls}`;
    const bar = $(`zb${i}`);
    const half = Math.min(Math.abs(z), 4) / 4 * 50;
    bar.style.left = z >= 0 ? '50%' : `${50 - half}%`;
    bar.style.width = `${half}%`;
    bar.className = cls;
  });

  // Hosts: highlight active
  document.querySelectorAll('.node').forEach(n => n.classList.remove('active'));
  const node = $(`node-${cssId(r.station_id)}`);
  if (node) node.classList.add('active');

  renderStats(msg.stats);
  logStep(msg.timestamp, r);
}

function renderStats(s) {
  ui.stats = s;
  $('cmTN').textContent = s.tn;
  $('cmFP').textContent = s.fp;
  $('cmFN').textContent = s.fn;
  $('cmTP').textContent = s.tp;
  $('evalCount').textContent = `${s.evaluated} windows evaluated`;
  METRIC_ROWS.forEach(([, k]) => { $(`ms-${k}`).textContent = s[k] == null ? '--' : `${s[k].toFixed(2)}%`; });
  $('ms-n').textContent = `${s.tn + s.fp} / ${s.fn + s.tp}`;

  const v = $('verifyLine');
  v.className = `verify mono ${s.mismatch ? 'err' : 'ok'}`;
  v.innerHTML = s.mismatch
    ? `<b>${s.mismatch} live decisions differ from the offline evaluation</b>`
    : `<b>✓</b> ${s.verified} live decisions (score, tier, CUSUM) identical to the offline evaluation`;

  if (s.latency_mean != null) $('latStats').textContent = `session mean ${s.latency_mean} ms · p99 ${s.latency_p99} ms`;
  $('sbUptime').textContent = `Session ${fmtDuration(s.uptime_s)}`;

  renderDistribution(s.tiers);

  Object.entries(s.stations).forEach(([id, st]) => {
    const n = $(`node-${cssId(id)}`);
    if (!n) return;
    n.dataset.tier = st.last_tier || '';
    n.querySelector('[data-k="tier"]').textContent = st.last_tier ? TIER_LABEL[st.last_tier] : 'STANDBY';
    n.querySelector('[data-k="score"]').textContent = st.last_score == null ? '--' : `z = ${st.last_score.toFixed(2)} · S = ${st.last_cusum.toFixed(1)}`;
    n.querySelector('[data-k="stats"]').textContent = `${st.evaluated} windows · ${st.exceed} over τ · ${st.alarms} alarms`;
  });
}

/* ---------------- Event log ---------------- */

function logStep(time, r) {
  const tr = document.createElement('tr');
  const actionable = r.mitigation_action !== 'ALLOW' || r.alarm || !r.is_correct;
  tr.dataset.actionable = actionable ? '1' : '0';
  if (!r.is_correct) tr.className = 'err';
  tr.innerHTML = `
    <td class="t">${time}</td>
    <td>${r.station_label}</td>
    <td>${r.start}</td>
    <td>${(r.excess >= 0 ? '+' : '') + r.excess.toFixed(2)}</td>
    <td>${r.cusum.toFixed(2)}${r.alarm ? ' ▲' : ''}</td>
    <td><span class="tag ${r.mitigation_action}">${TIER_LABEL[r.mitigation_action]}</span></td>
    <td class="${r.true_label ? 'truth-a' : 'truth-n'}">${r.true_label ? 'ATTACK' : 'NORMAL'}</td>
    <td class="${r.is_correct ? 'res-ok' : 'res-err'}">${outcomeLabel(r)}</td>`;
  pushLogRow(tr);
}

function logSystem(text) {
  const tr = document.createElement('tr');
  tr.dataset.actionable = '1';
  tr.innerHTML = `<td class="t">${new Date().toTimeString().slice(0, 8)}</td><td colspan="7">SYSTEM · ${text}</td>`;
  pushLogRow(tr);
}

function pushLogRow(tr) {
  const body = $('logBody');
  if ($('alarmsOnly').checked && tr.dataset.actionable !== '1') tr.hidden = true;
  body.insertBefore(tr, body.firstChild);
  while (body.children.length > MAX_LOG_ROWS) body.removeChild(body.lastChild);
}

function applyLogFilter() {
  const only = $('alarmsOnly').checked;
  $('logBody').querySelectorAll('tr').forEach(tr => { tr.hidden = only && tr.dataset.actionable !== '1'; });
}

/* ---------------- Helpers ---------------- */

function outcomeLabel(r) {
  if (r.true_label && r.pred_label) return 'TP · over τ';
  if (!r.true_label && !r.pred_label) return 'TN · under τ';
  if (r.pred_label) return 'FP · false alarm';
  return 'FN · missed';
}

function setKv(id, text, cls) {
  const el = $(id);
  el.textContent = text;
  el.className = cls;
}

function setMeter(valId, fillId, v) {
  $(valId).textContent = v.toFixed(3);
  $(fillId).style.width = `${Math.min(100, Math.max(0, (100 * v) / Z_BAR_MAX))}%`;
}

function tickClock() { $('clock').textContent = new Date().toTimeString().slice(0, 8); }
function mean(a) { return a.reduce((x, y) => x + y, 0) / a.length; }
function ms(v) { return v == null ? '--' : `${v.toFixed(1)} ms`; }
function cssId(s) { return s.replace(/[^a-zA-Z0-9_-]/g, '_'); }

function fmt(v) {
  const a = Math.abs(v);
  if (a === 0) return '0';
  if (a >= 1e4 || a < 1e-3) return v.toExponential(2);
  if (a >= 100) return v.toFixed(1);
  return v.toFixed(4);
}

function fmtDuration(s) {
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = s % 60;
  return `${String(h).padStart(2, '0')}:${String(m).padStart(2, '0')}:${String(sec).padStart(2, '0')}`;
}
