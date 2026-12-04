/**
 * Canvas renderers for the AMTEAD console.
 * - HpcSparkline: one HPC channel over the 25-sample window.
 * - ScoreTrend: excess of the fused score over the host threshold (linear, clipped to [-5, 5]).
 */

const CHART_COLORS = {
  grid: '#232a33',
  axis: '#5f6875',
  text: '#8b95a3',
  strong: '#f1f4f7',
  normal: '#5b9bd5',
  attack: '#e46f5c',
  accent: '#4d8fd6',
  featureBand: 'rgba(77, 143, 214, 0.10)',
  featureEdge: 'rgba(77, 143, 214, 0.45)',
};

class HiDpiCanvas {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.w = 0;
    this.h = 0;
    new ResizeObserver(() => { this.resize(); this.draw(); }).observe(canvas);
    this.resize();
  }

  resize() {
    const dpr = window.devicePixelRatio || 1;
    const r = this.canvas.getBoundingClientRect();
    this.w = Math.max(1, r.width);
    this.h = Math.max(1, r.height);
    this.canvas.width = Math.round(this.w * dpr);
    this.canvas.height = Math.round(this.h * dpr);
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  draw() {}
}

class HpcSparkline extends HiDpiCanvas {
  constructor(canvas, color) {
    super(canvas);
    this.color = color;
    this.values = [];
    this.featureWindow = 25;
  }

  setData(values) {
    this.values = values || [];
    this.draw();
  }

  draw() {
    const { ctx, w, h, values } = this;
    ctx.clearRect(0, 0, w, h);
    if (!values.length) return;

    const padL = 44, padR = 6, padT = 6, padB = 6;
    const n = values.length;
    let lo = Math.min(...values), hi = Math.max(...values);
    if (hi - lo < 1e-12) { hi += Math.abs(hi) * 0.05 + 1e-6; lo -= Math.abs(lo) * 0.05 + 1e-6; }
    const pad = (hi - lo) * 0.12;
    lo -= pad; hi += pad;

    const x = i => padL + (i / (n - 1)) * (w - padL - padR);
    const y = v => padT + (1 - (v - lo) / (hi - lo)) * (h - padT - padB);

    // Feature window band
    const fStart = Math.max(0, n - this.featureWindow);
    ctx.fillStyle = CHART_COLORS.featureBand;
    ctx.fillRect(x(fStart), padT, x(n - 1) - x(fStart), h - padT - padB);
    ctx.strokeStyle = CHART_COLORS.featureEdge;
    ctx.setLineDash([3, 3]);
    ctx.beginPath(); ctx.moveTo(x(fStart) + 0.5, padT); ctx.lineTo(x(fStart) + 0.5, h - padB); ctx.stroke();
    ctx.setLineDash([]);

    // Grid + y labels (min / max)
    ctx.strokeStyle = CHART_COLORS.grid;
    ctx.lineWidth = 1;
    [0, 0.5, 1].forEach(f => {
      const yy = Math.round(padT + f * (h - padT - padB)) + 0.5;
      ctx.beginPath(); ctx.moveTo(padL, yy); ctx.lineTo(w - padR, yy); ctx.stroke();
    });
    ctx.fillStyle = CHART_COLORS.text;
    ctx.font = '10px "IBM Plex Mono", monospace';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    ctx.fillText(fmtCompact(hi - pad), padL - 6, y(hi - pad));
    ctx.fillText(fmtCompact(lo + pad), padL - 6, y(lo + pad));

    // Trace
    ctx.strokeStyle = this.color;
    ctx.lineWidth = 1.6;
    ctx.lineJoin = 'round';
    ctx.beginPath();
    values.forEach((v, i) => (i ? ctx.lineTo(x(i), y(v)) : ctx.moveTo(x(i), y(v))));
    ctx.stroke();

    ctx.fillStyle = this.color;
    values.forEach((v, i) => {
      ctx.beginPath(); ctx.arc(x(i), y(v), 1.8, 0, Math.PI * 2); ctx.fill();
    });
  }
}

class ScoreTrend extends HiDpiCanvas {
  /* Excess of the fused score over the host's conformal threshold, clipped to [-5, 5] as in the CUSUM. */
  constructor(canvas) {
    super(canvas);
    this.points = [];
    this.maxPoints = 120;
    this.yMin = -5;
    this.yMax = 5;
  }

  push(p) {
    this.points.push(p);
    if (this.points.length > this.maxPoints) this.points.shift();
    this.draw();
  }

  clear() { this.points = []; this.draw(); }

  draw() {
    const { ctx, w, h } = this;
    ctx.clearRect(0, 0, w, h);
    const padL = 52, padR = 74, padT = 10, padB = 24;
    const y = v => padT + (1 - (Math.min(this.yMax, Math.max(this.yMin, v)) - this.yMin) / (this.yMax - this.yMin)) * (h - padT - padB);
    const x = i => padL + (i / (this.maxPoints - 1)) * (w - padL - padR);

    // Grid
    ctx.font = '10px "IBM Plex Mono", monospace';
    ctx.textBaseline = 'middle';
    for (let v = this.yMin; v <= this.yMax; v += 2.5) {
      const yy = Math.round(y(v)) + 0.5;
      ctx.strokeStyle = CHART_COLORS.grid;
      ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(padL, yy); ctx.lineTo(w - padR, yy); ctx.stroke();
      ctx.fillStyle = CHART_COLORS.text;
      ctx.textAlign = 'right';
      ctx.fillText(v > 0 ? `+${v}` : `${v}`, padL - 6, yy);
    }

    // Host threshold (excess = 0)
    const ty = Math.round(y(0)) + 0.5;
    ctx.strokeStyle = CHART_COLORS.strong;
    ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.moveTo(padL, ty); ctx.lineTo(w - padR, ty); ctx.stroke();
    ctx.fillStyle = CHART_COLORS.strong;
    ctx.textAlign = 'left';
    ctx.fillText('τ host', w - padR + 6, ty);
    ctx.fillStyle = CHART_COLORS.text;
    ctx.fillText('over τ', w - padR + 6, y(3.75));
    ctx.fillText('under τ', w - padR + 6, y(-3.75));

    // X axis caption
    ctx.fillStyle = CHART_COLORS.text;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'alphabetic';
    ctx.fillText(`last ${this.maxPoints} windows`, padL, h - 6);
    ctx.textAlign = 'right';
    ctx.fillText('now', w - padR, h - 6);

    const pts = this.points;
    if (!pts.length) return;
    const offset = this.maxPoints - pts.length;

    // Connecting line
    ctx.strokeStyle = 'rgba(139, 149, 163, 0.35)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    pts.forEach((p, i) => (i ? ctx.lineTo(x(i + offset), y(p.s)) : ctx.moveTo(x(i + offset), y(p.s))));
    ctx.stroke();

    // Points
    pts.forEach((p, i) => {
      const px = x(i + offset), py = y(p.s);
      ctx.fillStyle = p.y ? CHART_COLORS.attack : CHART_COLORS.normal;
      ctx.beginPath(); ctx.arc(px, py, 2.8, 0, Math.PI * 2); ctx.fill();
      if (p.y !== p.p) {
        ctx.strokeStyle = CHART_COLORS.strong;
        ctx.lineWidth = 1.4;
        ctx.beginPath(); ctx.arc(px, py, 5.5, 0, Math.PI * 2); ctx.stroke();
      }
    });

    // Latest marker
    const last = pts[pts.length - 1];
    const lx = x(pts.length - 1 + offset), ly = y(last.s);
    ctx.strokeStyle = CHART_COLORS.accent;
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(lx + 0.5, padT); ctx.lineTo(lx + 0.5, h - padB); ctx.stroke();
    ctx.fillStyle = CHART_COLORS.strong;
    ctx.beginPath(); ctx.arc(lx, ly, 3.5, 0, Math.PI * 2); ctx.fill();
  }
}

function fmtCompact(v) {
  const a = Math.abs(v);
  if (a === 0) return '0';
  if (a >= 1000 || a < 0.001) return v.toExponential(1);
  if (a >= 100) return v.toFixed(0);
  if (a >= 1) return v.toFixed(2);
  return v.toFixed(3);
}
