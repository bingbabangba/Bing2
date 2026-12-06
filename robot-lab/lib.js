/* 공용: 행렬·DH·캔버스·3D 뷰·그래프·슬라이드 뷰어 */
window.L = (() => {
  const D2R = Math.PI / 180, R2D = 180 / Math.PI;
  const I4 = () => [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]];
  function mul(A, B) {
    const n = A.length, m = B[0].length, k = B.length, C = [];
    for (let i = 0; i < n; i++) { C.push([]); for (let j = 0; j < m; j++) { let s = 0; for (let t = 0; t < k; t++) s += A[i][t] * B[t][j]; C[i].push(s); } }
    return C;
  }
  const muls = (...M) => M.reduce((a, b) => mul(a, b));
  const rx = t => { const c = Math.cos(t), s = Math.sin(t); return [[1,0,0,0],[0,c,-s,0],[0,s,c,0],[0,0,0,1]]; };
  const ry = t => { const c = Math.cos(t), s = Math.sin(t); return [[c,0,s,0],[0,1,0,0],[-s,0,c,0],[0,0,0,1]]; };
  const rz = t => { const c = Math.cos(t), s = Math.sin(t); return [[c,-s,0,0],[s,c,0,0],[0,0,1,0],[0,0,0,1]]; };
  const tr = (x, y, z) => [[1,0,0,x],[0,1,0,y],[0,0,1,z],[0,0,0,1]];
  function inv(T) {
    const R = [0,1,2].map(i => [0,1,2].map(j => T[j][i]));
    const t = [T[0][3], T[1][3], T[2][3]];
    const m = R.map(r => -(r[0]*t[0] + r[1]*t[1] + r[2]*t[2]));
    return [[...R[0], m[0]], [...R[1], m[1]], [...R[2], m[2]], [0,0,0,1]];
  }
  const app = (T, p) => [0,1,2].map(i => T[i][0]*p[0] + T[i][1]*p[1] + T[i][2]*p[2] + T[i][3]);
  const col = (T, j) => [T[0][j], T[1][j], T[2][j]];
  const org = T => col(T, 3);
  const dhM = (al, a, d, th) => muls(rx(al), tr(a,0,0), rz(th), tr(0,0,d));
  const dhS = (a, al, d, th) => muls(rz(th), tr(0,0,d), tr(a,0,0), rx(al));
  const sub = (a, b) => a.map((v, i) => v - b[i]);
  const add = (a, b) => a.map((v, i) => v + b[i]);
  const sc = (a, k) => a.map(v => v * k);
  const dot = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0);
  const cross = (a, b) => [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]];
  const norm = a => Math.hypot(...a);
  const lerp = (a, b, t) => a + (b - a) * t;
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  function fmt(x, n = 3) { if (!isFinite(x)) return '∞'; const v = Math.abs(x) < 0.5 * 10 ** -n ? 0 : x; return v.toFixed(n).replace('-', '−'); }
  const deg = (r, n = 1) => fmt(r * R2D, n) + '°';
  function matHTML(M, n = 3, hi) {
    return '<table class="mat"><tbody>' + M.map((r, i) => '<tr>' + r.map((v, j) => `<td${hi && hi(i, j) ? ' class="hi"' : ''}>${typeof v === 'string' ? v : fmt(v, n)}</td>`).join('') + '</tr>').join('') + '</tbody></table>';
  }
  function det(M) {
    const A = M.map(r => r.slice()), n = A.length; let d = 1;
    for (let i = 0; i < n; i++) {
      let p = i; for (let r = i + 1; r < n; r++) if (Math.abs(A[r][i]) > Math.abs(A[p][i])) p = r;
      if (Math.abs(A[p][i]) < 1e-12) return 0;
      if (p !== i) { [A[p], A[i]] = [A[i], A[p]]; d = -d; }
      d *= A[i][i];
      for (let r = i + 1; r < n; r++) { const f = A[r][i] / A[i][i]; for (let c = i; c < n; c++) A[r][c] -= f * A[i][c]; }
    }
    return d;
  }
  function rank(M, tol = 1e-6) {
    const A = M.map(r => r.slice()), rows = A.length, cols = A[0].length; let rk = 0;
    for (let c = 0; c < cols && rk < rows; c++) {
      let p = rk; for (let r = rk + 1; r < rows; r++) if (Math.abs(A[r][c]) > Math.abs(A[p][c])) p = r;
      if (Math.abs(A[p][c]) < tol) continue;
      [A[p], A[rk]] = [A[rk], A[p]];
      for (let r = 0; r < rows; r++) if (r !== rk) { const f = A[r][c] / A[rk][c]; for (let k = c; k < cols; k++) A[r][k] -= f * A[rk][k]; }
      rk++;
    }
    return rk;
  }
  const T_ = M => M[0].map((_, j) => M.map(r => r[j]));

  /* 테마 색 (canvas용으로 실제 rgb 값 해석) */
  const probe = document.createElement('i'); probe.style.display = 'none'; document.body.appendChild(probe);
  const names = ['bg','panel','ink','mut','line','acc','x','y','z','ghost','ok','bad','soft'];
  let P = {};
  function readPal() { P = {}; for (const n of names) { probe.style.color = `var(--${n})`; P[n] = getComputedStyle(probe).color; } }
  readPal();
  const repaint = new Set();
  function themeChanged() { readPal(); repaint.forEach(f => f()); }
  new MutationObserver(themeChanged).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
  matchMedia('(prefers-color-scheme: dark)').addEventListener('change', themeChanged);

  /* 글자 크기 배율(캔버스 + CSS --k) 과 고대비 */
  let K = 1;
  try { K = +localStorage.getItem('rl-k') || 1; if (localStorage.getItem('rl-hc') === '1') document.documentElement.classList.add('hc'); } catch (e) {}
  const FS = () => 1.15 * K;
  function setK(k) {
    K = clamp(Math.round(k * 100) / 100, 0.85, 1.5);
    document.documentElement.style.setProperty('--k', K);
    try { localStorage.setItem('rl-k', K); } catch (e) {}
    themeChanged();
  }
  document.documentElement.style.setProperty('--k', K);
  addEventListener('DOMContentLoaded', () => {
    const up = document.getElementById('fs-up'), dn = document.getElementById('fs-dn'), hc = document.getElementById('hc');
    if (up) up.onclick = () => setK(K + 0.1);
    if (dn) dn.onclick = () => setK(K - 0.1);
    if (hc) {
      const sync = () => hc.setAttribute('aria-pressed', document.documentElement.classList.contains('hc'));
      sync();
      hc.onclick = () => { const on = document.documentElement.classList.toggle('hc'); try { localStorage.setItem('rl-hc', on ? '1' : '0'); } catch (e) {} sync(); themeChanged(); };
    }
  });

  /* 핵심 결과 카드: [[이름, 값, 'ok'|'bad'|''], ...] */
  const kpi = items => '<div class="kpis">' + items.filter(Boolean).map(([n, v, t]) => `<div class="kpi${t ? ' kpi-' + t : ''}"><span>${n}</span><b>${v}</b></div>`).join('') + '</div>';
  /* 캔버스: 실제 픽셀 크기로 그림 */
  function canvas(fig, draw) {
    const cv = document.createElement('canvas'); fig.appendChild(cv);
    const ctx = cv.getContext('2d');
    const st = { cv, ctx, W: 0, H: 0, draw };
    function size() {
      const r = fig.getBoundingClientRect(); if (!r.width) return;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      st.W = r.width; st.H = r.height; cv.width = Math.round(r.width * dpr); cv.height = Math.round(r.height * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0); st.redraw();
    }
    st.redraw = () => { if (st.W) { ctx.clearRect(0, 0, st.W, st.H); try { draw(); } catch (e) { console.error(e); } } };
    const ro = new ResizeObserver(size); ro.observe(fig);
    repaint.add(st.redraw);
    return st;
  }
  function pointer(st, { down, move, up }) {
    const pos = e => { const r = st.cv.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
    let on = false;
    st.cv.addEventListener('pointerdown', e => { on = true; st.cv.setPointerCapture(e.pointerId); down && down(pos(e), e); });
    st.cv.addEventListener('pointermove', e => { if (on) move && move(pos(e), e); });
    const end = e => { if (on) { on = false; up && up(pos(e), e); } };
    st.cv.addEventListener('pointerup', end); st.cv.addEventListener('pointercancel', end);
  }

  /* 2D 그리기 보조 */
  function arrow(ctx, x1, y1, x2, y2, color, w = 2, head = 9) {
    const dx = x2 - x1, dy = y2 - y1, l = Math.hypot(dx, dy); if (l < 1) return;
    const ux = dx / l, uy = dy / l, h = Math.min(head, l * 0.5);
    ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = w; ctx.lineCap = 'round';
    ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2 - ux * h * 0.8, y2 - uy * h * 0.8); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(x2, y2); ctx.lineTo(x2 - ux * h - uy * h * 0.45, y2 - uy * h + ux * h * 0.45); ctx.lineTo(x2 - ux * h + uy * h * 0.45, y2 - uy * h - ux * h * 0.45); ctx.closePath(); ctx.fill();
  }
  function text(ctx, s, x, y, color, opt = {}) {
    const fs = (opt.size || 13) * FS();
    ctx.font = `${opt.w || 600} ${fs.toFixed(1)}px ${opt.mono ? '"Geist Mono",ui-monospace,monospace' : 'Geist,"Noto Sans KR",sans-serif'}`;
    ctx.textAlign = opt.align || 'left'; ctx.textBaseline = opt.base || 'middle';
    if (opt.halo !== false) { ctx.lineWidth = 5; ctx.strokeStyle = P.bg; ctx.lineJoin = 'round'; ctx.strokeText(s, x, y); }
    ctx.fillStyle = color; ctx.fillText(s, x, y);
  }
  function niceTicks(a, b, n = 5) {
    const span = b - a; if (span <= 0) return [a];
    const step0 = span / n, mag = 10 ** Math.floor(Math.log10(step0)), r = step0 / mag;
    const step = (r < 1.5 ? 1 : r < 3 ? 2 : r < 7 ? 5 : 10) * mag;
    const out = []; for (let v = Math.ceil(a / step) * step; v <= b + step * 1e-6; v += step) out.push(+v.toFixed(10));
    return out;
  }
  /* 시계열 그래프: box={x,y,w,h} */
  function plot(ctx, box, o) {
    const { xr, yr } = o, X = v => box.x + (v - xr[0]) / (xr[1] - xr[0]) * box.w, Y = v => box.y + box.h - (v - yr[0]) / (yr[1] - yr[0]) * box.h;
    ctx.save();
    ctx.strokeStyle = P.line; ctx.lineWidth = 1;
    const xt = niceTicks(xr[0], xr[1], box.w < 300 ? 3 : 6), yt = niceTicks(yr[0], yr[1], box.h < 120 ? 3 : 4);
    for (const v of yt) { ctx.beginPath(); ctx.moveTo(box.x, Y(v)); ctx.lineTo(box.x + box.w, Y(v)); ctx.stroke(); text(ctx, String(+v.toFixed(3)), box.x - 6, Y(v), P.mut, { align: 'right', size: 12, halo: false }); }
    ctx.font = `600 ${(12 * FS()).toFixed(1)}px Geist,sans-serif`;
    const xlw = o.xlab ? ctx.measureText(o.xlab).width + 10 : 0;
    for (const v of xt) { const tw = ctx.measureText(String(+v.toFixed(3))).width / 2; if (X(v) + tw > box.x + box.w - xlw) continue; text(ctx, String(+v.toFixed(3)), X(v), box.y + box.h + 12, P.mut, { align: 'center', size: 12, halo: false }); }
    ctx.strokeStyle = P.mut; ctx.beginPath(); ctx.moveTo(box.x, box.y); ctx.lineTo(box.x, box.y + box.h); ctx.lineTo(box.x + box.w, box.y + box.h); ctx.stroke();
    if (yr[0] < 0 && yr[1] > 0) { ctx.strokeStyle = P.mut; ctx.setLineDash([2, 3]); ctx.beginPath(); ctx.moveTo(box.x, Y(0)); ctx.lineTo(box.x + box.w, Y(0)); ctx.stroke(); ctx.setLineDash([]); }
    if (o.ylab) text(ctx, o.ylab, box.x + 4, box.y - 9, P.mut, { size: 12, halo: false });
    if (o.xlab) text(ctx, o.xlab, box.x + box.w, box.y + box.h + 12, P.mut, { align: 'right', size: 12, halo: false });
    ctx.beginPath(); ctx.rect(box.x, box.y - 2, box.w, box.h + 4); ctx.clip();
    for (const s of o.series) {
      if (s.fill) {
        ctx.fillStyle = s.fill; ctx.beginPath(); ctx.moveTo(X(s.xs[0]), Y(0));
        s.xs.forEach((x, i) => ctx.lineTo(X(x), Y(s.ys[i]))); ctx.lineTo(X(s.xs[s.xs.length - 1]), Y(0)); ctx.fill();
      }
      ctx.strokeStyle = s.color; ctx.lineWidth = (s.w || 2) * 1.3; ctx.setLineDash(s.dash || []); ctx.beginPath();
      s.xs.forEach((x, i) => { const px = X(x), py = Y(s.ys[i]); i ? ctx.lineTo(px, py) : ctx.moveTo(px, py); });
      ctx.stroke(); ctx.setLineDash([]);
    }
    for (const h of o.hlines || []) { ctx.strokeStyle = h.color; ctx.setLineDash([5, 4]); ctx.lineWidth = 1.3; ctx.beginPath(); ctx.moveTo(box.x, Y(h.y)); ctx.lineTo(box.x + box.w, Y(h.y)); ctx.stroke(); ctx.setLineDash([]); if (h.label) text(ctx, h.label, box.x + box.w - 4, Y(h.y) - 9, h.color, { align: 'right', size: 12 }); }
    for (const v of o.vlines || []) { ctx.strokeStyle = v.color; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(X(v.x), box.y); ctx.lineTo(X(v.x), box.y + box.h); ctx.stroke(); }
    ctx.restore();
    for (const l of o.labels || []) text(ctx, l.t, X(l.x), Y(l.y), l.color, { align: l.align || 'left', size: 12, w: 600 });
    return { X, Y };
  }

  /* 3D 뷰 (z 위쪽, 드래그 회전, 휠 확대) */
  class View3D {
    constructor(st, o = {}) {
      Object.assign(this, { st, yaw: o.yaw ?? -0.75, pitch: o.pitch ?? 0.42, size: o.size ?? 1.5, zoom: 1, center: o.center ?? [0, 0, 0.5] });
      let last;
      pointer(st, {
        down: p => { last = p; }, up: () => {},
        move: p => { this.yaw -= (p[0] - last[0]) * 0.01; this.pitch = clamp(this.pitch + (p[1] - last[1]) * 0.01, -1.4, 1.5); last = p; st.redraw(); }
      });
      st.cv.addEventListener('wheel', e => { e.preventDefault(); this.zoom = clamp(this.zoom * (e.deltaY > 0 ? 0.9 : 1.1), 0.3, 4); st.redraw(); }, { passive: false });
    }
    proj(p) {
      const c = this.center, x = p[0] - c[0], y = p[1] - c[1], z = p[2] - c[2];
      const cy = Math.cos(this.yaw), sy = Math.sin(this.yaw), cp = Math.cos(this.pitch), sp = Math.sin(this.pitch);
      const x1 = cy * x - sy * y, y1 = sy * x + cy * y;
      const up = y1 * sp + z * cp, dp = y1 * cp - z * sp;
      const F = this.size * 5, k = F / (F + dp);
      const S = Math.min(this.st.W, this.st.H) / (2.2 * this.size) * this.zoom;
      return [this.st.W / 2 + x1 * k * S, this.st.H / 2 - up * k * S, dp];
    }
    line(a, b, color, w = 2, dash) {
      const A = this.proj(a), B = this.proj(b), c = this.st.ctx;
      c.strokeStyle = color; c.lineWidth = w > 1 ? w * 1.2 : w; c.lineCap = 'round'; c.setLineDash(dash || []);
      c.beginPath(); c.moveTo(A[0], A[1]); c.lineTo(B[0], B[1]); c.stroke(); c.setLineDash([]);
    }
    arrow(a, b, color, w = 2) { const A = this.proj(a), B = this.proj(b); arrow(this.st.ctx, A[0], A[1], B[0], B[1], color, w * 1.2, 10); }
    dot(p, r, color) { const A = this.proj(p), c = this.st.ctx; c.fillStyle = color; c.beginPath(); c.arc(A[0], A[1], r, 0, 7); c.fill(); }
    label(p, s, color, o = {}) { const A = this.proj(p); text(this.st.ctx, s, A[0] + (o.dx || 0), A[1] + (o.dy || 0), color, o); }
    frame(T, len = 0.25, lbl, o = {}) {
      const p = org(T), w = o.w || 2.2, a = o.alpha ?? 1, c = this.st.ctx;
      c.globalAlpha = a;
      [['x', 0], ['y', 1], ['z', 2]].forEach(([n, j]) => { const e = add(p, sc(col(T, j), len)); this.arrow(p, e, P[n], w); if (o.axes) this.label(e, n + (o.sub ?? ''), P[n], { size: 12, w: 700, dx: 6 }); });
      if (lbl) this.label(p, lbl, o.lc || P.ink, { size: 13, w: 700, dx: -8, dy: 12, align: 'right' });
      c.globalAlpha = 1;
    }
    grid(n = 4, step = 0.25, z = 0) {
      for (let i = -n; i <= n; i++) {
        this.line([i * step, -n * step, z], [i * step, n * step, z], P.line, 1);
        this.line([-n * step, i * step, z], [n * step, i * step, z], P.line, 1);
      }
    }
  }

  /* 화면에 보일 때만 돌아가는 애니메이션 */
  const loops = [];
  function loop(el, fn) {
    const L = { el, fn, vis: false }; loops.push(L);
    new IntersectionObserver(es => { L.vis = es[0].isIntersecting; }).observe(el);
  }
  let tPrev = performance.now();
  function frame(t) { const dt = Math.min(0.05, (t - tPrev) / 1000); tPrev = t; for (const l of loops) if (l.vis) { try { l.fn(dt, t / 1000); } catch (e) { console.error(e); } } requestAnimationFrame(frame); }
  requestAnimationFrame(frame);
  const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;

  /* 슬라이더 바인딩: <input type=range id> + <output for> */
  function bind(ids, cb) {
    for (const id of ids) {
      const el = document.getElementById(id); if (!el) continue;
      const out = document.querySelector(`output[for="${id}"]`);
      const show = () => { if (out) out.textContent = el.value + (el.dataset.u || ''); };
      el.addEventListener('input', () => { show(); cb(id, el); });
      show();
    }
  }
  const val = id => +document.getElementById(id).value;
  function setv(id, v) { const el = document.getElementById(id); el.value = v; const out = document.querySelector(`output[for="${id}"]`); if (out) out.textContent = el.value + (el.dataset.u || ''); }

  /* 슬라이드 데이터 & 뷰어 */
  let SL = null, SLp = null;
  function slides() { if (!SLp) SLp = fetch('slides.json').then(r => r.json()).then(j => (SL = j)); return SLp; }
  const keyOf = s => `w${String(s.w).padStart(2, '0')}-${String(s.p).padStart(2, '0')}`;
  const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  let lbList = [], lbI = 0;
  const lb = document.getElementById('lb');
  function lbShow() {
    const s = lbList[lbI]; if (!s) return;
    lb.querySelector('img').src = s.img; lb.querySelector('img').alt = s.t;
    lb.querySelector('.lb-h').textContent = `Week ${s.w} ${s.wk} · 원본 p.${s.p}/${s.n}`;
    lb.querySelector('h3').textContent = s.t;
    lb.querySelector('.lb-tr').textContent = s.tr; lb.querySelector('.lb-ex').textContent = s.ex; lb.querySelector('.lb-q').textContent = s.q;
    lb.querySelector('.lb-n').textContent = `${lbI + 1} / ${lbList.length}`;
  }
  function openSlide(list, i) { lbList = list; lbI = i; lb.hidden = false; document.body.classList.add('noscroll'); lbShow(); lb.querySelector('.lb-x').focus(); }
  function lbClose() { lb.hidden = true; document.body.classList.remove('noscroll'); }
  lb.querySelector('.lb-x').addEventListener('click', lbClose);
  lb.querySelector('.lb-prev').addEventListener('click', () => { lbI = (lbI - 1 + lbList.length) % lbList.length; lbShow(); });
  lb.querySelector('.lb-next').addEventListener('click', () => { lbI = (lbI + 1) % lbList.length; lbShow(); });
  lb.addEventListener('click', e => { if (e.target === lb) lbClose(); });
  document.addEventListener('keydown', e => {
    if (lb.hidden) return;
    if (e.key === 'Escape') lbClose(); if (e.key === 'ArrowLeft') lb.querySelector('.lb-prev').click(); if (e.key === 'ArrowRight') lb.querySelector('.lb-next').click();
  });
  function strips() {
    document.querySelectorAll('.strip[data-s]').forEach(el => {
      const keys = el.dataset.s.split(',');
      el.innerHTML = keys.map((k, i) => `<button class="th" data-i="${i}" type="button"><img loading="lazy" src="slides/${k}.jpg" alt=""><span>${k.replace(/w0?(\d+)-0?(\d+)/, 'W$1 p.$2')}</span></button>`).join('');
      slides().then(all => {
        const list = keys.map(k => all.find(s => keyOf(s) === k)).filter(Boolean);
        el.querySelectorAll('.th').forEach((b, i) => { const s = list[i]; if (!s) return; b.querySelector('span').textContent = `W${s.w} p.${s.p} · ${s.t}`; b.addEventListener('click', () => openSlide(list, i)); });
      });
    });
  }

  return { kpi, D2R, R2D, I4, mul, muls, rx, ry, rz, tr, inv, app, col, org, dhM, dhS, sub, add, sc, dot, cross, norm, lerp, clamp, fmt, deg, matHTML, det, rank, T_, P: () => P, canvas, pointer, arrow, text, plot, View3D, loop, reduce, bind, val, setv, slides, keyOf, esc, openSlide, strips };
})();
