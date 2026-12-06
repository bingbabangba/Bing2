/* 제어·이동·지능 실습 + 퀴즈 + 슬라이드 갤러리 */
{
const { D2R, R2D, fmt } = L;
const $ = id => document.getElementById(id);
let seed = 7; const rnd = () => (seed = seed * 16807 % 2147483647) / 2147483647;
const randn = () => { let u = rnd() || 1e-9, v = rnd(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); };

/* ---------- 7. PID ---------- */
{
  const fig = $('pid-fig'), st = L.canvas(fig, draw); let R = null, ph = 0;
  function sim() {
    seed = 11;
    const Kp = L.val('pid-kp'), Ki = L.val('pid-ki'), Kd = L.val('pid-kd'), tg = L.val('pid-tg') * D2R;
    const J = 0.02, b = 0.02, mgl = $('pid-grav').checked ? 0.5 : 0, sat = $('pid-sat').checked ? 2 : Infinity, noise = $('pid-noise').checked, dist = $('pid-dist').checked;
    const dt = 0.001, T = 4; let q = 0, qd = 0, I = 0, ymPrev = 0; const ts = [], qs = [], us = [], rs = [];
    for (let k = 0; k <= T / dt; k++) {
      const t = k * dt, r = t >= 0.2 ? tg : 0, ym = q + (noise ? randn() * 0.5 * D2R : 0);
      const e = r - ym; I += e * dt; const D = -(ym - ymPrev) / dt; ymPrev = ym;
      let u = Kp * e + Ki * I + Kd * D; u = L.clamp(u, -sat, sat);
      const qdd = (u - b * qd - mgl * Math.sin(q) + (dist && t >= 2.5 ? -0.3 : 0)) / J;
      qd += qdd * dt; q += qd * dt;
      if (k % 5 === 0) { ts.push(t); qs.push(q * R2D); us.push(u); rs.push(r * R2D); }
    }
    const tgd = tg * R2D, end = dist ? 2.5 : 4, idx = ts.findIndex(t => t >= end - 0.3);
    const pre = qs.filter((_, i) => ts[i] >= 0.2 && ts[i] < end);
    const tr = f => { const i = qs.findIndex((v, i) => ts[i] >= 0.2 && v >= f * tgd); return i < 0 ? NaN : ts[i] - 0.2; };
    const rise = tr(0.9) - tr(0.1), os = Math.max(0, (Math.max(...pre) - tgd) / tgd * 100);
    let settle = NaN; for (let i = qs.length - 1; i >= 0; i--) { if (ts[i] >= end) continue; if (Math.abs(qs[i] - tgd) > 0.02 * tgd) { settle = ts[i] - 0.2; break; } }
    const tail = qs.slice(idx, ts.findIndex(t => t >= end) < 0 ? qs.length : ts.findIndex(t => t >= end));
    const ss = tgd - tail.reduce((a, v) => a + v, 0) / tail.length;
    return { ts, qs, us, rs, tgd, rise, os, settle: settle > 3.7 ? NaN : settle, ss, Kp, Ki, mgl };
  }
  function draw() {
    if (!R) R = sim();
    const P = L.P(), c = st.ctx, W = st.W, H = st.H, wide = W > 620;
    const ab = wide ? { x: 10, y: 10, w: W * 0.28, h: H - 20 } : { x: 10, y: 10, w: W - 20, h: 150 };
    const px = wide ? ab.x + ab.w + 58 : 58, pw = W - px - 16, py = wide ? 28 : ab.y + ab.h + 28, ph2 = (H - py - 40) / 2;
    const ymax = Math.max(R.tgd * 1.3, ...R.qs) + 5, ymin = Math.min(0, ...R.qs) - 5;
    const p1 = L.plot(c, { x: px, y: py, w: pw, h: ph2 - 34 }, { xr: [0, 4], yr: [ymin, ymax], ylab: '관절각 q (°)', series: [{ xs: R.ts, ys: R.rs, color: P.mut, w: 1.5, dash: [5, 4] }, { xs: R.ts, ys: R.qs, color: P.acc, w: 2.4 }], hlines: [{ y: R.tgd * 1.02, color: P.ghost }, { y: R.tgd * 0.98, color: P.ghost }] });
    const um = Math.max(1, ...R.us.map(Math.abs)) * 1.1;
    const p2 = L.plot(c, { x: px, y: py + ph2 + 14, w: pw, h: ph2 - 34 }, { xr: [0, 4], yr: [-um, um], ylab: '제어입력 u (N·m)', xlab: 't (s)', series: [{ xs: R.ts, ys: R.us, color: P.z, w: 1.6 }] });
    const i = Math.min(R.ts.length - 1, Math.floor(ph / 4 * R.ts.length)), q = R.qs[i] * D2R;
    c.strokeStyle = P.ink; c.lineWidth = 1; [p1, p2].forEach(p => { c.beginPath(); c.moveTo(p.X(R.ts[i]), py); c.lineTo(p.X(R.ts[i]), H - 30); c.stroke(); });
    // 팔 (q=0: 아래로 매달림, 90°: 수평)
    const cx = ab.x + ab.w / 2, cy = ab.y + ab.h * 0.5 + 10, Lr = Math.min(ab.w, ab.h) * 0.34;
    c.strokeStyle = P.line; c.lineWidth = 1.5; c.setLineDash([4, 4]); c.beginPath(); c.arc(cx, cy, Lr, 0, 7); c.stroke(); c.setLineDash([]);
    const tg = R.tgd * D2R, gt = [cx + Lr * Math.sin(tg), cy + Lr * Math.cos(tg)];
    c.strokeStyle = P.mut; c.lineWidth = 2; c.setLineDash([6, 4]); c.beginPath(); c.moveTo(cx, cy); c.lineTo(gt[0], gt[1]); c.stroke(); c.setLineDash([]);
    const tip = [cx + Lr * Math.sin(q), cy + Lr * Math.cos(q)];
    c.strokeStyle = P.ink; c.lineWidth = 9; c.lineCap = 'round'; c.beginPath(); c.moveTo(cx, cy); c.lineTo(tip[0], tip[1]); c.stroke();
    c.fillStyle = P.acc; c.beginPath(); c.arc(tip[0], tip[1], 9, 0, 7); c.fill();
    c.fillStyle = P.bg; c.strokeStyle = P.ink; c.lineWidth = 3; c.beginPath(); c.arc(cx, cy, 8, 0, 7); c.fill(); c.stroke();
    if (R.mgl) { L.arrow(c, tip[0], tip[1], tip[0], tip[1] + 30, P.z, 2); L.text(c, 'mg', tip[0] + 8, tip[1] + 26, P.z, { size: 12, w: 600 }); }
    L.text(c, `q = ${fmt(R.qs[i], 1)}°  목표 ${fmt(R.tgd, 0)}°`, cx, ab.y + 14, P.ink, { align: 'center', w: 700 });
    L.text(c, `t = ${fmt(R.ts[i], 2)} s`, cx, ab.y + 34, P.mut, { align: 'center', size: 12 });
  }
  function out() {
    const f = (x, u) => isFinite(x) ? fmt(x, 2) + u : '—';
    $('pid-m').innerHTML = L.kpi([['오버슈트', fmt(R.os, 1) + ' %', R.os > 20 ? 'bad' : ''], ['정착시간', f(R.settle, ' s'), isFinite(R.settle) ? '' : 'bad'], ['정상상태 오차', fmt(R.ss, 2) + '°', Math.abs(R.ss) > 0.5 ? 'bad' : 'ok']]) + `<div class="k">응답 지표 (목표 ${fmt(R.tgd, 0)}°, t = 0.2 s 계단)</div>
상승시간 10→90% = <b>${f(R.rise, ' s')}</b><br>오버슈트 = <b>${fmt(R.os, 1)} %</b><br>정착시간 ±2% = <b>${f(R.settle, ' s')}</b>${isFinite(R.settle) ? '' : ' <span class="k">(4 s 안에 안 들어옴)</span>'}<br>정상상태 오차 = <b>${fmt(R.ss, 2)}°</b>
${R.Ki === 0 && R.mgl > 0 ? `<br><span class="bad">P(D)만 쓰면 중력 토크를 버티려고 오차가 남습니다. 이론값 ≈ mgl·sin q / K_p = ${fmt(0.5 * Math.sin(R.tgd * D2R) / Math.max(R.Kp, 1e-6) * R2D, 1)}°</span>` : ''}
${R.Ki > 0 ? '<br><span class="ok">I항이 누적 오차를 적분해서 중력 토크를 상쇄합니다 → 정상상태 오차 ≈ 0</span>' : ''}
<br><span class="k">모델: J=0.02, b=0.02, mgl=0.5 · D항은 측정값 미분(계단 킥 방지)</span>`;
  }
  const upd = () => { R = sim(); out(); st.redraw(); };
  L.bind(['pid-kp', 'pid-ki', 'pid-kd', 'pid-tg'], upd);
  ['pid-grav', 'pid-dist', 'pid-noise', 'pid-sat'].forEach(id => $(id).addEventListener('change', upd));
  const PR = { p: [5, 0, 0], pd: [5, 0, 0.3], pi: [5, 8, 0], pid: [5, 8, 0.3], hi: [20, 8, 0.05] };
  document.querySelectorAll('[data-pid]').forEach(b => b.addEventListener('click', () => { const p = PR[b.dataset.pid]; L.setv('pid-kp', p[0]); L.setv('pid-ki', p[1]); L.setv('pid-kd', p[2]); upd(); }));
  L.loop(fig, dt => { ph = (ph + dt) % 4.5; if (ph <= 4) st.redraw(); });
  upd();

  /* 중첩 루프 블록도 */
  const cf = $('casc-fig'), cs = L.canvas(cf, drawC); let off = 0;
  function drawC() {
    const P = L.P(), c = cs.ctx, W = cs.W, H = cs.H, y = H * 0.42;
    const blocks = [['위치 PID', 'P'], ['속도 PI', 'V'], ['전류 PI', 'I'], ['드라이버·모터', 'M'], ['관절·부하', 'J']];
    const bw = (W - 60) / 7.2, gap = bw * 0.55; let x = 30;
    const pos = [];
    L.text(c, 'r', 12, y, P.ink, { w: 700 });
    blocks.forEach((b, i) => {
      if (i < 3) { const sx = x + 12; c.strokeStyle = P.ink; c.lineWidth = 1.5; c.beginPath(); c.arc(sx, y, 9, 0, 7); c.stroke(); L.text(c, 'Σ', sx, y, P.ink, { align: 'center', size: 12, halo: false }); pos.push({ sum: sx }); x += 26; }
      const bx = x + 8; c.fillStyle = i === 2 ? P.soft : P.panel; c.strokeStyle = P.ink; c.lineWidth = 1.5; c.beginPath(); c.roundRect(bx, y - 22, bw, 44, 8); c.fill(); c.stroke();
      L.text(c, b[0], bx + bw / 2, y, P.ink, { align: 'center', size: 12, w: 600, halo: false });
      pos[pos.length - 1 >= i ? i : pos.length] = Object.assign(pos[i] || {}, { x0: bx, x1: bx + bw });
      x = bx + bw + gap * 0.5;
    });
    c.setLineDash([7, 6]);
    const flow = (x0, x1, yy, sp) => { c.lineDashOffset = -off * sp; c.beginPath(); c.moveTo(x0, yy); c.lineTo(x1, yy); c.stroke(); };
    c.strokeStyle = P.acc; c.lineWidth = 2;
    let prev = 20; pos.forEach((p, i) => { if (p.sum) { flow(prev, p.sum - 9, y, 1); flow(p.sum + 9, p.x0, y, 1); } else flow(prev, p.x0, y, 1); prev = p.x1; });
    flow(prev, W - 14, y, 1); L.text(c, 'y', W - 10, y - 14, P.ink, { w: 700, align: 'right' });
    const fb = [[2, 0.70, '전류 센서 (가장 빠름)', 3], [1, 0.82, '엔코더 속도', 2], [0, 0.94, '엔코더 위치 y_m', 1]];
    fb.forEach(([k, yy, lab, sp]) => {
      const from = k === 2 ? pos[3].x1 - 10 : pos[4].x1 - 10, Y = H * yy, sx = pos[k].sum;
      c.strokeStyle = [P.z, P.y, P.x][k]; c.lineWidth = 1.6;
      c.lineDashOffset = off * sp; c.beginPath(); c.moveTo(from, y + 22); c.lineTo(from, Y); c.lineTo(sx, Y); c.lineTo(sx, y + 9); c.stroke();
      L.text(c, lab, (from + sx) / 2, Y - 9, [P.z, P.y, P.x][k], { align: 'center', size: 12, w: 600 });
    });
    c.setLineDash([]); c.lineDashOffset = 0;
    L.text(c, 'v_ref', pos[0].x1 + 4, y - 30, P.mut, { size: 12 }); L.text(c, 'i_ref (토크)', pos[1].x1 + 4, y - 30, P.mut, { size: 12 });
    L.text(c, '외란: 하중·마찰', pos[4].x0, y - 36, P.bad, { size: 12 });
  }
  L.loop(cf, dt => { if (L.reduce) return; off += dt * 30; cs.redraw(); });
}

/* ---------- 8. 궤적 ---------- */
{
  const fig = $('tj-fig'), st = L.canvas(fig, draw); let cur = 0, G = null;
  function gen() {
    const D = L.val('tj-D'), vm = L.val('tj-v'), am = L.val('tj-a'), prof = $('tj-prof').value, dt = 0.005;
    let ta = vm / am, tc, vp = vm, tri = false;
    if (D < vm * ta) { ta = Math.sqrt(D / am); vp = am * ta; tc = 0; tri = true; } else tc = (D - vm * ta) / vm;
    const Ttr = 2 * ta + tc, vTrap = t => t < 0 ? 0 : t < ta ? am * t : t < ta + tc ? vp : t < Ttr ? vp - am * (t - ta - tc) : 0;
    let ts = [], v = [];
    if (prof === 'cubic') { const T = L.val('tj-T'); for (let t = 0; t <= T + 1e-9; t += dt) { ts.push(t); v.push(6 * D / T ** 2 * t - 6 * D / T ** 3 * t * t); } }
    else if (prof === 's') { const tj = L.val('tj-j'), n = Math.round(tj / dt); const raw = []; for (let t = 0; t <= Ttr + tj + 1e-9; t += dt) { ts.push(t); raw.push(vTrap(t)); } for (let i = 0; i < raw.length; i++) { let s = 0; for (let k = 0; k < n; k++) s += i - k >= 0 ? raw[i - k] : 0; v.push(s / n); } }
    else for (let t = 0; t <= Ttr + 1e-9; t += dt) { ts.push(t); v.push(vTrap(t)); }
    const q = [], a = []; let acc = 0; v.forEach((x, i) => { acc += i ? (x + v[i - 1]) / 2 * dt : 0; q.push(acc); a.push(i ? (x - v[i - 1]) / dt : 0); });
    return { ts, v, q, a, D, vm, am, ta, tc, vp, tri, Ttr, prof, T: ts[ts.length - 1] };
  }
  function draw() {
    if (!G) G = gen();
    const P = L.P(), c = st.ctx, W = st.W, H = st.H, h = (H - 60) / 3, x = 54, w = W - x - 18, T = G.T;
    const iq = Math.min(G.ts.length - 1, Math.floor(cur / T * G.ts.length));
    const p1 = L.plot(c, { x, y: 22, w, h: h - 26 }, { xr: [0, T], yr: [0, G.D * 1.1], ylab: '위치 q (rad)', series: [{ xs: G.ts, ys: G.q, color: P.ink, w: 2.2 }], hlines: [{ y: G.D, color: P.mut, label: `D = ${fmt(G.D, 2)}` }] });
    const vmax = Math.max(...G.v) * 1.25 || 1;
    const segs = G.prof === 'trap' ? [[0, G.ta, P.soft], [G.ta, G.ta + G.tc, 'rgba(29,99,216,.16)'], [G.ta + G.tc, G.Ttr, P.soft]] : [];
    const p2 = L.plot(c, { x, y: 22 + h, w, h: h - 26 }, { xr: [0, T], yr: [0, vmax], ylab: '속도 v (rad/s) · 넓이 = 변위', series: [{ xs: G.ts, ys: G.v, color: P.acc, w: 2.4, fill: G.prof === 'trap' ? null : P.soft }] });
    segs.forEach(([t0, t1, col]) => { if (t1 - t0 < 1e-6) return; c.fillStyle = col; c.beginPath(); c.moveTo(p2.X(t0), p2.Y(0)); for (let i = 0; i < G.ts.length; i++) if (G.ts[i] >= t0 && G.ts[i] <= t1) c.lineTo(p2.X(G.ts[i]), p2.Y(G.v[i])); c.lineTo(p2.X(t1), p2.Y(0)); c.fill(); });
    if (G.prof === 'trap') {
      const A1 = 0.5 * G.vp * G.ta, A2 = G.vp * G.tc;
      L.text(c, fmt(A1, 3), p2.X(G.ta * 0.66), p2.Y(G.vp * 0.3), P.ink, { align: 'center', w: 700 });
      if (G.tc > 0.05) L.text(c, fmt(A2, 3), p2.X(G.ta + G.tc / 2), p2.Y(G.vp * 0.45), P.ink, { align: 'center', w: 700 });
      L.text(c, fmt(A1, 3), p2.X(G.Ttr - G.ta * 0.66), p2.Y(G.vp * 0.3), P.ink, { align: 'center', w: 700 });
      L.plot(c, { x, y: 22 + h, w, h: h - 26 }, { xr: [0, T], yr: [0, vmax], series: [{ xs: G.ts, ys: G.v, color: P.acc, w: 2.4 }] });
    }
    const am = Math.max(...G.a.map(Math.abs)) * 1.25 || 1;
    const p3 = L.plot(c, { x, y: 22 + 2 * h, w, h: h - 26 }, { xr: [0, T], yr: [-am, am], ylab: '가속도 a (rad/s²) = v의 기울기', xlab: 't (s)', series: [{ xs: G.ts, ys: G.a, color: P.z, w: 2 }] });
    c.strokeStyle = P.ink; c.lineWidth = 1; c.setLineDash([2, 3]); c.beginPath(); c.moveTo(p1.X(G.ts[iq]), 18); c.lineTo(p1.X(G.ts[iq]), H - 30); c.stroke(); c.setLineDash([]);
    [[p1, G.q], [p2, G.v], [p3, G.a]].forEach(([p, ys]) => { c.fillStyle = P.acc; c.beginPath(); c.arc(p.X(G.ts[iq]), p.Y(ys[iq]), 4.5, 0, 7); c.fill(); });
  }
  function out() {
    let h;
    if (G.prof === 'trap') h = `<div class="k">사다리꼴</div>t_a = v_max / a_max = ${fmt(G.vm, 2)} / ${fmt(G.am, 2)} = <b>${fmt(G.ta, 3)} s</b><br>${G.tri ? `<span class="bad">D &lt; v_max·t_a → 최고속도에 못 미침 → 삼각형</span><br>t_a = √(D/a_max) = ${fmt(G.ta, 3)} s, v_peak = ${fmt(G.vp, 3)}<br>` : `t_c = (D − v_max t_a)/v_max = <b>${fmt(G.tc, 3)} s</b><br>`}T = 2t_a + t_c = <b>${fmt(G.Ttr, 3)} s</b><br>넓이: ${fmt(0.5 * G.vp * G.ta, 3)} + ${fmt(G.vp * G.tc, 3)} + ${fmt(0.5 * G.vp * G.ta, 3)} = <b>${fmt(G.q[G.q.length - 1], 3)} rad</b> = D <span class="ok">✓</span>`;
    else if (G.prof === 's') { const tj = L.val('tj-j'); h = `<div class="k">S-curve (사다리꼴 가속도)</div>t_j = ${fmt(tj, 2)} s 동안 가속도를 서서히 올림<br>jerk ≈ a_max / t_j = <b>${fmt(G.am / tj, 2)} rad/s³</b><br>총 시간 T = ${fmt(G.Ttr, 2)} + ${fmt(tj, 2)} = <b>${fmt(G.T, 3)} s</b> (조금 느려지는 대신 부드러움)<br>변위 = <b>${fmt(G.q[G.q.length - 1], 3)}</b> rad`; }
    else { const T = L.val('tj-T'); h = `<div class="k">3차 다항식, 시작·끝 속도 0</div>q(t) = (3D/T²)t² − (2D/T³)t³<br>a₂ = 3D/T² = <b>${fmt(3 * G.D / T ** 2, 4)}</b>, a₃ = −2D/T³ = <b>${fmt(-2 * G.D / T ** 3, 4)}</b><br>v_max = 1.5D/T = <b>${fmt(1.5 * G.D / T, 3)}</b> rad/s ${1.5 * G.D / T > G.vm ? '<span class="bad">(v_max 한계 초과)</span>' : ''}<br>a(0) = 6D/T² = <b>${fmt(6 * G.D / T ** 2, 3)}</b> rad/s² ${6 * G.D / T ** 2 > G.am ? '<span class="bad">(a_max 한계 초과)</span>' : ''}`; }
    $('tj-out').innerHTML = h;
  }
  const upd = () => { G = gen(); cur = 0; out(); st.redraw(); };
  L.bind(['tj-D', 'tj-v', 'tj-a', 'tj-j', 'tj-T'], upd); $('tj-prof').addEventListener('change', upd);
  document.querySelectorAll('[data-tj]').forEach(b => b.addEventListener('click', () => { const tri = b.dataset.tj === 'tri'; $('tj-prof').value = 'trap'; L.setv('tj-D', tri ? 0.3 : 1); L.setv('tj-v', tri ? 1 : 0.5); L.setv('tj-a', 0.5); upd(); }));
  L.loop(fig, dt => { cur += dt; if (cur > G.T + 0.8) cur = 0; st.redraw(); });
  upd();

  /* 추종 오차 */
  const tf = $('tk-fig'), ts2 = L.canvas(tf, drawT); let K = null;
  function simT() {
    const tau = L.val('tk-tau'), ff = $('tk-ff').checked, dt = 0.002, A = 0.5, w = Math.PI / 2; let q = 0; const t = [], r = [], y = [], e = [];
    for (let k = 0; k <= 8 / dt; k++) {
      const tt = k * dt, rr = A * Math.sin(w * tt), rd = A * w * Math.cos(w * tt), u = rr + (ff ? 0.8 * tau * rd : 0);
      q += tau > 0 ? (u - q) / tau * dt : 0; if (tau === 0) q = u;
      if (k % 4 === 0) { t.push(tt); r.push(rr); y.push(q); e.push(rr - q); }
    }
    const peak = Math.max(...e.map(Math.abs)), rms = Math.sqrt(e.reduce((a, v) => a + v * v, 0) / e.length);
    return { t, r, y, e, peak, rms };
  }
  function drawT() {
    if (!K) K = simT();
    const P = L.P(), c = ts2.ctx, W = ts2.W, H = ts2.H, h = (H - 50) / 2;
    L.plot(c, { x: 50, y: 22, w: W - 66, h: h - 20 }, { xr: [0, 8], yr: [-0.65, 0.65], ylab: '기준 q_ref(점선)와 실제 q (rad)', series: [{ xs: K.t, ys: K.r, color: P.mut, w: 1.6, dash: [5, 4] }, { xs: K.t, ys: K.y, color: P.acc, w: 2.2 }] });
    const m = Math.max(0.15, K.peak * 1.3);
    L.plot(c, { x: 50, y: 22 + h + 10, w: W - 66, h: h - 20 }, { xr: [0, 8], yr: [-m, m], ylab: '오차 e(t) (rad)', xlab: 't (s)', series: [{ xs: K.t, ys: K.e, color: P.z, w: 2 }], hlines: [{ y: K.peak, color: P.bad, label: `peak ${fmt(K.peak, 3)}` }, { y: K.rms, color: P.ok, label: `RMS ${fmt(K.rms, 3)}` }] });
  }
  const updT = () => { K = simT(); $('tk-out').innerHTML = L.kpi([['Peak', fmt(K.peak, 3) + ' rad'], ['RMS', fmt(K.rms, 3) + ' rad']]) + `Peak = max|e| = <b>${fmt(K.peak, 3)} rad</b><br>RMS = √(Σe²/N) = <b>${fmt(K.rms, 3)} rad</b><br><span class="k">RMS/Peak = ${fmt(K.rms / K.peak, 3)} (사인파면 약 0.707)</span>`; ts2.redraw(); };
  L.bind(['tk-tau'], updT); $('tk-ff').addEventListener('change', updT); updT();
}

/* ---------- 9. 임피던스 ---------- */
{
  const fig = $('im-fig'), st = L.canvas(fig, draw); let S = null, cur = 0;
  function sim() {
    const M = L.val('im-M'), D = L.val('im-D'), K = L.val('im-K'), F = L.val('im-F'), dt = 0.0005; let x = 0, v = 0; const t = [], xs = [];
    for (let k = 0; k <= 3 / dt; k++) { const tt = k * dt, f = tt >= 0.3 ? F : 0; v += (f - D * v - K * x) / M * dt; x += v * dt; if (k % 10 === 0) { t.push(tt); xs.push(x * 1000); } }
    const ss = F / K * 1000, mx = Math.max(...xs), z = D / (2 * Math.sqrt(M * K));
    let settle = NaN; for (let i = xs.length - 1; i >= 0; i--) if (Math.abs(xs[i] - ss) > 0.02 * Math.max(ss, 1e-9)) { settle = t[i] - 0.3; break; }
    return { t, xs, ss, mx, z, wn: Math.sqrt(K / M), M, D, K, F, settle };
  }
  function draw() {
    if (!S) S = sim();
    const P = L.P(), c = st.ctx, W = st.W, H = st.H, ah = Math.min(170, H * 0.38);
    const i = Math.min(S.t.length - 1, Math.floor(cur / 3 * S.t.length)), x = S.xs[i];
    const wallX = 30, rest = W * 0.55, mmScale = Math.min(4, (W * 0.3) / Math.max(1, S.ss * 1.6, S.mx)), bx = rest + x * mmScale, y = ah / 2 + 10;
    c.fillStyle = P.mut; c.fillRect(wallX - 14, 20, 14, ah - 20);
    for (let k = 0; k < 8; k++) { c.strokeStyle = P.bg; c.beginPath(); c.moveTo(wallX - 14, 24 + k * 18); c.lineTo(wallX, 38 + k * 18); c.stroke(); }
    // 스프링
    const sy = y - 22; c.strokeStyle = P.ink; c.lineWidth = 2; c.beginPath(); c.moveTo(wallX, sy); const nC = 10, seg = (bx - 40 - wallX - 20) / nC; c.lineTo(wallX + 10, sy);
    for (let k = 0; k < nC; k++) c.lineTo(wallX + 10 + seg * (k + 0.5), sy + (k % 2 ? 10 : -10)); c.lineTo(bx - 40, sy); c.stroke();
    L.text(c, 'K', (wallX + bx - 40) / 2, sy - 22, P.ink, { w: 700, align: 'center' });
    // 댐퍼
    const dy = y + 22, mid = (wallX + bx - 40) / 2; c.beginPath(); c.moveTo(wallX, dy); c.lineTo(mid - 20, dy); c.moveTo(mid - 20, dy - 12); c.lineTo(mid - 20, dy + 12); c.moveTo(mid - 30, dy - 14); c.lineTo(mid + 18, dy - 14); c.moveTo(mid - 30, dy + 14); c.lineTo(mid + 18, dy + 14); c.moveTo(mid + 18, dy - 14); c.lineTo(mid + 18, dy + 14); c.moveTo(mid - 20, dy); c.lineTo(bx - 40, dy); c.stroke();
    L.text(c, 'D', mid, dy + 28, P.ink, { w: 700, align: 'center' });
    c.fillStyle = P.soft; c.strokeStyle = P.ink; c.lineWidth = 2; c.beginPath(); c.roundRect(bx - 40, y - 40, 80, 80, 10); c.fill(); c.stroke(); L.text(c, 'M', bx, y, P.ink, { w: 700, align: 'center', size: 16 });
    c.strokeStyle = P.ghost; c.setLineDash([4, 4]); c.beginPath(); c.moveTo(rest, y - 52); c.lineTo(rest, y + 50); c.stroke(); c.beginPath(); c.moveTo(rest + S.ss * mmScale, y - 52); c.lineTo(rest + S.ss * mmScale, y + 50); c.stroke(); c.setLineDash([]);
    L.text(c, '원위치', rest, y - 60, P.mut, { align: 'center', size: 12 }); L.text(c, 'F/K', rest + S.ss * mmScale, y + 60, P.ok, { align: 'center', size: 12, w: 700 });
    if (S.t[i] >= 0.3 && S.F > 0) { L.arrow(c, bx + 40, y, bx + 40 + 20 + S.F * 3, y, P.z, 4, 12); L.text(c, `F = ${fmt(S.F, 1)} N`, bx + 48, y - 18, P.z, { w: 700 }); }
    L.text(c, `Δx = ${fmt(x, 1)} mm`, bx, y + 56, P.acc, { align: 'center', w: 700 });
    const top = ah + 34, m = Math.max(S.ss * 1.2, S.mx * 1.1, 1);
    const p = L.plot(c, { x: 54, y: top, w: W - 70, h: H - top - 30 }, { xr: [0, 3], yr: [Math.min(0, ...S.xs), m], ylab: 'Δx (mm)', xlab: 't (s)', series: [{ xs: S.t, ys: S.xs, color: P.acc, w: 2.4 }], hlines: [{ y: S.ss, color: P.ok, label: `F/K = ${fmt(S.ss, 1)} mm` }] });
    c.fillStyle = P.ink; c.beginPath(); c.arc(p.X(S.t[i]), p.Y(x), 5, 0, 7); c.fill();
  }
  const upd = () => { S = sim(); cur = 0; $('im-out').innerHTML = L.kpi([['정상변위 Δx = F/K', fmt(S.ss, 1) + ' mm'], ['감쇠비 ζ', fmt(S.z, 2), S.z < 1 ? 'bad' : 'ok']]) + `정상변위 Δx = F/K = ${fmt(S.F, 1)} / ${fmt(S.K, 0)} = <b>${fmt(S.ss / 1000, 4)} m (${fmt(S.ss, 1)} mm)</b><br>최대 변위 = ${fmt(S.mx, 1)} mm · 오버슈트 ${fmt(Math.max(0, (S.mx - S.ss) / S.ss * 100), 1)} %<br>보충: ζ = D/(2√(MK)) = <b>${fmt(S.z, 2)}</b> ${S.z < 1 ? '(감쇠 부족 → 진동)' : S.z > 1.02 ? '(과감쇠 → 느림)' : '(임계감쇠)'} · ω_n = √(K/M) = ${fmt(S.wn, 2)} rad/s<br>정착시간 ±2% ≈ ${isFinite(S.settle) ? fmt(S.settle, 2) + ' s' : '—'}<br><span class="k">D를 바꿔도 F/K는 그대로입니다</span>`; st.redraw(); };
  L.bind(['im-M', 'im-D', 'im-K', 'im-F'], upd);
  const PR = { lec: [1, 12, 100, 5], soft: [1, 6, 30, 5], under: [1, 2, 100, 5] };
  document.querySelectorAll('[data-im]').forEach(b => b.addEventListener('click', () => { const p = PR[b.dataset.im];['im-M', 'im-D', 'im-K', 'im-F'].forEach((id, i) => L.setv(id, p[i])); upd(); }));
  $('im-go').addEventListener('click', () => { cur = 0; });
  L.loop(fig, dt => { cur = Math.min(cur + dt * 0.8, 3); st.redraw(); });
  upd();
}

/* ---------- 10. 차동구동 ---------- */
{
  const fig = $('dd-fig'), st = L.canvas(fig, draw);
  let tru, odo, trT, trO, nR = 0, nL = 0;
  function reset() { tru = { x: -1.5, y: -0.8, th: 0.3 }; odo = { ...tru }; trT = []; trO = []; }
  reset();
  function step(dt) {
    const wr = L.val('dd-wr'), wl = L.val('dd-wl'), r = L.val('dd-r'), b = L.val('dd-b'), sl = L.val('dd-slip') / 100;
    nR = 0.95 * nR + 0.05 * (rnd() * 2 - 1); nL = 0.95 * nL + 0.05 * (rnd() * 2 - 1);
    const eR = wr * (1 - sl * (0.5 + 2 * nR)), eL = wl * (1 - sl * (0.5 + 2 * nL));
    const mv = (s, a, bb) => { const v = r * (a + bb) / 2, w = r * (a - bb) / b; s.x += v * Math.cos(s.th) * dt; s.y += v * Math.sin(s.th) * dt; s.th += w * dt; };
    mv(tru, eR, eL); mv(odo, wr, wl);
    trT.push([tru.x, tru.y]); trO.push([odo.x, odo.y]); if (trT.length > 3000) { trT.shift(); trO.shift(); }
    if (Math.abs(tru.x) > 4 || Math.abs(tru.y) > 3) reset();
  }
  function draw() {
    const P = L.P(), c = st.ctx, W = st.W, H = st.H, sc = Math.min(W / 7, H / 5), X = x => W / 2 + x * sc, Y = y => H / 2 - y * sc;
    c.strokeStyle = P.line; c.lineWidth = 1; for (let g = -4; g <= 4; g += 0.5) { c.beginPath(); c.moveTo(X(g), 0); c.lineTo(X(g), H); c.stroke(); c.beginPath(); c.moveTo(0, Y(g)); c.lineTo(W, Y(g)); c.stroke(); }
    const line = (tr, col, dash, w) => { c.strokeStyle = col; c.lineWidth = w; c.setLineDash(dash); c.beginPath(); tr.forEach((p, i) => i ? c.lineTo(X(p[0]), Y(p[1])) : c.moveTo(X(p[0]), Y(p[1]))); c.stroke(); c.setLineDash([]); };
    line(trT, P.ink, [], 2.2); line(trO, P.acc, [6, 5], 2.2);
    const wr = L.val('dd-wr'), wl = L.val('dd-wl'), r = L.val('dd-r'), b = L.val('dd-b'), v = r * (wr + wl) / 2, w = r * (wr - wl) / b;
    if (Math.abs(w) > 1e-3 && Math.abs(v / w) < 6) { const R = v / w, ix = tru.x - R * Math.sin(tru.th), iy = tru.y + R * Math.cos(tru.th); c.strokeStyle = P.ghost; c.setLineDash([3, 5]); c.beginPath(); c.arc(X(ix), Y(iy), Math.abs(R) * sc, 0, 7); c.stroke(); c.setLineDash([]); c.fillStyle = P.mut; c.beginPath(); c.arc(X(ix), Y(iy), 4, 0, 7); c.fill(); L.text(c, 'ICC', X(ix) + 6, Y(iy) - 10, P.mut, { size: 12 }); }
    const robot = (s, ghost) => {
      c.save(); c.translate(X(s.x), Y(s.y)); c.rotate(-s.th); const rr = b / 2 * sc;
      if (ghost) { c.strokeStyle = P.acc; c.setLineDash([4, 3]); c.lineWidth = 2; c.beginPath(); c.arc(0, 0, rr, 0, 7); c.stroke(); c.setLineDash([]); }
      else {
        c.fillStyle = P.panel; c.strokeStyle = P.ink; c.lineWidth = 2; c.beginPath(); c.arc(0, 0, rr, 0, 7); c.fill(); c.stroke();
        c.fillStyle = P.ink; const wl2 = Math.max(10, r * 2 * sc); c.fillRect(-wl2 / 2, -rr - 5, wl2, 8); c.fillRect(-wl2 / 2, rr - 3, wl2, 8);
        L.arrow(c, 0, 0, rr * 0.9, 0, P.acc, 3);
        L.text(c, 'L', 0, rr + 16, P.mut, { size: 12, align: 'center' }); L.text(c, 'R', 0, -rr - 16, P.mut, { size: 12, align: 'center' });
      }
      c.restore();
    };
    robot(odo, true); robot(tru, false);
    const err = Math.hypot(tru.x - odo.x, tru.y - odo.y);
    $('dd-out').innerHTML = L.kpi([['v', fmt(v, 2) + ' m/s'], ['ω', fmt(w, 2) + ' rad/s'], ['오도메트리 오차', fmt(err * 100, 1) + ' cm', err > 0.05 ? 'bad' : '']]) + `v = r(ω_R+ω_L)/2 = ${fmt(r, 3)}·(${fmt(wr, 1)}+${fmt(wl, 1)})/2 = <b>${fmt(v, 3)} m/s</b><br>ω = r(ω_R−ω_L)/b = ${fmt(r, 3)}·(${fmt(wr - wl, 1)})/${fmt(b, 2)} = <b>${fmt(w, 3)} rad/s</b> ${w > 1e-3 ? '(좌회전)' : w < -1e-3 ? '(우회전)' : ''}<br>회전반경 R = v/ω = <b>${Math.abs(w) < 1e-3 ? '∞ (직진)' : fmt(v / w, 3) + ' m'}</b>${Math.abs(v) < 1e-3 && Math.abs(w) > 1e-3 ? ' → 제자리 회전' : ''}<br>오도메트리 오차 = <b>${fmt(err * 100, 1)} cm</b> <span class="k">(시간이 갈수록 누적)</span>`;
  }
  L.bind(['dd-wr', 'dd-wl', 'dd-r', 'dd-b', 'dd-slip'], () => st.redraw());
  const PR = { st: [6, 6], spin: [5, -5], circ: [8, 5] };
  document.querySelectorAll('[data-dd]').forEach(b => b.addEventListener('click', () => { const p = PR[b.dataset.dd]; L.setv('dd-wr', p[0]); L.setv('dd-wl', p[1]); reset(); }));
  $('dd-reset').addEventListener('click', reset);
  L.loop(fig, dt => { for (let k = 0; k < 4; k++) step(dt / 4); st.redraw(); });
}

/* ---------- 11. 센서 ---------- */
{
  const fig = $('enc-fig'), st = L.canvas(fig, draw); let ang = 0, hist = [], cnt = 0, prevAB = null;
  const N = 8, pitch = 2 * Math.PI / N;
  const sig = (a, off) => { const u = ((off - a) / pitch % 1 + 1) % 1; return u < 0.5 ? 1 : 0; };
  const Zs = a => { const u = ((Math.PI / 2 - a) % (2 * Math.PI) + 2 * Math.PI) % (2 * Math.PI); return u < 0.12 ? 1 : 0; };
  function tick(dt) {
    ang += L.val('enc-sp') * 2 * Math.PI * dt;
    const A = sig(ang, Math.PI / 2), B = sig(ang, Math.PI / 2 - pitch / 4), Z = Zs(ang);
    const ab = A * 2 + B; if (prevAB !== null && ab !== prevAB) { const seq = [0, 1, 3, 2], i0 = seq.indexOf(prevAB), i1 = seq.indexOf(ab); cnt += ((i1 - i0 + 4) % 4 === 1) ? -1 : ((i1 - i0 + 4) % 4 === 3 ? 1 : 0); }
    prevAB = ab; hist.push([A, B, Z]); if (hist.length > 240) hist.shift();
  }
  function draw() {
    const P = L.P(), c = st.ctx, W = st.W, H = st.H, wide = W > 560, R = Math.min(wide ? W * 0.2 : W * 0.28, H * 0.4), cx = wide ? R + 24 : W / 2, cy = wide ? H / 2 : R + 16, abs = $('enc-abs').checked;
    if (!abs) {
      c.fillStyle = P.panel; c.strokeStyle = P.ink; c.lineWidth = 2; c.beginPath(); c.arc(cx, cy, R, 0, 7); c.fill(); c.stroke();
      for (let k = 0; k < N; k++) { const a0 = ang + k * pitch; c.fillStyle = P.ink; c.beginPath(); c.arc(cx, cy, R * 0.95, -a0, -(a0 + pitch / 2), true); c.arc(cx, cy, R * 0.72, -(a0 + pitch / 2), -a0, false); c.closePath(); c.fill(); }
      c.fillStyle = P.z; c.beginPath(); c.arc(cx, cy, R * 0.6, -ang - Math.PI / 2 + 0.06, -ang - Math.PI / 2 - 0.06, true); c.arc(cx, cy, R * 0.5, -ang - Math.PI / 2 - 0.06, -ang - Math.PI / 2 + 0.06); c.fill();
    } else {
      for (let ring = 0; ring < 4; ring++) {
        const r1 = R * (1 - ring * 0.18), r0 = r1 - R * 0.16;
        for (let k = 0; k < 16; k++) { const g = k ^ (k >> 1), bit = (g >> (3 - ring)) & 1; const a0 = ang + k * 2 * Math.PI / 16, a1 = a0 + 2 * Math.PI / 16; c.fillStyle = bit ? P.ink : P.panel; c.beginPath(); c.arc(cx, cy, r1, -a0, -a1, true); c.arc(cx, cy, r0, -a1, -a0); c.closePath(); c.fill(); }
      }
      c.strokeStyle = P.ink; c.lineWidth = 2; c.beginPath(); c.arc(cx, cy, R, 0, 7); c.stroke();
    }
    c.fillStyle = P.bg; c.beginPath(); c.arc(cx, cy, R * 0.22, 0, 7); c.fill(); c.strokeStyle = P.ink; c.stroke();
    const sens = (a, lab, col) => { const x = cx + R * 0.84 * Math.cos(a), y = cy - R * 0.84 * Math.sin(a); c.fillStyle = col; c.beginPath(); c.arc(x, y, 6, 0, 7); c.fill(); L.text(c, lab, x, y - 16, col, { w: 700, align: 'center' }); };
    if (!abs) { sens(Math.PI / 2, 'A', P.acc); sens(Math.PI / 2 - pitch / 4, 'B', P.z); }
    else { c.strokeStyle = P.acc; c.lineWidth = 3; c.beginPath(); c.moveTo(cx, cy - R * 0.25); c.lineTo(cx, cy - R - 8); c.stroke(); L.text(c, '읽기선', cx, cy - R - 18, P.acc, { w: 700, align: 'center' }); }
    if (!abs) {
      const px = wide ? cx + R + 40 : 40, pw = W - px - 16, py = wide ? 30 : cy + R + 30, rh = Math.min(46, (H - py - 20) / 3.4);
      ['A', 'B', 'Z'].forEach((nm, j) => {
        const y0 = py + j * (rh + 14) + rh; L.text(c, nm, px - 16, y0 - rh / 2, [P.acc, P.z, P.mut][j], { w: 700, align: 'center' });
        c.strokeStyle = [P.acc, P.z, P.mut][j]; c.lineWidth = 2; c.beginPath();
        hist.forEach((h, i) => { const x = px + (i / 240) * pw, y = y0 - h[j] * rh * 0.8; if (!i) c.moveTo(x, y); else { const yp = y0 - hist[i - 1][j] * rh * 0.8; if (yp !== y) c.lineTo(x, yp); c.lineTo(x, y); } }); c.stroke();
      });
      L.text(c, '← 과거   시간   현재 →', px + pw / 2, py + 3 * (rh + 14) + 8, P.mut, { align: 'center', size: 12 });
    }
    const sp = L.val('enc-sp'), k = Math.floor((((ang % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI)) / (2 * Math.PI / 16)), kk = (16 - k) % 16, g = kk ^ (kk >> 1);
    $('enc-out').innerHTML = abs ? `<div class="k">절대형: 위치마다 고유 코드</div>칸 번호 k = <b>${kk}</b> / 16 · Gray 코드 = <b>${g.toString(2).padStart(4, '0')}</b><br><span class="k">이웃 칸은 1비트만 달라서 읽기 오류가 적습니다. 전원을 다시 켜도 바로 절대 위치를 압니다.</span>`
      : `<div class="k">증분형: A/B 펄스 (90° 위상차) + Z 기준 펄스</div>누적 카운트 = <b>${cnt}</b> <span class="k">(4체배, 1회전 = ${4 * N} 카운트)</span><br>방향: <b>${sp > 0 ? 'B가 A보다 앞섬 → 한쪽 방향' : sp < 0 ? 'A가 B보다 앞섬 → 반대 방향' : '정지'}</b><br><span class="k">A/B 위상차로 방향, 펄스 수로 변화량, Z로 1회전 기준점. 전원을 다시 켜면 기준을 복원해야 합니다.</span>`;
  }
  L.bind(['enc-sp'], () => st.redraw()); $('enc-abs').addEventListener('change', () => st.redraw());
  L.loop(fig, dt => { tick(dt); st.redraw(); });

  /* IMU */
  const imf = $('imu-fig'), is = L.canvas(imf, drawI);
  function drawI() {
    const P = L.P(), c = is.ctx, W = is.W, H = is.H, wide = W > 560, b = L.val('imu-b'), ax = L.val('imu-ax');
    seed = 3; const ts = [], ys = []; let y = 0; for (let t = 0; t <= 60; t += 0.1) { y += (b + randn() * 0.6) * 0.1; ts.push(t); ys.push(y); }
    const box = wide ? { x: 50, y: 26, w: W * 0.55 - 60, h: H - 60 } : { x: 50, y: 26, w: W - 66, h: H * 0.5 - 50 };
    L.plot(c, box, { xr: [0, 60], yr: [Math.min(-5, ...ys), Math.max(10, ...ys) * 1.1], ylab: 'yaw (°): 정지 중 자이로 적분', xlab: 't (s)', series: [{ xs: [0, 60], ys: [0, 0], color: P.ink, w: 2 }, { xs: ts, ys, color: P.acc, w: 2 }], labels: [{ t: '실제 0°', x: 2, y: -2.5, color: P.ink }, { t: `추정 ${fmt(ys[ys.length - 1], 1)}°`, x: 40, y: ys[400] + 3, color: P.acc }] });
    const cx = wide ? W * 0.78 : W / 2, cy = wide ? H / 2 : H * 0.75, s = Math.min(wide ? W * 0.18 : W * 0.3, H * 0.22);
    const est = Math.atan2(ax, 9.81);
    c.fillStyle = P.panel; c.strokeStyle = P.ink; c.lineWidth = 2; c.beginPath(); c.roundRect(cx - s * 0.6, cy - s * 0.25, s * 1.2, s * 0.5, 8); c.fill(); c.stroke();
    c.strokeStyle = P.line; c.beginPath(); c.moveTo(cx - s * 1.2, cy + s * 0.25); c.lineTo(cx + s * 1.2, cy + s * 0.25); c.stroke();
    L.arrow(c, cx, cy, cx, cy + s * 0.9, P.z, 2.5); L.text(c, 'g', cx + 8, cy + s * 0.9, P.z, { w: 700 });
    L.arrow(c, cx, cy, cx + ax / 9.81 * s * 0.9, cy, P.acc, 2.5); L.text(c, 'a_x', cx + ax / 9.81 * s * 0.9 + (ax >= 0 ? 6 : -30), cy - 12, P.acc, { w: 700 });
    c.strokeStyle = P.bad; c.setLineDash([5, 4]); c.lineWidth = 2; c.beginPath(); c.moveTo(cx, cy); c.lineTo(cx - Math.sin(est) * s * 1.1, cy - Math.cos(est) * s * 1.1); c.stroke(); c.setLineDash([]);
    L.text(c, `가속도계가 보는 '위쪽' → 기울기 오인 ${fmt(est * R2D, 1)}°`, cx, cy - s * 1.25, P.bad, { align: 'center', size: 12, w: 600 });
    $('imu-out').innerHTML = `60초 뒤 yaw 오차 ≈ 편향 × 시간 = ${fmt(b, 2)} × 60 = <b>${fmt(b * 60, 1)}°</b> <span class="k">(+ 잡음 누적)</span><br>정지 상태 가속도계 출력 = 중력에 대응하는 비력 9.81 m/s² <span class="k">(0이 아님)</span><br>수평 가속 중 기울기 추정 atan(a_x/g) = <b>${fmt(est * R2D, 1)}°</b> (실제 0°) → <span class="bad">보정·센서융합 필요</span>`;
  }
  L.bind(['imu-b', 'imu-ax'], () => is.redraw());
  function tof() { const v = +$('tof-m').value, dt = L.val('tof-dt'), lidar = v > 1e6, el = $('tof-dt'); el.dataset.u = lidar ? ' ns' : ' ms'; $('tof-u').textContent = el.value + el.dataset.u; const sec = dt * (lidar ? 1e-9 : 1e-3), d = v * sec / 2; $('tof-out').innerHTML = `d = ${lidar ? '3×10⁸' : '343'} × ${dt} ${lidar ? 'ns' : 'ms'} / 2 = <b>${fmt(d, 3)} m</b><br><span class="k">왕복이라 2로 나눕니다. ${lidar ? '빛은 1 ns에 약 15 cm(왕복 기준)' : '소리는 온도에 따라 속도가 바뀜'}</span>`; }
  L.bind(['tof-dt'], tof); $('tof-m').addEventListener('change', tof); tof();
}

/* ---------- 12. 보행 ---------- */
{
  const fig = $('lg-fig'), st = L.canvas(fig, draw); let t = 0, run = true, com = [0, 0];
  const feet = [['LF', 0.35, 0.2], ['RF', 0.35, -0.2], ['LH', -0.35, 0.2], ['RH', -0.35, -0.2]];
  const G = { crawl: { ph: { LF: 0, RH: 0.25, RF: 0.5, LH: 0.75 }, sw: 0.25, Tc: 4 }, trot: { ph: { LF: 0, RH: 0, RF: 0.5, LH: 0.5 }, sw: 0.5, Tc: 1.6 } };
  const sm = u => u * u * (3 - 2 * u);
  function hull(pts) { if (pts.length < 3) return pts; const p = pts.slice().sort((a, b) => a[0] - b[0] || a[1] - b[1]), cr = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]); const lo = [], up = []; for (const q of p) { while (lo.length > 1 && cr(lo[lo.length - 2], lo[lo.length - 1], q) <= 0) lo.pop(); lo.push(q); } for (const q of p.reverse()) { while (up.length > 1 && cr(up[up.length - 2], up[up.length - 1], q) <= 0) up.pop(); up.push(q); } return lo.slice(0, -1).concat(up.slice(0, -1)); }
  function segD(p, a, b) { const dx = b[0] - a[0], dy = b[1] - a[1], l = dx * dx + dy * dy, u = L.clamp(((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / l, 0, 1); return Math.hypot(p[0] - a[0] - u * dx, p[1] - a[1] - u * dy); }
  function state() {
    const g = G[$('lg-gait').value], v = 0.3 / g.Tc * 1.0, stride = v * g.Tc, body = [v * t, 0];
    const fs = feet.map(([n, fx, fy]) => { const s = t / g.Tc - g.ph[n], k = Math.floor(s), u = s - k, swing = u < g.sw, x = fx + stride * (k + sm(Math.min(u / g.sw, 1)) - (1 - g.sw) / 2 + g.ph[n]); return { n, x, y: fy, swing, u }; });
    return { g, body, fs };
  }
  function draw(dt = 0) {
    const P = L.P(), c = st.ctx, W = st.W, H = st.H, S = state(), stance = S.fs.filter(f => !f.swing).map(f => [f.x, f.y]);
    const cen = stance.reduce((a, p) => [a[0] + p[0] / stance.length, a[1] + p[1] / stance.length], [0, 0]);
    const tgt = $('lg-gait').value === 'crawl' ? [S.body[0] + 0.7 * (cen[0] - S.body[0]), 0.7 * cen[1]] : S.body.slice();
    com = [com[0] + (tgt[0] - com[0]) * Math.min(1, dt * 4 + (dt === 0 ? 1 : 0)), com[1] + (tgt[1] - com[1]) * Math.min(1, dt * 4 + (dt === 0 ? 1 : 0))];
    const gh = Math.min(130, H * 0.3), sc = Math.min(W / 1.6, (H - gh - 30) / 0.8), X = x => W / 2 + (x - S.body[0]) * sc, Y = y => (H - gh) / 2 - y * sc;
    c.strokeStyle = P.line; c.lineWidth = 1; for (let g = Math.floor(S.body[0] * 10 - 10) / 10; g < S.body[0] + 1; g += 0.1) { c.beginPath(); c.moveTo(X(g), 0); c.lineTo(X(g), H - gh); c.stroke(); }
    const hl = hull(stance);
    c.fillStyle = 'rgba(255,79,0,.14)'; c.strokeStyle = P.acc; c.lineWidth = 2.5; c.beginPath(); hl.forEach((p, i) => i ? c.lineTo(X(p[0]), Y(p[1])) : c.moveTo(X(p[0]), Y(p[1]))); c.closePath(); c.fill(); c.stroke();
    c.fillStyle = P.panel; c.strokeStyle = P.ink; c.lineWidth = 2; c.beginPath(); c.roundRect(X(S.body[0] - 0.33), Y(0.16), 0.66 * sc, 0.32 * sc, 10); c.fill(); c.stroke();
    S.fs.forEach(f => { const hx = S.body[0] + (f.n[1] === 'F' ? 0.3 : -0.3), hy = f.y * 0.75; c.strokeStyle = P.ink; c.lineWidth = 4; c.beginPath(); c.moveTo(X(hx), Y(hy)); c.lineTo(X(f.x), Y(f.y)); c.stroke(); c.lineWidth = 2.5; c.fillStyle = f.swing ? P.bg : P.ink; c.beginPath(); c.arc(X(f.x), Y(f.y), 9, 0, 7); c.fill(); c.stroke(); L.text(c, f.n, X(f.x), Y(f.y) + (f.y > 0 ? -20 : 22), f.swing ? P.mut : P.ink, { align: 'center', w: 700, size: 12 }); });
    let margin; if (hl.length >= 3) { let inside = true; for (let i = 0; i < hl.length; i++) { const a = hl[i], b = hl[(i + 1) % hl.length]; if ((b[0] - a[0]) * (com[1] - a[1]) - (b[1] - a[1]) * (com[0] - a[0]) < 0) inside = false; } margin = Math.min(...hl.map((a, i) => segD(com, a, hl[(i + 1) % hl.length]))) * (inside ? 1 : -1); } else margin = hl.length === 2 ? -segD(com, hl[0], hl[1]) : -1;
    c.strokeStyle = P.z; c.lineWidth = 3; const cx = X(com[0]), cy = Y(com[1]); c.beginPath(); c.moveTo(cx - 10, cy); c.lineTo(cx + 10, cy); c.moveTo(cx, cy - 10); c.lineTo(cx, cy + 10); c.stroke(); L.text(c, 'CoM', cx + 12, cy - 12, P.z, { w: 700, size: 12 });
    L.text(c, '진행 방향 →', W - 12, 16, P.mut, { align: 'right', size: 12 });
    // 보행 다이어그램
    const gy = H - gh + 10, gx = 46, gw = W - gx - 14, rh = (gh - 30) / 4, u0 = (t / S.g.Tc) % 1;
    ['LF', 'RH', 'RF', 'LH'].forEach((n, j) => { const y = gy + j * rh; L.text(c, n, gx - 8, y + rh / 2, P.ink, { align: 'right', size: 12, w: 600 }); c.fillStyle = P.ink; for (let k = 0; k < 100; k++) { const u = k / 100, s = ((u - S.g.ph[n]) % 1 + 1) % 1; if (s >= S.g.sw) c.fillRect(gx + u * gw, y + 3, gw / 100 + 0.5, rh - 6); } c.strokeStyle = P.line; c.strokeRect(gx, y + 3, gw, rh - 6); });
    c.strokeStyle = P.acc; c.lineWidth = 2; c.beginPath(); c.moveTo(gx + u0 * gw, gy); c.lineTo(gx + u0 * gw, gy + 4 * rh); c.stroke();
    L.text(c, '검정 = 지지(stance), 빈칸 = 스윙 · 한 주기', gx + gw, gy - 4, P.mut, { align: 'right', size: 12 });
    const sup = stance.length;
    $('lg-out').innerHTML = L.kpi([['지지 발', sup + '개'], ['안정 여유', fmt(margin * 100, 1) + ' cm', margin > 0.005 ? 'ok' : 'bad']]) + `<div class="k">${$('lg-gait').value === 'crawl' ? 'Crawl: 한 번에 한 발만 들기 (정적 보행)' : 'Trot: 대각선 쌍 LF–RH, RF–LH 교대 (동적 보행)'}</div>지지 발 ${sup}개: <b>${S.fs.filter(f => !f.swing).map(f => f.n).join(', ')}</b> → 지지영역 = ${sup >= 4 ? '사각형' : sup === 3 ? '삼각형' : sup === 2 ? '<b>선분</b>' : '—'}<br>정적 안정 여유 = <b>${fmt(margin * 100, 1)} cm</b> ${margin > 0.005 ? '<span class="ok">CoM 투영이 지지영역 안 → 정적 안정</span>' : '<span class="bad">여유 ≤ 0 → 정적으로는 불안정, 속도·접촉력으로 동적 균형</span>'}`;
  }
  $('lg-gait').addEventListener('change', () => { t = 0; st.redraw(); });
  $('lg-play').addEventListener('click', e => { run = !run; e.target.textContent = run ? '⏸ 멈춤' : '▶ 재생'; });
  L.loop(fig, dt => { if (!run) return; t += dt; st.ctx.clearRect(0, 0, st.W, st.H); draw(dt); });

  /* ZMP */
  const zf = $('zm-fig'), zs = L.canvas(zf, drawZ);
  function drawZ() {
    const P = L.P(), c = zs.ctx, W = zs.W, H = zs.H, a = L.val('zm-acc'), h = L.val('zm-h'), xc = L.val('zm-x'), g = 9.81, zmp = xc - h / g * a;
    const sc = Math.min(W / 1.2, (H - 40) / 1.35), X = x => W / 2 + x * sc, gy = H - 26, Y = z => gy - z * sc;
    c.strokeStyle = P.mut; c.lineWidth = 2; c.beginPath(); c.moveTo(0, gy); c.lineTo(W, gy); c.stroke();
    c.fillStyle = P.ink; c.fillRect(X(-0.1), gy - 10, 0.25 * sc, 10);
    L.text(c, '발 (지지영역)', X(0.025), gy + 14, P.mut, { align: 'center', size: 12 });
    c.strokeStyle = P.ink; c.lineWidth = 5; c.beginPath(); c.moveTo(X(0), gy - 10); c.lineTo(X(xc), Y(h)); c.stroke();
    c.fillStyle = P.z; c.beginPath(); c.arc(X(xc), Y(h), 14, 0, 7); c.fill(); L.text(c, 'CoM', X(xc) + 18, Y(h) - 14, P.z, { w: 700 });
    c.strokeStyle = P.z; c.setLineDash([4, 4]); c.lineWidth = 1.5; c.beginPath(); c.moveTo(X(xc), Y(h)); c.lineTo(X(xc), gy); c.stroke(); c.setLineDash([]);
    c.fillStyle = P.z; c.beginPath(); c.arc(X(xc), gy, 5, 0, 7); c.fill();
    if (Math.abs(a) > 0.05) { L.arrow(c, X(xc), Y(h), X(xc) - a * 12, Y(h), P.mut, 2.5); L.text(c, '관성력 −mẍ', X(xc) - a * 12 + (a > 0 ? -6 : 6), Y(h) - 14, P.mut, { size: 12, align: a > 0 ? 'right' : 'left' }); }
    const ok = zmp >= -0.1 && zmp <= 0.15, zx = L.clamp(X(zmp), 8, W - 8);
    c.fillStyle = ok ? P.acc : P.bad; c.beginPath(); c.moveTo(zx, gy - 2); c.lineTo(zx - 9, gy + 14); c.lineTo(zx + 9, gy + 14); c.closePath(); c.fill();
    L.text(c, 'ZMP', zx, gy - 16, ok ? P.acc : P.bad, { align: 'center', w: 700 });
    $('zm-out').innerHTML = L.kpi([['x_ZMP', fmt(zmp, 3) + ' m', ok ? 'ok' : 'bad'], ['CoM−ZMP', fmt(xc - zmp, 3) + ' m'], ['발', ok ? '안 넘어짐' : '넘어짐', ok ? 'ok' : 'bad']]) + `<div class="k">보충 모델 (cart–table): x_ZMP = x_CoM − (z_c / g)·ẍ</div>x_ZMP = ${fmt(xc, 3)} − (${fmt(h, 2)} / 9.81)·${fmt(a, 2)} = <b>${fmt(zmp, 3)} m</b><br>CoM 투영 = ${fmt(xc, 3)} m · 둘의 차이 = <b>${fmt(xc - zmp, 3)} m</b> ${Math.abs(a) < 0.05 ? '<span class="ok">(정적이면 같음)</span>' : '<span class="k">(가속하면 달라짐)</span>'}<br>${ok ? '<span class="ok">ZMP가 발 안 [−0.10, 0.15] → 발이 뒤집히지 않음</span>' : '<span class="bad">ZMP가 발 밖 → 발끝·뒤꿈치 기준으로 넘어짐</span>'}`;
  }
  L.bind(['zm-acc', 'zm-h', 'zm-x'], () => zs.redraw());
}

/* ---------- 13. AGV / AMR ---------- */
{
  const fig = $('ag-fig'), st = L.canvas(fig, draw), C = 24, R = 14;
  let obs, cost, agv, amr, replans = 0, lastLen = 0, geo;
  const loopPath = (() => { const p = []; for (let x = 3; x <= 20; x++) p.push([x, 3]); for (let y = 4; y <= 10; y++) p.push([20, y]); for (let x = 19; x >= 3; x--) p.push([x, 10]); for (let y = 9; y >= 4; y--) p.push([3, y]); return p; })();
  const ST = [[1, 7], [22, 7]];
  function defaults() { obs = new Set(); for (let y = 5; y <= 12; y++) obs.add(`12,${y}`); obs.add('9,3'); obs.add('16,10'); obs.add('6,1'); obs.add('6,2'); }
  function reset() { agv = { i: 0, f: 0, stop: false }; amr = { p: ST[0].slice(), goal: 1, path: [], f: 0, stuck: false }; replans = 0; }
  function inflate() {
    cost = Array.from({ length: R }, () => Array(C).fill(0)); const q = [];
    obs.forEach(k => { const [x, y] = k.split(',').map(Number); cost[y][x] = Infinity; q.push([x, y, 0]); });
    const dist = Array.from({ length: R }, () => Array(C).fill(99)); q.forEach(([x, y]) => dist[y][x] = 0);
    while (q.length) { const [x, y, d] = q.shift(); if (d >= 3) continue; for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1], [1, 1], [1, -1], [-1, 1], [-1, -1]]) { const nx = x + dx, ny = y + dy; if (nx < 0 || ny < 0 || nx >= C || ny >= R || dist[ny][nx] <= d + 1) continue; dist[ny][nx] = d + 1; q.push([nx, ny, d + 1]); } }
    for (let y = 0; y < R; y++) for (let x = 0; x < C; x++) if (cost[y][x] !== Infinity) cost[y][x] = [0, 40, 12, 4][dist[y][x]] || 0;
  }
  function astar(s, g) {
    const key = (x, y) => y * C + x, open = [[0, s[0], s[1]]], gs = new Map([[key(...s), 0]]), from = new Map();
    while (open.length) {
      open.sort((a, b) => a[0] - b[0]); const [, x, y] = open.shift();
      if (x === g[0] && y === g[1]) { const p = [[x, y]]; let k = key(x, y); while (from.has(k)) { k = from.get(k); p.unshift([k % C, Math.floor(k / C)]); } return p; }
      for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
        const nx = x + dx, ny = y + dy; if (nx < 0 || ny < 0 || nx >= C || ny >= R || cost[ny][nx] === Infinity) continue;
        const ng = gs.get(key(x, y)) + 1 + cost[ny][nx]; if (ng < (gs.get(key(nx, ny)) ?? Infinity)) { gs.set(key(nx, ny), ng); from.set(key(nx, ny), key(x, y)); open.push([ng + Math.abs(nx - g[0]) + Math.abs(ny - g[1]), nx, ny]); }
      }
    }
    return null;
  }
  function plan() { const p = astar(amr.p, ST[amr.goal]); const changed = JSON.stringify(p) !== JSON.stringify(amr.path); if (p && amr.path.length && changed) replans++; amr.path = p || []; amr.stuck = !p; lastLen = p ? p.length - 1 : 0; }
  function tick(dt) {
    const nxt = loopPath[(agv.i + 1) % loopPath.length]; agv.stop = obs.has(nxt.join(','));
    if (!agv.stop) { agv.f += dt * 3; if (agv.f >= 1) { agv.f = 0; agv.i = (agv.i + 1) % loopPath.length; } } else agv.f = 0;
    if (amr.path.length > 1) { if (obs.has(amr.path[1].join(','))) { plan(); return; } amr.f += dt * 3.5; if (amr.f >= 1) { amr.f = 0; amr.p = amr.path[1].slice(); plan(); } }
    else if (!amr.stuck) { amr.goal = 1 - amr.goal; plan(); }
  }
  function draw() {
    const P = L.P(), c = st.ctx, W = st.W, H = st.H, cs = Math.min(W / C, H / R), ox = (W - cs * C) / 2, oy = (H - cs * R) / 2, view = $('ag-view').value;
    geo = { cs, ox, oy };
    for (let y = 0; y < R; y++) for (let x = 0; x < C; x++) {
      const v = cost[y][x]; let col;
      if (v === Infinity) col = P.ink; else if (view === 'cost') col = v ? `rgba(255,79,0,${v / 60 + 0.08})` : P.panel; else col = P.panel;
      c.fillStyle = col; c.fillRect(ox + x * cs + 0.5, oy + y * cs + 0.5, cs - 1, cs - 1);
      if (view === 'occ' && v === Infinity) { L.text(c, '1.0', ox + (x + 0.5) * cs, oy + (y + 0.5) * cs, P.bg, { align: 'center', size: 12, halo: false }); }
    }
    c.strokeStyle = P.z; c.setLineDash([4, 4]); c.lineWidth = 2; c.beginPath(); loopPath.forEach((p, i) => { const X = ox + (p[0] + 0.5) * cs, Y = oy + (p[1] + 0.5) * cs; i ? c.lineTo(X, Y) : c.moveTo(X, Y); }); c.closePath(); c.stroke(); c.setLineDash([]);
    if (amr.path.length) { c.strokeStyle = P.acc; c.lineWidth = 3; c.beginPath(); amr.path.forEach((p, i) => { const X = ox + (p[0] + 0.5) * cs, Y = oy + (p[1] + 0.5) * cs; i ? c.lineTo(X, Y) : c.moveTo(X, Y); }); c.stroke(); }
    ST.forEach((s, i) => { c.strokeStyle = P.acc; c.lineWidth = 2; c.strokeRect(ox + s[0] * cs + 2, oy + s[1] * cs + 2, cs - 4, cs - 4); L.text(c, i ? 'B' : 'A', ox + (s[0] + 0.5) * cs, oy + (s[1] - 0.4) * cs, P.acc, { align: 'center', w: 700, size: 13 }); });
    const a0 = loopPath[agv.i], a1 = loopPath[(agv.i + 1) % loopPath.length], ax = ox + (L.lerp(a0[0], a1[0], agv.f) + 0.5) * cs, ay = oy + (L.lerp(a0[1], a1[1], agv.f) + 0.5) * cs;
    c.fillStyle = P.z; c.fillRect(ax - cs * 0.4, ay - cs * 0.4, cs * 0.8, cs * 0.8); L.text(c, 'AGV', ax, ay - cs * 0.85, P.z, { align: 'center', w: 700, size: 12 });
    if (agv.stop) L.text(c, '정지', ax, ay + cs * 0.95, P.bad, { align: 'center', w: 700, size: 12 });
    const m1 = amr.path[1] || amr.p, mx = ox + (L.lerp(amr.p[0], m1[0], amr.f) + 0.5) * cs, my = oy + (L.lerp(amr.p[1], m1[1], amr.f) + 0.5) * cs;
    c.fillStyle = P.acc; c.beginPath(); c.arc(mx, my, cs * 0.42, 0, 7); c.fill(); L.text(c, 'AMR', mx, my - cs * 0.85, P.acc, { align: 'center', w: 700, size: 12 });
    $('ag-out').innerHTML = `AGV: <b>${agv.stop ? '<span class="bad">안내선 위 장애물 → 정지</span>' : '안내선 주행 중'}</b><br>AMR: <b>${amr.stuck ? '<span class="bad">갈 수 있는 경로 없음 → 정지</span>' : `목표 ${amr.goal ? 'B' : 'A'}까지 ${lastLen}칸`}</b> · 재계획 ${replans}회<br><span class="k">${view === 'cost' ? '비용지도: 장애물 주변 3칸까지 통과 비용을 높임(inflation). AMR은 벽에서 떨어져 지나갑니다.' : '점유격자: 각 칸의 점유 확률(검정 1.0, 빈칸 0). 비용과는 다른 양입니다.'}</span>`;
  }
  L.pointer(st, { down: p => { const x = Math.floor((p[0] - geo.ox) / geo.cs), y = Math.floor((p[1] - geo.oy) / geo.cs); if (x < 0 || y < 0 || x >= C || y >= R) return; const k = `${x},${y}`; if ((amr.p[0] === x && amr.p[1] === y) || ST.some(s => s[0] === x && s[1] === y)) return; obs.has(k) ? obs.delete(k) : obs.add(k); inflate(); plan(); st.redraw(); } });
  $('ag-view').addEventListener('change', () => st.redraw());
  $('ag-clear').addEventListener('click', () => { obs.clear(); inflate(); plan(); });
  $('ag-reset').addEventListener('click', () => { defaults(); reset(); inflate(); plan(); });
  defaults(); reset(); inflate(); plan();
  L.loop(fig, dt => { tick(dt); st.redraw(); });
}

/* ---------- 14. 로봇 지능 루프 ---------- */
{
  const fig = $('ai-fig'), st = L.canvas(fig, draw); let k = 0, tok = 0;
  const N = [
    ['Sense 감지', '센서로 환경과 자기 상태를 이해합니다(인지). 예: 카메라로 물체의 위치·형상을 식별합니다. 원시 센서값은 아직 판단이 아닙니다.'],
    ['Think 판단·계획', '상황을 해석하고(추론) 목표를 위한 행동 순서를 정합니다(계획). 예: 물체와 상황에 맞게 집는 방법을 결정합니다.'],
    ['Act 행동·제어', '물리 세계에서 실행합니다. 기구학·궤적·제어가 여기 들어갑니다. 실행은 환경을 바꾸고 새 관측을 만듭니다.'],
    ['Learn 학습·적응', '센서 데이터와 작업 결과로 성능을 개선합니다. 꼭 실시간일 필요는 없고, 모아서 따로 학습하기도 합니다. 실패하면 재관측 → 재판단 → 재계획합니다.']];
  function draw() {
    const P = L.P(), c = st.ctx, W = st.W, H = st.H, cx = W / 2, cy = H / 2, r = Math.min(W * 0.36, H * 0.36);
    const pos = [[cx, cy - r], [cx + r, cy], [cx, cy + r], [cx - r, cy]];
    c.strokeStyle = P.line; c.lineWidth = 2; c.beginPath(); c.arc(cx, cy, r, 0, 7); c.stroke();
    for (let i = 0; i < 4; i++) { const a0 = -Math.PI / 2 + i * Math.PI / 2 + 0.28, a1 = a0 + Math.PI / 2 - 0.56; c.strokeStyle = i === k ? P.acc : P.ink; c.lineWidth = i === k ? 4 : 2; c.beginPath(); c.arc(cx, cy, r, a0, a1); c.stroke(); const ex = cx + r * Math.cos(a1), ey = cy + r * Math.sin(a1); L.arrow(c, ex - 12 * Math.cos(a1 + Math.PI / 2), ey - 12 * Math.sin(a1 + Math.PI / 2), ex, ey, i === k ? P.acc : P.ink, 2, 10); }
    const ta = -Math.PI / 2 + tok * Math.PI * 2; c.fillStyle = P.acc; c.beginPath(); c.arc(cx + r * Math.cos(ta), cy + r * Math.sin(ta), 7, 0, 7); c.fill();
    c.fillStyle = P.soft; c.beginPath(); c.arc(cx, cy, r * 0.42, 0, 7); c.fill(); L.text(c, '환경', cx, cy - 8, P.ink, { align: 'center', w: 700, size: 15 }); L.text(c, '(사람·물체)', cx, cy + 12, P.mut, { align: 'center', size: 12 });
    N.forEach((n, i) => { const [x, y] = pos[i], on = i === k; c.fillStyle = on ? P.acc : P.bg; c.strokeStyle = on ? P.acc : P.ink; c.lineWidth = 2; c.beginPath(); c.roundRect(x - 64, y - 20, 128, 40, 20); c.fill(); c.stroke(); L.text(c, n[0], x, y, on ? '#fff' : P.ink, { align: 'center', w: 700, size: 13, halo: false }); });
    $('ai-out').innerHTML = `<h3>${N[k][0]}</h3><p>${N[k][1]}</p>`;
  }
  $('ai-step').addEventListener('click', () => { k = (k + 1) % 4; st.redraw(); });
  L.pointer(st, { down: p => { const W = st.W, H = st.H, cx = W / 2, cy = H / 2, r = Math.min(W * 0.36, H * 0.36), pos = [[cx, cy - r], [cx + r, cy], [cx, cy + r], [cx - r, cy]]; pos.forEach((q, i) => { if (Math.abs(p[0] - q[0]) < 66 && Math.abs(p[1] - q[1]) < 24) { k = i; st.redraw(); } }); } });
  L.loop(fig, dt => { if (L.reduce) return; tok = (tok + dt * 0.15) % 1; st.redraw(); });
}

/* ---------- 15. 퀴즈 ---------- */
{
  const OX = [
    ['R⁻¹ = Rᵀ는 회전행렬에서만 성립한다.', 1, '직교행렬의 성질입니다. 일반 행렬은 아닙니다.'],
    ['동차변환 역행렬의 이동항은 −t이다.', 0, '−Rᵀt입니다. B축 기준으로 다시 표현해야 합니다.'],
    ['RzRyRx와 RxRyRz는 같다.', 0, '행렬곱은 교환법칙이 성립하지 않습니다.'],
    ['ᴬR_B의 첫 열은 A에서 표현한 B의 x축이다.', 1, '열 = B의 단위축을 A좌표로 쓴 것입니다.'],
    ['표준 DH와 수정 DH의 표·공식을 섞어 써도 된다.', 0, '프레임 위치와 곱 순서가 달라서 안 됩니다.'],
    ['두 관절축이 교차하면 α도 반드시 0이다.', 0, '공통법선 거리 a만 0이고, α는 0이 아닐 수 있습니다.'],
    ['DH 표가 4행이면 4자유도이다.', 0, '고정 공구 행은 자유도가 아닙니다. 변수 관절 행만 셉니다.'],
    ['수정 DH 이동열은 [a, −d·sinα, d·cosα]ᵀ이다.', 1, 'Rx(α)Tx(a)Rz(θ)Tz(d)를 곱하면 나옵니다.'],
    ['P관절에서 θ_i는 보통 변수이다.', 0, 'P관절은 d_i가 변수이고 θ_i는 고정입니다.'],
    ['역기구학 해는 항상 하나이다.', 0, '0개, 복수, 무한개일 수 있습니다.'],
    ['T_d⁻¹을 계산하면 관절각이 나온다.', 0, 'FK(q) = T_d를 만족하는 q를 푸는 문제입니다.'],
    ['수치 IK는 초기값에 따라 다른 해로 수렴하거나 수렴하지 않을 수 있다.', 1, '보통 한 해만 찾고 모든 해를 보장하지 않습니다.'],
    ['|c₂| > 1이면 2R 역기구학의 실수해가 없다.', 1, '작업공간 밖입니다.'],
    ['원본 슬라이드의 k₂ = L₂는 올바른 식이다.', 0, 'k₂ = L₂ sinθ₂가 맞습니다.'],
    ['관절공간에서 선형 보간하면 끝단은 직선으로 움직인다.', 0, '삼각함수 때문에 일반적으로 곡선입니다.'],
    ['자코비안은 항상 6×6이다.', 0, '6×n이고, 작업에 필요한 행만 골라 m×n으로 씁니다.'],
    ['J는 자세와 무관한 상수 행렬이다.', 0, 'J(q)는 자세에 따라 변합니다.'],
    ['6×3 자코비안으로 임의의 6차원 끝단 속도를 만들 수 있다.', 0, '열공간 차원이 최대 3입니다.'],
    ['평면 2R은 θ₂ = 0 또는 π에서 특이점이다.', 1, 'det J = L₁L₂ sinθ₂ = 0입니다.'],
    ['각속도 ω는 RPY 각의 시간미분과 같다.', 0, '기하 자코비안과 해석 자코비안을 구분해야 합니다.'],
    ['τ = JᵀF는 일률 보존 τᵀq̇ = Fᵀẋ에서 나온다.', 1, 'ẋ = Jq̇를 대입하면 됩니다.'],
    ['정기구학과 정동역학은 같은 말이다.', 0, '정기구학은 관절→자세, 정동역학은 토크→가속도입니다.'],
    ['I항은 정상상태 오차를 줄인다.', 1, '누적 오차에 반응합니다. 포화되면 와인드업에 주의해야 합니다.'],
    ['D항은 측정 잡음을 증폭할 수 있다.', 1, '변화율에 반응하기 때문입니다.'],
    ['임피던스 제어에서 D를 키우면 정지 변위 F/K가 줄어든다.', 0, 'D는 과도 응답만 바꿉니다.'],
    ['정지한 가속도계의 출력은 0이다.', 0, '중력에 대응하는 비력이 출력됩니다.'],
    ['점유확률과 주행비용은 같은 양이다.', 0, '점유격자는 확률이고, 비용지도는 통과 비용·정책입니다.'],
    ['ZMP는 항상 CoM의 수직 투영과 같다.', 0, '가속이 있으면 달라집니다.'],
    ['기민 작업공간은 도달 작업공간의 부분집합이다.', 1, '모든 방향이 가능하면 적어도 한 방향도 가능합니다.'],
    ['6D 작업에서 7축 로봇부터 여유자유도를 가진다.', 1, '원본의 ">7"은 부정확한 표현입니다.'],
    ['AMR은 장애물이 있으면 무조건 피해 간다.', 0, '우회할 수 없으면 정지합니다.'],
    ['휠 엔코더가 정확하면 오도메트리도 정확하다.', 0, '바퀴 슬립 때문에 오차가 누적됩니다.']];
  const NUM = [
    ['B: z축 30° 회전, t=(10,5,0). ᴮp=(3,7,0)일 때 ᴬp의 x는?', 9.098, 0.01, '3cos30 − 7sin30 + 10 = 9.098'],
    ['위 문제에서 ᴮT_A 이동항의 x 성분은?', -11.160, 0.01, '−(10cos30 + 5sin30) = −11.160'],
    ['평면 2R, L₁=L₂=1, 목표 (1,1). θ₂ = +90° 분기에서 θ₁은 몇 도?', 0, 0.5, 'atan2(1,1) − atan2(1,1) = 0°'],
    ['평면 2R, L₁=L₂=1, 목표 (0,√2). θ₂ = −90° 분기에서 θ₁은 몇 도?', 135, 0.5, '90° − (−45°) = 135°'],
    ['평면 2R, L₁=L₂=1, θ₁=0, θ₂=90°, q̇=(1,0). 끝단 속도의 y 성분은?', 1, 0.01, 'J = [[−1,−1],[1,0]] → ẋ = (−1, 1)'],
    ['L₁=1, L₂=0.8, θ₂=30°일 때 det J는?', 0.4, 0.01, 'L₁L₂ sinθ₂ = 0.8 × 0.5 = 0.4'],
    ['임피던스: K = 200 N/m, F = 10 N. 정지 변위는 몇 mm?', 50, 0.5, '10/200 = 0.05 m = 50 mm'],
    ['차동구동: r=0.05 m, b=0.4 m, ω_R=10, ω_L=6 rad/s. ω는 몇 rad/s?', 0.5, 0.01, '0.05 × 4 / 0.4 = 0.5'],
    ['위 문제에서 v는 몇 m/s?', 0.4, 0.01, '0.05 × 16 / 2 = 0.4'],
    ['사다리꼴: D=2 rad, v_max=1, a_max=1. 총 시간은 몇 초?', 3, 0.01, 't_a=1, t_c=(2−1)/1=1 → T=3'],
    ['초음파 왕복시간 10 ms, 음속 340 m/s. 거리는 몇 m?', 1.7, 0.01, '340 × 0.01 / 2 = 1.7'],
    ['3차 다항식: D=1 rad, T=2 s. 최대 속도는 몇 rad/s?', 0.75, 0.01, '1.5 D / T = 0.75'],
    ['자이로 편향 0.5°/s를 60초 적분하면 yaw 오차는 몇 도?', 30, 0.1, '0.5 × 60 = 30°']];
  let done = {};
  function score() { const v = Object.values(done); $('qz-score').textContent = `${v.filter(Boolean).length} / ${v.length} 정답`; }
  function render() {
    done = {};
    $('qz-ox').innerHTML = OX.map((q, i) => `<div class="q" id="ox${i}"><p>${i + 1}. ${q[0]}</p><div class="row"><button data-o="${i}" data-v="1">O</button><button data-o="${i}" data-v="0">X</button></div><div class="ans"></div></div>`).join('');
    $('qz-num').innerHTML = NUM.map((q, i) => `<div class="q" id="nm${i}"><p>${q[0]}</p><div class="row"><input type="number" step="any" id="nmi${i}" aria-label="답" style="width:8em"><button data-n="${i}">확인</button><button data-s="${i}">풀이</button></div><div class="ans"></div></div>`).join('');
    score();
  }
  document.getElementById('quiz').addEventListener('click', e => {
    const b = e.target.closest('button'); if (!b) return;
    if (b.dataset.o !== undefined) { const i = +b.dataset.o, q = OX[i], ok = +b.dataset.v === q[1], el = $('ox' + i); el.className = 'q ' + (ok ? 'right' : 'wrong'); el.querySelector('.ans').innerHTML = `<b>${ok ? '정답' : '오답'}</b> · 답 ${q[1] ? 'O' : 'X'}: ${q[2]}`; done['o' + i] = ok; score(); }
    if (b.dataset.n !== undefined) { const i = +b.dataset.n, q = NUM[i], v = parseFloat($('nmi' + i).value), ok = Math.abs(v - q[1]) <= q[2], el = $('nm' + i); el.className = 'q ' + (ok ? 'right' : 'wrong'); el.querySelector('.ans').innerHTML = `<b>${ok ? '정답' : '다시'}</b>${ok ? ` · ${q[3]}` : ''}`; done['n' + i] = ok; score(); }
    if (b.dataset.s !== undefined) { const i = +b.dataset.s, q = NUM[i]; $('nm' + i).querySelector('.ans').innerHTML = `답 <b>${q[1]}</b> · ${q[3]}`; }
  });
  $('qz-reset').addEventListener('click', render);
  render();
}

/* ---------- 16. 슬라이드 갤러리 + 띠 ---------- */
{
  L.strips();
  const wk = { 3: '개론 2', 4: '기구학 기초', 5: '정기구학 1', 6: '정기구학 2', 7: '역기구학', 8: '자코비안', 9: '제어·센서·내비', 10: '이동로봇', 11: '로봇 지능' };
  let cur = 0;
  $('sg-chips').innerHTML = `<button data-w="0" class="on">전체</button>` + Object.entries(wk).map(([w, n]) => `<button data-w="${w}">W${w} ${n}</button>`).join('');
  function render() {
    L.slides().then(all => {
      const q = $('sg-q').value.trim().toLowerCase();
      const list = all.filter(s => (!cur || s.w === cur) && (!q || (s.t + s.tr + s.ex + s.q).toLowerCase().includes(q)));
      $('sg-grid').innerHTML = list.length ? list.map((s, i) => `<button class="th" type="button" data-i="${i}"><img loading="lazy" src="${L.esc(s.img)}" alt=""><span>W${s.w} p.${s.p} · ${L.esc(s.t)}</span></button>`).join('') : '<p class="cap">찾는 슬라이드가 없습니다. 다른 키워드를 넣어 보세요.</p>';
      $('sg-grid').querySelectorAll('.th').forEach(b => b.addEventListener('click', () => L.openSlide(list, +b.dataset.i)));
    });
  }
  $('sg-chips').addEventListener('click', e => { const b = e.target.closest('button'); if (!b) return; cur = +b.dataset.w; $('sg-chips').querySelectorAll('button').forEach(x => x.classList.toggle('on', x === b)); render(); });
  $('sg-q').addEventListener('input', render);
  render();

  /* 목차 강조 */
  const links = [...document.querySelectorAll('nav.toc a')];
  const io = new IntersectionObserver(es => es.forEach(en => { if (en.isIntersecting) links.forEach(a => a.classList.toggle('on', a.getAttribute('href') === '#' + en.target.id)); }), { rootMargin: '-40% 0px -55% 0px' });
  document.querySelectorAll('main section').forEach(s => io.observe(s));
}
}
