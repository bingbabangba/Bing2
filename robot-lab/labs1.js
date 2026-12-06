/* 기구학 실습: 좌표변환, 오일러각, DH, 3D 체인, 평면 IK·J, 각속도 */
{
const { D2R, R2D, fmt, deg, matHTML } = L;
const $ = id => document.getElementById(id);
const wrap = a => Math.atan2(Math.sin(a), Math.cos(a));

/* ---------- 공통: 로봇 정의 (수정 DH, 각도는 도) ---------- */
const ROB = {
  p3r: { name: '평면 3R (W5 p.26)', size: 1.3, center: [0.9, 0, 0], ground: -0.02,
    rows: [{ al: 0, a: 0, d: 0, t: 'R' }, { al: 0, a: 1, d: 0, t: 'R' }, { al: 0, a: 0.8, d: 0, t: 'R' }, { al: 0, a: 0.5, d: 0, t: 'F' }],
    q0: [30, 40, -40], note: '강의 표 그대로입니다. 마지막 행(L₃)은 고정 공구 변환입니다. x = L₁c₁ + L₂c₁₂ + L₃c₁₂₃, y는 cos를 sin으로 바꾼 식, φ = θ₁+θ₂+θ₃ (L₁=1, L₂=0.8, L₃=0.5)' },
  s3r: { name: '공간 3R (W6 p.20)', size: 1.3, center: [0.3, 0, 0.8], ground: 0,
    rows: [{ al: 0, a: 0, d: 1.0, t: 'R' }, { al: 90, a: 0, d: 0, t: 'R' }, { al: 0, a: 0.8, d: 0, t: 'R' }, { al: 0, a: 0.6, d: 0, t: 'F' }],
    q0: [30, 30, -60], note: '강의 표: 1=(0,0,L₁+L₂,θ₁), 2=(90°,0,0,θ₂), 3=(0,L₃,0,θ₃), EE=(0,L₄,0,0). 자유도는 3입니다. 직접 계산한 끝단: x = c₁(L₃c₂+L₄c₂₃), y = s₁(L₃c₂+L₄c₂₃), z = L₁+L₂+L₃s₂+L₄s₂₃ (L₁+L₂=1, L₃=0.8, L₄=0.6)' },
  puma: { name: 'PUMA 560 (W6 p.12)', size: 0.62, center: [0.25, 0, -0.12], ground: -0.67, ped: true,
    rows: [{ al: 0, a: 0, d: 0, t: 'R' }, { al: -90, a: 0, d: 0, t: 'R' }, { al: 0, a: 0.4318, d: 0.1501, t: 'R' }, { al: -90, a: 0.0203, d: 0.4318, t: 'R' }, { al: 90, a: 0, d: 0, t: 'R' }, { al: -90, a: 0, d: 0, t: 'R' }],
    q0: [20, -30, 10, 0, 40, 0], note: '강의 표: (α,a,d,θ) 1=(0,0,0,θ₁), 2=(−90°,0,0,θ₂), 3=(0,a₂,d₃,θ₃), 4=(−90°,a₃,d₄,θ₄), 5=(90°,0,0,θ₅), 6=(−90°,0,0,θ₆). 치수는 Craig 교재 값(a₂=0.4318, a₃=0.0203, d₃=0.1501, d₄=0.4318 m)입니다. 손목 세 축이 한 점에서 만나서 θ₅=0이면 특이점(손목 특이)이 됩니다.' },
  prr: { name: 'PRR (W6 p.14)', size: 1.1, center: [0.5, 0, 0.5], ground: 0,
    rows: [{ al: 0, a: 0, d: 0.5, th: 0, t: 'P', lo: 0.2, hi: 1.0 }, { al: 0, a: 0.6, d: 0, t: 'R' }, { al: 0, a: 0.5, d: 0, t: 'R' }, { al: 0, a: 0.3, d: 0, t: 'F' }],
    q0: [0.6, 30, 40], note: '그림을 보고 직접 구성한 예시 표입니다. 관절변수 [d₁, θ₂, θ₃]ᵀ에는 길이와 각도가 섞여 있습니다. 1행에서는 d₁이 변수이고 θ₁은 고정입니다.' },
  ppp: { name: '3P 직교 (W6 p.16–17)', size: 1.0, center: [0.4, 0.4, 0.5], ground: 0,
    rows: [{ al: 0, a: 0, d: 0.5, th: 0, t: 'P', lo: 0.2, hi: 1 }, { al: -90, a: 0, d: 0.5, th: -90, t: 'P', lo: 0.2, hi: 1 }, { al: -90, a: 0, d: 0.5, th: 0, t: 'P', lo: 0.2, hi: 1 }],
    q0: [0.6, 0.5, 0.4], note: '직접 구성한 예시 표입니다. 세 이동축이 서로 직교합니다. 위치만 바뀌고 끝단 방향은 고정이라 J의 각속도 행이 모두 0입니다.' }
};
function fk(rb, q) {
  let T = L.I4(); const Ts = [T];
  rb.rows.forEach((r, i) => {
    const th = (r.t === 'R' ? q[i] : (r.th || 0)) * D2R, d = r.t === 'P' ? q[i] : (r.d || 0);
    T = L.mul(T, L.dhM(r.al * D2R, r.a, d, th)); Ts.push(T);
  });
  return Ts;
}
function jac(rb, Ts) {
  const pe = L.org(Ts[Ts.length - 1]), cols = [];
  rb.rows.forEach((r, k) => {
    if (r.t === 'F') return;
    const z = L.col(Ts[k + 1], 2), o = L.org(Ts[k + 1]);
    cols.push(r.t === 'R' ? [...L.cross(z, L.sub(pe, o)), ...z] : [...z, 0, 0, 0]);
  });
  return L.T_(cols); // 6×n
}
function drawRobot(v, rb, Ts, o = {}) {
  const P = L.P(), c = v.st.ctx;
  v.grid(4, rb.size / 3, rb.ground);
  if (rb.ped) { v.line([0, 0, rb.ground], [0, 0, -0.05], P.mut, 16); }
  v.frame(Ts[0], rb.size * 0.22, o.frames ? '{0}' : '', { axes: o.frames, sub: '₀' });
  rb.rows.forEach((r, k) => {
    const A = Ts[k], B = Ts[k + 1], m = L.app(A, [r.a, 0, 0]), oB = L.org(B), z = L.col(B, 2);
    v.line(L.org(A), m, P.ink, 7); v.line(m, oB, P.ink, 7);
    if (r.t === 'R') { const h = rb.size * 0.06; v.line(L.sub(oB, L.sc(z, h)), L.add(oB, L.sc(z, h)), P.acc, 13); }
    if (r.t === 'P') { v.line(oB, L.sub(oB, L.sc(z, Math.min(0.12, rb.size * 0.1))), P.z, 13); }
    if (o.frames && r.t !== 'F') v.frame(B, rb.size * 0.16, `{${k + 1}}`, { alpha: 0.85, w: 1.8 });
  });
  const E = Ts[Ts.length - 1], pe = L.org(E);
  v.dot(pe, 5, P.acc);
  if (!o.frames) v.frame(E, rb.size * 0.14, '', { w: 1.6 });
  else v.frame(E, rb.size * 0.18, 'E', { w: 2, axes: true });
  return pe;
}

/* ---------- 히어로: PUMA ---------- */
{
  const fig = $('hero-fig'), rb = ROB.puma; let q = rb.q0.slice(), t0 = 0;
  const st = L.canvas(fig, draw), v = new L.View3D(st, { size: rb.size, center: rb.center, yaw: -0.9, pitch: 0.35 });
  function draw() { drawRobot(v, rb, fk(rb, q), { frames: true }); }
  L.loop(fig, (dt, t) => {
    if (L.reduce) return;
    t0 += dt; v.yaw += dt * 0.12;
    q = [20 + 45 * Math.sin(t0 * 0.5), -30 + 20 * Math.sin(t0 * 0.7), 10 + 25 * Math.sin(t0 * 0.6 + 1), 60 * Math.sin(t0 * 0.4), 40 + 30 * Math.sin(t0 * 0.9), 90 * Math.sin(t0 * 0.3)];
    st.redraw();
  });
}

/* ---------- 1. 좌표변환 2D ---------- */
{
  const fig = $('fr-fig'), st = L.canvas(fig, draw); let view = null, drag = null;
  const S = () => ({ th: L.val('fr-th') * D2R, tx: L.val('fr-tx'), ty: L.val('fr-ty'), bx: L.val('fr-bx'), by: L.val('fr-by') });
  function calc() {
    const s = S(), T = L.mul(L.tr(s.tx, s.ty, 0), L.rz(s.th)), ap = L.app(T, [s.bx, s.by, 0]);
    return { ...s, T, ap, Ti: L.inv(T) };
  }
  function draw() {
    const P = L.P(), c = st.ctx, W = st.W, H = st.H, k = calc();
    const pts = [[0, 0], [k.tx, k.ty], [k.ap[0], k.ap[1]], [k.tx + 3 * Math.cos(k.th), k.ty + 3 * Math.sin(k.th)], [4, 0], [0, 4]];
    const xs = pts.map(p => p[0]), ys = pts.map(p => p[1]);
    let x0 = Math.min(...xs) - 2, x1 = Math.max(...xs) + 2, y0 = Math.min(...ys) - 2, y1 = Math.max(...ys) + 2;
    const sc = Math.min(W / (x1 - x0), H / (y1 - y0)), ox = (W - (x1 - x0) * sc) / 2 - x0 * sc, oy = (H + (y1 - y0) * sc) / 2 + y0 * sc;
    const X = x => ox + x * sc, Y = y => oy - y * sc; view = { X, Y, inv: (px, py) => [(px - ox) / sc, (oy - py) / sc], sc };
    c.lineWidth = 1; c.strokeStyle = P.line; c.globalAlpha = 0.55;
    for (let g = Math.floor(x0); g <= x1; g++) { c.beginPath(); c.moveTo(X(g), 0); c.lineTo(X(g), H); c.stroke(); }
    for (let g = Math.floor(y0); g <= y1; g++) { c.beginPath(); c.moveTo(0, Y(g)); c.lineTo(W, Y(g)); c.stroke(); }
    c.globalAlpha = 1;
    // B 격자 (옅게, B 원점 주변만)
    c.save(); c.globalAlpha = 0.22; c.strokeStyle = P.acc; c.lineWidth = 1;
    const ct = Math.cos(k.th), stt = Math.sin(k.th), B = (u, w) => [k.tx + u * ct - w * stt, k.ty + u * stt + w * ct];
    for (let g = -1; g <= 8; g++) { let a = B(g, -1), b = B(g, 8); c.beginPath(); c.moveTo(X(a[0]), Y(a[1])); c.lineTo(X(b[0]), Y(b[1])); c.stroke(); a = B(-1, g); b = B(8, g); c.beginPath(); c.moveTo(X(a[0]), Y(a[1])); c.lineTo(X(b[0]), Y(b[1])); c.stroke(); }
    c.restore();
    const ax = 2.2;
    L.arrow(c, X(0), Y(0), X(ax), Y(0), P.x, 3); L.arrow(c, X(0), Y(0), X(0), Y(ax), P.y, 3);
    L.text(c, 'x_A', X(ax) + 6, Y(0) + 12, P.x, { w: 700 }); L.text(c, 'y_A', X(0) + 8, Y(ax), P.y, { w: 700 }); L.text(c, '{A}', X(0) - 8, Y(0) + 14, P.ink, { align: 'right', w: 700 });
    // t 벡터
    L.arrow(c, X(0), Y(0), X(k.tx), Y(k.ty), P.ghost, 2); L.text(c, 't', X(k.tx / 2) - 10, Y(k.ty / 2) - 8, P.mut, { w: 700 });
    // B 축
    const bxE = B(ax, 0), byE = B(0, ax);
    L.arrow(c, X(k.tx), Y(k.ty), X(bxE[0]), Y(bxE[1]), P.x, 3); L.arrow(c, X(k.tx), Y(k.ty), X(byE[0]), Y(byE[1]), P.y, 3);
    L.text(c, 'x_B', X(bxE[0]) + 8, Y(bxE[1]), P.x, { w: 700 }); L.text(c, 'y_B', X(byE[0]) + 8, Y(byE[1]), P.y, { w: 700 });
    c.fillStyle = P.acc; c.beginPath(); c.arc(X(k.tx), Y(k.ty), 7, 0, 7); c.fill(); L.text(c, '{B}', X(k.tx) - 10, Y(k.ty) + 14, P.acc, { align: 'right', w: 700 });
    c.strokeStyle = P.x; c.lineWidth = 2; c.beginPath(); c.arc(X(bxE[0]), Y(bxE[1]), 8, 0, 7); c.stroke();
    // R·ᴮp 와 ᴬp
    c.setLineDash([6, 4]); L.arrow(c, X(k.tx), Y(k.ty), X(k.ap[0]), Y(k.ap[1]), P.acc, 2); c.setLineDash([]);
    L.arrow(c, X(0), Y(0), X(k.ap[0]), Y(k.ap[1]), P.ink, 2.5);
    c.fillStyle = P.ink; c.beginPath(); c.arc(X(k.ap[0]), Y(k.ap[1]), 7, 0, 7); c.fill();
    { const s = `P  ᴬp=(${fmt(k.ap[0], 2)}, ${fmt(k.ap[1], 2)})`, px = X(k.ap[0]); c.font = `700 ${(13 * 1.15 * (+getComputedStyle(document.documentElement).getPropertyValue('--k') || 1)).toFixed(1)}px Geist,sans-serif`; const right = px + 12 + c.measureText(s).width > st.W - 6; L.text(c, s, right ? px - 12 : px + 12, Y(k.ap[1]) - 12, P.ink, { w: 700, align: right ? 'right' : 'left' }); }
    if ($('fr-wrong').checked) {
      const w = [k.ap[0] - k.tx, k.ap[1] - k.ty]; const wb = L.app(L.rz(-k.th), [w[0], w[1], 0]);
      const bad = [k.ap[0] - k.tx, k.ap[1] - k.ty]; // ᴮp를 R 없이 −t만 적용한 값
      const bw = B(bad[0], bad[1]);
      c.strokeStyle = P.bad; c.lineWidth = 3; const bx = X(bw[0]), by = Y(bw[1]);
      c.beginPath(); c.moveTo(bx - 7, by - 7); c.lineTo(bx + 7, by + 7); c.moveTo(bx + 7, by - 7); c.lineTo(bx - 7, by + 7); c.stroke();
      L.text(c, '−t만 쓴 엉뚱한 점', bx + 10, by + 14, P.bad, { w: 600 });
    }
    out(k);
  }
  function out(k) {
    const c = Math.cos(k.th), s = Math.sin(k.th), Ti = k.Ti, bp = L.app(Ti, k.ap);
    const wrongB = [k.ap[0] - k.tx, k.ap[1] - k.ty];
    $('fr-out').innerHTML = L.kpi([['ᴬp (A에서 본 P)', `(${fmt(k.ap[0], 2)}, ${fmt(k.ap[1], 2)})`], ['역변환 이동 −Rᵀt', `(${fmt(Ti[0][3], 2)}, ${fmt(Ti[1][3], 2)})`, 'ok'], ['회전 θ', fmt(k.th * R2D, 0) + '°']]) + `<div class="k">ᴬT_B = [Rz(θ) t; 0 1]</div><div class="mats">${matHTML(k.T, 3, (i, j) => j === 3 && i < 3)}</div>
<div class="k">ᴬp = R·ᴮp + t</div>
x = ${fmt(k.bx, 2)}·cos${fmt(k.th * R2D, 0)}° − ${fmt(k.by, 2)}·sin${fmt(k.th * R2D, 0)}° + ${fmt(k.tx, 2)} = <b>${fmt(k.ap[0], 4)}</b><br>
y = ${fmt(k.bx, 2)}·sin${fmt(k.th * R2D, 0)}° + ${fmt(k.by, 2)}·cos${fmt(k.th * R2D, 0)}° + ${fmt(k.ty, 2)} = <b>${fmt(k.ap[1], 4)}</b>
<div class="k" style="margin-top:6px">역변환 ᴮT_A = [Rᵀ, −Rᵀt; 0 1]</div><div class="mats">${matHTML(Ti, 3, (i, j) => j === 3 && i < 3)}</div>
−Rᵀt = (<b>${fmt(Ti[0][3], 3)}</b>, <b>${fmt(Ti[1][3], 3)}</b>, 0) &nbsp;<span class="k">(−t = (${fmt(-k.tx, 1)}, ${fmt(-k.ty, 1)}, 0)이 아님)</span><br>
검산 ᴮT_A·ᴬp = (${fmt(bp[0], 3)}, ${fmt(bp[1], 3)}) <span class="ok">✓ = ᴮp</span>
${$('fr-wrong').checked ? `<br><span class="bad">잘못된 계산 ᴬp − t = (${fmt(wrongB[0], 3)}, ${fmt(wrongB[1], 3)}): 회전을 되돌리지 않아 B축 성분이 아닙니다</span>` : ''}`;
  }
  L.bind(['fr-th', 'fr-tx', 'fr-ty', 'fr-bx', 'fr-by'], () => st.redraw());
  $('fr-wrong').addEventListener('change', () => st.redraw());
  const PR = { lec: [30, 10, 5, 3, 7], tr: [0, 10, 5, 3, 7], rot: [90, 0, 0, 1, 0], q1: [90, 2, 1, 1, 0] };
  document.querySelectorAll('[data-fr]').forEach(b => b.addEventListener('click', () => { const p = PR[b.dataset.fr];['fr-th', 'fr-tx', 'fr-ty', 'fr-bx', 'fr-by'].forEach((id, i) => L.setv(id, p[i])); st.redraw(); }));
  L.pointer(st, {
    down: p => {
      const k = calc(), d = (x, y) => Math.hypot(view.X(x) - p[0], view.Y(y) - p[1]);
      const hx = [k.tx + 2.2 * Math.cos(k.th), k.ty + 2.2 * Math.sin(k.th)];
      drag = d(hx[0], hx[1]) < 16 ? 'rot' : d(k.tx, k.ty) < 16 ? 'org' : 'pt';
      this_move(p);
    },
    move: p => this_move(p)
  });
  function this_move(p) {
    const w = view.inv(p[0], p[1]), k = calc();
    if (drag === 'org') { L.setv('fr-tx', Math.round(w[0] * 2) / 2); L.setv('fr-ty', Math.round(w[1] * 2) / 2); }
    else if (drag === 'rot') L.setv('fr-th', Math.round(Math.atan2(w[1] - k.ty, w[0] - k.tx) * R2D));
    else { const b = L.app(k.Ti, [w[0], w[1], 0]); L.setv('fr-bx', Math.round(b[0] * 10) / 10); L.setv('fr-by', Math.round(b[1] * 10) / 10); }
    st.redraw();
  }
}

/* ---------- 2. 오일러각 ---------- */
{
  const fig = $('eu-fig'), st = L.canvas(fig, draw), v = new L.View3D(st, { size: 1.25, center: [0, 0, 0], yaw: -0.6, pitch: 0.38 });
  const plane = { body: [[-0.85, 0, 0], [0.95, 0, 0]], wing: [[0.25, 0, 0], [-0.15, -0.95, 0], [-0.35, -0.95, 0], [-0.15, 0, 0], [-0.35, 0.95, 0], [-0.15, 0.95, 0]], fin: [[-0.55, 0, 0], [-0.8, 0, 0.38], [-0.92, 0, 0.38], [-0.85, 0, 0]] };
  function ops() {
    const a = L.val('eu-a') * D2R, b = L.val('eu-b') * D2R, g = L.val('eu-g') * D2R;
    return $('eu-ord').value === 'ZYX' ? [[L.rz, a, 'z', 'α'], [L.ry, b, 'y′', 'β'], [L.rx, g, 'x″', 'γ']] : [[L.rx, g, 'x', 'γ'], [L.ry, b, 'y′', 'β'], [L.rz, a, 'z″', 'α']];
  }
  function Rs(s) { const o = ops(), out = []; let R = L.I4(); out.push(R); o.forEach((op, i) => { R = L.mul(R, op[0](op[1] * L.clamp(s - i, 0, 1))); out.push(R); }); return out; }
  function poly(R, pts, fill, stroke) {
    const c = st.ctx, P2 = pts.map(p => v.proj(L.app(R, p))); c.beginPath(); P2.forEach((p, i) => i ? c.lineTo(p[0], p[1]) : c.moveTo(p[0], p[1])); c.closePath();
    c.fillStyle = fill; c.fill(); c.strokeStyle = stroke; c.lineWidth = 1.5; c.stroke();
  }
  function draw() {
    const P = L.P(), s = L.val('eu-s'), R = Rs(s);
    v.grid(3, 0.4, -0.9);
    [[0, P.x], [1, P.y], [2, P.z]].forEach(([j, cl]) => { const e = [0, 0, 0]; e[j] = 1.25; v.line([0, 0, 0], e, cl, 1.5, [4, 4]); });
    v.label([1.3, 0, 0], 'x_A', P.x, { w: 700 }); v.label([0, 1.3, 0], 'y_A', P.y, { w: 700 }); v.label([0, 0, 1.3], 'z_A', P.z, { w: 700 });
    for (let i = 1; i < 3; i++) if (s > i) v.frame(R[i], 0.8, '', { alpha: 0.3, w: 1.5 });
    const Rf = R[3];
    poly(Rf, plane.wing.slice(0, 4), 'rgba(127,127,127,.18)', P.mut); poly(Rf, [plane.wing[0], plane.wing[3], plane.wing[5], plane.wing[4]], 'rgba(127,127,127,.18)', P.mut);
    poly(Rf, plane.fin, 'rgba(127,127,127,.25)', P.mut);
    v.line(L.app(Rf, plane.body[0]), L.app(Rf, plane.body[1]), P.ink, 6);
    v.frame(Rf, 1.05, '', { w: 3, axes: true, sub: '_B' });
    out(R, s);
  }
  function out(R, s) {
    const o = ops(), Rf = R[3], M = [0, 1, 2].map(i => Rf[i].slice(0, 3));
    const cl = [0, 1, 2].map(j => Math.hypot(M[0][j], M[1][j], M[2][j]));
    const dt = [[0, 1], [0, 2], [1, 2]].map(([i, j]) => M[0][i] * M[0][j] + M[1][i] * M[1][j] + M[2][i] * M[2][j]);
    const step = Math.min(3, Math.floor(s + 1e-6));
    const other = $('eu-ord').value === 'ZYX' ? L.muls(L.rx(L.val('eu-g') * D2R), L.ry(L.val('eu-b') * D2R), L.rz(L.val('eu-a') * D2R)) : L.muls(L.rz(L.val('eu-a') * D2R), L.ry(L.val('eu-b') * D2R), L.rx(L.val('eu-g') * D2R));
    const O = [0, 1, 2].map(i => other[i].slice(0, 3));
    let diff = 0; for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) diff += (O[i][j] - M[i][j]) ** 2;
    const names = $('eu-ord').value === 'ZYX' ? 'Rz(α) Ry(β) Rx(γ)' : 'Rx(γ) Ry(β) Rz(α)';
    $('eu-out').innerHTML = `<div class="k">단계: ${o.map((op, i) => `<span style="${i < step ? '' : 'opacity:.45'}">${i + 1}) ${op[2]}축 ${op[3]}=${fmt(op[1] * R2D, 0)}°</span>`).join(' → ')}</div>
<div class="k">R = ${names}${s < 3 ? ' (진행 중)' : ''}</div><div class="mats">${matHTML(M, 4)}</div>
<span class="k">열 = 몸체 x, y, z축의 A 좌표</span><br>
열 길이 ${cl.map(x => fmt(x, 3)).join(', ')} · 내적 ${dt.map(x => fmt(x, 3)).join(', ')} · det = <b>${fmt(L.det(M), 3)}</b><br>
<div class="k" style="margin-top:6px">반대 순서로 같은 각을 곱하면</div><div class="mats">${matHTML(O, 4)}</div>
차이 ‖ΔR‖ = <b>${fmt(Math.sqrt(diff), 3)}</b> ${Math.sqrt(diff) > 1e-3 ? '<span class="bad">→ 순서가 다르면 다른 자세</span>' : '<span class="ok">(이 각에서는 같음)</span>'}`;
  }
  L.bind(['eu-a', 'eu-b', 'eu-g', 'eu-s'], () => st.redraw());
  $('eu-ord').addEventListener('change', () => st.redraw());
  const PR = { lec: [30, 45, 60], yaw: [60, 0, 0], pitch: [0, 40, 0], roll: [0, 0, 60] };
  document.querySelectorAll('[data-eu]').forEach(b => b.addEventListener('click', () => { const p = PR[b.dataset.eu]; L.setv('eu-a', p[0]); L.setv('eu-b', p[1]); L.setv('eu-g', p[2]); L.setv('eu-s', 3); st.redraw(); }));
  let play = -1;
  $('eu-play').addEventListener('click', () => { play = 0; });
  L.loop(fig, dt => { if (play < 0) return; play += dt; L.setv('eu-s', Math.min(3, play * 1.0).toFixed(2)); st.redraw(); if (play >= 3) play = -1; });
}

/* ---------- 3. DH 4단계 ---------- */
{
  const fig = $('dh-fig'), st = L.canvas(fig, draw), v = new L.View3D(st, { size: 1.0, center: [0.35, 0, 0.3], yaw: -0.5, pitch: 0.35 });
  function ops() {
    const al = L.val('dh-al') * D2R, a = L.val('dh-a'), th = L.val('dh-th') * D2R, d = L.val('dh-d');
    return $('dh-conv').value === 'mod'
      ? [['Rx', al, f => L.rx(al * f), `x_(i−1) 주위로 α_(i−1) = ${fmt(al * R2D, 0)}° 회전`], ['Tx', a, f => L.tr(a * f, 0, 0), `x_(i−1) 따라 a_(i−1) = ${fmt(a, 2)} 이동`], ['Rz', th, f => L.rz(th * f), `z_i 주위로 θ_i = ${fmt(th * R2D, 0)}° 회전`], ['Tz', d, f => L.tr(0, 0, d * f), `z_i 따라 d_i = ${fmt(d, 2)} 이동`]]
      : [['Rz', th, f => L.rz(th * f), `z_(i−1) 주위로 θ_i = ${fmt(th * R2D, 0)}° 회전`], ['Tz', d, f => L.tr(0, 0, d * f), `z_(i−1) 따라 d_i = ${fmt(d, 2)} 이동`], ['Tx', a, f => L.tr(a * f, 0, 0), `x_i 따라 a_i = ${fmt(a, 2)} 이동`], ['Rx', al, f => L.rx(al * f), `x_i 주위로 α_i = ${fmt(al * R2D, 0)}° 회전`]];
  }
  function chain(s) { const o = ops(), Ts = [L.I4()]; let T = L.I4(); o.forEach((op, i) => { T = L.mul(T, op[2](L.clamp(s - i, 0, 1))); Ts.push(T); }); return Ts; }
  function draw() {
    const P = L.P(), s = L.val('dh-s'), Ts = chain(s), full = chain(4), F = full[4], mod = $('dh-conv').value === 'mod';
    v.grid(3, 0.3, -0.3);
    v.line([0, 0, -0.5], [0, 0, 1.1], P.ghost, 2, [6, 5]); v.label([0, 0, 1.15], mod ? 'z_(i−1) (관절 i−1 축)' : 'z_(i−1) (관절 i 축)', P.mut, { w: 600 });
    const of = L.org(F), zf = L.col(F, 2);
    v.line(L.sub(of, L.sc(zf, 0.7)), L.add(of, L.sc(zf, 0.7)), P.ghost, 2, [6, 5]); v.label(L.add(of, L.sc(zf, 0.75)), mod ? 'z_i (관절 i 축)' : 'z_i (관절 i+1 축)', P.mut, { w: 600 });
    // 공통법선 a, 오프셋 d
    const a = L.val('dh-a'), d = L.val('dh-d');
    if (mod) { v.line([0, 0, 0], [a, 0, 0], P.acc, 6); v.label([a / 2, 0, 0], 'a', P.acc, { w: 700, dy: -12 }); const m = L.app(full[2], [0, 0, 0]); v.line(m, of, P.z, 5); v.label(L.add(m, L.sc(L.sub(of, m), 0.5)), 'd', P.z, { w: 700, dx: 10 }); }
    else { v.line([0, 0, 0], [0, 0, d], P.z, 5); v.label([0, 0, d / 2], 'd', P.z, { w: 700, dx: 10 }); const m = L.org(full[2]); v.line(m, L.org(full[3]), P.acc, 6); v.label(L.add(m, L.sc(L.sub(L.org(full[3]), m), 0.5)), 'a', P.acc, { w: 700, dy: -12 }); }
    v.frame(Ts[0], 0.35, '{i−1}', { w: 3, axes: true });
    for (let i = 1; i < 4; i++) if (s > i - 0.001 && s < 4) v.frame(Ts[i], 0.3, '', { alpha: 0.3, w: 1.5 });
    v.frame(Ts[4], 0.4, s >= 3.999 ? '{i}' : '현재', { w: 3.2, axes: true, lc: P.acc });
    out(s, Ts[4], F);
  }
  function out(s, Tc, F) {
    const o = ops(), mod = $('dh-conv').value === 'mod';
    const al = L.val('dh-al'), a = L.val('dh-a'), th = L.val('dh-th'), d = L.val('dh-d');
    const ca = Math.cos(al * D2R), sa = Math.sin(al * D2R);
    $('dh-out').innerHTML = `<div class="k">${mod ? 'A_i = Rx(α_(i−1)) · Tx(a_(i−1)) · Rz(θ_i) · Tz(d_i)' : 'A_i = Rz(θ_i) · Tz(d_i) · Tx(a_i) · Rx(α_i)'}</div>
${o.map((op, i) => `<div style="${s >= i + 1 - 1e-6 ? '' : 'opacity:.45'}">${s >= i + 1 - 1e-6 ? '✓' : (s > i ? '▸' : '·')} ${i + 1}) ${op[3]}</div>`).join('')}
<div class="k" style="margin-top:6px">${s < 4 ? '지금까지 곱한 결과' : '완성된 A_i'}</div><div class="mats">${matHTML(Tc, 3)}</div>
${mod ? `<div class="k">이동열 [a, −d·sinα, d·cosα] = [${fmt(a, 3)}, ${fmt(-d * sa, 3)}, ${fmt(d * ca, 3)}]</div>` : `<div class="k">표준 DH 이동열 [a·cosθ, a·sinθ, d] = [${fmt(a * Math.cos(th * D2R), 3)}, ${fmt(a * Math.sin(th * D2R), 3)}, ${fmt(d, 3)}]</div>`}
<div class="k">DH 표 한 행: (α, a, d, θ) = (${al}°, ${a}, ${d}, ${th}°)</div>`;
  }
  L.bind(['dh-al', 'dh-a', 'dh-th', 'dh-d', 'dh-s'], () => st.redraw());
  $('dh-conv').addEventListener('change', () => st.redraw());
  let play = -1; $('dh-play').addEventListener('click', () => { play = 0; });
  L.loop(fig, dt => { if (play < 0) return; play += dt; L.setv('dh-s', Math.min(4, play * 0.8).toFixed(2)); st.redraw(); if (play * 0.8 >= 4) play = -1; });
}

/* ---------- 4. 체인 3D ---------- */
{
  const fig = $('ch-fig'), st = L.canvas(fig, draw); let rb = ROB.puma, q = rb.q0.slice(), dance = false, tt = 0;
  const v = new L.View3D(st, { size: rb.size * 0.8, center: rb.center });
  const sel = $('ch-rb'); sel.innerHTML = Object.entries(ROB).map(([k, r]) => `<option value="${k}">${r.name}</option>`).join(''); sel.value = 'puma';
  function build() {
    $('ch-q').innerHTML = rb.rows.map((r, i) => r.t === 'F' ? '' : r.t === 'R'
      ? `<div class="ctl"><label for="chq${i}">θ${i + 1}</label><input type="range" id="chq${i}" min="-180" max="180" value="${q[i]}" data-u="°"><output for="chq${i}"></output></div>`
      : `<div class="ctl"><label for="chq${i}">d${i + 1}</label><input type="range" id="chq${i}" min="${r.lo}" max="${r.hi}" step="0.01" value="${q[i]}" data-u=" m"><output for="chq${i}"></output></div>`).join('');
    L.bind(rb.rows.map((r, i) => 'chq' + i), (id, el) => { q[+id.slice(3)] = +el.value; st.redraw(); });
    $('ch-note').textContent = rb.note;
  }
  function draw() {
    const Ts = fk(rb, q), P = L.P(), pe = drawRobot(v, rb, Ts, { frames: $('ch-fr').checked }), J = jac(rb, Ts);
    if ($('ch-jc').checked) {
      const k = rb.size * 0.45; J[0].forEach((_, j) => { const cv = [J[0][j], J[1][j], J[2][j]]; if (L.norm(cv) < 1e-6) return; const e = L.add(pe, L.sc(cv, k)); v.arrow(pe, e, P.acc, 2.4); v.label(e, 'J' + (j + 1), P.acc, { w: 700, dx: 8 }); });
    }
    out(Ts, J);
  }
  function out(Ts, J) {
    const E = Ts[Ts.length - 1], pe = L.org(E), n = J[0].length;
    $('ch-tab').innerHTML = `<table class="t"><thead><tr><th>i</th><th>α_(i−1)</th><th>a_(i−1)</th><th>d_i</th><th>θ_i</th></tr></thead><tbody>${rb.rows.map((r, i) => `<tr><td>${r.t === 'F' ? 'EE' : i + 1}</td><td class="n">${r.al}°</td><td class="n">${r.a}</td><td class="n" style="${r.t === 'P' ? 'background:var(--hi)' : ''}">${r.t === 'P' ? fmt(q[i], 2) : r.d}</td><td class="n" style="${r.t === 'R' ? 'background:var(--hi)' : ''}">${r.t === 'R' ? fmt(q[i], 0) + '°' : (r.th || 0) + '°'}</td></tr>`).join('')}</tbody></table>`;
    const rk = L.rank(J), JtJ = L.mul(L.T_(J), J), w = Math.sqrt(Math.max(0, L.det(JtJ)));
    $('ch-T').innerHTML = L.kpi([['끝단 위치 p', `(${fmt(pe[0], 2)}, ${fmt(pe[1], 2)}, ${fmt(pe[2], 2)})`], ['rank J', `${rk} / ${n}`, rk < Math.min(6, n) ? 'bad' : 'ok'], ['조작성 w', fmt(w, 3), w < 1e-3 ? 'bad' : '']]) + `<div class="k">⁰T_E = A₁A₂⋯${rb.rows.some(r => r.t === 'F') ? 'A_EE' : 'A_n'}</div><div class="mats">${matHTML(E, 3, (i, j) => j === 3 && i < 3)}</div>
끝단 위치 p = (<b>${fmt(pe[0], 3)}</b>, <b>${fmt(pe[1], 3)}</b>, <b>${fmt(pe[2], 3)}</b>)<br><span class="k">왼쪽 위 3×3 = 방향, 4열 = 위치, 마지막 행 [0 0 0 1]</span>`;
    const rows = ['v_x', 'v_y', 'v_z', 'ω_x', 'ω_y', 'ω_z'];
    $('ch-J').innerHTML = `<div class="k">기하 자코비안 J (6×${n}) · 위 3행 선속도, 아래 3행 각속도</div><div class="mats"><table class="mat"><tbody>${J.map((r, i) => `<tr><td style="color:var(--mut)">${rows[i]}</td>${r.map(x => `<td>${fmt(x, 3)}</td>`).join('')}</tr>`).join('')}</tbody></table></div>
rank J = <b>${rk}</b> / 관절 수 ${n} ${rk < Math.min(6, n) ? '<span class="bad">→ 특이 자세: 어떤 방향으로는 순간속도를 낼 수 없음</span>' : ''}<br>
조작성 w = √det(JᵀJ) = <b>${fmt(w, 4)}</b> ${n < 6 ? `<span class="k">(열이 ${n}개라 6D 속도를 모두 만들 수 없음, 열공간 차원 ≤ ${n})</span>` : ''}`;
  }
  sel.addEventListener('change', () => { rb = ROB[sel.value]; q = rb.q0.slice(); v.size = rb.size * 0.8; v.center = rb.center; build(); st.redraw(); });
  $('ch-fr').addEventListener('change', () => st.redraw()); $('ch-jc').addEventListener('change', () => st.redraw());
  $('ch-zero').addEventListener('click', () => { q = rb.rows.map((r, i) => r.t === 'P' ? (r.lo + r.hi) / 2 : 0); build(); st.redraw(); });
  $('ch-dance').addEventListener('click', e => { dance = !dance; e.target.classList.toggle('on', dance); });
  L.loop(fig, dt => {
    if (!dance) return; tt += dt;
    rb.rows.forEach((r, i) => { if (r.t === 'R') q[i] = Math.round(rb.q0[i] + 40 * Math.sin(tt * (0.6 + i * 0.17) + i)); else if (r.t === 'P') q[i] = +(r.lo + (r.hi - r.lo) * (0.5 + 0.45 * Math.sin(tt * (0.7 + i * 0.2)))).toFixed(2); const el = $('chq' + i); if (el) L.setv('chq' + i, q[i]); });
    st.redraw();
  });
  build();
}

/* ---------- 5. 평면 2R/3R ---------- */
{
  const fig = $('pl-fig'), st = L.canvas(fig, draw), dst = L.canvas($('pl-det'), drawDet);
  const S = { mode: 'ik', tx: 1, ty: 1, br: 1 };
  let view = null;
  const n = () => +$('pl-n').value;
  const Ls = () => [L.val('pl-L1'), L.val('pl-L2'), n() === 3 ? L.val('pl-L3') : 0];
  function solve(br) {
    const [L1, L2, L3] = Ls(), phi = L.val('pl-phi') * D2R;
    const xw = S.tx - L3 * Math.cos(phi), yw = S.ty - L3 * Math.sin(phi);
    const c2 = (xw * xw + yw * yw - L1 * L1 - L2 * L2) / (2 * L1 * L2), ok = Math.abs(c2) <= 1 + 1e-9;
    if (!ok) { const t1 = Math.atan2(yw, xw), t2 = c2 > 1 ? 0 : Math.PI; return { ok, c2, xw, yw, t1, t2, t3: wrap(phi - t1 - t2), phi }; }
    const cc = L.clamp(c2, -1, 1), s2 = br * Math.sqrt(1 - cc * cc), t2 = Math.atan2(s2, cc), k1 = L1 + L2 * cc, k2 = L2 * s2;
    const t1 = wrap(Math.atan2(yw, xw) - Math.atan2(k2, k1));
    return { ok, c2: cc, s2, t2, k1, k2, t1, t3: wrap(phi - t1 - t2), xw, yw, phi, b1: Math.atan2(yw, xw), b2: Math.atan2(k2, k1) };
  }
  function joints(t) { const [L1, L2, L3] = Ls(); const a1 = t[0], a2 = a1 + t[1], a3 = a2 + t[2]; const p1 = [L1 * Math.cos(a1), L1 * Math.sin(a1)], p2 = [p1[0] + L2 * Math.cos(a2), p1[1] + L2 * Math.sin(a2)], p3 = [p2[0] + L3 * Math.cos(a3), p2[1] + L3 * Math.sin(a3)]; return n() === 3 ? [[0, 0], p1, p2, p3] : [[0, 0], p1, p2]; }
  function current() {
    if (S.mode === 'ik') { const s = solve(S.br); L.setv('pl-t1', Math.round(s.t1 * R2D)); L.setv('pl-t2', Math.round(s.t2 * R2D)); L.setv('pl-t3', Math.round(s.t3 * R2D)); return { s, t: [s.t1, s.t2, s.t3] }; }
    return { s: null, t: [L.val('pl-t1') * D2R, L.val('pl-t2') * D2R, L.val('pl-t3') * D2R] };
  }
  function J3(t) { // 2×n 위치 J + 방향행
    const p = joints(t), pe = p[p.length - 1], nn = n(); const Jv = [[], []];
    for (let i = 0; i < nn; i++) { Jv[0].push(-(pe[1] - p[i][1])); Jv[1].push(pe[0] - p[i][0]); }
    return { Jv, pe, p };
  }
  function draw() {
    const P = L.P(), c = st.ctx, W = st.W, H = st.H, [L1, L2, L3] = Ls(), R = L1 + L2 + L3;
    const sc = Math.min(W, H) / (2.3 * R), ox = W / 2, oy = H / 2;
    const X = x => ox + x * sc, Y = y => oy - y * sc; view = { inv: (px, py) => [(px - ox) / sc, (oy - py) / sc] };
    const { s, t } = current(), { Jv, pe, p } = J3(t);
    // 격자
    c.strokeStyle = P.line; c.lineWidth = 1;
    for (let g = -Math.ceil(R / 0.5) * 0.5; g <= R + 0.01; g += 0.5) { c.beginPath(); c.moveTo(X(g), 0); c.lineTo(X(g), H); c.stroke(); c.beginPath(); c.moveTo(0, Y(g)); c.lineTo(W, Y(g)); c.stroke(); }
    if ($('pl-ws').checked) {
      c.fillStyle = P.soft; c.beginPath(); c.arc(X(0), Y(0), (L1 + L2) * sc, 0, 7); c.arc(X(0), Y(0), Math.abs(L1 - L2) * sc, 0, 7, true); c.fill();
      if (n() === 3) { c.strokeStyle = P.acc; c.setLineDash([5, 5]); c.beginPath(); c.arc(X(0), Y(0), R * sc, 0, 7); c.stroke(); c.setLineDash([]); }
      L.text(c, n() === 3 ? '손목점 도달영역' : '도달 작업공간 |L₁−L₂| ≤ r ≤ L₁+L₂', X(0), Y(-(L1 + L2)) - 12, P.mut, { align: 'center', size: 12 });
    }
    L.arrow(c, X(0), Y(0), X(0.45 * R), Y(0), P.x, 2); L.arrow(c, X(0), Y(0), X(0), Y(0.45 * R), P.y, 2);
    // 다른 분기
    if (S.mode === 'ik' && s.ok) { const o = solve(-S.br), q = joints([o.t1, o.t2, o.t3]); c.strokeStyle = P.ghost; c.lineWidth = 5; c.setLineDash([8, 6]); c.beginPath(); q.forEach((pt, i) => i ? c.lineTo(X(pt[0]), Y(pt[1])) : c.moveTo(X(pt[0]), Y(pt[1]))); c.stroke(); c.setLineDash([]); }
    // J 열
    if ($('pl-jc').checked) {
      for (let i = 0; i < n(); i++) {
        c.strokeStyle = P.ghost; c.lineWidth = 1; c.setLineDash([3, 4]); c.beginPath(); c.moveTo(X(p[i][0]), Y(p[i][1])); c.lineTo(X(pe[0]), Y(pe[1])); c.stroke(); c.setLineDash([]);
        const k = 0.4, cl = [P.x, P.y, P.z][i]; L.arrow(c, X(pe[0]), Y(pe[1]), X(pe[0] + Jv[0][i] * k), Y(pe[1] + Jv[1][i] * k), cl, 2); L.text(c, 'J' + (i + 1), X(pe[0] + Jv[0][i] * k) + 6, Y(pe[1] + Jv[1][i] * k) - 8, cl, { w: 700, size: 12 });
      }
    }
    // 속도 타원
    const A = [Jv[0].reduce((a, v) => a + v * v, 0), Jv[0].reduce((a, v, i) => a + v * Jv[1][i], 0), Jv[1].reduce((a, v) => a + v * v, 0)];
    const m = (A[0] + A[2]) / 2, dd = Math.sqrt(((A[0] - A[2]) / 2) ** 2 + A[1] ** 2), l1 = m + dd, l2 = Math.max(0, m - dd), ang = 0.5 * Math.atan2(2 * A[1], A[0] - A[2]);
    if ($('pl-el').checked) { const k = 0.4 * sc; c.strokeStyle = P.acc; c.fillStyle = 'rgba(255,79,0,.08)'; c.lineWidth = 1.5; c.beginPath(); c.ellipse(X(pe[0]), Y(pe[1]), Math.max(1, Math.sqrt(l1) * k), Math.max(1, Math.sqrt(l2) * k), -ang, 0, 7); c.fill(); c.stroke(); }
    // 팔
    c.strokeStyle = P.ink; c.lineWidth = 9; c.lineCap = 'round'; c.lineJoin = 'round'; c.beginPath(); p.forEach((pt, i) => i ? c.lineTo(X(pt[0]), Y(pt[1])) : c.moveTo(X(pt[0]), Y(pt[1]))); c.stroke();
    p.slice(0, n()).forEach((pt, i) => { c.fillStyle = P.bg; c.strokeStyle = P.ink; c.lineWidth = 3; c.beginPath(); c.arc(X(pt[0]), Y(pt[1]), 8, 0, 7); c.fill(); c.stroke(); L.text(c, 'θ' + (i + 1), X(pt[0]) + 12, Y(pt[1]) + 14, P.mut, { size: 12, w: 600 }); });
    c.fillStyle = P.ink; c.beginPath(); c.moveTo(X(0) - 14, Y(0) + 16); c.lineTo(X(0) + 14, Y(0) + 16); c.lineTo(X(0), Y(0)); c.fill();
    c.fillStyle = P.acc; c.beginPath(); c.arc(X(pe[0]), Y(pe[1]), 6, 0, 7); c.fill();
    // 속도·힘
    const qd = [L.val('pl-qd1'), L.val('pl-qd2'), L.val('pl-qd3')].slice(0, n());
    const xd = [0, 1].map(r => Jv[r].reduce((a, v, i) => a + v * qd[i], 0));
    L.arrow(c, X(pe[0]), Y(pe[1]), X(pe[0] + xd[0] * 0.4), Y(pe[1] + xd[1] * 0.4), P.acc, 4, 12);
    L.text(c, 'ẋ', X(pe[0] + xd[0] * 0.4) + 8, Y(pe[1] + xd[1] * 0.4), P.acc, { w: 700, size: 15 });
    const F = [L.val('pl-fx'), L.val('pl-fy')];
    if ($('pl-fo').checked && Math.hypot(...F) > 0) { L.arrow(c, X(pe[0]), Y(pe[1]), X(pe[0] + F[0] * 0.05), Y(pe[1] + F[1] * 0.05), P.z, 3); L.text(c, 'F', X(pe[0] + F[0] * 0.05) + 8, Y(pe[1] + F[1] * 0.05), P.z, { w: 700 }); }
    // 목표
    if (S.mode === 'ik') { const tx = X(S.tx), ty = Y(S.ty); c.strokeStyle = s.ok ? P.acc : P.bad; c.lineWidth = 2; c.beginPath(); c.arc(tx, ty, 12, 0, 7); c.moveTo(tx - 18, ty); c.lineTo(tx + 18, ty); c.moveTo(tx, ty - 18); c.lineTo(tx, ty + 18); c.stroke();
      if (n() === 3) L.arrow(c, tx, ty, tx + 30 * Math.cos(s.phi), ty - 30 * Math.sin(s.phi), P.acc, 2);
      if (!s.ok) L.text(c, '도달 불가', tx + 16, ty - 18, P.bad, { w: 700 }); }
    outIK(s, t, pe); outJ(Jv, qd, xd, [l1, l2], F, t); dst.redraw();
  }
  function outIK(s, t, pe) {
    const [L1, L2, L3] = Ls(), N = n();
    if (S.mode === 'ik') {
      let h = `<div class="k">역기구학 (목표 x=${fmt(S.tx, 3)}, y=${fmt(S.ty, 3)}${N === 3 ? `, φ=${fmt(s.phi * R2D, 0)}°` : ''})</div>`;
      if (N === 3) h += `손목점 x_w = x − L₃cosφ = <b>${fmt(s.xw, 3)}</b>, y_w = <b>${fmt(s.yw, 3)}</b><br>`;
      h += `c₂ = (${fmt(s.xw, 3)}² + ${fmt(s.yw, 3)}² − ${fmt(L1, 2)}² − ${fmt(L2, 2)}²) / (2·${fmt(L1, 2)}·${fmt(L2, 2)}) = <b>${fmt(s.c2, 4)}</b><br>`;
      if (!s.ok) return $('pl-ik').innerHTML = L.kpi([['c₂', fmt(s.c2, 3), 'bad'], ['해', '없음 (작업공간 밖)', 'bad']]) + h + `<span class="bad">|c₂| = ${fmt(Math.abs(s.c2), 3)} &gt; 1 → 실수해 없음 (작업공간 밖). 팔을 목표 방향으로 ${s.c2 > 1 ? '완전히 편' : '접은'} 자세를 표시함</span>`;
      h += `s₂ = ${S.br > 0 ? '+' : '−'}√(1−c₂²) = <b>${fmt(s.s2, 4)}</b> <span class="k">(분기 ${S.br > 0 ? '+' : '−'})</span><br>θ₂ = atan2(s₂, c₂) = <b>${deg(s.t2)}</b><br>k₁ = L₁ + L₂c₂ = ${fmt(s.k1, 4)}, k₂ = L₂s₂ = ${fmt(s.k2, 4)}<br>θ₁ = atan2(y,x) − atan2(k₂,k₁) = ${deg(s.b1)} − ${deg(s.b2)} = <b>${deg(s.t1)}</b><br>`;
      if (N === 3) h += `θ₃ = φ − θ₁ − θ₂ = <b>${deg(s.t3)}</b><br>`;
      const o = solve(-S.br); h += `<span class="k">다른 해: (θ₁, θ₂${N === 3 ? ', θ₃' : ''}) = (${deg(o.t1)}, ${deg(o.t2)}${N === 3 ? ', ' + deg(o.t3) : ''})</span><br>`;
      h += `FK 검산: (${fmt(pe[0], 3)}, ${fmt(pe[1], 3)}) <span class="ok">✓</span>`;
      $('pl-ik').innerHTML = L.kpi([['θ₁', deg(s.t1)], ['θ₂', deg(s.t2)], N === 3 && ['θ₃', deg(s.t3)], ['c₂', fmt(s.c2, 3)]]) + h;
    } else {
      const c = a => fmt(Math.cos(a), 3), sn = a => fmt(Math.sin(a), 3);
      $('pl-ik').innerHTML = `<div class="k">정기구학 (관절 → 끝단)</div>x = L₁c₁ + L₂c₁₂${N === 3 ? ' + L₃c₁₂₃' : ''} = ${fmt(L1, 2)}·${c(t[0])} + ${fmt(L2, 2)}·${c(t[0] + t[1])}${N === 3 ? ` + ${fmt(L3, 2)}·${c(t[0] + t[1] + t[2])}` : ''} = <b>${fmt(pe[0], 4)}</b><br>y = L₁s₁ + L₂s₁₂${N === 3 ? ' + L₃s₁₂₃' : ''} = ${fmt(L1, 2)}·${sn(t[0])} + ${fmt(L2, 2)}·${sn(t[0] + t[1])}${N === 3 ? ` + ${fmt(L3, 2)}·${sn(t[0] + t[1] + t[2])}` : ''} = <b>${fmt(pe[1], 4)}</b><br>${N === 3 ? `φ = θ₁+θ₂+θ₃ = <b>${deg(wrap(t[0] + t[1] + t[2]))}</b><br>` : ''}<span class="k">그림을 누르면 역기구학 모드로 바뀝니다</span>`;
    }
  }
  function outJ(Jv, qd, xd, lam, F, t) {
    const N = n(), M = N === 3 ? [...Jv, [1, 1, 1]] : Jv, dJ = L1L2s2(t);
    const tau = Jv[0].map((_, i) => Jv[0][i] * F[0] + Jv[1][i] * F[1]);
    const near = Math.abs(Math.sin(t[1])) < 0.06;
    $('pl-j').innerHTML = L.kpi([['det J', fmt(dJ, 3), near ? 'bad' : ''], ['끝단 속도 |ẋ|', fmt(Math.hypot(...xd), 3) + ' m/s'], ['상태', near ? '특이점 근처' : '정상', near ? 'bad' : 'ok']]) + `<div class="k">J = ∂(x, y${N === 3 ? ', φ' : ''}) / ∂θ  (${M.length}×${N})</div><div class="mats">${matHTML(M, 3, (i) => i === 2)}<span>·</span>${matHTML(qd.map(v => [v]), 2)}<span>=</span>${matHTML([...xd.map(v => [v]), ...(N === 3 ? [[qd.reduce((a, b) => a + b, 0)]] : [])], 3)}</div>
det J = L₁L₂ sinθ₂ = <b>${fmt(dJ, 4)}</b> ${near ? '<span class="bad">→ 특이점 근처: 타원이 선으로 납작해짐</span>' : ''}<br>
|ẋ| = ${fmt(Math.hypot(...xd), 3)} m/s · 타원 반축 σ = ${fmt(Math.sqrt(lam[0]), 3)}, ${fmt(Math.sqrt(lam[1]), 3)}`;
    const mx = Math.max(1, ...tau.map(Math.abs));
    $('pl-tau').innerHTML = `<div class="k">τ = J_vᵀ F  (F = (${fmt(F[0], 1)}, ${fmt(F[1], 1)}) N)</div>${tau.map((v, i) => `<div style="display:grid;grid-template-columns:2.4em minmax(0,1fr) 6.5em;gap:6px;align-items:center"><span>τ${i + 1}</span><span style="height:12px;background:var(--line);position:relative;border-radius:3px"><span style="position:absolute;top:0;bottom:0;${v >= 0 ? 'left:50%' : 'right:50%'};width:${Math.abs(v) / mx * 50}%;background:var(--z);border-radius:3px"></span></span><b style="text-align:right">${fmt(v, 3)} N·m</b></div>`).join('')}<span class="k">τᵀq̇ = Fᵀẋ (일률 보존)이라 Jᵀ가 나옵니다</span>`;
  }
  const L1L2s2 = t => L.val('pl-L1') * L.val('pl-L2') * Math.sin(t[1]);
  function drawDet() {
    const P = L.P(), c = dst.ctx, L1 = L.val('pl-L1'), L2 = L.val('pl-L2'), xs = [], ys = [];
    for (let a = -180; a <= 180; a += 3) { xs.push(a); ys.push(L1 * L2 * Math.sin(a * D2R)); }
    const box = { x: 48, y: 26, w: dst.W - 64, h: dst.H - 54 }, m = L1 * L2 * 1.1;
    const { X, Y } = L.plot(c, box, { xr: [-180, 180], yr: [-m, m], series: [{ xs, ys, color: P.ink, w: 2 }], ylab: 'det J = L₁L₂ sinθ₂', xlab: 'θ₂ (°)', vlines: [{ x: 0, color: P.bad }, { x: 180, color: P.bad }, { x: -180, color: P.bad }] });
    const t2 = L.val('pl-t2'); c.fillStyle = P.acc; c.beginPath(); c.arc(X(t2), Y(L1 * L2 * Math.sin(t2 * D2R)), 6, 0, 7); c.fill();
    L.text(c, '특이: θ₂ = 0, ±180°', X(0) + 6, box.y + box.h - 10, P.bad, { size: 12, w: 600 });
  }
  L.pointer(st, { down: p => setT(p), move: p => setT(p) });
  function setT(p) { const w = view.inv(p[0], p[1]); S.tx = +w[0].toFixed(3); S.ty = +w[1].toFixed(3); S.mode = 'ik'; st.redraw(); }
  L.bind(['pl-t1', 'pl-t2', 'pl-t3'], () => { S.mode = 'fk'; st.redraw(); });
  L.bind(['pl-L1', 'pl-L2', 'pl-L3', 'pl-phi', 'pl-qd1', 'pl-qd2', 'pl-qd3', 'pl-fx', 'pl-fy'], () => st.redraw());
  ['pl-ws', 'pl-jc', 'pl-el', 'pl-fo'].forEach(id => $(id).addEventListener('change', () => st.redraw()));
  function showN() { document.querySelectorAll('#planar .pl3').forEach(e => e.style.display = n() === 3 ? '' : 'none'); }
  $('pl-n').addEventListener('change', () => { showN(); if (S.mode === 'fk') { const { pe } = J3([L.val('pl-t1') * D2R, L.val('pl-t2') * D2R, L.val('pl-t3') * D2R]); S.tx = pe[0]; S.ty = pe[1]; } st.redraw(); });
  $('pl-br').addEventListener('click', () => { if (S.mode === 'fk') { const t = [L.val('pl-t1') * D2R, L.val('pl-t2') * D2R, L.val('pl-t3') * D2R], { pe } = J3(t); S.tx = pe[0]; S.ty = pe[1]; L.setv('pl-phi', Math.round(wrap(t[0] + t[1] + t[2]) * R2D)); S.br = Math.sin(t[1]) >= 0 ? -1 : 1; } else S.br = -S.br; S.mode = 'ik'; st.redraw(); });
  const PR = { ex: () => { $('pl-n').value = '2'; L.setv('pl-L1', 1); L.setv('pl-L2', 1); S.tx = 1; S.ty = 1; S.br = 1; S.mode = 'ik'; }, q2: () => { $('pl-n').value = '2'; L.setv('pl-L1', 1); L.setv('pl-L2', 1); S.tx = 0; S.ty = Math.SQRT2; S.br = 1; S.mode = 'ik'; }, out: () => { $('pl-n').value = '2'; L.setv('pl-L1', 1); L.setv('pl-L2', 1); S.tx = 3; S.ty = 0; S.mode = 'ik'; }, sing: () => { L.setv('pl-t1', 30); L.setv('pl-t2', 0); L.setv('pl-t3', 0); S.mode = 'fk'; } };
  document.querySelectorAll('[data-pl]').forEach(b => b.addEventListener('click', () => { PR[b.dataset.pl](); showN(); st.redraw(); }));
  showN();
}

/* ---------- 6. 각속도 ---------- */
{
  const fig = $('om-fig'), st = L.canvas(fig, draw); let ang = 0.4, run = true, rb = [1.1, 0.5], view;
  function draw() {
    const P = L.P(), c = st.ctx, W = st.W, H = st.H, sc = Math.min(W, H) / 4.2, ox = W / 2, oy = H / 2, X = x => ox + x * sc, Y = y => oy - y * sc;
    view = { inv: (px, py) => [(px - ox) / sc, (oy - py) / sc] };
    const w = L.val('om-w'), ca = Math.cos(ang), sa = Math.sin(ang), r = [ca * rb[0] - sa * rb[1], sa * rb[0] + ca * rb[1]], rd = [-w * r[1], w * r[0]];
    const rl = Math.hypot(...r);
    c.strokeStyle = P.line; c.setLineDash([4, 5]); c.beginPath(); c.arc(X(0), Y(0), rl * sc, 0, 7); c.stroke(); c.setLineDash([]);
    c.save(); c.translate(X(0), Y(0)); c.rotate(-ang); c.fillStyle = P.soft; c.strokeStyle = P.ink; c.lineWidth = 2; c.beginPath(); c.roundRect(-1.5 * sc, -1.0 * sc, 3 * sc, 2 * sc, 14); c.fill(); c.stroke(); c.restore();
    L.arrow(c, X(0), Y(0), X(0.7 * ca), Y(0.7 * sa), P.x, 2.5); L.arrow(c, X(0), Y(0), X(-0.7 * sa), Y(0.7 * ca), P.y, 2.5);
    L.text(c, 'x_b', X(0.8 * ca), Y(0.8 * sa), P.x, { w: 700, size: 12 }); L.text(c, 'y_b', X(-0.8 * sa), Y(0.8 * ca), P.y, { w: 700, size: 12 });
    L.arrow(c, X(0), Y(0), X(r[0]), Y(r[1]), P.ink, 3.5); L.text(c, 'r', X(r[0] / 2) - 12, Y(r[1] / 2) - 10, P.ink, { w: 700, size: 15 });
    L.arrow(c, X(r[0]), Y(r[1]), X(r[0] + rd[0] * 0.5), Y(r[1] + rd[1] * 0.5), P.acc, 3.5); L.text(c, 'ṙ = ω × r', X(r[0] + rd[0] * 0.5) + 8, Y(r[1] + rd[1] * 0.5) - 8, P.acc, { w: 700 });
    c.fillStyle = P.acc; c.beginPath(); c.arc(X(r[0]), Y(r[1]), 7, 0, 7); c.fill();
    c.fillStyle = P.z; c.beginPath(); c.arc(X(0), Y(0), 6, 0, 7); c.fill(); L.text(c, `ω = ${fmt(w, 1)} ẑ (${w >= 0 ? '반시계' : '시계'})`, X(0) + 10, Y(0) + 18, P.z, { w: 600, size: 12 });
    const R3 = L.rz(ang), Rm = [0, 1, 2].map(i => R3[i].slice(0, 3)), Sw = [[0, -w, 0], [w, 0, 0], [0, 0, 0]], Rd = L.mul(Sw, Rm);
    $('om-out').innerHTML = `<div class="k">S(ω) · r = ω × r</div><div class="mats">${matHTML(Sw, 1)}<span>·</span>${matHTML([[r[0]], [r[1]], [0]], 3)}<span>=</span>${matHTML([[rd[0]], [rd[1]], [0]], 3)}</div>
|ṙ| = |ω||r| = ${fmt(Math.abs(w), 2)} × ${fmt(rl, 3)} = <b>${fmt(Math.hypot(...rd), 3)}</b> · r·ṙ = ${fmt(r[0] * rd[0] + r[1] * rd[1], 3)} <span class="ok">(수직, 길이 유지)</span>
<div class="k" style="margin-top:6px">Ṙ = S(ω)R (현재 θ = ${deg(wrap(ang), 0)})</div><div class="mats">${matHTML(Rd, 3)}</div><span class="k">ṘRᵀ = S(ω): 대각 0, 대칭 위치 부호 반대</span>`;
  }
  L.bind(['om-w'], () => st.redraw());
  $('om-run').addEventListener('click', e => { run = !run; e.target.textContent = run ? '⏸ 멈춤' : '▶ 회전'; });
  L.pointer(st, { down: p => mv(p), move: p => mv(p) });
  function mv(p) { const w = view.inv(p[0], p[1]), ca = Math.cos(-ang), sa = Math.sin(-ang); rb = [ca * w[0] - sa * w[1], sa * w[0] + ca * w[1]]; st.redraw(); }
  L.loop(fig, dt => { if (!run || L.reduce) return; ang += L.val('om-w') * dt; st.redraw(); });
}
}
