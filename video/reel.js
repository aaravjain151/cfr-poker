/* Teaching a computer to bluff: looping motion piece.
 * The whole frame is a pure function of time: window.render(t) with t in seconds.
 * Every number comes from window.DATA (video/data.js, written by prepare_data.py).
 */
(function () {
  "use strict";
  const D = window.DATA;
  const DUR = 40;                       // loop length (s)
  const W = 1920, H = 1080;
  const RED = "#ef5a60", WHITE = "#ffffff", BODY = "#d2d2d2", MUTED = "#a4a4a4", DIM = "#6b6b6b";
  const stage = document.getElementById("stage");

  /* ---------- timing helpers ---------- */
  function bezier(x1, y1, x2, y2) {
    const cx = 3 * x1, bx = 3 * (x2 - x1) - cx, ax = 1 - cx - bx;
    const cy = 3 * y1, by = 3 * (y2 - y1) - cy, ay = 1 - cy - by;
    const sx = (u) => ((ax * u + bx) * u + cx) * u;
    const sy = (u) => ((ay * u + by) * u + cy) * u;
    const dx = (u) => (3 * ax * u + 2 * bx) * u + cx;
    return function (x) {
      if (x <= 0) return 0; if (x >= 1) return 1;
      let u = x;
      for (let i = 0; i < 8; i++) { const e = sx(u) - x; const d = dx(u); if (Math.abs(e) < 1e-6 || Math.abs(d) < 1e-6) break; u -= e / d; }
      let lo = 0, hi = 1;
      for (let i = 0; i < 30 && Math.abs(sx(u) - x) > 1e-6; i++) { if (sx(u) < x) lo = u; else hi = u; u = (lo + hi) / 2; }
      return sy(u);
    };
  }
  const E = bezier(0.16, 1, 0.3, 1);        // the one entrance ease
  const IO = bezier(0.65, 0, 0.35, 1);      // moves between two held states
  const clamp = (v, a = 0, b = 1) => Math.min(b, Math.max(a, v));
  const lerp = (a, b, p) => a + (b - a) * p;
  const seg = (t, a, b, ease = E) => ease(clamp((t - a) / (b - a)));
  // entrance at a (dur d) and exit at b (dur e); returns {o, dy}
  function life(t, a, b, d = 0.8, e = 0.45, rise = 28) {
    const pi = seg(t, a, a + d, E), po = b == null ? 0 : seg(t, b, b + e, IO);
    return { o: pi * (1 - po), dy: (1 - pi) * rise - po * 18 };
  }

  /* ---------- DOM helpers ---------- */
  function el(tag, cls, parent, html) {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (html != null) n.innerHTML = html;
    (parent || stage).appendChild(n);
    return n;
  }
  function place(n, x, y, extra) { n.style.position = "absolute"; n.style.left = x + "px"; n.style.top = y + "px"; if (extra) Object.assign(n.style, extra); return n; }
  function show(n, o, dx = 0, dy = 0, s = 1) {
    n.style.opacity = o.toFixed(4);
    n.style.visibility = o <= 0.001 ? "hidden" : "visible";
    n.style.transform = `translate(${dx.toFixed(2)}px, ${dy.toFixed(2)}px)` + (s !== 1 ? ` scale(${s.toFixed(4)})` : "");
  }
  const SVGNS = "http://www.w3.org/2000/svg";
  function svgEl(tag, attrs, parent) {
    const n = document.createElementNS(SVGNS, tag);
    for (const k in attrs) n.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(n);
    return n;
  }
  const BLUFF = '<span class="bluff">bluff</span>';
  const fmtInt = (v) => Math.round(v).toLocaleString("en-US");
  function fmtSci(v) {
    if (v >= 0.01) return v.toFixed(3);
    const e = Math.floor(Math.log10(v)); const m = v / Math.pow(10, e);
    return `${m.toFixed(1)}×10<sup>−${-e}</sup>`;
  }
  function fmtSmall(v) {               // plain decimal with 2 significant digits
    if (v >= 0.01) return v.toFixed(3);
    const e = Math.floor(Math.log10(v));
    return v.toFixed(-e + 1);
  }

  /* ---------- suits ---------- */
  const SUIT = {
    heart: "M50 90 C22 68 4 50 4 31 C4 16 15 6 28 6 C38 6 46 12 50 21 C54 12 62 6 72 6 C85 6 96 16 96 31 C96 50 78 68 50 90 Z",
    spade: "M50 4 C78 28 96 44 96 60 C96 74 85 82 73 82 C64 82 56 78 52 71 C53 81 57 89 65 95 L35 95 C43 89 47 81 48 71 C44 78 36 82 27 82 C15 82 4 74 4 60 C4 44 22 28 50 4 Z",
    club: "M50 9 A19 19 0 1 1 49.9 9 Z M27 40 A19 19 0 1 1 26.9 40 Z M73 40 A19 19 0 1 1 72.9 40 Z M44 52 L56 52 C56 72 59 86 66 95 L34 95 C41 86 44 72 44 52 Z",
  };
  const suitSvg = (s) => `<svg viewBox="0 0 100 100"><path fill="currentColor" d="${SUIT[s]}"/></svg>`;
  function makeCard(rank, suit) {
    const c = el("div", "card" + (suit === "heart" ? " red" : ""));
    c.innerHTML =
      `<div class="face"><div class="idx tl">${rank}${suitSvg(suit)}</div><div class="rank">${rank}</div>` +
      `<div class="idx br">${rank}${suitSvg(suit)}</div></div>` +
      `<div class="back"><svg width="240" height="336" viewBox="0 0 240 336">` +
      `<defs><pattern id="hp${rank}${suit}" width="9" height="9" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">` +
      `<line x1="0" y1="0" x2="0" y2="9" stroke="#2f2f2f" stroke-width="1"/></pattern></defs>` +
      `<rect x="14" y="14" width="212" height="308" rx="6" fill="url(#hp${rank}${suit})" stroke="#3a3a3a" stroke-width="1"/>` +
      `</svg></div>`;
    return c;
  }
  // keyframed card track: keys [{t, x, y, r, f, s, o, ease}] — x, y = card centre
  function track(keys) {
    const full = []; let prev = { x: 0, y: 0, r: 0, f: 0, s: 1, o: 1 };
    for (const k of keys) { prev = Object.assign({}, prev, k, { ease: k.ease }); full.push(prev); }
    return function (t) {
      if (t <= full[0].t) return full[0];
      for (let i = 1; i < full.length; i++) {
        const a = full[i - 1], b = full[i];
        if (t <= b.t) {
          const p = (b.ease || E)(clamp((t - a.t) / Math.max(1e-6, b.t - a.t)));
          return { x: lerp(a.x, b.x, p), y: lerp(a.y, b.y, p), r: lerp(a.r, b.r, p), f: lerp(a.f, b.f, p), s: lerp(a.s, b.s, p), o: lerp(a.o, b.o, p) };
        }
      }
      return full[full.length - 1];
    };
  }
  function applyCard(c, st) {
    c.style.opacity = st.o.toFixed(4);
    c.style.setProperty("--idx", clamp((st.s - 0.32) / 0.12).toFixed(3));
    c.style.visibility = st.o <= 0.001 ? "hidden" : "visible";
    c.style.transform = `translate(${(st.x - 120).toFixed(2)}px, ${(st.y - 168).toFixed(2)}px) rotate(${st.r.toFixed(3)}deg) scale(${st.s.toFixed(4)}) perspective(1400px) rotateY(${st.f.toFixed(3)}deg)`;
  }

  /* ---------- hand-drawn marks ---------- */
  function rand(seed) { let s = seed >>> 0; return () => { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; }; }
  function handLoop(cx, cy, rx, ry, seed, tilt = -4) {
    const R = rand(seed), ph1 = R() * 6, ph2 = R() * 6, a0 = -2.5, turns = 1.13, n = 150;
    const ct = Math.cos(tilt * Math.PI / 180), st = Math.sin(tilt * Math.PI / 180);
    let d = "";
    for (let i = 0; i <= n; i++) {
      const u = i / n, a = a0 + u * turns * 2 * Math.PI;
      const grow = 1 + 0.07 * u;                       // pen drifts outward: the ends don't meet
      const k = 1 + 0.022 * Math.sin(2 * a + ph1) + 0.012 * Math.sin(5 * a + ph2);
      const px = rx * grow * k * Math.cos(a), py = ry * grow * k * Math.sin(a);
      d += (i ? " L" : "M") + (cx + px * ct - py * st).toFixed(1) + " " + (cy + px * st + py * ct).toFixed(1);
    }
    return d;
  }
  function drawable(svg, d, color, width) {
    const p = svgEl("path", { d, fill: "none", stroke: color, "stroke-width": width, "stroke-linecap": "round", "stroke-linejoin": "round" }, svg);
    const L = p.getTotalLength();
    p.setAttribute("stroke-dasharray", `${L} ${L + 10}`);
    return { p, L, set(prog, o = 1) { p.setAttribute("stroke-dashoffset", (L * (1 - clamp(prog))).toFixed(2)); p.style.opacity = prog <= 0 ? 0 : o; } };
  }

  /* ================= SCENE 1: title ================= */
  const L1 = el("div", "layer");
  const titleWords = [];
  function titleLine(words, top, parent) {
    const line = el("div", "tline display", parent);
    place(line, 140, top);
    words.forEach((w, i) => { const s = el("span", "", line, w + (i < words.length - 1 ? "&nbsp;" : "")); titleWords.push(s); });
    return line;
  }
  titleLine(["Teaching", "a"], 262, L1);
  titleLine(["computer"], 386, L1);
  titleLine(["to", BLUFF], 510, L1);
  const sub1 = place(el("div", "", L1, "Counterfactual regret minimization &nbsp;·&nbsp; CS 5100"), 146, 722,
    { font: '300 34px/1 "Geist"', color: MUTED, letterSpacing: "-0.005em" });
  const rule1 = place(el("div", "", L1), 146, 690, { width: "64px", height: "2px", background: RED, transformOrigin: "0 50%" });

  /* ================= cards ================= */
  const cJ = makeCard("J", "spade"), cQ = makeCard("Q", "heart"), cK = makeCard("K", "club");
  const MINI = 56 / 240;
  const ROW_TOP = [215, 340, 465, 655];               // scene 3 rows: J, Q, K bet; Q call
  const miniY = (i) => ROW_TOP[i] + 50;
  const miniX = 848;
  const OFF = { x: 2350, y: 1420, r: 38 };
  const tJ = track([
    { t: 0, ...OFF, f: 0, s: 1, o: 1 }, { t: 0.05 },
    { t: 1.15, x: 1215, y: 572, r: -11 }, { t: 4.6 },
    { t: 5.4, x: 790, y: 560, r: 0, ease: IO }, { t: 8.6 },
    { t: 9.5, x: miniX, y: miniY(0), s: MINI, ease: IO }, { t: 19.2 }, { t: 19.65, o: 0, ease: IO },
    { t: 36.55, ...OFF, s: 0.56, o: 0, ease: (p) => (p >= 1 ? 1 : 0) }, { t: 36.6, o: 1, ease: (p) => (p > 0 ? 1 : 0) },
    { t: 37.55, x: 838, y: 322, r: -10 }, 
  ]);
  const tQ = track([
    { t: 0, ...OFF, f: 0, s: 1, o: 1 }, { t: 0.17 },
    { t: 1.27, x: 1385, y: 540, r: 0 }, { t: 4.65 },
    { t: 5.5, x: 960, y: 1460, r: 0, ease: IO }, { t: 5.55, o: 0, ease: (p) => (p > 0 ? 1 : 0) },
    { t: 36.6, ...OFF, s: 0.56, o: 0, ease: (p) => (p >= 1 ? 1 : 0) }, { t: 36.72, o: 1, ease: (p) => (p > 0 ? 1 : 0) },
    { t: 37.67, x: 960, y: 302, r: 0 }, 
  ]);
  const tK = track([
    { t: 0, ...OFF, f: 0, s: 1, o: 1 }, { t: 0.29 },
    { t: 1.39, x: 1555, y: 572, r: 11 }, { t: 4.6 },
    { t: 5.4, x: 1130, y: 560, r: 0, ease: IO }, { t: 5.55 },
    { t: 6.2, f: 180, ease: IO }, { t: 8.6 },
    { t: 9.5, x: miniX, y: miniY(2), s: MINI, f: 360, ease: IO }, { t: 19.2 }, { t: 19.65, o: 0, ease: IO },
    { t: 36.6, ...OFF, s: 0.56, f: 0, o: 0, ease: (p) => (p >= 1 ? 1 : 0) }, { t: 36.84, o: 1, ease: (p) => (p > 0 ? 1 : 0) },
    { t: 37.79, x: 1082, y: 322, r: 10 }, 
  ]);
  // two extra small Q cards for the Q rows of scene 3
  const mQ1 = makeCard("Q", "heart"), mQ2 = makeCard("Q", "heart");
  stage.appendChild(cJ); stage.appendChild(cQ); stage.appendChild(cK);   // keep K on top

  /* ================= SCENE 2: hidden information ================= */
  const L2 = el("div", "layer");
  const h2 = place(el("div", "display", L2, "You can’t see their cards."), 0, 132,
    { width: "1920px", textAlign: "center", fontSize: "92px", lineHeight: "1" });
  const s2 = place(el("div", "", L2, "So the best strategy is random on purpose."), 0, 842,
    { width: "1920px", textAlign: "center", font: '300 38px/1 "Geist"', color: BODY });
  const you = place(el("div", "eyebrow", L2, "You"), 690, 760, { width: "200px", textAlign: "center" });
  const them = place(el("div", "eyebrow", L2, "Them"), 1030, 760, { width: "200px", textAlign: "center" });

  /* ================= SCENE 3: Kuhn learning ================= */
  const L3 = el("div", "layer");
  const k3eyebrow = place(el("div", "eyebrow", L3, "Kuhn poker &nbsp;·&nbsp; 3 cards &nbsp;·&nbsp; 1 round of betting"), 120, 170);
  const k3head = place(el("div", "display", L3, "It plays itself,<br>and learns from regret."), 120, 208,
    { fontSize: "66px", lineHeight: "1.06" });
  const k3body = place(el("div", "", L3, "After every hand it asks how much better each other move would have done, then leans toward the moves it regrets not making."),
    120, 384, { width: "590px", font: '300 27px/1.45 "Geist"', color: BODY });
  const k3ctrLab = place(el("div", "eyebrow", L3, "Self-play iterations"), 120, 600);
  const k3ctr = place(el("div", "display num", L3, "1"), 112, 632, { fontSize: "150px", lineHeight: "1" });
  const k3expl = place(el("div", "", L3, ""), 120, 812, { font: '300 26px/1 "Geist"', color: MUTED });
  const g1 = place(el("div", "eyebrow", L3, "Player 1 &nbsp;·&nbsp; acts first &nbsp;·&nbsp; how often it bets"), 820, 170);
  const g2 = place(el("div", "eyebrow", L3, "Player 2 &nbsp;·&nbsp; facing a bet"), 820, 610);

  const BX = 900, BW = 720;
  const rows = [
    { key: "J", label: "Bets with a J<em>the worst card</em>", red: true },
    { key: "Q", label: "Bets with a Q" },
    { key: "K", label: "Bets with a K<em>the best card</em>" },
    { key: "Qb", label: "Calls a bet with a Q" },
  ].map((r, i) => {
    const top = ROW_TOP[i], by = top + 52;
    const g = el("div", "layer", L3);
    r.g = g; r.by = by;
    r.lab = place(el("div", "rowlab", g, r.label), BX, top);
    place(el("div", "track", g), BX, by, { width: BW + "px" });
    if (r.key === "J") {
      r.band = place(el("div", "band", g), BX, by, { width: (BW / 3) + "px" });
    }
    r.fill = place(el("div", "fill", g), BX, by, { width: BW + "px", background: r.red ? RED : WHITE });
    r.val = place(el("div", "val num", g, "50%"), BX + BW + 26, by - 9);
    // equilibrium marker
    r.tick = place(el("div", "tick", g), BX, by - 9);
    r.tlab = place(el("div", "ticklab", g, ""), BX, by + 34);
    return r;
  });
  rows[0].tlab.innerHTML = "optimal: anywhere from 0 to ⅓";
  rows[1].tlab.innerHTML = "optimal: never";
  rows[2].tlab.innerHTML = "optimal: 3 × the J rate";
  rows[3].tlab.innerHTML = "optimal: ⅓";
  // the J marker is the right edge of the band; place static ticks
  place(rows[0].tick, BX + BW / 3 - 1, rows[0].by - 9);
  place(rows[1].tick, BX - 1, rows[1].by - 9);
  place(rows[3].tick, BX + BW / 3 - 1, rows[3].by - 9);
  rows.forEach((r) => place(r.tlab, BX, r.by - 44, { width: BW + "px", textAlign: "right" }));

  const k3cap = place(el("div", "", L3,
    `K bets <span style="color:${RED}">${D.kuhn.final.ratio.toFixed(2)}×</span> as often as J. <span style="color:${MUTED}">Theory says exactly 3.</span>`),
    820, 870, { font: '300 38px/1.2 "Geist"', color: WHITE, letterSpacing: "-0.01em" });
  const annot3 = svgEl("svg", { width: W, height: H, viewBox: `0 0 ${W} ${H}`, class: "layer" }, L3);
  const bluffPct = Math.round(D.kuhn.final.j * 100);
  const jx = BX + D.kuhn.final.j * BW;              // settled end of the J bar
  const jb = rows[0].by;
  const circ3 = drawable(annot3, handLoop(jx - 12, jb + 8, 140, 25, 7, -2), RED, 3);
  const A0 = [jx + 214, jb + 46], AC = [jx + 176, jb + 52], A1 = [jx + 140, jb + 32];
  const arr3 = drawable(annot3, `M ${A0[0]} ${A0[1]} Q ${AC[0]} ${AC[1]} ${A1[0]} ${A1[1]}`, RED, 2.6);
  const arrowHead = (tip, from, len = 14, ang = 0.5) => {
    const dx = tip[0] - from[0], dy = tip[1] - from[1], m = Math.hypot(dx, dy), ux = dx / m, uy = dy / m;
    const side = (a) => [tip[0] - len * (ux * Math.cos(a) - uy * Math.sin(a)), tip[1] - len * (uy * Math.cos(a) + ux * Math.sin(a))];
    const l = side(ang), r = side(-ang);
    return `M ${l[0].toFixed(1)} ${l[1].toFixed(1)} L ${tip[0]} ${tip[1]} L ${r[0].toFixed(1)} ${r[1].toFixed(1)}`;
  };
  const arr3h = drawable(annot3, arrowHead(A1, AC), RED, 2.6);
  const lab3 = place(el("div", "", L3, `the ${BLUFF}: ${bluffPct}%`), jx + 226, jb + 22,
    { font: '300 36px/1 "Geist"', color: RED, whiteSpace: "nowrap" });
  lab3.querySelector(".bluff").style.fontSize = "44px";

  // Kuhn trace interpolation in log-iteration space
  const KF = D.kuhn.frames, KLOG = KF.map((f) => Math.log10(f.it));
  function kuhnAt(lit) {
    if (lit <= KLOG[0]) return KF[0];
    if (lit >= KLOG[KLOG.length - 1]) return KF[KF.length - 1];
    let i = 1; while (KLOG[i] < lit) i++;
    const p = (lit - KLOG[i - 1]) / (KLOG[i] - KLOG[i - 1]), a = KF[i - 1], b = KF[i];
    const o = { it: Math.pow(10, lit) };
    for (const k of ["J", "Q", "K", "Qb", "expl"]) o[k] = k === "expl" ? Math.pow(10, lerp(Math.log10(a[k]), Math.log10(b[k]), p)) : lerp(a[k], b[k], p);
    return o;
  }

  /* ================= SCENE 4: the race ================= */
  const L4 = el("div", "layer");
  const r4eyebrow = place(el("div", "eyebrow", L4, "Leduc Hold’em &nbsp;·&nbsp; 6 cards &nbsp;·&nbsp; 2 betting rounds &nbsp;·&nbsp; 288 decision points"), 120, 88);
  const r4head = place(el("div", "display", L4, "The race to an unbeatable strategy"), 120, 122, { fontSize: "66px", lineHeight: "1" });
  const r4sub = place(el("div", "", L4, "Five regret minimizers and a Q-learning baseline, each given the same compute."), 122, 208,
    { font: '300 27px/1 "Geist"', color: BODY });
  const PX0 = 200, PX1 = 1440, PY0 = 316, PY1 = 906;
  const XD = [2, Math.log10(5e7)], YD = [-5.05, 0.55];
  const sx = (lx) => PX0 + (lx - XD[0]) / (XD[1] - XD[0]) * (PX1 - PX0);
  const sy = (ly) => PY0 + (YD[1] - ly) / (YD[1] - YD[0]) * (PY1 - PY0);
  const chart = svgEl("svg", { width: W, height: H, viewBox: `0 0 ${W} ${H}`, class: "layer" }, L4);
  const grid = svgEl("g", {}, chart);
  const gridLines = [];
  for (let e = 2; e <= 7; e++) gridLines.push(svgEl("line", { x1: sx(e), x2: sx(e), y1: PY0, y2: PY1, stroke: "#2a2a2a", "stroke-width": 1 }, grid));
  for (let e = -5; e <= 0; e++) gridLines.push(svgEl("line", { x1: PX0, x2: PX1, y1: sy(e), y2: sy(e), stroke: "#2a2a2a", "stroke-width": 1 }, grid));
  const axisX = svgEl("line", { x1: PX0, x2: PX1, y1: PY1, y2: PY1, stroke: "#6b6b6b", "stroke-width": 1.5 }, chart);
  const axisY = svgEl("line", { x1: PX0, x2: PX0, y1: PY0, y2: PY1, stroke: "#6b6b6b", "stroke-width": 1.5 }, chart);
  const randY = sy(Math.log10(D.leduc.random_play));
  const randLine = svgEl("line", { x1: PX0, x2: PX1, y1: randY, y2: randY, stroke: "#6b6b6b", "stroke-width": 1.5, "stroke-dasharray": "2 6", "stroke-linecap": "round" }, chart);
  const tickLabs = [];
  for (let e = 2; e <= 7; e++) tickLabs.push(place(el("div", "axlab num", L4, `10<sup>${e}</sup>`), sx(e) - 40, PY1 + 16, { width: "80px", textAlign: "center" }));
  for (let e = -5; e <= 0; e++) tickLabs.push(place(el("div", "axlab num", L4, e === 0 ? "1" : `10<sup>−${-e}</sup>`), PX0 - 96, sy(e) - 10, { width: "80px", textAlign: "right" }));
  const yLab = place(el("div", "axlab", L4, "Exploitability &nbsp;<span style='color:#6b6b6b'>chips per hand a perfect opponent wins &nbsp;·&nbsp; lower is better</span>"), PX0, PY0 - 44, { color: WHITE });
  const xLab = place(el("div", "axlab", L4, "Compute &nbsp;<span style='color:#6b6b6b'>game-tree nodes visited</span>"), PX0, PY1 + 56, { width: (PX1 - PX0) + "px", textAlign: "center", color: WHITE });
  const randLab = place(el("div", "axlab", L4, "random play: 2.37"), PX1 - 190, randY - 30, { width: "190px", textAlign: "right", color: DIM });

  const SERIES = [
    { id: "qlearning", name: "Q-learning", color: DIM, w: 3, dash: "0.5 7" },
    { id: "mccfr_os", name: "MCCFR outcome", color: MUTED, w: 2.5, dash: "11 7" },
    { id: "mccfr_es", name: "MCCFR external", color: WHITE, w: 2.5, dash: "11 7" },
    { id: "cfr", name: "CFR", color: MUTED, w: 2.5, dash: null },
    { id: "dcfr", name: "Discounted CFR", color: WHITE, w: 2.5, dash: null },
    { id: "cfr_plus", name: "CFR+", color: RED, w: 4.5, dash: null },
  ];
  const linesG = svgEl("g", {}, chart);
  SERIES.forEach((s) => {
    s.pts = D.leduc.curves[s.id];
    s.final = D.leduc.finals[s.id];
    const a = { fill: "none", stroke: s.color, "stroke-width": s.w, "stroke-linejoin": "round", "stroke-linecap": s.dash && s.dash.startsWith("0.5") ? "round" : "butt" };
    if (s.dash) a["stroke-dasharray"] = s.dash;
    s.path = svgEl("path", a, linesG);
    s.dot = svgEl("circle", { r: s.id === "cfr_plus" ? 7 : 5.5, fill: s.color }, linesG);
    const sample = `<svg width="34" height="10" viewBox="0 0 34 10"><line x1="1" y1="5" x2="33" y2="5" stroke="${s.color}" stroke-width="${Math.min(s.w, 4)}" ${s.dash ? `stroke-dasharray="${s.id === "qlearning" ? "0.5 6" : "8 5"}"` : ""} stroke-linecap="${s.id === "qlearning" ? "round" : "butt"}"/></svg>`;
    s.lab = place(el("div", "slab", L4, `${sample}<span style="color:${s.id === "qlearning" ? MUTED : s.color}">${s.name}</span><span class="v">${fmtSci(s.final)}</span>`), 1492, 0);
  });
  const plusTag = place(el("div", "", L4, "CFR+"), 0, 0, { font: '500 22px/1 "Geist"', color: RED, width: "80px", textAlign: "left" });
  // direct labels: end-of-line y, nudged apart
  (function layoutLabels() {
    const items = SERIES.map((s) => ({ s, y: sy(Math.log10(s.final)) })).sort((a, b) => a.y - b.y);
    const gap = 36;
    for (let i = 1; i < items.length; i++) items[i].y = Math.max(items[i].y, items[i - 1].y + gap);
    for (let i = items.length - 2; i >= 0; i--) items[i].y = Math.min(items[i].y, items[i + 1].y - gap);
    items.forEach((it) => { it.s.labY = it.y; place(it.s.lab, 1492, it.y - 12); });
  })();
  function seriesPath(s, xcur) {
    const P = s.pts; if (xcur <= P[0][0]) return null;
    let d = "", last = null;
    for (let i = 0; i < P.length; i++) {
      const [x, y] = P[i];
      if (x <= xcur) { d += (i ? " L" : "M") + sx(x).toFixed(1) + " " + sy(y).toFixed(1); last = [x, y]; }
      else { const [x0, y0] = P[i - 1]; const p = (xcur - x0) / (x - x0); last = [xcur, lerp(y0, y, p)]; d += " L" + sx(last[0]).toFixed(1) + " " + sy(last[1]).toFixed(1); break; }
    }
    return { d, head: last };
  }
  // the 115x bracket between the CFR and the fast-solver endpoints
  const ratio = D.numbers.ratio_cfr_vs_fast;
  const cfrS = SERIES.find((s) => s.id === "cfr"), plusS = SERIES.find((s) => s.id === "cfr_plus");
  const yA = sy(Math.log10(cfrS.final)) + 4, yB = sy(Math.log10(plusS.final)) - 4, bx = 1464;
  const annot4 = svgEl("svg", { width: W, height: H, viewBox: `0 0 ${W} ${H}`, class: "layer" }, L4);
  const brk = drawable(annot4,
    `M ${bx - 14} ${yA} C ${bx - 4} ${yA + 2} ${bx + 1} ${yA + 6} ${bx + 1} ${yA + 16} L ${bx + 2.5} ${(yA + yB) / 2 - 10} C ${bx + 3} ${(yA + yB) / 2 - 2} ${bx + 7} ${(yA + yB) / 2} ${bx + 13} ${(yA + yB) / 2 + 1} ` +
    `M ${bx + 13} ${(yA + yB) / 2 + 1} C ${bx + 6} ${(yA + yB) / 2 + 2} ${bx + 3} ${(yA + yB) / 2 + 5} ${bx + 2} ${(yA + yB) / 2 + 12} L ${bx} ${yB - 16} C ${bx} ${yB - 6} ${bx - 5} ${yB - 1} ${bx - 15} ${yB}`,
    RED, 3);
  const big4 = place(el("div", "", L4,
    `<div style="font:300 76px/1 Geist;letter-spacing:-0.03em;color:${RED}" class="num">${Math.round(ratio)}×</div>` +
    `<div style="font:400 22px/1.3 Geist;color:${RED};margin-top:10px">lower than vanilla CFR,<br><span style="color:${MUTED}">same compute</span></div>`),
    1492, (yA + yB) / 2 - 58);

  /* ================= SCENE 5: three numbers ================= */
  const L5 = el("div", "layer");
  const NUMS = [
    { a: 30.7, b: 32.45, html: (p) => `${fmtInt(Math.pow(10, Math.log10(ratio) * p))}<span style="color:${RED}">×</span>`,
      cap: "lower exploitability than vanilla CFR", small: "CFR+ on Leduc Hold’em, the same 5×10<sup>7</sup> nodes of compute" },
    { a: 32.6, b: 34.35, html: (p) => `${fmtInt(D.numbers.bluff_pct * p)}<span style="color:${RED}">%</span>`,
      cap: `how often it chooses to ${BLUFF} with the worst card`, small: "Kuhn poker. Nobody told it to; the math did." },
    { a: 34.5, b: 36.25, html: (p) => {
        const v = Math.pow(10, lerp(Math.log10(D.leduc.random_play), Math.log10(D.numbers.cfr_plus_expl), p));
        return p >= 1 ? fmtSmall(D.numbers.cfr_plus_expl).slice(0, 7) : v.toFixed(5);
      },
      cap: "chips per hand: the most any opponent can win against CFR+", small: "down from 2.37 for random play" },
  ].map((n) => {
    n.g = el("div", "layer", L5);
    n.num = place(el("div", "display num", n.g, ""), 0, 268, { width: "1920px", textAlign: "center", fontSize: "300px", lineHeight: "1", letterSpacing: "-0.04em" });
    n.capEl = place(el("div", "", n.g, n.cap), 0, 640, { width: "1920px", textAlign: "center", font: '300 42px/1.2 "Geist"', color: WHITE, letterSpacing: "-0.01em" });
    n.smallEl = place(el("div", "", n.g, n.small), 0, 712, { width: "1920px", textAlign: "center", font: '400 24px/1.3 "Geist"', color: MUTED });
    const bl = n.capEl.querySelector(".bluff"); if (bl) bl.style.fontSize = "50px";
    return n;
  });

  /* ================= SCENE 6: end card ================= */
  const L6 = el("div", "layer");
  const e6title = place(el("div", "display", L6, `Teaching a computer to ${BLUFF}`), 0, 520, { width: "1920px", textAlign: "center", fontSize: "100px", lineHeight: "1" });
  e6title.querySelector(".bluff").style.fontSize = "112px";
  const e6by = place(el("div", "", L6, "Aarav Jain &nbsp;·&nbsp; CS 5100 Foundations of AI &nbsp;·&nbsp; Northeastern University"), 0, 668,
    { width: "1920px", textAlign: "center", font: '400 30px/1 "Geist"', color: BODY });
  const e6rule = place(el("div", "", L6), 928, 728, { width: "64px", height: "2px", background: RED, transformOrigin: "50% 50%" });
  const e6what = place(el("div", "", L6, "5 CFR variants built from scratch &nbsp;·&nbsp; verified against DeepMind’s OpenSpiel"), 0, 760,
    { width: "1920px", textAlign: "center", font: '300 26px/1 "Geist"', color: MUTED });

  /* ================= footer ================= */
  const footer = el("div", "", stage);
  footer.id = "footer";
  footer.innerHTML = `<span>Teaching a computer to ${BLUFF} &nbsp;·&nbsp; Aarav Jain</span><span>CS 5100 &nbsp;·&nbsp; Northeastern University &nbsp;·&nbsp; Fall 2026</span>`;

  // z-order: cards above scene text layers (but annotation layers are inside scenes)
  const cardLayer = el("div", "layer", stage);
  [mQ1, mQ2, cJ, cQ, cK].forEach((c) => cardLayer.appendChild(c));   // fan order: K on top

  /* ================= render ================= */
  function render(tIn) {
    const t = ((tIn % DUR) + DUR) % DUR;

    // ---- scene 1
    titleWords.forEach((w, i) => {
      const a = 0.55 + i * 0.09;
      const L = life(t, a, 4.3 + i * 0.04, 0.9, 0.45, 46);
      show(w, L.o, 0, L.dy);
    });
    { const L = life(t, 1.35, 4.35, 0.9, 0.45, 20); show(sub1, L.o, 0, L.dy); }
    { const p = seg(t, 1.2, 2.0), q = seg(t, 4.3, 4.7, IO); rule1.style.opacity = (1 - q).toFixed(3); rule1.style.transform = `scaleX(${p.toFixed(4)})`; }

    // ---- cards
    applyCard(cJ, tJ(t)); applyCard(cQ, tQ(t)); applyCard(cK, tK(t));
    cardLayer.style.opacity = (1 - seg(t, 39.2, 39.92, IO)).toFixed(4);
    [mQ1, mQ2].forEach((c, k) => {
      const i = k === 0 ? 1 : 3;
      const o = seg(t, 9.15 + k * 0.1, 9.85) * (1 - seg(t, 19.2, 19.65, IO));
      applyCard(c, { x: miniX, y: miniY(i) + (1 - seg(t, 9.15 + k * 0.1, 9.85)) * 16, r: 0, f: 0, s: MINI, o });
    });

    // ---- scene 2
    { const L = life(t, 6.15, 8.45, 0.9, 0.4, 30); show(h2, L.o, 0, L.dy); }
    { const L = life(t, 6.9, 8.5, 0.9, 0.4, 20); show(s2, L.o, 0, L.dy); }
    { const L = life(t, 5.9, 8.45, 0.7, 0.3, 12); show(you, L.o, 0, L.dy); }
    { const L = life(t, 6.25, 8.45, 0.7, 0.3, 12); show(them, L.o, 0, L.dy); }

    // ---- scene 3
    const out3 = 19.2;
    [[k3eyebrow, 9.0], [k3head, 9.08], [k3body, 9.2], [k3ctrLab, 9.4], [k3ctr, 9.45], [k3expl, 9.55], [g1, 9.1], [g2, 9.3]].forEach(([n, a]) => {
      const L = life(t, a, out3, 0.85, 0.45, 24); show(n, L.o, 0, L.dy);
    });
    rows.forEach((r, i) => { const L = life(t, 9.15 + i * 0.09, out3, 0.85, 0.45, 20); show(r.g, L.o, 0, L.dy); });
    // iteration clock: log-time from 1 to 20,000 between 9.9 s and 16.1 s
    const itMax = Math.log10(D.kuhn.final.iters);
    const pc = clamp((t - 9.9) / (16.1 - 9.9));
    const pcE = pc < 0.85 ? pc : 0.85 + (1 - Math.pow(1 - (pc - 0.85) / 0.15, 2)) * 0.15;  // soft landing
    const K = kuhnAt(pcE * itMax);
    k3ctr.textContent = fmtInt(pc >= 1 ? D.kuhn.final.iters : K.it);
    k3expl.innerHTML = `Exploitability &nbsp;<span class="num" style="color:${WHITE}">${fmtSmall(K.expl)}</span> chips / hand`;
    rows.forEach((r) => {
      const v = K[r.key];
      r.fill.style.transform = `scaleX(${v.toFixed(5)})`;
      r.val.textContent = Math.round(v * 100) + "%";
    });
    // the K target follows 3 x the current J rate
    const kT = clamp(3 * K.J);
    rows[2].tick.style.left = (BX + kT * BW - 1).toFixed(1) + "px";
    // the bluff locks in
    const lock = seg(t, 16.25, 16.9), lockOut = seg(t, 18.6, 19.2, IO);
    const glow = 0.5 * Math.exp(-Math.max(0, t - 16.6) * 1.3) * lock + 0.18 * lock;
    rows[0].fill.style.boxShadow = glow > 0.01 ? `0 0 ${(16 + 10 * glow).toFixed(1)}px rgba(239,90,96,${glow.toFixed(3)})` : "none";
    const a3o = 1 - seg(t, out3, out3 + 0.45, IO);
    circ3.set(seg(t, 16.3, 17.15, IO), a3o);
    arr3.set(seg(t, 17.0, 17.4, IO), a3o);
    arr3h.set(seg(t, 17.35, 17.55, IO), a3o);
    { const L = life(t, 17.05, out3, 0.7, 0.45, 12); show(lab3, L.o, 0, L.dy); }
    { const L = life(t, 17.55, out3, 0.8, 0.45, 18); show(k3cap, L.o, 0, L.dy); }
    void lockOut;

    // ---- scene 4
    const out4 = 30.25;
    [[r4eyebrow, 19.7], [r4head, 19.78], [r4sub, 19.9]].forEach(([n, a]) => { const L = life(t, a, out4, 0.85, 0.45, 24); show(n, L.o, 0, L.dy); });
    const o4 = 1 - seg(t, out4, out4 + 0.45, IO);
    const ax = seg(t, 20.1, 20.9, IO);
    axisX.setAttribute("x2", lerp(PX0, PX1, ax)); axisY.setAttribute("y1", lerp(PY1, PY0, ax));
    axisX.style.opacity = axisY.style.opacity = ax > 0 ? o4 : 0;
    const gO = seg(t, 20.4, 21.0) * o4;
    grid.style.opacity = gO;
    tickLabs.forEach((n, i) => { const L = life(t, 20.45 + i * 0.025, out4, 0.6, 0.45, 8); show(n, L.o, 0, L.dy); });
    [yLab, xLab].forEach((n, i) => { const L = life(t, 20.6 + i * 0.1, out4, 0.7, 0.45, 10); show(n, L.o, 0, L.dy); });
    randLine.style.opacity = gO;
    { const L = life(t, 20.9, out4, 0.6, 0.45, 6); show(randLab, L.o, 0, L.dy); }
    const pr = seg(t, 21.0, 27.0, IO);
    const xcur = lerp(XD[0], XD[1] + 1e-6, pr);
    SERIES.forEach((s, i) => {
      const r = seriesPath(s, xcur);
      if (!r || t < 21.0) { s.path.setAttribute("d", ""); s.dot.style.opacity = 0; }
      else {
        s.path.setAttribute("d", r.d);
        s.path.style.opacity = o4;
        s.dot.setAttribute("cx", sx(r.head[0]).toFixed(1)); s.dot.setAttribute("cy", sy(r.head[1]).toFixed(1));
        s.dot.style.opacity = o4;
      }
      const L = life(t, 27.0 + (5 - i) * 0.09, out4, 0.7, 0.45, 0);
      show(s.lab, L.o, (1 - seg(t, 27.0 + (5 - i) * 0.09, 27.7 + (5 - i) * 0.09)) * -14, 0);
    });
    {
      const r = seriesPath(plusS, xcur);
      const o = t < 21.0 || !r ? 0 : seg(t, 21.0, 21.2) * (1 - seg(t, 26.7, 27.1, IO)) * o4;
      if (r) place(plusTag, sx(r.head[0]) + 14, sy(r.head[1]) - 36);
      plusTag.style.opacity = o.toFixed(3);
    }
    brk.set(seg(t, 27.9, 28.6, IO), o4);
    { const L = life(t, 28.35, out4, 0.8, 0.45, 16); show(big4, L.o, 0, L.dy); }

    // ---- scene 5
    NUMS.forEach((n) => {
      const pin = seg(t, n.a, n.a + 0.9), pout = seg(t, n.b, n.b + 0.42, IO);
      const o = pin * (1 - pout);
      const count = seg(t, n.a + 0.05, n.a + 1.05, bezier(0.3, 0, 0.2, 1));
      n.num.innerHTML = n.html(count);
      show(n.num, o, 0, (1 - pin) * 60 - pout * 40);
      const pc2 = seg(t, n.a + 0.3, n.a + 1.1);
      show(n.capEl, pc2 * (1 - pout), 0, (1 - pc2) * 22 - pout * 30);
      const ps2 = seg(t, n.a + 0.45, n.a + 1.25);
      show(n.smallEl, ps2 * (1 - pout), 0, (1 - ps2) * 18 - pout * 26);
    });

    // ---- scene 6
    const fade6 = 1 - seg(t, 39.2, 39.92, IO);
    { const p = seg(t, 37.0, 37.9); show(e6title, p * fade6, 0, (1 - p) * 36); }
    { const p = seg(t, 37.3, 38.1); show(e6by, p * fade6, 0, (1 - p) * 22); }
    { const p = seg(t, 37.45, 38.2); e6rule.style.opacity = (p * fade6).toFixed(3); e6rule.style.transform = `scaleX(${p.toFixed(4)})`; }
    { const p = seg(t, 37.6, 38.4); show(e6what, p * fade6, 0, (1 - p) * 18); }

    // ---- footer (hidden on the title and end cards)
    { const L = life(t, 5.0, 36.1, 0.9, 0.5, 0); show(footer, L.o * 1); }
  }

  window.DURATION = DUR;
  window.render = render;
  window.READY = document.fonts.ready.then(() => { render(0); return true; });
})();
