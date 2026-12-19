// Moving diagrams for explorer.py (st.components.v2). Frames and every number drawn come from the Python side.
const C = { bg: "#161c22", line: "rgba(214,222,230,0.12)", text: "#e8e4da", muted: "#8b949a", teal: "#56c7b8", yellow: "#f2c94c" };
const MONO = '"JetBrains Mono", monospace', BODY = "Manrope, sans-serif", HEAD = '"Barlow Semi Condensed", sans-serif';
const NARROW = 560;
const clamp = (u, a = 0, b = 1) => Math.max(a, Math.min(b, u));

function txt(ctx, s, x, y, { font = `12px ${BODY}`, color = C.text, align = "left", base = "middle" } = {}) {
  ctx.font = font; ctx.fillStyle = color; ctx.textAlign = align; ctx.textBaseline = base; ctx.fillText(s, x, y);
}

const SCENES = {
  // plays a strip of frames (an atlas image); optional readout per frame and a curve with a moving dot
  frames(d) {
    const img = new Image(); img.src = d.atlas;
    const per = d.seconds / d.count, hasCurve = Array.isArray(d.curve);
    return {
      duration: d.seconds,
      extra: (w) => (w < NARROW && hasCurve ? 170 : 0),
      draw(ctx, w, h, t) {
        const k = Math.min(d.count - 1, Math.floor(t / per)), nar = w < NARROW;
        const pw = hasCurve && !nar ? w * 0.5 : w, ih = h - 30, scale = Math.min(pw / d.fw, ih / d.fh);
        const dw = d.fw * scale, dh = d.fh * scale, dx = hasCurve && !nar ? 0 : (w - dw) / 2;
        if (img.complete && img.naturalWidth) {
          ctx.imageSmoothingEnabled = false;
          ctx.drawImage(img, (k % d.cols) * d.fw, Math.floor(k / d.cols) * d.fh, d.fw, d.fh, dx, 0, dw, dh);
        }
        if (d.labels) txt(ctx, d.labels[k], hasCurve && !nar ? 0 : w / 2, dh + 16,
          { font: `12px ${MONO}`, color: C.muted, align: hasCurve && !nar ? "left" : "center" });
        if (!hasCurve) return;
        // the curve beside (or under) the picture, never on it
        const cx = nar ? 0 : pw + 30, cy = nar ? dh + 40 : 34, cw = w - cx, chh = nar ? 120 : h - cy - 34;
        const n = d.curve.length, X = (i) => cx + (i / (n - 1)) * cw, Y = (v) => cy + chh - clamp(v) * chh;
        txt(ctx, d.readout[k], cx, cy - 20, { font: `600 18px ${HEAD}`, color: C.text });
        ctx.strokeStyle = C.line; ctx.strokeRect(cx + 0.5, cy + 0.5, cw - 1, chh - 1);
        txt(ctx, "1", cx + cw - 4, cy + 9, { font: `11px ${MONO}`, color: C.muted, align: "right" });
        txt(ctx, "0", cx + cw - 4, cy + chh - 9, { font: `11px ${MONO}`, color: C.muted, align: "right" });
        ctx.beginPath(); d.curve.forEach((v, i) => (i ? ctx.lineTo(X(i), Y(v)) : ctx.moveTo(X(i), Y(v))));
        ctx.strokeStyle = C.teal; ctx.lineWidth = 1.8; ctx.stroke();
        ctx.fillStyle = C.yellow; ctx.fillRect(X(k), cy, 1, chh);
        ctx.beginPath(); ctx.arc(X(k), Y(d.curve[k]), 4.5, 0, 7); ctx.fill();
        txt(ctx, d.xfrom, cx, cy + chh + 12, { font: `11px ${MONO}`, color: C.muted });
        txt(ctx, d.xlabel, cx + cw / 2, cy + chh + 12, { font: `11px ${BODY}`, color: C.muted, align: "center" });
        txt(ctx, d.xto, cx + cw, cy + chh + 12, { font: `11px ${MONO}`, color: C.muted, align: "right" });
      },
    };
  },
};

export default function (component) {
  const { data, parentElement } = component;
  let root = parentElement.querySelector(".live");
  if (root && root._stop) root._stop();
  if (!root) { root = document.createElement("div"); root.className = "live"; parentElement.appendChild(root); }
  root.innerHTML = '<div class="bar"><button class="play" type="button"></button><button class="again" type="button">Replay</button><span class="cap"></span></div><canvas role="img"></canvas>';
  const canvas = root.querySelector("canvas"), btn = root.querySelector(".play"), again = root.querySelector(".again");
  root.querySelector(".cap").textContent = data.caption || "";
  canvas.setAttribute("aria-label", data.alt || data.caption || "moving diagram");
  const H = data.height || 260, scene = SCENES[data.scene](data), hold = 2, ctx = canvas.getContext("2d");
  const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
  let t = reduce ? scene.duration : 0, last = null, raf = 0, w = 0, ch = H, playing = false;
  const draw = () => {
    ctx.clearRect(0, 0, w, ch); ctx.fillStyle = C.bg; ctx.fillRect(0, 0, w, ch);
    scene.draw(ctx, w, H, Math.min(t, scene.duration - 1e-6));
  };
  const size = () => {
    const dpr = window.devicePixelRatio || 1; w = Math.max(200, root.clientWidth - 16);
    ch = H + (scene.extra ? scene.extra(w) : 0);
    canvas.width = w * dpr; canvas.height = ch * dpr; canvas.style.width = `${w}px`; canvas.style.height = `${ch}px`;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0); draw();
  };
  const tick = (now) => {
    if (last !== null) { t += (now - last) / 1000; if (t > scene.duration + hold) t = 0; }
    last = now; draw(); raf = requestAnimationFrame(tick);
  };
  const setPlay = (p) => {
    playing = p; btn.textContent = p ? "Pause" : "Play"; btn.setAttribute("aria-pressed", String(p));
    cancelAnimationFrame(raf); last = null; if (p) raf = requestAnimationFrame(tick);
  };
  btn.onclick = () => setPlay(!playing);
  again.onclick = () => { t = 0; setPlay(true); };
  const ro = new ResizeObserver(size); ro.observe(root);
  size(); setPlay(!reduce);
  root._stop = () => { cancelAnimationFrame(raf); ro.disconnect(); };
  return root._stop;
}
