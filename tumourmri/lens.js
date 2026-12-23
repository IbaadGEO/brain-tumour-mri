// X-ray hover: a round scope over one picture shows the same spot in a second picture.
export default function (component) {
  const { data, parentElement } = component;
  let root = parentElement.querySelector(".lens");
  if (!root) {
    root = document.createElement("div"); root.className = "lens";
    root.innerHTML = '<div class="view" tabindex="0" role="group"><img class="base" draggable="false"><img class="inside" draggable="false"><i></i></div><p class="key"><span class="out"></span><span class="in"></span></p>';
    parentElement.appendChild(root);
  }
  const view = root.querySelector(".view"), inside = root.querySelector(".inside"), ring = root.querySelector("i");
  const base = root.querySelector(".base");
  base.src = data.base; base.alt = data.base_alt; inside.src = data.inside; inside.alt = data.inside_alt;
  root.querySelector(".out").textContent = `Around it: ${data.base_label}`;
  root.querySelector(".in").textContent = `In the circle: ${data.inside_label}`;
  view.setAttribute("aria-label", `${data.inside_label} shown in a circle over ${data.base_label}. Move it with the pointer or the arrow keys.`);
  // a new slice or patient keeps the scope where the reader left it
  const pos = root._pos || (root._pos = { x: data.x, y: data.y });
  const R = 0.19; // scope radius as a share of the picture's width
  const draw = () => {
    const w = view.clientWidth, h = view.clientHeight, r = w * R, x = pos.x * w, y = pos.y * h;
    inside.style.clipPath = `circle(${r}px at ${x}px ${y}px)`;
    ring.style.cssText = `width:${2 * r}px;height:${2 * r}px;transform:translate(${x - r}px,${y - r}px)`;
  };
  const move = (x, y) => { pos.x = Math.max(0, Math.min(1, x)); pos.y = Math.max(0, Math.min(1, y)); draw(); };
  const point = (e) => { const b = view.getBoundingClientRect(); move((e.clientX - b.left) / b.width, (e.clientY - b.top) / b.height); };
  view.onpointermove = point; view.onpointerdown = point;
  view.onkeydown = (e) => {
    const d = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
    if (d) { e.preventDefault(); move(pos.x + d[0] * 0.03, pos.y + d[1] * 0.03); }
  };
  if (root._ro) root._ro.disconnect();
  root._ro = new ResizeObserver(draw); root._ro.observe(view);
  draw();
  return () => root._ro.disconnect();
}
