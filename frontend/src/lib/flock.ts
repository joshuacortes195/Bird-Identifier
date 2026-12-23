import { runEntrance } from "./entrance";

// how long the morning lasts, in ms
const MS = 2300;
// points along a bird's outline, the flying shape and the logo use the same number so one can turn into the other
const POINTS = 56;

type Pt = [number, number];
type Rgb = [number, number, number];

const clamp = (v: number, lo = 0, hi = 1) => Math.min(hi, Math.max(lo, v));
const smooth = (x: number) => x * x * (3 - 2 * x);
const mix = (a: number, b: number, k: number) => a + (b - a) * k;
const blend = (a: Rgb, b: Rgb, k: number): Rgb => [mix(a[0], b[0], k), mix(a[1], b[1], k), mix(a[2], b[2], k)];
const css = (c: Rgb, a = 1) => `rgba(${c.map(Math.round).join(",")},${a.toFixed(3)})`;

// the morning, one for each theme. birds are dark against a light sky and catch the light in a dark one
type Sky = Record<"top" | "mid" | "low" | "sun" | "hill" | "bird", Rgb>;
const SKIES: Record<"light" | "dark", Sky> = {
  light: {
    top: [214, 227, 230],
    mid: [238, 234, 222],
    low: [252, 231, 204],
    sun: [255, 240, 214],
    hill: [150, 172, 164],
    bird: [36, 56, 49],
  },
  dark: {
    top: [13, 21, 25],
    mid: [29, 45, 47],
    low: [92, 78, 60],
    sun: [196, 150, 96],
    hill: [15, 24, 23],
    bird: [196, 208, 198],
  },
};

// a bird's body from the side, facing right: under the tail, belly, breast, beak, crown, back, tail tip.
// one unit is about the length of the bird
const BODY: Pt[] = [
  [-1, -0.06],
  [-0.62, -0.05],
  [-0.3, -0.115],
  [0, -0.155],
  [0.24, -0.13],
  [0.4, -0.045],
  [0.47, 0],
  [0.62, 0.035],
  [0.5, 0.075],
  [0.42, 0.125],
  [0.3, 0.14],
  [0.16, 0.115],
  [-0.1, 0.12],
  [-0.4, 0.075],
  [-0.66, 0.015],
  [-1.06, 0.02],
];

// spreads points evenly around a closed shape
function resample(shape: Pt[], count: number): Pt[] {
  const next = (i: number) => shape[(i + 1) % shape.length];
  const lengths = shape.map((p, i) => Math.hypot(next(i)[0] - p[0], next(i)[1] - p[1]));
  const total = lengths.reduce((a, b) => a + b, 0);
  const out: Pt[] = [];
  let i = 0;
  let walked = 0;
  for (let k = 0; k < count; k++) {
    const want = (k / count) * total;
    while (walked + lengths[i] < want && i < shape.length - 1) walked += lengths[i++];
    const f = lengths[i] ? (want - walked) / lengths[i] : 0;
    out.push([mix(shape[i][0], next(i)[0], f), mix(shape[i][1], next(i)[1], f)]);
  }
  return out;
}

// a smooth line through a few points, so the body isn't all corners
function round(shape: Pt[]): Pt[] {
  const n = shape.length;
  const at = (a: number, b: number, c: number, d: number, f: number) =>
    0.5 * (2 * b + (c - a) * f + (2 * a - 5 * b + 4 * c - d) * f * f + (3 * b - a - 3 * c + d) * f * f * f);
  return shape.flatMap((p1, i) => {
    const p0 = shape[(i + n - 1) % n];
    const p2 = shape[(i + 1) % n];
    const p3 = shape[(i + 2) % n];
    return [0, 0.25, 0.5, 0.75].map((f): Pt => [
      at(p0[0], p1[0], p2[0], p3[0], f),
      at(p0[1], p1[1], p2[1], p3[1], f),
    ]);
  });
}

// how a bird is holding itself this instant
interface Pose {
  x: number;
  y: number;
  // pixels for one bird length
  size: number;
  // which way it's heading: 0 is right, half a turn is left, a quarter turn is straight away from us
  heading: number;
  // nose up or down, and how far it leans into a turn
  pitch: number;
  bank: number;
  // where it is in the wing beat, and how hard it's beating (0 is a glide)
  beat: number;
  power: number;
  // 1 is wings open, 0 is folded away
  open: number;
  // 0 is a flying bird, 1 is the bird in the logo
  perch: number;
  // close birds get every feather at the wing tip, far ones are too small for it to show
  feathers: boolean;
}

// one wing, worked out in 3d from the shoulder. a wing has two parts: the arm beats up and down,
// and the hand follows late, bending up on the way down and folding in on the way back up
function wing({ beat, power, open }: Pose, side: 1 | -1) {
  const down = Math.sin(beat);
  const fold = Math.max(0, -down) * power;
  const arm = mix(0.14, 0.12 + 0.78 * Math.cos(beat), power);
  const hand = arm + (down > 0 ? 0.42 * down : 1.05 * down) * power + 0.06;
  const armLen = 0.5 * open;
  const handLen = (0.78 - 0.2 * fold) * open;
  const sweep = 0.1 + 0.32 * fold;

  // points as [forward, up, out]
  const wrist = [0.27 - sweep * 0.25, 0.05 + Math.sin(arm) * armLen, Math.cos(arm) * armLen];
  const tip = [
    wrist[0] - 0.2 - sweep,
    wrist[1] + Math.sin(hand) * handLen,
    wrist[2] + Math.cos(hand) * handLen,
  ];
  const between = (f: number, back: number) => [
    mix(wrist[0], tip[0], f) - back,
    mix(wrist[1], tip[1], f),
    mix(wrist[2], tip[2], f),
  ];
  return [
    [0.2, 0.05, 0.03], // shoulder, front
    [0.3, 0.05 + Math.sin(arm) * armLen * 0.5, Math.cos(arm) * armLen * 0.55],
    wrist,
    between(0.55, -0.02),
    tip,
    // the long feathers, then the shorter ones along the back edge
    between(0.8, 0.13),
    between(0.5, 0.23),
    between(0.2, 0.29),
    [wrist[0] - 0.33, wrist[1], wrist[2]],
    [-0.14, 0.05 + Math.sin(arm) * armLen * 0.45, Math.cos(arm) * armLen * 0.45],
    [-0.2, 0.04, 0.03], // shoulder, back
  ].map(([f, u, o]) => [f, u, o * side]);
}

// the same wing up close: a broad arm with a clear wrist, and the long feathers fanned out past it.
// they spread to push on the way down, then close up and swing back on the way up
function closeWing({ beat, power, open }: Pose, side: 1 | -1) {
  const down = Math.sin(beat);
  const fold = Math.max(0, -down) * power;
  const arm = mix(0.1, 0.1 + 0.6 * Math.cos(beat), power);
  const hand = arm + (down > 0 ? 0.3 * down : 0.75 * down) * power + 0.04;
  const armLen = (0.52 - 0.1 * fold) * open;
  const at = (f: number, along: number, angle: number, from = [0, 0.05, 0.03]) => [
    from[0] + f,
    from[1] + Math.sin(angle) * along,
    from[2] + Math.cos(angle) * along,
  ];
  // the wrist sticks out in front, that's the bend that makes it a bird's wing
  const wrist = at(0.3 + 0.05 * fold, armLen, arm);
  const elbow = at(0.17, armLen * 0.5, arm);
  const place = (points: number[][]) => points.map(([f, u, o]) => [f, u, o * side]);

  // from the shoulder out to the wrist and back along the shorter feathers
  const inner = place([
    at(0.24, 0, arm),
    elbow,
    wrist,
    at(-0.02, 0.17 * open, hand, wrist),
    at(-0.24, 0.13 * open, hand, wrist),
    at(-0.4, 0, hand, wrist),
    at(-0.28, armLen * 0.45, arm),
    at(-0.24, 0, arm),
  ]);
  // seven long feathers, the first points out along the wing and the last points back
  const fan = Array.from({ length: 7 }, (_, i) => {
    const k = i / 6;
    const angle = mix(0.16, 1.4, k) + fold * 0.6 * (1 - k * 0.7);
    const long = mix(0.68, 0.38, Math.pow(k, 0.7)) * (i === 0 ? 0.92 : 1) * open;
    const root = at(-0.03 * i, 0.12 * (1 - k) * open, hand, wrist);
    const reach = (l: number, off: number) =>
      at(-Math.sin(angle) * l + Math.cos(angle) * off, Math.cos(angle) * l + Math.sin(angle) * off, hand, root);
    // each one overlaps the next, so only the last bit of it shows on its own
    return place([
      root,
      reach(long * 0.6, 0.085),
      reach(long * 0.9, 0.05),
      reach(long * 1.03, 0.0),
      reach(long * 0.86, -0.058),
      reach(long * 0.55, -0.15),
    ]);
  });
  return { inner, fan };
}

// draws a bird: far wing, body, near wing
function drawBird(
  ctx: CanvasRenderingContext2D,
  pose: Pose,
  body: Pt[],
  logo: Pt[] | null,
  near: string,
  far: string,
) {
  const { x, y, size, heading, pitch, bank, perch } = pose;
  const turn = Math.cos(heading);
  const side = Math.sin(heading);
  const cosP = Math.cos(pitch);
  const sinP = Math.sin(pitch);
  // we look up at them a little, which is what makes a level wing show at all
  const look = 0.36;

  // from the bird's own space to the screen
  const put = ([f, u, o]: number[]): Pt => {
    const up = u * Math.cos(bank) + o * Math.sin(bank);
    const out = o * Math.cos(bank) - u * Math.sin(bank);
    const fwd = f * cosP - up * sinP;
    const rise = f * sinP + up * cosP;
    const across = fwd * turn - out * side;
    const depth = fwd * side + out * turn;
    return [x + across * size, y - (rise - depth * look) * size];
  };

  // a wing as a smooth shape through its points
  const paintWing = (which: 1 | -1, color: string) => {
    if (pose.open < 0.02) return;
    ctx.fillStyle = color;
    if (pose.feathers) {
      const { inner, fan } = closeWing(pose, which);
      const a = inner.map(put);
      ctx.beginPath();
      ctx.moveTo(a[0][0], a[0][1]);
      ctx.quadraticCurveTo(a[1][0], a[1][1], a[2][0], a[2][1]);
      ctx.lineTo(a[3][0], a[3][1]);
      ctx.lineTo(a[4][0], a[4][1]);
      ctx.lineTo(a[5][0], a[5][1]);
      ctx.quadraticCurveTo(a[6][0], a[6][1], a[7][0], a[7][1]);
      ctx.closePath();
      ctx.fill();
      for (const feather of fan) {
        const q = feather.map(put);
        ctx.beginPath();
        ctx.moveTo(q[0][0], q[0][1]);
        ctx.quadraticCurveTo(q[1][0], q[1][1], q[2][0], q[2][1]);
        ctx.quadraticCurveTo(q[3][0], q[3][1], q[4][0], q[4][1]);
        ctx.quadraticCurveTo(q[5][0], q[5][1], q[0][0], q[0][1]);
        ctx.closePath();
        ctx.fill();
      }
      return;
    }
    const p = wing(pose, which).map(put);
    ctx.beginPath();
    ctx.moveTo(p[0][0], p[0][1]);
    ctx.quadraticCurveTo(p[1][0], p[1][1], p[2][0], p[2][1]);
    ctx.quadraticCurveTo(p[3][0], p[3][1], p[4][0], p[4][1]);
    for (let i = 5; i < 8; i++) ctx.lineTo(p[i][0], p[i][1]);
    ctx.quadraticCurveTo(p[8][0], p[8][1], p[9][0], p[9][1]);
    ctx.lineTo(p[10][0], p[10][1]);
    ctx.closePath();
    ctx.fill();
  };

  // the wing on our side of the bird is the one drawn last
  const front = turn >= 0 ? -1 : 1;
  paintWing(front === 1 ? -1 : 1, far);

  // a bird is round, so it never gets thinner than its own width when it turns away
  const wide = Math.max(Math.abs(turn), 0.3) * (turn < 0 ? -1 : 1);
  ctx.beginPath();
  body.forEach((b, i) => {
    const fwd = b[0] * cosP - b[1] * sinP;
    let px = x + fwd * wide * size;
    let py = y - (b[0] * sinP + b[1] * cosP - fwd * side * look) * size;
    // settles into the logo's outline, point by point
    if (logo && perch > 0) {
      px = mix(px, logo[i][0], perch);
      py = mix(py, logo[i][1], perch);
    }
    if (i) ctx.lineTo(px, py);
    else ctx.moveTo(px, py);
  });
  ctx.closePath();
  ctx.fillStyle = near;
  ctx.fill();

  paintWing(front, near);
}

// one bird of the flock: how far back it flies, where it starts, and its own habits
interface Bird {
  depth: number;
  x: number;
  y: number;
  size: number;
  speed: number;
  rate: number;
  phase: number;
  rest: number;
}

// the same flock every time: a loose group far off, some closer, and two that pass right by
function makeFlock(): Bird[] {
  let seed = 11;
  const rand = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  const row = (count: number, depth: number, y: number, size: number, speed: number, rate: number) =>
    Array.from(
      { length: count },
      (_, i): Bird => ({
        depth,
        // strung out behind each other, like birds that are going somewhere together
        x: 0.55 + (i / count) * 0.62 + (rand() - 0.5) * 0.09,
        y: y + (i % 2 ? 1 : -1) * (i / count) * 0.09 + (rand() - 0.5) * 0.05,
        size: size * (0.88 + rand() * 0.24),
        speed: speed * (0.95 + rand() * 0.1),
        rate: rate * (0.9 + rand() * 0.2),
        phase: rand() * 6.28,
        rest: rand() * 6.28,
      }),
    );
  return [
    ...row(9, 0.2, 0.3, 0.02, 0.42, 4.4),
    ...row(6, 0.55, 0.46, 0.046, 0.72, 3.7),
    { depth: 1, x: 1.3, y: 0.86, size: 0.145, speed: 3.1, rate: 2.5, phase: 5.6, rest: 0.4 },
    { depth: 0.85, x: 1.2, y: 0.3, size: 0.115, speed: 3, rate: 2.9, phase: 4, rest: 2 },
  ];
}

// a point on a curve with two handles
const curve = (a: number, b: number, c: number, d: number, t: number) => {
  const m = 1 - t;
  return m * m * m * a + 3 * m * m * t * b + 3 * m * t * t * c + t * t * t * d;
};

// a flock crosses the morning sky, one bird turns back, and it lands in the logo
export function flockIn() {
  const root = document.documentElement;
  const tile = document.querySelector<HTMLElement>("[data-perch]");
  const icon = tile?.querySelector("svg");
  // the icon's own body line, its second path
  const line = icon?.querySelectorAll("path")[1];
  const back = document.createElement("canvas");
  const front = document.createElement("canvas");
  const sky = back.getContext("2d");
  const air = front.getContext("2d");
  if (!tile || !icon || !line || !sky || !air || window.scrollY > 10) return () => {};

  // the logo bird's outline in the icon's 24 by 24 box
  const total = line.getTotalLength();
  const perched = resample(
    Array.from({ length: 80 }, (_, i): Pt => {
      const p = line.getPointAtLength((i / 79) * total);
      return [p.x, p.y];
    }),
    POINTS,
  );
  const body = resample(round(BODY), POINTS);
  const flock = makeFlock();
  const look = SKIES[root.classList.contains("dark") ? "dark" : "light"];
  // the icon's color, asked for through a canvas pixel so any way of writing it works
  sky.fillStyle = getComputedStyle(tile).color;
  sky.fillRect(0, 0, 1, 1);
  const perchColor = Array.from(sky.getImageData(0, 0, 1, 1).data.slice(0, 3)) as Rgb;

  // the sky and the flock go behind the page, only the bird that lands is in front. nothing can click or read them
  back.className = "flock-canvas flock-back";
  front.className = "flock-canvas flock-front";
  for (const c of [back, front]) c.setAttribute("aria-hidden", "true");
  document.body.append(back, front);
  root.classList.add("flock");

  let clock = 0;
  let shown = 0;
  // the lead bird's own wing beat, it changes speed so it's added up as it goes
  let beat = 0.6;

  function draw(t: number, dt: number) {
    if (!sky || !air || !icon) return;
    clock += dt;
    const w = window.innerWidth;
    const h = window.innerHeight;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    for (const c of [back, front]) {
      if (c.width === Math.round(w * dpr) && c.height === Math.round(h * dpr)) continue;
      c.width = Math.round(w * dpr);
      c.height = Math.round(h * dpr);
    }
    for (const c of [sky, air]) {
      c.setTransform(dpr, 0, 0, dpr, 0, 0);
      c.clearRect(0, 0, w, h);
    }
    const part = (from: number, to: number) => clamp((t - from) / (to - from));

    // the sky, it thins out until it's just the page color
    const day = 1 - smooth(part(0.42, 0.9));
    if (day > 0) {
      sky.globalAlpha = day;
      const g = sky.createLinearGradient(0, 0, 0, h);
      g.addColorStop(0, css(look.top));
      g.addColorStop(0.5, css(look.mid));
      g.addColorStop(0.82, css(look.low));
      g.addColorStop(1, css(look.mid));
      sky.fillStyle = g;
      sky.fillRect(0, 0, w, h);
      // low sun, a wide soft glow that comes up a little
      const sx = w * 0.72;
      const sy = h * (0.84 - 0.06 * t);
      const s = sky.createRadialGradient(sx, sy, 0, sx, sy, Math.max(w, h) * 0.55);
      s.addColorStop(0, css(look.sun, 0.95));
      s.addColorStop(0.18, css(look.sun, 0.5));
      s.addColorStop(1, css(look.sun, 0));
      sky.fillStyle = s;
      sky.fillRect(0, 0, w, h);
      // three ridges in the mist, the near one slides the most
      for (let i = 0; i < 3; i++) {
        const base = h * (0.8 + i * 0.065);
        const slide = t * w * (0.012 + i * 0.022);
        sky.beginPath();
        sky.moveTo(0, h);
        for (let px = 0; px <= w + 12; px += 12) {
          const a = (px + slide) / Math.max(w, 700);
          const top =
            Math.sin(a * (5 + i * 2.1) + i * 2) * 0.024 + Math.sin(a * (13 + i * 5) + i) * 0.009;
          sky.lineTo(px, base - (top + 0.012) * h);
        }
        sky.lineTo(w, h);
        sky.closePath();
        const m = sky.createLinearGradient(0, base - h * 0.04, 0, base + h * 0.12);
        m.addColorStop(0, css(look.hill, 0.26 + i * 0.16));
        m.addColorStop(1, css(look.hill, 0));
        sky.fillStyle = m;
        sky.fill();
      }
      sky.globalAlpha = 1;
    }

    // the flock, everyone heading left at their own depth
    const span = Math.max(w, 620);
    for (const b of flock) {
            const x = w * b.x - b.speed * span * t - (1 - b.depth) * 0.1 * w;
      const size = b.size * clamp(span, 620, 1300);
      const alpha = b.depth > 0.8 ? 1 : Math.min(1, day * 1.3);
      if (alpha <= 0 || x < -size * 1.5 || x > w + size * 1.5) continue;
      // a few beats, then a short glide, everyone on their own time
      const power = 0.25 + 0.75 * smooth(clamp(0.5 + 1.6 * Math.sin(clock * 2.1 + b.rest)));
      const own = clock * b.rate * 6.283 + b.phase;
      const color = blend(blend(look.mid, look.low, 0.4), look.bird, 0.3 + b.depth * 0.62);
      const pose: Pose = {
        x,
        // the body lifts on the down beat and sinks on the way up
        y:
          h * b.y +
          Math.sin(clock * 1.7 + b.rest) * size * 0.12 -
          Math.sin(own - 0.6) * size * 0.05 * power,
        size,
        heading: Math.PI - 0.22,
        pitch: 0.05,
        bank: Math.sin(clock * 1.3 + b.phase) * 0.12,
        beat: own,
        power,
        open: 1,
        perch: 0,
        feathers: b.depth > 0.8,
      };
      sky.globalAlpha = alpha;
      drawBird(sky, pose, body, null, css(color), css(blend(color, look.mid, 0.3)));
      sky.globalAlpha = 1;
    }

    // the one that turns back: comes in with the others, swings round past the logo and lands on it
    const box = icon.getBoundingClientRect();
    const home = { x: box.left + box.width / 2, y: box.top + box.height / 2 };
    const go = 1 - Math.pow(1 - part(0, 0.91), 1.7);
    const swing = clamp(w * 0.12, 46, 150);
    const pathX = (k: number) => curve(w * 0.98, w * 0.42, home.x - swing * 2.1, home.x, k);
    const pathY = (k: number) => curve(h * 0.62, h * 0.7, h * 0.34, home.y, k);
    const vx = pathX(Math.min(1, go + 0.02)) - pathX(go - 0.02);
    const land = smooth(part(0.74, 0.9));
    // it heads away from us through the turn, so it gets smaller as it comes round
    const heading = mix(Math.atan2(swing * 0.12, vx), 0, land);
    const large = clamp(span * 0.095, 74, 124);
    // stays big enough to follow the whole way round, then settles to the logo's size on the tile
    const small = clamp(span * 0.05, 40, 62);
    const size = mix(
      mix(large * (1 + 0.2 * Math.sin(clamp(go * 2) * Math.PI * 0.5)), small, smooth(clamp(go * 1.15))),
      box.width * 0.78,
      smooth(part(0.79, 0.93)),
    );
    // short quick beats to brake right before it touches down
    const brake = smooth(part(0.66, 0.8)) * (1 - smooth(part(0.86, 0.93)));
    beat += dt * 6.283 * mix(3.1, 5.4, brake);
    const toLogo = smooth(part(0.8, 0.92));
    const color = blend(look.bird, perchColor, toLogo);
    // the real icon takes over once the shapes match
    const handover = smooth(part(0.95, 1));
    const pose: Pose = {
      x: pathX(go),
      y: pathY(go) - Math.sin(beat - 0.6) * size * 0.05 * (1 - land),
      size,
      heading,
      pitch: 0.06 + 0.1 * Math.sin(go * Math.PI) + 0.62 * smooth(part(0.6, 0.86)),
      bank: -0.55 * Math.sin(clamp((go - 0.35) / 0.55) * Math.PI) * (1 - land),
      beat,
      power: mix(0.95, 0.75, brake),
      open: 1 - smooth(part(0.86, 0.94)),
      perch: smooth(part(0.86, 0.96)),
      feathers: true,
    };
    const logo = perched.map(
      ([px, py]): Pt => [box.left + (px / 24) * box.width, box.top + (py / 24) * box.height],
    );
    air.globalAlpha = 1 - handover;
    drawBird(air, pose, body, logo, css(color), css(blend(color, look.mid, 0.25 * (1 - toLogo))));
    air.globalAlpha = 1;

    // the page comes up through the mist, and the logo gives a little when the bird lands
    shown = smooth(part(0.36, 0.66));
    root.style.setProperty("--flock-page", shown.toFixed(3));
    root.style.setProperty("--flock-logo", handover.toFixed(3));
    root.style.setProperty("--flock-dip", `${(Math.sin(part(0.88, 1) * Math.PI) * 2.5).toFixed(2)}px`);
  }

  // everything back to the plain page
  function clean() {
    for (const c of [back, front]) {
      c.remove();
      c.width = c.height = 0;
    }
    root.classList.remove("flock");
    for (const name of ["page", "logo", "dip"]) root.style.removeProperty(`--flock-${name}`);
  }

  // the first frame goes up before the page paints, so the page never shows and then hides
  try {
    draw(0, 0);
  } catch {
    clean();
    return () => {};
  }
  return runEntrance({
    ms: MS,
    draw,
    clean,
    hidden: (target) => shown < 0.3 && !target.closest("header"),
  });
}
