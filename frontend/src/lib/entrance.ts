const KEY = "bird-entered";
// how long a skip takes to run the rest, in ms
const RUSH = 160;
// anything that means the visitor wants the page now
const SKIPS = ["pointerdown", "keydown", "wheel", "touchmove", "scroll"] as const;

// true once per tab session, never with less motion, and never for a link with something after the address
export function shouldEnter() {
  try {
    const seen = sessionStorage.getItem(KEY) !== null;
    // marked up front, so a refresh halfway through doesn't start it over
    sessionStorage.setItem(KEY, "1");
    return (
      !seen &&
      location.hash.length < 2 &&
      location.search.length < 2 &&
      document.visibilityState === "visible" &&
      !matchMedia("(prefers-reduced-motion: reduce)").matches
    );
  } catch {
    // storage blocked, so there's no way to know if it already played
    return false;
  }
}

interface Entrance {
  ms: number;
  // gets 0 to 1 and the seconds since the last frame
  draw: (t: number, dt: number) => void;
  // puts everything back
  clean: () => void;
  // true when a tap here would land on something nobody can see yet
  hidden: (target: Element) => boolean;
}

// runs an entrance and returns a way to stop it early
export function runEntrance({ ms, draw, clean, hidden }: Entrance) {
  let t = 0;
  let last = 0;
  let raf = 0;
  let over = false;
  let rush = 0;
  // recent frame time, used to spot a machine that can't keep up
  let slow = 16;
  let frames = 0;

  // takes it all down, only ever once
  function stop() {
    if (over) return;
    over = true;
    cancelAnimationFrame(raf);
    clearTimeout(limit);
    SKIPS.forEach((name) => window.removeEventListener(name, skip, true));
    document.removeEventListener("visibilitychange", stop);
    clean();
  }

  // any input plays the rest in a blink, the input itself still goes to the page
  function skip(e?: Event) {
    if (!rush) rush = (1 - t) / RUSH;
    if (e?.type !== "pointerdown" || !(e.target instanceof Element) || !hidden(e.target)) return;
    // unless it landed on something that isn't showing yet, then it only skips
    const eat = (click: Event) => {
      click.preventDefault();
      click.stopPropagation();
    };
    window.addEventListener("click", eat, { capture: true, once: true });
    setTimeout(() => window.removeEventListener("click", eat, true), 600);
  }

  function frame(now: number) {
    // a long frame while the page loads only moves it a little, so nothing jumps
    const gap = last ? now - last : 0;
    last = now;
    const move = Math.min(gap, 50);
    t = Math.min(1, t + move * (rush || 1 / ms));
    // ends early when the frames stay slow
    slow += (gap - slow) * 0.12;
    if (++frames > 12 && slow > 45) skip();
    try {
      draw(t, move / 1000);
    } catch {
      // whatever broke, the page matters more
      t = 1;
    }
    if (t >= 1) stop();
    else raf = requestAnimationFrame(frame);
  }

  // the hard limit, in case the frames never come
  const limit = window.setTimeout(stop, ms + 1200);
  SKIPS.forEach((name) =>
    window.addEventListener(name, skip, { capture: true, passive: true }),
  );
  document.addEventListener("visibilitychange", stop);
  // the page gets its first paint and its handlers before any drawing starts
  raf = requestAnimationFrame(() => {
    setTimeout(() => {
      if (!over) raf = requestAnimationFrame(frame);
    });
  });
  return stop;
}
