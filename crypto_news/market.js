// Moves the strip of prices slowly to the left, without an end. It stops while the visitor points at
// it, and can be scrolled, swiped or dragged. A click on a card picks its coin.
const PIXELS_PER_SECOND = 25;
const SWIPE_MS = 1500;
const DRAG_PIXELS = 5;

export default function ({ data, parentElement, setTriggerValue }) {
  const strip = parentElement.querySelector(".market");
  const track = strip.firstElementChild;
  const before = strip.scrollLeft;
  track.innerHTML = `<div>${data.cards}</div><div aria-hidden="true">${data.cards}</div>`;
  strip.scrollLeft = before;

  const still = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const events = new AbortController();
  const options = { signal: events.signal };
  let position = before;
  // Touch screens still report the card that was tapped last as hovered.
  let paused = window.matchMedia("(hover: hover)").matches && strip.matches(":hover");
  let pressedAt = null;
  let dragging = false;
  let last = performance.now();
  let frame;
  let timer;

  // The cards are there twice, so moving by half of the track changes nothing for the visitor.
  const wrap = (left) => {
    const length = track.scrollWidth / 2;
    if (left > length) return left - length;
    return left <= 0 ? left + length : left;
  };
  const pause = () => {
    clearTimeout(timer);
    paused = true;
  };
  const resume = (event) => {
    clearTimeout(timer);
    // A swipe goes on for a moment after the finger has left.
    timer = setTimeout(() => {
      position = strip.scrollLeft;
      paused = false;
    }, event.pointerType === "mouse" ? 0 : SWIPE_MS);
  };

  strip.addEventListener("pointerenter", pause, options);
  strip.addEventListener("pointerleave", (event) => {
    pressedAt = null;
    resume(event);
  }, options);
  strip.addEventListener("pointerdown", (event) => {
    dragging = false;
    if (event.pointerType === "mouse") pressedAt = event.clientX;
  }, options);
  strip.addEventListener("pointermove", (event) => {
    if (pressedAt === null) return;
    if (!dragging && Math.abs(event.clientX - pressedAt) < DRAG_PIXELS) return;
    if (!dragging) strip.setPointerCapture(event.pointerId);
    dragging = true;
    strip.scrollLeft = wrap(strip.scrollLeft + pressedAt - event.clientX);
    pressedAt = event.clientX;
  }, options);
  for (const type of ["pointerup", "pointercancel"]) {
    strip.addEventListener(type, (event) => {
      pressedAt = null;
      if (!strip.matches(":hover")) resume(event);
    }, options);
  }
  strip.addEventListener("click", (event) => {
    const card = event.target.closest(".quote");
    if (card && !dragging) setTriggerValue("picked", card.dataset.symbol);
  }, options);
  strip.addEventListener("scroll", () => {
    if (paused) strip.scrollLeft = wrap(strip.scrollLeft);
  }, options);

  const move = (now) => {
    const seconds = Math.min(now - last, 100) / 1000;
    last = now;
    if (!paused && !still) {
      position = wrap(position + PIXELS_PER_SECOND * seconds);
      strip.scrollLeft = position;
    }
    frame = requestAnimationFrame(move);
  };
  frame = requestAnimationFrame(move);

  return () => {
    cancelAnimationFrame(frame);
    clearTimeout(timer);
    events.abort();
  };
}
