// Small building blocks that every page uses.
import { h, s, num } from "./charts.js";

export const plural = (n, word) => `${num(n)} ${word}${n === 1 ? "" : "s"}`;

/** Big number with a label above and a note below. */
export const tile = (label, value, note, cls) => h("div", { class: "tile" }, h("dt", {}, label), h("dd", { class: cls }, value, note && h("small", {}, note)));
export const fact = (label, value, note) => h("div", {}, h("dt", {}, label), h("dd", {}, value, note && h("small", {}, note)));

/** A row of buttons of which one is chosen. */
export const seg = (value, options, pick, label) => h("div", { class: "seg", role: "group", "aria-label": label }, options.map(([k, text]) => h("button", { type: "button", "aria-pressed": String(k === value), onclick: () => pick(k) }, text)));

/** Something that folds open. It is filled when first opened, and stays open when the page is drawn again. */
const opened = new Set();
export function fold(key, title, make) {
  const box = h("details", { open: opened.has(key) }, h("summary", {}, title)); let full = false;
  const fill = () => { if (!full) { full = true; box.append(...[make()].flat(3).filter(Boolean)); } };
  if (box.open) fill(); box.addEventListener("toggle", () => { if (box.open) { opened.add(key); fill(); } else opened.delete(key); }); return box;
}

const ICON = { enter: "M7.5 2.5v10M3 8l4.5 4.5L12 8", exit: "M3 12 12 3M5 3h7v7", hold: "M5 3v9M10 3v9", none: "M3 7.5h9", wait: "M7.5 1.7a5.8 5.8 0 1 0 0 11.6a5.8 5.8 0 1 0 0-11.6M7.5 4.4v3.3l2.2 1.4", done: "m3 8 3.2 3.2L12 4.5" };
export const verdict = (kind, text) => h("span", { class: "verdict " + ({ wait: "none", done: "hold" }[kind] || kind) }, s("svg", { viewBox: "0 0 15 15", "aria-hidden": "true" }, s("path", { d: ICON[kind], fill: "none", stroke: "currentColor", "stroke-width": 1.9, "stroke-linecap": "round", "stroke-linejoin": "round" })), text);

export const section = (title, text, ...kids) => h("section", {}, h("h2", {}, title), text && h("p", {}, text), ...kids);
export const card = (...kids) => h("div", { class: "card" }, ...kids);
export const table = (...kids) => h("div", { class: "card scroll" }, ...kids);
