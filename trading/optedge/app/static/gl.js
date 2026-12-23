// A small WebGL2 renderer for the live stage: glowing lines, soft points, flat shapes, one kind of surface, and bloom.
// No libraries. Everything is blended with "premultiplied over", so a colour with zero alpha simply adds light.

export const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
export const mix = (a, b, t) => a + (b - a) * t;
export const mix3 = (a, b, t) => [mix(a[0], b[0], t), mix(a[1], b[1], t), mix(a[2], b[2], t)];
export const add3 = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
export const mul3 = (a, k) => [a[0] * k, a[1] * k, a[2] * k];
export const ease = t => (t = clamp(t)) * t * (3 - 2 * t);
export const easeOut = t => 1 - (1 - clamp(t)) ** 3;
export const easeIn = t => clamp(t) ** 3;
export const smooth = (a, b, x) => ease((x - a) / (b - a));

const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]], dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]], unit = a => mul3(a, 1 / (Math.hypot(...a) || 1));

function multiply(a, b) {                                      // column-major 4x4
  const o = new Float32Array(16);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) for (let k = 0; k < 4; k++) o[c * 4 + r] += a[k * 4 + r] * b[c * 4 + k];
  return o;
}

/** Where the camera is and which part of the picture is free of text. `inset` is in CSS pixels: the scene is centred in what is left. */
export class Camera {
  eye = [0, 0, 14]; at = [0, 0, 0]; fov = .62;
  matrix(W, H, inset) {
    const f = 1 / Math.tan(this.fov / 2), near = .1, far = 200, sx = (inset.left - inset.right) / W, sy = (inset.bottom - inset.top) / H;
    const P = [f * H / W, 0, 0, 0, 0, f, 0, 0, -sx, -sy, (far + near) / (near - far), -1, 0, 0, 2 * far * near / (near - far), 0];
    const z = unit(sub(this.eye, this.at)), x = unit(cross([0, 1, 0], z)), y = cross(z, x);
    return multiply(P, [x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0, -dot(x, this.eye), -dot(y, this.eye), -dot(z, this.eye), 1]);
  }
  /** Distance from which a w x h object fits into the free part of the picture. */
  fit(w, h, W, H, inset) { const t = 2 * Math.tan(this.fov / 2), fw = Math.max(W - inset.left - inset.right, 80), fh = Math.max(H - inset.top - inset.bottom, 80); return Math.max(w * H / (t * fw), h * H / (t * fh)); }
}

// ---------------------------------------------------------------- shaders
const HEAD = "#version 300 es\nprecision highp float; precision highp int;\n";

const LINE_V = HEAD + `
layout(location=0) in vec2 corner; layout(location=1) in vec3 a; layout(location=2) in vec3 b; layout(location=3) in vec4 ca; layout(location=4) in vec4 cb;
layout(location=5) in vec4 k;                                  // half width in px, position along the path at both ends, random phase
layout(location=6) in vec4 fx;                                 // pulses: strength, speed, how many. trails: x = where the path ends
uniform mat4 vp; uniform vec3 origin; uniform vec2 view; uniform float px, ref, fog, reveal; uniform int mode;
out vec4 col; out vec3 q; out vec4 f; out float seed, W;
void main() {
  vec4 A = vp * vec4(a + origin, 1.), B = vp * vec4(b + origin, 1.); float n = .12, ta = k.y, tb = k.z;
  if ((A.w < n && B.w < n) || (mode == 1 && min(ta, tb) > reveal)) { gl_Position = vec4(2., 2., 2., 1.); return; }
  if (A.w < n) { float s = (n - A.w) / (B.w - A.w); A = mix(A, B, s); ta = mix(ta, tb, s); } else if (B.w < n) { float s = (n - B.w) / (A.w - B.w); B = mix(B, A, s); tb = mix(tb, ta, s); }
  vec2 d = (B.xy / B.w - A.xy / A.w) * view * .5; float L = length(d); d = L > 1e-3 ? d / L : vec2(1., 0.);
  vec4 P = mix(A, B, corner.x); W = k.x * px * clamp(ref / P.w, .5, 2.2); float R = W * 3.4 + 3.2 * px; P.xy += vec2(-d.y, d.x) * corner.y * R / view * 2. * P.w; gl_Position = P;
  col = mode == 1 ? mix(ca, cb, smoothstep(fx.x - .03, fx.x + .25, reveal)) : mix(ca, cb, corner.x); col.a *= exp(-max(P.w - ref, 0.) * fog); q = vec3(corner.y * R, mix(ta, tb, corner.x), R); f = fx; seed = k.w;
}`;
const LINE_F = HEAD + `
in vec4 col; in vec3 q; in vec4 f; in float seed, W; uniform float alpha, reveal, time; uniform int mode; out vec4 o;
void main() {
  float d = abs(q.x), I = 1. - smoothstep(W - .65, W + .65, d) + .30 * exp(-d * d / (q.z * q.z * .15)) * (1. - smoothstep(q.z * .7, q.z, d));
  if (mode == 1) { if (q.y > reveal) discard; I *= 1. + 2.6 * exp((q.y - reveal) * 6.); }
  if (mode == 2) { float p = fract(q.y * f.z - time * f.y + seed); I *= 1. + f.x * 5. * exp((p - 1.) * 9.) * smoothstep(1., .955, p); }
  o = vec4(col.rgb * col.a * I * alpha, 0.);
}`;
const POINT_V = HEAD + `
layout(location=0) in vec3 p; layout(location=1) in vec4 c; layout(location=2) in vec2 s; uniform mat4 vp; uniform vec3 origin; uniform float px, ref, fog; out vec4 col; out float crisp;
void main() { vec4 P = vp * vec4(p + origin, 1.); if (P.w < .15) { gl_Position = vec4(2., 2., 2., 1.); gl_PointSize = 1.; return; } gl_Position = P; gl_PointSize = clamp(s.x * px * ref / P.w, 1., 400.); col = c; col.a *= exp(-max(P.w - ref, 0.) * fog); crisp = s.y; }`;
const POINT_F = HEAD + `
in vec4 col; in float crisp; uniform float alpha; out vec4 o;
void main() { float r = length(gl_PointCoord * 2. - 1.); if (r > 1.) discard; float e = fwidth(r), disc = 1. - smoothstep(.30 - e, .30 + e, r), halo = exp(-r * r * 6.) * (1. - r); o = vec4((mix(col.rgb, vec3(1.), .55 * disc * crisp) * (disc * crisp * 1.1 + halo * mix(1.3, .55, crisp))) * col.a * alpha, 0.); }`;
const FLAT_V = HEAD + `layout(location=0) in vec3 p; layout(location=1) in vec4 c; uniform mat4 vp; uniform vec3 origin; out vec4 col; void main() { gl_Position = vp * vec4(p + origin, 1.); col = c; }`;
const FLAT_F = HEAD + `in vec4 col; uniform float alpha; out vec4 o; void main() { o = vec4(col.rgb * col.a * alpha, col.a * .5 * alpha); }`;
const SURF_V = HEAD + `
layout(location=0) in vec3 p; layout(location=1) in vec3 e; uniform mat4 vp; uniform vec3 origin; uniform float rise; out vec3 w, v;      // e: value, day, place across
void main() { float k = smoothstep(0., 1., clamp(rise * 1.7 - .7 * e.y, 0., 1.)); w = vec3(p.x, p.y * k, p.z); gl_Position = vp * vec4(w + origin, 1.); v = e; }`;
const SURF_F = HEAD + `
in vec3 w, v; uniform vec3 up, down, flatc; uniform float alpha, sweep, days, rise; out vec4 o;
float at(float x, float y, float n) { float g = fwidth(x); return 1. - smoothstep(n * g, (n + 1.2) * g, abs(x - y)); }
float every(float x, float n) { float g = fwidth(x); return (1. - smoothstep(n * g, (n + 1.2) * g, abs(fract(x + .5) - .5))) * smoothstep(.5, .2, g); }
void main() {
  float y = v.x, d = v.y * days, u = v.z, side = smoothstep(0., .07, u) * smoothstep(1., .93, u), cut = 1. - smoothstep(1.02, 1.16, abs(y)); if (side * cut < .004) discard;
  vec3 n = normalize(cross(dFdx(w), dFdy(w))); float light = .62 + .5 * abs(dot(n, normalize(vec3(-.45, .8, .42))));
  vec3 c = mix(flatc, y > 0. ? up : down, smoothstep(0., .85, abs(y))) * light; float grid = every(d, .1) * .30 + every(y * 4., .05) * .16 + every(u * 14., .05) * .10;
  vec3 s = c * (.24 + grid) + flatc * at(y, 0., .5) * .75 + up * at(y, .995, 1.1) * 1.5 + down * at(y, -.995, 1.1) * 1.5 + (c + .12) * exp(-pow((d - sweep) * 3.2, 2.)) * .9 * step(.001, sweep);
  float a = side * cut * alpha * smoothstep(0., .3, rise); o = vec4(s * a, .42 * a);
}`;
const FULL_V = HEAD + "out vec2 uv; void main() { uv = vec2(gl_VertexID == 1 ? 2. : 0., gl_VertexID == 2 ? 2. : 0.); gl_Position = vec4(uv * 2. - 1., 0., 1.); }";
const PICK_F = HEAD + "in vec2 uv; uniform sampler2D tex; uniform vec2 dir; uniform float cut; out vec4 o; void main() { vec3 c = .25 * (texture(tex, uv + dir * vec2(.5, .5)).rgb + texture(tex, uv + dir * vec2(-.5, .5)).rgb + texture(tex, uv + dir * vec2(.5, -.5)).rgb + texture(tex, uv - dir * vec2(.5, .5)).rgb); float m = max(c.r, max(c.g, c.b)); o = vec4(min(c * smoothstep(cut, cut + .5, m), vec3(6.)), 1.); }";
const BLUR_F = HEAD + "in vec2 uv; uniform sampler2D tex; uniform vec2 dir; out vec4 o; void main() { vec3 c = texture(tex, uv).rgb * .227; c += (texture(tex, uv + dir * 1.385).rgb + texture(tex, uv - dir * 1.385).rgb) * .316; c += (texture(tex, uv + dir * 3.231).rgb + texture(tex, uv - dir * 3.231).rgb) * .0703; o = vec4(c, 1.); }";
const LAST_F = HEAD + `
in vec2 uv; uniform sampler2D tex, b1, b2; uniform vec2 view; uniform vec4 flash; out vec4 o; float hash(vec2 p) { return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453); }
vec3 glow(vec3 s) { float m = max(max(s.r, max(s.g, s.b)), 1e-4), k = 1. - exp(-m * 1.25); return mix(s / m, vec3(1.), .75 * smoothstep(1.4, 7., m)) * k; }      // keeps the hue, and only the very brightest turns white
void main() {
  vec4 t = texture(tex, uv); vec3 s = t.rgb + texture(b1, uv).rgb * .5 + texture(b2, uv).rgb * .75; vec2 p = (uv - vec2(.5, .52)) * vec2(min(view.x / view.y, 1.9), 1.); float r = length(p);
  vec3 c = mix(vec3(.052, .072, .114), vec3(.024, .031, .050), smoothstep(0., .95, r)) * (1. - .55 * t.a) + glow(s); c += flash.rgb * flash.a * exp(-r * r * 3.); c *= 1. - .22 * smoothstep(.55, 1.2, r); o = vec4(c + (hash(gl_FragCoord.xy) - .5) / 200., 1.);
}`;

// ---------------------------------------------------------------- lists of things to draw
class Batch {
  constructor(stride) { this.stride = stride; this.data = new Float32Array(stride * 64); this.n = 0; this.fresh = true; }
  clear() { this.n = 0; this.fresh = true; return this; }
  room(k = 1) { const need = (this.n + k) * this.stride; if (need > this.data.length) { const d = new Float32Array(Math.max(need, this.data.length * 2)); d.set(this.data); this.data = d; } const at = this.n * this.stride; this.n += k; this.fresh = true; return at; }
}
export class Lines extends Batch {
  constructor() { super(22); }
  /** One segment. ca, cb: rgba at both ends; w: half width in px; t0, t1: place along the path; fx: see the shader. */
  add(a, b, ca, cb, w = 1, t0 = 0, t1 = 1, seed = 0, f0 = 0, f1 = 0, f2 = 0) {
    const i = this.room(), d = this.data; d[i] = a[0]; d[i + 1] = a[1]; d[i + 2] = a[2]; d[i + 3] = b[0]; d[i + 4] = b[1]; d[i + 5] = b[2]; d[i + 6] = ca[0]; d[i + 7] = ca[1]; d[i + 8] = ca[2]; d[i + 9] = ca[3]; d[i + 10] = cb[0]; d[i + 11] = cb[1]; d[i + 12] = cb[2]; d[i + 13] = cb[3];
    d[i + 14] = w; d[i + 15] = t0; d[i + 16] = t1; d[i + 17] = seed; d[i + 18] = f0; d[i + 19] = f1; d[i + 20] = f2; d[i + 21] = 0;
  }
  path(pts, c, w, fx = []) { for (let i = 1; i < pts.length; i++) this.add(pts[i - 1], pts[i], c, c, w, (i - 1) / (pts.length - 1), i / (pts.length - 1), ...fx); }
}
export class Points extends Batch {
  constructor() { super(9); }
  add(p, c, a, size, crisp = 1) { const i = this.room(), d = this.data; d[i] = p[0]; d[i + 1] = p[1]; d[i + 2] = p[2]; d[i + 3] = c[0]; d[i + 4] = c[1]; d[i + 5] = c[2]; d[i + 6] = a; d[i + 7] = size; d[i + 8] = crisp; }
}
export class Flats extends Batch {
  constructor() { super(7); }
  /** A flat four-sided shape; c: one rgba, or one per corner. */
  quad(p, c) { const cs = Array.isArray(c[0]) ? c : [c, c, c, c]; let i = this.room(6); for (const k of [0, 1, 2, 0, 2, 3]) { this.data.set(p[k], i); this.data.set(cs[k], i + 3); i += 7; } }
}
export class Surface {
  constructor() { this.data = new Float32Array(0); this.index = new Uint32Array(0); this.fresh = true; }
  /** rows of [x, y, z, value, day share, place across], far rows first so that near ones cover them */
  set(rows) { const R = rows.length, C = rows[0].length, ix = []; this.data = new Float32Array(R * C * 6); rows.forEach((r, i) => r.forEach((q, j) => this.data.set(q, (i * C + j) * 6))); for (let i = 0; i < R - 1; i++) for (let j = 0; j < C - 1; j++) { const a = i * C + j; ix.push(a, a + 1, a + C, a + 1, a + C + 1, a + C); } this.index = new Uint32Array(ix); this.fresh = true; }
}

const LAYOUT = new Map([[Lines, [3, 3, 4, 4, 4, 4]], [Points, [3, 4, 2]], [Flats, [3, 4]], [Surface, [3, 3]]]);

// ---------------------------------------------------------------- the stage
export class Stage {
  constructor(canvas) {
    this.canvas = canvas; this.gen = 0; this.W = this.H = 1; this.px = 1; this.flash = [1, 1, 1, 0];
    const gl = this.gl = canvas.getContext("webgl2", { antialias: false, alpha: false, depth: false, stencil: false, powerPreference: "high-performance" }); if (!gl) throw new Error("This browser cannot show the 3-D view (WebGL 2 is missing).");
    canvas.addEventListener("webglcontextlost", e => { e.preventDefault(); this.lost = true; }); canvas.addEventListener("webglcontextrestored", () => { this.lost = false; this.build(); this.resize(true); }); this.build();
  }

  build() {
    const gl = this.gl; this.gen++; this.hdr = !!(gl.getExtension("EXT_color_buffer_float") || gl.getExtension("EXT_color_buffer_half_float"));
    const make = (vs, fs) => { const p = gl.createProgram(); for (const [t, s] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) { const h = gl.createShader(t); gl.shaderSource(h, s); gl.compileShader(h); if (!gl.getShaderParameter(h, gl.COMPILE_STATUS) && !gl.isContextLost()) throw new Error(gl.getShaderInfoLog(h)); gl.attachShader(p, h); } gl.linkProgram(p); if (!gl.getProgramParameter(p, gl.LINK_STATUS) && !gl.isContextLost()) throw new Error(gl.getProgramInfoLog(p)); const u = {}; for (let i = 0; i < gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); i++) { const x = gl.getActiveUniform(p, i); u[x.name] = [gl.getUniformLocation(p, x.name), x.type]; } return { p, u }; };
    this.prog = { line: make(LINE_V, LINE_F), point: make(POINT_V, POINT_F), flat: make(FLAT_V, FLAT_F), surf: make(SURF_V, SURF_F), pick: make(FULL_V, PICK_F), blur: make(FULL_V, BLUR_F), last: make(FULL_V, LAST_F) };
    this.empty = gl.createVertexArray(); this.corner = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, this.corner); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([0, -1, 1, -1, 0, 1, 1, 1]), gl.STATIC_DRAW); this.targets = null;
  }

  resize(force) {
    const W = this.canvas.clientWidth, H = this.canvas.clientHeight, px = Math.min(devicePixelRatio || 1, W * H > 1.4e6 ? 1.5 : 2); if (!W || !H || (!force && W === this.W && H === this.H && px === this.px)) return false;
    const gl = this.gl; this.W = W; this.H = H; this.px = px; const w = this.canvas.width = Math.round(W * px), h = this.canvas.height = Math.round(H * px); for (const t of this.targets || []) { gl.deleteTexture(t.tex); gl.deleteFramebuffer(t.fb); }
    const target = (w, h) => { const tex = gl.createTexture(), fb = gl.createFramebuffer(); gl.bindTexture(gl.TEXTURE_2D, tex); gl.texImage2D(gl.TEXTURE_2D, 0, this.hdr ? gl.RGBA16F : gl.RGBA8, w, h, 0, gl.RGBA, this.hdr ? gl.HALF_FLOAT : gl.UNSIGNED_BYTE, null); for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v); gl.bindFramebuffer(gl.FRAMEBUFFER, fb); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0); return { tex, fb, w, h }; };
    const part = k => [Math.max(Math.round(w / k), 1), Math.max(Math.round(h / k), 1)], small = 2 * px, wide = 6 * px; this.targets = [target(w, h), target(...part(small)), target(...part(small)), target(...part(wide)), target(...part(wide))]; return true;
  }

  use(prog, values) { const gl = this.gl; gl.useProgram(prog.p); for (const [k, v] of Object.entries(values)) { const u = prog.u[k]; if (!u) continue; const [at, type] = u; type === gl.FLOAT_MAT4 ? gl.uniformMatrix4fv(at, false, v) : type === gl.FLOAT_VEC3 ? gl.uniform3fv(at, v) : type === gl.FLOAT_VEC2 ? gl.uniform2fv(at, v) : type === gl.FLOAT_VEC4 ? gl.uniform4fv(at, v) : type === gl.FLOAT ? gl.uniform1f(at, v) : gl.uniform1i(at, v); } }

  ready(b) {                                                   // upload what changed; make the buffers again after the graphics card was lost
    const gl = this.gl, inst = b instanceof Lines; if (b.gen !== this.gen) {
      b.gen = this.gen; b.vao = gl.createVertexArray(); b.buf = gl.createBuffer(); b.fresh = true; gl.bindVertexArray(b.vao); if (inst) { gl.bindBuffer(gl.ARRAY_BUFFER, this.corner); gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0); }
      gl.bindBuffer(gl.ARRAY_BUFFER, b.buf); const parts = LAYOUT.get(b.constructor), stride = 4 * parts.reduce((x, y) => x + y); let off = 0; parts.forEach((n, i) => { const l = i + (inst ? 1 : 0); gl.enableVertexAttribArray(l); gl.vertexAttribPointer(l, n, gl.FLOAT, false, stride, off); if (inst) gl.vertexAttribDivisor(l, 1); off += 4 * n; }); if (b.index) { b.ibuf = gl.createBuffer(); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, b.ibuf); }
    } else gl.bindVertexArray(b.vao);
    if (b.fresh) { gl.bindBuffer(gl.ARRAY_BUFFER, b.buf); gl.bufferData(gl.ARRAY_BUFFER, b.index ? b.data : b.data.subarray(0, b.n * b.stride), gl.DYNAMIC_DRAW); if (b.index) { gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, b.ibuf); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, b.index, gl.DYNAMIC_DRAW); } b.fresh = false; }
  }

  /** Draw one list. Options: origin, alpha, and for lines mode (0 plain, 1 trails, 2 pulses) and reveal. */
  draw(b, o = {}) {
    if (!(b.index ? b.index.length : b.n) || o.alpha === 0) return; const gl = this.gl, kind = b instanceof Lines ? "line" : b instanceof Points ? "point" : b instanceof Flats ? "flat" : "surf"; this.ready(b);
    this.use(this.prog[kind], { vp: this.vp, origin: [0, 0, 0], view: [this.canvas.width, this.canvas.height], px: this.px, ref: this.ref, fog: .035, alpha: 1, mode: 0, reveal: 0, time: this.time, rise: 1, sweep: 0, days: 5, up: [0, .7, .5], down: [.9, .3, .3], flatc: [.4, .5, .6], ...o });
    if (kind === "line") gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, b.n); else if (kind === "point") gl.drawArrays(gl.POINTS, 0, b.n); else if (kind === "flat") gl.drawArrays(gl.TRIANGLES, 0, b.n); else gl.drawElements(gl.TRIANGLES, b.index.length, gl.UNSIGNED_INT, 0);
  }

  /** Render one frame: `paint` draws the scene, then the bright parts are blurred and added back. */
  frame(cam, inset, time, paint) {
    if (this.lost) return; const gl = this.gl; this.resize(); if (!this.targets) return; this.vp = cam.matrix(this.W, this.H, inset); this.ref = Math.hypot(...sub(cam.eye, cam.at)); this.time = time % 1000; const [scene, a1, a2, b1, b2] = this.targets;
    const into = t => { gl.bindFramebuffer(gl.FRAMEBUFFER, t ? t.fb : null); gl.viewport(0, 0, t ? t.w : this.canvas.width, t ? t.h : this.canvas.height); }, pass = (prog, to, tex, v) => { into(to); gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, tex.tex); this.use(this.prog[prog], { tex: 0, ...v }); gl.drawArrays(gl.TRIANGLES, 0, 3); };
    into(scene); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT); gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA); paint(this); gl.disable(gl.BLEND); gl.bindVertexArray(this.empty);
    pass("pick", a1, scene, { dir: [1 / a1.w, 1 / a1.h], cut: .22 }); pass("blur", a2, a1, { dir: [1 / a1.w, 0] }); pass("blur", a1, a2, { dir: [0, 1 / a1.h] }); pass("pick", b1, a1, { dir: [1 / b1.w, 1 / b1.h], cut: 0 }); for (let i = 1; i < 3; i++) { pass("blur", b2, b1, { dir: [i / b1.w, 0] }); pass("blur", b1, b2, { dir: [0, i / b1.h] }); }
    gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, a1.tex); gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, b1.tex); pass("last", null, scene, { b1: 1, b2: 2, view: [this.W, this.H], flash: this.flash });
  }

  /** World position -> CSS pixels and distance (negative: behind the camera). */
  project(p) { const m = this.vp, w = m[3] * p[0] + m[7] * p[1] + m[11] * p[2] + m[15]; return [(1 + (m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12]) / w) * this.W / 2, (1 - (m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13]) / w) * this.H / 2, w]; }
}
