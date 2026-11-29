// Живой стол — AR-игры на столе с трекингом рук.
// Разделы: экран и качество · звук · трекинг рук · хваталки и жесты · сущности и физика ·
// заклинания · режимы · отрисовка · интерфейс и цикл.

const MP = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";
const MODEL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";
const DEBUG = location.search.includes('debug');

const $ = id => document.getElementById(id);
const video = $('v'), cv = $('c'), ctx = cv.getContext('2d');
const rnd = (a, b) => a + Math.random() * (b - a);
const clamp = (v, a, b) => v < a ? a : v > b ? b : v;
const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
const pick = a => a[Math.floor(Math.random() * a.length)];

// ======================= экран и качество =======================
let W = 0, H = 0, DPR = 1, U = 1; // U — базовая единица размера (≈1% меньшей стороны)
// hands:1 — главная экономия: при numHands:2 и одной руке в кадре модель КАЖДЫЙ кадр ищет вторую ладонь.
// det — размер кадра для модели: на скорость почти не влияет, а мелкий кадр = потеря руки.
const QUALITY = [
  { name: 'низкое', cam: [640, 480], det: 448, hands: 1, hz: 15, dpr: 1, fps: 30 },
  { name: 'среднее', cam: [960, 540], det: 512, hands: 1, hz: 20, dpr: 1.25, fps: 60 },
  { name: 'высокое', cam: [1280, 720], det: 640, hands: 2, hz: 30, dpr: 1.5, fps: 60 }];
function guessLevel() {
  const c = navigator.hardwareConcurrency || 4, m = navigator.deviceMemory || 4;
  if (c <= 4 || m <= 2) return 0; if (c <= 6 || m <= 4) return 1; return 2;
}
let qAuto = true, qLevel = guessLevel();
try { const v = localStorage.getItem('zs-quality'); if (v !== null && v !== 'auto' && QUALITY[+v]) { qAuto = false; qLevel = +v; } } catch (e) { }
let Q = QUALITY[qLevel];
let tableSpr = null;
function resize() {
  DPR = Math.min(Q.dpr, window.devicePixelRatio || 1); W = innerWidth; H = innerHeight;
  cv.width = W * DPR; cv.height = H * DPR; ctx.setTransform(DPR, 0, 0, DPR, 0, 0);
  U = Math.min(W, H) / 85; tableSpr = null;
  if (mode && mode.layout) mode.layout();
}
addEventListener('resize', resize);

// ======================= звук =======================
let ac = null;
function blip(f = 600, d = .08, type = 'sine', vol = .15) {
  try {
    ac = ac || new (window.AudioContext || window.webkitAudioContext)();
    const o = ac.createOscillator(), g = ac.createGain();
    o.type = type; o.frequency.setValueAtTime(f, ac.currentTime); o.frequency.exponentialRampToValueAtTime(f * 1.6, ac.currentTime + d);
    g.gain.setValueAtTime(vol, ac.currentTime); g.gain.exponentialRampToValueAtTime(.001, ac.currentTime + d);
    o.connect(g).connect(ac.destination); o.start(); o.stop(ac.currentTime + d);
  } catch (e) { }
}
function boomSound() { blip(70, .4, 'sawtooth', .25); blip(140, .25, 'square', .08); }

// ======================= трекинг рук =======================
let landmarker = null, worker = null, wReady = false, wBusy = false, wSentAt = 0, detMode = '';
let mirror = false, facing = 'environment', stream = null, showSkel = true;
let detCount = 0, detMs = 0;
const detCanvas = document.createElement('canvas'), detCtx = detCanvas.getContext('2d');
function camConstraints() { return { facingMode: facing, width: { ideal: Q.cam[0] }, height: { ideal: Q.cam[1] }, frameRate: { ideal: 30, max: 30 } }; }
async function startCamera() {
  if (stream) stream.getTracks().forEach(t => t.stop());
  stream = await navigator.mediaDevices.getUserMedia({ video: camConstraints(), audio: false });
  video.srcObject = stream; await video.play();
  mirror = facing === 'user'; video.classList.toggle('mirror', mirror);
  dropAllTracks();
}
function initHands() {
  $('status').textContent = 'загружаю модель рук…';
  return new Promise(resolve => {
    let done = false;
    const fallback = async why => {
      if (done) return; done = true; console.warn('воркер не завёлся:', why);
      try { worker && worker.terminate(); } catch (e) { } worker = null; wReady = false;
      try { await initHandsMain(); } catch (e) { $('status').textContent = 'модель не загрузилась: ' + e.message; }
      resolve();
    };
    try { worker = new Worker('hands-worker.js'); } catch (e) { fallback(e.message); return; }
    worker.onerror = e => fallback(e.message || 'ошибка воркера');
    worker.onmessage = e => {
      const m = e.data;
      if (m.type === 'ready') { done = true; wReady = true; detMode = m.delegate + ' · поток'; $('status').textContent = 'покажи руки 🖐'; resolve(); }
      else if (m.type === 'error') fallback(m.message);
      else if (m.type === 'hands') { wBusy = false; detCount++; detMs += m.ms; onHands(m.hands); }
    };
    worker.postMessage({ type: 'init', mp: MP, model: MODEL, numHands: Q.hands });
  });
}
async function initHandsMain() { // запасной вариант — в главном потоке
  const { FilesetResolver, HandLandmarker } = await import(MP + '/vision_bundle.mjs');
  const fs = await FilesetResolver.forVisionTasks(MP + "/wasm");
  const opts = d => ({ baseOptions: { modelAssetPath: MODEL, delegate: d }, runningMode: 'VIDEO', numHands: Q.hands, minHandDetectionConfidence: .4, minHandPresenceConfidence: .4, minTrackingConfidence: .4 });
  try { landmarker = await HandLandmarker.createFromOptions(fs, opts('GPU')); detMode = 'GPU'; } catch (e) { landmarker = await HandLandmarker.createFromOptions(fs, opts('CPU')); detMode = 'CPU'; }
  $('status').textContent = 'покажи руки 🖐';
}
function detSize() { const vw = video.videoWidth, vh = video.videoHeight; if (!vw || !vh) return null; return [Q.det, Math.round(Q.det * vh / vw)]; }
function drawDetCanvas(dw, dh) {
  if (detCanvas.width !== dw || detCanvas.height !== dh) { detCanvas.width = dw; detCanvas.height = dh; }
  detCtx.drawImage(video, 0, 0, dw, dh);
}
// уменьшенный кадр: сразу через createImageBitmap, а если браузер не умеет масштабировать — через canvas
let bmpResize = true;
async function grabBitmap(dw, dh) {
  if (bmpResize) {
    try { const b = await createImageBitmap(video, { resizeWidth: dw, resizeHeight: dh, resizeQuality: 'low' }); if (b.width === dw) return b; b.close(); } catch (e) { }
    bmpResize = false;
  }
  drawDetCanvas(dw, dh); return createImageBitmap(detCanvas);
}
let lastTs = 0;
function detInterval() { const base = 1000 / Q.hz; return tracks.length ? base : Math.max(base, 100); }
function pumpDetection(now) {
  if (!stream || video.readyState < 2 || document.hidden) return;
  if (now - wSentAt < detInterval()) return;
  const sz = detSize(); if (!sz) return;
  const ts = Math.max(now, lastTs + 1);
  if (worker && wReady) {
    if (wBusy && now - wSentAt < 1500) return;
    wBusy = true; wSentAt = now; lastTs = ts;
    grabBitmap(sz[0], sz[1]).then(bitmap => { worker.postMessage({ type: 'frame', bitmap, ts }, [bitmap]); }).catch(() => { wBusy = false; });
  } else if (landmarker) {
    wSentAt = now; lastTs = ts; drawDetCanvas(sz[0], sz[1]); const t0 = performance.now();
    const res = landmarker.detectForVideo(detCanvas, ts);
    detCount++; detMs += performance.now() - t0;
    onHands(res.landmarks || []);
  }
}

// One Euro — убирает дрожание в покое, но почти не тормозит быстрые движения
function oneEuro(minCut, beta) {
  let x = null, dx = 0, t = 0;
  const a = (cut, dt) => { const r = 2 * Math.PI * cut * dt; return r / (r + 1); };
  return (v, now) => {
    if (x === null) { x = v; t = now; return v; }
    const dt = Math.max(1e-3, (now - t) / 1000); t = now;
    const d = (v - x) / dt; dx += a(1, dt) * (d - dx);
    x += a(minCut + beta * Math.abs(dx), dt) * (v - x); return x;
  };
}
const tracks = []; let trackSeq = 0;
function newTrack() {
  const f = []; for (let i = 0; i < 21; i++) f.push([oneEuro(1.5, .02), oneEuro(1.5, .02)]);
  const t = { id: trackSeq++, f, pts: null, disp: null, lastSeen: 0, pinchR: 1, curl: 1.3, vel: null, prev: null, prevT: 0,
    fistAt: 0, pointT: 0, vicT: 0, holdT: 0, gest: '' };
  tracks.push(t); return t;
}
function dropTrack(t, throwIt) {
  const g = grabbers.get('h' + t.id);
  if (g) { if (g.held) { if (!throwIt) { g.vx = g.vy = 0; } release(g); } grabbers.delete(g.id); }
  tracks.splice(tracks.indexOf(t), 1);
}
function dropAllTracks() { while (tracks.length) dropTrack(tracks[0], false); }
function toScreen(p) { // нормализованные координаты видео -> экран (object-fit:cover)
  const vw = video.videoWidth || 1, vh = video.videoHeight || 1, s = Math.max(W / vw, H / vh), ox = (W - vw * s) / 2, oy = (H - vh * s) / 2;
  let x = p.x * vw * s + ox; const y = p.y * vh * s + oy; if (mirror) x = W - x; return { x, y };
}
const palmOf = h => ({ x: (h[0].x + h[5].x + h[17].x) / 3, y: (h[0].y + h[5].y + h[17].y) / 3 });
const centerOf = h => ({ x: (h[0].x + h[5].x + h[9].x + h[13].x + h[17].x) / 5, y: (h[0].y + h[5].y + h[9].y + h[13].y + h[17].y) / 5 });
const COLL = [4, 8, 12, 16, 20, -1]; // кончики пальцев + центр ладони (-1) — ими толкаемся

function onHands(rawHands) {
  const now = performance.now();
  const vw = video.videoWidth || 1, vh = video.videoHeight || 1;
  const hands = rawHands.map(l => { const s = l.map(toScreen); return { raw: l, s, palm: palmOf(s) }; });
  // сопоставляем найденные руки с известными по положению ладони
  const pairs = [];
  tracks.forEach((t, ti) => hands.forEach((h, hi) => { if (t.pts) pairs.push({ ti, hi, d: dist(palmOf(t.pts), h.palm) }); }));
  pairs.sort((a, b) => a.d - b.d);
  const tUsed = new Set(), hUsed = new Set(), assign = [];
  for (const lim of [U * 40, U * 90]) // второй проход — для резких движений и редких кадров
    for (const p of pairs) { if (tUsed.has(p.ti) || hUsed.has(p.hi) || p.d > lim) continue; tUsed.add(p.ti); hUsed.add(p.hi); assign.push([tracks[p.ti], hands[p.hi]]); }
  hands.forEach((h, hi) => { if (!hUsed.has(hi) && tracks.length < 4) assign.push([newTrack(), h]); });

  for (const [t, h] of assign) {
    const dtd = t.prevT ? Math.min(.3, (now - t.prevT) / 1000) : 0;
    t.pts = h.s.map((p, i) => ({ x: t.f[i][0](p.x, now), y: t.f[i][1](p.y, now) }));
    if (!t.disp) t.disp = t.pts.map(p => ({ ...p }));
    t.lastSeen = now;
    // жесты считаем в 3D (с глубиной) относительно размера ладони
    const P = i => ({ x: h.raw[i].x * vw, y: h.raw[i].y * vh, z: h.raw[i].z * vw });
    const d3 = (a, b) => Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z);
    const size = d3(P(0), P(9)) || 1;
    const pc = [0, 5, 9, 13, 17].map(P).reduce((a, b) => ({ x: a.x + b.x / 5, y: a.y + b.y / 5, z: a.z + b.z / 5 }), { x: 0, y: 0, z: 0 });
    const tipD = [8, 12, 16, 20].map(k => d3(P(k), pc) / size); // насколько вытянут каждый палец
    const curl = Math.max(...tipD); // самый вытянутый: если хоть один выпрямлен — это не кулак
    // щипок большим с любым пальцем, который не прижат к ладони
    let r = 9, bk = 8; [8, 12, 16, 20].forEach((k, i) => { if (tipD[i] < .55) return; const v = d3(P(4), P(k)) / size; if (v < r) { r = v; bk = k; } });
    t.pinchR += (Math.min(r, 2) - t.pinchR) * .6;
    t.curl += (curl - t.curl) * .6;
    const g = grabber('h' + t.id), hp = t.pts;
    const pinchOn = g.pinch ? t.pinchR < .5 : t.pinchR < .3, fistOn = g.pinch ? t.curl < 1.05 : t.curl < .85;
    const grip = pinchOn || fistOn;
    if (grip && !g.pinch) g.mode = fistOn && !pinchOn ? 'fist' : 'pinch';
    const cen = centerOf(hp);
    let px, py;
    if (g.mode === 'fist') { px = cen.x; py = cen.y; } else { px = (hp[4].x + hp[bk].x) / 2; py = (hp[4].y + hp[bk].y) / 2; }
    updateGrabber(g, px, py, grip, now, g.mode === 'fist' ? U * 20 : U * 14);
    g.palm = palmOf(hp); g.track = t;
    const sz = dist(hp[0], hp[9]) || 1;
    if (t.prev && dtd > 0) t.vel = COLL.map(k => { const a = k < 0 ? cen : hp[k], b = k < 0 ? t.prevCen : t.prev[k]; return { x: (a.x - b.x) / dtd, y: (a.y - b.y) / dtd }; });
    t.prev = hp; t.prevCen = cen; t.prevT = now; t.cen = cen; t.size = sz;
    t.ready = t.pinchR > .6 && t.curl > 1.0; // рука не собирается хватать — можно толкаться
    const palmSpeed = t.vel ? Math.hypot(t.vel[5].x, t.vel[5].y) : 0;

    // ---- жесты-заклинания ----
    const open = !grip && Math.min(...tipD) > .9;
    const point = !grip && tipD[0] > 1.0 && Math.max(tipD[1], tipD[2], tipD[3]) < .6;
    const vic = !grip && tipD[0] > 1.0 && tipD[1] > 1.0 && Math.max(tipD[2], tipD[3]) < .6;
    g.open = open; g.palmSpeed = palmSpeed;
    t.gest = point ? 'point' : vic ? 'vic' : open ? 'open' : (t.curl < .85 ? 'fist' : '');
    if (g.held) t.fistAt = 0;
    else if (t.curl < .85) t.fistAt = now;                         // кулак (пустой) — заряжаем огонь
    if (open && t.fistAt && now - t.fistAt < 500) { castAt('fire', cen.x, cen.y); t.fistAt = 0; } // резко раскрыл
    t.pointT = point ? t.pointT + dtd : Math.min(0, t.pointT + dtd);
    if (t.pointT >= .35) { castAt('bolt', hp[8].x, hp[8].y); t.pointT = -.6; }
    t.vicT = vic ? t.vicT + dtd : Math.min(0, t.vicT + dtd);
    if (t.vicT >= .4) { castAt('ice', (hp[8].x + hp[12].x) / 2, (hp[8].y + hp[12].y) / 2); t.vicT = -1.2; }
    if (open && palmSpeed < U * 40) t.holdT += dtd; else t.holdT = Math.min(0, t.holdT + (open ? 0 : dtd));
    if (t.holdT >= .8) { castAt('shield', cen.x, cen.y); t.holdT = -2.5; }
  }
  // руки, которых давно не видно, убираем; пропала на резком движении — это бросок
  for (const t of [...tracks]) {
    if (t.lastSeen === now) continue;
    const g = grabbers.get('h' + t.id), gone = now - t.lastSeen;
    if (g && g.held && g.speed > U * 80 && gone > 60) dropTrack(t, true);
    else if (gone > 450) dropTrack(t, false);
  }
}

// ======================= хваталки (руки и пальцы по экрану) =======================
const grabbers = new Map();
function grabber(id) {
  let g = grabbers.get(id);
  if (!g) { g = { id, x: 0, y: 0, rx: undefined, ry: undefined, pinch: false, held: null, hist: [], open: false, speed: 0, track: null, gripAt: 0 }; grabbers.set(id, g); }
  return g;
}
function updateGrabber(g, x, y, pinch, now, radius) {
  // скорость — по последним ~120 мс (частота трекинга плавает)
  g.hist.push({ x, y, t: now }); while (g.hist.length > 2 && now - g.hist[0].t > 120) g.hist.shift();
  const h0 = g.hist[0], dt = (now - h0.t) / 1000; g.vx = dt > .01 ? (x - h0.x) / dt : 0; g.vy = dt > .01 ? (y - h0.y) / dt : 0; g.speed = Math.hypot(g.vx, g.vy);
  if (g.rx === undefined || g.id[0] === 'p') { g.rx = x; g.ry = y; }
  g.x = x; g.y = y;
  if (pinch && !g.pinch) g.gripAt = now;
  // хватаем в момент хвата и ещё 0,3 с после — не обязательно попасть идеально
  if (pinch && !g.held && now - g.gripAt < 300 && mode && !paused) {
    let best = null, bd = radius || U * 14;
    for (const e of ents) {
      if (!e.grab || e.heldBy || (mode.canGrab && !mode.canGrab(e))) continue;
      const d = Math.hypot(e.x - x, e.y - y) - e.size; if (d < bd) { bd = d; best = e; }
    }
    if (best) {
      if (best.capturedBy) { best.capturedBy.carry = null; best.capturedBy = null; }
      freeCarry(best);
      best.heldBy = g; best.state = 'held'; best.dizzy = 0; best.frozen = 0; g.held = best; blip(700, .07, 'triangle');
    }
  }
  if (!pinch && g.pinch) { release(g); g.mode = null; }
  g.pinch = pinch;
}
function release(g) {
  const e = g.held; if (!e) return; g.held = null; e.heldBy = null;
  const max = U * 400; let vx = g.vx || 0, vy = g.vy || 0; const s = Math.hypot(vx, vy); if (s > max) { vx *= max / s; vy *= max / s; }
  if (mode && mode.onDrop && mode.onDrop(e, vx, vy, Math.min(s, max))) return;
  if (s > U * 60) { e.state = 'fly'; e.vx = vx; e.vy = vy; blip(400, .12, 'sawtooth', .08); }
  else { e.state = 'walk'; e.squash = 1; blip(300, .06); }
}

// ---- касания (режим без камеры): тап — огонь, долгое удержание — щит ----
cv.addEventListener('pointerdown', e => {
  const g = grabber('p' + e.pointerId), now = performance.now(); g.hist = [];
  g.downAt = now; g.downX = e.clientX; g.downY = e.clientY; g.moved = 0; g.shieldDone = false;
  updateGrabber(g, e.clientX, e.clientY, true, now);
});
cv.addEventListener('pointermove', e => {
  const g = grabbers.get('p' + e.pointerId); if (!g || !g.pinch) return;
  g.moved = Math.max(g.moved, Math.hypot(e.clientX - g.downX, e.clientY - g.downY));
  updateGrabber(g, e.clientX, e.clientY, true, performance.now());
});
const pointerUp = e => {
  const g = grabbers.get('p' + e.pointerId); if (!g) return; const now = performance.now();
  const tap = !g.held && now - g.downAt < 300 && g.moved < U * 5;
  updateGrabber(g, e.clientX, e.clientY, false, now); grabbers.delete(g.id);
  if (tap && !stream) castAt('fire', e.clientX, e.clientY);
};
cv.addEventListener('pointerup', pointerUp); cv.addEventListener('pointercancel', pointerUp);

// ======================= сущности и физика =======================
let ents = [], fx = [], particles = [], banner = null, flash = 0;
function ent(o) {
  const e = Object.assign({ x: 0, y: 0, vx: 0, vy: 0, size: U * 4.5, state: 'walk', t: rnd(0, 10), lift: 0, squash: 0, dizzy: 0, frozen: 0,
    scared: 0, kick: 0, bump: 0, flash: 0, nope: 0, hp: 1, maxHp: 1, grab: true, push: true, heldBy: null, retarget: rnd(1, 3), tx: 0, ty: 0 }, o);
  e.maxHp = e.hp; e.tx = e.x; e.ty = e.y; ents.push(e); return e;
}
function removeEnt(e) { const i = ents.indexOf(e); if (i >= 0) ents.splice(i, 1); if (e.heldBy) { e.heldBy.held = null; e.heldBy = null; } freeCarry(e); }
function freeCarry(e) {
  if (!e.carry) return; const v = e.carry; e.carry = null;
  if (v.state === 'captured') { v.state = 'walk'; v.scared = 1.5; } v.capturedBy = null;
}
function poof(x, y, col, n = 14, k = 1) {
  for (let i = 0; i < n; i++) { const a = rnd(0, 6.28), s = U * rnd(20, 60) * k; particles.push({ x, y, vx: Math.cos(a) * s, vy: Math.sin(a) * s, life: rnd(.5, 1), cs: `rgb(${col})` }); }
  if (particles.length > 240) particles.splice(0, particles.length - 240);
}
function say(text, sub = '', dur = 1.8) { banner = { text, sub, t: dur, d: dur }; }
function moveTo(e, tx, ty, spd, dt) {
  const dx = tx - e.x, dy = ty - e.y, d = Math.hypot(dx, dy);
  if (d > 1) { const s = Math.min(d, spd * dt); e.vx = dx / d * spd; e.vy = dy / d * spd; e.x += dx / d * s; e.y += dy / d * s; } else { e.vx = e.vy = 0; }
  return d;
}
function wander(e, dt, cx, cy, rx, ry, spd) {
  e.retarget -= dt;
  if (e.retarget <= 0) { e.retarget = rnd(2, 5); e.tx = clamp(cx + rnd(-rx, rx), U * 6, W - U * 6); e.ty = clamp(cy + rnd(-ry, ry), U * 8, H - U * 6); }
  moveTo(e, e.tx, e.ty, spd, dt);
}
function hurt(e, n, kind) {
  if (!ents.includes(e)) return;
  if (e.need && e.need !== 'any' && e.need !== kind) { e.nope = .5; return; } // призраку нужно другое заклинание
  if (n <= 0) return;
  e.hp -= n; e.flash = .18; freeCarry(e);
  if (e.hp <= 0) { removeEnt(e); poof(e.x, e.y, e.col, 18); blip(220, .15, 'square', .1); mode && mode.onKill && mode.onKill(e, kind); }
}

// мягкие толчки и резкие удары пальцами/ладонью (и пальцем по экрану)
function handPush(now) {
  const colliders = [];
  for (const t of tracks) {
    if (!t.disp || !t.vel || now - t.lastSeen > 400) continue;
    const g = grabbers.get('h' + t.id), soft = t.ready || !g || !g.pinch;
    COLL.forEach((k, i) => colliders.push({ p: k < 0 ? t.cen : t.disp[k], v: t.vel[i], r: k < 0 ? t.size * .45 : U * 1.6, soft }));
  }
  for (const g of grabbers.values()) if (g.id[0] === 'p' && !g.held) colliders.push({ p: { x: g.x, y: g.y }, v: { x: g.vx || 0, y: g.vy || 0 }, r: U * 3, soft: true });
  for (const c of colliders) {
    const sp = Math.hypot(c.v.x, c.v.y);
    for (const e of ents) {
      if (!e.push || e.state === 'held' || e.state === 'captured' || e.kick > 0) continue;
      let dx = e.x - c.p.x, dy = e.y - c.p.y, d = Math.hypot(dx, dy); const minD = e.size * .75 + c.r;
      if (d >= minD) continue;
      if (d < .5) { const a = rnd(0, 6.28); dx = Math.cos(a); dy = Math.sin(a); d = 1; }
      const nx = dx / d, ny = dy / d;
      if (e.custom) { // мяч: передаём скорость пальца
        e.x += nx * (minD - d); e.y += ny * (minD - d);
        const into = Math.max(0, -(c.v.x * -nx + c.v.y * -ny)) + Math.max(0, c.v.x * nx + c.v.y * ny);
        const mag = Math.max(U * 25, into * 1.15);
        e.vx = nx * mag + c.v.x * .35; e.vy = ny * mag + c.v.y * .35; e.kick = .08;
        if (mag > U * 80) blip(180, .07, 'square', .12);
        continue;
      }
      if (sp > U * 160 && e.state !== 'fly') { // резкий удар — улетает
        const m = Math.min(1, U * 380 / sp); e.state = 'fly'; e.vx = c.v.x * m + nx * U * 30; e.vy = c.v.y * m + ny * U * 30;
        e.squash = 1; e.kick = .35; e.dizzy = 0; freeCarry(e); blip(rnd(260, 340), .09, 'square', .1);
        mode && mode.onKick && mode.onKick(e);
      } else if (c.soft) { // мягко выталкиваем — рукой можно сгонять и загораживать путь
        e.x = clamp(e.x + nx * (minD - d), e.size, W - e.size); e.y = clamp(e.y + ny * (minD - d), e.size, H - e.size);
        if (e.state === 'walk' && e.bump <= 0) { e.bump = .6; e.tx = e.x + nx * U * 25; e.ty = e.y + ny * U * 25; e.retarget = 1.5; }
      }
    }
  }
}

function physics(dt) {
  for (const e of [...ents]) {
    e.t += dt; e.squash = Math.max(0, e.squash - dt * 3); e.scared = Math.max(0, e.scared - dt); e.kick = Math.max(0, e.kick - dt);
    e.bump = Math.max(0, e.bump - dt); e.flash = Math.max(0, e.flash - dt); e.nope = Math.max(0, e.nope - dt); e.frozen = Math.max(0, e.frozen - dt);
    if (e.custom) continue;
    if (e.state === 'held') {
      const g = e.heldBy; if (!g) { e.state = 'walk'; continue; }
      e.x += (g.rx - e.x) * Math.min(1, dt * 30); e.y += (g.ry + e.size * .3 - e.y) * Math.min(1, dt * 30); e.lift = Math.min(1, e.lift + dt * 6); continue;
    }
    if (e.state !== 'captured') e.lift = Math.max(0, e.lift - dt * 5);
    if (e.state === 'fly') {
      e.x += e.vx * dt; e.y += e.vy * dt; const f = Math.pow(e.heavy ? .08 : .15, dt); e.vx *= f; e.vy *= f;
      const r = e.size, sp = Math.hypot(e.vx, e.vy); let hit = false;
      if (e.x < r) { e.x = r; e.vx = Math.abs(e.vx) * .6; hit = true } if (e.x > W - r) { e.x = W - r; e.vx = -Math.abs(e.vx) * .6; hit = true }
      if (e.y < r) { e.y = r; e.vy = Math.abs(e.vy) * .6; hit = true } if (e.y > H - r) { e.y = H - r; e.vy = -Math.abs(e.vy) * .6; hit = true }
      if (hit && sp > U * 80) {
        e.dizzy = Math.max(e.dizzy, e.heavy ? 1 : 2); e.squash = 1; poof(e.x, e.y, [255, 255, 255], 6); blip(150, .1, 'square', .12);
        mode && mode.wallHit && mode.wallHit(e, sp);
      }
      if (!ents.includes(e)) continue;
      mode && mode.flyHit && mode.flyHit(e, sp);
      if (!ents.includes(e)) continue;
      if (sp < U * 15) { e.state = e.dizzy > 0 ? 'dizzy' : 'walk'; e.squash = 1; }
      continue;
    }
    if (e.dizzy > 0) { e.dizzy -= dt; e.state = 'dizzy'; if (e.dizzy <= 0) e.state = 'walk'; }
  }
}
// брошенное тело сбивает врагов: урон обоим, импульс передаётся
function bowling(e, sp) {
  if (sp < U * 80) return;
  for (const o of [...ents]) {
    if (o === e || !o.foe || o.state === 'held' || o.kind === 'ghost' || !ents.includes(o)) continue;
    const d = Math.hypot(o.x - e.x, o.y - e.y); if (d > e.size + o.size) continue;
    o.state = 'fly'; o.vx = e.vx * .7; o.vy = e.vy * .7; o.dizzy = 1.5; e.vx *= .35; e.vy *= .35;
    poof((o.x + e.x) / 2, (o.y + e.y) / 2, [255, 230, 160], 10); blip(120, .12, 'square', .15);
    hurt(o, 1, 'hit'); if (e.foe) hurt(e, 1, 'hit');
    return;
  }
}

// ======================= заклинания =======================
const COSTS = { fire: 30, bolt: 20, ice: 40, shield: 35 };
const SPELL_NAMES = { fire: 'огонь', bolt: 'молния', ice: 'лёд', shield: 'щит' };
let mana = 100, manaFlash = 0;
function castAt(kind, x, y) {
  if (!mode || !mode.magic || paused) return;
  if (mana < COSTS[kind]) { manaFlash = .5; blip(140, .12, 'square', .06); return; }
  mana -= COSTS[kind];
  ({ fire: castFire, bolt: castBolt, ice: castIce, shield: castShield })[kind](x, y);
  mode.onCast && mode.onCast(kind);
}
function castFire(x, y) {
  const r = U * 16; fx.push({ k: 'boom', x, y, r, life: .45, d: .45 }); poof(x, y, [255, 150, 60], 26, 1.3); boomSound();
  for (const e of [...ents]) {
    const d = Math.hypot(e.x - x, e.y - y); if (d > r + e.size || !ents.includes(e)) continue;
    if (e.foe) hurt(e, 2, 'fire');
    if (!ents.includes(e) || e.custom || e.state === 'held') continue;
    const k = 1 - d / (r + e.size), nx = (e.x - x) / (d || 1), ny = (e.y - y) / (d || 1); // взрывная волна
    freeCarry(e); if (e.state === 'captured') e.capturedBy = null;
    e.state = 'fly'; e.vx = nx * U * 230 * k; e.vy = ny * U * 230 * k; e.squash = 1; e.dizzy = Math.max(e.dizzy, 1);
  }
}
function zigzag(x, y) {
  const pts = [], sx = x + rnd(-U * 20, U * 20), n = 9;
  for (let i = 0; i <= n; i++) { const f = i / n; pts.push({ x: sx + (x - sx) * f + (i && i < n ? rnd(-U * 4, U * 4) : 0), y: -10 + (y + 10) * f }); }
  return pts;
}
function castBolt(x, y) {
  let best = null, bd = U * 35;
  for (const e of ents) { if (!e.foe) continue; const d = Math.hypot(e.x - x, e.y - y); if (d < bd) { bd = d; best = e; } }
  const tx = best ? best.x : x, ty = best ? best.y : y;
  fx.push({ k: 'bolt', pts: zigzag(tx, ty), life: .3, d: .3 }); flash = .12;
  blip(60, .4, 'sawtooth', .22); blip(1400, .08, 'square', .07); poof(tx, ty, [255, 240, 120], 12);
  if (best) { freeCarry(best); hurt(best, 3, 'bolt'); }
}
function castIce(x, y) {
  const r = U * 24; fx.push({ k: 'ice', x, y, r, life: .6, d: .6 }); blip(1800, .25, 'sine', .1); poof(x, y, [160, 230, 255], 18);
  for (const e of [...ents]) {
    if (!e.foe || Math.hypot(e.x - x, e.y - y) > r + e.size) continue;
    if (e.kind === 'ghost') { hurt(e, 1, 'ice'); continue; }
    e.frozen = 3.5; freeCarry(e);
  }
}
function castShield(x, y) { fx.push({ k: 'shield', x, y, r: U * 15, life: 5, d: 5 }); blip(500, .3, 'triangle', .14); }
function shields() { return fx.filter(f => f.k === 'shield'); }

// ======================= режимы =======================
const COLORS = [[255, 120, 90], [90, 180, 255], [140, 220, 110], [255, 200, 70], [200, 130, 255], [255, 140, 190]];
let mode = null, modeId = null, paused = true, touchOnly = false;
function villager(x, y) { return ent({ kind: 'villager', x, y, col: pick(COLORS), size: U * rnd(4, 5) }); }
function best(id, v) { let b = 0; try { b = +localStorage.getItem('zs-best-' + id) || 0; if (v > b) localStorage.setItem('zs-best-' + id, v); } catch (e) { } return Math.max(b, v); }
function gameOver(title, text, id, value) {
  const b = best(id, value);
  $('overTitle').textContent = title; $('overText').textContent = text + (b > value ? ' · рекорд: ' + b : value > 0 ? ' · новый рекорд!' : '');
  $('over').hidden = false; blip(330, .3, 'triangle', .15);
}

const MODES = {};

// ---- Деревня: спокойная песочница ----
MODES.village = {
  title: 'Деревня', magic: false,
  start() { this.score = 0; this.queue = 0; this.layout(); for (let i = 0; i < 5; i++) this.spawn(true); },
  layout() { this.house = { x: W - U * 16, y: H - U * 18, r: U * 11 }; },
  spawn(inside) {
    const side = Math.floor(rnd(0, 4));
    const x = inside ? rnd(W * .15, W * .7) : side === 0 ? -20 : side === 1 ? W + 20 : rnd(0, W);
    const y = inside ? rnd(H * .2, H * .8) : side === 2 ? -20 : side === 3 ? H + 20 : rnd(0, H);
    const v = villager(x, y); v.tx = rnd(W * .15, W * .7); v.ty = rnd(H * .2, H * .8);
  },
  hud() { return '🏠 ' + this.score; },
  deliver(e) { this.score++; poof(this.house.x, this.house.y - U * 4, e.col, 22); removeEnt(e); this.queue++; blip(880, .15, 'sine', .2); setTimeout(() => blip(1320, .15, 'sine', .15), 110); },
  inHouse(e) { return Math.hypot(e.x - this.house.x, e.y - this.house.y) < this.house.r; },
  onDrop(e, vx, vy, s) { if (this.inHouse(e) && s < U * 120) { this.deliver(e); return true; } },
  flyHit(e, sp) { if (this.inHouse(e) && sp < U * 250) this.deliver(e); },
  step(dt) {
    for (const g of grabbers.values()) if (g.open && g.palm && g.palmSpeed > U * 90) scare(g.palm, U * 30);
    for (const e of ents) if (e.state === 'walk') wander(e, dt, W * .45, H * .5, W * .4, H * .38, U * (e.scared > 0 ? 32 : 7));
    if (this.queue > 0 && ents.length < 7) { this.queue--; setTimeout(() => modeId === 'village' && this.spawn(false), 900); }
  },
  draw(t) { drawHouse(this.house, t, true); },
};
function scare(p, r) {
  for (const c of ents) {
    if (c.state !== 'walk' || c.foe) continue; const dx = c.x - p.x, dy = c.y - p.y, d = Math.hypot(dx, dy) || 1;
    if (d < r) { if (c.scared <= 0) blip(rnd(1000, 1300), .05, 'square', .05); c.scared = 1.2; c.tx = c.x + dx / d * U * 35; c.ty = c.y + dy / d * U * 35; c.retarget = 1.2; }
  }
}

// ---- Осада: деревня + защита + магия ----
const FOES = {
  goblin: { col: [110, 175, 80], size: 4.2, hp: 2, spd: 9 },
  runner: { col: [225, 95, 70], size: 3.4, hp: 1, spd: 16 },
  brute: { col: [125, 110, 165], size: 6, hp: 5, spd: 5.5, heavy: true },
};
MODES.siege = {
  title: 'Осада', magic: true, regen: 9,
  start() {
    this.wave = 0; this.kills = 0; this.lost = 0; this.toSpawn = 0; this.spawnT = 0; this.breakT = 2.5; this.over = false; mana = 100;
    this.layout(true);
    for (let i = 0; i < 6; i++) villager(this.cx + rnd(-W * .12, W * .12), this.cy + rnd(-H * .15, H * .15));
    say('Защити деревню!', 'хватай гоблинов, швыряй, колдуй', 2.5);
  },
  layout(reset) {
    this.cx = W / 2; this.cy = H * .55;
    const hs = [{ x: W * .4, y: H * .66 }, { x: W * .6, y: H * .44 }];
    if (reset || !this.houses) this.houses = hs.map(p => ({ ...p, r: U * 10, hp: 10, max: 10, inside: [] }));
    else this.houses.forEach((h, i) => { h.x = hs[i].x; h.y = hs[i].y; h.r = U * 10; });
  },
  villagersLeft() { return ents.filter(e => e.kind === 'villager').length + this.houses.reduce((a, h) => a + (h.hp > 0 ? h.inside.length : 0), 0); },
  hud() { return '🌊 ' + this.wave + ' · 👥 ' + this.villagersLeft() + ' · ☠ ' + this.kills; },
  canGrab(e) { return e.kind !== 'villager' || e.state !== 'hidden'; },
  houseAt(e) { return this.houses.find(h => h.hp > 0 && Math.hypot(e.x - h.x, e.y - h.y) < h.r); },
  hide(e, h) { // житель прячется в домик на 12 с
    removeEnt(e); h.inside.push({ col: e.col, size: e.size, t: 12 }); poof(h.x, h.y - U * 3, e.col, 12); blip(880, .12, 'sine', .15);
  },
  onDrop(e, vx, vy, s) {
    if (e.kind === 'villager' && s < U * 150) { const h = this.houseAt(e); if (h) { this.hide(e, h); return true; } }
  },
  flyHit(e, sp) {
    bowling(e, sp);
    if (e.kind === 'villager' && sp < U * 220 && ents.includes(e)) { const h = this.houseAt(e); if (h) this.hide(e, h); }
  },
  wallHit(e, sp) { if (e.foe) hurt(e, 1, 'hit'); },
  onKill() { this.kills++; mana = Math.min(100, mana + 4); },
  spawnFoe() {
    const n = this.wave, r = Math.random();
    const type = n >= 4 && r < .18 ? 'brute' : n >= 2 && r < .42 ? 'runner' : 'goblin', F = FOES[type];
    const left = Math.random() < .5;
    ent({ kind: type, foe: true, x: left ? -U * 6 : W + U * 6, y: rnd(H * .15, H * .88), col: F.col, size: U * F.size, hp: F.hp, spd: U * F.spd * (1 + n * .04), heavy: !!F.heavy, atk: 1 });
  },
  step(dt) {
    if (this.over) return;
    // волны
    if (this.breakT > 0) { this.breakT -= dt; if (this.breakT <= 0) { this.wave++; this.toSpawn = 3 + this.wave * 2; this.spawnT = 0; say('Волна ' + this.wave); } }
    else if (this.toSpawn > 0) { this.spawnT -= dt; if (this.spawnT <= 0) { this.spawnFoe(); this.toSpawn--; this.spawnT = Math.max(.5, 1.7 - this.wave * .1); } }
    else if (!ents.some(e => e.foe)) { this.breakT = 4; mana = 100; say('Волна ' + this.wave + ' отбита!', 'мана восстановлена'); blip(660, .2, 'sine', .2); setTimeout(() => blip(990, .25, 'sine', .2), 150); }
    // домики выпускают спрятавшихся
    for (const h of this.houses) for (const v of [...h.inside]) {
      v.t -= dt; if (v.t <= 0 && h.hp > 0) { h.inside.splice(h.inside.indexOf(v), 1); const e = villager(h.x + rnd(-U * 4, U * 4), h.y + h.r * .6); e.col = v.col; e.size = v.size; e.squash = 1; }
    }
    const foes = ents.filter(e => e.foe), vill = ents.filter(e => e.kind === 'villager');
    const sh = shields();
    // жители
    for (const v of vill) {
      if (v.state === 'captured') {
        const c = v.capturedBy;
        if (!c || !ents.includes(c) || c.carry !== v) { v.state = 'walk'; v.capturedBy = null; v.scared = 1.5; continue; }
        v.x = c.x + c.size * .5; v.y = c.y - c.size * .4; v.lift = .7; continue;
      }
      if (v.state !== 'walk') continue;
      let near = null, nd = U * 30;
      for (const f of foes) { const d = Math.hypot(f.x - v.x, f.y - v.y); if (d < nd && f.state === 'walk' && !f.frozen) { nd = d; near = f; } }
      if (near) { const dx = v.x - near.x, dy = v.y - near.y, d = Math.hypot(dx, dy) || 1; v.scared = .5; moveTo(v, clamp(v.x + dx / d * U * 20, U * 5, W - U * 5), clamp(v.y + dy / d * U * 20, U * 8, H - U * 5), U * 13, dt); }
      else wander(v, dt, this.cx, this.cy, W * .18, H * .22, U * 6);
    }
    // враги
    for (const f of foes) {
      if (f.carry && f.carry.state !== 'captured') f.carry = null; // жителя выбили взрывом или отобрали
      if (f.carry && (f.state !== 'walk' || f.frozen > 0)) freeCarry(f);
      if (f.state !== 'walk' || f.frozen > 0) continue;
      const spd = f.spd;
      if (f.carry) { // тащит жителя за край
        const ex = f.x < W / 2 ? -U * 8 : W + U * 8; moveTo(f, ex, f.y, spd * .6, dt);
        if (f.x < -U * 6 || f.x > W + U * 6) { const v = f.carry; f.carry = null; removeEnt(v); removeEnt(f); this.lost++; blip(200, .4, 'sawtooth', .12); say('Жителя утащили!', '', 1.2); }
        continue;
      }
      let target = null, td = 1e9;
      for (const v of vill) { if (v.state === 'held' || v.state === 'captured') continue; const d = Math.hypot(v.x - f.x, v.y - f.y); if (d < td) { td = d; target = v; } }
      if (target) {
        if (td < f.size + target.size * .8) { target.state = 'captured'; target.capturedBy = f; f.carry = target; blip(500, .1, 'sawtooth', .1); }
        else moveTo(f, target.x, target.y, spd, dt);
      } else { // жителей снаружи нет — ломаем домики
        let h = null, hd = 1e9; for (const x of this.houses) { if (x.hp <= 0) continue; const d = Math.hypot(x.x - f.x, x.y - f.y); if (d < hd) { hd = d; h = x; } }
        if (h) {
          if (hd < h.r + f.size * .5) {
            f.atk -= dt; if (f.atk <= 0) {
              f.atk = 1; h.hp -= f.heavy ? 2 : 1; h.shake = .3; blip(110, .1, 'square', .12);
              if (h.hp <= 0) { this.lost += h.inside.length; h.inside = []; poof(h.x, h.y, [150, 120, 100], 30); boomSound(); say('Домик разрушен!', '', 1.3); }
            }
          } else moveTo(f, h.x, h.y, spd, dt);
        } else wander(f, dt, this.cx, this.cy, W * .2, H * .2, spd);
      }
    }
    // враги не налезают друг на друга и не проходят сквозь щиты
    for (let i = 0; i < foes.length; i++) {
      const a = foes[i]; if (a.state !== 'walk') continue;
      for (let j = i + 1; j < foes.length; j++) {
        const b = foes[j]; if (b.state !== 'walk') continue; const dx = b.x - a.x, dy = b.y - a.y, d = Math.hypot(dx, dy) || 1, m = (a.size + b.size) * .8;
        if (d < m) { const p = (m - d) / 2; a.x -= dx / d * p; a.y -= dy / d * p; b.x += dx / d * p; b.y += dy / d * p; }
      }
      for (const s of sh) { const dx = a.x - s.x, dy = a.y - s.y, d = Math.hypot(dx, dy) || 1, m = s.r + a.size; if (d < m) { a.x = s.x + dx / d * m; a.y = s.y + dy / d * m; } }
    }
    for (const h of this.houses) h.shake = Math.max(0, (h.shake || 0) - dt);
    if (this.villagersLeft() === 0) {
      this.over = true;
      gameOver('Деревня пала', 'Волна ' + this.wave + ', врагов побеждено: ' + this.kills, 'siege', this.kills);
    }
  },
  draw(t) {
    for (const h of this.houses) {
      if (h.hp <= 0) { drawRuins(h); continue; }
      const sx = h.shake ? rnd(-2, 2) : 0;
      drawHouse({ x: h.x + sx, y: h.y, r: h.r }, t, false);
      const w = h.r * 1.4, y = h.y + h.r * .75;
      ctx.fillStyle = 'rgba(0,0,0,.5)'; ctx.fillRect(h.x - w / 2, y, w, 5);
      ctx.fillStyle = h.hp > 4 ? '#7bd66a' : '#ff7a5a'; ctx.fillRect(h.x - w / 2, y, w * h.hp / h.max, 5);
      if (h.inside.length) { ctx.font = `bold ${U * 3.4}px system-ui,sans-serif`; ctx.textAlign = 'center'; ctx.fillStyle = '#fff'; ctx.fillText('👥' + h.inside.length, h.x, h.y - h.r * .95); }
    }
  },
};

// ---- Магия: тир с призраками, учит жестам ----
const GHOSTS = { fire: '#ff8a3d', bolt: '#ffe14d', ice: '#6fe3ff', shield: '#b48cff', any: '#ffffff' };
const GHOST_ICON = { fire: '🔥', bolt: '⚡', ice: '❄', shield: '🛡', any: '✨' };
MODES.magic = {
  title: 'Магия', magic: true, regen: 30,
  start() { this.time = 60; this.score = 0; this.combo = 0; this.comboT = 0; this.spawnT = .5; this.el = 0; this.over = false; mana = 100; say('Магия', touchOnly ? 'тап — огонь, удержание — щит' : 'цвет призрака = нужное заклинание', 2.5); },
  hud() { return '⏱ ' + Math.ceil(this.time) + ' · ✨ ' + this.score + (this.combo > 1 ? ' ×' + this.combo : ''); },
  onKill() { this.combo = Math.min(9, this.combo + 1); this.comboT = 2.5; this.score += this.combo; },
  step(dt) {
    if (this.over) return;
    this.time -= dt; this.el += dt;
    if (this.time <= 0) { this.over = true; gameOver('Время вышло', 'Очки: ' + this.score, 'magic', this.score); return; }
    this.comboT -= dt; if (this.comboT <= 0) this.combo = 0;
    this.spawnT -= dt;
    if (this.spawnT <= 0) {
      this.spawnT = Math.max(.7, 1.8 - this.el * .02);
      const kinds = touchOnly ? ['fire', 'fire', 'shield', 'any'] : ['fire', 'bolt', 'ice', 'shield', 'any', 'bolt', 'fire'];
      const need = pick(kinds), left = Math.random() < .5;
      ent({ kind: 'ghost', foe: true, need, custom: true, grab: false, push: false, x: left ? -U * 6 : W + U * 6, y: rnd(H * .2, H * .72), by: 0, vx: (left ? 1 : -1) * U * rnd(6, 10) * (1 + this.el / 90), size: U * 4.5, col: [255, 255, 255] }).by = 0;
    }
    const sh = shields();
    for (const e of [...ents]) {
      if (e.kind !== 'ghost') continue;
      if (!e.by) e.by = e.y;
      const slow = e.frozen > 0 ? .25 : 1;
      e.x += e.vx * dt * slow; e.y = e.by + Math.sin(e.t * 2) * U * 5;
      for (const s of sh) if (Math.hypot(e.x - s.x, e.y - s.y) < s.r + e.size) hurt(e, 1, 'shield');
      if (!ents.includes(e)) continue;
      if ((e.vx > 0 && e.x > W + U * 8) || (e.vx < 0 && e.x < -U * 8)) { removeEnt(e); this.combo = 0; }
    }
  },
  draw() { },
};

// ---- Футбол: мяч пальцами в ворота мимо вратаря ----
MODES.football = {
  title: 'Футбол', magic: false,
  start() { this.time = 60; this.goals = 0; this.over = false; this.resetT = 0; this.layout(); this.ball = ent({ kind: 'ball', custom: true, grab: false, x: W * .3, y: H / 2, size: U * 4, rot: 0 }); this.keeper = ent({ kind: 'keeper', custom: true, grab: false, push: false, x: this.gx - U * 8, y: H / 2, size: U * 5.5, col: [255, 160, 60] }); say('Футбол', 'бей мяч пальцами в ворота', 2); },
  layout() { this.gx = W - U * 3; this.gh = H * .42; if (this.keeper) this.keeper.x = this.gx - U * 8; },
  hud() { return '⚽ ' + this.goals + ' · ⏱ ' + Math.ceil(this.time); },
  resetBall() { const b = this.ball; b.x = rnd(W * .15, W * .4); b.y = rnd(H * .25, H * .75); b.vx = b.vy = 0; b.squash = 1; },
  step(dt) {
    if (this.over) return;
    this.time -= dt;
    if (this.time <= 0) { this.over = true; gameOver('Финальный свисток', 'Голов: ' + this.goals, 'football', this.goals); return; }
    const b = this.ball, k = this.keeper, top = H / 2 - this.gh / 2, bot = H / 2 + this.gh / 2;
    if (this.resetT > 0) { this.resetT -= dt; if (this.resetT <= 0) this.resetBall(); return; }
    // вратарь следит за мячом, с каждым голом шустрее
    const ty = clamp(b.y, top + k.size, bot - k.size);
    const ks = U * (16 + this.goals * 2.5) * (b.vx > 0 ? 1 : .5);
    k.y += clamp(ty - k.y, -ks * dt, ks * dt); k.vx = 0; k.vy = 1;
    // мяч
    b.x += b.vx * dt; b.y += b.vy * dt; const f = Math.pow(.45, dt); b.vx *= f; b.vy *= f;
    const sp = Math.hypot(b.vx, b.vy); b.rot += sp * dt / b.size;
    const r = b.size;
    if (b.y < r) { b.y = r; b.vy = Math.abs(b.vy) * .8; } if (b.y > H - r) { b.y = H - r; b.vy = -Math.abs(b.vy) * .8; }
    if (b.x < r) { b.x = r; b.vx = Math.abs(b.vx) * .8; }
    if (b.x > this.gx - r) {
      if (b.y > top && b.y < bot) { // ГОЛ
        this.goals++; this.resetT = 1; b.vx = b.vy = 0; say('ГОЛ!', '', 1.2); poof(this.gx, b.y, [255, 220, 90], 30, 1.3); poof(this.gx, b.y, [120, 200, 255], 20, 1.3);
        blip(660, .15, 'sine', .2); setTimeout(() => blip(880, .15, 'sine', .2), 120); setTimeout(() => blip(1320, .25, 'sine', .2), 240); return;
      }
      b.x = this.gx - r; b.vx = -Math.abs(b.vx) * .8;
    }
    // отскок от вратаря
    const dx = b.x - k.x, dy = b.y - k.y, d = Math.hypot(dx, dy) || 1, m = b.size + k.size;
    if (d < m) {
      const nx = dx / d, ny = dy / d; b.x = k.x + nx * m; b.y = k.y + ny * m;
      const dot = b.vx * nx + b.vy * ny; if (dot < 0) { b.vx -= 2 * dot * nx; b.vy -= 2 * dot * ny; b.vx *= .8; b.vy *= .8; }
      if (Math.abs(dot) > U * 30) { blip(240, .08, 'square', .1); k.squash = 1; }
    }
  },
  draw() {
    const top = H / 2 - this.gh / 2, bot = H / 2 + this.gh / 2, gx = this.gx;
    ctx.fillStyle = 'rgba(255,255,255,.12)'; ctx.fillRect(gx, top, W - gx, this.gh);
    ctx.strokeStyle = 'rgba(255,255,255,.35)'; ctx.lineWidth = 1; ctx.beginPath();
    for (let y = top; y <= bot; y += U * 2.5) { ctx.moveTo(gx, y); ctx.lineTo(W, y); } ctx.stroke();
    ctx.strokeStyle = '#fff'; ctx.lineWidth = U * .9; ctx.lineCap = 'round'; ctx.beginPath();
    ctx.moveTo(W, top); ctx.lineTo(gx, top); ctx.lineTo(gx, bot); ctx.lineTo(W, bot); ctx.stroke();
    ctx.strokeStyle = 'rgba(255,255,255,.25)'; ctx.lineWidth = 2; ctx.setLineDash([10, 10]); ctx.beginPath(); ctx.arc(gx, H / 2, this.gh * .85, Math.PI * .5, Math.PI * 1.5); ctx.stroke(); ctx.setLineDash([]);
  },
};

// ======================= отрисовка =======================
function sprite(w, h, fn) { const k = Math.max(1, DPR), c = document.createElement('canvas'); c.width = Math.ceil(w * k); c.height = Math.ceil(h * k); const x = c.getContext('2d'); x.scale(k, k); fn(x); return c; }
const sprCache = new Map();
function cached(key, w, h, fn) { const k = key + '|' + DPR; let s = sprCache.get(k); if (!s) { s = sprite(w, h, fn); sprCache.set(k, s); } return s; }

function drawTable() {
  if (!tableSpr) tableSpr = sprite(W, H, x => {
    const gr = x.createLinearGradient(0, 0, W, H); gr.addColorStop(0, '#8a5a3a'); gr.addColorStop(1, '#5c3a24'); x.fillStyle = gr; x.fillRect(0, 0, W, H);
    x.strokeStyle = 'rgba(0,0,0,.08)'; x.lineWidth = 2; for (let y = 20; y < H; y += 46) { x.beginPath(); x.moveTo(0, y); x.bezierCurveTo(W * .3, y + 8, W * .7, y - 8, W, y + 4); x.stroke(); }
  });
  ctx.drawImage(tableSpr, 0, 0, W, H);
}
function drawHouse(h, t, ring) {
  const r = h.r, S = r * 2 + 8, o = S / 2;
  if (ring) {
    const rs = cached('ring' + Math.round(r), S, S, x => { x.strokeStyle = 'rgb(255,220,140)'; x.lineWidth = 3; x.setLineDash([8, 8]); x.beginPath(); x.arc(o, o, r, 0, 7); x.stroke(); });
    ctx.globalAlpha = .35 + .2 * Math.sin(t * 3); ctx.drawImage(rs, h.x - o, h.y - o, S, S); ctx.globalAlpha = 1;
  }
  const hs = cached('house' + Math.round(r), S, S, x => {
    x.translate(o, o);
    x.fillStyle = 'rgba(0,0,0,.25)'; x.beginPath(); x.ellipse(0, r * .55, r * .9, r * .25, 0, 0, 7); x.fill();
    const w = r * .9, hh = r * .6;
    x.fillStyle = '#f4e2c4'; x.fillRect(-w / 2, -hh * .2, w, hh * .75);
    x.fillStyle = '#d4563a'; x.beginPath(); x.moveTo(-w * .62, -hh * .15); x.lineTo(0, -hh * .95); x.lineTo(w * .62, -hh * .15); x.closePath(); x.fill();
    x.fillStyle = '#6b3f22'; x.fillRect(-w * .12, hh * .12, w * .24, hh * .43);
    x.fillStyle = '#ffe28a'; x.fillRect(w * .18, 0, w * .18, w * .16);
  });
  ctx.drawImage(hs, h.x - o, h.y - o, S, S);
}
function drawRuins(h) {
  const r = h.r; ctx.fillStyle = 'rgba(0,0,0,.3)'; ctx.beginPath(); ctx.ellipse(h.x, h.y + r * .5, r * .8, r * .22, 0, 0, 7); ctx.fill();
  ctx.fillStyle = '#6d6058'; for (let i = 0; i < 5; i++) { ctx.fillRect(h.x - r * .5 + i * r * .22, h.y + r * .15 - (i % 2) * r * .15, r * .2, r * .3); }
}
function bodySprite(c) {
  const s = c.size, p = Math.ceil(s * 1.1), col = c.col;
  return cached('body' + col + '|' + Math.round(s * 4), p * 2, p * 2, x => {
    const gr = x.createRadialGradient(p - s * .3, p - s * .35, s * .1, p, p, s * 1.1);
    gr.addColorStop(0, `rgb(${col.map(v => Math.min(255, v + 70))})`); gr.addColorStop(1, `rgb(${col.map(v => v * .7 | 0)})`);
    x.fillStyle = gr; x.beginPath(); x.ellipse(p, p, s, s * .95, 0, 0, 7); x.fill();
  });
}
function starSpr() {
  return cached('star', 32, 32, x => { x.fillStyle = '#ffe066'; x.beginPath(); for (let i = 0; i < 10; i++) { const a = -Math.PI / 2 + i * Math.PI / 5, r = i % 2 ? 6 : 15; x.lineTo(16 + Math.cos(a) * r, 16 + Math.sin(a) * r); } x.closePath(); x.fill(); });
}
function drawBlob(c) {
  const { x, y, size: s, col } = c, frozen = c.frozen > 0, lift = c.lift * s * 1.2;
  const moving = c.state === 'walk' && !frozen && Math.abs(c.vx) + Math.abs(c.vy) > 1;
  const bob = moving ? Math.abs(Math.sin(c.t * 12)) * s * .12 : 0, sq = 1 + c.squash * .25 * Math.sin(c.squash * 12);
  ctx.fillStyle = 'rgba(0,0,0,' + (.35 - c.lift * .15) + ')'; ctx.beginPath(); ctx.ellipse(x, y + s * .85, s * (.85 + c.lift * .3), s * .28, 0, 0, 7); ctx.fill();
  const by = y - lift - bob, p = Math.ceil(s * 1.1);
  ctx.strokeStyle = `rgb(${col.map(v => v * .55 | 0)})`; ctx.lineWidth = s * .18; ctx.lineCap = 'round';
  const leg = frozen ? 0 : c.state === 'held' || c.state === 'captured' ? Math.sin(c.t * 25) * s * .3 : moving ? Math.sin(c.t * 12) * s * .2 : 0;
  ctx.beginPath(); ctx.moveTo(x - s * .35, by + s * .5); ctx.lineTo(x - s * .35 + leg, by + s * .95); ctx.moveTo(x + s * .35, by + s * .5); ctx.lineTo(x + s * .35 - leg, by + s * .95); ctx.stroke();
  if (c.foe) { // рожки
    ctx.fillStyle = `rgb(${col.map(v => v * .45 | 0)})`; ctx.beginPath();
    for (const sg of [-1, 1]) { ctx.moveTo(x + sg * s * .55, by - s * .55); ctx.lineTo(x + sg * s * .8, by - s * 1.15); ctx.lineTo(x + sg * s * .2, by - s * .8); } ctx.fill();
  }
  ctx.drawImage(bodySprite(c), x - p / sq, by - p * sq, p * 2 / sq, p * 2 * sq);
  if (c.flash > 0) { ctx.globalAlpha = Math.min(1, c.flash * 5); ctx.fillStyle = '#fff'; ctx.beginPath(); ctx.ellipse(x, by, s / sq, s * sq * .95, 0, 0, 7); ctx.fill(); ctx.globalAlpha = 1; }
  const look = Math.hypot(c.vx, c.vy) > 1 ? { x: c.vx / Math.hypot(c.vx, c.vy), y: c.vy / Math.hypot(c.vx, c.vy) } : { x: 0, y: 0 };
  const worried = c.state === 'held' || c.state === 'captured' || c.scared > 0;
  for (const sgn of [-1, 1]) {
    const ex = x + sgn * s * .33, ey = by - s * .15;
    ctx.fillStyle = '#fff'; ctx.beginPath(); ctx.ellipse(ex, ey, s * (c.foe ? .2 : .24), worried && !c.foe ? s * .3 : s * (c.foe ? .2 : .26), 0, 0, 7); ctx.fill();
    if (c.state === 'dizzy') { ctx.lineWidth = s * .06; ctx.strokeStyle = '#1b1b1b'; ctx.beginPath(); ctx.moveTo(ex - s * .1, ey - s * .1); ctx.lineTo(ex + s * .1, ey + s * .1); ctx.moveTo(ex + s * .1, ey - s * .1); ctx.lineTo(ex - s * .1, ey + s * .1); ctx.stroke(); }
    else { ctx.fillStyle = c.foe ? '#c0141b' : '#1b1b1b'; ctx.beginPath(); ctx.arc(ex + look.x * s * .07, ey + look.y * s * .07, s * (c.foe ? .09 : .11), 0, 7); ctx.fill(); }
    if (c.foe) { ctx.strokeStyle = '#1b1b1b'; ctx.lineWidth = s * .09; ctx.beginPath(); ctx.moveTo(ex - sgn * s * .2, ey - s * .32); ctx.lineTo(ex + sgn * s * .17, ey - s * .17); ctx.stroke(); }
  }
  ctx.strokeStyle = '#1b1b1b'; ctx.lineWidth = s * .07; ctx.beginPath();
  if (c.foe) { ctx.moveTo(x - s * .25, by + s * .32); for (let i = 1; i <= 4; i++) ctx.lineTo(x - s * .25 + i * s * .125, by + s * (i % 2 ? .24 : .32)); ctx.stroke(); }
  else if (worried) { ctx.ellipse(x, by + s * .35, s * .12, s * .15, 0, 0, 7); ctx.stroke(); }
  else { ctx.arc(x, by + s * .22, s * .2, .2 * Math.PI, .8 * Math.PI); ctx.stroke(); }
  if (c.kind === 'keeper') { ctx.fillStyle = '#fff'; for (const sg of [-1, 1]) { ctx.beginPath(); ctx.arc(x + sg * s * 1.05, by, s * .3, 0, 7); ctx.fill(); } }
  if (frozen) { ctx.globalAlpha = .45; ctx.fillStyle = '#9ee8ff'; ctx.beginPath(); ctx.ellipse(x, by, s * 1.08, s * 1.05, 0, 0, 7); ctx.fill(); ctx.globalAlpha = 1; }
  if (c.state === 'dizzy') { const st = starSpr(), z = s * .6; for (let i = 0; i < 3; i++) { const a = c.t * 4 + i * 2.09; ctx.drawImage(st, x + Math.cos(a) * s * .9 - z / 2, by - s * 1.3 + Math.sin(a) * s * .25 - z / 2, z, z); } }
  if (c.scared > 0 && c.state === 'walk' && !c.foe) { ctx.fillStyle = '#fff'; ctx.font = `bold ${s * .8}px sans-serif`; ctx.textAlign = 'center'; ctx.fillText('!', x, by - s * 1.25); }
  if (c.foe && c.hp < c.maxHp) { const w = s * 1.6; ctx.fillStyle = 'rgba(0,0,0,.55)'; ctx.fillRect(x - w / 2, by - s * 1.45, w, 4); ctx.fillStyle = '#ff6a4d'; ctx.fillRect(x - w / 2, by - s * 1.45, w * c.hp / c.maxHp, 4); }
}
function drawGhost(e) {
  const col = GHOSTS[e.need];
  const spr = cached('ghost' + e.need, 64, 92, x => {
    x.font = '20px sans-serif'; x.textAlign = 'center'; x.textBaseline = 'middle'; x.fillText(GHOST_ICON[e.need], 32, 12);
    x.translate(0, 22); x.fillStyle = col; x.globalAlpha = .9; x.beginPath(); x.arc(32, 28, 26, Math.PI, 0); x.lineTo(58, 62);
    for (let i = 0; i < 4; i++) x.quadraticCurveTo(58 - 6.5 - 13 * i, i % 2 ? 70 : 54, 58 - 13 * (i + 1), 62);
    x.closePath(); x.fill(); x.globalAlpha = 1; x.strokeStyle = 'rgba(255,255,255,.8)'; x.lineWidth = 2; x.stroke();
    x.fillStyle = '#1b1b1b'; x.beginPath(); x.ellipse(22, 28, 5, 7, 0, 0, 7); x.ellipse(42, 28, 5, 7, 0, 0, 7); x.fill();
  });
  const s = e.size, w = s * 2.2, h = w * 92 / 64, sx = e.nope > 0 ? Math.sin(e.nope * 60) * U : 0;
  ctx.globalAlpha = e.frozen > 0 ? .6 : 1; ctx.drawImage(spr, e.x - w / 2 + sx, e.y - h * .6, w, h); ctx.globalAlpha = 1;
  if (e.nope > 0) { ctx.strokeStyle = '#ff5a4d'; ctx.lineWidth = 3; ctx.beginPath(); const z = s * .5; ctx.moveTo(e.x - z, e.y - z); ctx.lineTo(e.x + z, e.y + z); ctx.moveTo(e.x + z, e.y - z); ctx.lineTo(e.x - z, e.y + z); ctx.stroke(); }
}
function drawBall(b) {
  const s = b.size;
  ctx.fillStyle = 'rgba(0,0,0,.3)'; ctx.beginPath(); ctx.ellipse(b.x, b.y + s * .9, s * .9, s * .3, 0, 0, 7); ctx.fill();
  const spr = cached('ball' + Math.round(s * 4), s * 2 + 2, s * 2 + 2, x => {
    const o = s + 1, gr = x.createRadialGradient(o - s * .3, o - s * .3, s * .1, o, o, s); gr.addColorStop(0, '#fff'); gr.addColorStop(1, '#c9c9c9');
    x.fillStyle = gr; x.beginPath(); x.arc(o, o, s, 0, 7); x.fill();
    x.fillStyle = '#222'; x.beginPath(); for (let i = 0; i < 5; i++) { const a = i * 1.2566 - 1.57; x.lineTo(o + Math.cos(a) * s * .38, o + Math.sin(a) * s * .38); } x.fill();
    for (let i = 0; i < 5; i++) { const a = i * 1.2566 + 1.57; x.beginPath(); x.arc(o + Math.cos(a) * s * .9, o + Math.sin(a) * s * .9, s * .22, 0, 7); x.fill(); }
  });
  ctx.save(); ctx.translate(b.x, b.y); ctx.rotate(b.rot || 0); ctx.drawImage(spr, -s - 1, -s - 1, s * 2 + 2, s * 2 + 2); ctx.restore();
}
function drawFx() {
  for (const f of fx) {
    const p = 1 - f.life / f.d;
    if (f.k === 'boom') {
      ctx.globalAlpha = Math.max(0, f.life / f.d); ctx.fillStyle = 'rgba(255,140,40,.45)'; ctx.beginPath(); ctx.arc(f.x, f.y, f.r * (.4 + .6 * p), 0, 7); ctx.fill();
      ctx.strokeStyle = '#ffcf6b'; ctx.lineWidth = U * 1.4; ctx.beginPath(); ctx.arc(f.x, f.y, f.r * (.5 + .7 * p), 0, 7); ctx.stroke(); ctx.globalAlpha = 1;
    } else if (f.k === 'bolt') {
      ctx.globalAlpha = Math.max(0, f.life / f.d); ctx.lineJoin = 'round';
      for (const [w, c] of [[U * 2.2, 'rgba(255,230,90,.45)'], [U * .7, '#fff']]) { ctx.strokeStyle = c; ctx.lineWidth = w; ctx.beginPath(); f.pts.forEach((q, i) => i ? ctx.lineTo(q.x, q.y) : ctx.moveTo(q.x, q.y)); ctx.stroke(); }
      ctx.globalAlpha = 1;
    } else if (f.k === 'ice') {
      ctx.globalAlpha = Math.max(0, f.life / f.d); ctx.fillStyle = 'rgba(140,220,255,.25)'; ctx.beginPath(); ctx.arc(f.x, f.y, f.r * (.3 + .7 * p), 0, 7); ctx.fill();
      ctx.strokeStyle = '#bff0ff'; ctx.lineWidth = 3; ctx.beginPath(); ctx.arc(f.x, f.y, f.r * (.3 + .7 * p), 0, 7); ctx.stroke(); ctx.globalAlpha = 1;
    } else if (f.k === 'shield') {
      const a = Math.min(1, f.life); ctx.globalAlpha = a; ctx.fillStyle = 'rgba(120,180,255,.16)'; ctx.beginPath(); ctx.arc(f.x, f.y, f.r, 0, 7); ctx.fill();
      ctx.strokeStyle = 'rgba(170,215,255,.85)'; ctx.lineWidth = 2.5 + Math.sin(f.life * 8); ctx.stroke(); ctx.globalAlpha = 1;
    }
  }
}
const BONES = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12], [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [17, 18], [18, 19], [19, 20], [0, 17]];
function arcProgress(x, y, r, p, col) { ctx.strokeStyle = col; ctx.lineWidth = 4; ctx.beginPath(); ctx.arc(x, y, r, -Math.PI / 2, -Math.PI / 2 + Math.PI * 2 * clamp(p, 0, 1)); ctx.stroke(); }
function drawHands(now) {
  for (const g of grabbers.values()) {
    const t = g.track, h = t && t.disp;
    if (h && showSkel) {
      ctx.strokeStyle = g.open ? 'rgba(255,170,120,.7)' : 'rgba(255,255,255,.55)'; ctx.lineWidth = 2; ctx.beginPath();
      for (const [a, b] of BONES) { ctx.moveTo(h[a].x, h[a].y); ctx.lineTo(h[b].x, h[b].y); } ctx.stroke();
    }
    if (h) { ctx.fillStyle = 'rgba(255,255,255,.8)'; ctx.beginPath(); for (const k of [4, 8, 12, 16, 20]) { ctx.moveTo(h[k].x + 4, h[k].y); ctx.arc(h[k].x, h[k].y, 4, 0, 7); } ctx.fill(); }
    if (h || g.pinch) {
      ctx.strokeStyle = g.pinch ? '#ffb84d' : 'rgba(255,255,255,.6)'; ctx.lineWidth = g.pinch ? 4 : 2;
      const rr = g.pinch ? (g.mode === 'fist' ? U * 7 : U * 3) : U * 4.5; ctx.beginPath(); ctx.arc(g.rx, g.ry, rr, 0, 7); ctx.stroke();
    }
    // заряд заклинаний
    if (h && mode && mode.magic && !paused) {
      const c = centerOf(h);
      if (t.fistAt && now - t.fistAt < 500 && t.gest === 'fist') { ctx.fillStyle = `rgba(255,${120 + Math.random() * 60 | 0},40,.55)`; ctx.beginPath(); ctx.arc(c.x, c.y, U * (3.5 + Math.random()), 0, 7); ctx.fill(); }
      if (t.pointT > 0) arcProgress(h[8].x, h[8].y, U * 4, t.pointT / .35, '#ffe14d');
      if (t.vicT > 0) arcProgress((h[8].x + h[12].x) / 2, (h[8].y + h[12].y) / 2, U * 5, t.vicT / .4, '#6fe3ff');
      if (t.holdT > .2) arcProgress(c.x, c.y, U * 8, (t.holdT - .2) / .6, '#9cc8ff');
    }
  }
}
function drawManaBar() {
  const w = Math.min(260, W * .3), x = W / 2 - w / 2, y = Math.max(12, U * 2.5), h = 10;
  ctx.fillStyle = 'rgba(0,0,0,.55)'; ctx.beginPath(); ctx.roundRect ? ctx.roundRect(x - 3, y - 3, w + 6, h + 6, 8) : ctx.rect(x - 3, y - 3, w + 6, h + 6); ctx.fill();
  ctx.fillStyle = manaFlash > 0 && Math.sin(manaFlash * 40) > 0 ? '#ff6a4d' : '#6aa8ff'; ctx.fillRect(x, y, w * mana / 100, h);
  ctx.fillStyle = 'rgba(255,255,255,.5)'; for (const k of Object.values(COSTS)) ctx.fillRect(x + w * k / 100, y, 1, h);
}
function drawBanner() {
  if (!banner) return; const a = Math.min(1, banner.t * 2, (banner.d - banner.t) * 4);
  ctx.globalAlpha = a; ctx.textAlign = 'center'; ctx.lineJoin = 'round';
  ctx.font = `800 ${U * 9}px system-ui,sans-serif`; ctx.lineWidth = U * 1.6; ctx.strokeStyle = 'rgba(0,0,0,.6)';
  ctx.strokeText(banner.text, W / 2, H * .42); ctx.fillStyle = '#fff'; ctx.fillText(banner.text, W / 2, H * .42);
  if (banner.sub) { ctx.font = `600 ${U * 3.6}px system-ui,sans-serif`; ctx.lineWidth = U; ctx.strokeText(banner.sub, W / 2, H * .42 + U * 7); ctx.fillText(banner.sub, W / 2, H * .42 + U * 7); }
  ctx.globalAlpha = 1;
}
function draw(t, now) {
  ctx.clearRect(0, 0, W, H);
  if (!stream) drawTable();
  if (mode) mode.draw(t);
  drawFx();
  const sorted = [...ents].sort((a, b) => (a.y + a.lift * 1000) - (b.y + b.lift * 1000));
  for (const e of sorted) { if (e.kind === 'ghost') drawGhost(e); else if (e.kind === 'ball') drawBall(e); else drawBlob(e); }
  for (const p of particles) { ctx.globalAlpha = clamp(p.life, 0, 1); ctx.fillStyle = p.cs; ctx.beginPath(); ctx.arc(p.x, p.y, U * .9 * p.life + 1, 0, 7); ctx.fill(); }
  ctx.globalAlpha = 1;
  drawHands(now);
  if (mode && mode.magic) drawManaBar();
  drawBanner();
  if (flash > 0) { ctx.fillStyle = `rgba(255,255,240,${flash * 2})`; ctx.fillRect(0, 0, W, H); }
}

// ======================= логика кадра =======================
function step(dt, now) {
  const k = 1 - Math.exp(-dt * 28); // между ответами модели плавно ведём курсор и скелет
  for (const g of grabbers.values()) if (g.rx !== undefined) { g.rx += (g.x - g.rx) * k; g.ry += (g.y - g.ry) * k; }
  for (const t of tracks) if (t.disp && t.pts) for (let i = 0; i < 21; i++) { t.disp[i].x += (t.pts[i].x - t.disp[i].x) * k; t.disp[i].y += (t.pts[i].y - t.disp[i].y) * k; }
  // долгое удержание пальцем по экрану — щит
  for (const g of grabbers.values()) if (g.id[0] === 'p' && !g.held && !g.shieldDone && !stream && now * 1000 - g.downAt > 700 && g.moved < U * 5) { g.shieldDone = true; castAt('shield', g.x, g.y); }
  handPush(now * 1000);
  physics(dt);
  if (mode) { if (mode.magic) mana = Math.min(100, mana + mode.regen * dt); mode.step(dt); }
  for (const f of fx) f.life -= dt; fx = fx.filter(f => f.life > 0);
  for (const p of particles) { p.x += p.vx * dt; p.y += p.vy * dt; p.vx *= .9; p.vy *= .9; p.life -= dt; }
  particles = particles.filter(p => p.life > 0);
  if (banner) { banner.t -= dt; if (banner.t <= 0) banner = null; }
  flash = Math.max(0, flash - dt); manaFlash = Math.max(0, manaFlash - dt);
}

// ======================= интерфейс и цикл =======================
const portrait = matchMedia('(orientation: portrait)');
let last = performance.now(), frames = 0, statT = performance.now(), badWins = 0, hudText = '';
function loop(now) {
  requestAnimationFrame(loop);
  try { pumpDetection(now); } catch (e) { console.warn(e); }
  if (now - last < 1000 / Q.fps - 2) return; // на экранах 90/120 Гц не рисуем лишнего
  const dt = Math.min(.05, (now - last) / 1000); last = now; frames++;
  paused = !mode || !$('menu').hidden || !$('over').hidden || portrait.matches;
  if (!paused) step(dt, now / 1000);
  draw(now / 1000, now);
  if (mode) { const s = mode.hud(); if (s !== hudText) { hudText = s; $('score').textContent = s; } }
  if (now - statT >= 1000) stats(now);
}
function stats(now) {
  const sec = (now - statT) / 1000, rfps = Math.round(frames / sec), dfps = Math.round(detCount / sec), dms = detCount ? detMs / detCount : 0;
  frames = 0; detCount = 0; detMs = 0; statT = now;
  if (!stream || !(wReady || landmarker)) return;
  const n = tracks.length;
  $('status').textContent = (n ? n + (n === 1 ? ' рука' : ' руки') : 'рук не видно') + ' · трекинг ' + dfps + ' · экран ' + rfps;
  if (!qAuto || qLevel === 0 || document.hidden || paused) return;
  const bad = rfps < Q.fps * .7 || dms > 1000 / Q.hz * 1.3; // не тянет 3 с подряд — понижаем
  badWins = bad ? badWins + 1 : 0;
  if (badWins >= 3) { badWins = 0; setQuality(qLevel - 1, true); }
}
function qualLabel() { $('qual').textContent = '⚙ ' + (qAuto ? 'авто: ' + Q.name : Q.name); }
function setQuality(level, auto) {
  const prev = Q; qLevel = level; qAuto = auto; Q = QUALITY[level];
  try { localStorage.setItem('zs-quality', auto ? 'auto' : String(level)); } catch (e) { }
  resize(); qualLabel();
  if (Q.hands !== prev.hands) {
    if (worker && wReady) worker.postMessage({ type: 'opts', numHands: Q.hands });
    if (landmarker) landmarker.setOptions({ numHands: Q.hands }).catch(() => { });
  }
  const tr = stream && stream.getVideoTracks()[0];
  if (tr && Q.cam[0] !== prev.cam[0]) tr.applyConstraints(camConstraints()).catch(() => { });
}

function startMode(id) {
  for (const g of grabbers.values()) { if (g.held) { g.held.heldBy = null; g.held = null; } }
  ents = []; fx = []; particles = []; banner = null; flash = 0; mana = 100;
  modeId = id; mode = MODES[id]; mode.start();
  $('menu').hidden = true; $('over').hidden = true; hudText = '';
  $('legend').hidden = !mode.magic;
  $('legend').innerHTML = touchOnly
    ? '<b>тап</b> — огонь · <b>удержание</b> — щит'
    : '<b>✊→🖐</b> огонь · <b>☝</b> держи — молния · <b>✌</b> держи — лёд · <b>🖐</b> замри — щит';
  blip(520, .08, 'triangle');
}
function showMenu() { $('menu').hidden = false; $('over').hidden = true; }
async function goLandscape() { // на Android — полный экран и горизонталь; на iPhone покажем заставку «поверни»
  try { if (!document.fullscreenElement && document.documentElement.requestFullscreen) await document.documentElement.requestFullscreen({ navigationUI: 'hide' }); } catch (e) { }
  try { await screen.orientation.lock('landscape'); } catch (e) { }
}
function showGame() {
  $('start').hidden = true; $('hud').hidden = false; $('controls').hidden = false;
  document.body.classList.add('playing'); showMenu(); requestAnimationFrame(loop);
}
document.querySelectorAll('[data-mode]').forEach(b => b.onclick = () => startMode(b.dataset.mode));
$('again').onclick = () => startMode(modeId);
$('toMenu').onclick = showMenu;
$('menuBtn').onclick = showMenu;
$('go').onclick = async () => {
  blip(500, .05); goLandscape();
  if (!navigator.mediaDevices?.getUserMedia) { $('err').textContent = 'Камера недоступна. Открой страницу по https:// (не из файла и не внутри чата).'; return; }
  try { await startCamera(); } catch (e) { $('err').textContent = 'Не удалось включить камеру: ' + e.message + '. Нужен https и разрешение на камеру.'; return; }
  touchOnly = false; showGame();
  try { await initHands(); } catch (e) { $('status').textContent = 'модель не загрузилась: ' + e.message; }
};
$('touch').onclick = () => { blip(500, .05); goLandscape(); touchOnly = true; showGame(); $('status').textContent = 'режим пальцем'; $('flip').hidden = true; };
$('flip').onclick = async () => { facing = facing === 'environment' ? 'user' : 'environment'; try { await startCamera(); } catch (e) { $('status').textContent = 'не вышло сменить камеру'; } };
$('skel').onclick = () => { showSkel = !showSkel; $('skel').style.opacity = showSkel ? 1 : .5; };
$('qual').onclick = () => { if (qAuto) setQuality(0, false); else if (qLevel < 2) setQuality(qLevel + 1, false); else setQuality(guessLevel(), true); };
qualLabel(); resize();
if (DEBUG) window.__zs = { onHands, ents: () => ents, tracks, startMode, castAt, get mode() { return mode; }, get mana() { return mana; } };
