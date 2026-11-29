// Трекинг рук в отдельном потоке, чтобы модель не тормозила отрисовку игры.
// Классический воркер: importScripts умеет грузить загрузчик wasm от MediaPipe,
// а в module-воркере (tasks-vision 0.10.14) это не работает.
let landmarker = null;

async function init(mp, model, numHands) {
  // CJS-сборку подключаем через временные module/exports
  self.module = { exports: {} };
  self.exports = self.module.exports;
  importScripts(mp + '/vision_bundle.cjs');
  const { FilesetResolver, HandLandmarker } = self.module.exports;
  delete self.module;
  delete self.exports;

  const fs = await FilesetResolver.forVisionTasks(mp + '/wasm');
  const opts = d => ({
    baseOptions: { modelAssetPath: model, delegate: d },
    runningMode: 'VIDEO',
    numHands: numHands || 2,
    // чуть ниже стандартных порогов: рука реже «теряется» на столе и при движении
    minHandDetectionConfidence: 0.4,
    minHandPresenceConfidence: 0.4,
    minTrackingConfidence: 0.4,
  });
  let delegate = 'GPU';
  try {
    landmarker = await HandLandmarker.createFromOptions(fs, opts('GPU'));
  } catch (e) {
    delegate = 'CPU';
    landmarker = await HandLandmarker.createFromOptions(fs, opts('CPU'));
  }
  return delegate;
}

self.onmessage = async e => {
  const m = e.data;
  if (m.type === 'init') {
    try {
      const delegate = await init(m.mp, m.model, m.numHands);
      self.postMessage({ type: 'ready', delegate });
    } catch (err) {
      self.postMessage({ type: 'error', message: String(err && err.message || err) });
    }
  } else if (m.type === 'opts') {
    if (landmarker) landmarker.setOptions({ numHands: m.numHands }).catch(() => {});
  } else if (m.type === 'frame') {
    let hands = [];
    const t0 = performance.now();
    try {
      if (landmarker) {
        const res = landmarker.detectForVideo(m.bitmap, m.ts);
        hands = (res.landmarks || []).map(l => l.map(p => ({ x: p.x, y: p.y, z: p.z })));
      }
    } catch (err) {
      // пропускаем кадр
    } finally {
      m.bitmap.close();
    }
    self.postMessage({ type: 'hands', hands, ts: m.ts, ms: performance.now() - t0 });
  }
};
