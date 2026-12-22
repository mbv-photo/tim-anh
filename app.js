const $ = id => document.getElementById(id);
const CDN = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/';
const LIB = [CDN + 'ort.wasm.bundle.min.mjs', 'sha256-Ub1xaBdXZzJKsKz8/EypSglqOCbj66yczE8ZXrhl+N0='];
const WASM = [CDN + 'ort-wasm-simd-threaded.wasm', 'sha256-S4hMIDsPpI0Fe+MzLGVRP/hao8W93WlGrMD6t+zaAB0='];
const MODELS = {det: ['models/face_detection_yunet_2023mar.onnx', 232589], rec: ['models/face_recognition_sface_2021dec.onnx', 38696353]};
let info, key, meta, vecs, canvas, faces = [], photos = [], at = 0, run = 0;

/* ---------- tải và giải mã ---------- */
async function bytes(url, opt = {}, onBytes) {
  const store = await caches.open('tim-anh-1').catch(() => null);
  let r = await store?.match(url);
  if (!r) {
    r = await fetch(url, opt);
    if (!r.ok) throw Error('mạng ' + r.status);
    const parts = [];
    for (let rd = r.body.getReader(), x; !(x = await rd.read()).done;) { parts.push(x.value); onBytes?.(x.value.length) }
    r = new Response(new Blob(parts));
    await store?.put(url, r.clone()).catch(() => {});
  }
  return new Uint8Array(await r.arrayBuffer());
}
let got = 0;
const TOTAL = MODELS.rec[1] + MODELS.det[1];
async function loadAI() {
  const count = n => { got += n; tick() };
  const [lib, wasm, det, rec] = await Promise.all([bytes(LIB[0], {integrity: LIB[1]}), bytes(WASM[0], {integrity: WASM[1]}),
    bytes(MODELS.det[0], {}, count), bytes(MODELS.rec[0], {}, count)]);
  const u = URL.createObjectURL(new Blob([lib], {type: 'text/javascript'})), ort = await import(u);
  ort.env.wasm.numThreads = 1; ort.env.wasm.wasmBinary = wasm.buffer; ort.env.logLevel = 'error';
  const o = {executionProviders: ['wasm']};
  return {ort, det: await ort.InferenceSession.create(det, o), rec: await ort.InferenceSession.create(rec, o)};
}
let ai;
const needAI = () => ai ??= loadAI().catch(e => { ai = null; got = 0; throw e });
function tick() { if ($('pick').classList.contains('busy')) $('hint').textContent = got && got < TOTAL ? `Đang tải bộ tìm mặt, chỉ lần đầu… ${Math.round(got / TOTAL * 100)}%` : 'Đang tìm…' }

const enc = new TextEncoder();
async function open(name, k = key) {
  const r = await fetch(`d/${name}`);
  if (!r.ok) throw Error('mạng ' + r.status);
  const b = new Uint8Array(await r.arrayBuffer());
  return crypto.subtle.decrypt({name: 'AES-GCM', iv: b.subarray(0, 12), additionalData: enc.encode(name)}, k, b.subarray(12));
}
const clean = s => s.normalize('NFD').replace(/[\u0300-\u036f]/g, '').toLowerCase().replace(/đ/g, 'd').replace(/[^a-z0-9]/g, '');
async function unlock(code) {
  info ??= await (await fetch('khoa.json', {cache: 'no-cache'})).json();
  const salt = Uint8Array.from(atob(info.salt), c => c.charCodeAt(0));
  const base = await crypto.subtle.importKey('raw', enc.encode(clean(code)), 'PBKDF2', false, ['deriveKey']);
  const k = await crypto.subtle.deriveKey({name: 'PBKDF2', hash: 'SHA-256', salt, iterations: info.iter}, base, {name: 'AES-GCM', length: 256}, false, ['decrypt']);
  let raw;
  try { raw = await open(info.index, k) } catch (e) { if (e.name === 'OperationError') return false; throw e }
  meta = JSON.parse(new TextDecoder().decode(raw)); key = k;
  const q = new Int8Array(Uint8Array.from(atob(meta.vecs), c => c.charCodeAt(0)).buffer);
  vecs = meta.owner.map((_, i) => unit(q.subarray(i * 128, i * 128 + 128)));
  return true;
}
const unit = v => { let n = 0; for (const x of v) n += x * x; n = Math.sqrt(n); return Float32Array.from(v, x => x / n) };

/* ---------- nhận diện mặt ---------- */
const mk = (w, h) => Object.assign(document.createElement('canvas'), {width: w, height: h});
async function detect({ort, det}, img) {
  const N = 640, side = Math.max(img.width, img.height) * 1.5, k = N / side, ox = (N - img.width * k) / 2, oy = (N - img.height * k) / 2;
  const c = mk(N, N).getContext('2d', {willReadFrequently: true});
  c.fillRect(0, 0, N, N); c.imageSmoothingQuality = 'high'; c.drawImage(img, ox, oy, img.width * k, img.height * k);
  const p = c.getImageData(0, 0, N, N).data, t = new Float32Array(3 * N * N);
  for (let i = 0; i < N * N; i++) { t[i] = p[i * 4 + 2]; t[i + N * N] = p[i * 4 + 1]; t[i + 2 * N * N] = p[i * 4] }
  const o = await det.run({input: new ort.Tensor('float32', t, [1, 3, N, N])}), all = [];
  for (const s of [8, 16, 32]) {
    const cls = o['cls_' + s].data, obj = o['obj_' + s].data, b = o['bbox_' + s].data, kp = o['kps_' + s].data, n = N / s;
    for (let i = 0; i < n * n; i++) {
      const score = Math.sqrt(Math.min(1, Math.max(0, cls[i])) * Math.min(1, Math.max(0, obj[i])));
      if (score < .75) continue;
      const x = i % n, y = i / n | 0, w = Math.exp(b[i * 4 + 2]) * s, h = Math.exp(b[i * 4 + 3]) * s;
      const cx = (x + b[i * 4]) * s, cy = (y + b[i * 4 + 1]) * s, pts = [];
      for (let j = 0; j < 5; j++) pts.push([((kp[i * 10 + 2 * j] + x) * s - ox) / k, ((kp[i * 10 + 2 * j + 1] + y) * s - oy) / k]);
      all.push({score, x: (cx - w / 2 - ox) / k, y: (cy - h / 2 - oy) / k, w: w / k, h: h / k, pts});
    }
  }
  all.sort((a, b) => b.score - a.score);
  const keep = [];
  for (const a of all) if (!keep.some(b => {
    const iw = Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x), ih = Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y);
    return iw > 0 && ih > 0 && iw * ih / (a.w * a.h + b.w * b.h - iw * ih) > .3;
  })) keep.push(a);
  return keep.filter(f => Math.min(f.w, f.h) >= 32).sort((a, b) => b.w * b.h - a.w * a.h).slice(0, 8);
}
const REF = [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]];
function align(img, pts) {   // xoay, co mặt về khung chuẩn 112x112
  const mean = a => a.reduce((s, p) => [s[0] + p[0] / 5, s[1] + p[1] / 5], [0, 0]), m = mean(pts), r = mean(REF);
  let a = 0, b = 0, d = 0;
  pts.forEach((p, i) => { const x = p[0] - m[0], y = p[1] - m[1], u = REF[i][0] - r[0], v = REF[i][1] - r[1]; a += x * u + y * v; b += x * v - y * u; d += x * x + y * y });
  a /= d; b /= d;
  const z = a * a + b * b, tx = r[0] - a * m[0] + b * m[1], ty = r[1] - b * m[0] - a * m[1];
  const W = img.width, H = img.height, px = img.getContext('2d').getImageData(0, 0, W, H).data, t = new Float32Array(3 * 112 * 112);
  for (let v = 0; v < 112; v++) for (let u = 0; u < 112; u++) {
    const X = (a * (u - tx) + b * (v - ty)) / z, Y = (-b * (u - tx) + a * (v - ty)) / z, x0 = Math.floor(X), y0 = Math.floor(Y), fx = X - x0, fy = Y - y0;
    for (const [x, y, f] of [[x0, y0, (1 - fx) * (1 - fy)], [x0 + 1, y0, fx * (1 - fy)], [x0, y0 + 1, (1 - fx) * fy], [x0 + 1, y0 + 1, fx * fy]]) {
      if (x < 0 || y < 0 || x >= W || y >= H) continue;
      for (let c = 0; c < 3; c++) t[c * 12544 + v * 112 + u] += px[(y * W + x) * 4 + c] * f;
    }
  }
  return t;
}
async function match({ort, rec}, face) {
  const v = unit((await rec.run({data: new ort.Tensor('float32', align(canvas, face.pts), [1, 3, 112, 112])})).fc1.data), best = new Map;
  vecs.forEach((w, i) => { let s = 0; for (let j = 0; j < 128; j++) s += v[j] * w[j]; const o = meta.owner[i]; if (s >= meta.maybe && s > (best.get(o) ?? 0)) best.set(o, s) });
  return [...best].sort((a, b) => b[1] - a[1]).map(([i, s]) => ({...meta.photos[i], score: s, sure: s >= meta.sure}));
}

/* ---------- giao diện ---------- */
const show = id => { for (const s of ['login', 'pick', 'result']) $(s).hidden = s !== id; scrollTo(0, 0) };
const NET = 'Mất kết nối, thử lại nhé.', HINT = 'Bấm vào hình tròn để chụp hoặc chọn một ảnh rõ mặt';
async function enter(code) {
  $('go').disabled = true; $('loginErr').textContent = '';
  try {
    if (!await unlock(code)) { $('loginErr').textContent = 'Mã chưa đúng.'; show('login'); return }
    try { sessionStorage.ma = code } catch {}
    $('note').textContent = `Tìm trong ${meta.photos.length.toLocaleString('vi')} ảnh ${meta.event}. Ảnh của bạn được xử lý ngay trên máy bạn, không gửi đi đâu.`;
    show('pick'); needAI().catch(() => {});
  } catch { $('loginErr').textContent = NET; show('login') } finally { $('go').disabled = false }
}
$('form').onsubmit = e => { e.preventDefault(); enter($('pass').value) };
const busy = on => { $('pick').classList.toggle('busy', on); $('file').disabled = on; $('hint').textContent = HINT; if (on) tick() };
function reset(err = '') { busy(false); $('preview').hidden = true; $('file').value = ''; $('err').textContent = err }
async function start(file) {
  if (!file || $('file').disabled) return;
  const id = ++run; reset(); busy(true);
  try {
    const b = await createImageBitmap(file, {imageOrientation: 'from-image'}), k = Math.min(1, 1280 / Math.max(b.width, b.height));
    canvas = mk(Math.round(b.width * k), Math.round(b.height * k));
    const c = canvas.getContext('2d', {willReadFrequently: true}); c.imageSmoothingQuality = 'high'; c.drawImage(b, 0, 0, canvas.width, canvas.height);
    $('preview').src = canvas.toDataURL('image/jpeg', .8); $('preview').hidden = false;
  } catch { return reset('Không mở được ảnh này. Thử ảnh JPG hoặc PNG.') }
  try {
    const a = await needAI(); faces = await detect(a, canvas);
    if (id !== run) return;
    if (!faces.length) return reset('Không thấy khuôn mặt nào. Thử ảnh rõ mặt, đủ sáng, nhìn thẳng.');
    await choose(0, id);
  } catch (e) { console.error(e); if (id === run) reset(/fetch|network|mạng|load/i.test(e.message) ? NET : 'Trình duyệt này không chạy được. Thử mở bằng Chrome hoặc Safari bản mới.') }
}
async function choose(n, id = ++run) { const p = await match(await needAI(), faces[n]); if (id === run) draw(p, n) }

const cache = new Map;   // ảnh đã giải mã, giữ tối đa 400 ảnh
async function src(p, s) {
  const n = p.f + s;
  if (!cache.has(n)) cache.set(n, open(n).then(b => URL.createObjectURL(new Blob([b], {type: 'image/jpeg'}))).catch(e => { cache.delete(n); throw e }));
  return cache.get(n);
}
const seen = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) { seen.unobserve(e.target); src(e.target.p, 's').then(u => e.target.src = u).catch(() => {}) } }), {rootMargin: '400px'});
function draw(list, n) {
  const sure = list.filter(p => p.sure), maybe = list.filter(p => !p.sure);
  photos = [...sure, ...maybe];
  if (cache.size > 400) { for (const u of cache.values()) u.then(URL.revokeObjectURL, () => {}); cache.clear() }
  $('title').textContent = sure.length ? `${sure.length} ảnh có bạn` : maybe.length ? 'Chưa chắc chắn, bạn xem thử' : 'Chưa tìm thấy';
  $('many').hidden = faces.length < 2;
  $('many').querySelectorAll('button').forEach(b => b.remove());
  if (faces.length > 1) faces.forEach((f, i) => {
    const b = document.createElement('button'), c = mk(104, 104), s = Math.max(f.w, f.h) * 1.3;
    c.getContext('2d').drawImage(canvas, f.x + f.w / 2 - s / 2, f.y + f.h / 2 - s / 2, s, s, 0, 0, 104, 104);
    b.className = 'chip'; b.setAttribute('aria-pressed', i === n); b.setAttribute('aria-label', 'Khuôn mặt ' + (i + 1));
    b.onclick = () => choose(i); b.append(c); $('many').append(b);
  });
  const L = $('list'); seen.disconnect(); L.replaceChildren();
  const group = (items, off) => {
    const g = document.createElement('div'); g.className = 'grid';
    items.forEach((p, i) => {
      const b = document.createElement('button'), m = new Image, a = p.w / p.h;
      b.style.flex = `${a} 1 ${a * (innerWidth < 600 ? 130 : 230)}px`; b.style.aspectRatio = a;
      m.alt = 'Ảnh ' + (off + i + 1); m.p = p; b.onclick = () => view(off + i); b.append(m); g.append(b); seen.observe(m);
    }); L.append(g);
  };
  if (sure.length) group(sure, 0);
  if (maybe.length) { if (sure.length) { const h = document.createElement('h3'); h.textContent = 'Có thể cũng là bạn'; L.append(h) } group(maybe, sure.length) }
  if (!photos.length) { const d = document.createElement('div'); d.className = 'none'; d.innerHTML = '<p>Không có ảnh nào khớp với khuôn mặt này.</p><p class="soft">Thử ảnh khác: nhìn thẳng, đủ sáng, không đeo kính râm hay khẩu trang.</p>'; L.append(d) }
  show('result'); busy(false); $('title').focus({preventScroll: true});
}
async function view(i) {
  at = (i + photos.length) % photos.length; const p = photos[at], mine = at;
  $('down').href = 'https://drive.google.com/uc?export=download&id=' + encodeURIComponent(p.id);
  if (!$('view').open) $('view').showModal();
  const small = src(p, 's').then(u => { if (mine === at && !big) $('large').src = u }).catch(() => {}); let big = false;
  try { const u = await src(p, 'l'); if (mine === at) { big = true; $('large').src = u } } catch { await small }
}
$('file').onchange = e => start(e.target.files[0]);
$('again').onclick = () => { run++; reset(); show('pick') };
$('prev').onclick = () => view(at - 1); $('next').onclick = () => view(at + 1); $('close').onclick = () => $('view').close();
$('view').onclose = () => $('large').removeAttribute('src');
$('view').onkeydown = e => { if (e.key === 'ArrowLeft') view(at - 1); if (e.key === 'ArrowRight') view(at + 1) };
let x0 = 0; $('large').ontouchstart = e => x0 = e.touches[0].clientX;
$('large').ontouchend = e => { const d = e.changedTouches[0].clientX - x0; if (Math.abs(d) > 50) view(at + (d < 0 ? 1 : -1)) };
addEventListener('dragover', e => { e.preventDefault(); $('pick').classList.add('over') });
addEventListener('dragleave', () => $('pick').classList.remove('over'));
addEventListener('drop', e => { e.preventDefault(); $('pick').classList.remove('over'); if (!$('pick').hidden) start(e.dataTransfer.files[0]) });
// link dạng .../tim-anh/#Hanoi thì vào thẳng, không cần gõ mã
const fromLink = () => { try { return decodeURIComponent(location.hash.slice(1)) } catch { return '' } };
addEventListener('hashchange', () => { if (!meta && fromLink()) enter(fromLink()) });
let old = fromLink(); try { old ||= sessionStorage.ma } catch {}
old ? enter(old) : show('login');
