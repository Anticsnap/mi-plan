/*
 * Lee la tabla nutricional de una foto dentro del teléfono: la imagen no se envía a ninguna parte.
 * Motor: ONNX Runtime Web (MIT) con los modelos PaddleOCR PP-OCRv4 (Apache-2.0).
 * La primera vez descarga el motor; después sw.js lo deja guardado para usarlo sin internet.
 */
window.LectorTabla = (() => {
  const ORT = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/';
  const MODELS = 'https://cdn.jsdelivr.net/npm/@gutenye/ocr-models@1.4.2/assets/';
  let engine = null;

  function loadScript(src) {
    return new Promise((resolve, reject) => {
      const s = document.createElement('script');
      s.crossOrigin = 'anonymous';
      s.src = src;
      s.onload = resolve;
      s.onerror = () => { s.remove(); reject(new Error('descarga')); };
      document.head.appendChild(s);
    });
  }

  async function download(url) {
    const res = await fetch(url);
    if (!res.ok) throw new Error('descarga');
    return res;
  }

  function prepare(onStatus) {
    if (!engine) {
      engine = (async () => {
        onStatus('Preparando el lector. La primera vez descarga unos 30 MB; puede tardar un poco…');
        if (!window.ort) await loadScript(ORT + 'ort.wasm.min.js');
        ort.env.wasm.wasmPaths = ORT;
        ort.env.wasm.numThreads = 1;
        const [det, rec, keys] = await Promise.all([
          download(MODELS + 'ch_PP-OCRv4_det_infer.onnx').then(r => r.arrayBuffer()),
          download(MODELS + 'ch_PP-OCRv4_rec_infer.onnx').then(r => r.arrayBuffer()),
          download(MODELS + 'ppocr_keys_v1.txt').then(r => r.text())
        ]);
        const opt = { executionProviders: ['wasm'] };
        return {
          det: await ort.InferenceSession.create(det, opt),
          rec: await ort.InferenceSession.create(rec, opt),
          chars: ['', ...keys.replace(/\r/g, '').replace(/\n$/, '').split('\n'), ' ']
        };
      })();
      engine.catch(() => { engine = null; });
    }
    return engine;
  }

  // ---------- 1. Encontrar los trozos de texto ----------
  const makeCanvas = (w, h) => Object.assign(document.createElement('canvas'), { width: w, height: h });

  async function findText(e, img, side) {
    const k = side / Math.max(img.width, img.height);
    const w = Math.max(32, Math.round(img.width * k / 32) * 32);
    const h = Math.max(32, Math.round(img.height * k / 32) * 32);
    const cx = makeCanvas(w, h).getContext('2d', { willReadFrequently: true });
    cx.imageSmoothingQuality = 'high';
    cx.drawImage(img, 0, 0, w, h);
    const px = cx.getImageData(0, 0, w, h).data;
    const n = w * h;
    const data = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) {
      data[i] = (px[i * 4 + 2] / 255 - 0.485) / 0.229;
      data[i + n] = (px[i * 4 + 1] / 255 - 0.456) / 0.224;
      data[i + 2 * n] = (px[i * 4] / 255 - 0.406) / 0.225;
    }
    const out = await e.det.run({ [e.det.inputNames[0]]: new ort.Tensor('float32', data, [1, 3, h, w]) });
    const map = out[e.det.outputNames[0]].data;

    const seen = new Uint8Array(n);
    const stack = new Int32Array(n);
    const boxes = [];
    for (let s = 0; s < n; s++) {
      if (seen[s] || map[s] < 0.3) continue;
      let top = 0, count = 0, sum = 0, sx = 0, sy = 0, sxx = 0, syy = 0, sxy = 0;
      const pts = [];
      stack[top++] = s;
      seen[s] = 1;
      while (top) {
        const q = stack[--top], x = q % w, y = (q / w) | 0;
        pts.push(q);
        count++; sum += map[q]; sx += x; sy += y; sxx += x * x; syy += y * y; sxy += x * y;
        for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
          const X = x + dx, Y = y + dy, Q = Y * w + X;
          if (X >= 0 && Y >= 0 && X < w && Y < h && !seen[Q] && map[Q] >= 0.3) { seen[Q] = 1; stack[top++] = Q; }
        }
      }
      if (count < 12 || sum / count < 0.5) continue;
      const mx = sx / count, my = sy / count;
      let angle = 0.5 * Math.atan2(2 * (sxy / count - mx * my), (sxx / count - mx * mx) - (syy / count - my * my));
      boxes.push({ pts, mx, my, angle, count });
    }
    const extent = (b, a) => {
      const c = Math.cos(a), s = Math.sin(a);
      let u0 = 1e9, u1 = -1e9, v0 = 1e9, v1 = -1e9;
      for (const q of b.pts) {
        const x = q % w - b.mx, y = ((q / w) | 0) - b.my, u = x * c + y * s, v = y * c - x * s;
        if (u < u0) u0 = u; if (u > u1) u1 = u; if (v < v0) v0 = v; if (v > v1) v1 = v;
      }
      return { u0, u1, v0, v1 };
    };
    // Los trozos largos marcan la inclinación; los cortos (números) toman la de los largos más cercanos
    const long = boxes.filter(b => { const r = extent(b, b.angle); b.long = (r.u1 - r.u0) > 4 * (r.v1 - r.v0) && Math.abs(b.angle) < 0.6; return b.long; });
    return boxes.map(b => {
      let a = b.angle;
      if (!b.long) {
        const near = long.map(o => [Math.hypot((o.mx - b.mx) * 0.4, (o.my - b.my)), o.angle]).sort((p, q) => p[0] - q[0]).slice(0, 3).map(o => o[1]).sort((p, q) => p - q);
        a = near.length ? near[near.length >> 1] : 0;
      }
      const r = extent(b, a), bw = r.u1 - r.u0 + 1, bh = r.v1 - r.v0 + 1;
      const grow = bw * bh * 1.7 / (2 * (bw + bh));
      const c = Math.cos(a), s = Math.sin(a), u = (r.u0 + r.u1) / 2, v = (r.v0 + r.v1) / 2;
      return { x: (b.mx + u * c - v * s) * img.width / w, y: (b.my + u * s + v * c) * img.height / h, a, w: (bw + 2 * grow) * img.width / w, h: (bh + 2 * grow) * img.height / h };
    }).filter(b => b.h > 6 && b.w > 6 && b.w > b.h * 0.4);
  }

  // ---------- 2. Leer cada trozo, anotando dónde está cada letra ----------
  async function readBox(e, img, b) {
    const H = 48, W = Math.min(1600, Math.max(48, Math.ceil(b.w * H / b.h / 8) * 8));
    const cx = makeCanvas(W, H).getContext('2d', { willReadFrequently: true });
    cx.imageSmoothingQuality = 'high';
    cx.translate(W / 2, H / 2);
    cx.scale(W / b.w, H / b.h);
    cx.rotate(-b.a);
    cx.drawImage(img, -b.x, -b.y);
    const px = cx.getImageData(0, 0, W, H).data, n = W * H, data = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) {
      data[i] = px[i * 4 + 2] / 127.5 - 1;
      data[i + n] = px[i * 4 + 1] / 127.5 - 1;
      data[i + 2 * n] = px[i * 4] / 127.5 - 1;
    }
    const out = await e.rec.run({ [e.rec.inputNames[0]]: new ort.Tensor('float32', data, [1, 3, H, W]) });
    const t = out[e.rec.outputNames[0]], [, T, C] = t.dims, p = t.data, chars = [];
    let prev = 0;
    for (let i = 0; i < T; i++) {
      let best = 0, m = -1;
      for (let j = 0, o = i * C; j < C; j++) if (p[o + j] > m) { m = p[o + j]; best = j; }
      if (best && best !== prev) chars.push({ ch: e.chars[best] || '', u: ((i + 0.5) / T - 0.5) * b.w, p: m });
      prev = best;
    }
    return chars;
  }

  // ---------- 3. Entender la tabla ----------
  const plain = (s) => s.normalize('NFD').replace(/[\u0300-\u036f]/g, '').toLowerCase();
  const LABELS = {
    kcal: /ener|calor|^kcal/,
    p: /prot/,
    g: /gras\w*\W*t[o0]t|lipid|^grasas?\W*(\(?g\)?)?$/,
    c: /hidrat|carboh|carbon|h\W*de\W*c\b|h\W*dec\b|glucid/
  };

  function toWords(box, chars) {
    const words = [];
    let cur = null, last = null;
    const c = Math.cos(box.a), s = Math.sin(box.a);
    chars.forEach(k => {
      if (k.ch === ' ' || (last !== null && k.u - last > box.h * 1.1)) cur = null;
      if (k.ch !== ' ') {
        if (!cur) { cur = { text: '', us: [], u0: k.u, p: 1 }; words.push(cur); }
        const ch = { '（': '(', '）': ')', '，': ',', '、': ',', '．': '.', '。': '.', '：': ':' }[k.ch] || k.ch;
        cur.text += ch;
        cur.us.push(k.u);
        cur.u1 = k.u;
        cur.p = Math.min(cur.p, k.p);
      }
      last = k.u;
    });
    return words.map(q => { const u = (q.u0 + q.u1) / 2; return { text: q.text, p: q.p, x: box.x + u * c, y: box.y + u * s, x0: box.x + q.u0 * c, x1: box.x + q.u1 * c, a: box.a, h: box.h,
        at: (i, j) => { const m = (q.us[i] + q.us[Math.min(j, q.us.length) - 1]) / 2; return { x: box.x + m * c, y: box.y + m * s }; } }; });
  }

  // «8,6g» → 8.6; devuelve null si no es un número
  function toNumber(t) {
    let s = t.replace(/^[<~≤(]+/, '').replace(/[oO]/g, '0').replace(/[lI|](?=[\d,.])/g, '1');
    const m = s.match(/^(\d{1,4}(?:[.,]\d{1,3})?)\s*(g|gr|mg|mcg|kcal|cal|kj)?\)?[.*]?$/i);
    return m ? { v: Number(m[1].replace(',', '.')), unit: (m[2] || '').toLowerCase() } : null;
  }

  function understand(lines) {
    const all = lines.map(l => l.words).flat();
    const hs = all.map(w => w.h).sort((a, b) => a - b);
    const H = hs[hs.length >> 1] || 20;

    // Tamaño de la porción: «Porción: 1 vaso (120 g)»
    const text = lines.map(l => l.text);
    let serving = null, unit = 'g';
    text.forEach(t => {
      const z = plain(t).replace(/\s/g, '');
      const m = z.match(/porc\w*\W*\d?.*?[(\[{|](\d{1,4}(?:[.,]\d)?)(g|9|ml|m1|cc)/) || z.match(/[(\[{|](\d{1,4}(?:[.,]\d)?)(g|ml|m1|cc)[)\]}|]/) || z.match(/porc\w*:(\d{2,4})(g|ml)/);
      if (m && !serving) { serving = Number(m[1].replace(',', '.')); if (/^m|cc/.test(m[2])) unit = 'ml'; }
    });

    // Encabezados de columna
    let col = null, colP = null;
    lines.forEach(l => {
      l.words.forEach((w, i) => {
        const t = plain(w.text), next = l.words[i + 1] ? plain(l.words[i + 1].text) : '';
        const glued = !col && t.match(/^(100\s*(?:g|gr|9|ml|m1|cc))(1?\W*p[o0]r\w*)/); // «100g1porción»
        if (glued) {
          col = { ...w.at(0, glued[1].length), a: w.a };
          colP = w.at(glued[1].length, t.length);
          if (/m|cc/.test(glued[1])) unit = 'ml';
        }
        if (!col && (/^100(g|gr|9|ml|m1|cc|\W)*$/.test(t)) && !/\(/.test(w.text)) {
          const far = next && l.words[i + 1].x - w.x < 3 * H && /^(g|gr|ml|9)\W*$/.test(next) ? l.words[i + 1] : w;
          col = { x: (w.x0 + far.x1) / 2, y: w.y, a: w.a };
          if (/ml|m1|cc/.test(t + next)) unit = 'ml';
        }
      });
    });
    if (col && !colP) all.forEach(w => { if (/p[o0]r/.test(plain(w.text)) && Math.abs(w.y - col.y) < 2.5 * H && w.x > col.x - 8 * H && Math.abs(w.x - col.x) > 1.5 * H) { if (!colP || Math.abs(w.y - col.y) < Math.abs(colP.y - col.y)) colP = { x: w.x, y: w.y }; } });

    // Números sueltos (la energía puede venir como «1115kJ/266kcal»)
    const nums = [];
    all.forEach(w => {
      const t = w.text;
      if (/\d\s*k?[c(]?al/i.test(t) || /\d\s*k[j1il]?\W/i.test(t)) { // energía: sólo interesan las kcal, no los kJ
        for (const m of t.matchAll(/(\d{1,4}(?:[.,]\d)?)\s*k?[c(]?al/gi)) nums.push({ v: Number(m[1].replace(',', '.')), unit: 'kcal', ...w.at(m.index, m.index + m[0].length), a: w.a, p: w.p, raw: m[1] });
        return;
      }
      const n = toNumber(t);
      if (n && n.unit !== 'kj') nums.push({ ...n, x: w.x, y: w.y, a: w.a, p: w.p, raw: t });
    });
    const top = col ? col.y + 0.4 * H : -1e9;
    const rowsAll = lines.filter(l => /[a-z]{3}|h\W*de\W*c/i.test(plain(l.text)) && l.y > top - 2 * H).map(l => {
      const ws = l.words.filter(w => !toNumber(w.text));
      const t = plain(ws.map(w => w.text).join(' '));
      const right = Math.max(...ws.map(w => w.x1)), left = Math.min(...ws.map(w => w.x0));
      return { t, left, right, y: l.y + Math.tan(l.a) * (right - l.x), a: l.a, words: l.words };
    });
    const keyRow = (k) => rowsAll.filter(r => LABELS[k].test(r.t) && !/satur|mono|poli|trans|valor|diari/.test(r.t)).sort((a, b) => a.y - b.y)[0];

    const first = ['kcal', 'p', 'g', 'c'].map(keyRow).filter(Boolean);
    if (!first.length) return { found: 0, text };
    const labelRight = first.map(r => r.right).sort((a, b) => a - b)[0];
    let pool = nums.filter(n => n.y > top && n.x > labelRight - H);
    let guessed = false;
    if (!col) { // sin encabezado legible: la primera columna suele ser la de 100 g
      guessed = true;
      const xs = pool.map(n => n.x).sort((a, b) => a - b);
      if (!xs.length) return { found: 0, text };
      col = { x: xs[Math.floor(xs.length * 0.15)], y: top };
    }
    // Sigue cada columna hacia abajo, aunque la etiqueta esté torcida o curva
    const follow = (start, other) => {
      let x = start.x;
      const out = [];
      let gap = other ? other.x - start.x : null;
      [...pool].sort((a, b) => a.y - b.y).forEach(n => {
        const d = Math.abs(n.x - x);
        const lim = gap ? Math.min(Math.abs(gap) * 0.5, 3.2 * H) : 1.4 * H;
        if (d < lim) { out.push(n); x = out.length === 1 ? n.x : x * 0.6 + n.x * 0.4; }
      });
      return out;
    };
    const c100 = follow(col, colP), cP = colP ? follow(colP, col) : [];

    // Une dos listas en orden por cercanía vertical, permitiendo que falten elementos
    const align = (A, B, cost) => {
      const SKIP = 0.55, R = A.length, M = B.length;
      const dp = Array.from({ length: R + 1 }, () => new Float64Array(M + 1).fill(1e9)), from = Array.from({ length: R + 1 }, () => new Uint8Array(M + 1));
      dp[0][0] = 0;
      for (let i = 0; i <= R; i++) for (let j = 0; j <= M; j++) {
        if (i && dp[i - 1][j] + SKIP < dp[i][j]) { dp[i][j] = dp[i - 1][j] + SKIP; from[i][j] = 1; }
        if (j && dp[i][j - 1] + SKIP < dp[i][j]) { dp[i][j] = dp[i][j - 1] + SKIP; from[i][j] = 2; }
        if (i && j) { const v = dp[i - 1][j - 1] + cost(A[i - 1], B[j - 1]); if (v < dp[i][j]) { dp[i][j] = v; from[i][j] = 3; } }
      }
      const pairs = new Map();
      let i = R, j = M;
      while (i || j) { const f = from[i][j]; if (f === 3) { pairs.set(A[i - 1], B[j - 1]); i--; j--; } else if (f === 1) i--; else j--; }
      return { pairs, cost: dp[R][M] };
    };
    const agrees = (v, q) => v !== null && q !== null && !!serving && Math.abs(v * serving / 100 - q) <= Math.max(0.12, q * 0.06);
    const energyFits = (v) => [v.kcal, v.p, v.c, v.g].every(x => x !== null) && Math.abs(v.p * 4 + v.c * 4 + v.g * 9 - v.kcal) <= Math.max(12, v.kcal * 0.12);
    const byY = (list) => [...list].sort((a, b) => a.y - b.y);
    const SHIFTS = [0, 0.2, -0.2, 0.4, -0.4, 0.6, -0.6, 0.8, -0.8];
    const rows = byY(rowsAll.filter(r => r.left < labelRight)), N = byY(c100), Q = byY(cP);
    const slopeN = N.length ? N.map(n => n.a).sort((a, b) => a - b)[N.length >> 1] : 0;

    // Columna de la porción contra la de 100 g (en envases curvos quedan a distinta altura)
    let toPortion = new Map();
    if (Q.length) {
      let best = null;
      SHIFTS.forEach(d => {
        const m = align(N, Q, (n, q) => Math.abs(q.y - n.y - d * H) / H);
        let hits = 0;
        m.pairs.forEach((q, n) => { if (agrees(n.v, q.v)) hits++; });
        const score = hits * 2 - m.cost - Math.abs(d) * 0.1;
        if (!best || score > best.score) best = { score, pairs: m.pairs };
      });
      toPortion = best.pairs;
    }
    // Nombres contra la columna de 100 g
    const KEYS = ['kcal', 'p', 'c', 'g'];
    let pick = null;
    SHIFTS.forEach(d => {
      const m = align(rows, N, (r, n) => Math.abs(n.y - d * H - (r.y + Math.tan((r.a + slopeN) / 2) * (n.x - r.right))) / H);
      const v = {}, cell = {};
      KEYS.forEach(k => { const r = keyRow(k); cell[k] = (r && m.pairs.get(r)) || null; v[k] = cell[k] ? cell[k].v : null; });
      const score = (energyFits(v) ? 6 : 0) - m.cost - Math.abs(d) * 0.5;
      if (!pick || score > pick.score) pick = { score, v, cell };
    });
    const values = pick.v, portion = {}, raw = {};
    if (values.kcal > 910) values.kcal = null; // son kJ: 100 g de grasa pura tienen 900 kcal
    KEYS.forEach(k => {
      const n = pick.cell[k], q = n && toPortion.get(n);
      portion[k] = q || null;
      raw[k] = n ? { text: n.raw, p: n.p } : null;
    });

    // ---------- 4. Comprobar ----------
    // Lecturas alternativas típicas: una «g» vista como 9 (8,6g → 8,69) o una coma perdida (5,7 → 57)
    const variants = (t) => {
      const d = t.replace(',', '.').replace(/[^\d.]/g, '');
      return [d, d.replace(/(\.\d+)9$/, '$1'), d.replace(/^(\d+)9$/, '$1'), d.replace(/^(\d+)(\d)$/, '$1.$2'), d.replace(/^(\d+)(\d\d)$/, '$1.$2')]
        .filter((x, i, l) => x && l.indexOf(x) === i).map(Number).filter(Number.isFinite);
    };
    const sure = {};
    KEYS.forEach(k => {
      sure[k] = false;
      if (values[k] === null || !portion[k]) return;
      const q = portion[k];
      if (agrees(values[k], q.v)) { sure[k] = true; return; }
      // Sólo se corrige si la columna de la porción lo confirma
      for (const v of k === 'kcal' ? [values[k]] : variants(raw[k].text)) {
        for (const z of k === 'kcal' ? [q.v] : variants(q.raw)) if (!sure[k] && v > 0 && z > 0 && agrees(v, z)) { values[k] = v; sure[k] = true; }
      }
    });
    if (!energyFits(values) && values.kcal !== null) { // una sola coma perdida que explique las calorías
      const fixes = [];
      ['p', 'c', 'g'].forEach(k => { if (raw[k] && !sure[k]) variants(raw[k].text).forEach(v => { const t = { ...values, [k]: v }; if (v !== values[k] && energyFits(t)) fixes.push(t); }); });
      if (fixes.length === 1) Object.assign(values, fixes[0]);
    }
    const { kcal, p, c, g } = values;
    const complete = [kcal, p, c, g].every(v => v !== null);
    const energyOk = energyFits(values);
    // Sin columna de porción para comparar, se exige que las calorías calcen de cerca y que ningún número sea dudoso
    const tight = complete && Math.abs(p * 4 + c * 4 + g * 9 - kcal) <= Math.max(5, kcal * 0.07);
    const doubtful = (x) => !x || x.p < 0.8 || /[.,]\d+9$/.test(x.text) || /^\d*9$/.test(x.text);
    if (tight && !KEYS.some(k => doubtful(raw[k]))) KEYS.forEach(k => { if (!portion[k] || !serving) sure[k] = true; });
    // La porción confirma el número, pero no que esté en la fila correcta: eso lo confirman las calorías
    if (!energyOk) KEYS.forEach(k => { sure[k] = false; });
    if (guessed) ['kcal', 'p', 'c', 'g'].forEach(k => { sure[k] = false; });
    return { found: Object.values(values).filter(v => v !== null).length, values, sure, serving, unit, energyOk, guessed, text };
  }

  async function pass(e, img, side, onStatus, label) {
    const boxes = await findText(e, img, side);
    const lines = [];
    for (let i = 0; i < Math.min(boxes.length, 140); i++) {
      const b = boxes[i], chars = await readBox(e, img, b), text = chars.map(c => c.ch).join('').normalize('NFKC');
      if (text.trim()) lines.push({ text, x: b.x, y: b.y, a: b.a, w: b.w, h: b.h, words: toWords(b, chars) });
      if (i % 8 === 7) { onStatus(`${label} ${Math.round(i / boxes.length * 100)}%`); await new Promise(r => setTimeout(r, 0)); }
    }
    return lines;
  }

  // Si la tabla ocupa poco de la foto, devuelve sólo esa zona
  function cropTable(img, lines) {
    const hit = lines.filter(l => /ener|calor|prot|gras|hidr|carb|azuc|sodi|coles|porci|nutric/.test(plain(l.text)));
    if (hit.length < 3) return null;
    const m = hit.map(l => l.w).sort((a, b) => a - b)[hit.length >> 1];
    const x0 = Math.max(0, Math.min(...hit.map(l => l.x - l.w / 2)) - m * 0.3), x1 = Math.min(img.width, Math.max(...hit.map(l => l.x + l.w / 2)) + m * 1.6);
    const y0 = Math.max(0, Math.min(...hit.map(l => l.y - l.h)) - m * 0.2), y1 = Math.min(img.height, Math.max(...hit.map(l => l.y + l.h)) + m * 0.2);
    if ((x1 - x0) * (y1 - y0) > img.width * img.height * 0.5) return null;
    const c = makeCanvas(Math.round(x1 - x0), Math.round(y1 - y0));
    c.getContext('2d').drawImage(img, x0, y0, x1 - x0, y1 - y0, 0, 0, c.width, c.height);
    return c;
  }

  const quality = (r) => r.found ? Object.values(r.sure).filter(Boolean).length * 2 + r.found + (r.energyOk ? 3 : 0) : 0;

  async function read(source, onStatus = () => {}) {
    const e = await prepare(onStatus);
    onStatus('Leyendo la tabla…');
    await new Promise(r => setTimeout(r, 30));
    const lines = await pass(e, source, 1280, onStatus, 'Leyendo la tabla…');
    let best = understand(lines);
    if (best.found === 4 && Object.values(best.sure).every(Boolean)) return best;
    const crop = cropTable(source, lines), img = crop || source;
    for (const side of crop ? [1280, 960] : [960]) {
      const again = understand(await pass(e, img, side, onStatus, 'Revisando…'));
      if (quality(again) > quality(best)) best = again;
      if (best.found === 4 && Object.values(best.sure).every(Boolean)) break;
    }
    return best;
  }

  return { read };
})();
