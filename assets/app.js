/* ==========================================================================
   River-XAI Dashboard – Input Data Dinamis, EDA, ML (RF & GBDT) & SHAP
   ========================================================================== */
(function () {
  "use strict";

  // ------------------------------------------------------------------
  // 0. Konstanta & Hasil Notebook (Referensi untuk water_dataX.csv)
  // ------------------------------------------------------------------
  const CORE = ["DO", "pH", "Conductivity", "BOD", "Nitrate", "Temp"];
  const UNITS = { DO: "mg/L", pH: "", Conductivity: "µmhos/cm", BOD: "mg/L", Nitrate: "mg/L", Temp: "°C" };
  const NON_TARGET = CORE.filter((p) => p !== "BOD");
  const FEAT_A = NON_TARGET.map((p) => p + "_ds");
  const FEAT_B = FEAT_A.concat(CORE.map((p) => p + "_us"));

  const COLORS = {
    primary: "#0e7490", primary2: "#0891b2", accent: "#f59e0b",
    us: "#2563eb", ds: "#db2777", good: "#059669", bad: "#dc2626", grey: "#94a3b8",
  };
  const featColor = (f) => (f.endsWith("_us") ? COLORS.us : COLORS.ds);
  const $ = (id) => document.getElementById(id);

  const BOD_LABELS = ["Rendah (<5)", "Sedang (5–15)", "Tinggi (>15)"];
  const bodClassIdx = (v) => (v <= 5 ? 0 : v <= 15 ? 1 : 2);

  function calcAccMetrics(yTrue, yPred) {
    const n = yTrue.length;
    let mapeSum = 0, smapeSum = 0, correct = 0;
    const cm = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
    for (let i = 0; i < n; i++) {
      const yt = yTrue[i], yp = yPred[i];
      const err = Math.abs(yt - yp);
      mapeSum += Math.abs(yt) > 1e-9 ? err / Math.abs(yt) : 0;
      const denom = (Math.abs(yt) + Math.abs(yp)) / 2;
      smapeSum += denom > 1e-9 ? err / denom : 0;
      const ct = bodClassIdx(yt), cp = bodClassIdx(yp);
      cm[ct][cp]++;
      if (ct === cp) correct++;
    }
    const mape = (mapeSum / n) * 100;
    const smape = (smapeSum / n) * 100;
    const accSmape = Math.max(0, 100 - smape);
    const clsAcc = (correct / n) * 100;
    return { mape, smape, accSmape, clsAcc, cm };
  }

  // Hasil eksperimen asli dari pemrosesan_data.ipynb (Cell 9–11 & Cell 15)
  function getNotebookResults() {
    const list = [
      { key: "Dummy",      name: "Baseline Naif (Dummy Regressor)",          short: "Dummy", algo: "Dummy", scen: "-", r2: [-0.007, 0.000], rmse: [10.481, 0.000], mae: [9.995, 0.000], delta: "N/A",       mape: 336.07, smape: 101.53, accSmape: 0.00,  clsAcc: 8.33 },
      { key: "RF_Scen_A",  name: "Random Forest (Skenario A – Hilir Saja)",     short: "RF-A",  algo: "RF",    scen: "A", r2: [0.766, 0.005],  rmse: [5.052, 0.052],  mae: [3.183, 0.067], delta: "Ref. (RF)", mape: 143.36, smape: 41.68,  accSmape: 58.32, clsAcc: 76.67 },
      { key: "RF_Scen_B",  name: "Random Forest (Skenario B – Integrasi Hulu)", short: "RF-B",  algo: "RF",    scen: "B", r2: [0.797, 0.006],  rmse: [4.705, 0.073],  mae: [3.051, 0.059], delta: "+6.88%",    mape: 133.80, smape: 40.16,  accSmape: 59.84, clsAcc: 83.33 },
      { key: "XGB_Scen_A", name: "XGBoost (Skenario A – Hilir Saja)",           short: "XGB-A", algo: "XGB",   scen: "A", r2: [0.658, 0.000],  rmse: [6.107, 0.000],  mae: [4.162, 0.000], delta: "Ref. (XGB)",mape: 128.31, smape: 45.34,  accSmape: 54.66, clsAcc: 78.33 },
      { key: "XGB_Scen_B", name: "XGBoost (Skenario B – Integrasi Hulu)",       short: "XGB-B", algo: "XGB",   scen: "B", r2: [0.755, 0.000],  rmse: [5.172, 0.000],  mae: [3.180, 0.000], delta: "+15.31%",   mape: 110.24, smape: 39.30,  accSmape: 60.70, clsAcc: 83.33 },
    ];
    const map = Object.fromEntries(list.map((r) => [r.key, r]));
    return {
      list, map,
      deltaRF: 6.88, deltaXGB: 15.31,
      best: map.RF_Scen_B,
      cm: [[29, 4, 1], [2, 0, 3], [0, 0, 21]],
      shapRank: [
        { f: "Nitrate_ds",      imp: 4.5, range: "−4 s.d. +10", dir: "Tinggi ➜ BOD naik tajam" },
        { f: "DO_ds",           imp: 3.2, range: "−3,5 s.d. +6", dir: "Tinggi ➜ BOD turun" },
        { f: "Conductivity_us", imp: 1.4, range: "−0,7 s.d. +2", dir: "Tinggi ➜ BOD naik" },
        { f: "Conductivity_ds", imp: 1.1, range: "−2 s.d. +1,5", dir: "Tinggi ➜ cenderung naik" },
        { f: "Temp_ds",         imp: 0.9, range: "−1,5 s.d. +1", dir: "Tinggi ➜ cenderung turun" },
        { f: "BOD_us",          imp: 0.7, range: "−0,8 s.d. +0,8", dir: "Tinggi ➜ BOD naik" },
        { f: "pH_ds",           imp: 0.5, range: "−1,4 s.d. +0,9", dir: "Tinggi ➜ sedikit naik" },
        { f: "Nitrate_us",      imp: 0.35, range: "−0,7 s.d. +0,4", dir: "Tinggi ➜ sedikit naik" },
        { f: "DO_us",           imp: 0.15, range: "≈ ±0,2", dir: "Non-linear (lihat dependence plot)" },
        { f: "pH_us",           imp: 0.08, range: "≈ ±0,1", dir: "Minor" },
        { f: "Temp_us",         imp: 0.06, range: "≈ ±0,1", dir: "Minor" },
      ],
      waterfall: {
        base: 11.731, fx: 3.259, actual: 3.2,
        items: [
          { f: "Nitrate_ds", x: "−0.702", v: -4.02 },
          { f: "DO_ds", x: "0.802", v: -2.31 },
          { f: "Conductivity_ds", x: "−0.403", v: -0.76 },
          { f: "Conductivity_us", x: "−1.14", v: -0.62 },
          { f: "Temp_ds", x: "1.887", v: -0.56 },
          { f: "Nitrate_us", x: "−0.734", v: -0.15 },
          { f: "BOD_us", x: "−0.853", v: -0.13 },
          { f: "pH_us", x: "0.651", v: -0.07 },
          { f: "DO_us", x: "0.762", v: 0.06 },
          { f: "2 fitur lain", x: "", v: 0.1 },
        ],
      },
      isStatic: true,
    };
  }

  // ------------------------------------------------------------------
  // 1. State Global Dashboard (Awalnya Kosong)
  // ------------------------------------------------------------------
  const STATE = {
    sourceName: "",
    isNotebookSample: false,
    rawCount: 0,
    cleanCount: 0,
    typeCount: { US: 0, DS: 0, UNKNOWN: 0 },
    usCount: 0,
    dsCount: 0,
    paired: [],
    rivers: [],
    nTrain: 0,
    nTest: 0,
    trainYearsLabel: "",
    testYearsLabel: "",
    ml: null,
  };

  const charts = {};
  const rendered = {};
  let currentPage = "overview";

  // ------------------------------------------------------------------
  // 2. Utilitas Statistik & Format
  // ------------------------------------------------------------------
  const isNum = (v) => typeof v === "number" && Number.isFinite(v);
  const mean = (a) => (a.length ? a.reduce((s, v) => s + v, 0) / a.length : NaN);
  const median = (a) => {
    if (!a.length) return NaN;
    const s = [...a].sort((x, y) => x - y);
    const m = s.length >> 1;
    return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
  };
  const std = (a) => {
    if (a.length < 2) return 0;
    const m = mean(a);
    return Math.sqrt(a.reduce((s, v) => s + (v - m) ** 2, 0) / (a.length - 1));
  };
  const stdPop = (a) => {
    if (a.length < 2) return 0;
    const m = mean(a);
    return Math.sqrt(a.reduce((s, v) => s + (v - m) ** 2, 0) / a.length);
  };
  function rank(a) {
    const idx = a.map((v, i) => [v, i]).sort((x, y) => x[0] - y[0]);
    const r = new Array(a.length);
    for (let i = 0; i < idx.length;) {
      let j = i;
      while (j + 1 < idx.length && idx[j + 1][0] === idx[i][0]) j++;
      const avg = (i + j) / 2 + 1;
      for (let k = i; k <= j; k++) r[idx[k][1]] = avg;
      i = j + 1;
    }
    return r;
  }
  function pearson(x, y) {
    const mx = mean(x), my = mean(y);
    let sxy = 0, sx = 0, sy = 0;
    for (let i = 0; i < x.length; i++) {
      const a = x[i] - mx, b = y[i] - my;
      sxy += a * b; sx += a * a; sy += b * b;
    }
    if (sx === 0 || sy === 0) return NaN;
    return sxy / Math.sqrt(sx * sy);
  }
  function spearman(rows, a, b) {
    const pr = rows.filter((r) => isNum(r[a]) && isNum(r[b]));
    if (pr.length < 3) return NaN;
    return pearson(rank(pr.map((r) => r[a])), rank(pr.map((r) => r[b])));
  }
  const fmt = (v, d = 2) => (isNum(v) ? v.toLocaleString("id-ID", { minimumFractionDigits: d, maximumFractionDigits: d }) : "–");
  const fmtCell = (v, d = 2) => (isNum(v) ? fmt(v, d) : '<span class="nan">NaN</span>');

  // ------------------------------------------------------------------
  // 3. Parser CSV & Sanitasi Data (CPCB Mentah & Format Berpasangan)
  // ------------------------------------------------------------------
  function parseCSV(text) {
    const rows = [];
    let row = [], field = "", i = 0, inQ = false;
    while (i < text.length) {
      const c = text[i];
      if (inQ) {
        if (c === '"') {
          if (text[i + 1] === '"') { field += '"'; i++; } else inQ = false;
        } else field += c;
      } else if (c === '"') inQ = true;
      else if (c === ",") { row.push(field); field = ""; }
      else if (c === "\n" || c === "\r") {
        if (c === "\r" && text[i + 1] === "\n") i++;
        row.push(field); rows.push(row); row = []; field = "";
      } else field += c;
      i++;
    }
    if (field !== "" || row.length) { row.push(field); rows.push(row); }
    return rows.filter((r) => r.length > 1 || r[0].trim() !== "");
  }

  function toNum(s) {
    if (s === null || s === undefined) return NaN;
    const raw = String(s).trim();
    if (!raw || /^(nan|null|na|n\/a|-)$/i.test(raw)) return NaN;
    const t = raw.replace(/[^\d.-]+/g, "");
    if (t === "" || !/^-?(\d+\.?\d*|\.\d+)$/.test(t)) return NaN;
    return parseFloat(t);
  }
  const validRange = (v, lo, hi) => !isNum(v) || (v >= lo && v <= hi);

  const MAPPING = [
    ["Temp", "Temp"], ["D.O. (mg/l)", "DO"], ["PH", "pH"], ["CONDUCTIVITY", "Conductivity"],
    ["B.O.D. (mg/l)", "BOD"], ["NITRATENAN N+ NITRITENANN (mg/l)", "Nitrate"],
    ["FECAL COLIFORM (MPN/100ml)", "Fecal_Coliform"], ["TOTAL COLIFORM (MPN/100ml)Mean", "Total_Coliform"],
    ["year", "Year"], ["LOCATIONS", "Location"], ["STATION CODE", "Station_Code"],
  ];

  function stationType(loc) {
    const u = String(loc).toUpperCase();
    const us = /(U\/S|U\\S|UPSTREAM|UPPER|\bU\s*\/\s*S\b)/.test(u);
    const ds = /(D\/S|D\\S|DOWNSTREAM|LOWER|\bD\s*\/\s*S\b)/.test(u);
    if (us && !ds) return "US";
    if (ds && !us) return "DS";
    return "UNKNOWN";
  }
  function riverKey(loc) {
    let s = String(loc).replace(/["']/g, "").toUpperCase();
    s = s.replace(/^(RIVER|R\.)\s+/, "");
    s = s.replace(/^(U\/S|D\/S|U\\S|D\\S|UPSTREAM|DOWNSTREAM)\s+(OF\s+)?/, "");
    s = s.replace(/^(RIVER|R\.)\s+/, "");
    const tokens = s.split(/\b(AT|NEAR|ON|AFTER|BEFORE|D\/S|U\/S|D\\S|U\\S|D\/S\.|U\/S\.)\b/);
    const river = tokens[0].trim();
    const words = river.split(/\s+/).filter((w) => w && w.length > 2 && w !== "RIVER" && w !== "THE");
    return words.length ? words.slice(0, 2).join(" ") : river.slice(0, 10).trim();
  }

  function parseAnyCSV(text) {
    const table = parseCSV(text);
    if (table.length < 2) throw new Error("File CSV kosong atau tidak memiliki baris data.");
    const rawHeader = table[0].map((h) => h.trim().replace(/^\uFEFF/, ""));
    const lowerSet = new Set(rawHeader.map((h) => h.toLowerCase()));

    // Cek apakah format sudah berpasangan (paired CSV)
    const isPairedFormat =
      (lowerSet.has("bod_ds") || lowerSet.has("target_bod_ds")) &&
      (lowerSet.has("river_key") || lowerSet.has("sungai") || lowerSet.has("river"));

    if (isPairedFormat) {
      const idx = Object.fromEntries(rawHeader.map((h, i) => [h.toLowerCase(), i]));
      const getVal = (r, keys) => {
        for (const k of keys) if (k in idx) return r[idx[k]];
        return "";
      };
      const rows = [];
      for (const r of table.slice(1)) {
        const yr = toNum(getVal(r, ["year", "tahun"]));
        const rk = String(getVal(r, ["river_key", "sungai", "river"]) || "").trim().toUpperCase();
        const bodDs = toNum(getVal(r, ["target_bod_ds", "bod_ds"]));
        if (!isNum(yr) || !rk || !isNum(bodDs)) continue;
        const o = {
          Year: Math.trunc(yr),
          River_Key: rk,
          Location_ds: String(getVal(r, ["location_ds", "lokasi_ds"]) || `${rk} AT D/S`).trim(),
          Location_us: String(getVal(r, ["location_us", "lokasi_us"]) || `${rk} AT U/S`).trim(),
        };
        CORE.forEach((p) => {
          o[p + "_ds"] = toNum(getVal(r, [p.toLowerCase() + "_ds"]));
          o[p + "_us"] = toNum(getVal(r, [p.toLowerCase() + "_us"]));
        });
        o.BOD_ds = bodDs;
        o.target_BOD_ds = bodDs;
        if (!validRange(o.pH_ds, 0, 14) || !validRange(o.pH_us, 0, 14)) continue;
        if (!validRange(o.DO_ds, 0, 25) || !validRange(o.DO_us, 0, 25)) continue;
        if (!validRange(o.BOD_ds, 0, 500) || !validRange(o.BOD_us, 0, 500)) continue;
        rows.push(o);
      }
      if (!rows.length) throw new Error("Tidak ada baris valid yang terbaca. Pastikan kolom Year, River_Key, dan BOD_ds terisi.");
      return {
        rawCount: table.length - 1,
        cleanCount: rows.length,
        typeCount: { US: rows.length, DS: rows.length, UNKNOWN: 0 },
        usCount: rows.length,
        dsCount: rows.length,
        paired: rows,
      };
    }

    // Format mentah CPCB (replikasi persis Cell 2 & 3 notebook)
    const header = rawHeader.map((h) => {
      for (const [k, v] of MAPPING) if (h.includes(k)) return v;
      if (/^do$/i.test(h)) return "DO";
      if (/^ph$/i.test(h)) return "pH";
      if (/^bod$/i.test(h)) return "BOD";
      if (/^nitrate$/i.test(h)) return "Nitrate";
      if (/^conductivity$/i.test(h)) return "Conductivity";
      if (/^location$/i.test(h)) return "Location";
      if (/^year$/i.test(h)) return "Year";
      return h;
    });
    const rawRows = table.slice(1).map((r) => Object.fromEntries(header.map((h, j) => [h, r[j] !== undefined ? r[j] : ""])));
    const NUMERIC = ["Temp", "DO", "pH", "Conductivity", "BOD", "Nitrate", "Fecal_Coliform", "Total_Coliform", "Year"];

    let df = rawRows.map((r) => {
      const o = { ...r };
      NUMERIC.forEach((c) => { if (c in o) o[c] = toNum(o[c]); });
      return o;
    });
    df = df.filter((r) => isNum(r.Year) && r.Location !== "" && r.Location != null);
    df.forEach((r) => (r.Year = Math.trunc(r.Year)));
    df = df.filter((r) => validRange(r.pH, 0, 14) && validRange(r.DO, 0, 25) && validRange(r.BOD, 0, 500));

    df.forEach((r) => { r.Station_Type = stationType(r.Location); r.River_Key = riverKey(r.Location); });
    const dfValid = df.filter((r) => r.River_Key.length >= 2);
    const typeCount = { US: 0, DS: 0, UNKNOWN: 0 };
    dfValid.forEach((r) => typeCount[r.Station_Type]++);

    const dfUS = dfValid.filter((r) => r.Station_Type === "US");
    const dfDS = dfValid.filter((r) => r.Station_Type === "DS" && isNum(r.BOD));

    const usIndex = new Map();
    dfUS.forEach((r) => {
      const k = r.River_Key + "||" + r.Year;
      if (!usIndex.has(k)) usIndex.set(k, []);
      usIndex.get(k).push(r);
    });
    const paired = [];
    dfDS.forEach((d) => {
      (usIndex.get(d.River_Key + "||" + d.Year) || []).forEach((u) => {
        const o = { Year: d.Year, River_Key: d.River_Key, Location_ds: d.Location, Location_us: u.Location };
        CORE.forEach((p) => { o[p + "_ds"] = d[p]; o[p + "_us"] = u[p]; });
        o.target_BOD_ds = d.BOD;
        paired.push(o);
      });
    });

    if (!paired.length) {
      throw new Error("Tidak ditemukan pasangan stasiun Hulu (U/S) & Hilir (D/S) pada sungai & tahun yang sama. Gunakan format CPCB atau Template CSV Berpasangan.");
    }
    return { rawCount: rawRows.length, cleanCount: df.length, typeCount, usCount: dfUS.length, dsCount: dfDS.length, paired };
  }

  // ------------------------------------------------------------------
  // 4. Engine Machine Learning & SHAP Ringan (Client-Side JS)
  //    Dipakai otomatis saat user mengunggah CSV baru / input manual
  // ------------------------------------------------------------------
  function mulberry32(seed) {
    let a = seed >>> 0;
    return function () {
      a |= 0; a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function fitPreprocess(Xtr, Xte) {
    const nTr = Xtr.length, d = Xtr[0].length;
    const colMeans = Array.from({ length: d }, (_, j) => {
      const vals = Xtr.map((r) => r[j]).filter(isNum);
      return vals.length ? mean(vals) : 0;
    });
    const k = Math.min(5, Math.max(1, nTr));
    function imputeRow(row, ref) {
      if (row.every(isNum)) return row.slice();
      const out = row.slice();
      for (let j = 0; j < d; j++) {
        if (isNum(out[j])) continue;
        const dists = [];
        for (let i = 0; i < ref.length; i++) {
          if (!isNum(ref[i][j])) continue;
          let sumSq = 0, cnt = 0;
          for (let m = 0; m < d; m++) {
            if (isNum(row[m]) && isNum(ref[i][m])) {
              const diff = row[m] - ref[i][m];
              sumSq += diff * diff; cnt++;
            }
          }
          dists.push([cnt ? sumSq / cnt : Infinity, ref[i][j]]);
        }
        dists.sort((a, b) => a[0] - b[0]);
        const top = dists.slice(0, k);
        out[j] = top.length ? mean(top.map((x) => x[1])) : colMeans[j];
      }
      return out;
    }
    const impTr = Xtr.map((r) => imputeRow(r, Xtr));
    const impTe = Xte.map((r) => imputeRow(r, Xtr));
    const mu = Array.from({ length: d }, (_, j) => mean(impTr.map((r) => r[j])));
    const sd = Array.from({ length: d }, (_, j) => {
      const s = stdPop(impTr.map((r) => r[j]));
      return s > 1e-9 ? s : 1;
    });
    const scale = (M) => M.map((r) => r.map((v, j) => (v - mu[j]) / sd[j]));
    return { Xtr: scale(impTr), Xte: scale(impTe) };
  }

  function buildTree(X, y, idxs, depth, maxDepth, minSplit, maxFeat, rng, regLambda = 0) {
    const n = idxs.length;
    const sumY = idxs.reduce((s, i) => s + y[i], 0);
    const val = sumY / (n + regLambda);
    if (depth >= maxDepth || n < minSplit) return { leaf: true, val };
    const meanY = sumY / n;
    let baseVar = 0;
    for (const i of idxs) { const diff = y[i] - meanY; baseVar += diff * diff; }
    if (baseVar < 1e-9) return { leaf: true, val };

    const d = X[0].length;
    let feats = Array.from({ length: d }, (_, j) => j);
    if (maxFeat < d) {
      for (let i = feats.length - 1; i > 0; i--) {
        const j = Math.floor(rng() * (i + 1));
        [feats[i], feats[j]] = [feats[j], feats[i]];
      }
      feats = feats.slice(0, maxFeat);
    }

    let bestGain = 0, bestF = -1, bestThr = 0, bestL = null, bestR = null;
    for (const f of feats) {
      const sorted = idxs.slice().sort((a, b) => X[a][f] - X[b][f]);
      let sumL = 0;
      const step = Math.max(1, Math.floor(n / 20));
      for (let k = 0; k < n - 1; k++) {
        sumL += y[sorted[k]];
        if (k % step !== 0 && k !== n - 2) continue;
        if (X[sorted[k]][f] === X[sorted[k + 1]][f]) continue;
        const nL = k + 1, nR = n - nL;
        const sumR = sumY - sumL;
        const gain = (sumL * sumL) / (nL + regLambda) + (sumR * sumR) / (nR + regLambda) - (sumY * sumY) / (n + regLambda);
        if (gain > bestGain) {
          bestGain = gain;
          bestF = f;
          bestThr = (X[sorted[k]][f] + X[sorted[k + 1]][f]) / 2;
          bestL = sorted.slice(0, nL);
          bestR = sorted.slice(nL);
        }
      }
    }
    if (bestF === -1 || !bestL.length || !bestR.length) return { leaf: true, val };
    return {
      leaf: false, f: bestF, thr: bestThr,
      left: buildTree(X, y, bestL, depth + 1, maxDepth, minSplit, maxFeat, rng, regLambda),
      right: buildTree(X, y, bestR, depth + 1, maxDepth, minSplit, maxFeat, rng, regLambda),
    };
  }

  function predictTree(node, row) {
    while (!node.leaf) node = row[node.f] <= node.thr ? node.left : node.right;
    return node.val;
  }

  function fitRF(X, y, seed, nTrees = 28, maxDepth = 6) {
    const rng = mulberry32(seed);
    const n = X.length, d = X[0].length;
    const maxFeat = Math.max(1, Math.round(Math.sqrt(d) * 1.3));
    const trees = [];
    for (let t = 0; t < nTrees; t++) {
      const boot = Array.from({ length: n }, () => Math.floor(rng() * n));
      trees.push(buildTree(X, y, boot, 0, maxDepth, 2, maxFeat, rng, 0));
    }
    return { predict: (row) => mean(trees.map((tr) => predictTree(tr, row))) };
  }

  function fitGBDT(X, y, seed, nTrees = 28, lr = 0.1, maxDepth = 3, regLambda = 2) {
    const rng = mulberry32(seed);
    const n = X.length, d = X[0].length;
    const base = mean(y);
    const pred = new Array(n).fill(base);
    const trees = [];
    const allIdx = Array.from({ length: n }, (_, i) => i);
    for (let t = 0; t < nTrees; t++) {
      const res = y.map((yi, i) => yi - pred[i]);
      const tr = buildTree(X, res, allIdx, 0, maxDepth, 2, d, rng, regLambda);
      trees.push(tr);
      for (let i = 0; i < n; i++) pred[i] += lr * predictTree(tr, X[i]);
    }
    return {
      predict: (row) => {
        let s = base;
        for (const tr of trees) s += lr * predictTree(tr, row);
        return s;
      },
    };
  }

  function metrics(yTrue, yPred) {
    const n = yTrue.length;
    const my = mean(yTrue);
    let sse = 0, sst = 0, sae = 0;
    for (let i = 0; i < n; i++) {
      const e = yTrue[i] - yPred[i];
      sse += e * e; sae += Math.abs(e);
      const d = yTrue[i] - my; sst += d * d;
    }
    const rmse = Math.sqrt(sse / n);
    const mae = sae / n;
    const r2 = sst > 1e-9 ? 1 - sse / sst : 0;
    return { r2, rmse, mae };
  }

  function computeDynamicML(paired) {
    const trainRows = paired.filter((r) => r.split === "train");
    const testRows = paired.filter((r) => r.split === "test");
    if (trainRows.length < 3 || testRows.length < 1) return null;

    const getMat = (rows, feats) => rows.map((r) => feats.map((f) => r[f]));
    const yTr = trainRows.map((r) => r.target_BOD_ds);
    const yTe = testRows.map((r) => r.target_BOD_ds);

    const prepA = fitPreprocess(getMat(trainRows, FEAT_A), getMat(testRows, FEAT_A));
    const prepB = fitPreprocess(getMat(trainRows, FEAT_B), getMat(testRows, FEAT_B));

    const seeds = [42, 43, 44, 45, 46];
    function evalMulti(type, prep) {
      const r2s = [], rmses = [], maes = [];
      let lastModel = null, lastPred = null;
      for (const s of seeds) {
        let model;
        if (type === "Dummy") { const m = mean(yTr); model = { predict: () => m }; }
        else if (type === "RF") model = fitRF(prep.Xtr, yTr, s);
        else model = fitGBDT(prep.Xtr, yTr, s);
        const yp = prep.Xte.map((row) => model.predict(row));
        const m = metrics(yTe, yp);
        r2s.push(m.r2); rmses.push(m.rmse); maes.push(m.mae);
        lastModel = model; lastPred = yp;
      }
      const acc = calcAccMetrics(yTe, lastPred);
      return {
        r2: [mean(r2s), stdPop(r2s)],
        rmse: [mean(rmses), stdPop(rmses)],
        mae: [mean(maes), stdPop(maes)],
        mape: acc.mape, smape: acc.smape, accSmape: acc.accSmape, clsAcc: acc.clsAcc, cm: acc.cm,
        lastModel, lastPred,
      };
    }

    const dmy = evalMulti("Dummy", prepA);
    const rfA = evalMulti("RF", prepA);
    const rfB = evalMulti("RF", prepB);
    const xgbA = evalMulti("XGB", prepA);
    const xgbB = evalMulti("XGB", prepB);

    const deltaRF = rfA.rmse[0] > 1e-9 ? ((rfA.rmse[0] - rfB.rmse[0]) / rfA.rmse[0]) * 100 : 0;
    const deltaXGB = xgbA.rmse[0] > 1e-9 ? ((xgbA.rmse[0] - xgbB.rmse[0]) / xgbA.rmse[0]) * 100 : 0;
    const fmtDelta = (v) => (v >= 0 ? "+" : "") + v.toFixed(2) + "%";

    const list = [
      { key: "Dummy",      name: "Baseline Naif (Dummy Regressor)",          short: "Dummy", algo: "Dummy", scen: "-", ...dmy,  delta: "N/A" },
      { key: "RF_Scen_A",  name: "Random Forest (Skenario A – Hilir Saja)",     short: "RF-A",  algo: "RF",    scen: "A", ...rfA,  delta: "Ref. (RF)" },
      { key: "RF_Scen_B",  name: "Random Forest (Skenario B – Integrasi Hulu)", short: "RF-B",  algo: "RF",    scen: "B", ...rfB,  delta: fmtDelta(deltaRF) },
      { key: "XGB_Scen_A", name: "XGBoost/GBDT (Skenario A – Hilir Saja)",      short: "XGB-A", algo: "XGB",   scen: "A", ...xgbA, delta: "Ref. (XGB)" },
      { key: "XGB_Scen_B", name: "XGBoost/GBDT (Skenario B – Integrasi Hulu)",  short: "XGB-B", algo: "XGB",   scen: "B", ...xgbB, delta: fmtDelta(deltaXGB) },
    ];
    const map = Object.fromEntries(list.map((r) => [r.key, r]));
    const best = map.RF_Scen_B.rmse[0] <= map.XGB_Scen_B.rmse[0] ? map.RF_Scen_B : map.XGB_Scen_B;

    // Hitung Monte-Carlo Shapley values pada data uji untuk model terbaik Skenario B
    const model = best.lastModel;
    const bg = prepB.Xtr;
    const baseVal = mean(bg.map((r) => model.predict(r)));
    const d = FEAT_B.length;
    const nPerm = 20;
    const rng = mulberry32(1234);
    const shapMatrix = prepB.Xte.map((x) => {
      const phi = new Array(d).fill(0);
      for (let p = 0; p < nPerm; p++) {
        const z = bg[Math.floor(rng() * bg.length)];
        const order = Array.from({ length: d }, (_, j) => j);
        for (let i = d - 1; i > 0; i--) {
          const j = Math.floor(rng() * (i + 1));
          [order[i], order[j]] = [order[j], order[i]];
        }
        const cur = z.slice();
        let prevPred = model.predict(cur);
        for (const f of order) {
          cur[f] = x[f];
          const nextPred = model.predict(cur);
          phi[f] += nextPred - prevPred;
          prevPred = nextPred;
        }
      }
      return phi.map((v) => v / nPerm);
    });

    const shapRank = FEAT_B.map((f, j) => {
      const vals = shapMatrix.map((row) => row[j]);
      const xs = prepB.Xte.map((row) => row[j]);
      const imp = mean(vals.map(Math.abs));
      const mn = Math.min(...vals), mx = Math.max(...vals);
      const corr = xs.length >= 3 ? pearson(xs, vals) : 0;
      const dir = !isNum(corr) || Math.abs(corr) < 0.15 ? "Non-linear / minor" : corr > 0 ? "Tinggi ➜ BOD naik" : "Tinggi ➜ BOD turun";
      return { f, imp, range: `${mn.toFixed(2)} s.d. ${mx >= 0 ? "+" : ""}${mx.toFixed(2)}`, dir, idx: j };
    }).sort((a, b) => b.imp - a.imp);

    const topUs = shapRank.find((s) => s.f.endsWith("_us")) || shapRank[0];

    return {
      list, map, deltaRF, deltaXGB, best, cm: best.cm,
      yTe, yPred: best.lastPred, testRows,
      XteScaled: prepB.Xte,
      baseVal, shapMatrix, shapRank, topUs,
      isStatic: false,
    };
  }

  // ------------------------------------------------------------------
  // 5. Chart.js Defaults & Plugin Error Bar
  // ------------------------------------------------------------------
  if (window.Chart) {
    Chart.defaults.font.family = "Inter, 'Segoe UI', system-ui, sans-serif";
    Chart.defaults.font.size = 12;
    Chart.defaults.color = "#5b7083";
    Chart.defaults.plugins.legend.labels.boxWidth = 12;
    Chart.defaults.maintainAspectRatio = false;
    Chart.register({
      id: "errorBars",
      afterDatasetsDraw(chart) {
        const ctx = chart.ctx;
        chart.data.datasets.forEach((ds, di) => {
          if (!ds.errors) return;
          const meta = chart.getDatasetMeta(di);
          meta.data.forEach((bar, i) => {
            const e = ds.errors[i];
            if (!e) return;
            const y = chart.scales.y;
            const v = ds.data[i];
            const top = y.getPixelForValue(v + e), bot = y.getPixelForValue(v - e);
            ctx.save(); ctx.strokeStyle = "#0f2a3d"; ctx.lineWidth = 1.4;
            ctx.beginPath(); ctx.moveTo(bar.x, top); ctx.lineTo(bar.x, bot);
            ctx.moveTo(bar.x - 6, top); ctx.lineTo(bar.x + 6, top);
            ctx.moveTo(bar.x - 6, bot); ctx.lineTo(bar.x + 6, bot); ctx.stroke(); ctx.restore();
          });
        });
      },
    });
  }

  function destroyCharts() {
    Object.keys(charts).forEach((k) => {
      if (charts[k]) { charts[k].destroy(); delete charts[k]; }
    });
  }
  function makeChart(id, cfg) {
    if (!window.Chart) return;
    if (charts[id]) charts[id].destroy();
    const el = $(id);
    if (el) charts[id] = new Chart(el, cfg);
  }

  // ------------------------------------------------------------------
  // 6. Manajemen Data (Muat, Tambah, Kosongkan)
  // ------------------------------------------------------------------
  function assignSplits(paired, isNotebookSample) {
    paired.sort((a, b) => a.Year - b.Year || (a.River_Key < b.River_Key ? -1 : a.River_Key > b.River_Key ? 1 : 0));
    const n = paired.length;
    if (isNotebookSample) {
      paired.forEach((r) => (r.split = r.Year <= 2011 ? "train" : "test"));
    } else if (n < 4) {
      paired.forEach((r) => (r.split = "train"));
    } else {
      const le2011 = paired.filter((r) => r.Year <= 2011).length;
      const ge2012 = n - le2011;
      if (le2011 >= 3 && ge2012 >= 2 && ge2012 / n >= 0.15 && ge2012 / n <= 0.55) {
        paired.forEach((r) => (r.split = r.Year <= 2011 ? "train" : "test"));
      } else {
        const cut = Math.max(3, Math.floor(n * 0.7));
        paired.forEach((r, i) => (r.split = i < cut ? "train" : "test"));
      }
    }
    const trY = paired.filter((r) => r.split === "train").map((r) => r.Year);
    const teY = paired.filter((r) => r.split === "test").map((r) => r.Year);
    const yrSpan = (arr) => (!arr.length ? "–" : Math.min(...arr) === Math.max(...arr) ? `${arr[0]}` : `${Math.min(...arr)}–${Math.max(...arr)}`);
    STATE.nTrain = trY.length;
    STATE.nTest = teY.length;
    STATE.trainYearsLabel = yrSpan(trY);
    STATE.testYearsLabel = yrSpan(teY);
  }

  function refreshDashboard() {
    destroyCharts();
    Object.keys(rendered).forEach((k) => delete rendered[k]);

    if (!STATE.paired.length) {
      document.body.classList.add("no-data");
      $("source-title").textContent = "Belum ada dataset dimuat";
      $("source-sub").textContent = "Unggah file CSV untuk menampilkan grafik dan ringkasan data.";
      $("side-source").textContent = "Belum ada data";
      $("side-best").textContent = "–";
      return;
    }

    STATE.rivers = [...new Set(STATE.paired.map((r) => r.River_Key))].sort();
    assignSplits(STATE.paired, STATE.isNotebookSample);
    STATE.ml = STATE.isNotebookSample ? getNotebookResults() : computeDynamicML(STATE.paired);

    document.body.classList.remove("no-data");
    $("source-title").textContent = STATE.sourceName;
    $("source-sub").textContent = `${STATE.paired.length} pasangan Hulu–Hilir · ${STATE.rivers.length} sungai unik · ${STATE.nTrain} latih / ${STATE.nTest} uji`;
    $("side-source").textContent = STATE.sourceName;
    $("side-best").textContent = STATE.ml ? `${STATE.ml.best.name.replace(/\s*\(.*\)/, "")} – Skenario ${STATE.ml.best.scen}` : "Menunggu ≥ 4 data";

    show(currentPage);
  }

  function applyParsedData(parsed, sourceName, { append = false, isNotebookSample = false } = {}) {
    if (append && STATE.paired.length) {
      STATE.paired = STATE.paired.concat(parsed.paired);
      STATE.rawCount += parsed.rawCount;
      STATE.cleanCount += parsed.cleanCount;
      STATE.typeCount.US += parsed.typeCount.US;
      STATE.typeCount.DS += parsed.typeCount.DS;
      STATE.typeCount.UNKNOWN += parsed.typeCount.UNKNOWN;
      STATE.usCount += parsed.usCount;
      STATE.dsCount += parsed.dsCount;
      if (!STATE.sourceName.includes(sourceName)) {
        STATE.sourceName = `${STATE.sourceName} + ${sourceName}`;
      }
      STATE.isNotebookSample = false;
    } else {
      STATE.paired = parsed.paired.slice();
      STATE.rawCount = parsed.rawCount;
      STATE.cleanCount = parsed.cleanCount;
      STATE.typeCount = { ...parsed.typeCount };
      STATE.usCount = parsed.usCount;
      STATE.dsCount = parsed.dsCount;
      STATE.sourceName = sourceName;
      STATE.isNotebookSample = isNotebookSample;
    }
    refreshDashboard();
  }

  function clearAllData() {
    STATE.sourceName = "";
    STATE.isNotebookSample = false;
    STATE.rawCount = 0;
    STATE.cleanCount = 0;
    STATE.typeCount = { US: 0, DS: 0, UNKNOWN: 0 };
    STATE.usCount = 0;
    STATE.dsCount = 0;
    STATE.paired = [];
    STATE.rivers = [];
    STATE.nTrain = 0;
    STATE.nTest = 0;
    STATE.ml = null;
    refreshDashboard();
  }

  // ------------------------------------------------------------------
  // 7. Render Halaman: RINGKASAN
  // ------------------------------------------------------------------
  function renderOverview() {
    $("ov-sub").textContent = STATE.isNotebookSample
      ? "Indikator utama dari alur pemrosesan data dan eksperimen pada pemrosesan_data.ipynb."
      : `Indikator utama yang dihitung secara langsung dari data aktif (${STATE.sourceName}).`;

    $("k-raw").textContent = STATE.rawCount.toLocaleString("id-ID");
    $("k-raw-sub").textContent = `${STATE.cleanCount.toLocaleString("id-ID")} baris setelah sanitasi`;
    $("k-pair").textContent = STATE.paired.length;
    $("k-pair-sub").textContent = `${STATE.dsCount} hilir × ${STATE.usCount} hulu (per tahun)`;
    $("k-river").textContent = STATE.rivers.length;
    $("k-split").textContent = `${STATE.nTrain} / ${STATE.nTest}`;
    $("k-split-sub").textContent = `${STATE.trainYearsLabel} / ${STATE.testYearsLabel}`;
    $("ov-n").textContent = STATE.paired.length;

    if (!STATE.ml) {
      $("k-r2").textContent = "–";
      $("k-r2-sub").textContent = "Minimal 4 pasangan data untuk pelatihan ML";
      $("k-acc").textContent = "–";
      $("k-acc-sub").textContent = "–";
      $("k-rmse").textContent = "–";
      $("k-mae").textContent = "–";
      $("k-delta").textContent = "–";
      $("k-delta-sub").textContent = "Tambahkan lebih banyak data";
      $("ov-findings").innerHTML = `<li>Data berhasil dimuat (${STATE.paired.length} pasangan). Tambahkan minimal <b>4 pasangan data</b> (atau unggah CSV) untuk menjalankan pelatihan & evaluasi Machine Learning serta SHAP.</li>`;
      return;
    }

    const { map: R, best: BEST } = STATE.ml;
    $("k-r2").textContent = BEST.r2[0].toFixed(3);
    $("k-r2-sub").textContent = BEST.name.replace(/\s*\(.*\)/, "") + " · Skenario " + BEST.scen;
    $("k-acc").textContent = BEST.clsAcc.toFixed(2) + "%";
    $("k-acc-sub").textContent = `100−sMAPE: ${BEST.accSmape.toFixed(2)}%`;
    $("k-rmse").textContent = BEST.rmse[0].toFixed(3);
    $("k-mae").textContent = BEST.mae[0].toFixed(3);
    const bestDelta = Math.abs(STATE.ml.deltaXGB) >= Math.abs(STATE.ml.deltaRF) ? R.XGB_Scen_B.delta : R.RF_Scen_B.delta;
    $("k-delta").innerHTML = `<span class="${bestDelta.startsWith("+") ? "up" : "down"}">${bestDelta}</span>`;
    $("k-delta-sub").textContent = `RF: ${R.RF_Scen_B.delta} · XGB: ${R.XGB_Scen_B.delta}`;

    const topUs = STATE.ml.shapRank.find((s) => s.f.endsWith("_us"));
    $("ov-findings").innerHTML = `
      <li><b>${BEST.name}</b> mencapai <b>R² ${BEST.r2[0].toFixed(3)}</b>, <b>RMSE ${BEST.rmse[0].toFixed(3)} mg/L</b>, dan <b>Akurasi Kelas BOD ${BEST.clsAcc.toFixed(2)}%</b> (100−sMAPE: ${BEST.accSmape.toFixed(2)}%).</li>
      <li>Integrasi fitur hulu menghasilkan ΔRMSE sebesar <b>${R.RF_Scen_B.delta}</b> (RF) dan <b>${R.XGB_Scen_B.delta}</b> (XGBoost/GBDT).</li>
      <li>Baseline naif (Dummy) hanya mencapai akurasi kelas <b>${R.Dummy.clsAcc.toFixed(2)}%</b> (RMSE ${R.Dummy.rmse[0].toFixed(3)} mg/L).</li>
      <li>SHAP menunjukkan <b>${STATE.ml.shapRank[0].f}</b> paling dominan secara global${topUs ? `, serta <b>${topUs.f}</b> sebagai fitur hulu terpenting` : ""}.</li>`;

    makeChart("ov-rmse", {
      type: "bar",
      data: {
        labels: ["Random Forest", "XGBoost / GBDT"],
        datasets: [
          { label: "Skenario A (Hilir saja)", data: [R.RF_Scen_A.rmse[0], R.XGB_Scen_A.rmse[0]], errors: [R.RF_Scen_A.rmse[1], R.XGB_Scen_A.rmse[1]], backgroundColor: "#f9a8d4", borderRadius: 6 },
          { label: "Skenario B (Integrasi hulu)", data: [R.RF_Scen_B.rmse[0], R.XGB_Scen_B.rmse[0]], errors: [R.RF_Scen_B.rmse[1], R.XGB_Scen_B.rmse[1]], backgroundColor: COLORS.primary2, borderRadius: 6 },
        ],
      },
      options: {
        plugins: {
          legend: { position: "bottom" },
          tooltip: { callbacks: { label: (c) => `${c.dataset.label}: ${c.raw.toFixed(3)} ± ${c.dataset.errors[c.dataIndex].toFixed(3)} mg/L` } },
        },
        scales: { y: { beginAtZero: true, title: { display: true, text: "RMSE (mg/L)" } }, x: { grid: { display: false } } },
      },
    });
  }

  // ------------------------------------------------------------------
  // 8. Render Halaman: DATA
  // ------------------------------------------------------------------
  function renderData() {
    const { paired, rivers, typeCount } = STATE;
    $("d-sub").textContent = `Seluruh angka di halaman ini dihitung langsung dari data aktif (${STATE.sourceName}).`;

    makeChart("d-type", {
      type: "doughnut",
      data: {
        labels: ["Hulu (U/S)", "Hilir (D/S)", "Tidak teridentifikasi"],
        datasets: [{ data: [typeCount.US, typeCount.DS, typeCount.UNKNOWN], backgroundColor: [COLORS.us, COLORS.ds, "#cbd5e1"], borderWidth: 2 }],
      },
      options: { cutout: "62%", plugins: { legend: { position: "right" } } },
    });

    const years = [...new Set(paired.map((r) => r.Year))].sort((a, b) => a - b);
    const yc = years.map((y) => paired.filter((r) => r.Year === y).length);
    const yColors = years.map((y) => {
      const hasTest = paired.some((r) => r.Year === y && r.split === "test");
      return hasTest ? COLORS.accent : COLORS.primary2;
    });
    makeChart("d-year", {
      type: "bar",
      data: { labels: years, datasets: [{ label: "Pasangan", data: yc, backgroundColor: yColors, borderRadius: 5 }] },
      options: { plugins: { legend: { display: false } }, scales: { x: { grid: { display: false } }, y: { beginAtZero: true, ticks: { precision: 0 } } } },
    });

    const rc = rivers.map((rv) => [rv, paired.filter((r) => r.River_Key === rv).length]).sort((a, b) => b[1] - a[1]);
    makeChart("d-river", {
      type: "bar",
      data: { labels: rc.map((x) => x[0]), datasets: [{ data: rc.map((x) => x[1]), backgroundColor: COLORS.primary, borderRadius: 4 }] },
      options: { indexAxis: "y", plugins: { legend: { display: false } }, scales: { x: { beginAtZero: true, ticks: { precision: 0 } }, y: { grid: { display: false }, ticks: { font: { size: 10.5 } } } } },
    });

    const cols = FEAT_B.slice().concat(["target_BOD_ds"]);
    const miss = cols.map((c) => (paired.filter((r) => !isNum(r[c])).length / paired.length) * 100);
    makeChart("d-missing", {
      type: "bar",
      data: { labels: cols, datasets: [{ label: "% kosong", data: miss, backgroundColor: cols.map((c) => (c === "target_BOD_ds" ? COLORS.accent : featColor(c))), borderRadius: 4 }] },
      options: { indexAxis: "y", plugins: { legend: { display: false }, tooltip: { callbacks: { label: (c) => `${c.raw.toFixed(1)}% kosong` } } }, scales: { x: { beginAtZero: true, max: Math.max(10, Math.ceil(Math.max(...miss) / 10) * 10), ticks: { callback: (v) => v + "%" } }, y: { grid: { display: false } } } },
    });

    const sel = $("d-param");
    sel.innerHTML = CORE.map((p) => `<option value="${p}" ${p === "BOD" ? "selected" : ""}>${p}${UNITS[p] ? " (" + UNITS[p] + ")" : ""}</option>`).join("");
    const drawCompare = () => {
      const p = sel.value;
      const avg = (rv, suf) => { const v = paired.filter((r) => r.River_Key === rv && isNum(r[p + suf])).map((r) => r[p + suf]); return v.length ? mean(v) : null; };
      makeChart("d-compare", {
        type: "bar",
        data: {
          labels: rivers,
          datasets: [
            { label: `${p} Hulu (U/S)`, data: rivers.map((rv) => avg(rv, "_us")), backgroundColor: COLORS.us, borderRadius: 4 },
            { label: `${p} Hilir (D/S)`, data: rivers.map((rv) => avg(rv, "_ds")), backgroundColor: COLORS.ds, borderRadius: 4 },
          ],
        },
        options: {
          plugins: { legend: { position: "bottom" }, tooltip: { callbacks: { label: (c) => `${c.dataset.label}: ${c.raw == null ? "tidak ada data" : fmt(c.raw, 2)} ${UNITS[p]}` } } },
          scales: { x: { grid: { display: false }, ticks: { font: { size: 10 }, maxRotation: 60, minRotation: 40 } }, y: { beginAtZero: true, title: { display: true, text: `${p} ${UNITS[p]}` } } },
        },
      });
    };
    sel.onchange = drawCompare;
    drawCompare();

    const fr = $("d-filter-river");
    fr.innerHTML = '<option value="">Semua sungai</option>' + rivers.map((r) => `<option>${r}</option>`).join("");
    let splitFilter = "";
    document.querySelectorAll("#d-filter-split button").forEach((b) => {
      b.classList.toggle("active", b.dataset.v === "");
      b.onclick = () => {
        document.querySelectorAll("#d-filter-split button").forEach((x) => x.classList.remove("active"));
        b.classList.add("active"); splitFilter = b.dataset.v; drawTable();
      };
    });
    const tcols = [
      ["Year", "Tahun"], ["River_Key", "Sungai"], ["split", "Set"], ["target_BOD_ds", "BOD hilir (target)"],
      ...FEAT_A.map((f) => [f, f]), ...CORE.map((p) => [p + "_us", p + "_us"]), ["Location_ds", "Lokasi hilir"], ["Location_us", "Lokasi hulu"],
    ];
    function drawTable() {
      const q = $("d-search").value.trim().toUpperCase();
      const rows = paired.filter((r) =>
        (!fr.value || r.River_Key === fr.value) && (!splitFilter || r.split === splitFilter) &&
        (!q || (r.Location_ds + " " + r.Location_us + " " + r.River_Key).toUpperCase().includes(q)));
      $("d-table-info").textContent = `Menampilkan ${rows.length} dari ${paired.length} baris pasangan · diurutkan kronologis (Tahun, Sungai).`;
      const head = "<thead><tr>" + tcols.map(([k, l]) => `<th class="${/_us|_ds/.test(k) ? "num" : ""}">${l}</th>`).join("") + "</tr></thead>";
      const body = rows.map((r) => "<tr>" + tcols.map(([k]) => {
        if (k === "split") return `<td><span class="pill ${r.split}">${r.split === "train" ? "Latih" : "Uji"}</span></td>`;
        if (k === "Location_ds" || k === "Location_us") return `<td class="muted" title="${r[k]}">${String(r[k]).slice(0, 48)}${String(r[k]).length > 48 ? "…" : ""}</td>`;
        if (k === "Year" || k === "River_Key") return `<td>${k === "River_Key" ? "<b>" + r[k] + "</b>" : r[k]}</td>`;
        return `<td class="num">${fmtCell(r[k], k.startsWith("Conductivity") ? 1 : 2)}</td>`;
      }).join("") + "</tr>").join("");
      $("d-table").innerHTML = head + "<tbody>" + body + "</tbody>";
    }
    fr.onchange = drawTable;
    $("d-search").value = "";
    $("d-search").oninput = drawTable;
    drawTable();
  }

  // ------------------------------------------------------------------
  // 9. Render Halaman: EDA
  // ------------------------------------------------------------------
  function renderEDA() {
    const { paired } = STATE;
    const y = paired.map((r) => r.target_BOD_ds);
    const yTr = paired.filter((r) => r.split === "train").map((r) => r.target_BOD_ds);
    const yTe = paired.filter((r) => r.split === "test").map((r) => r.target_BOD_ds);
    const stat = (label, val, sub) => `<div class="card kpi"><div class="label">${label}</div><div class="value">${val}</div><div class="sub">${sub}</div></div>`;
    $("eda-stats").innerHTML =
      stat("Rata-rata BOD hilir", fmt(mean(y)), `Median ${fmt(median(y))} mg/L`) +
      stat("Simpangan baku", fmt(std(y)), "mg/L") +
      stat("Rentang", `${fmt(Math.min(...y), 1)} – ${fmt(Math.max(...y), 1)}`, "mg/L (min – maks)") +
      stat("Rata-rata Latih / Uji", `${fmt(mean(yTr), 1)} / ${yTe.length ? fmt(mean(yTe), 1) : "–"}`, "mg/L");

    const mn = Math.min(...y), mx = Math.max(...y);
    const nb = Math.min(20, Math.max(5, Math.ceil(Math.sqrt(y.length) * 1.5)));
    const w = mx > mn ? (mx - mn) / nb : 1;
    const bins = (arr) => { const c = new Array(nb).fill(0); arr.forEach((v) => c[Math.min(nb - 1, Math.floor((v - mn) / w))]++); return c; };
    const labels = Array.from({ length: nb }, (_, i) => (mn + w * (i + 0.5)).toFixed(1));
    makeChart("e-hist", {
      type: "bar",
      data: { labels, datasets: [
        { label: `Latih (${STATE.trainYearsLabel})`, data: bins(yTr), backgroundColor: COLORS.primary2, stack: "s" },
        { label: `Uji (${STATE.testYearsLabel})`, data: bins(yTe), backgroundColor: COLORS.accent, stack: "s" },
      ] },
      options: {
        plugins: { legend: { position: "bottom" } },
        scales: { x: { stacked: true, categoryPercentage: 1, barPercentage: 0.95, title: { display: true, text: "BOD hilir (mg/L)" }, grid: { display: false } }, y: { stacked: true, beginAtZero: true, ticks: { precision: 0 }, title: { display: true, text: "Frekuensi" } } },
      },
    });

    const fs = $("e-feat");
    fs.innerHTML = FEAT_B.map((f) => `<option ${f === "Nitrate_ds" ? "selected" : ""}>${f}</option>`).join("");
    const drawScatter = () => {
      const f = fs.value;
      const pts = (s) => paired.filter((r) => r.split === s && isNum(r[f])).map((r) => ({ x: r[f], y: r.target_BOD_ds, rv: r.River_Key, yr: r.Year }));
      const rho = spearman(paired, f, "target_BOD_ds");
      $("e-rho").innerHTML = `<b>ρ Spearman = ${fmt(rho, 3)}</b>`;
      makeChart("e-scatter", {
        type: "scatter",
        data: { datasets: [
          { label: "Latih", data: pts("train"), backgroundColor: "rgba(8,145,178,.65)", pointRadius: 4.5 },
          { label: "Uji", data: pts("test"), backgroundColor: "rgba(245,158,11,.8)", pointRadius: 4.5 },
        ] },
        options: {
          plugins: { legend: { display: false }, tooltip: { callbacks: { label: (c) => `${c.raw.rv} (${c.raw.yr}) · ${f}=${fmt(c.raw.x)} · BOD=${fmt(c.raw.y)}` } } },
          scales: { x: { title: { display: true, text: f } }, y: { title: { display: true, text: "BOD hilir (mg/L)" }, beginAtZero: true } },
        },
      });
    };
    fs.onchange = drawScatter;
    drawScatter();

    const hcols = [...CORE.map((p) => p + "_ds"), ...CORE.map((p) => p + "_us")];
    const M = hcols.map((a) => hcols.map((b) => spearman(paired, a, b)));
    const color = (v) => {
      if (!isNum(v)) return "#f1f5f9";
      const a = Math.abs(v);
      return v >= 0 ? `rgba(14,116,144,${0.08 + a * 0.85})` : `rgba(219,39,119,${0.08 + a * 0.85})`;
    };
    const heat = $("e-heat");
    heat.style.gridTemplateColumns = `110px repeat(${hcols.length}, minmax(38px, 1fr))`;
    let html = "<div></div>" + hcols.map((c) => `<div class="ht" style="color:${featColor(c)}">${c === "BOD_ds" ? "BOD_ds ★" : c}</div>`).join("");
    hcols.forEach((a, i) => {
      html += `<div class="hl" style="color:${featColor(a)}">${a === "BOD_ds" ? "BOD_ds ★" : a}</div>`;
      hcols.forEach((b, j) => {
        const v = M[i][j];
        html += `<div class="hc" title="${a} × ${b}: ρ = ${fmt(v, 3)}" style="background:${color(v)};color:${isNum(v) && Math.abs(v) > 0.55 ? "#fff" : "#0f2a3d"}">${isNum(v) ? v.toFixed(2) : "–"}</div>`;
      });
    });
    heat.innerHTML = html + `<div></div><div style="grid-column: span ${hcols.length}; font-size:11.5px; color:#5b7083; margin-top:6px">★ BOD_ds = target. Biru = korelasi positif, merah muda = negatif (butuh ≥ 3 pasang observasi lengkap).</div>`;

    const corr = FEAT_B.map((f) => [f, spearman(paired, f, "target_BOD_ds")]).sort((a, b) => (Math.abs(b[1]) || 0) - (Math.abs(a[1]) || 0));
    makeChart("e-corrbar", {
      type: "bar",
      data: { labels: corr.map((c) => c[0]), datasets: [{ data: corr.map((c) => (isNum(c[1]) ? c[1] : 0)), backgroundColor: corr.map((c) => featColor(c[0])), borderRadius: 4 }] },
      options: { indexAxis: "y", plugins: { legend: { display: false }, tooltip: { callbacks: { label: (c) => `ρ = ${fmt(corr[c.dataIndex][1], 3)}` } } }, scales: { x: { min: -1, max: 1, title: { display: true, text: "ρ Spearman terhadap BOD hilir" } }, y: { grid: { display: false } } } },
    });
  }

  // ------------------------------------------------------------------
  // 10. Render Halaman: METODOLOGI
  // ------------------------------------------------------------------
  function renderMethod() {
    const { paired, nTrain, nTest } = STATE;
    $("m-scenA").innerHTML = FEAT_A.map((f) => `<span class="chip ds">${f}</span>`).join("");
    $("m-scenB").innerHTML = FEAT_B.map((f) => `<span class="chip ${f.endsWith("_us") ? "us" : "ds"}">${f}</span>`).join("");
    makeChart("m-split", {
      type: "bar",
      data: { labels: ["Data"], datasets: [
        { label: `Latih ${STATE.trainYearsLabel} (${nTrain}; ${((nTrain / paired.length) * 100).toFixed(1)}%)`, data: [nTrain], backgroundColor: COLORS.primary2 },
        { label: `Uji ${STATE.testYearsLabel} (${nTest}; ${((nTest / paired.length) * 100).toFixed(1)}%)`, data: [nTest], backgroundColor: COLORS.accent },
      ] },
      options: { indexAxis: "y", plugins: { legend: { position: "bottom", labels: { font: { size: 11 } } } }, scales: { x: { stacked: true, display: false, max: paired.length }, y: { stacked: true, display: false } } },
    });
  }

  // ------------------------------------------------------------------
  // 11. Render Halaman: MODEL
  // ------------------------------------------------------------------
  function renderModel() {
    if (!STATE.ml) {
      $("mo-warn").classList.remove("hidden");
      $("mo-warn").innerHTML = `<h4>Data belum mencukupi untuk pelatihan model</h4>Minimal <b>4 pasangan data</b> diperlukan agar pemisahan data Latih dan Uji dapat dilakukan. Saat ini tersedia <b>${STATE.paired.length}</b> pasangan. Tambahkan data melalui tombol <b>Upload CSV</b> atau <b>Input Manual</b>.`;
      $("mo-body").classList.add("hidden");
      return;
    }
    $("mo-warn").classList.add("hidden");
    $("mo-body").classList.remove("hidden");

    const { list: RESULTS, best: BEST, deltaRF, deltaXGB, isStatic } = STATE.ml;
    $("mo-sub").textContent = isStatic
      ? "Rekapitulasi hasil eksperimen notebook pada data uji (2012–2014). Rata-rata ± simpangan baku dari 5 seed."
      : `Hasil pelatihan & evaluasi langsung di browser pada data uji (${STATE.nTest} sampel, ${STATE.testYearsLabel}) dengan 5 random seed.`;

    const pm = (a) => `${a[0].toFixed(3)} <span class="muted">± ${a[1].toFixed(3)}</span>`;
    $("mo-table").innerHTML =
      `<thead><tr><th>Model & Skenario</th><th class="num">R²</th><th class="num">RMSE (mg/L)</th><th class="num">MAE (mg/L)</th><th class="num">ΔRMSE (%)</th><th class="num">Akurasi Kelas BOD (%)</th><th class="num">100−sMAPE (%)</th><th class="num">sMAPE (%)</th><th class="num">MAPE (%)</th></tr></thead><tbody>` +
      RESULTS.map((r) => `<tr class="${r === BEST ? "best" : ""}"><td>${r === BEST ? "🏆 " : ""}${r.name}</td><td class="num">${pm(r.r2)}</td><td class="num">${pm(r.rmse)}</td><td class="num">${pm(r.mae)}</td><td class="num">${/^\+/.test(r.delta) ? `<span class="up">${r.delta}</span>` : /^-/.test(r.delta) ? `<span class="down">${r.delta}</span>` : r.delta}</td><td class="num"><b>${r.clsAcc.toFixed(2)}%</b></td><td class="num">${r.accSmape.toFixed(2)}%</td><td class="num muted">${r.smape.toFixed(2)}%</td><td class="num muted">${r.mape.toFixed(2)}%</td></tr>`).join("") +
      "</tbody>";

    const lbl = RESULTS.map((r) => r.short);
    const col = RESULTS.map((r) => (r.algo === "Dummy" ? COLORS.grey : r.scen === "A" ? "#f9a8d4" : COLORS.primary2));
    const bar = (id, key, beginZero) => makeChart(id, {
      type: "bar",
      data: { labels: lbl, datasets: [{ data: RESULTS.map((r) => r[key][0]), errors: RESULTS.map((r) => r[key][1]), backgroundColor: col, borderRadius: 6 }] },
      options: {
        plugins: { legend: { display: false }, tooltip: { callbacks: { title: (c) => RESULTS[c[0].dataIndex].name, label: (c) => `${c.raw.toFixed(3)} ± ${RESULTS[c.dataIndex][key][1].toFixed(3)}` } } },
        scales: { x: { grid: { display: false } }, y: { beginAtZero: beginZero } },
      },
    });
    bar("mo-r2", "r2", false);
    bar("mo-rmse", "rmse", true);
    bar("mo-mae", "mae", true);

    // Grafik Perbandingan Akurasi (%)
    makeChart("mo-acc", {
      type: "bar",
      data: {
        labels: lbl,
        datasets: [
          { label: "Akurasi Kelas BOD (%)", data: RESULTS.map((r) => r.clsAcc), backgroundColor: COLORS.good, borderRadius: 6 },
          { label: "Akurasi 100−sMAPE (%)", data: RESULTS.map((r) => r.accSmape), backgroundColor: COLORS.primary2, borderRadius: 6 },
        ],
      },
      options: {
        plugins: {
          legend: { position: "bottom" },
          tooltip: { callbacks: { title: (c) => RESULTS[c[0].dataIndex].name, label: (c) => `${c.dataset.label}: ${c.raw.toFixed(2)}%` } },
        },
        scales: { x: { grid: { display: false } }, y: { beginAtZero: true, max: 100, ticks: { callback: (v) => v + "%" } } },
      },
    });

    // Confusion Matrix & Classification Report (Model Terbaik)
    const cm = STATE.ml.cm;
    $("mo-cm-hint").textContent = `${BEST.name} — Akurasi keseluruhan ${BEST.clsAcc.toFixed(2)}% (N = ${cm.flat().reduce((a, b) => a + b, 0)}).`;
    $("mo-cm").innerHTML = `<table class="cm-table">
      <thead><tr><th>Aktual \\ Prediksi</th>${BOD_LABELS.map((l) => `<th>${l}</th>`).join("")}</tr></thead>
      <tbody>${cm.map((row, i) => `<tr><th class="row-h">${BOD_LABELS[i]}</th>${row.map((v, j) => `<td class="${v === 0 ? "zero" : i === j ? "diag" : "off"}">${v}</td>`).join("")}</tr>`).join("")}</tbody>
    </table>`;

    const clsRows = BOD_LABELS.map((label, i) => {
      const tp = cm[i][i];
      const support = cm[i].reduce((a, b) => a + b, 0);
      const predSum = cm.reduce((a, row) => a + row[i], 0);
      const prec = predSum ? tp / predSum : 0;
      const rec = support ? tp / support : 0;
      const f1 = prec + rec ? (2 * prec * rec) / (prec + rec) : 0;
      return `<tr><td><b>${label}</b></td><td class="num">${(prec * 100).toFixed(1)}%</td><td class="num">${(rec * 100).toFixed(1)}%</td><td class="num">${(f1 * 100).toFixed(1)}%</td><td class="num muted">${support}</td></tr>`;
    }).join("");
    $("mo-cls-report").innerHTML = `<thead><tr><th>Kategori BOD</th><th class="num">Precision</th><th class="num">Recall</th><th class="num">F1-Score</th><th class="num">Support</th></tr></thead><tbody>${clsRows}</tbody>`;

    makeChart("mo-delta", {
      type: "bar",
      data: { labels: ["Random Forest", "XGBoost / GBDT"], datasets: [{ data: [deltaRF, deltaXGB], backgroundColor: [deltaRF >= 0 ? COLORS.good : COLORS.bad, deltaXGB >= 0 ? "#34d399" : "#f87171"], borderRadius: 6 }] },
      options: { indexAxis: "y", plugins: { legend: { display: false }, tooltip: { callbacks: { label: (c) => `ΔRMSE = ${c.raw >= 0 ? "+" : ""}${c.raw.toFixed(2)}%` } } }, scales: { x: { ticks: { callback: (v) => v + "%" } }, y: { grid: { display: false } } } },
    });

    $("mo-insight").innerHTML = `<h4>Interpretasi</h4>
      <ul>
        <li>Model terbaik: <b>${BEST.name}</b> (RMSE = ${BEST.rmse[0].toFixed(3)} mg/L, R² = ${BEST.r2[0].toFixed(3)}).</li>
        <li>Perubahan RMSE Skenario A ➜ B: RF <b>${deltaRF >= 0 ? "+" : ""}${deltaRF.toFixed(2)}%</b>, XGBoost/GBDT <b>${deltaXGB >= 0 ? "+" : ""}${deltaXGB.toFixed(2)}%</b>.</li>
        <li>Nilai positif menunjukkan informasi stasiun hulu membantu menurunkan galat prediksi BOD hilir.</li>
      </ul>`;

    if (isStatic) {
      $("mo-res-static").classList.remove("hidden");
      $("mo-res-dynamic").classList.add("hidden");
      $("mo-res-hint").textContent = "Random Forest Skenario B pada data uji. Klik gambar untuk memperbesar.";
      $("mo-res-notes").innerHTML = `<h4>Pembacaan residual</h4>
        <ul>
          <li>Prediksi cukup akurat pada kelompok BOD rendah (&lt; 5 mg/L) dengan residual mendekati nol.</li>
          <li>Pada kelompok BOD tinggi (20–30 mg/L) sebaran residual melebar (±5 mg/L).</li>
          <li>Pola dua klaster mengikuti distribusi target yang bimodal.</li>
        </ul>`;
    } else {
      $("mo-res-static").classList.add("hidden");
      $("mo-res-dynamic").classList.remove("hidden");
      $("mo-res-hint").textContent = `${BEST.name} pada data uji (${STATE.nTest} sampel).`;
      const { yTe, yPred, testRows } = STATE.ml;
      const mn = Math.min(...yTe, ...yPred), mx = Math.max(...yTe, ...yPred);
      makeChart("mo-avp", {
        type: "scatter",
        data: { datasets: [
          { label: "Sampel uji", data: yTe.map((v, i) => ({ x: v, y: yPred[i], lbl: `${testRows[i].River_Key} (${testRows[i].Year})` })), backgroundColor: "rgba(14,116,144,.75)", pointRadius: 5 },
          { label: "Ideal 1:1", type: "line", data: [{ x: mn, y: mn }, { x: mx, y: mx }], borderColor: COLORS.bad, borderDash: [6, 4], pointRadius: 0, fill: false },
        ] },
        options: {
          plugins: { legend: { position: "bottom" }, tooltip: { callbacks: { label: (c) => c.raw.lbl ? `${c.raw.lbl}: Aktual=${c.raw.x.toFixed(2)}, Pred=${c.raw.y.toFixed(2)}` : "Garis Ideal 1:1" } } },
          scales: { x: { title: { display: true, text: "BOD Aktual (mg/L)" } }, y: { title: { display: true, text: "BOD Prediksi (mg/L)" } } },
        },
      });
      const res = yTe.map((v, i) => v - yPred[i]);
      makeChart("mo-res", {
        type: "scatter",
        data: { datasets: [
          { label: "Residual", data: yPred.map((p, i) => ({ x: p, y: res[i], lbl: `${testRows[i].River_Key} (${testRows[i].Year})` })), backgroundColor: "rgba(219,39,119,.75)", pointRadius: 5 },
          { label: "Nol", type: "line", data: [{ x: Math.min(...yPred), y: 0 }, { x: Math.max(...yPred), y: 0 }], borderColor: "#0f2a3d", borderDash: [5, 4], pointRadius: 0, fill: false },
        ] },
        options: {
          plugins: { legend: { position: "bottom" } },
          scales: { x: { title: { display: true, text: "BOD Prediksi (mg/L)" } }, y: { title: { display: true, text: "Residual (Aktual − Prediksi)" } } },
        },
      });
      const maxAbs = Math.max(...res.map(Math.abs));
      $("mo-res-notes").innerHTML = `<h4>Ringkasan galat residual</h4>
        <ul>
          <li>Rata-rata residual: <b>${fmt(mean(res), 2)} mg/L</b> · Galat absolut maksimum: <b>${fmt(maxAbs, 2)} mg/L</b>.</li>
          <li>Titik yang mendekati garis putus-putus merah (1:1) menandakan prediksi semakin akurat.</li>
        </ul>`;
    }
  }

  // ------------------------------------------------------------------
  // 12. Render Halaman: SHAP
  // ------------------------------------------------------------------
  function renderSHAP() {
    if (!STATE.ml) {
      $("sh-warn").classList.remove("hidden");
      $("sh-warn").innerHTML = `<h4>Analisis SHAP belum tersedia</h4>Minimal <b>4 pasangan data</b> diperlukan untuk melatih model Skenario B dan menghitung kontribusi SHAP. Tambahkan data baru terlebih dahulu.`;
      $("sh-body").classList.add("hidden");
      return;
    }
    $("sh-warn").classList.add("hidden");
    $("sh-body").classList.remove("hidden");

    const { shapRank, isStatic, best } = STATE.ml;
    $("sh-sub").innerHTML = `Interpretasi model terbaik Skenario B (<b>${best.name}</b>) pada data uji yang telah diimputasi & distandarisasi.`;

    $("sh-rank").innerHTML =
      `<thead><tr><th>#</th><th>Fitur</th><th>Lokasi</th><th class="num">Rentang SHAP (mg/L)</th><th>Arah pengaruh</th></tr></thead><tbody>` +
      shapRank.map((s, i) => `<tr><td>${i + 1}</td><td><b style="color:${featColor(s.f)}">${s.f}</b></td><td><span class="pill ${s.f.endsWith("_us") ? "us" : "ds"}">${s.f.endsWith("_us") ? "Hulu" : "Hilir"}</span></td><td class="num">${s.range}</td><td class="muted">${s.dir}</td></tr>`).join("") +
      "</tbody>";

    function drawWaterfall(base, fx, actual, items) {
      const rev = items.slice().reverse();
      const labels = ["E[f(X)] nilai dasar"], data = [[0, base]], bg = [COLORS.grey], vals = [base];
      let cur = base;
      rev.forEach((it) => {
        const nxt = cur + it.v;
        labels.push(it.x ? `${it.f} = ${it.x}` : it.f);
        data.push([Math.min(cur, nxt), Math.max(cur, nxt)]);
        bg.push(it.v < 0 ? "#0ea5e9" : "#f43f5e");
        vals.push(it.v);
        cur = nxt;
      });
      labels.push("f(x) prediksi"); data.push([0, fx]); bg.push("#475569"); vals.push(fx);
      labels.reverse(); data.reverse(); bg.reverse(); vals.reverse();
      makeChart("sh-water", {
        type: "bar",
        data: { labels, datasets: [{ data, backgroundColor: bg, borderRadius: 4, borderSkipped: false }] },
        options: {
          indexAxis: "y",
          plugins: {
            legend: { display: false },
            tooltip: { callbacks: { label: (c) => {
              const v = vals[c.dataIndex], l = labels[c.dataIndex];
              if (l.startsWith("E[f(X)]")) return `Nilai dasar: ${v.toFixed(3)} mg/L`;
              if (l.startsWith("f(x)")) return `Prediksi: ${v.toFixed(3)} mg/L (aktual ${actual.toFixed(2)})`;
              return `Kontribusi SHAP: ${v > 0 ? "+" : ""}${v.toFixed(2)} mg/L`;
            } } },
          },
          scales: { x: { title: { display: true, text: "Prediksi BOD hilir (mg/L)" } }, y: { grid: { display: false }, ticks: { font: { size: 11 } } } },
        },
      });
    }

    if (isStatic) {
      $("sh-sum-static").classList.remove("hidden");
      $("sh-sum-dynamic").classList.add("hidden");
      $("sh-dep-static").classList.remove("hidden");
      $("sh-dep-dynamic").classList.add("hidden");
      $("sh-sample").classList.add("hidden");
      $("sh-sum-hint").textContent = "Setiap titik = satu sampel uji. Warna = nilai fitur (merah tinggi, biru rendah).";
      $("sh-dep-hint").textContent = "Efek non-linear DO_us terhadap BOD hilir, diwarnai oleh Conductivity_us.";
      const wf = STATE.ml.waterfall;
      $("sh-wf-hint").textContent = `Sampel Uji #0: dari E[f(X)] = ${wf.base.toFixed(3)} mg/L menuju f(x) = ${wf.fx.toFixed(3)} mg/L (aktual ${wf.actual.toFixed(2)} mg/L).`;
      drawWaterfall(wf.base, wf.fx, wf.actual, wf.items);
    } else {
      $("sh-sum-static").classList.add("hidden");
      $("sh-sum-dynamic").classList.remove("hidden");
      $("sh-dep-static").classList.add("hidden");
      $("sh-dep-dynamic").classList.remove("hidden");
      $("sh-sample").classList.remove("hidden");
      $("sh-sum-hint").textContent = "Rata-rata kontribusi absolut mean(|SHAP|) pada data uji.";
      makeChart("sh-imp", {
        type: "bar",
        data: {
          labels: shapRank.map((s) => s.f),
          datasets: [{ label: "mean(|SHAP|)", data: shapRank.map((s) => s.imp), backgroundColor: shapRank.map((s) => featColor(s.f)), borderRadius: 5 }],
        },
        options: {
          indexAxis: "y",
          plugins: { legend: { display: false }, tooltip: { callbacks: { label: (c) => `mean(|SHAP|) = ${c.raw.toFixed(3)} mg/L` } } },
          scales: { x: { beginAtZero: true, title: { display: true, text: "mean(|SHAP|) (mg/L)" } }, y: { grid: { display: false } } },
        },
      });

      // Dependence plot untuk fitur hulu paling berpengaruh
      const { topUs, XteScaled, shapMatrix, testRows, baseVal, yTe, yPred } = STATE.ml;
      $("sh-dep-hint").textContent = `Efek fitur hulu paling berpengaruh (${topUs.f}, nilai terstandarisasi) terhadap kontribusi SHAP.`;
      makeChart("sh-dep", {
        type: "scatter",
        data: { datasets: [{
          label: topUs.f,
          data: XteScaled.map((r, i) => ({ x: r[topUs.idx], y: shapMatrix[i][topUs.idx], lbl: `${testRows[i].River_Key} (${testRows[i].Year})` })),
          backgroundColor: "rgba(37,99,235,.75)", pointRadius: 5,
        }] },
        options: {
          plugins: { legend: { display: false }, tooltip: { callbacks: { label: (c) => `${c.raw.lbl}: z=${c.raw.x.toFixed(2)}, SHAP=${c.raw.y >= 0 ? "+" : ""}${c.raw.y.toFixed(2)}` } } },
          scales: { x: { title: { display: true, text: `${topUs.f} (z-score)` } }, y: { title: { display: true, text: `Nilai SHAP ${topUs.f}` } } },
        },
      });

      // Dropdown pilih sampel uji untuk Waterfall
      const sel = $("sh-sample");
      sel.innerHTML = testRows.map((r, i) => `<option value="${i}">Sampel #${i} — ${r.River_Key} (${r.Year})</option>`).join("");
      const drawSampleWf = () => {
        const i = Number(sel.value) || 0;
        const phi = shapMatrix[i];
        const xScaled = XteScaled[i];
        const items = FEAT_B.map((f, j) => ({ f, x: xScaled[j].toFixed(2), v: phi[j] }))
          .sort((a, b) => Math.abs(b.v) - Math.abs(a.v))
          .slice(0, 10);
        $("sh-wf-hint").textContent = `Sampel #${i} (${testRows[i].River_Key}, ${testRows[i].Year}): E[f(X)] = ${baseVal.toFixed(2)} ➜ f(x) = ${yPred[i].toFixed(2)} mg/L (aktual ${yTe[i].toFixed(2)} mg/L).`;
        drawWaterfall(baseVal, yPred[i], yTe[i], items);
      };
      sel.onchange = drawSampleWf;
      drawSampleWf();
    }

    const topGlobal = shapRank[0];
    const topUsFeat = shapRank.find((s) => s.f.endsWith("_us")) || shapRank[0];
    const secondUs = shapRank.filter((s) => s.f.endsWith("_us"))[1];
    $("sh-hydro").innerHTML = `
      <div class="insight"><h4>1. Fitur dominan: ${topGlobal.f}</h4>${topGlobal.f} memiliki kontribusi SHAP terbesar (${topGlobal.range} mg/L) dengan pola: ${topGlobal.dir.toLowerCase()}.</div>
      <div class="insight"><h4>2. Sinyal hulu utama: ${topUsFeat.f}</h4>${topUsFeat.f} adalah fitur stasiun hulu paling berpengaruh (${topUsFeat.range} mg/L), menunjukkan kontribusi dinamika aliran dari hulu ke hilir.</div>
      <div class="insight"><h4>3. Kontribusi fitur hulu lain</h4>${secondUs ? `${secondUs.f} turut berkontribusi (${secondUs.range} mg/L). ` : ""}Integrasi parameter hulu pada Skenario B membantu model menangkap beban pencemar lintas-stasiun.</div>`;
  }

  // ------------------------------------------------------------------
  // 13. Modal Unggah File CSV
  // ------------------------------------------------------------------
  const modal = $("input-modal");
  const dz = $("dropzone");
  const btnLoadCsv = $("btn-load-csv");
  let pendingFile = null;

  function resetDropzone() {
    pendingFile = null;
    $("csv-file").value = "";
    dz.classList.remove("has-file", "drag");
    $("drop-title").textContent = "Pilih file CSV atau tarik ke sini";
    $("drop-sub").textContent = "Format: .csv dengan kolom standar CPCB (water_dataX.csv) atau pasangan Hulu–Hilir";
    btnLoadCsv.disabled = true;
    $("csv-msg").className = "msg";
  }

  function openModal() {
    resetDropzone();
    modal.classList.add("open");
    modal.setAttribute("aria-hidden", "false");
  }
  function closeModal() {
    modal.classList.remove("open");
    modal.setAttribute("aria-hidden", "true");
    resetDropzone();
  }
  function showMsg(id, text, ok = true) {
    const el = $(id);
    el.textContent = text;
    el.className = "msg " + (ok ? "ok" : "err");
  }

  function selectFile(file) {
    if (!file) return;
    if (!/\.csv$/i.test(file.name) && file.type && !file.type.includes("csv") && !file.type.includes("text")) {
      showMsg("csv-msg", "Mohon pilih file berformat .csv.", false);
      return;
    }
    pendingFile = file;
    const kb = (file.size / 1024).toFixed(1);
    dz.classList.add("has-file");
    $("drop-title").textContent = file.name;
    $("drop-sub").textContent = `${kb} KB · Klik "Muat CSV" untuk memproses data`;
    btnLoadCsv.disabled = false;
    $("csv-msg").className = "msg";
  }

  $("btn-open-upload").onclick = openModal;
  $("modal-close").onclick = closeModal;
  $("modal-cancel").onclick = closeModal;
  modal.onclick = (e) => { if (e.target === modal) closeModal(); };
  $("btn-clear-data").onclick = clearAllData;

  $("csv-file").onchange = (e) => selectFile(e.target.files[0]);
  dz.ondragover = (e) => { e.preventDefault(); dz.classList.add("drag"); };
  dz.ondragleave = () => dz.classList.remove("drag");
  dz.ondrop = (e) => { e.preventDefault(); dz.classList.remove("drag"); selectFile(e.dataTransfer.files[0]); };

  btnLoadCsv.onclick = () => {
    if (!pendingFile) return;
    const file = pendingFile;
    const reader = new FileReader();
    reader.onload = () => {
      try {
        const text = String(reader.result || "");
        const parsed = parseAnyCSV(text);
        const isOrigSample = parsed.rawCount === 1991 && parsed.paired.length === 159;
        applyParsedData(parsed, file.name, { append: false, isNotebookSample: isOrigSample });
        closeModal();
      } catch (err) {
        showMsg("csv-msg", "Gagal membaca CSV: " + err.message, false);
      }
    };
    reader.onerror = () => showMsg("csv-msg", "Gagal membaca file dari perangkat.", false);
    reader.readAsText(file);
  };

  // Unduh contoh CSV (mengunduh water_dataX.csv jika tersedia, atau template berpasangan)
  $("btn-dl-template").onclick = () => {
    const content = window.RAW_CSV || [
      "Year,River_Key,Location_us,Location_ds,DO_us,pH_us,Conductivity_us,BOD_us,Nitrate_us,Temp_us,DO_ds,pH_ds,Conductivity_ds,BOD_ds,Nitrate_ds,Temp_ds",
      "2020,CILIWUNG,CILIWUNG AT U/S KATULAMPA,CILIWUNG AT D/S MANGGARAI,6.8,7.2,180,2.1,0.8,25.5,4.2,7.4,410,8.5,3.2,27.2",
      "2021,CILIWUNG,CILIWUNG AT U/S KATULAMPA,CILIWUNG AT D/S MANGGARAI,6.5,7.1,210,2.6,1.1,26.0,3.9,7.5,460,10.2,4.0,27.8",
      "2022,BRANTAS,BRANTAS AT U/S MALANG,BRANTAS AT D/S SURABAYA,7.1,7.3,220,1.8,0.6,26.1,5.1,7.6,390,6.4,2.4,28.0",
      "2023,BRANTAS,BRANTAS AT U/S MALANG,BRANTAS AT D/S SURABAYA,6.9,7.2,240,2.2,0.9,26.3,4.8,7.5,430,7.8,2.9,28.2",
      "2024,CILIWUNG,CILIWUNG AT U/S KATULAMPA,CILIWUNG AT D/S MANGGARAI,6.4,7.0,250,3.0,1.4,26.2,3.5,7.6,510,12.1,4.8,28.1",
    ].join("\r\n");
    const blob = new Blob([content], { type: "text/csv;charset=utf-8;" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = window.RAW_CSV ? "water_dataX.csv" : "contoh_kualitas_air.csv";
    a.click();
    URL.revokeObjectURL(a.href);
  };

  // ------------------------------------------------------------------
  // 14. Navigasi, Lightbox & Inisialisasi Awal (Kosong)
  // ------------------------------------------------------------------
  const renderers = { overview: renderOverview, data: renderData, eda: renderEDA, method: renderMethod, model: renderModel, shap: renderSHAP };
  function show(page) {
    if (!renderers[page]) page = "overview";
    currentPage = page;
    document.querySelectorAll("#nav button[data-page]").forEach((b) => b.classList.toggle("active", b.dataset.page === page));
    document.querySelectorAll("section.page").forEach((s) => s.classList.toggle("active", s.id === "page-" + page));
    if (STATE.paired.length && !rendered[page]) {
      renderers[page]();
      rendered[page] = true;
    }
    history.replaceState(null, "", "#" + page);
    window.scrollTo({ top: 0, behavior: "smooth" });
  }
  document.querySelectorAll("#nav button[data-page]").forEach((b) => (b.onclick = () => show(b.dataset.page)));

  const lb = $("lightbox");
  document.querySelectorAll("figure img").forEach((img) => (img.onclick = () => { lb.querySelector("img").src = img.src; lb.classList.add("open"); }));
  lb.onclick = () => lb.classList.remove("open");
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") { lb.classList.remove("open"); closeModal(); }
  });

  if (!window.Chart) {
    document.querySelector(".main").insertAdjacentHTML("afterbegin",
      '<div class="insight warn" style="margin-bottom:14px"><h4>Chart.js gagal dimuat</h4>Grafik membutuhkan koneksi internet (CDN jsdelivr). Tabel & angka tetap ditampilkan.</div>');
  }

  // Mulai dalam keadaan KOSONG (tidak langsung memuat data)
  const initial = (location.hash || "#overview").slice(1);
  currentPage = renderers[initial] ? initial : "overview";
  document.querySelectorAll("#nav button[data-page]").forEach((b) => b.classList.toggle("active", b.dataset.page === currentPage));
  refreshDashboard();

  window.__DASH = STATE;
})();
