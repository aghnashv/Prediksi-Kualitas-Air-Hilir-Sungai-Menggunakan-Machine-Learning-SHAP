/* =============================================================================
 * Dashboard: Pemodelan Prediktif Kualitas Air Hilir Sungai (ML + SHAP)
 * Logika pemrosesan data mereplikasi pemrosesan_data.ipynb (Cell 2–5)
 * ===========================================================================*/

// ----------------------------- 1. CSV PARSER ---------------------------------
function parseCSV(text) {
  const rows = [];
  let row = [], field = '', inQ = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (inQ) {
      if (c === '"') {
        if (text[i + 1] === '"') { field += '"'; i++; } else inQ = false;
      } else field += c;
    } else if (c === '"') inQ = true;
    else if (c === ',') { row.push(field); field = ''; }
    else if (c === '\n' || c === '\r') {
      if (c === '\r' && text[i + 1] === '\n') i++;
      row.push(field); rows.push(row); row = []; field = '';
    } else field += c;
  }
  if (field !== '' || row.length) { row.push(field); rows.push(row); }
  return rows;
}

const PANDAS_NA = new Set(['', '#N/A', '#N/A N/A', '#NA', '-1.#IND', '-1.#QNAN', '-NaN', '-nan',
  '1.#IND', '1.#QNAN', '<NA>', 'N/A', 'NA', 'NULL', 'NaN', 'None', 'n/a', 'nan', 'null']);

// Sanitasi numerik: str.replace(r'[^\d.]+', '') -> pd.to_numeric(errors='coerce')
function toNum(s) {
  if (s == null || PANDAS_NA.has(String(s).trim())) return NaN;
  const t = String(s).replace(/[^\d.]+/g, '');
  if (t === '' || t === '.') return NaN;
  const v = Number(t);
  return Number.isFinite(v) ? v : NaN;
}

// ----------------------------- 2. LOAD & SANITASI ----------------------------
const rawRows = parseCSV(window.RAW_CSV).filter(r => r.length > 1);
const header = rawRows.shift();
const RAW_COUNT = rawRows.length;

const PARAMS = ['DO', 'pH', 'Conductivity', 'BOD', 'Nitrate', 'Temp'];
const COLIDX = { Station_Code: 0, Location: 1, State: 2, Temp: 3, DO: 4, pH: 5, Conductivity: 6, BOD: 7, Nitrate: 8, Year: 11 };

let df = rawRows.map(r => {
  const loc = r[COLIDX.Location];
  const o = { Location: PANDAS_NA.has((loc || '').trim()) ? null : loc, State: r[COLIDX.State], Year: toNum(r[COLIDX.Year]) };
  PARAMS.forEach(p => { o[p] = toNum(r[COLIDX[p]]); });
  return o;
});
df = df.filter(o => !Number.isNaN(o.Year) && o.Location !== null);
df.forEach(o => { o.Year = Math.trunc(o.Year); });
// Filter validitas fisik (Bab 3.3.3)
const inRangeOrNaN = (v, lo, hi) => Number.isNaN(v) || (v >= lo && v <= hi);
df = df.filter(o => inRangeOrNaN(o.pH, 0, 14));
df = df.filter(o => inRangeOrNaN(o.DO, 0, 25));
df = df.filter(o => inRangeOrNaN(o.BOD, 0, 500));

// ----------------------------- 3. PAIRED STATION -----------------------------
function identifyStationType(loc) {
  const u = String(loc).toUpperCase();
  const isUS = /(U\/S|U\\S|UPSTREAM|UPPER|\bU\s*\/\s*S\b)/.test(u);
  const isDS = /(D\/S|D\\S|DOWNSTREAM|LOWER|\bD\s*\/\s*S\b)/.test(u);
  if (isUS && !isDS) return 'US';
  if (isDS && !isUS) return 'DS';
  return 'UNKNOWN';
}

function extractRiverKey(loc) {
  let s = String(loc).replace(/["']/g, '').toUpperCase();
  s = s.replace(/^(RIVER|R\.)\s+/, '');
  s = s.replace(/^(U\/S|D\/S|U\\S|D\\S|UPSTREAM|DOWNSTREAM)\s+(OF\s+)?/, '');
  s = s.replace(/^(RIVER|R\.)\s+/, '');
  const river = s.split(/\b(?:AT|NEAR|ON|AFTER|BEFORE|D\/S|U\/S|D\\S|U\\S|D\/S\.|U\/S\.)\b/)[0].trim();
  const words = river.split(/\s+/).filter(w => w.length > 2 && w !== 'RIVER' && w !== 'THE');
  return words.length ? words.slice(0, 2).join(' ') : river.slice(0, 10).trim();
}

df.forEach(o => { o.Station_Type = identifyStationType(o.Location); o.River_Key = extractRiverKey(o.Location); });
const dfValid = df.filter(o => o.River_Key.length >= 2);
const dfUS = dfValid.filter(o => o.Station_Type === 'US');
const dfDS = dfValid.filter(o => o.Station_Type === 'DS' && !Number.isNaN(o.BOD));

// Inner merge on (River_Key, Year)
const usIndex = new Map();
dfUS.forEach(o => {
  const k = o.River_Key + '|' + o.Year;
  if (!usIndex.has(k)) usIndex.set(k, []);
  usIndex.get(k).push(o);
});
let paired = [];
dfDS.forEach(d => {
  (usIndex.get(d.River_Key + '|' + d.Year) || []).forEach(u => {
    const row = { River_Key: d.River_Key, Year: d.Year, Location_ds: d.Location, Location_us: u.Location };
    PARAMS.forEach(p => { row[p + '_ds'] = d[p]; row[p + '_us'] = u[p]; });
    row.target_BOD_ds = d.BOD;
    row.split = d.Year <= 2011 ? 'train' : 'test';
    paired.push(row);
  });
});
paired.sort((a, b) => a.Year - b.Year || (a.River_Key < b.River_Key ? -1 : a.River_Key > b.River_Key ? 1 : 0));

const rivers = [...new Set(paired.map(r => r.River_Key))].sort();
const years = [...new Set(paired.map(r => r.Year))].sort((a, b) => a - b);
const nTrain = paired.filter(r => r.split === 'train').length;
const nTest = paired.length - nTrain;
console.log(`Pairs: ${paired.length}, rivers: ${rivers.length}, train: ${nTrain}, test: ${nTest}`);

// ----------------------------- HELPERS ---------------------------------------
const fmt = (v, d = 2) => (v == null || Number.isNaN(v)) ? '<span class="muted">NaN</span>' : Number(v).toFixed(d);
const valid = arr => arr.filter(v => !Number.isNaN(v) && v != null);
const mean = arr => { const a = valid(arr); return a.length ? a.reduce((s, v) => s + v, 0) / a.length : NaN; };
const std = arr => { const a = valid(arr), m = mean(a); return a.length > 1 ? Math.sqrt(a.reduce((s, v) => s + (v - m) ** 2, 0) / (a.length - 1)) : NaN; };
const quantile = (arr, q) => { const a = valid(arr).sort((x, y) => x - y); if (!a.length) return NaN; const pos = (a.length - 1) * q, lo = Math.floor(pos), hi = Math.ceil(pos); return a[lo] + (a[hi] - a[lo]) * (pos - lo); };

function rank(arr) {
  const idx = arr.map((v, i) => [v, i]).sort((a, b) => a[0] - b[0]);
  const r = new Array(arr.length);
  for (let i = 0; i < idx.length;) {
    let j = i; while (j + 1 < idx.length && idx[j + 1][0] === idx[i][0]) j++;
    const avg = (i + j) / 2 + 1;
    for (let k = i; k <= j; k++) r[idx[k][1]] = avg;
    i = j + 1;
  }
  return r;
}
function pearson(x, y) {
  const mx = x.reduce((s, v) => s + v, 0) / x.length, my = y.reduce((s, v) => s + v, 0) / y.length;
  let num = 0, dx = 0, dy = 0;
  for (let i = 0; i < x.length; i++) { num += (x[i] - mx) * (y[i] - my); dx += (x[i] - mx) ** 2; dy += (y[i] - my) ** 2; }
  return num / Math.sqrt(dx * dy);
}
function spearman(a, b) {
  const x = [], y = [];
  for (let i = 0; i < a.length; i++) if (!Number.isNaN(a[i]) && !Number.isNaN(b[i])) { x.push(a[i]); y.push(b[i]); }
  if (x.length < 3) return { r: NaN, n: x.length };
  return { r: pearson(rank(x), rank(y)), n: x.length };
}

// Chart.js defaults
Chart.defaults.color = '#8ea6bd';
Chart.defaults.borderColor = 'rgba(33,58,82,.6)';
Chart.defaults.font.family = 'Inter, system-ui, sans-serif';
const C = { ds: '#22d3ee', us: '#a78bfa', teal: '#2dd4bf', blue: '#38bdf8', good: '#34d399', bad: '#f87171', warn: '#fbbf24', gray: '#64748b' };

// ----------------------------- KPI -------------------------------------------
document.getElementById('kpi-raw').textContent = RAW_COUNT.toLocaleString('id-ID');
document.getElementById('kpi-pairs').textContent = paired.length;
document.getElementById('kpi-rivers').textContent = `${rivers.length} sungai unik`;
document.getElementById('kpi-split').textContent = `${nTrain} / ${nTest}`;

// ----------------------------- PAIRING CHARTS --------------------------------
new Chart(document.getElementById('chartYear'), {
  type: 'bar',
  data: {
    labels: years,
    datasets: [
      { label: 'Data Latih', data: years.map(y => y <= 2011 ? paired.filter(r => r.Year === y).length : 0), backgroundColor: C.blue, borderRadius: 4 },
      { label: 'Data Uji', data: years.map(y => y >= 2012 ? paired.filter(r => r.Year === y).length : 0), backgroundColor: C.bad, borderRadius: 4 }
    ]
  },
  options: { scales: { x: { stacked: true }, y: { stacked: true, title: { display: true, text: 'Jumlah pasangan' } } } }
});

const riverStats = rivers.map(rk => {
  const rs = paired.filter(r => r.River_Key === rk);
  return { rk, n: rs.length, ds: mean(rs.map(r => r.BOD_ds)), us: mean(rs.map(r => r.BOD_us)) };
}).sort((a, b) => b.ds - a.ds);
new Chart(document.getElementById('chartRiver'), {
  type: 'bar',
  data: {
    labels: riverStats.map(r => r.rk.replace(/,$/, '')),
    datasets: [
      { label: 'BOD Hulu (U/S)', data: riverStats.map(r => r.us), backgroundColor: C.us, borderRadius: 3 },
      { label: 'BOD Hilir (D/S)', data: riverStats.map(r => r.ds), backgroundColor: C.ds, borderRadius: 3 }
    ]
  },
  options: {
    indexAxis: 'y',
    scales: { x: { title: { display: true, text: 'BOD rata-rata (mg/L)' } }, y: { ticks: { font: { size: 10 } } } },
    plugins: { tooltip: { callbacks: { afterBody: items => `n pasangan = ${riverStats[items[0].dataIndex].n}` } } }
  }
});

// ----------------------------- EXPLORER --------------------------------------
const selRiver = document.getElementById('filterRiver');
const selYear = document.getElementById('filterYear');
const selSplit = document.getElementById('filterSplit');
rivers.forEach(r => selRiver.add(new Option(r.replace(/,$/, ''), r)));
years.forEach(y => selYear.add(new Option(y, y)));

function renderExplorer() {
  const rows = paired.filter(r =>
    (!selRiver.value || r.River_Key === selRiver.value) &&
    (!selYear.value || r.Year === +selYear.value) &&
    (!selSplit.value || r.split === selSplit.value));
  document.getElementById('explorerStats').innerHTML = `
    <div class="mini"><span>Baris</span><b>${rows.length}</b></div>
    <div class="mini"><span>Rata-rata BOD Hilir</span><b>${fmt(mean(rows.map(r => r.BOD_ds)))}</b></div>
    <div class="mini"><span>Rata-rata BOD Hulu</span><b>${fmt(mean(rows.map(r => r.BOD_us)))}</b></div>
    <div class="mini"><span>Rata-rata DO Hilir</span><b>${fmt(mean(rows.map(r => r.DO_ds)))}</b></div>
    <div class="mini"><span>Rata-rata DO Hulu</span><b>${fmt(mean(rows.map(r => r.DO_us)))}</b></div>`;
  const cols = ['DO', 'pH', 'Conductivity', 'Nitrate', 'Temp'];
  document.getElementById('pairTable').innerHTML = `
    <thead><tr><th>Tahun</th><th>Split</th><th>Sungai</th><th>Lokasi Hilir (D/S)</th><th>Lokasi Hulu (U/S)</th>
      <th>🎯 BOD_ds</th><th>BOD_us</th>${cols.map(c => `<th>${c}_ds</th><th>${c}_us</th>`).join('')}</tr></thead>
    <tbody>${rows.map(r => `<tr>
      <td>${r.Year}</td><td><span class="pill ${r.split}">${r.split === 'train' ? 'Latih' : 'Uji'}</span></td>
      <td>${r.River_Key.replace(/,$/, '')}</td>
      <td title="${r.Location_ds}">${r.Location_ds.slice(0, 38)}${r.Location_ds.length > 38 ? '…' : ''}</td>
      <td title="${r.Location_us}">${r.Location_us.slice(0, 38)}${r.Location_us.length > 38 ? '…' : ''}</td>
      <td><b style="color:#fbbf24">${fmt(r.target_BOD_ds)}</b></td><td>${fmt(r.BOD_us)}</td>
      ${cols.map(c => `<td>${fmt(r[c + '_ds'])}</td><td>${fmt(r[c + '_us'])}</td>`).join('')}
    </tr>`).join('')}</tbody>`;
}
[selRiver, selYear, selSplit].forEach(s => s.addEventListener('change', renderExplorer));
renderExplorer();

// ----------------------------- EDA: HISTOGRAM --------------------------------
(function () {
  const y = valid(paired.map(r => r.target_BOD_ds));
  const bins = 20, lo = Math.min(...y), hi = Math.max(...y), w = (hi - lo) / bins;
  const counts = new Array(bins).fill(0);
  y.forEach(v => counts[Math.min(bins - 1, Math.floor((v - lo) / w))]++);
  new Chart(document.getElementById('chartHist'), {
    type: 'bar',
    data: {
      labels: counts.map((_, i) => `${(lo + i * w).toFixed(1)}–${(lo + (i + 1) * w).toFixed(1)}`),
      datasets: [{ label: 'Frekuensi', data: counts, backgroundColor: 'rgba(45,212,191,.75)', borderColor: C.teal, borderWidth: 1, barPercentage: 1, categoryPercentage: 1 }]
    },
    options: {
      plugins: { legend: { display: false }, subtitle: { display: true, text: `n=${y.length} · mean=${mean(y).toFixed(2)} · median=${quantile(y, .5).toFixed(2)} · std=${std(y).toFixed(2)} mg/L` } },
      scales: { x: { title: { display: true, text: 'BOD Hilir (mg/L)' }, ticks: { maxRotation: 60, font: { size: 9 } } }, y: { title: { display: true, text: 'Frekuensi' } } }
    }
  });
})();

// ----------------------------- EDA: SCATTER ----------------------------------
const FEATURES_B = ['DO_ds', 'pH_ds', 'Conductivity_ds', 'Nitrate_ds', 'Temp_ds', 'DO_us', 'pH_us', 'Conductivity_us', 'BOD_us', 'Nitrate_us', 'Temp_us'];
const selFeat = document.getElementById('scatterFeature');
FEATURES_B.forEach(f => selFeat.add(new Option(f + (f.endsWith('_us') ? ' (hulu)' : ' (hilir)'), f)));
selFeat.value = 'Nitrate_ds';
let scatterChart;
function renderScatter() {
  const f = selFeat.value, isUS = f.endsWith('_us');
  const mk = split => paired.filter(r => r.split === split && !Number.isNaN(r[f])).map(r => ({ x: r[f], y: r.target_BOD_ds, river: r.River_Key, year: r.Year }));
  const sp = spearman(paired.map(r => r[f]), paired.map(r => r.target_BOD_ds));
  document.getElementById('scatterInfo').innerHTML = `Spearman ρ(${f}, BOD_ds) = <b>${sp.r.toFixed(3)}</b> (n = ${sp.n})`;
  if (scatterChart) scatterChart.destroy();
  scatterChart = new Chart(document.getElementById('chartScatter'), {
    type: 'scatter',
    data: {
      datasets: [
        { label: 'Latih (≤2011)', data: mk('train'), backgroundColor: isUS ? 'rgba(167,139,250,.7)' : 'rgba(34,211,238,.7)', pointRadius: 4 },
        { label: 'Uji (≥2012)', data: mk('test'), backgroundColor: 'rgba(248,113,113,.75)', pointRadius: 4, pointStyle: 'triangle' }
      ]
    },
    options: {
      scales: { x: { title: { display: true, text: f } }, y: { title: { display: true, text: 'BOD Hilir (mg/L)' } } },
      plugins: { tooltip: { callbacks: { label: c => `${c.raw.river} (${c.raw.year}): ${f}=${c.raw.x}, BOD_ds=${c.raw.y}` } } }
    }
  });
}
selFeat.addEventListener('change', renderScatter);
renderScatter();

// ----------------------------- EDA: HEATMAP ----------------------------------
(function () {
  const cols = [...PARAMS.map(p => p + '_ds'), ...PARAMS.map(p => p + '_us')];
  const color = r => {
    if (Number.isNaN(r)) return 'background:#1e293b;color:#64748b';
    const a = Math.abs(r);
    const rgb = r >= 0 ? '56,189,248' : '248,113,113';
    return `background:rgba(${rgb},${0.12 + a * 0.88});color:${a > 0.55 ? '#06131f' : '#e4eef7'}`;
  };
  let html = `<thead><tr><th></th>${cols.map(c => `<th class="${c.endsWith('_us') ? 'us' : ''}">${c === 'BOD_ds' ? 'BOD_ds 🎯' : c}</th>`).join('')}</tr></thead><tbody>`;
  cols.forEach(a => {
    html += `<tr><th class="row">${a === 'BOD_ds' ? 'BOD_ds 🎯' : a}</th>`;
    cols.forEach(b => {
      const { r, n } = spearman(paired.map(x => x[a]), paired.map(x => x[b]));
      html += `<td><div style="${color(r)}" title="${a} vs ${b}\nρ = ${Number.isNaN(r) ? 'NaN' : r.toFixed(3)} (n=${n})">${Number.isNaN(r) ? '–' : r.toFixed(2)}</div></td>`;
    });
    html += '</tr>';
  });
  document.getElementById('heatmap').innerHTML = html + '</tbody>';
})();

// ----------------------------- EDA: DESCRIPTIVE ------------------------------
(function () {
  const cols = [...PARAMS.map(p => p + '_ds'), ...PARAMS.map(p => p + '_us')];
  document.getElementById('descTable').innerHTML = `
    <thead><tr><th>Variabel</th><th>Lokasi</th><th>Count</th><th>Missing</th><th>Mean</th><th>Std</th><th>Min</th><th>Q1</th><th>Median</th><th>Q3</th><th>Max</th></tr></thead>
    <tbody>${cols.map(c => {
      const v = paired.map(r => r[c]), a = valid(v);
      return `<tr><td><b>${c}</b>${c === 'BOD_ds' ? ' <span class="pill target">target</span>' : ''}</td>
        <td><span class="pill ${c.endsWith('_us') ? 'us' : 'ds'}">${c.endsWith('_us') ? 'Hulu' : 'Hilir'}</span></td>
        <td>${a.length}</td><td>${v.length - a.length}</td><td>${fmt(mean(a))}</td><td>${fmt(std(a))}</td>
        <td>${fmt(Math.min(...a))}</td><td>${fmt(quantile(a, .25))}</td><td>${fmt(quantile(a, .5))}</td><td>${fmt(quantile(a, .75))}</td><td>${fmt(Math.max(...a))}</td></tr>`;
    }).join('')}</tbody>`;
})();

// ----------------------------- MODEL RESULTS ---------------------------------
// Hasil eksperimen 5-seed dari notebook (Cell 9 / Tabel 3.4)
const RESULTS = [
  { key: 'Dummy', name: 'Baseline Naif (Dummy)', short: 'Dummy', scen: '-', R2: [-0.007, 0.000], RMSE: [10.481, 0.000], MAE: [9.995, 0.000], delta: 'N/A' },
  { key: 'RF_A', name: 'Random Forest – Skenario A (Hilir Saja)', short: 'RF · A', scen: 'A', R2: [0.766, 0.005], RMSE: [5.052, 0.052], MAE: [3.183, 0.067], delta: 'Ref. (RF)' },
  { key: 'RF_B', name: 'Random Forest – Skenario B (Integrasi Hulu)', short: 'RF · B', scen: 'B', R2: [0.797, 0.006], RMSE: [4.705, 0.073], MAE: [3.051, 0.059], delta: '+6.88%' },
  { key: 'XGB_A', name: 'XGBoost – Skenario A (Hilir Saja)', short: 'XGB · A', scen: 'A', R2: [0.658, 0.000], RMSE: [6.107, 0.000], MAE: [4.162, 0.000], delta: 'Ref. (XGB)' },
  { key: 'XGB_B', name: 'XGBoost – Skenario B (Integrasi Hulu)', short: 'XGB · B', scen: 'B', R2: [0.755, 0.000], RMSE: [5.172, 0.000], MAE: [3.180, 0.000], delta: '+15.31%' }
];
const barColor = r => r.scen === 'A' ? C.ds : r.scen === 'B' ? C.us : C.gray;

// Plugin sederhana untuk error bar (± std dari 5 seed)
const errorBarPlugin = {
  id: 'errorBars',
  afterDatasetsDraw(chart) {
    const { ctx } = chart, meta = chart.getDatasetMeta(0), errs = chart.data.datasets[0].errors;
    if (!errs) return;
    ctx.save(); ctx.strokeStyle = '#e4eef7'; ctx.lineWidth = 1.5;
    meta.data.forEach((bar, i) => {
      const e = errs[i]; if (!e) return;
      const yScale = chart.scales.y, v = chart.data.datasets[0].data[i];
      const top = yScale.getPixelForValue(v + e), bot = yScale.getPixelForValue(v - e);
      ctx.beginPath(); ctx.moveTo(bar.x, top); ctx.lineTo(bar.x, bot);
      ctx.moveTo(bar.x - 6, top); ctx.lineTo(bar.x + 6, top); ctx.moveTo(bar.x - 6, bot); ctx.lineTo(bar.x + 6, bot); ctx.stroke();
    });
    ctx.restore();
  }
};
const valueLabelPlugin = {
  id: 'valueLabels',
  afterDatasetsDraw(chart, _, opts) {
    if (!opts || !opts.enabled) return;
    const { ctx } = chart;
    chart.data.datasets.forEach((ds, di) => {
      chart.getDatasetMeta(di).data.forEach((el, i) => {
        const v = ds.data[i]; if (v == null) return;
        ctx.save(); ctx.fillStyle = '#e4eef7'; ctx.font = '600 11px Inter'; ctx.textAlign = opts.horizontal ? 'left' : 'center';
        const txt = (opts.prefix && v > 0 ? '+' : '') + v.toFixed(opts.decimals ?? 3) + (opts.suffix || '');
        if (opts.horizontal) ctx.fillText(txt, el.x + (v >= 0 ? 6 : -40), el.y + 4);
        else ctx.fillText(txt, el.x, v >= 0 ? el.y - 8 : el.y + 14);
        ctx.restore();
      });
    });
  }
};

let metricChart;
const METRIC_INFO = { R2: 'Perbandingan R² (lebih tinggi lebih baik)', RMSE: 'Perbandingan RMSE mg/L (lebih rendah lebih baik)', MAE: 'Perbandingan MAE mg/L (lebih rendah lebih baik)' };
function renderMetric(m) {
  document.getElementById('metricTitle').textContent = METRIC_INFO[m];
  if (metricChart) metricChart.destroy();
  metricChart = new Chart(document.getElementById('chartMetric'), {
    type: 'bar',
    data: {
      labels: RESULTS.map(r => r.short),
      datasets: [{ label: m, data: RESULTS.map(r => r[m][0]), errors: RESULTS.map(r => r[m][1]), backgroundColor: RESULTS.map(barColor), borderRadius: 6 }]
    },
    options: {
      layout: { padding: { top: 20 } },
      plugins: {
        legend: { display: false },
        valueLabels: { enabled: true, decimals: 3 },
        tooltip: { callbacks: { label: c => `${m} = ${RESULTS[c.dataIndex][m][0].toFixed(3)} ± ${RESULTS[c.dataIndex][m][1].toFixed(3)}` } },
        subtitle: { display: true, text: '■ Dummy   ■ Skenario A (hilir)   ■ Skenario B (hilir + hulu)   · error bar = ± std 5 seed' }
      },
      scales: { y: { beginAtZero: true, title: { display: true, text: m === 'R2' ? 'R²' : `${m} (mg/L)` } } }
    },
    plugins: [errorBarPlugin, valueLabelPlugin]
  });
}
document.querySelectorAll('.metric-btn').forEach(b => b.addEventListener('click', () => {
  document.querySelectorAll('.metric-btn').forEach(x => x.classList.remove('active'));
  b.classList.add('active'); renderMetric(b.dataset.metric);
}));
renderMetric('R2');

new Chart(document.getElementById('chartDelta'), {
  type: 'bar',
  data: {
    labels: ['Random Forest', 'XGBoost'],
    datasets: [
      { label: 'RMSE Skenario A', data: [5.052, 6.107], backgroundColor: C.ds, borderRadius: 6 },
      { label: 'RMSE Skenario B', data: [4.705, 5.172], backgroundColor: C.us, borderRadius: 6 }
    ]
  },
  options: {
    layout: { padding: { top: 24 } },
    plugins: { valueLabels: { enabled: true, decimals: 3 }, subtitle: { display: true, text: 'ΔRMSE: RF = +6.88%  ·  XGBoost = +15.31%', color: '#34d399', font: { size: 13, weight: '700' } } },
    scales: { y: { beginAtZero: true, title: { display: true, text: 'RMSE (mg/L)' } } }
  },
  plugins: [valueLabelPlugin]
});

(function () {
  const best = { R2: Math.max(...RESULTS.map(r => r.R2[0])), RMSE: Math.min(...RESULTS.map(r => r.RMSE[0])), MAE: Math.min(...RESULTS.map(r => r.MAE[0])) };
  document.getElementById('resultTable').innerHTML = `
    <thead><tr><th>Model &amp; Skenario</th><th>Fitur</th><th>R²</th><th>RMSE (mg/L)</th><th>MAE (mg/L)</th><th>ΔRMSE (%)</th></tr></thead>
    <tbody>${RESULTS.map(r => `<tr class="${r.key === 'RF_B' ? 'highlight' : ''}">
      <td><b>${r.name}</b>${r.key === 'RF_B' ? ' 🏆' : ''}</td>
      <td>${r.scen === 'A' ? '5 (hilir)' : r.scen === 'B' ? '11 (hilir + hulu)' : '–'}</td>
      ${['R2', 'RMSE', 'MAE'].map(m => `<td class="${r[m][0] === best[m] ? 'best' : ''}">${r[m][0].toFixed(3)} ± ${r[m][1].toFixed(3)}</td>`).join('')}
      <td class="${r.delta.startsWith('+') ? 'delta-pos' : 'muted'}">${r.delta}</td></tr>`).join('')}</tbody>`;
})();

// ----------------------------- SHAP ------------------------------------------
// Urutan kepentingan global dari SHAP summary plot (RF Skenario B)
const SHAP_RANK = ['Nitrate_ds', 'DO_ds', 'Conductivity_us', 'Conductivity_ds', 'Temp_ds', 'BOD_us', 'pH_ds', 'Nitrate_us', 'DO_us', 'pH_us', 'Temp_us'];
new Chart(document.getElementById('chartShapRank'), {
  type: 'bar',
  data: {
    labels: SHAP_RANK.map((f, i) => `#${i + 1}  ${f}`),
    datasets: [{ label: 'Peringkat', data: SHAP_RANK.map((_, i) => SHAP_RANK.length - i), backgroundColor: SHAP_RANK.map(f => f.endsWith('_us') ? C.us : C.ds), borderRadius: 4 }]
  },
  options: {
    indexAxis: 'y',
    plugins: { legend: { display: false }, tooltip: { callbacks: { label: c => `${SHAP_RANK[c.dataIndex]} — ${SHAP_RANK[c.dataIndex].endsWith('_us') ? 'fitur HULU' : 'fitur HILIR'}` } } },
    scales: { x: { display: false } }
  }
});

// Waterfall sampel #0 (nilai dari SHAP waterfall plot pada notebook)
(function () {
  const base = 11.731;
  const contrib = [
    ['Nitrate_ds = −0.702', -4.02], ['DO_ds = 0.802', -2.31], ['Conductivity_ds = −0.403', -0.76],
    ['Conductivity_us = −1.14', -0.62], ['Temp_ds = 1.887', -0.56], ['Nitrate_us = −0.734', -0.15],
    ['BOD_us = −0.853', -0.13], ['pH_us = 0.651', -0.07], ['DO_us = 0.762', 0.06], ['2 fitur lainnya', 0.1]
  ];
  let cur = base;
  const floating = [], colors = [];
  contrib.forEach(([, v]) => { floating.push([cur, cur + v]); cur += v; colors.push(v < 0 ? C.blue : '#f43f5e'); });
  new Chart(document.getElementById('chartWaterfall'), {
    type: 'bar',
    data: {
      labels: ['E[f(X)] base', ...contrib.map(c => c[0]), 'f(x) prediksi'],
      datasets: [{ data: [[0, base], ...floating, [0, 3.259]], backgroundColor: [C.gray, ...colors, C.good], borderRadius: 4 }]
    },
    options: {
      indexAxis: 'y',
      plugins: {
        legend: { display: false },
        tooltip: { callbacks: { label: c => { const i = c.dataIndex; if (i === 0) return `Base value = ${base}`; if (i === contrib.length + 1) return 'Prediksi = 3.259 mg/L'; const v = contrib[i - 1][1]; return `Kontribusi SHAP = ${v > 0 ? '+' : ''}${v}`; } } }
      },
      scales: { x: { min: 0, title: { display: true, text: 'Prediksi BOD Hilir (mg/L)' } }, y: { ticks: { font: { size: 11 } } } }
    }
  });
})();

// ----------------------------- UI: NAV & LIGHTBOX ----------------------------
function openImg(img) {
  document.getElementById('lightboxImg').src = img.src;
  document.getElementById('lightbox').classList.add('show');
}
const links = document.querySelectorAll('.nav-link');
const observer = new IntersectionObserver(entries => {
  entries.forEach(e => {
    if (e.isIntersecting) links.forEach(l => l.classList.toggle('active', l.getAttribute('href') === '#' + e.target.id));
  });
}, { rootMargin: '-40% 0px -55% 0px' });
document.querySelectorAll('header[id], section[id]').forEach(s => observer.observe(s));
