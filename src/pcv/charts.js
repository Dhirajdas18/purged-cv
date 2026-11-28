(() => {
  const D = JSON.parse(document.getElementById("pcv-charts").textContent);
  const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
  const ax = (o) => Object.assign({ gridcolor: css("--grid"), zerolinecolor: css("--text-2") }, o);
  const base = (x, y, extra = {}) => Object.assign({ margin: { l: 64, r: 16, t: 8, b: 100 },
    paper_bgcolor: css("--surface"), plot_bgcolor: css("--surface"), font: { color: css("--text-2"), size: 12 },
    xaxis: ax(x), yaxis: ax(y), legend: { orientation: "h", x: 0, y: -0.3, yanchor: "top" } }, extra);
  const cfg = { displaylogo: false, responsive: true };
  const grey = new Set(["shuffled k-fold", "k-fold, no purge"]);
  const hl = (h) => `${h}-day labels`;
  const el = (id) => document.getElementById(id);

  function leak() {  // follows the section's Model and Case pickers
    const [c, h, e] = el("k-c").value.split("|"), m = el("k-m").value;
    const rows = D.leak.filter((r) => r.case === c && r.h === +h && r.edge === +e && r.model === m).reverse();
    Plotly.react("c-leak", [{ type: "bar", orientation: "h", y: rows.map((r) => r.method), x: rows.map((r) => r.gap),
      error_x: { type: "data", array: rows.map((r) => 2 * r.gap_se), color: css("--text-2") },
      marker: { color: rows.map((r) => grey.has(r.method) ? css("--muted") : css("--accent")) },
      hovertemplate: "%{y}: CV minus true %{x:+.4f}<extra></extra>" }],
      base({ title: "CV score minus true score (IC points; bars ±2 standard errors)", zeroline: true },
           { automargin: true }, { showlegend: false, margin: { l: 16, r: 16, t: 8, b: 56 } }), cfg);
  }

  function feat() {
    const hs = [...new Set(D.feat.map((r) => r.h))];
    const g = (m, k) => hs.map((h) => D.feat.find((r) => r.h === h && r.model === m)[k]);
    const tr = (m, k, name, color, pattern) => ({ type: "bar", name, x: hs.map(hl), y: g(m, k),
      marker: { color, pattern: { shape: pattern, fgcolor: css("--surface") } },
      hovertemplate: "%{x}: IC %{y:.4f}<extra>" + name + "</extra>" });
    Plotly.react("c-feat", [tr("ridge", "purged", "Ridge, purged", css("--accent"), ""),
      tr("ridge", "walk", "Ridge, walk-forward", css("--accent"), "/"),
      tr("lightgbm", "purged", "LightGBM, purged", css("--green"), ""),
      tr("lightgbm", "walk", "LightGBM, walk-forward", css("--green"), "/")],
      base({}, { title: "Mean daily rank IC, 2016–2022", rangemode: "tozero" }, { barmode: "group" }), cfg);
  }

  function check() {
    const names = Object.keys(D.check.real), real = names.map((n) => D.check.real[n]);
    const shown = [["walk-forward", css("--green")], ["purged", css("--accent")]];
    const vals = real.concat(...shown.map(([m]) => names.map((n) => D.check.cv[n][m])));
    const lo = Math.min(...vals) - 0.005, hi = Math.max(...vals) + 0.005;
    Plotly.react("c-check", shown.map(([m, color]) => ({ type: "scatter", mode: "markers", name: m,
      x: names.map((n) => D.check.cv[n][m]), y: real, text: names, marker: { color, size: 8, opacity: 0.85 },
      hovertemplate: "%{text}<br>CV %{x:.4f}, real %{y:.4f}<extra>" + m + "</extra>" })).concat([
      { x: [lo, hi], y: [lo, hi], mode: "lines", name: "CV = real", hoverinfo: "skip",
        line: { color: css("--text-2"), dash: "dash", width: 1 } }]),
      base({ title: "Cross-validation IC, 2016–2022", range: [lo, hi] },
           { title: "Real IC, Jan 2023 – Nov 2025", range: [lo, hi] }), cfg);
  }

  function sizing() {  // 2 × 2 panels, one per label length; dashed line = reference gap h + 6
    const hs = [...new Set(D.sizing.map((r) => r.h))], traces = [], shapes = [], notes = [], layout = {};
    hs.forEach((h, i) => {
      const s = i ? String(i + 1) : "";
      [["ridge", css("--accent")], ["lightgbm", css("--green")]].forEach(([m, color]) => {
        const sel = D.sizing.filter((r) => r.h === h && r.model === m);
        traces.push({ x: sel.map((r) => r.setting), y: sel.map((r) => r.ic), mode: "lines+markers", name: m,
          legendgroup: m, showlegend: i === 0, xaxis: "x" + s, yaxis: "y" + s, line: { color, width: 2 },
          hovertemplate: hl(h) + ", gap %{x} days: IC %{y:.4f}<extra>" + m + "</extra>" });
      });
      shapes.push({ type: "line", xref: "x" + s, yref: "y" + s + " domain", x0: h + 6, x1: h + 6, y0: 0, y1: 1,
        line: { color: css("--text-2"), dash: "dash", width: 1 } });
      notes.push({ text: hl(h), xref: "x" + s + " domain", yref: "y" + s + " domain", x: 0, y: 1.02,
        xanchor: "left", yanchor: "bottom", showarrow: false, font: { color: css("--text") } });
      layout["xaxis" + s] = ax({ title: i > 1 ? "Gap before test (trading days)" : "" });
      layout["yaxis" + s] = ax({ title: i % 2 ? "" : "Walk-forward IC" });
    });
    Plotly.react("c-sizing", traces, Object.assign(base({}, {}, {
      grid: { rows: 2, columns: 2, pattern: "independent", ygap: 0.3, xgap: 0.12 }, shapes, annotations: notes,
      margin: { l: 64, r: 16, t: 24, b: 100 }, legend: { orientation: "h", x: 0, y: -0.18, yanchor: "top" } }), layout), cfg);
  }

  function paths() {
    const P = D.paths.paths, mean = P.map((p) => p.reduce((a, b) => a + b, 0) / p.length);
    const order = mean.map((_, i) => i).sort((a, b) => mean[a] - mean[b]), x = order.map((_, i) => i + 1);
    const nm = order.map((k) => D.paths.names[k]);
    Plotly.react("c-paths", [
      { x, y: order.map((k) => mean[k]), mode: "markers", name: "7 path scores, 2016–2022 (mean and range)", text: nm,
        marker: { color: css("--accent"), size: 6 },
        error_y: { type: "data", symmetric: false, color: css("--accent"), thickness: 3, width: 0,
          array: order.map((k) => Math.max(...P[k]) - mean[k]), arrayminus: order.map((k) => mean[k] - Math.min(...P[k])) },
        hovertemplate: "%{text}<br>path mean %{y:.4f}<extra></extra>" },
      { x, y: order.map((k) => D.paths.real[k]), mode: "markers", name: "real score, Jan 2023 – Nov 2025", text: nm,
        marker: { color: css("--accent-2"), size: 8 }, hovertemplate: "%{text}<br>real %{y:.4f}<extra></extra>" }],
      base({ title: "48 models, sorted by path mean", showticklabels: false, zeroline: false },
           { title: "Mean daily rank IC", zeroline: true }), cfg);
  }

  function draw() { leak(); feat(); check(); sizing(); paths(); }
  for (const id of ["k-m", "k-c"]) el(id).addEventListener("change", leak);
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", draw);
  draw();
})();
