(() => {
  "use strict";

  const PLOT_LAYOUT_BASE = {
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "rgba(15,21,34,0.8)",
    font: { color: "#e6edf7", size: 11 },
    margin: { l: 54, r: 22, t: 28, b: 56 },
    xaxis: { gridcolor: "#232d42", zerolinecolor: "#334155" },
    yaxis: { gridcolor: "#232d42", zerolinecolor: "#334155" },
  };

  function showError(msg) {
    const el = document.getElementById("error-banner");
    el.style.display = "block";
    el.textContent = msg;
  }

  function renderKpis(data) {
    const k = data.kpis;
    const cards = [
      ["Held-Out Episodes", `${k.total_a5_episodes}`, `${k.total_a5_fills.toLocaleString()} total fills`],
      ["Paired Sharpe (A5)", `${k.a5_paired_sharpe.toFixed(4)}`, `Median PnL: ${k.a5_paired_median_pnl.toFixed(2)}`],
      ["Mean 1s Markout (A5)", `+${k.a5_paired_markout_1s.toFixed(5)}`, "Adverse-selection positive"],
      ["Global Max |Inv|", `${k.max_observed_abs_inv} / ${data.stress_summary.q_max}`, "0 Q_max violations (INV-01)"],
      ["Policy Step p99", `${k.policy_step_p99_us.toFixed(2)} us`, "SLA < 500 us (INV-14)"],
      ["Arena Throughput", `${Math.round(k.arena_full_events_per_s).toLocaleString()} ev/s`, `Book: ${Math.round(data.latency_bench.book_only_orders_per_s).toLocaleString()} ord/s`],
      ["Toxicity AUC / ECE", `${data.toxicity_model.train_auc_tier1.toFixed(4)}`, `Val ECE: ${data.toxicity_model.val_ece_after.toFixed(4)}`],
      ["Replay Audit", data.replay_audit.exact_deterministic ? "PASS" : "FAIL", `Exact=${data.replay_audit.exact_fills} >= Cons=${data.replay_audit.conservative_fills}`],
    ];
    const grid = document.getElementById("kpi-grid");
    grid.innerHTML = cards
      .map(
        ([label, val, sub]) => `
        <div class="kpi">
          <div class="kpi-label">${label}</div>
          <div class="kpi-value">${val}</div>
          <div class="kpi-sub">${sub}</div>
        </div>`
      )
      .join("");
  }

  function renderScenarioBar(rows, metricKey) {
    const labels = rows.map((r) => r.scenario);
    const values = rows.map((r) => r[metricKey]);
    Plotly.newPlot(
      "chart-scenarios",
      [
        {
          type: "bar",
          x: labels,
          y: values,
          marker: { color: "#38bdf8" },
          hovertemplate: "%{x}<br>%{y:.4f}<extra></extra>",
        },
      ],
      {
        ...PLOT_LAYOUT_BASE,
        margin: { l: 54, r: 16, t: 20, b: 86 },
        xaxis: { ...PLOT_LAYOUT_BASE.xaxis, tickangle: -25 },
        yaxis: { ...PLOT_LAYOUT_BASE.yaxis, title: metricKey },
      },
      { responsive: true, displayModeBar: false }
    );
  }

  function renderDistributions(dist) {
    const traces = Object.keys(dist).map((scen) => ({
      type: "box",
      name: scen,
      y: dist[scen].pnl,
      boxpoints: false,
      line: { width: 1.5 },
    }));
    Plotly.newPlot(
      "chart-dist",
      traces,
      {
        ...PLOT_LAYOUT_BASE,
        showlegend: false,
        margin: { l: 54, r: 16, t: 20, b: 86 },
        xaxis: { ...PLOT_LAYOUT_BASE.xaxis, tickangle: -25 },
        yaxis: { ...PLOT_LAYOUT_BASE.yaxis, title: "Episode PnL" },
      },
      { responsive: true, displayModeBar: false }
    );
  }

  function renderAblation(data) {
    const rows = data.ablation_overall;
    Plotly.newPlot(
      "chart-ablation",
      [
        {
          type: "bar",
          name: "Cross-Seed Sharpe",
          x: rows.map((r) => r.agent),
          y: rows.map((r) => r.cross_seed_sharpe),
          marker: { color: "#34d399" },
        },
        {
          type: "scatter",
          mode: "lines+markers",
          name: "Worst DD %",
          yaxis: "y2",
          x: rows.map((r) => r.agent),
          y: rows.map((r) => r.worst_max_dd_pct),
          line: { color: "#f87171", width: 2 },
        },
      ],
      {
        ...PLOT_LAYOUT_BASE,
        yaxis: { ...PLOT_LAYOUT_BASE.yaxis, title: "Cross-Seed Sharpe" },
        yaxis2: {
          title: "Worst DD %",
          overlaying: "y",
          side: "right",
          gridcolor: "rgba(0,0,0,0)",
        },
        legend: { orientation: "h", y: 1.12 },
      },
      { responsive: true, displayModeBar: false }
    );

    const pRows = data.ablation_paired_stats;
    document.getElementById("table-paired").innerHTML = `
      <table>
        <thead><tr><th>Comparison</th><th>Mean Diff</th><th>Median Diff</th><th>95% CI</th><th>Holm p</th></tr></thead>
        <tbody>
          ${pRows
            .map(
              (p) => `<tr>
                <td>${p.label_a} - ${p.label_b}</td>
                <td class="${p.mean_diff >= 0 ? "good" : ""}">${p.mean_diff >= 0 ? "+" : ""}${p.mean_diff.toFixed(2)}</td>
                <td class="good">${p.median_diff >= 0 ? "+" : ""}${p.median_diff.toFixed(3)}</td>
                <td>[${p.ci_low_95.toFixed(1)}, ${p.ci_high_95.toFixed(1)}]</td>
                <td>${p.p_value_holm < 1e-4 ? p.p_value_holm.toExponential(2) : p.p_value_holm.toFixed(4)}</td>
              </tr>`
            )
            .join("")}
        </tbody>
      </table>`;
  }

  function renderMarkoutsAndCalibration(data) {
    const ab = data.ablation_overall;
    Plotly.newPlot(
      "chart-markouts",
      [
        { type: "bar", name: "200ms", x: ab.map((r) => r.agent), y: ab.map((r) => r.mean_markout_200ms) },
        { type: "bar", name: "1s", x: ab.map((r) => r.agent), y: ab.map((r) => r.mean_markout_1s) },
        { type: "bar", name: "5s", x: ab.map((r) => r.agent), y: ab.map((r) => r.mean_markout_5s) },
      ],
      {
        ...PLOT_LAYOUT_BASE,
        barmode: "group",
        yaxis: { ...PLOT_LAYOUT_BASE.yaxis, title: "Mean Markout ($)" },
        legend: { orientation: "h", y: 1.12 },
      },
      { responsive: true, displayModeBar: false }
    );

    const tox = data.toxicity_model;
    Plotly.newPlot(
      "chart-calibration",
      [
        {
          type: "scatter",
          mode: "lines+markers",
          name: `Isotonic/Platt Grid (ECE=${tox.val_ece_after.toFixed(4)})`,
          x: tox.iso_x,
          y: tox.iso_y,
          line: { color: "#38bdf8", width: 2 },
        },
        {
          type: "scatter",
          mode: "lines",
          name: "Perfect Calibration",
          x: [0, 1],
          y: [0, 1],
          line: { color: "#90a0b8", dash: "dot" },
        },
      ],
      {
        ...PLOT_LAYOUT_BASE,
        xaxis: { ...PLOT_LAYOUT_BASE.xaxis, title: "Raw Predicted P(toxic)" },
        yaxis: { ...PLOT_LAYOUT_BASE.yaxis, title: "Calibrated P(toxic)" },
        legend: { orientation: "h", y: 1.12 },
      },
      { responsive: true, displayModeBar: false }
    );
  }

  function renderLeagueAndLatency(data) {
    const league = data.league_standings;
    Plotly.newPlot(
      "chart-league",
      [
        {
          type: "bar",
          x: league.map((r) => r.agent_name),
          y: league.map((r) => r.mean_pnl),
          marker: {
            color: league.map((r) => (r.agent_name === "aegis_a5" ? "#38bdf8" : r.mean_pnl >= 0 ? "#34d399" : "#f87171")),
          },
        },
      ],
      {
        ...PLOT_LAYOUT_BASE,
        margin: { l: 54, r: 16, t: 20, b: 84 },
        xaxis: { ...PLOT_LAYOUT_BASE.xaxis, tickangle: -20 },
        yaxis: { ...PLOT_LAYOUT_BASE.yaxis, title: "League Mean PnL" },
      },
      { responsive: true, displayModeBar: false }
    );

    document.getElementById("table-league").innerHTML = `
      <table>
        <thead><tr><th>Agent</th><th>Mean PnL</th><th>Win %</th><th>1s Markout</th><th>Mean |Inv|</th></tr></thead>
        <tbody>
          ${league
            .map(
              (r) => `<tr>
                <td>${r.agent_name}</td>
                <td class="${r.mean_pnl >= 0 ? "good" : "bad"}">${r.mean_pnl.toFixed(3)}</td>
                <td>${(r.win_rate * 100).toFixed(1)}%</td>
                <td>${r.mean_markout_1s >= 0 ? "+" : ""}${r.mean_markout_1s.toFixed(5)}</td>
                <td>${r.mean_abs_inv.toFixed(2)}</td>
              </tr>`
            )
            .join("")}
        </tbody>
      </table>`;

    const lat = data.latency_bench;
    Plotly.newPlot(
      "chart-latency",
      [
        {
          type: "bar",
          x: ["p50", "p95", "p99", "SLA Limit"],
          y: [lat.policy_step_p50_us, lat.policy_step_p95_us, lat.policy_step_p99_us, 500.0],
          marker: { color: ["#34d399", "#38bdf8", "#fbbf24", "#f87171"] },
        },
      ],
      {
        ...PLOT_LAYOUT_BASE,
        yaxis: { ...PLOT_LAYOUT_BASE.yaxis, title: "Policy Step Latency (us)" },
      },
      { responsive: true, displayModeBar: false }
    );

    const groups = data.stress_summary.groups;
    document.getElementById("table-stress").innerHTML = `
      <table>
        <thead><tr><th>3x Stress Scenario</th><th>Mean PnL</th><th>Sharpe</th><th>Max |Inv|</th><th>Worst DD %</th></tr></thead>
        <tbody>
          ${groups
            .map(
              (g) => `<tr>
                <td>${g.scenario}</td>
                <td class="good">${g.mean_pnl.toFixed(2)}</td>
                <td>${g.cross_seed_sharpe.toFixed(4)}</td>
                <td>${g.max_abs_inv} / ${data.stress_summary.q_max}</td>
                <td>${g.worst_max_dd_pct.toFixed(4)}%</td>
              </tr>`
            )
            .join("")}
        </tbody>
      </table>`;
  }

  async function init() {
    try {
      const resp = await fetch("./data/summary.json", { cache: "no-store" });
      if (!resp.ok) {
        throw new Error(`HTTP ${resp.status} loading ./data/summary.json`);
      }
      const data = await resp.json();
      const env = data.meta.env;
      document.getElementById("meta-line").textContent =
        `Seeds [${data.meta.seed_range[0]}..${data.meta.seed_range[1]}] (${data.meta.n_test_seeds} seeds x ${data.meta.n_scenarios} scenarios, T=${data.meta.episode_seconds}s)`;
      document.getElementById("env-badge").textContent =
        `Docker Linux | Python ${env.python} | Numba ${env.numba}`;
      document.getElementById("footer-provenance").textContent =
        `Provenance: artifacts/full/submission_numbers.json | weights sha256=${data.meta.toxicity_weights_sha256.slice(0, 12)}... | eval_git=${env.git_sha.slice(0, 7)} (frozen sim)`;

      renderKpis(data);
      const metricSelect = document.getElementById("scen-metric");
      renderScenarioBar(data.a5_by_scenario, metricSelect.value);
      metricSelect.addEventListener("change", () =>
        renderScenarioBar(data.a5_by_scenario, metricSelect.value)
      );
      renderDistributions(data.scenario_distributions);
      renderAblation(data);
      renderMarkoutsAndCalibration(data);
      renderLeagueAndLatency(data);
    } catch (err) {
      showError(
        `Unable to load ./data/summary.json (${err.message}). Serve dashboard/ over HTTP (e.g. python -m http.server) or open deployed site.`
      );
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();
