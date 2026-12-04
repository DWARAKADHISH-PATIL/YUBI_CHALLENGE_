(() => {
  "use strict";

  const STATE = {
    summary: null,
    sensitivity: null,
    tournament: null,
    traces: null,
    replay: null,
    regime: "toxic_heavy",
    sortKey: "pnl",
    sortAsc: false,
    replayIdx: 0,
    replayFrames: [],
    activeView: "overview",
  };

  const $ = (id) => document.getElementById(id);

  function fmt(val, dec = 2) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return "--";
    return Number(val).toFixed(dec);
  }

  function fmtSigned(val, dec = 2) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return "--";
    const n = Number(val);
    return (n > 0 ? "+" : "") + n.toFixed(dec);
  }

  function fmtCI(stat, dec = 2) {
    if (!stat || stat.mean === undefined) return "--";
    return `${fmt(stat.mean, dec)} [${fmt(stat.ci_low, dec)}, ${fmt(stat.ci_high, dec)}]`;
  }

  function pnlClass(val) {
    const n = Number(val);
    if (!Number.isFinite(n) || n === 0) return "";
    return n > 0 ? "pos" : "neg";
  }

  function esc(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function cssVar(name) {
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  }

  function renderDataTableToggle(containerId, headers, rows, caption) {
    const host = $(containerId);
    if (!host) return;
    host.innerHTML = "";
    const bar = document.createElement("div");
    bar.className = "table-toggle-bar";
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "ctrl-btn";
    btn.setAttribute("aria-expanded", "false");
    btn.textContent = "Show data table";

    const wrap = document.createElement("div");
    wrap.className = "table-wrap";
    wrap.hidden = true;
    const tbl = document.createElement("table");
    const cap = document.createElement("caption");
    cap.className = "muted";
    cap.textContent = caption;
    tbl.appendChild(cap);

    const thead = document.createElement("thead");
    const hr = document.createElement("tr");
    headers.forEach((h, i) => {
      const th = document.createElement("th");
      th.scope = "col";
      if (i > 0) th.className = "num";
      th.textContent = h;
      hr.appendChild(th);
    });
    thead.appendChild(hr);
    tbl.appendChild(thead);

    const tbody = document.createElement("tbody");
    rows.slice(0, 120).forEach((r) => {
      const tr = document.createElement("tr");
      r.forEach((cell, i) => {
        const td = document.createElement("td");
        if (i > 0) td.className = "num";
        td.textContent = String(cell);
        tr.appendChild(td);
      });
      tbody.appendChild(tr);
    });
    tbl.appendChild(tbody);
    wrap.appendChild(tbl);

    btn.addEventListener("click", () => {
      const open = !wrap.hidden;
      wrap.hidden = open;
      btn.setAttribute("aria-expanded", String(!open));
      btn.textContent = open ? "Show data table" : "Hide data table";
    });
    bar.appendChild(btn);
    host.appendChild(bar);
    host.appendChild(wrap);
  }

  function renderUPlotLine(el, titleY, xVals, seriesList, optsExtra = {}) {
    el.innerHTML = "";
    if (!window.uPlot || !xVals.length) {
      el.textContent = "No time-series data available. Run make bench to generate traces.";
      return null;
    }
    const width = Math.max(300, el.clientWidth - 32);
    const axisStroke = cssVar("--muted");
    const gridStroke = cssVar("--border");
    const series = [{ label: "Time (s)" }, ...seriesList];
    const data = [xVals, ...seriesList.map((s) => s.values)];
    const uSeries = series.map((s, idx) =>
      idx === 0
        ? {}
        : {
            label: s.label,
            stroke: s.stroke,
            width: 1.5,
            dash: s.dash || undefined,
            spanGaps: Boolean(s.spanGaps),
            points: { show: false },
          }
    );
    const opts = {
      width,
      height: 220,
      scales: { x: { time: false } },
      series: uSeries,
      legend: { show: true },
      axes: [
        {
          stroke: axisStroke,
          grid: { stroke: gridStroke, width: 1 },
          label: "Time (s)",
          values: (_u, vals) => vals.map((v) => `${Number(v).toFixed(0)}s`),
        },
        { stroke: axisStroke, grid: { stroke: gridStroke, width: 1 }, label: titleY },
      ],
      ...optsExtra,
    };
    return new window.uPlot(opts, data, el);
  }

  function renderOverview() {
    const s = STATE.summary;
    if (!s) return;
    const reg = STATE.regime;
    $("overview-regime-badge").textContent = reg;
    $("gen-regime-badge").textContent = reg === "no_informed" ? "calm (fallback)" : reg;
    const sp = s.split_info || {};
    const nTest = sp.n_test_seeds || (sp.test_seeds || []).length || "--";
    const nTrain = sp.n_train_seeds || (sp.train_seeds || []).length || "--";
    $("overview-split-note").textContent =
      `Held-out test split: n=${nTest} seeds (${(sp.test_seeds || [])[0]}..${(sp.test_seeds || []).slice(-1)[0]}), disjoint from train n=${nTrain}`;

    const regData = (s.aggregates && s.aggregates[reg]) || {};
    const rows = Object.keys(regData).map((strat) => {
      const m = regData[strat];
      return {
        strategy: strat,
        pnl: Number(m.total_pnl.mean),
        pnlStat: m.total_pnl,
        sharpe: Number(m.sharpe_ratio.mean),
        sharpeStat: m.sharpe_ratio,
        drawdown: Number(m.max_drawdown.mean),
        ddStat: m.max_drawdown,
        fill_rate: Number(m.fill_rate.mean),
        frStat: m.fill_rate,
        adv_sel: Number(m.adverse_selection_cost.mean),
      };
    });

    rows.sort((a, b) => {
      const av = a[STATE.sortKey];
      const bv = b[STATE.sortKey];
      if (typeof av === "string") {
        return STATE.sortAsc ? av.localeCompare(bv) : bv.localeCompare(av);
      }
      return STATE.sortAsc ? av - bv : bv - av;
    });

    document.querySelectorAll("#overview-table .sort-btn").forEach((btn) => {
      if (btn.dataset.sort === STATE.sortKey) {
        btn.setAttribute("data-dir", STATE.sortAsc ? " ^" : " v");
      } else {
        btn.removeAttribute("data-dir");
      }
    });

    const tbody = $("overview-table").querySelector("tbody");
    tbody.innerHTML = rows
      .map(
        (r) => `
      <tr class="${r.strategy === "toxicity_aware" ? "row-highlight" : ""}">
        <td class="mono">${esc(r.strategy)}</td>
        <td class="num ${pnlClass(r.pnl)}">${esc(fmtCI(r.pnlStat, 2))}</td>
        <td class="num ${pnlClass(r.sharpe)}">${esc(fmtCI(r.sharpeStat, 3))}</td>
        <td class="num">${esc(fmtCI(r.ddStat, 2))}</td>
        <td class="num">${esc(fmtCI(r.frStat, 3))}</td>
        <td class="num">${esc(fmtSigned(r.adv_sel, 4))}</td>
      </tr>`
      )
      .join("");

    // Control row: no_informed
    const ctrlData = (s.aggregates && s.aggregates.no_informed) || {};
    $("control-table").querySelector("tbody").innerHTML = (s.strategies || [])
      .map((strat) => {
        const m = ctrlData[strat];
        if (!m) return "";
        return `
        <tr>
          <td class="mono">no_informed / ${esc(strat)}</td>
          <td class="num ${pnlClass(m.total_pnl.mean)}">${esc(fmtCI(m.total_pnl, 2))}</td>
          <td class="num ${pnlClass(m.sharpe_ratio.mean)}">${esc(fmtCI(m.sharpe_ratio, 3))}</td>
          <td class="num">${esc(fmt(m.max_drawdown.mean, 2))}</td>
          <td class="num">${esc(fmt(m.fill_rate.mean, 3))}</td>
          <td class="num">${esc(fmtSigned(m.adverse_selection_cost.mean, 4))}</td>
        </tr>`;
      })
      .join("");

    // Train vs Test generalization
    const genReg = reg === "no_informed" ? "calm" : reg;
    const gen = s.train_vs_test_generalization || {};
    $("generalization-table").querySelector("tbody").innerHTML = (s.strategies || [])
      .map((strat) => {
        const g = gen[strat] && gen[strat][genReg];
        if (!g) return "";
        return `
        <tr>
          <td class="mono">${esc(strat)}</td>
          <td class="num ${pnlClass(g.train_mean_pnl)}">${esc(fmt(g.train_mean_pnl, 2))}</td>
          <td class="num ${pnlClass(g.test_mean_pnl)}">${esc(fmt(g.test_mean_pnl, 2))}</td>
          <td class="num ${pnlClass(g.pnl_generalization_gap)}">${esc(fmtSigned(g.pnl_generalization_gap, 2))}</td>
          <td class="num">${esc(fmt(g.train_mean_sharpe, 3))}</td>
          <td class="num">${esc(fmt(g.test_mean_sharpe, 3))}</td>
        </tr>`;
      })
      .join("");
  }

  function flattenAssumptions(obj, prefix = "", out = []) {
    if (!obj || typeof obj !== "object" || Array.isArray(obj)) {
      out.push({ parameter: prefix, value: obj, unit: "", rationale: "" });
      return out;
    }
    if ("value" in obj && ("rationale" in obj || "unit" in obj)) {
      out.push({
        parameter: prefix,
        value: obj.value,
        unit: obj.unit || "",
        rationale: obj.rationale || "",
      });
      return out;
    }
    for (const [k, v] of Object.entries(obj)) {
      const nextKey = prefix ? `${prefix}.${k}` : k;
      if (v && typeof v === "object" && !Array.isArray(v)) {
        flattenAssumptions(v, nextKey, out);
      } else {
        out.push({ parameter: nextKey, value: v, unit: "", rationale: "" });
      }
    }
    return out;
  }

  function populateInspectorSelectors() {
    const t = STATE.traces;
    if (!t || !t.traces) return;
    const regimes = t.regimes || Object.keys(t.traces);
    const seeds = (t.trace_seeds || []).map(String);
    const strats = t.strategies || [];

    $("insp-strategy").innerHTML = strats.map((x) => `<option value="${esc(x)}">${esc(x)}</option>`).join("");
    $("insp-regime").innerHTML = regimes.map((x) => `<option value="${esc(x)}">${esc(x)}</option>`).join("");
    $("insp-seed").innerHTML = seeds.map((x) => `<option value="${esc(x)}">${esc(x)}</option>`).join("");
    if (strats.includes("toxicity_aware")) $("insp-strategy").value = "toxicity_aware";
    if (regimes.includes(STATE.regime)) $("insp-regime").value = STATE.regime;
  }

  function renderInspector() {
    const t = STATE.traces;
    if (!t || !t.traces) {
      $("insp-empty").hidden = false;
      $("insp-empty").textContent = "Missing outputs/traces.json. Run make bench to generate episode traces.";
      return;
    }
    const strat = $("insp-strategy").value;
    const reg = $("insp-regime").value;
    const seed = $("insp-seed").value;
    const ep = t.traces[reg] && t.traces[reg][seed] && t.traces[reg][seed][strat];
    if (!ep) {
      $("insp-empty").hidden = false;
      $("insp-empty").textContent = `No trace recorded for ${strat} / ${reg} / seed ${seed}.`;
      return;
    }
    $("insp-empty").hidden = true;
    const pts = ep.points || [];
    const fills = ep.fills || [];
    const viols = ep.violations || [];
    const ks = ep.kill_switch_events || [];

    $("insp-risk-badge").textContent = `${viols.length} violations, ${ks.length} kill-switch`;
    const flatAssump = STATE.summary ? flattenAssumptions(STATE.summary.assumptions_metadata || {}) : [];
    const maxInvEntry = flatAssump.find((a) => a.parameter === "risk_limits.max_inventory");
    const maxInv = maxInvEntry ? Number(maxInvEntry.value) : 100;
    $("insp-inv-limit").textContent = `Limit: ±${maxInv} shares`;

    const m = ep.metrics || {};
    $("insp-summary-strip").innerHTML = [
      ["Strategy", ep.strategy],
      ["Regime", ep.regime],
      ["Seed", ep.seed],
      ["Total PnL", `${fmtSigned(m.total_pnl, 2)} USD`],
      ["Fills", m.fill_count],
      ["Max DD", `${fmt(m.max_drawdown, 2)} USD`],
      ["Risk Violations", viols.length],
    ]
      .map(([k, v]) => `<div class="kv-item"><span class="kv-k">${esc(k)}:</span><span class="mono">${esc(v)}</span></div>`)
      .join("");

    const xs = pts.map((p) => p.timestamp_ms / 1000.0);
    const pnls = pts.map((p) => p.mtm_pnl);
    const invs = pts.map((p) => p.inventory);
    const spreads = pts.map((p) =>
      p.bid_ticks !== null && p.ask_ticks !== null ? p.ask_ticks - p.bid_ticks : null
    );

    const accent = cssVar("--accent");
    const posC = cssVar("--pos");
    const negC = cssVar("--neg");
    const muted = cssVar("--muted");

    const drawRiskAndFillsPlugin = () => ({
      hooks: {
        draw: [
          (u) => {
            const ctx = u.ctx;
            const yTop = u.bbox.top;
            const yBot = u.bbox.top + u.bbox.height;
            // Fills as small dots along PnL
            fills.forEach((f) => {
              const xPx = u.valToPos(f.timestamp_ms / 1000.0, "x", true);
              let nearest = 0;
              let bestD = Infinity;
              for (let i = 0; i < pts.length; i++) {
                const d = Math.abs(pts[i].timestamp_ms - f.timestamp_ms);
                if (d < bestD) { bestD = d; nearest = i; }
              }
              const yPx = u.valToPos(pnls[nearest] || 0, "y", true);
              ctx.fillStyle = f.side === "BUY" ? posC : negC;
              ctx.beginPath();
              ctx.arc(xPx, yPx, 2.5, 0, Math.PI * 2);
              ctx.fill();
            });
            // Violations & kill switch ticks
            viols.slice(0, 60).forEach((v) => {
              const xPx = u.valToPos(v.timestamp_ms / 1000.0, "x", true);
              ctx.strokeStyle = v.action_taken === "KILL_SWITCH" ? negC : muted;
              ctx.lineWidth = v.action_taken === "KILL_SWITCH" ? 2 : 1;
              ctx.beginPath();
              ctx.moveTo(xPx, yTop);
              ctx.lineTo(xPx, yTop + 14);
              ctx.stroke();
            });
            ks.forEach((ev) => {
              const xPx = u.valToPos(ev.timestamp_ms / 1000.0, "x", true);
              ctx.strokeStyle = negC;
              ctx.lineWidth = 2;
              ctx.beginPath();
              ctx.moveTo(xPx, yTop);
              ctx.lineTo(xPx, yBot);
              ctx.stroke();
            });
          },
        ],
        setCursor: [
          (u) => {
            const idx = u.cursor.idx;
            if (idx === null || idx === undefined || !pts[idx]) return;
            const pt = pts[idx];
            const nearViol = viols.find((v) => Math.abs(v.timestamp_ms - pt.timestamp_ms) <= 150);
            const vTxt = nearViol ? ` | Risk: ${nearViol.rule} (${nearViol.action_taken}: ${nearViol.detail})` : "";
            $("insp-hover-readout").textContent =
              `t=${fmt(pt.timestamp_ms / 1000, 2)}s | PnL=${fmtSigned(pt.mtm_pnl, 2)} USD | inv=${pt.inventory}${vTxt}`;
          },
        ],
      },
    });

    const pnlChart = renderUPlotLine(
      $("chart-insp-pnl"),
      "PnL (USD)",
      xs,
      [{ label: "MTM PnL (USD)", stroke: accent, values: pnls }],
      { plugins: [drawRiskAndFillsPlugin()] }
    );
    $("chart-insp-pnl").setAttribute(
      "aria-label",
      `MTM PnL over 60 seconds for ${ep.strategy}, ending at ${fmt(pnls[pnls.length - 1], 2)} USD with ${fills.length} fills.`
    );
    void pnlChart;

    renderUPlotLine($("chart-insp-inv"), "Inventory (shares)", xs, [
      { label: "Inventory", stroke: accent, values: invs },
      { label: "+Limit", stroke: negC, dash: [4, 4], values: xs.map(() => maxInv) },
      { label: "-Limit", stroke: negC, dash: [4, 4], values: xs.map(() => -maxInv) },
    ]);
    $("chart-insp-inv").setAttribute(
      "aria-label",
      `Inventory trajectory over time bounded by plus or minus ${maxInv} shares.`
    );

    renderUPlotLine($("chart-insp-spread"), "Spread (ticks)", xs, [
      { label: "Quote Spread (ticks)", stroke: posC, spanGaps: true, values: spreads },
    ]);
    $("chart-insp-spread").setAttribute(
      "aria-label",
      `Quoted spread in ticks over time for ${ep.strategy}.`
    );

    const step = Math.max(1, Math.floor(pts.length / 40));
    const sampled = pts.filter((_, i) => i % step === 0);
    renderDataTableToggle(
      "insp-pnl-table-wrap",
      ["Time (ms)", "MTM PnL (USD)", "Mid (USD)", "Event"],
      sampled.map((p) => [p.timestamp_ms, fmt(p.mtm_pnl, 2), fmt(p.mid_price, 2), p.event_kind]),
      "Sampled MTM PnL series"
    );
    renderDataTableToggle(
      "insp-inv-table-wrap",
      ["Time (ms)", "Inventory (shares)", "Cash (USD)"],
      sampled.map((p) => [p.timestamp_ms, p.inventory, fmt(p.cash, 2)]),
      "Sampled inventory series"
    );
    renderDataTableToggle(
      "insp-spread-table-wrap",
      ["Time (ms)", "Bid (ticks)", "Ask (ticks)", "Spread (ticks)"],
      sampled.map((p) => [
        p.timestamp_ms,
        p.bid_ticks ?? "--",
        p.ask_ticks ?? "--",
        p.bid_ticks !== null && p.ask_ticks !== null ? p.ask_ticks - p.bid_ticks : "--",
      ]),
      "Sampled quote spread series"
    );
  }

  function populateReplaySelector() {
    const rep = STATE.replay;
    if (!rep || !rep.replays) return;
    const flat = [];
    for (const [reg, byStrat] of Object.entries(rep.replays)) {
      for (const [strat, ep] of Object.entries(byStrat)) {
        flat.push({ label: `${strat} | ${reg} | seed ${ep.seed}`, ep });
      }
    }
    STATE.replayCatalog = flat;
    const sel = $("replay-run-select");
    sel.innerHTML = flat.map((item, idx) => `<option value="${idx}">${esc(item.label)}</option>`).join("");
    loadReplayEpisode(0);
  }

  function loadReplayEpisode(idx) {
    const cat = STATE.replayCatalog || [];
    if (!cat[idx]) return;
    STATE.replayFrames = cat[idx].ep.frames || [];
    STATE.replayIdx = 0;
    const sl = $("replay-slider");
    sl.min = "0";
    sl.max = String(Math.max(0, STATE.replayFrames.length - 1));
    sl.value = "0";
    renderReplayFrame();
  }

  function renderReplayFrame() {
    const frames = STATE.replayFrames;
    if (!frames.length) {
      $("replay-empty").hidden = false;
      $("replay-empty").textContent = "Missing outputs/replay.json. Run make bench to record order book replay.";
      return;
    }
    $("replay-empty").hidden = true;
    const idx = Math.max(0, Math.min(frames.length - 1, STATE.replayIdx));
    STATE.replayIdx = idx;
    $("replay-slider").value = String(idx);
    $("replay-frame-meta").textContent = `${idx + 1} / ${frames.length}`;

    const fr = frames[idx];
    const lt = fr.last_trade
      ? `${fr.last_trade.side || ""} ${fr.last_trade.size}@${fmt(fr.last_trade.price, 2)}`
      : "None";
    $("replay-telemetry").innerHTML = [
      ["Timestamp", `${fr.timestamp_ms} ms`],
      ["Seq", fr.seq],
      ["Event", fr.event_type],
      ["Last Trade", lt],
      ["Agent Quotes", `${fr.agent_bid_ticks ?? "--"} / ${fr.agent_ask_ticks ?? "--"} ticks`],
      ["Inventory", `${fr.agent_inventory} sh`],
      ["Agent PnL", `${fmtSigned(fr.agent_pnl, 2)} USD`],
    ]
      .map(([k, v]) => `<div class="kv-item"><span class="kv-k">${esc(k)}:</span><span class="mono">${esc(v)}</span></div>`)
      .join("");

    const bids = fr.bids || [];
    const asks = fr.asks || [];
    $("replay-bids-table").querySelector("tbody").innerHTML = Array.from({ length: 5 }, (_, i) => {
      const b = bids[i];
      if (!b) return `<tr><td class="num muted">--</td><td class="num muted">--</td><td class="num muted">--</td><td class="num muted">--</td></tr>`;
      return `<tr><td class="num">${b.order_count}</td><td class="num">${b.total_size}</td><td class="num">${b.price_ticks}</td><td class="num pos">${fmt(b.price, 2)}</td></tr>`;
    }).join("");

    $("replay-asks-table").querySelector("tbody").innerHTML = Array.from({ length: 5 }, (_, i) => {
      const a = asks[i];
      if (!a) return `<tr><td class="num muted">--</td><td class="num muted">--</td><td class="num muted">--</td><td class="num muted">--</td></tr>`;
      return `<tr><td class="num neg">${fmt(a.price, 2)}</td><td class="num">${a.price_ticks}</td><td class="num">${a.total_size}</td><td class="num">${a.order_count}</td></tr>`;
    }).join("");
  }

  function renderMarkouts() {
    const s = STATE.summary;
    if (!s) return;
    const reg = STATE.regime;
    $("markout-regime-badge").textContent = reg;
    const regData = (s.aggregates && s.aggregates[reg]) || {};
    const strats = Object.keys(regData);
    const sel = $("markout-band-strategy");
    if (!sel.options.length && strats.length) {
      sel.innerHTML = strats.map((x) => `<option value="${esc(x)}">${esc(x)}</option>`).join("");
      if (strats.includes("toxicity_aware")) sel.value = "toxicity_aware";
    }
    const focusStrat = sel.value || strats[0];
    const horizons = [100, 1000, 10000];

    // Draw clean SVG markout chart with shaded CI band for focusStrat
    const svgHost = $("chart-markouts");
    const W = 640, H = 230, padL = 58, padR = 135, padT = 16, padB = 34;
    const allVals = [];
    strats.forEach((st) => {
      horizons.forEach((h) => {
        const mo = regData[st].markouts && regData[st].markouts[String(h)];
        if (mo) allVals.push(mo.mean, mo.ci_low, mo.ci_high);
      });
    });
    const minY = Math.min(-0.01, ...allVals);
    const maxY = Math.max(0.01, ...allVals);
    const xPos = (i) => padL + (i / (horizons.length - 1)) * (W - padL - padR);
    const yPos = (v) => padT + ((maxY - v) / (maxY - minY || 1)) * (H - padT - padB);

    const palette = ["#64748b", "#0f766e", "#b45309", "#1d4ed8", "#15803d"];
    const borderC = cssVar("--border");
    const textC = cssVar("--text");
    const mutedC = cssVar("--muted");
    const bandC = cssVar("--band");

    let bandSvg = "";
    const focusMo = regData[focusStrat] && regData[focusStrat].markouts;
    if (focusMo) {
      const upper = horizons.map((h, i) => `${xPos(i).toFixed(1)},${yPos((focusMo[String(h)] || {}).ci_high || 0).toFixed(1)}`);
      const lower = horizons.slice().reverse().map((h, ri) => {
        const i = horizons.length - 1 - ri;
        return `${xPos(i).toFixed(1)},${yPos((focusMo[String(h)] || {}).ci_low || 0).toFixed(1)}`;
      });
      bandSvg = `<polygon points="${upper.concat(lower).join(" ")}" fill="${bandC}" />`;
    }

    const linesSvg = strats
      .map((st, idx) => {
        const col = palette[idx % palette.length];
        const pts = horizons
          .map((h, i) => {
            const mo = regData[st].markouts && regData[st].markouts[String(h)];
            return `${xPos(i).toFixed(1)},${yPos(mo ? mo.mean : 0).toFixed(1)}`;
          })
          .join(" ");
        const lastMo = regData[st].markouts && regData[st].markouts["10000"];
        const ly = yPos(lastMo ? lastMo.mean : 0);
        return `
          <polyline fill="none" stroke="${col}" stroke-width="${st === focusStrat ? 2.5 : 1.5}" points="${pts}" />
          <text x="${W - padR + 6}" y="${(ly + 4).toFixed(1)}" fill="${col}" font-size="11">${esc(st)}</text>`;
      })
      .join("");

    const zeroY = yPos(0);
    svgHost.innerHTML = `
      <svg class="chart-svg" viewBox="0 0 ${W} ${H}" aria-hidden="true">
        <line x1="${padL}" y1="${zeroY.toFixed(1)}" x2="${W - padR}" y2="${zeroY.toFixed(1)}" stroke="${borderC}" stroke-dasharray="4 4" />
        <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${H - padB}" stroke="${borderC}" />
        <line x1="${padL}" y1="${H - padB}" x2="${W - padR}" y2="${H - padB}" stroke="${borderC}" />
        ${bandSvg}
        ${linesSvg}
        ${horizons.map((h, i) => `<text x="${xPos(i).toFixed(1)}" y="${H - 10}" text-anchor="middle" fill="${mutedC}" font-size="11">${h}ms</text>`).join("")}
        <text x="${padL - 6}" y="${padT + 8}" text-anchor="end" fill="${mutedC}" font-size="11">${fmt(maxY, 3)}</text>
        <text x="${padL - 6}" y="${H - padB}" text-anchor="end" fill="${mutedC}" font-size="11">${fmt(minY, 3)}</text>
        <text x="${padL}" y="11" fill="${textC}" font-size="11">Markout (USD/share)</text>
      </svg>`;
    svgHost.setAttribute("aria-label", `Post-fill markout across 100ms, 1000ms, 10000ms in ${reg} with 95% CI band on ${focusStrat}.`);

    renderDataTableToggle(
      "markouts-table-wrap",
      ["Strategy", "100ms (USD)", "1000ms (USD)", "10000ms (USD)"],
      strats.map((st) => [
        st,
        fmtSigned(regData[st].markouts["100"].mean, 4),
        fmtSigned(regData[st].markouts["1000"].mean, 4),
        fmtSigned(regData[st].markouts["10000"].mean, 4),
      ]),
      `Markout values by horizon in ${reg}`
    );

    $("markout-summary-table").querySelector("tbody").innerHTML = strats
      .map((st) => {
        const m = regData[st];
        return `
        <tr>
          <td class="mono">${esc(st)}</td>
          <td class="num ${pnlClass(m.markouts["100"].mean)}">${esc(fmtSigned(m.markouts["100"].mean, 4))}</td>
          <td class="num ${pnlClass(m.markouts["1000"].mean)}">${esc(fmtSigned(m.markouts["1000"].mean, 4))}</td>
          <td class="num ${pnlClass(m.markouts["10000"].mean)}">${esc(fmtSigned(m.markouts["10000"].mean, 4))}</td>
          <td class="num">${esc(fmtCI(m.adverse_selection_cost, 4))}</td>
          <td class="num">${esc(fmt(m.spread_capture.mean, 4))}</td>
        </tr>`;
      })
      .join("");
  }

  function renderCalibration() {
    const s = STATE.summary;
    if (!s || !s.calibration) return;
    const cal = s.calibration;
    const tc = cal.train_calibration || {};
    const sp = cal.split_info || {};
    const th = cal.best_threshold;
    $("cal-split-badge").textContent = `Train seeds: ${(sp.train_seeds || [])[0]}..${(sp.train_seeds || []).slice(-1)[0]} (disjoint=${sp.disjoint})`;
    $("cal-thresh-label").textContent = `Calibrated Threshold θ* = ${fmt(th, 2)}`;

    $("cal-metrics-strip").innerHTML = [
      ["Selected θ*", fmt(th, 2)],
      ["Selection Rule", cal.selection_criterion],
      ["Brier Score", fmt(tc.brier_score, 4)],
      ["ECE", fmt(tc.ece, 4)],
      ["Pearson r", fmt(tc.pearson_r, 3)],
      ["Samples (train)", tc.n_samples],
    ]
      .map(([k, v]) => `<div class="kv-item"><span class="kv-k">${esc(k)}:</span><span class="mono">${esc(v)}</span></div>`)
      .join("");

    // Reliability SVG
    const relHost = $("chart-cal-reliability");
    const mp = tc.mean_pred || [];
    const er = tc.empirical_rate || [];
    const cnts = tc.count || [];
    const W = 420, H = 230, pL = 46, pR = 16, pT = 16, pB = 34;
    const xP = (v) => pL + v * (W - pL - pR);
    const yP = (v) => pT + (1 - v) * (H - pT - pB);
    const accent = cssVar("--accent");
    const borderC = cssVar("--border");
    const mutedC = cssVar("--muted");
    const negC = cssVar("--neg");

    const validPts = mp
      .map((x, i) => (x !== null && er[i] !== null ? `${xP(x).toFixed(1)},${yP(er[i]).toFixed(1)}` : null))
      .filter(Boolean);
    const thX = xP(th).toFixed(1);
    relHost.innerHTML = `
      <svg class="chart-svg" viewBox="0 0 ${W} ${H}" aria-hidden="true">
        <line x1="${pL}" y1="${pT}" x2="${pL}" y2="${H - pB}" stroke="${borderC}" />
        <line x1="${pL}" y1="${H - pB}" x2="${W - pR}" y2="${H - pB}" stroke="${borderC}" />
        <line x1="${pL}" y1="${H - pB}" x2="${W - pR}" y2="${pT}" stroke="${mutedC}" stroke-dasharray="4 4" />
        <line x1="${thX}" y1="${pT}" x2="${thX}" y2="${H - pB}" stroke="${negC}" stroke-width="1.5" stroke-dasharray="3 3" />
        <text x="${Number(thX) + 4}" y="${pT + 12}" fill="${negC}" font-size="11">θ*=${fmt(th, 2)}</text>
        <polyline fill="none" stroke="${accent}" stroke-width="2" points="${validPts.join(" ")}" />
        ${mp.map((x, i) => (x !== null && er[i] !== null ? `<circle cx="${xP(x).toFixed(1)}" cy="${yP(er[i]).toFixed(1)}" r="3.5" fill="${accent}" />` : "")).join("")}
        <text x="${pL}" y="${H - 18}" fill="${mutedC}" font-size="10">0.0</text>
        <text x="${W - pR}" y="${H - 18}" text-anchor="end" fill="${mutedC}" font-size="10">1.0</text>
        <text x="${pL - 6}" y="${pT + 8}" text-anchor="end" fill="${mutedC}" font-size="10">1.0</text>
        <text x="${pL - 6}" y="${H - pB}" text-anchor="end" fill="${mutedC}" font-size="10">0.0</text>
        <text x="${W / 2}" y="${H - 6}" text-anchor="middle" fill="${mutedC}" font-size="11">Predicted Φ_t</text>
        <text x="12" y="${H / 2}" text-anchor="middle" transform="rotate(-90 12 ${H / 2})" fill="${mutedC}" font-size="11">Empirical Rate</text>
      </svg>`;
    relHost.setAttribute("aria-label", `Reliability diagram with calibrated threshold at ${fmt(th, 2)} and Brier score ${fmt(tc.brier_score, 4)}.`);

    renderDataTableToggle(
      "cal-reliability-table-wrap",
      ["Bin", "Mean Pred Φ_t", "Empirical Rate", "Count"],
      mp.map((x, i) => [i + 1, x !== null ? fmt(x, 3) : "--", er[i] !== null ? fmt(er[i], 3) : "--", cnts[i] || 0]),
      "Reliability bins on train split"
    );

    const sweep = cal.sweep_results || [];
    const sHost = $("chart-cal-sweep");
    if (sweep.length) {
      const ths = sweep.map((r) => r.threshold);
      const scores = sweep.map((r) => r.score);
      const minS = Math.min(...scores);
      const maxS = Math.max(...scores);
      const sxP = (v) => pL + ((v - Math.min(...ths)) / (Math.max(...ths) - Math.min(...ths) || 1)) * (W - pL - pR);
      const syP = (v) => pT + ((maxS - v) / (maxS - minS || 1)) * (H - pT - pB);
      const sPts = sweep.map((r) => `${sxP(r.threshold).toFixed(1)},${syP(r.score).toFixed(1)}`).join(" ");
      const bestX = sxP(th).toFixed(1);
      sHost.innerHTML = `
        <svg class="chart-svg" viewBox="0 0 ${W} ${H}" aria-hidden="true">
          <line x1="${pL}" y1="${pT}" x2="${pL}" y2="${H - pB}" stroke="${borderC}" />
          <line x1="${pL}" y1="${H - pB}" x2="${W - pR}" y2="${H - pB}" stroke="${borderC}" />
          <line x1="${bestX}" y1="${pT}" x2="${bestX}" y2="${H - pB}" stroke="${negC}" stroke-width="1.5" stroke-dasharray="3 3" />
          <text x="${Number(bestX) + 6}" y="${pT + 26}" fill="${negC}" font-size="11">θ*=${fmt(th, 2)}</text>
          <polyline fill="none" stroke="${accent}" stroke-width="2" points="${sPts}" />
          ${sweep.map((r) => `<circle cx="${sxP(r.threshold).toFixed(1)}" cy="${syP(r.score).toFixed(1)}" r="3.5" fill="${accent}" />`).join("")}
          <text x="${pL}" y="${H - 18}" fill="${mutedC}" font-size="10">${fmt(Math.min(...ths), 2)}</text>
          <text x="${W - pR}" y="${H - 18}" text-anchor="end" fill="${mutedC}" font-size="10">${fmt(Math.max(...ths), 2)}</text>
          <text x="${W / 2}" y="${H - 6}" text-anchor="middle" fill="${mutedC}" font-size="11">Candidate Threshold θ</text>
          <text x="12" y="${H / 2}" text-anchor="middle" transform="rotate(-90 12 ${H / 2})" fill="${mutedC}" font-size="11">Composite Score</text>
        </svg>`;
      sHost.setAttribute("aria-label", `Train-split threshold sweep selecting theta=${fmt(th, 2)}.`);
    }

    renderDataTableToggle(
      "cal-sweep-table-wrap",
      ["Threshold θ", "Composite Score", "Train Mean PnL", "Train Mean Sharpe"],
      sweep.map((r) => [fmt(r.threshold, 2), fmt(r.score, 3), fmt(r.mean_pnl, 2), fmt(r.mean_sharpe, 3)]),
      "Threshold sweep on training split"
    );
  }

  function renderSensitivity() {
    const sens = STATE.sensitivity;
    if (!sens) return;
    const reg = STATE.regime === "no_informed" ? "toxic_heavy" : STATE.regime;
    $("sens-regime-badge").textContent = `Regime: ${reg}`;

    const setsObj = sens.sets || {};
    const setNames = ["baseline", ...Object.keys(setsObj)];
    const headRow = $("sensitivity-table").querySelector("thead tr");
    headRow.innerHTML =
      `<th scope="col">Strategy</th>` + setNames.map((n) => `<th scope="col" class="num">${esc(n)}</th>`).join("");

    const tbody = $("sensitivity-table").querySelector("tbody");
    tbody.innerHTML = (sens.strategies || [])
      .map((strat) => {
        const cells = setNames
          .map((setName) => {
            const agg =
              setName === "baseline"
                ? sens.baseline && sens.baseline[reg] && sens.baseline[reg][strat]
                : setsObj[setName] &&
                  setsObj[setName].regimes &&
                  setsObj[setName].regimes[reg] &&
                  setsObj[setName].regimes[reg][strat];
            if (!agg) return `<td class="num muted">--</td>`;
            const mean = agg.total_pnl.mean;
            return `<td class="num ${pnlClass(mean)}">${esc(fmtSigned(mean, 2))}</td>`;
          })
          .join("");
        return `<tr><td class="mono">${esc(strat)}</td>${cells}</tr>`;
      })
      .join("");

    const defs = Object.entries(setsObj).map(([name, obj]) => {
      return `<tr><td class="mono">${esc(name)}</td><td>${esc(obj.description || "")}</td><td class="mono">${esc(JSON.stringify(obj.overrides || {}))}</td></tr>`;
    });
    $("sensitivity-defs").innerHTML = `<table><thead><tr><th scope="col">Set</th><th scope="col">Description</th><th scope="col">Overrides</th></tr></thead><tbody>${defs.join("")}</tbody></table>`;
  }

  function renderTournament() {
    const t = STATE.tournament;
    if (!t) return;
    $("tourney-updated").textContent = `Last updated: ${t.last_updated || "--"}`;
    const proto = t.protocol || {};
    $("tourney-protocol-meta").textContent = `${t.n_matches || 0} matches | ${proto.scoring || ""}`;

    $("tournament-table").querySelector("tbody").innerHTML = (t.leaderboard || [])
      .map((row) => {
        const h2hStr = Object.entries(row.h2h_record || {})
          .map(([opp, rec]) => `${opp}: ${rec}`)
          .join(" | ");
        return `
        <tr class="${row.rank === 1 ? "row-highlight" : ""}">
          <td class="num">${row.rank}</td>
          <td class="mono">${esc(row.strategy)}</td>
          <td class="num">${row.points}</td>
          <td class="num">${row.wins}</td>
          <td class="num ${pnlClass(row.mean_pnl)}">${esc(fmtSigned(row.mean_pnl, 2))}</td>
          <td class="num ${pnlClass(row.mean_sharpe)}">${esc(fmt(row.mean_sharpe, 3))}</td>
          <td class="mono">${esc(h2hStr)}</td>
        </tr>`;
      })
      .join("");
  }

  function renderAbout() {
    const s = STATE.summary;
    if (!s) return;
    $("about-provenance-strip").innerHTML = [
      ["Git Commit SHA", s.git_commit || "uncommitted"],
      ["Config Hash", s.config_hash || "--"],
      ["Last Benchmark UTC", s.last_updated || "--"],
      ["Primary Data", "Synthetic Seeded LOB (offline)"],
    ]
      .map(([k, v]) => `<div class="kv-item"><span class="kv-k">${esc(k)}:</span><span class="mono">${esc(v)}</span></div>`)
      .join("");

    const rows = flattenAssumptions(s.assumptions_metadata || {});
    $("assumptions-table").querySelector("tbody").innerHTML = rows
      .map(
        (a) => `
      <tr>
        <td class="mono">${esc(a.parameter)}</td>
        <td class="mono">${esc(JSON.stringify(a.value))} ${esc(a.unit || "")}</td>
        <td>${esc(a.rationale || "")}</td>
      </tr>`
      )
      .join("");
  }

  function renderActiveView() {
    if (STATE.activeView === "overview") renderOverview();
    else if (STATE.activeView === "inspector") renderInspector();
    else if (STATE.activeView === "replay") renderReplayFrame();
    else if (STATE.activeView === "markouts") renderMarkouts();
    else if (STATE.activeView === "calibration") renderCalibration();
    else if (STATE.activeView === "sensitivity") renderSensitivity();
    else if (STATE.activeView === "tournament") renderTournament();
    else if (STATE.activeView === "about") renderAbout();
  }

  function switchView(viewName) {
    STATE.activeView = viewName;
    document.querySelectorAll(".nav-btn").forEach((b) => {
      const active = b.dataset.view === viewName;
      b.classList.toggle("active", active);
      if (active) b.setAttribute("aria-current", "page");
      else b.removeAttribute("aria-current");
    });
    document.querySelectorAll(".view-panel").forEach((p) => {
      const show = p.id === `view-${viewName}`;
      p.hidden = !show;
      p.classList.toggle("active", show);
    });
    renderActiveView();
  }

  async function loadAll() {
    const files = [
      ["summary", "./outputs/summary.json", "make bench"],
      ["sensitivity", "./outputs/sensitivity.json", "make bench"],
      ["tournament", "./outputs/tournament.json", "make tournament"],
      ["traces", "./outputs/traces.json", "make bench"],
      ["replay", "./outputs/replay.json", "make bench"],
    ];
    const missing = [];
    const results = await Promise.allSettled(
      files.map(async ([key, url, cmd]) => {
        const res = await fetch(url);
        if (!res.ok) throw new Error(`${url} (${res.status}) -> run ${cmd}`);
        STATE[key] = await res.json();
      })
    );
    results.forEach((r, idx) => {
      if (r.status === "rejected") missing.push(`Missing ${files[idx][1]} (run ${files[idx][2]})`);
    });

    const banner = $("status-banner");
    if (missing.length) {
      banner.className = "status-banner err";
      banner.textContent = missing.join(" | ");
    } else {
      banner.className = "status-banner ok";
      banner.textContent = "";
    }

    if (STATE.summary) {
      $("meta-config-hash").textContent = STATE.summary.config_hash || "--";
      const sp = STATE.summary.split_info || {};
      $("meta-seed-count").textContent = String(sp.n_test_seeds || (sp.test_seeds || []).length || "--");
      $("meta-threshold").textContent = fmt(STATE.summary.calibrated_threshold, 2);
    }
    populateInspectorSelectors();
    populateReplaySelector();
    renderActiveView();
  }

  function initEvents() {
    document.querySelectorAll(".table-wrap").forEach((el) => {
      el.setAttribute("tabindex", "0");
    });
    document.querySelectorAll(".nav-btn").forEach((btn) => {
      btn.addEventListener("click", () => switchView(btn.dataset.view));
    });

    $("global-regime-select").addEventListener("change", (e) => {
      STATE.regime = e.target.value;
      renderActiveView();
    });

    document.querySelectorAll("#overview-table .sort-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const key = btn.dataset.sort;
        if (STATE.sortKey === key) STATE.sortAsc = !STATE.sortAsc;
        else { STATE.sortKey = key; STATE.sortAsc = key === "strategy"; }
        renderOverview();
      });
    });

    $("theme-toggle").addEventListener("click", () => {
      const root = document.documentElement;
      const next = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
      root.setAttribute("data-theme", next);
      $("theme-toggle").setAttribute("aria-pressed", String(next === "dark"));
      $("theme-toggle").textContent = `Theme: ${next === "dark" ? "Dark" : "Light"}`;
      renderActiveView();
    });

    ["insp-strategy", "insp-regime", "insp-seed"].forEach((id) => {
      $(id).addEventListener("change", renderInspector);
    });
    $("markout-band-strategy").addEventListener("change", renderMarkouts);
    $("replay-run-select").addEventListener("change", (e) => loadReplayEpisode(Number(e.target.value)));
    $("replay-slider").addEventListener("input", (e) => {
      STATE.replayIdx = Number(e.target.value);
      renderReplayFrame();
    });
    $("replay-prev").addEventListener("click", () => {
      STATE.replayIdx = Math.max(0, STATE.replayIdx - 1);
      renderReplayFrame();
    });
    $("replay-next").addEventListener("click", () => {
      STATE.replayIdx = Math.min(STATE.replayFrames.length - 1, STATE.replayIdx + 1);
      renderReplayFrame();
    });
    document.addEventListener("keydown", (e) => {
      if (STATE.activeView !== "replay") return;
      if (e.key === "ArrowLeft") {
        STATE.replayIdx = Math.max(0, STATE.replayIdx - 1);
        renderReplayFrame();
      } else if (e.key === "ArrowRight") {
        STATE.replayIdx = Math.min(STATE.replayFrames.length - 1, STATE.replayIdx + 1);
        renderReplayFrame();
      }
    });
  }

  initEvents();
  loadAll();
})();
