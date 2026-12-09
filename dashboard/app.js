(() => {
  "use strict";

  const data = window.PORTFOLIO_DATA;
  if (!data) {
    document.body.innerHTML = "<p style='padding:2rem;font-family:sans-serif'>Failed to load portfolio_data.js.</p>";
    return;
  }

  const { model, params, summary, clients } = data;
  const fmtR = (val, decimals = 0) =>
    "R" + Number(val).toLocaleString("en-ZA", { minimumFractionDigits: decimals, maximumFractionDigits: decimals });
  const fmtPct = (val, d = 2) => (Number(val) * 100).toFixed(d) + "%";

  // Hydrate KPIs
  document.getElementById("kpiDisbursed").textContent = fmtR(summary.totalDisbursed);
  document.getElementById("kpiPoolSub").textContent =
    `${((summary.totalDisbursed / params.pool) * 100).toFixed(2)}% of ${fmtR(params.pool)} deployed · ${fmtR(summary.remainingPool)} unallocated`;
  document.getElementById("poolProgress").style.width = `${(summary.totalDisbursed / params.pool) * 100}%`;

  document.getElementById("kpiProfit").textContent = fmtR(summary.expectedProfit);
  document.getElementById("kpiProfitSub").textContent =
    `${fmtPct(summary.returnOnCapital)} return on capital · Pool cutoff ≥ ${fmtPct(summary.cutoffProfitPerRand, 3)}/R`;

  document.getElementById("kpiFunded").textContent = `${summary.fundedCount} Funded`;
  document.getElementById("kpiStatusSub").textContent =
    `${summary.waitlistedCount} Waitlisted (Pool Cap) · ${summary.declinedCount} Declined`;

  document.getElementById("kpiAvgLoan").textContent = `${fmtR(summary.meanFundedLoan)} Avg Loan`;
  document.getElementById("kpiRiskSub").textContent =
    `Mean p_i: ${fmtPct(summary.meanPi)} overall · ${fmtPct(summary.meanPiFunded)} funded`;

  // State
  const state = {
    status: "all",
    search: "",
    contract: "all",
    tenure: "all",
    sort: "rank",
    riskBin: null, // [lo, hi] when user clicks a p_i histogram bar
    wideMode: "curve",
    page: 1,
    pageSize: 50,
  };

  // --- Interactive SVG Charts ---
  function attachTooltip(container, svg) {
    let tip = container.querySelector(".tooltip-chart");
    if (!tip) {
      tip = document.createElement("div");
      tip.className = "tooltip-chart hidden";
      container.appendChild(tip);
    }
    svg.querySelectorAll("[data-tip]").forEach((el) => {
      el.addEventListener("mouseenter", (e) => {
        tip.textContent = el.getAttribute("data-tip");
        tip.classList.remove("hidden");
        const rect = container.getBoundingClientRect();
        tip.style.left = Math.min(rect.width - 180, Math.max(8, e.clientX - rect.left + 12)) + "px";
        tip.style.top = Math.max(8, e.clientY - rect.top - 34) + "px";
      });
      el.addEventListener("mousemove", (e) => {
        const rect = container.getBoundingClientRect();
        tip.style.left = Math.min(rect.width - 180, Math.max(8, e.clientX - rect.left + 12)) + "px";
        tip.style.top = Math.max(8, e.clientY - rect.top - 34) + "px";
      });
      el.addEventListener("mouseleave", () => tip.classList.add("hidden"));
    });
  }

  function renderPiHistogram() {
    const container = document.getElementById("chartPi");
    const step = 0.03;
    const bins = [];
    for (let lo = 0; lo < 0.93; lo += step) {
      bins.push({ lo, hi: lo + step, funded: 0, waitlisted: 0, declined: 0 });
    }
    for (const c of clients) {
      const idx = Math.min(bins.length - 1, Math.floor(c.p / step));
      bins[idx][c.status]++;
    }
    const maxCount = Math.max(...bins.map((b) => b.funded + b.waitlisted + b.declined));
    const yMax = Math.ceil(maxCount / 50) * 50;

    const W = 540, H = 240, x0 = 42, y0 = 14, pw = 482, ph = 190;
    const bw = pw / bins.length;
    let out = `<svg viewBox="0 0 ${W} ${H}">`;
    for (let yv = 0; yv <= yMax; yv += 50) {
      const yy = y0 + ph - (yv / yMax) * ph;
      out += `<line x1="${x0}" y1="${yy}" x2="${x0 + pw}" y2="${yy}" stroke="#e2e8f0" stroke-width="1"/>`;
      out += `<text x="${x0 - 6}" y="${yy + 3.5}" text-anchor="end" font-size="10" fill="#64748b">${yv}</text>`;
    }

    bins.forEach((b, i) => {
      const x = x0 + i * bw + 1;
      const w = Math.max(bw - 2, 2);
      const hf = (b.funded / yMax) * ph;
      const hw = (b.waitlisted / yMax) * ph;
      const hd = (b.declined / yMax) * ph;
      const yf = y0 + ph - hf;
      const yw = yf - hw;
      const yd = yw - hd;
      const tot = b.funded + b.waitlisted + b.declined;
      const isSelected = state.riskBin && Math.abs(state.riskBin[0] - b.lo) < 1e-6;
      const tip = `${Math.round(b.lo * 100)}–${Math.round(b.hi * 100)}%: ${tot} clients (${b.funded} funded, ${b.waitlisted} waitlisted, ${b.declined} declined)`;

      out += `<g class="bar-group" style="cursor:pointer" data-bin-idx="${i}" data-tip="${tip}">`;
      if (hf > 0) out += `<rect x="${x}" y="${yf}" width="${w}" height="${hf}" fill="#0f766e"/>`;
      if (hw > 0) out += `<rect x="${x}" y="${yw}" width="${w}" height="${hw}" fill="#f59e0b"/>`;
      if (hd > 0) out += `<rect x="${x}" y="${yd}" width="${w}" height="${hd}" fill="#cbd5e1"/>`;
      if (isSelected) {
        out += `<rect x="${x - 1}" y="${y0}" width="${w + 2}" height="${ph}" fill="none" stroke="#1d4ed8" stroke-width="1.8"/>`;
      }
      out += `<rect x="${x}" y="${y0}" width="${w}" height="${ph}" fill="transparent"/>`;
      out += `</g>`;
    });

    const xBe = x0 + (0.2143 / 0.93) * pw;
    out += `<line x1="${xBe}" y1="${y0}" x2="${xBe}" y2="${y0 + ph}" stroke="#dc2626" stroke-width="1.4" stroke-dasharray="4,3"/>`;
    out += `<text x="${xBe + 5}" y="${y0 + 12}" font-size="10" font-weight="600" fill="#dc2626">Asymptotic break-even (21.4%)</text>`;
    out += `<line x1="${x0}" y1="${y0 + ph}" x2="${x0 + pw}" y2="${y0 + ph}" stroke="#334155" stroke-width="1.2"/>`;
    [0, 0.15, 0.30, 0.45, 0.60, 0.75, 0.90].forEach((t) => {
      const tx = x0 + (t / 0.93) * pw;
      out += `<text x="${tx}" y="${y0 + ph + 15}" text-anchor="middle" font-size="10" fill="#64748b">${Math.round(t * 100)}%</text>`;
    });
    out += `<text x="${x0 + pw / 2}" y="${H - 4}" text-anchor="middle" font-size="11" fill="#475569">Predicted 12-Month Default Probability (p_i)</text>`;
    out += `</svg>`;

    container.innerHTML = out;
    const svg = container.querySelector("svg");
    attachTooltip(container, svg);
    svg.querySelectorAll(".bar-group").forEach((g) => {
      g.addEventListener("click", () => {
        const b = bins[Number(g.getAttribute("data-bin-idx"))];
        if (state.riskBin && Math.abs(state.riskBin[0] - b.lo) < 1e-6) {
          state.riskBin = null;
        } else {
          state.riskBin = [b.lo, b.hi];
        }
        state.page = 1;
        renderPiHistogram();
        renderTable();
      });
    });
  }

  function renderLoanHistogram() {
    const container = document.getElementById("chartLoans");
    const step = 300;
    const numBins = 25; // 0..7500
    const counts = new Array(numBins).fill(0);
    for (const c of clients) {
      if (c.L > 0) {
        const idx = Math.min(numBins - 1, Math.floor(c.L / step));
        counts[idx]++;
      }
    }
    const maxC = Math.max(...counts);
    const yMax = Math.ceil(maxC / 30) * 30;

    const W = 540, H = 240, x0 = 42, y0 = 14, pw = 482, ph = 190;
    const bw = pw / numBins;
    let out = `<svg viewBox="0 0 ${W} ${H}">`;
    for (let yv = 0; yv <= yMax; yv += 30) {
      const yy = y0 + ph - (yv / yMax) * ph;
      out += `<line x1="${x0}" y1="${yy}" x2="${x0 + pw}" y2="${yy}" stroke="#e2e8f0" stroke-width="1"/>`;
      out += `<text x="${x0 - 6}" y="${yy + 3.5}" text-anchor="end" font-size="10" fill="#64748b">${yv}</text>`;
    }

    counts.forEach((cnt, i) => {
      const x = x0 + i * bw + 1.2;
      const w = Math.max(bw - 2.4, 2);
      const h = (cnt / yMax) * ph;
      const y = y0 + ph - h;
      const lo = i * step;
      const hi = (i + 1) * step;
      out += `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="1.5" fill="#1d4ed8" data-tip="${fmtR(lo)} – ${fmtR(hi)}: ${cnt} funded loans"/>`;
    });

    const xMean = x0 + (summary.meanFundedLoan / 7500) * pw;
    out += `<line x1="${xMean}" y1="${y0}" x2="${xMean}" y2="${y0 + ph}" stroke="#0f172a" stroke-width="1.4" stroke-dasharray="4,3"/>`;
    out += `<text x="${xMean + 6}" y="${y0 + 13}" font-size="10.5" font-weight="600" fill="#0f172a">Mean: ${fmtR(summary.meanFundedLoan)}</text>`;
    out += `<line x1="${x0}" y1="${y0 + ph}" x2="${x0 + pw}" y2="${y0 + ph}" stroke="#334155" stroke-width="1.2"/>`;
    [0, 1500, 3000, 4500, 6000, 7500].forEach((t) => {
      const tx = x0 + (t / 7500) * pw;
      out += `<text x="${tx}" y="${y0 + ph + 15}" text-anchor="middle" font-size="10" fill="#64748b">${fmtR(t)}</text>`;
    });
    out += `<text x="${x0 + pw / 2}" y="${H - 4}" text-anchor="middle" font-size="11" fill="#475569">Accepted Loan Amount L_i (Rands, 12-Month Term)</text>`;
    out += `</svg>`;

    container.innerHTML = out;
    attachTooltip(container, container.querySelector("svg"));
  }

  function renderWideChart() {
    const container = document.getElementById("chartWide");
    const titleEl = document.getElementById("wideChartTitle");
    const subEl = document.getElementById("wideChartSub");

    if (state.wideMode === "curve") {
      titleEl.textContent = "Capital Pool Profit Maximization Curve (Profit / Rand Ranking)";
      subEl.textContent = "Cumulative expected profit across R1,000,000 deployed (funded loans vs waitlisted profitable tail)";

      const ranked = clients
        .filter((c) => c.rank !== null)
        .sort((a, b) => a.rank - b.rank);

      let cumCap = 0;
      let cumProf = 0;
      const ptsFunded = [{ cap: 0, prof: 0 }];
      const ptsWait = [];
      let poolHitPoint = null;

      for (const c of ranked) {
        if (c.status === "funded") {
          cumCap += c.L;
          cumProf += c.prof;
          ptsFunded.push({ cap: cumCap, prof: cumProf });
          poolHitPoint = { cap: cumCap, prof: cumProf };
        } else {
          cumCap += c.lmax;
          cumProf += c.prof;
          ptsWait.push({ cap: cumCap, prof: cumProf });
        }
      }

      const maxCap = Math.max(1450000, cumCap);
      const maxProf = Math.max(85000, cumProf * 1.05);
      const W = 1080, H = 220, x0 = 64, y0 = 16, pw = 986, ph = 166;
      const sx = (v) => x0 + (v / maxCap) * pw;
      const sy = (v) => y0 + ph - (v / maxProf) * ph;

      let out = `<svg viewBox="0 0 ${W} ${H}">`;
      [0, 20000, 40000, 60000, 80000].forEach((yv) => {
        const yy = sy(yv);
        out += `<line x1="${x0}" y1="${yy}" x2="${x0 + pw}" y2="${yy}" stroke="#e2e8f0" stroke-width="1"/>`;
        out += `<text x="${x0 - 8}" y="${yy + 3.5}" text-anchor="end" font-size="10" fill="#64748b">${fmtR(yv)}</text>`;
      });

      const dFunded = ptsFunded.map((p, idx) => `${idx === 0 ? "M" : "L"}${sx(p.cap).toFixed(1)},${sy(p.prof).toFixed(1)}`).join(" ");
      const waitStart = [poolHitPoint, ...ptsWait];
      const dWait = waitStart.map((p, idx) => `${idx === 0 ? "M" : "L"}${sx(p.cap).toFixed(1)},${sy(p.prof).toFixed(1)}`).join(" ");

      const areaD = `${dFunded} L${sx(poolHitPoint.cap).toFixed(1)},${y0 + ph} L${x0},${y0 + ph} Z`;
      out += `<path d="${areaD}" fill="rgba(15, 118, 110, 0.12)"/>`;
      out += `<path d="${dFunded}" fill="none" stroke="#0f766e" stroke-width="2.8"/>`;
      out += `<path d="${dWait}" fill="none" stroke="#f59e0b" stroke-width="2.2" stroke-dasharray="5,4"/>`;

      const xCap = sx(1000000);
      out += `<line x1="${xCap}" y1="${y0}" x2="${xCap}" y2="${y0 + ph}" stroke="#0f172a" stroke-width="1.5" stroke-dasharray="4,3"/>`;
      out += `<circle cx="${sx(poolHitPoint.cap)}" cy="${sy(poolHitPoint.prof)}" r="5" fill="#0f766e" stroke="#ffffff" stroke-width="2" data-tip="Optimal R1M Cutoff: 763 loans · ${fmtR(poolHitPoint.cap)} disbursed · ${fmtR(poolHitPoint.prof, 2)} expected profit"/>`;
      out += `<text x="${xCap - 8}" y="${y0 + 14}" text-anchor="end" font-size="11" font-weight="700" fill="#0f172a">R1,000,000 Pool Limit → R67,813 Profit (763 Loans)</text>`;
      out += `<text x="${sx(1210000)}" y="${sy(74000)}" font-size="10.5" font-weight="600" fill="#b45309">Waitlisted demand (373 loans, +R413k)</text>`;

      out += `<line x1="${x0}" y1="${y0 + ph}" x2="${x0 + pw}" y2="${y0 + ph}" stroke="#334155" stroke-width="1.2"/>`;
      [0, 250000, 500000, 750000, 1000000, 1250000, 1413202].forEach((xv) => {
        out += `<text x="${sx(xv)}" y="${y0 + ph + 16}" text-anchor="middle" font-size="10" fill="#64748b">${fmtR(xv)}</text>`;
      });
      out += `<text x="${x0 + pw / 2}" y="${H - 3}" text-anchor="middle" font-size="11" fill="#475569">Cumulative Disbursed Capital Ranked by Profit per Rand (Rands)</text>`;
      out += `</svg>`;
      container.innerHTML = out;
      attachTooltip(container, container.querySelector("svg"));
    } else {
      titleEl.textContent = "Out-of-Fold Model Calibration Across 10 Risk Deciles (n = 10,000)";
      subEl.textContent = "Predicted default probability vs observed default rate (max decile gap: 1.6 pp; overall average: 18.9%)";

      const deciles = model.calibration;
      const W = 1080, H = 220, x0 = 56, y0 = 18, pw = 990, ph = 164;
      const maxP = 0.65;
      const groupW = pw / deciles.length;

      let out = `<svg viewBox="0 0 ${W} ${H}">`;
      [0, 0.15, 0.30, 0.45, 0.60].forEach((yv) => {
        const yy = y0 + ph - (yv / maxP) * ph;
        out += `<line x1="${x0}" y1="${yy}" x2="${x0 + pw}" y2="${yy}" stroke="#e2e8f0" stroke-width="1"/>`;
        out += `<text x="${x0 - 8}" y="${yy + 3.5}" text-anchor="end" font-size="10" fill="#64748b">${Math.round(yv * 100)}%</text>`;
      });

      deciles.forEach((d, idx) => {
        const gx = x0 + idx * groupW + groupW * 0.18;
        const bw = groupW * 0.28;
        const hp = (d.pred / maxP) * ph;
        const ha = (d.actual / maxP) * ph;
        out += `<rect x="${gx}" y="${y0 + ph - hp}" width="${bw}" height="${hp}" fill="#1d4ed8" rx="2" data-tip="Decile ${d.decile}: Mean Predicted ${fmtPct(d.pred)}"/>`;
        out += `<rect x="${gx + bw + 4}" y="${y0 + ph - ha}" width="${bw}" height="${ha}" fill="#0f766e" rx="2" data-tip="Decile ${d.decile}: Actual Default ${fmtPct(d.actual)}"/>`;
        out += `<text x="${gx + bw + 2}" y="${y0 + ph + 16}" text-anchor="middle" font-size="10.5" fill="#475569">D${d.decile}</text>`;
      });

      out += `<line x1="${x0}" y1="${y0 + ph}" x2="${x0 + pw}" y2="${y0 + ph}" stroke="#334155" stroke-width="1.2"/>`;
      out += `<rect x="${x0 + 20}" y="22" width="11" height="11" rx="2" fill="#1d4ed8"/><text x="${x0 + 36}" y="31.5" font-size="11" fill="#1e293b">Mean Predicted Default Rate</text>`;
      out += `<rect x="${x0 + 220}" y="22" width="11" height="11" rx="2" fill="#0f766e"/><text x="${x0 + 236}" y="31.5" font-size="11" fill="#1e293b">Observed Actual Default Rate</text>`;
      out += `</svg>`;
      container.innerHTML = out;
      attachTooltip(container, container.querySelector("svg"));
    }
  }

  // --- Exact Logistic Prediction & Profit Engine (shared with Simulator + Counterfactuals) ---
  function predictClient(f) {
    const isPrepaid = f.ct === "prepaid" ? 1 : 0;
    const isNew = f.ten < 6 ? 1 : 0;
    const lateCapped = Math.min(f.late, 4);
    const balRatio = f.bal / Math.max(f.arpu, 1);

    const vec = {
      monthly_arpu: f.arpu,
      tenure_months: f.ten,
      late_capped: lateCapped,
      days_since_last_payment: f.days,
      outstanding_balance: f.bal,
      complaints_count: f.comp,
      is_prepaid: isPrepaid,
      is_new: isNew,
      balance_ratio: balRatio,
    };

    let eta = model.intercept;
    for (const k of model.features) {
      eta += model.weights[k] * vec[k];
    }
    const p = 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, eta))));
    const lmax = Math.min(2 * f.arpu, params.maxLoan);
    const prof6 = lmax * (params.apr - params.cof) * 0.5 - p * lmax * (1 - params.rr) - params.orig;
    const prof12 = lmax * (params.apr - params.cof) * 1.0 - p * lmax * (1 - params.rr) - params.orig;
    const bestProf = Math.max(prof6, prof12);
    const bestTerm = prof12 >= prof6 ? 12 : 6;
    const ppr = lmax > 0 ? bestProf / lmax : -999;

    let verdict = "declined";
    if (bestProf > 0 && lmax >= params.minLoan) {
      verdict = ppr >= summary.cutoffProfitPerRand ? "funded" : "waitlisted";
    }
    return { p, lmax, prof6, prof12, bestProf, bestTerm, ppr, verdict, vec };
  }

  // Compute concrete credit-history changes needed to qualify
  function buildQualificationRoadmap(c) {
    const actions = [];
    const targetPpr = summary.cutoffProfitPerRand;

    if (c.status === "funded") {
      const safetyPct = ((c.pBe - c.p) * 100).toFixed(1);
      return [
        `<strong>Approved for Provision:</strong> Offer <strong>${fmtR(c.L)}</strong> over <strong>${c.n} months</strong> (Portfolio Rank #${c.rank} of ${summary.fundedCount} funded loans).`,
        `<strong>Safety Margin:</strong> Predicted default risk (${fmtPct(c.p)}) sits <strong>${safetyPct} pp below</strong> this loan's break-even threshold (${fmtPct(c.pBe)}).`,
        `<strong>Next Operational Steps:</strong> Confirm customer acceptance, apply R30 origination fee, and enroll on automated ${c.n}-month repayment tracking.`
      ];
    }

    // For waitlisted or declined: evaluate individual realistic improvements
    const baseEval = predictClient({
      arpu: c.arpu, ten: c.ten, ct: c.ct, late: c.late, days: c.days, bal: c.bal, comp: c.comp,
    });

    const checks = [];
    if (c.late > 0) {
      for (let targetLate = c.late - 1; targetLate >= 0; targetLate--) {
        const res = predictClient({ ...c, late: targetLate });
        if (res.verdict === "funded" || (c.status === "declined" && res.bestProf > 0)) {
          checks.push({
            score: res.verdict === "funded" ? 1 : 2,
            text: `Reduce 12-month late payments from <strong>${c.late} → ${targetLate}</strong> (lowers risk ${fmtPct(c.p)} → ${fmtPct(res.p)}, expected profit ${fmtR(res.bestProf, 2)}${res.verdict === "funded" ? " — <strong>qualifies for Funded Tier</strong>" : " — reaches break-even profitability"}).`,
          });
          break;
        }
      }
    }

    if (c.ten < 6) {
      const res = predictClient({ ...c, ten: 6 });
      checks.push({
        score: res.verdict === "funded" ? 1 : 3,
        text: `Reach <strong>6+ months tenure</strong> (currently ${c.ten}m; removes the new-customer penalty and shifts risk ${fmtPct(c.p)} → ${fmtPct(res.p)}, profit ${fmtR(res.bestProf, 2)}${res.verdict === "funded" ? " — <strong>qualifies for Funded Tier</strong>" : ""}).`,
      });
    }

    if (c.bal > 0) {
      const resZeroBal = predictClient({ ...c, bal: 0 });
      if (resZeroBal.p < c.p - 0.005) {
        // Find max affordable balance that clears pool cutoff (or break-even)
        let targetBal = null;
        for (let b = c.bal; b >= 0; b -= Math.max(10, Math.floor(c.bal / 25))) {
          const r = predictClient({ ...c, bal: b });
          if (r.verdict === "funded") {
            targetBal = b;
            break;
          }
        }
        if (targetBal !== null) {
          checks.push({
            score: 1,
            text: `Pay down outstanding balance from <strong>${fmtR(c.bal)} → ≤ ${fmtR(targetBal)}</strong> (improves balance-to-ARPU ratio and qualifies directly for the Funded Tier).`,
          });
        } else if (resZeroBal.bestProf > 0 && c.status === "declined") {
          checks.push({
            score: 2,
            text: `Clear outstanding balance of <strong>${fmtR(c.bal)}</strong> to lower risk to ${fmtPct(resZeroBal.p)} and reach positive expected profit (${fmtR(resZeroBal.bestProf, 2)}).`,
          });
        }
      }
    }

    if (c.days > 15) {
      const resDays = predictClient({ ...c, days: 7 });
      if (resDays.verdict === "funded" || (c.status === "declined" && resDays.bestProf > 0)) {
        checks.push({
          score: resDays.verdict === "funded" ? 1 : 2,
          text: `Make a recent payment/top-up (reduce days since last payment from <strong>${c.days} → ≤ 7 days</strong>; lowers risk to ${fmtPct(resDays.p)} and reaches ${fmtR(resDays.bestProf, 2)} profit).`,
        });
      }
    }

    if (c.comp > 0) {
      const resComp = predictClient({ ...c, comp: 0 });
      if (resComp.p < c.p - 0.01) {
        checks.push({
          score: resComp.verdict === "funded" ? 2 : 3,
          text: `Resolve open service complaints (<strong>${c.comp} → 0</strong> lowers predicted risk from ${fmtPct(c.p)} to ${fmtPct(resComp.p)}).`,
        });
      }
    }

    if (c.lmax <= 250 || (c.status === "waitlisted" && c.ppr < targetPpr)) {
      // Find ARPU needed to dilute R30 origination fee enough to hit targetPpr
      const denom = 0.15 - 0.70 * c.p - targetPpr;
      if (denom > 0.005 && c.lmax < params.maxLoan) {
        const reqL = Math.ceil(params.orig / denom);
        const reqArpu = Math.ceil(reqL / 2);
        if (reqArpu > c.arpu && reqArpu <= 5000) {
          checks.push({
            score: 2,
            text: `Increase monthly ARPU from <strong>${fmtR(c.arpu)} → ${fmtR(reqArpu)}</strong> (raises eligible loan cap to ${fmtR(reqL)} so the fixed R30 origination fee dilutes below the ${fmtPct(targetPpr, 2)}/R pool cutoff).`,
          });
        }
      }
    }

    if (c.status === "waitlisted") {
      actions.push(
        `<strong>Already Profitable (Rank #${c.rank} of ${summary.profitableCount}):</strong> Generates <strong>${fmtR(c.prof, 2)}</strong> expected profit (${fmtPct(c.ppr, 2)}/R), just below the R1,000,000 pool cutoff (${fmtPct(targetPpr, 2)}/R).`
      );
      actions.push(
        `<strong>Risk Target at Current Loan Size (${fmtR(c.lmax)}):</strong> Reduce predicted default risk from <strong>${fmtPct(c.p)} → ≤ ${fmtPct(c.pPool)}</strong> (or expand total lending budget beyond R1,000,000).`
      );
    } else {
      if (c.lmax <= 200) {
        actions.push(
          `<strong>Loan Size Too Small for R30 Fee:</strong> Maximum eligible loan (${fmtR(c.lmax)} = 2 × ARPU) cannot cover the R30 origination fee even at 0% default risk (minimum profitable loan size > R200).`
        );
      } else {
        actions.push(
          `<strong>Break-Even Risk Gap:</strong> Predicted default risk (${fmtPct(c.p)}) exceeds the 12-month break-even ceiling (<strong>${fmtPct(c.pBe)}</strong>) by <strong>${((c.p - c.pBe) * 100).toFixed(1)} pp</strong>. To enter the Funded R1M tier, risk must drop to <strong>≤ ${fmtPct(c.pPool)}</strong>.`
        );
      }
    }

    checks.sort((a, b) => a.score - b.score);
    checks.slice(0, 4).forEach((item) => actions.push(item.text));

    // If still no single-factor fix reached funded, check combined clean profile
    if (!checks.some((k) => k.score === 1)) {
      const combined = predictClient({ ...c, late: 0, ten: Math.max(c.ten, 6), days: Math.min(c.days, 7), bal: Math.min(c.bal, Math.round(c.arpu * 0.2)), comp: 0 });
      actions.push(
        `<strong>Combined Rehabilitation Path:</strong> Clearing late payments (0), maintaining 6+ months tenure, recent payment (≤7d), and low balance reduces risk to <strong>${fmtPct(combined.p)}</strong> (${fmtR(combined.bestProf, 2)} profit — ${combined.verdict === "funded" ? "qualifies for Funded Tier" : "use simulator below to test higher ARPU"}).`
      );
    }

    return actions;
  }

  // --- Client Table Filtering & Rendering ---
  function getFilteredClients() {
    const q = state.search.trim();
    const list = clients.filter((c) => {
      if (state.status !== "all" && c.status !== state.status) return false;
      if (state.contract !== "all" && c.ct !== state.contract) return false;
      if (state.tenure === "new" && c.ten >= 6) return false;
      if (state.tenure === "established" && c.ten < 6) return false;
      if (state.riskBin && (c.p < state.riskBin[0] || c.p >= state.riskBin[1])) return false;
      if (q && !String(c.id).includes(q)) return false;
      return true;
    });

    list.sort((a, b) => {
      switch (state.sort) {
        case "id": return a.id - b.id;
        case "profit_desc": return b.prof - a.prof;
        case "p_asc": return a.p - b.p;
        case "p_desc": return b.p - a.p;
        case "loan_desc": return b.L - a.L || b.lmax - a.lmax;
        case "rank":
        default:
          return b.ppr - a.ppr;
      }
    });
    return list;
  }

  function statusLabel(s) {
    if (s === "funded") return "Funded";
    if (s === "waitlisted") return "Waitlisted (Pool Cap)";
    return "Declined";
  }

  function renderTable() {
    const filtered = getFilteredClients();
    const totalPages = Math.max(1, Math.ceil(filtered.length / state.pageSize));
    if (state.page > totalPages) state.page = totalPages;

    const start = (state.page - 1) * state.pageSize;
    const pageItems = filtered.slice(start, start + state.pageSize);

    document.getElementById("resultCount").textContent =
      `Showing ${filtered.length === 0 ? 0 : start + 1}–${start + pageItems.length} of ${filtered.length.toLocaleString()} matching clients`;

    const riskTag = document.getElementById("riskBandFilterTag");
    if (state.riskBin) {
      riskTag.textContent = `Risk filter: ${Math.round(state.riskBin[0] * 100)}–${Math.round(state.riskBin[1] * 100)}% ✕`;
      riskTag.classList.remove("hidden");
    } else {
      riskTag.classList.add("hidden");
    }

    const tbody = document.getElementById("clientTableBody");
    if (pageItems.length === 0) {
      tbody.innerHTML = `<tr><td colspan="11" style="text-align:center;padding:1.5rem;color:#64748b">No clients match the current filters.</td></tr>`;
    } else {
      tbody.innerHTML = pageItems.map((c) => `
        <tr data-id="${c.id}">
          <td><strong>#${c.id}</strong></td>
          <td><span class="status-badge status-${c.status}">${statusLabel(c.status)}</span></td>
          <td class="num">${fmtR(c.arpu)}</td>
          <td class="num">${c.ten}m</td>
          <td>${c.ct === "prepaid" ? "Prepaid" : "Postpaid"}</td>
          <td class="num">${c.late}</td>
          <td class="num">${fmtPct(c.p)}</td>
          <td class="num">${c.L > 0 ? `${fmtR(c.L)} (${c.n}m)` : `— (max ${fmtR(c.lmax)})`}</td>
          <td class="num ${c.prof > 0 ? "text-pos" : "text-neg"}">${fmtR(c.prof, 2)}</td>
          <td class="num">${(c.ppr * 100).toFixed(2)}%</td>
          <td><button type="button" class="btn-primary-sm">Inspect</button></td>
        </tr>
      `).join("");
    }

    document.getElementById("pageInfo").textContent = `Page ${state.page} of ${totalPages}`;
    document.getElementById("prevPageBtn").disabled = state.page <= 1;
    document.getElementById("nextPageBtn").disabled = state.page >= totalPages;

    tbody.querySelectorAll("tr[data-id]").forEach((tr) => {
      tr.addEventListener("click", () => {
        const cid = Number(tr.getAttribute("data-id"));
        const client = clients.find((x) => x.id === cid);
        if (client) openClientModal(client);
      });
    });
  }

  // --- Client Detail Dialog ---
  const dialog = document.getElementById("clientDialog");
  document.getElementById("closeDialogBtn").addEventListener("click", () => dialog.close());
  dialog.addEventListener("click", (e) => {
    if (e.target === dialog) dialog.close();
  });

  function openClientModal(c) {
    document.getElementById("dialogTitle").textContent = `Customer #${c.id}`;
    document.getElementById("dialogSubtitle").textContent =
      `${c.ct === "prepaid" ? "Prepaid" : "Postpaid"} · ${c.ten} months tenure · Eligible Max Loan ${fmtR(c.lmax)}`;

    const badge = document.getElementById("dialogStatusBadge");
    badge.className = `status-badge status-${c.status}`;
    badge.textContent = statusLabel(c.status);

    // Feature risk attribution relative to training mean
    const featLabels = {
      late_capped: "Late payments (capped)",
      balance_ratio: "Balance / ARPU ratio",
      is_new: "New customer (< 6m)",
      days_since_last_payment: "Days since payment",
      complaints_count: "Service complaints",
      is_prepaid: "Prepaid contract",
      monthly_arpu: "Monthly ARPU",
      tenure_months: "Tenure (months)",
      outstanding_balance: "Outstanding balance",
    };

    const rawVec = {
      monthly_arpu: c.arpu,
      tenure_months: c.ten,
      late_capped: Math.min(c.late, 4),
      days_since_last_payment: c.days,
      outstanding_balance: c.bal,
      complaints_count: c.comp,
      is_prepaid: c.ct === "prepaid" ? 1 : 0,
      is_new: c.ten < 6 ? 1 : 0,
      balance_ratio: c.bal / Math.max(c.arpu, 1),
    };

    const contribs = model.features.map((f) => ({
      name: featLabels[f] || f,
      delta: model.weights[f] * (rawVec[f] - model.trainMeans[f]),
    })).sort((a, b) => Math.abs(b.delta) - Math.abs(a.delta));

    const maxAbs = Math.max(0.5, ...contribs.map((x) => Math.abs(x.delta)));
    const roadmap = buildQualificationRoadmap(c);

    // 6m vs 12m exact economics at L_max
    const int6 = c.lmax * params.apr * 0.5;
    const int12 = c.lmax * params.apr * 1.0;
    const loss = c.p * c.lmax * (1 - params.rr);
    const cof6 = c.lmax * params.cof * 0.5;
    const cof12 = c.lmax * params.cof * 1.0;

    const calloutClass = `callout-${c.status}`;
    const calloutHeadline =
      c.status === "funded"
        ? `Funded Loan Provision: <strong>${fmtR(c.L)}</strong> over <strong>${c.n} months</strong> (Rank #${c.rank} of ${summary.fundedCount} funded · Expected Profit <strong>${fmtR(c.prof, 2)}</strong>)`
        : c.status === "waitlisted"
        ? `Profitable Offer Waitlisted by R1,000,000 Budget Cap: Rank #${c.rank} of ${summary.profitableCount} (Expected Profit <strong>${fmtR(c.prof, 2)}</strong> at ${fmtPct(c.ppr, 2)}/R vs pool cutoff ${fmtPct(summary.cutoffProfitPerRand, 2)}/R)`
        : `Loan Declined (Negative Expected Profit: <strong>${fmtR(c.prof, 2)}</strong> at best term, default risk <strong>${fmtPct(c.p)}</strong> vs break-even <strong>${fmtPct(c.pBe)}</strong>)`;

    const body = document.getElementById("dialogBody");
    body.innerHTML = `
      <div class="callout ${calloutClass}">${calloutHeadline}</div>

      <div class="detail-grid">
        <section class="detail-card">
          <h3>Customer Credit History &amp; Profile</h3>
          <dl class="kv-list">
            <dt>Monthly ARPU</dt><dd>${fmtR(c.arpu)}</dd>
            <dt>Max Eligible Loan (2 × ARPU)</dt><dd>${fmtR(c.lmax)}</dd>
            <dt>Tenure with Telco</dt><dd>${c.ten} months ${c.ten < 6 ? "(New < 6m)" : "(Established)"}</dd>
            <dt>Contract Type</dt><dd>${c.ct === "prepaid" ? "Prepaid" : "Postpaid"}</dd>
            <dt>Late Payments (Last 12m)</dt><dd>${c.late} ${c.late > 4 ? `(capped at 4)` : ""}</dd>
            <dt>Days Since Last Payment</dt><dd>${c.days} days</dd>
            <dt>Outstanding Balance</dt><dd>${fmtR(c.bal)} (${(c.bal / c.arpu).toFixed(2)}× ARPU)</dd>
            <dt>Service Complaints</dt><dd>${c.comp}</dd>
          </dl>
        </section>

        <section class="detail-card">
          <h3>Logistic Risk Attribution (vs Portfolio Average)</h3>
          <div>
            ${contribs.slice(0, 7).map((item) => {
              const wPct = Math.min(100, (Math.abs(item.delta) / maxAbs) * 100);
              const cls = item.delta >= 0 ? "contrib-bar-pos" : "contrib-bar-neg";
              const sign = item.delta >= 0 ? "+" : "";
              return `
                <div class="contrib-row">
                  <span>${item.name}</span>
                  <div class="contrib-track"><div class="${cls}" style="width:${wPct.toFixed(1)}%"></div></div>
                  <strong style="text-align:right;color:${item.delta >= 0 ? "#b91c1c" : "#0f766e"}">${sign}${item.delta.toFixed(2)}</strong>
                </div>`;
            }).join("")}
          </div>
          <p class="panel-sub" style="margin-top:0.5rem">Positive values raise default log-odds; negative values lower risk.</p>
        </section>
      </div>

      <section class="detail-card">
        <h3>Loan Provision Economics at L_max = ${fmtR(c.lmax)} (p_i = ${fmtPct(c.p)})</h3>
        <table class="econ-table">
          <thead>
            <tr>
              <th>Component</th>
              <th>6-Month Term</th>
              <th>12-Month Term (Optimal)</th>
            </tr>
          </thead>
          <tbody>
            <tr><td>Expected Interest (20% APR)</td><td>${fmtR(int6, 2)}</td><td>${fmtR(int12, 2)}</td></tr>
            <tr><td>Expected Principal Loss (p_i × 70%)</td><td>-${fmtR(loss, 2)}</td><td>-${fmtR(loss, 2)}</td></tr>
            <tr><td>Cost of Funds (5% p.a.)</td><td>-${fmtR(cof6, 2)}</td><td>-${fmtR(cof12, 2)}</td></tr>
            <tr><td>Origination Cost</td><td>-${fmtR(params.orig, 2)}</td><td>-${fmtR(params.orig, 2)}</td></tr>
            <tr>
              <td><strong>Net Expected Profit</strong></td>
              <td class="${c.prof6 > 0 ? "text-pos" : "text-neg"}">${fmtR(c.prof6, 2)}</td>
              <td class="${c.prof12 > 0 ? "text-pos" : "text-neg"}">${fmtR(c.prof12, 2)}</td>
            </tr>
          </tbody>
        </table>
      </section>

      <section class="detail-card">
        <h3>${c.status === "funded" ? "Provision Action Checklist" : "What This Client Needs to Qualify"}</h3>
        <ul class="action-list">
          ${roadmap.map((item) => `<li>${item}</li>`).join("")}
        </ul>
      </section>

      <section class="detail-card">
        <h3>Interactive What-If Qualification Simulator (Live fitglm Scoring)</h3>
        <div class="sim-grid">
          <label class="control-item">
            <span>Late Payments (12m)</span>
            <input type="number" id="simLate" min="0" max="12" value="${c.late}" />
          </label>
          <label class="control-item">
            <span>Tenure (months)</span>
            <input type="number" id="simTen" min="1" max="240" value="${c.ten}" />
          </label>
          <label class="control-item">
            <span>Days Since Payment</span>
            <input type="number" id="simDays" min="0" max="180" value="${c.days}" />
          </label>
          <label class="control-item">
            <span>Outstanding Balance (R)</span>
            <input type="number" id="simBal" min="0" max="20000" step="25" value="${c.bal}" />
          </label>
          <label class="control-item">
            <span>Monthly ARPU (R)</span>
            <input type="number" id="simArpu" min="50" max="10000" step="25" value="${c.arpu}" />
          </label>
          <label class="control-item">
            <span>Complaints</span>
            <input type="number" id="simComp" min="0" max="10" value="${c.comp}" />
          </label>
          <label class="control-item">
            <span>Contract Type</span>
            <select id="simCt">
              <option value="postpaid" ${c.ct === "postpaid" ? "selected" : ""}>Postpaid</option>
              <option value="prepaid" ${c.ct === "prepaid" ? "selected" : ""}>Prepaid</option>
            </select>
          </label>
        </div>
        <div class="sim-result" id="simResultBox"></div>
      </section>
    `;

    function updateSim() {
      const simInput = {
        late: Math.max(0, Number(document.getElementById("simLate").value) || 0),
        ten: Math.max(1, Number(document.getElementById("simTen").value) || 1),
        days: Math.max(0, Number(document.getElementById("simDays").value) || 0),
        bal: Math.max(0, Number(document.getElementById("simBal").value) || 0),
        arpu: Math.max(1, Number(document.getElementById("simArpu").value) || 1),
        comp: Math.max(0, Number(document.getElementById("simComp").value) || 0),
        ct: document.getElementById("simCt").value,
      };
      const res = predictClient(simInput);
      const box = document.getElementById("simResultBox");
      const verdictText =
        res.verdict === "funded"
          ? `QUALIFIES FOR FUNDING (${fmtR(res.lmax)} @ ${res.bestTerm}m)`
          : res.verdict === "waitlisted"
          ? `PROFITABLE, BELOW R1M CUTOFF (${(res.ppr * 100).toFixed(2)}%/R < ${(summary.cutoffProfitPerRand * 100).toFixed(2)}%/R)`
          : `NOT PROFITABLE (${fmtR(res.bestProf, 2)})`;

      box.innerHTML = `
        <div><strong>Simulated Risk (p_i):</strong> ${fmtPct(res.p)} &nbsp;|&nbsp; <strong>L_max:</strong> ${fmtR(res.lmax)} &nbsp;|&nbsp; <strong>Expected Profit:</strong> <span class="${res.bestProf > 0 ? "text-pos" : "text-neg"}">${fmtR(res.bestProf, 2)}</span></div>
        <span class="status-badge status-${res.verdict}">${verdictText}</span>
      `;
    }

    ["simLate", "simTen", "simDays", "simBal", "simArpu", "simComp", "simCt"].forEach((id) => {
      document.getElementById(id).addEventListener("input", updateSim);
    });
    updateSim();

    dialog.showModal();
  }

  // --- Event Wiring ---
  document.getElementById("statusTabs").addEventListener("click", (e) => {
    const btn = e.target.closest(".filter-pill");
    if (!btn) return;
    document.querySelectorAll(".filter-pill").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.status = btn.getAttribute("data-status");
    state.page = 1;
    renderTable();
  });

  document.querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".seg-btn").forEach((b) => {
        b.classList.remove("active");
        b.setAttribute("aria-selected", "false");
      });
      btn.classList.add("active");
      btn.setAttribute("aria-selected", "true");
      state.wideMode = btn.getAttribute("data-wide-mode");
      renderWideChart();
    });
  });

  document.getElementById("searchInput").addEventListener("input", (e) => {
    state.search = e.target.value;
    state.page = 1;
    renderTable();
  });
  document.getElementById("contractFilter").addEventListener("change", (e) => {
    state.contract = e.target.value;
    state.page = 1;
    renderTable();
  });
  document.getElementById("tenureFilter").addEventListener("change", (e) => {
    state.tenure = e.target.value;
    state.page = 1;
    renderTable();
  });
  document.getElementById("sortSelect").addEventListener("change", (e) => {
    state.sort = e.target.value;
    state.page = 1;
    renderTable();
  });
  document.getElementById("riskBandFilterTag").addEventListener("click", () => {
    state.riskBin = null;
    state.page = 1;
    renderPiHistogram();
    renderTable();
  });
  document.getElementById("resetFiltersBtn").addEventListener("click", () => {
    state.status = "all";
    state.search = "";
    state.contract = "all";
    state.tenure = "all";
    state.sort = "rank";
    state.riskBin = null;
    state.page = 1;
    document.getElementById("searchInput").value = "";
    document.getElementById("contractFilter").value = "all";
    document.getElementById("tenureFilter").value = "all";
    document.getElementById("sortSelect").value = "rank";
    document.querySelectorAll(".filter-pill").forEach((b) => b.classList.toggle("active", b.getAttribute("data-status") === "all"));
    renderPiHistogram();
    renderTable();
  });

  document.getElementById("prevPageBtn").addEventListener("click", () => {
    if (state.page > 1) { state.page--; renderTable(); }
  });
  document.getElementById("nextPageBtn").addEventListener("click", () => {
    state.page++; renderTable();
  });

  document.getElementById("exportFilteredBtn").addEventListener("click", () => {
    const rows = getFilteredClients();
    const header = "customer_id,status,monthly_arpu,tenure_months,contract_type,num_late_payments_12m,days_since_last_payment,outstanding_balance,complaints_count,p_i,L_max,L_i,n_i,expected_profit,profit_per_rand\n";
    const body = rows.map((c) =>
      [c.id, c.status, c.arpu, c.ten, c.ct, c.late, c.days, c.bal, c.comp, c.p, c.lmax, c.L, c.n, c.prof, c.ppr].join(",")
    ).join("\n");
    const blob = new Blob([header + body], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `loan_portfolio_${state.status}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  });

  // Initial Render
  renderPiHistogram();
  renderLoanHistogram();
  renderWideChart();
  renderTable();
})();
