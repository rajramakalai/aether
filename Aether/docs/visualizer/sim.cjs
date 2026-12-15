/*
 * JavaScript port of mind/chemistry.py and mind/iris.py, used by the visualizer.
 * It must stay numerically identical to the Python: scripts/build_visualizer.py runs both on the same
 * scenarios and fails if they differ. If you change the Python dynamics, change this file too.
 * All numbers come from data.config (exported from mind/config.py), never hard-coded here.
 */
(function (root) {
  'use strict';

  function makeChemistry(cfg, baseline, t0) {
    return { cfg: cfg, base: baseline, c: Object.assign({}, baseline), t: t0 || 0, inj: [] };
  }

  function activation(s, ch) {
    return ch === 'equanimity' ? s.c[ch] : Math.max(0, s.c[ch] - s.base[ch]);
  }

  function clamp(s) {
    for (const k in s.c) s.c[k] = Math.max(0, Math.min(1, s.c[k]));
  }

  function substep(s, h) {
    const cfg = s.cfg, c = s.c;
    for (const name in cfg.tau_s) {
      const base = s.base[name];
      c[name] = base + (c[name] - base) * Math.exp(-h / cfg.tau_s[name]);
    }
    const levels = {};
    for (const name in c) levels[name] = activation(s, name);
    // As a suppressor a channel counts only what is raised above its resting level (mirrors chemistry.py).
    const raised = {};
    for (const name in c) raised[name] = Math.max(0, c[name] - s.base[name]);
    for (const r of cfg.inhibitions) {
      const drop = r.strength * cfg.inhibition_rate * raised[r.suppressor] * levels[r.suppressed] * h;
      const floor = r.suppressed === 'equanimity' ? 0 : s.base[r.suppressed];
      c[r.suppressed] = Math.max(floor, c[r.suppressed] - drop);
    }
    c.fatigue += cfg.fatigue_accrual_rate * (levels.alarm + levels.anger + levels.curious) * h;
  }

  function step(s, now) {
    const dt = Math.max(0, now - s.t);
    s.t = now;
    if (dt > 0) {
      const steps = Math.min(60, Math.max(1, Math.ceil(dt / 1.0)));
      const h = dt / steps;
      for (let i = 0; i < steps; i++) substep(s, h);
    }
    clamp(s);
  }

  function budgetScale(s, total, now) {
    s.inj = s.inj.filter(function (e) { return now - e[0] < 1.0; });
    if (total <= 0) return 1.0;
    const used = s.inj.reduce(function (a, e) { return a + e[1]; }, 0);
    const left = Math.max(0, s.cfg.injection_budget_per_s - used);
    const scale = Math.min(1.0, left / total);
    s.inj.push([now, total * scale]);
    return scale;
  }

  function addCharge(s, charge, strength, now) {
    step(s, now);
    let total = 0;
    for (const k in charge) total += Math.max(0, charge[k]);
    total *= strength;
    const scale = budgetScale(s, total, now);
    for (const k in charge) {
      if (k in s.c) s.c[k] = Math.max(0, Math.min(1, s.c[k] + charge[k] * strength * scale));
    }
  }

  function applyCue(s, cue, now) {
    step(s, now);
    const moves = s.cfg.transformations.filter(function (r) { return r.cue === cue; })
      .map(function (r) { return [r.source, r.target, r.fraction * activation(s, r.source)]; });
    const drained = {};
    for (const m of moves) {
      drained[m[0]] = (drained[m[0]] || 0) + m[2];
      s.c[m[1]] = Math.min(1, s.c[m[1]] + m[2]);
    }
    for (const src in drained) {
      const floor = src === 'equanimity' ? 0 : s.base[src];
      s.c[src] = Math.max(floor, s.c[src] - drained[src]);
    }
    return moves.map(function (m) { return m[0] + '->' + m[1]; });
  }

  /* Runs a scenario: events [{t, op, ...}] applied in time order, sampled every `dt` seconds up to `horizon`. */
  function runScenario(data, sc) {
    const s = makeChemistry(data.config.chemistry, data.baseline, 0);
    const ev = sc.events.slice().sort(function (a, b) { return a.t - b.t; });
    const times = [], series = {};
    for (const k in s.c) series[k] = [];
    let i = 0;
    for (let t = 0; t <= sc.horizon + 1e-9; t += sc.dt) {
      while (i < ev.length && ev[i].t <= t + 1e-9) {
        const e = ev[i++];
        if (e.op === 'charge') addCharge(s, e.charge, e.strength === undefined ? 1.0 : e.strength, e.t);
        else if (e.op === 'cue') applyCue(s, e.cue, e.t);
      }
      step(s, t);
      times.push(t);
      for (const k in s.c) series[k].push(s.c[k]);
    }
    return { t: times, series: series };
  }

  /* ---- iris ---- */
  function makeIris(cfg, baseline, t0) {
    return { cfg: cfg, base: baseline, L: 0, t: t0 || 0, res: [] };
  }

  function smoothstep(x, lo, hi) {
    const t = Math.max(0, Math.min(1, (x - lo) / (hi - lo)));
    return t * t * (3 - 2 * t);
  }

  function emotionLoad(iris, chem) {
    let dev = 0;
    for (const k in chem) if (k !== 'equanimity') dev += Math.abs(chem[k] - iris.base[k]);
    dev += Math.max(0, iris.base.equanimity - chem.equanimity);
    return Math.min(1, dev / 2);
  }

  function irisUpdate(iris, chem, activations, now) {
    const cfg = iris.cfg;
    const dt = Math.max(0, now - iris.t);
    iris.t = now;
    iris.res = iris.res.filter(function (t) { return now - t <= cfg.resurface_window_s; });
    const sumAct = activations.reduce(function (a, b) { return a + b; }, 0);
    const raw = cfg.w_emotion * emotionLoad(iris, chem)
      + cfg.w_memory * Math.min(1, sumAct / cfg.memory_capacity)
      + cfg.w_resurface * Math.min(1, iris.res.length / cfg.resurface_norm);
    const rate = raw > iris.L ? cfg.attack_per_s : cfg.release_per_s;
    if (dt > 0) iris.L += (raw - iris.L) * (1 - Math.exp(-rate * dt));
    const closed = smoothstep(iris.L, cfg.ramp_lo, cfg.ramp_hi);
    return {
      overload: Math.round(iris.L * 1e4) / 1e4,   // Python reports it rounded to 4 decimals
      tau: cfg.tau_open + (cfg.tau_locked - cfg.tau_open) * closed,
      gain_scale: 1 - closed,
      top_k: Math.max(1, Math.round(3 - 2 * closed)),
      locked: closed > 0.5
    };
  }

  function runIrisScenario(data, sc) {
    const iris = makeIris(data.config.iris, data.baseline, 0);
    const out = { t: [], overload: [], tau: [], gain_scale: [], top_k: [], locked: [] };
    for (let t = 0; t <= sc.horizon + 1e-9; t += 1) {
      const phase = sc.phases.find(function (p) { return t >= p.from && t < p.to; }) || sc.phases[sc.phases.length - 1];
      for (let k = 0; k < phase.resurfaces_per_s; k++) iris.res.push(t);
      const r = irisUpdate(iris, phase.chem, phase.activations, t);
      out.t.push(t);
      out.overload.push(r.overload); out.tau.push(r.tau); out.gain_scale.push(r.gain_scale);
      out.top_k.push(r.top_k); out.locked.push(r.locked);
    }
    return out;
  }

  root.AetherSim = {
    makeChemistry: makeChemistry, step: step, addCharge: addCharge, applyCue: applyCue, activation: activation,
    runScenario: runScenario, makeIris: makeIris, irisUpdate: irisUpdate, runIrisScenario: runIrisScenario
  };
  if (typeof module !== 'undefined' && module.exports) module.exports = root.AetherSim;
})(typeof globalThis !== 'undefined' ? globalThis : this);
