/* Experiments section: rebuilds the paper's figures natively from figdata/*.json (values and image tiles extracted from the
 * paper's figures) using the chart kit in charts.js. */
(function () {
  'use strict';
  const { lineChart, segmented, COL, fmtNum, h } = window.Charts;
  const get = name => fetch('figdata/' + name + '.json').then(r => r.json());

  function panel(parent, title, sub) {
    const p = h('div', 'panel', parent);
    h('div', 'panel-t', p, title);
    if (sub) h('div', 'panel-s', p, sub);
    return p;
  }
  function tile(parent, src, { badge, badge2, pixel, alt } = {}) {
    const f = h('figure', 'tile', parent);
    const img = h('img', pixel ? 'px' : '', f);
    img.src = src; img.alt = alt || ''; img.loading = 'lazy'; img.decoding = 'async';
    if (badge) h('span', 'badge', f, badge);
    if (badge2) h('span', 'badge b', f, badge2);
    return f;
  }
  function slider(parent, label, values, idx, fmt, onChange) {
    const w = h('label', 'slider', parent);
    h('span', '', w, label);
    const inp = h('input', '', w);
    inp.type = 'range'; inp.min = 0; inp.max = values.length - 1; inp.step = 1; inp.value = idx;
    const out = h('output', '', w, fmt(values[idx]));
    inp.addEventListener('input', () => { out.textContent = fmt(values[+inp.value]); onChange(+inp.value); });
    return { set(i) { inp.value = i; out.textContent = fmt(values[i]); } };
  }
  const cbar = (parent, stops, lo, hi, label) => {
    const b = h('div', 'cbar', parent);
    b.style.background = 'linear-gradient(90deg,' + stops.slice().reverse().join(',') + ')';
    const l = h('div', 'cbar-l', parent);
    h('span', '', l, String(lo)); h('span', '', l, label || ''); h('span', '', l, String(hi));
  };

  /* ---------------- NTK ---------------- */
  function ntk(root, d) {
    const T = 'figures/ntk/';
    const ctl = h('div', '', root);
    const row = h('div', 'panel-row ntk-row', root);
    const left = panel(row, 'Classifier output', 'Two-moons data and the network’s logit at the selected training step.');
    const lt = h('div', '', left);
    const cb = h('div', '', left);
    const right = panel(row, 'Top 4 eigenfunctions of the NTK', 'Same operator, two solvers. λ is the eigenvalue; signs are arbitrary, so colours can flip.');
    const grid = h('div', 'tiles', right);
    grid.style.gridTemplateColumns = '64px repeat(4, minmax(0, 1fr))';
    const ecb = h('div', '', right);
    function show(step) {
      lt.innerHTML = ''; cb.innerHTML = ''; grid.innerHTML = ''; ecb.innerHTML = '';
      tile(lt, T + 'logits_' + step + '.webp', { alt: 'classifier logits at step ' + step });
      const [lo, hi] = d.colorbar.logits[step];
      cbar(cb, d.cmap_high_to_low, lo, hi, 'logit');
      h('div', '', grid);
      for (let k = 1; k <= 4; k++) h('div', 'cl', grid, String(k));
      [['grid', 'Grid solver', ''], ['ours', 'Ours', 'ours']].forEach(([m, name, cls]) => {
        h('div', 'rl ' + cls, grid, name);
        for (let k = 1; k <= 4; k++) tile(grid, T + m + '_' + step + '_' + k + '.webp', { badge2: 'λ = ' + d.lambda[m][step][k - 1], alt: name + ' eigenfunction ' + k });
      });
      const [elo, ehi] = d.colorbar.eig.ours[step];
      cbar(ecb, d.cmap_high_to_low, '−', '+', 'eigenfunction value');
    }
    segmented(ctl, 'Training step', d.steps.map(s => ({ value: s, label: String(s) })), 5000, show);
    show(5000);
  }

  /* ---------------- Koopman ---------------- */
  function koopman(root, d) {
    const T = 'figures/koopman/';
    const row = h('div', 'panel-row wide', root);
    const left = panel(row, 'Rollout of a Taylor–Green vortex', 'Top: one learned step applied repeatedly. Bottom: the exact flow (RK4 with a time step of 0.0005 s). ‖f‖ is the L² energy.');
    const grid = h('div', 'tiles koop', left);
    grid.style.gridTemplateColumns = '40px repeat(5, minmax(0, 1fr))';
    h('div', '', grid);
    const cells = {};
    d.snap_t.forEach(t => { cells['h' + t] = h('div', 'cl', grid, 't = ' + t + ' s'); });
    [['ours', 'Ours', 'ours'], ['truth', 'Ground truth', '']].forEach(([m, name, cls]) => {
      h('div', 'rl ' + cls, grid, name);
      d.snap_t.forEach(t => { cells[m + t] = tile(grid, T + m + '_t' + t + '.webp', { badge2: m === 'ours' ? '‖f‖ ' + d.snap_norms[m][t] : undefined, alt: name + ' at t = ' + t + ' s' }); });
    });
    const right = panel(row, 'L² energy over time', 'The true flow is volume-preserving, so the energy should stay at 1.');
    const E = d.energy;
    const ser = [
      { id: 'ours', name: 'Ours (learned)', color: COL.ours, marker: 'circle', width: 2.6 },
      { id: 'rk1', name: 'RK1', color: COL.rk1, marker: 'square', dash: '5 4' },
      { id: 'rk2', name: 'RK2', color: COL.rk2, marker: 'triangle', dash: '5 4' },
      { id: 'rk4', name: 'RK4', color: COL.rk4, marker: 'diamond', dash: '5 4' },
    ].map(s => Object.assign(s, { pts: E.t.map((t, i) => [t, E[s.id][i]]) }));
    let ti = 2;
    const chart = lineChart(h('div', '', right), {
      x: { type: 'lin', domain: [0, 4], label: 'time (s)', ticks: [0, 1, 2, 3, 4], name: 't =' },
      y: { type: 'lin', domain: [0.55, 1.35], label: 'L² energy', ticks: [0.6, 0.8, 1.0, 1.2] },
      series: ser, refY: 1, height: 330, xFmt: v => v.toFixed(1) + ' s', yFmt: v => v.toFixed(3),
      onHover: x => { if (x !== null && Number.isInteger(x)) { ti = x; sl.set(ti); draw(); } },
      sticky: () => ti,
    });
    function draw() {
      Object.entries(cells).forEach(([k, e]) => e.classList.toggle('sel', +k.replace(/\D+/, '') === ti));
      chart.setCursor(ti);
    }
    const ctl = h('div', '', left);
    left.insertBefore(ctl, grid);
    const sl = slider(ctl, 'Time', d.snap_t, ti, v => 't = ' + v + ' s', i => { ti = i; draw(); });
    draw();
  }

  /* ---------------- 2-D PCA: MNIST INRs and CelebA ---------------- */
  function fpca2d(root, d) {
    const T = 'figures/fpca2d/';
    const NAMES = { mnist: 'MNIST INRs', celeba: 'CelebA' };
    let ds = 'mnist';
    const ctl = h('div', '', root);
    // bases
    const pb = panel(root, 'The first 12 basis functions', 'Top: the Fourier basis we start from. Bottom: the learned basis after training.');
    pb.classList.add('panel-wide');
    const bgrid = h('div', 'tiles', pb);
    bgrid.style.gridTemplateColumns = '64px repeat(12, minmax(0, 1fr))';
    function bases() {
      bgrid.innerHTML = '';
      h('div', '', bgrid);
      for (let k = 1; k <= 12; k++) h('div', 'cl', bgrid, String(k));
      [['fourier', 'Fourier', ''], ['learned', 'Learned', 'ours']].forEach(([m, name, cls]) => {
        h('div', 'rl ' + cls, bgrid, name);
        for (let k = 1; k <= 12; k++) tile(bgrid, T + ds + '_' + m + '_' + k + '.webp', { alt: NAMES[ds] + ' ' + name + ' basis function ' + k });
      });
    }
    // reconstructions (per dataset) + captured energy
    const row = h('div', 'panel-row', root);
    const RC = {
      mnist: { data: d.recon, dir: T, title: 'Reconstructions (MNIST INRs)', what: 'digit', start: 1 },
      celeba: { data: d.recon_celeba, dir: T + 'celeba/', title: 'Reconstructions (CelebA)', what: 'face', start: 2 },
    };
    const pr = panel(row, '', 'Keep the first N basis functions. Numbers are PSNR in dB (higher is better).');
    const prTitle = pr.querySelector('.panel-t');
    const sw = h('div', '', pr);
    const rgrid = h('div', 'tiles', pr);
    rgrid.style.gridTemplateColumns = '64px repeat(4, minmax(0, 1fr))';
    let RN = [], ni = 0, sl = null;
    function reconSetup() {
      const rc = RC[ds];
      prTitle.textContent = rc.title;
      RN = rc.data.N; ni = Math.min(rc.start, RN.length - 1);
      sw.innerHTML = '';
      sl = slider(sw, 'Basis functions', RN, ni, v => 'N = ' + v, i => { ni = i; recon(); });
      recon();
    }
    function recon() {
      const rc = RC[ds], R = rc.data, N = RN[ni];
      rgrid.innerHTML = '';
      [['fourier', 'Fourier', ''], ['ours', 'Ours', 'ours']].forEach(([m, name, cls]) => {
        h('div', 'rl ' + cls, rgrid, name);
        for (let j = 1; j <= 4; j++) {
          const p = R.psnr[m][N][j - 1], other = R.psnr[m === 'ours' ? 'fourier' : 'ours'][N][j - 1];
          tile(rgrid, rc.dir + 'recon_' + m + '_' + N + '_' + j + '.webp', { badge: p.toFixed(1) + ' dB' + (p > other ? ' ▲' : ''), alt: name + ' reconstruction with ' + N + ' functions' });
        }
      });
      h('div', 'rl', rgrid, 'Original');
      for (let j = 1; j <= 4; j++) tile(rgrid, rc.dir + 'original_' + j + '.webp', { alt: 'original ' + rc.what });
      if (chart) chart.setCursor(RN[ni] <= chartMax ? RN[ni] : null);
    }
    const pe = panel(row, 'Cumulative captured energy', 'Fraction of the data’s energy explained by the first N functions; mean ± one std over the dataset.');
    const cwrap = h('div', '', pe);
    let chart = null, chartMax = 0;
    function energy() {
      cwrap.innerHTML = '';
      const E = d.energy[ds];
      const N = E.N.map(n => Math.round(n));
      const mk = (m, name, color) => ({ id: m, name, color, width: 2.4,
        pts: N.map((n, i) => [n, E[m].mean[i]]), band: N.map((n, i) => [n, E[m].lo[i], E[m].hi[i]]) });
      const snap = [...new Set(N)].filter(n => n >= 1);
      chartMax = Math.max(...N);
      chart = lineChart(cwrap, {
        x: { type: 'log', domain: [1, Math.max(...N)], label: 'number of basis functions N', name: 'N =' },
        y: { type: 'lin', domain: [0, 1], label: 'captured energy', ticks: [0, 0.25, 0.5, 0.75, 1], fmt: v => (v * 100) + '%' },
        series: [mk('ours', 'Learned (ours)', COL.ours), mk('fourier', 'Fourier', COL.fourier)],
        snapX: snap, height: 320, xFmt: v => String(v), yFmt: v => (v * 100).toFixed(1) + '%',
        onHover: x => { if (x !== null && RN.includes(x)) { ni = RN.indexOf(x); sl.set(ni); recon(); } },
        sticky: () => (RN[ni] <= chartMax ? RN[ni] : null),
      });
      if (RN.length && RN[ni] <= chartMax) chart.setCursor(RN[ni]);
    }
    segmented(ctl, 'Dataset', [{ value: 'mnist', label: 'MNIST (SIREN INRs)' }, { value: 'celeba', label: 'CelebA' }], ds, v => { ds = v; bases(); energy(); reconSetup(); });
    bases(); energy(); reconSetup();
  }

  /* ---------------- 1-D functional PCA ---------------- */
  function fpca1d(root, d) {
    const row = h('div', 'panel-row', root);
    // reconstruction of one signal, chosen from a family of 10 (computed from the 1d_fpca checkpoint)
    const pr = panel(row, 'Reconstructing a signal', 'Pick a signal (dashed) and the number of basis functions K; least-squares reconstruction with the first K functions.');
    const pick = h('div', 'sig-pick', pr);
    const rctl = h('div', '', pr);
    const rwrap = h('div', '', pr);
    let cur = 0, K = '16', fam = null;
    function recon() {
      rwrap.innerHTML = '';
      const sg = fam.signals[cur], X = fam.x, P = a => X.map((x, i) => [x, a[i]]);
      lineChart(rwrap, {
        x: { type: 'lin', domain: [0, 1], label: 'x', ticks: [0, 0.25, 0.5, 0.75, 1], name: 'x =' },
        y: { type: 'lin', domain: [-2.2, 2.2], ticks: [-2, -1, 0, 1, 2], label: 'f(x)' },
        series: [
          { id: 'truth', name: 'True signal', color: COL.truth, pts: P(sg.truth), dash: '4 4', width: 1.6 },
          { id: 'ours', name: 'Learned (ours)', color: COL.ours, pts: P(sg.recon.ours[K]), width: 2.2 },
          { id: 'fourier', name: 'Fourier', color: COL.fourier, pts: P(sg.recon.fourier[K]), width: 2.2 },
          { id: 'pca', name: 'Grid PCA', color: COL.pca, pts: P(sg.recon.pca[K]), width: 1.8 },
        ],
        snapX: [], height: 300, xFmt: v => v.toFixed(3), yFmt: v => v.toFixed(2),
        note: 'Mean squared error: ours ' + fmtNum(sg.mse.ours[K]) + ', Fourier ' + fmtNum(sg.mse.fourier[K]) + ', grid PCA ' + fmtNum(sg.mse.pca[K]) + '.',
      });
      [...pick.children].forEach((b, i) => b.classList.toggle('on', i === cur));
    }
    get('fpca1d_signals').then(F => {
      fam = F;
      const NSs = 'http://www.w3.org/2000/svg';
      F.signals.forEach((sg, i) => {
        const b = h('button', 'sig-b', pick); b.type = 'button';
        b.setAttribute('aria-label', 'Signal ' + (i + 1) + ' (frequency ' + sg.k + ')');
        const sv = document.createElementNS(NSs, 'svg'); sv.setAttribute('viewBox', '0 0 100 50');
        const pl = document.createElementNS(NSs, 'polyline');
        pl.setAttribute('points', F.x.map((x, j) => (4 + 92 * x).toFixed(1) + ',' + (25 - 10 * sg.truth[j]).toFixed(1)).join(' '));
        pl.setAttribute('fill', 'none'); pl.setAttribute('stroke', 'currentColor'); pl.setAttribute('stroke-width', '2'); pl.setAttribute('stroke-linejoin', 'round');
        sv.appendChild(pl); b.appendChild(sv);
        b.addEventListener('click', () => { cur = i; recon(); });
      });
      segmented(rctl, 'Basis functions K', F.K.map(k => ({ value: String(k), label: String(k) })), K, v => { K = v; recon(); });
      recon();
    });
    // error curve
    const pe = panel(row, 'Reconstruction error vs. number of basis functions', 'Mean squared error over the distribution, log–log. Grid PCA stalls at its Nyquist limit.');
    const E = d.error;
    lineChart(h('div', '', pe), {
      x: { type: 'log', domain: [1, 128], label: 'number of basis functions N', ticks: [1, 10, 100], name: 'N =' },
      y: { type: 'log', domain: [1e-4, 1], label: 'reconstruction error' },
      series: [
        { id: 'ours', name: 'Learned (ours)', color: COL.ours, marker: 'square', pts: E.N.map((n, i) => [n, E.ours[i]]), width: 2.2 },
        { id: 'fourier', name: 'Fourier', color: COL.fourier, marker: 'circle', pts: E.N.map((n, i) => [n, E.fourier[i]]), width: 2.2 },
        { id: 'pca', name: 'Grid PCA', color: COL.pca, marker: 'triangle', pts: E.N.map((n, i) => [n, E.pca[i]]), width: 2.2 },
      ],
      height: 300, xFmt: v => String(v), yFmt: v => fmtNum(v),
    });
  }

  const BUILD = { ntk, koopman, fpca2d, fpca1d };
  function init() {
    document.querySelectorAll('[data-fig]').forEach(root => {
      const name = root.dataset.fig;
      if (!BUILD[name]) return;
      get(name).then(d => BUILD[name](root, d)).catch(e => { root.textContent = 'Could not load figure data (' + name + ').'; console.error(e); });
    });
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init); else init();
})();
