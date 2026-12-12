/*
 * Band-power feature extraction for OpenNeuro ds003478 (resting EEG, Cavanagh et al.)
 * ----------------------------------------------------------------------------------
 * Produces data/ds003478_eyes_closed_bandpower.csv.
 *
 * How to run: open https://s3.amazonaws.com/openneuro.org/ds003478/README in a browser,
 * open the developer console, paste this file and wait (about 10-20 minutes; ~66 MB per
 * participant is downloaded). The CSV is then in window.CSV  ->  copy(window.CSV).
 *
 * Method
 *  - first resting run (run-01) of every participant with a BDI score
 *  - label: 1 = BDI >= 13 (high), 0 = BDI <= 7 (low); BDI 8-12 excluded
 *  - the run has six 1-minute blocks in the order OCCOCO or COOCOC (O = eyes open,
 *    C = eyes closed); trigger codes 1-6 mark the blocks but not the condition, so the
 *    order is inferred from relative occipital alpha (O1, O2, Oz), which rises with eyes closed
 *  - eyes-closed blocks are cut into 14 non-overlapping epochs of 2048 samples (4.1 s @ 500 Hz)
 *  - per epoch and channel: Hann-windowed periodogram, log10 band power (µV²/Hz)
 *    delta 1-4, theta 4-8, alpha 8-13, beta 13-30, gamma 30-40 Hz
 *  - 19 channels of the 10-20 system (T3/T4/T5/T6 = T7/T8/P7/P8)
 *  - ptp_max = largest peak-to-peak amplitude over the 19 channels (for artefact rejection)
 *  - participants with fewer than six blocks, or whose eyes-open/closed order is ambiguous
 *    (alpha margin < 0.05), are excluded
 */
(async () => {
  const BASE = 'https://s3.amazonaws.com/openneuro.org/ds003478/';
  const FS = 500, N = 2048, EPOCHS_PER_BLOCK = 14, MIN_MARGIN = 0.05;
  const BANDS = [['delta', 1, 4], ['theta', 4, 8], ['alpha', 8, 13], ['beta', 13, 30], ['gamma', 30, 40]];
  const CHANS = ['Fp1','F3','C3','P3','O1','F7','T3','T5','Fz','Fp2','F4','C4','P4','O2','F8','T4','T6','Cz','Pz'];
  const NAME_IN_FILE = { Fp1: 'FP1', Fp2: 'FP2', Fz: 'FZ', Cz: 'CZ', Pz: 'PZ', T3: 'T7', T4: 'T8', T5: 'P7', T6: 'P8' };
  const PATTERNS = { OCCOCO: [0, 1, 1, 0, 1, 0], COOCOC: [1, 0, 0, 1, 0, 1] };

  function fft(re, im) {
    const n = re.length;
    for (let i = 1, j = 0; i < n; i++) {
      let bit = n >> 1; for (; j & bit; bit >>= 1) j ^= bit; j ^= bit;
      if (i < j) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]]; }
    }
    for (let len = 2; len <= n; len <<= 1) {
      const ang = -2 * Math.PI / len, wr = Math.cos(ang), wi = Math.sin(ang);
      for (let i = 0; i < n; i += len) {
        let cr = 1, ci = 0;
        for (let j = 0; j < len / 2; j++) {
          const a = i + j, b = a + len / 2;
          const vr = re[b] * cr - im[b] * ci, vi = re[b] * ci + im[b] * cr;
          re[b] = re[a] - vr; im[b] = im[a] - vi; re[a] += vr; im[a] += vi;
          const t = cr * wr - ci * wi; ci = cr * wi + ci * wr; cr = t;
        }
      }
    }
  }
  const hann = Float64Array.from({ length: N }, (_, i) => 0.5 - 0.5 * Math.cos(2 * Math.PI * i / (N - 1)));
  function bandPower(x) {
    const mean = x.reduce((a, b) => a + b, 0) / N;
    const re = new Float64Array(N), im = new Float64Array(N);
    for (let i = 0; i < N; i++) re[i] = (x[i] - mean) * hann[i];
    fft(re, im);
    return BANDS.map(([, lo, hi]) => {
      let p = 0;
      for (let k = Math.ceil(lo * N / FS); k < hi * N / FS; k++) p += re[k] * re[k] + im[k] * im[k];
      return p / N / FS;
    });
  }
  const text = async p => (await fetch(BASE + p)).text();
  const tsv = s => s.trim().split('\n').slice(1).map(l => l.split('\t'));

  const header = ['subject', 'bdi', 'label', 'block', 'epoch', 'ptp_max', ...CHANS.flatMap(c => BANDS.map(b => `${c}_${b[0]}`))];
  const rows = [header.join(',')], log = [];
  const participants = tsv(await text('participants.tsv')).filter(r => r[4] !== 'NaN');

  for (const [id, , , , bdiStr] of participants) {
    const bdi = +bdiStr, label = bdi >= 13 ? 1 : bdi <= 7 ? 0 : -1;
    if (label < 0) { log.push(`${id}: BDI ${bdi} excluded`); continue; }
    const p = `${id}/eeg/${id}_task-Rest_run-01_`;
    const chl = tsv(await text(p + 'channels.tsv')).map(r => r[0]);
    const blocks = {};
    for (const r of tsv(await text(p + 'events.tsv'))) if ('123456'.includes(r[6]) && r[6].length === 1) (blocks[r[6]] ||= []).push(+r[0]);
    const bl = Object.values(blocks).map(ts => Math.min(...ts)).sort((a, b) => a - b);
    if (bl.length !== 6) { log.push(`${id}: ${bl.length} blocks, excluded`); continue; }

    const f32 = new Float32Array(await (await fetch(BASE + p + 'eeg.fdt')).arrayBuffer());
    const nch = chl.length, pnts = f32.length / nch;          // EEGLAB .fdt: float32, sample-major
    const idx = CHANS.map(c => chl.indexOf(NAME_IN_FILE[c] || c.toUpperCase()));
    const occ = ['O1', 'O2', 'OZ'].map(c => chl.indexOf(c));
    const seg = (ch, start) => Float64Array.from({ length: N }, (_, i) => f32[(start + i) * nch + ch]);

    const relAlpha = bl.map(t0 => {
      let a = 0, tot = 0;
      for (let e = 0; e < EPOCHS_PER_BLOCK; e++) {
        const st = Math.round(t0 * FS) + e * N; if (st + N > pnts) break;
        for (const ch of occ) { const bp = bandPower(seg(ch, st)); a += bp[2]; tot += bp.reduce((x, y) => x + y, 0); }
      }
      return a / tot;
    });
    const score = Object.fromEntries(Object.entries(PATTERNS).map(([k, m]) =>
      [k, m.reduce((s, isC, i) => s + (isC ? relAlpha[i] : -relAlpha[i]), 0) / 3]));
    if (Math.abs(score.OCCOCO - score.COOCOC) < MIN_MARGIN) { log.push(`${id}: eyes-closed order ambiguous, excluded`); continue; }
    const mask = PATTERNS[score.OCCOCO > score.COOCOC ? 'OCCOCO' : 'COOCOC'];

    bl.forEach((t0, bi) => {
      if (!mask[bi]) return;
      for (let e = 0; e < EPOCHS_PER_BLOCK; e++) {
        const st = Math.round(t0 * FS) + e * N; if (st + N > pnts) break;
        let ptp = 0; const feats = [];
        for (const ch of idx) {
          const x = seg(ch, st);
          let mn = Infinity, mx = -Infinity; for (const v of x) { if (v < mn) mn = v; if (v > mx) mx = v; }
          ptp = Math.max(ptp, mx - mn);
          bandPower(x).forEach(v => feats.push(Math.log10(v + 1e-12).toFixed(3)));
        }
        rows.push([id, bdi, label, bi, e, ptp.toFixed(1), ...feats].join(','));
      }
    });
    log.push(`${id}: ok`);
    console.log(id, 'done');
  }
  window.CSV = rows.join('\n') + '\n';
  window.LOG = log;
  console.log('finished:', rows.length - 1, 'epochs');
})();
