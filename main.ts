// Nonogram solver entry for make.fun "Build the best nonogram solver".
// Single file, plain JavaScript in a .ts file (no TypeScript-only syntax),
// Node built-ins only, no network, no clock, no randomness except a
// fixed-seed deterministic generator. All budgets are counted in work
// (line solves / search nodes / annealing iterations), never in wall
// time, so two runs produce byte-identical outputs.
//
// Method, per puzzle:
//   1. DP line solving to a fixed point (every placement of every line
//      weighed, forced cells kept). This alone solves the easy puzzles.
//   2. Full probing (try every unknown cell both ways; a value that
//      contradicts is ruled out, cells both trials agree on are kept)
//      for small/medium puzzles, where probing nearly finishes the grid.
//   3. Depth-first search over the remaining unknown cells, branching
//      on a cell of the line with the fewest unknowns, with incremental
//      (dirty-line only) propagation, inside a fixed work budget.
//   4. For large puzzles, where propagation barely constrains anything,
//      a deterministic simulated-annealing fallback on the exact
//      minimum-flips distance to the clues, again inside a fixed
//      iteration budget, and the best grid found is written out.
// Every instance always gets a valid-format solution.txt.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------- deterministic PRNG (mulberry32) ----------
function makeRng(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ---------- puzzle parsing ----------
function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const parts = lines[0].split(' ');
  const width = Number(parts[0]);
  const height = Number(parts[1]);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  const rows = [];
  const cols = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x]));
  return { width, height, rows, cols };
}

function lineClue(cells) {
  const out = [];
  let run = 0;
  for (let i = 0; i < cells.length; i++) {
    if (cells[i] === FILLED) run++;
    else if (run > 0) { out.push(run); run = 0; }
  }
  if (run > 0) out.push(run);
  return out;
}

function verifyPuzzle(p, grid) {
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < p.height; y++) {
    if (!same(lineClue(grid.subarray(y * p.width, (y + 1) * p.width)), p.rows[y])) return false;
  }
  for (let x = 0; x < p.width; x++) {
    const col = new Int8Array(p.height);
    for (let y = 0; y < p.height; y++) col[y] = grid[y * p.width + x];
    if (!same(lineClue(col), p.cols[x])) return false;
  }
  return true;
}

// ---------- exact line solver (DP over block placements) ----------
// Solves one line exactly: writes into `out` the cells every placement
// consistent with `clue` and the known cells agrees on. Returns false
// when no placement fits (contradiction).
function solveLine(line, clue, out) {
  const L = line.length;
  const k = clue.length;
  const emptyBefore = new Int32Array(L + 1);
  const filledBefore = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a, b) => filledBefore[b] - filledBefore[a] === 0;
  const W1 = L + 1;
  const fwd = new Uint8Array((k + 1) * W1);
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let ok = fwd[j * W1 + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== FILLED && fwd[(j - 1) * W1 + s - 1] === 1;
      }
      fwd[j * W1 + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;
  const W2 = L + 2;
  const bwd = new Uint8Array((k + 1) * W2);
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[j * W2 + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      }
      bwd[j * W2 + i] = ok ? 1 : 0;
    }
  }
  const canEmpty = new Uint8Array(L);
  const fillMark = new Int32Array(L + 1);
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) { canEmpty[c] = 1; break; }
    }
  }
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++; fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

// Line solving to a fixed point on `grid` (changed in place).
// Returns { status: 'solved' | 'stuck' | 'contradiction', work } where
// work counts line solves. Only dirty lines are re-solved when dirty
// sets are given.
function lineSolve(p, grid, budget, dirtyRows, dirtyCols) {
  const W = p.width;
  const H = p.height;
  const rowDirty = dirtyRows || new Uint8Array(H).fill(1);
  const colDirty = dirtyCols || new Uint8Array(W).fill(1);
  const rowBuf = new Int8Array(W);
  const rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const colOut = new Int8Array(H);
  let work = 0;
  for (let more = true; more; ) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) { rowBuf[x] = grid[y * W + x]; if (rowBuf[x] === UNKNOWN) unknown++; }
      if (unknown === 0) continue;
      if (++work > budget) return { status: 'stuck', work };
      if (!solveLine(rowBuf, p.rows[y], rowOut)) return { status: 'contradiction', work };
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) { grid[y * W + x] = rowOut[x]; colDirty[x] = 1; more = true; }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) { colBuf[y] = grid[y * W + x]; if (colBuf[y] === UNKNOWN) unknown++; }
      if (unknown === 0) continue;
      if (++work > budget) return { status: 'stuck', work };
      if (!solveLine(colBuf, p.cols[x], colOut)) return { status: 'contradiction', work };
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) { grid[y * W + x] = colOut[y]; rowDirty[y] = 1; more = true; }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return { status: 'stuck', work };
  return { status: verifyPuzzle(p, grid) ? 'solved' : 'contradiction', work };
}

// ---------- probing ----------
// Line solving, then each unknown cell tried both ways; a value that
// contradicts is ruled out, cells both trials agree on are kept.
function probe(p, grid, budget) {
  let work = 0;
  let r = lineSolve(p, grid, budget);
  work += r.work;
  if (r.status !== 'stuck' || work > budget) return { status: r.status, work };
  const W = p.width;
  const H = p.height;
  const trial = (cell, value, rem) => {
    const g = grid.slice();
    g[cell] = value;
    const dr = new Uint8Array(H);
    const dc = new Uint8Array(W);
    dr[(cell / W) | 0] = 1;
    dc[cell % W] = 1;
    const t = lineSolve(p, g, rem, dr, dc);
    return { grid: g, status: t.status, work: t.work };
  };
  for (let moved = true; moved; ) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      const a = trial(cell, FILLED, budget - work);
      work += a.work;
      if (a.status === 'solved') { grid.set(a.grid); return { status: 'solved', work }; }
      const b = trial(cell, EMPTY, budget - work);
      work += b.work;
      if (work > budget) return { status: 'stuck', work };
      if (b.status === 'solved' && a.status === 'contradiction') { grid.set(b.grid); return { status: 'solved', work }; }
      if (a.status === 'contradiction' && b.status === 'contradiction') return { status: 'contradiction', work };
      let changed = false;
      if (a.status === 'contradiction') { grid.set(b.grid); changed = true; }
      else if (b.status === 'contradiction') { grid.set(a.grid); changed = true; }
      else {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) { grid[i] = a.grid[i]; changed = true; }
        }
        if (changed) {
          const rr = lineSolve(p, grid, budget - work);
          work += rr.work;
          if (rr.status !== 'stuck') return { status: rr.status, work };
        }
      }
      if (changed) moved = true;
    }
  }
  return { status: 'stuck', work };
}

// ---------- depth-first search ----------
// Branch cell: first unknown cell of the line with the fewest unknowns.
function branchCell(p, grid) {
  const W = p.width;
  const H = p.height;
  let best = -1;
  let bestCount = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
    }
    if (n > 0 && n < bestCount) { bestCount = n; best = first; }
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
    }
    if (n > 0 && n < bestCount) { bestCount = n; best = first; }
  }
  return best;
}

function dfs(p, startGrid, budget) {
  const W = p.width;
  const H = p.height;
  let work = 0;
  let out = false;
  const visit = (grid, dr, dc) => {
    if (out) return null;
    const g = grid.slice();
    const r = lineSolve(p, g, budget - work, dr, dc);
    work += r.work;
    if (work > budget) { out = true; return null; }
    if (r.status === 'contradiction') return null;
    if (r.status === 'solved') return g;
    const cell = branchCell(p, g);
    if (cell < 0) return null;
    for (const v of [FILLED, EMPTY]) {
      const g2 = g.slice();
      g2[cell] = v;
      const dr2 = new Uint8Array(H);
      const dc2 = new Uint8Array(W);
      dr2[(cell / W) | 0] = 1;
      dc2[cell % W] = 1;
      const res = visit(g2, dr2, dc2);
      if (res) return res;
      if (out) return null;
    }
    return null;
  };
  const sol = visit(startGrid, null, null);
  return { sol, work, complete: !out };
}

// ---------- simulated annealing fallback (exact min-flips energy) ----------
// Minimum flips for a binary line to satisfy its clue (DP, O(k*L)).
// f/pref are scratch arrays, sized for the largest line in the puzzle.
function minFlips(bits, clue, f, pref) {
  const L = bits.length;
  const k = clue.length;
  const Wd = L + 1;
  const INF = 30000;
  pref[0] = 0;
  for (let i = 0; i < L; i++) pref[i + 1] = pref[i] + bits[i];
  for (let i = 0; i <= L; i++) f[i] = pref[i];
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * Wd;
    const pbase = (j - 1) * Wd;
    f[base] = INF;
    for (let i = 1; i <= L; i++) {
      let best = f[base + i - 1] + (bits[i - 1] ? 1 : 0);
      const s = i - len;
      if (s >= 0) {
        const blockCost = len - (pref[i] - pref[s]);
        let cost;
        if (j === 1) cost = blockCost + f[pbase + s];
        else if (s === 0) cost = INF;
        else cost = blockCost + (bits[s - 1] ? 1 : 0) + f[pbase + s - 1];
        if (cost < best) best = cost;
      }
      f[base + i] = best;
    }
  }
  return f[k * Wd + L];
}

function anneal(p, seed, iters) {
  const W = p.width;
  const H = p.height;
  const rnd = makeRng(seed);
  const grid = new Uint8Array(W * H);
  for (let i = 0; i < grid.length; i++) grid[i] = rnd() < 0.5 ? 1 : 0;
  const maxK = Math.max.apply(null, p.rows.concat(p.cols).map((c) => c.length));
  const maxL = Math.max(W, H);
  const f = new Int16Array((maxK + 1) * (maxL + 1));
  const pref = new Int16Array(maxL + 1);
  const rowBits = new Uint8Array(W);
  const colBits = new Uint8Array(H);
  const rowE = new Int16Array(H);
  const colE = new Int16Array(W);
  let total = 0;
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) rowBits[x] = grid[y * W + x];
    rowE[y] = minFlips(rowBits, p.rows[y], f, pref);
    total += rowE[y];
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) colBits[y] = grid[y * W + x];
    colE[x] = minFlips(colBits, p.cols[x], f, pref);
    total += colE[x];
  }
  let best = total;
  let bestGrid = grid.slice();
  for (let it = 0; it < iters; it++) {
    const T = 1.0 * Math.pow(0.02, it / iters);
    let x;
    let y;
    if (rnd() < 0.5) {
      let t = 0;
      do { y = Math.floor(rnd() * H); } while (rowE[y] === 0 && ++t < 20);
      if (rowE[y] === 0) y = Math.floor(rnd() * H);
      x = Math.floor(rnd() * W);
    } else {
      let t = 0;
      do { x = Math.floor(rnd() * W); } while (colE[x] === 0 && ++t < 20);
      if (colE[x] === 0) x = Math.floor(rnd() * W);
      y = Math.floor(rnd() * H);
    }
    for (let i = 0; i < W; i++) rowBits[i] = grid[y * W + i];
    rowBits[x] ^= 1;
    const nr = minFlips(rowBits, p.rows[y], f, pref);
    for (let i = 0; i < H; i++) colBits[i] = grid[i * W + x];
    colBits[y] ^= 1;
    const nc = minFlips(colBits, p.cols[x], f, pref);
    const delta = (nr - rowE[y]) + (nc - colE[x]);
    if (delta <= 0 || rnd() < Math.exp(-delta / Math.max(T, 0.01))) {
      grid[y * W + x] ^= 1;
      total += delta;
      rowE[y] = nr;
      colE[x] = nc;
      if (total < best) { best = total; bestGrid = grid.slice(); }
      if (total === 0) break;
    }
  }
  return { grid: bestGrid, energy: best };
}

// ---------- per-puzzle driver ----------
function gridToText(p, grid) {
  const lines = [];
  for (let y = 0; y < p.height; y++) {
    let s = '';
    for (let x = 0; x < p.width; x++) s += grid[y * p.width + x] === FILLED ? '#' : '.';
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

function solvePuzzle(p, index) {
  const size = p.width * p.height;
  const grid = new Int8Array(size);
  // 1. line solving
  let r = lineSolve(p, grid, 100000);
  if (r.status === 'solved') return { grid, solved: true, method: 'line' };
  // 2. probing (small/medium only; on large grids it deduces almost
  //    nothing and costs seconds)
  if (size <= 2500) {
    const pr = probe(p, grid, 100000);
    if (pr.status === 'solved') return { grid, solved: true, method: 'probe' };
    if (pr.status === 'contradiction') return { grid, solved: false, method: 'probe-contradiction' };
  }
  // 3. depth-first search inside a fixed work budget
  const dfsBudget = size <= 2500 ? 120000 : 8000;
  const d = dfs(p, grid, dfsBudget);
  if (d.sol) return { grid: d.sol, solved: true, method: 'dfs' };
  // 4. large puzzles: deterministic annealing fallback. The grid it
  //    returns is complete and in the right format, even when it does
  //    not satisfy every clue (0 points for that instance, but the
  //    instance stays answered).
  if (size > 2500) {
    const a = anneal(p, 1234567 + index * 7919, 30000);
    if (a.energy === 0) return { grid: Int8Array.from(a.grid, (v) => (v ? FILLED : EMPTY)), solved: true, method: 'anneal' };
    return { grid: Int8Array.from(a.grid, (v) => (v ? FILLED : EMPTY)), solved: false, method: 'anneal-best' };
  }
  // Small/medium unsolved: write the partial grid, unknowns as empty.
  return { grid, solved: false, method: 'partial' };
}

// ---------- main ----------
const I = process.env.MAKEFUN_INPUT_DIR || '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR || '/output';
const ids = readdirSync(I).sort();
for (const id of ids) {
  const p = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const res = solvePuzzle(p, Number(id.slice(1)) || 0);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridToText(p, res.grid));
}
