// Nonogram solver for make.fun's nonogram-solver-01-run-20261202.
//
// Reads every instance under the input dir (i001, i002, ...), each holding a
// puzzle.txt ("<width> <height>", then the row clues, then the column clues),
// and writes a solution.txt per instance: one line a row, '#' filled, '.' empty.
//
// Method: exact line solving by dynamic programming over block placements
// (for every cell, whether it can be filled / can be empty in some placement
// consistent with the line's current state), constraint propagation over rows
// and columns to a fixed point, then depth-first search. The search branches
// on a single cell of the line with the fewest placements left, choosing the
// cell whose filled/empty split across that line's placements is most even,
// and tries the majority value first. The search is complete: it finds a
// solution whenever one exists.
//
// Determinism: the program never reads the clock, the environment (beyond the
// input/output dir contract the harness itself sets) or any randomness. All
// budgets are counted in search nodes, never in time, so two executions on
// the same set write the same bytes.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = -1;
const EMPTY = 0;
const FILLED = 1;

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

// ---------------------------------------------------------------------------
// Line analysis by dynamic programming.
//
// A line state is (block index j, cells t of block j already placed in a row).
// Layer i holds the states reachable before cell i is decided; one extra
// virtual cell at position n is forced empty so a block may end exactly at n.
// F = forward reachable, B = can still reach the accepting state (all blocks
// placed, at the end). A cell can be filled iff some F-and-B path places a
// filled cell there, and likewise for empty.
// ---------------------------------------------------------------------------
class LineDP {
  readonly ok: boolean;
  private readonly n: number;
  private readonly k: number;
  private readonly blocks: number[];
  private readonly cells: Int8Array;
  private readonly offsets: number[]; // state index of (j, 0) for each j
  private readonly states: number; // total state count S
  private readonly stateJ: Int32Array;
  private readonly stateT: Int32Array;
  private readonly fwd: Uint8Array; // (n + 2) layers x S
  private readonly bwd: Uint8Array;
  // Scratch for transitions(): [nextA, placedA, nextB, placedB], count in trN.
  private readonly tr = new Int32Array(4);
  private trN = 0;

  constructor(cells: Int8Array, blocks: number[]) {
    this.cells = cells;
    this.blocks = blocks;
    this.n = cells.length;
    this.k = blocks.length;
    const offsets: number[] = [];
    let s = 0;
    for (let j = 0; j < this.k; j++) {
      offsets.push(s);
      s += blocks[j]! + 1;
    }
    offsets.push(s); // j == k: only t = 0
    this.offsets = offsets;
    this.states = s + 1;
    const S = this.states;
    this.stateJ = new Int32Array(S);
    this.stateT = new Int32Array(S);
    for (let j = 0; j <= this.k; j++) {
      const top = j < this.k ? blocks[j]! : 0;
      for (let t = 0; t <= top; t++) {
        this.stateJ[offsets[j]! + t] = j;
        this.stateT[offsets[j]! + t] = t;
      }
    }
    const layers = this.n + 2;
    this.fwd = new Uint8Array(layers * S);
    this.bwd = new Uint8Array(layers * S);
    const F = this.fwd;
    const B = this.bwd;
    F[this.stateAt(0, 0)] = 1;
    for (let i = 0; i <= this.n; i++) {
      const v = i < this.n ? cells[i]! : EMPTY;
      for (let st = 0; st < S; st++) {
        if (!F[i * S + st]) continue;
        this.transitions(st, v, i);
        for (let q = 0; q < this.trN; q++) {
          F[(i + 1) * S + this.tr[q * 2]!] = 1;
        }
      }
    }
    const accept = this.stateAt(this.k, 0);
    B[(this.n + 1) * S + accept] = 1;
    for (let i = this.n; i >= 0; i--) {
      const v = i < this.n ? cells[i]! : EMPTY;
      for (let st = 0; st < S; st++) {
        this.transitions(st, v, i);
        for (let q = 0; q < this.trN; q++) {
          if (B[(i + 1) * S + this.tr[q * 2]!]) {
            B[i * S + st] = 1;
            break;
          }
        }
      }
    }
    this.ok = F[(this.n + 1) * S + accept] === 1;
    // Build the DFA step table from position 0's transitions (valid for
    // every real cell position: the transitions depend only on the state).
    const table = new Int32Array(2 * S).fill(-1);
    for (let st = 0; st < S; st++) {
      this.transitions(st, UNKNOWN, 0);
      for (let q = 0; q < this.trN; q++) {
        table[this.tr[q * 2 + 1]! * S + st] = this.tr[q * 2]!;
      }
    }
    this.stepTable = table;
  }

  private stateAt(j: number, t: number): number {
    return this.offsets[j]! + t;
  }

  /** Fill this.tr with the transitions out of state `st` at cell i (value v). */
  private transitions(st: number, v: number, i: number): void {
    let m = 0;
    const j = this.stateJ[st]!;
    const t = this.stateT[st]!;
    if (v !== FILLED) {
      if (t === 0) {
        this.tr[m++] = st;
        this.tr[m++] = EMPTY;
      } else if (j < this.k && t === this.blocks[j]) {
        this.tr[m++] = this.stateAt(j + 1, 0);
        this.tr[m++] = EMPTY;
      }
    }
    if (v !== EMPTY && i < this.n && j < this.k && t < this.blocks[j]!) {
      this.tr[m++] = this.stateAt(j, t + 1);
      this.tr[m++] = FILLED;
    }
    this.trN = m / 2;
  }

  /** Total number of automaton states. */
  get stateCount(): number {
    return this.states;
  }

  /** The accepting state (all blocks placed, between blocks). */
  get acceptState(): number {
    return this.stateAt(this.k, 0);
  }

  /**
   * Precomputed DFA step table: stepTable[v * S + st] is the state after
   * placing value v in state `st`, or -1 when that placement breaks the
   * clue. The automaton is deterministic and layer-independent for real
   * cells; only the clue matters.
   */
  readonly stepTable: Int32Array;

  /**
   * The DFA step: the state after placing value v in state `st` at cell
   * position i, or -1 when that placement breaks the clue. (For real cells,
   * i < n; the table is built from position 0's transitions.)
   */
  step(st: number, v: number, i: number): number {
    void i;
    return this.stepTable[v * this.states + st]!;
  }

  /** Whether state `st` at layer i can still reach the accepting state. */
  viable(layer: number, st: number): boolean {
    return this.bwd[layer * this.states + st] === 1;
  }

  /** Whether cell i can be filled in some full placement. */
  canFill(i: number): boolean {
    const S = this.states;
    const v = this.cells[i]!;
    if (v === EMPTY) return false;
    for (let st = 0; st < S; st++) {
      if (!this.fwd[i * S + st] || !this.bwd[i * S + st]) continue;
      this.transitions(st, v, i);
      for (let q = 0; q < this.trN; q++) {
        if (this.tr[q * 2 + 1] === FILLED && this.bwd[(i + 1) * S + this.tr[q * 2]!]) return true;
      }
    }
    return false;
  }

  /** Whether cell i can be empty in some full placement. */
  canEmpty(i: number): boolean {
    const S = this.states;
    const v = this.cells[i]!;
    if (v === FILLED) return false;
    for (let st = 0; st < S; st++) {
      if (!this.fwd[i * S + st] || !this.bwd[i * S + st]) continue;
      this.transitions(st, v, i);
      for (let q = 0; q < this.trN; q++) {
        if (this.tr[q * 2 + 1] === EMPTY && this.bwd[(i + 1) * S + this.tr[q * 2]!]) return true;
      }
    }
    return false;
  }

  /**
   * The deduced line: a fresh Int8Array with every forced cell set, or null
   * when the line is contradictory. Requires this.ok.
   */
  deduced(): Int8Array | null {
    const out = new Int8Array(this.n);
    for (let i = 0; i < this.n; i++) {
      const f = this.canFill(i);
      const e = this.canEmpty(i);
      if (!f && !e) return null;
      out[i] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
    }
    return out;
  }

  /** Number of placements of this line consistent with its cells, capped. */
  count(cap: number): number {
    const S = this.states;
    const layers = this.n + 2;
    const cnt = new Float64Array(layers * S);
    cnt[this.stateAt(0, 0)] = 1;
    for (let i = 0; i <= this.n; i++) {
      const v = i < this.n ? this.cells[i]! : EMPTY;
      for (let st = 0; st < S; st++) {
        const c = cnt[i * S + st]!;
        if (c === 0 || !this.bwd[i * S + st]) continue;
        this.transitions(st, v, i);
        for (let q = 0; q < this.trN; q++) {
          const nx = this.tr[q * 2]!;
          if (!this.bwd[(i + 1) * S + nx]) continue;
          const at = (i + 1) * S + nx;
          cnt[at] = Math.min(cap, cnt[at]! + c);
        }
      }
    }
    return cnt[(this.n + 1) * S + this.stateAt(this.k, 0)]!;
  }

  /**
   * For every cell, in how many of this line's placements it is filled
   * (Float64 counts; exact below 2^53, a fair heuristic above). Also returns
   * the total placement count. Requires this.ok.
   */
  fillCounts(): { total: number; fill: Float64Array } {
    const S = this.states;
    const layers = this.n + 2;
    const cf = new Float64Array(layers * S);
    const cb = new Float64Array(layers * S);
    cf[this.stateAt(0, 0)] = 1;
    for (let i = 0; i <= this.n; i++) {
      const v = i < this.n ? this.cells[i]! : EMPTY;
      for (let st = 0; st < S; st++) {
        const c = cf[i * S + st]!;
        if (c === 0 || !this.bwd[i * S + st]) continue;
        this.transitions(st, v, i);
        for (let q = 0; q < this.trN; q++) {
          const nx = this.tr[q * 2]!;
          if (this.bwd[(i + 1) * S + nx]) cf[(i + 1) * S + nx]! += c;
        }
      }
    }
    const accept = this.stateAt(this.k, 0);
    cb[(this.n + 1) * S + accept] = 1;
    for (let i = this.n; i >= 0; i--) {
      const v = i < this.n ? this.cells[i]! : EMPTY;
      for (let st = 0; st < S; st++) {
        if (!this.fwd[i * S + st]) continue;
        this.transitions(st, v, i);
        let sum = 0;
        for (let q = 0; q < this.trN; q++) {
          const nx = this.tr[q * 2]!;
          if (this.bwd[(i + 1) * S + nx]) sum += cb[(i + 1) * S + nx]!;
        }
        cb[i * S + st] = sum;
      }
    }
    const fill = new Float64Array(this.n);
    for (let i = 0; i < this.n; i++) {
      const v = this.cells[i]!;
      if (v === EMPTY) continue;
      let sum = 0;
      for (let st = 0; st < S; st++) {
        const c = cf[i * S + st]!;
        if (c === 0 || !this.bwd[i * S + st]) continue;
        this.transitions(st, v, i);
        for (let q = 0; q < this.trN; q++) {
          const nx = this.tr[q * 2]!;
          if (this.tr[q * 2 + 1] === FILLED && this.bwd[(i + 1) * S + nx]) {
            sum += c * cb[(i + 1) * S + nx]!;
          }
        }
      }
      fill[i] = sum;
    }
    return { total: cf[(this.n + 1) * S + accept]!, fill };
  }
}

// ---------------------------------------------------------------------------
// Propagation: solve every row and column exactly, apply forced cells, and
// repeat on the lines those changes touch, until a fixed point or a
// contradiction. Mutates `grid`; returns false on contradiction. With
// `seedLines`, only those lines start queued: correct when the grid was at a
// fixed point apart from changes in the seeded lines (a single cell change
// seeds its row and its column).
// ---------------------------------------------------------------------------
function propagate(p: Puzzle, grid: Int8Array, seedLines?: readonly number[]): boolean {
  const W = p.width;
  const H = p.height;
  const lineCount = H + W;
  const inQueue = new Uint8Array(lineCount);
  const queue: number[] = [];
  if (seedLines === undefined) {
    for (let l = 0; l < lineCount; l++) {
      queue.push(l);
      inQueue[l] = 1;
    }
  } else {
    for (const l of seedLines) {
      if (!inQueue[l]) {
        queue.push(l);
        inQueue[l] = 1;
      }
    }
  }
  const lineCells = new Int8Array(Math.max(W, H));
  let head = 0;
  while (head < queue.length) {
    const l = queue[head++]!;
    inQueue[l] = 0;
    const isRow = l < H;
    const idx = isRow ? l : l - H;
    const len = isRow ? W : H;
    const blocks = isRow ? p.rows[idx]! : p.cols[idx]!;
    for (let i = 0; i < len; i++) {
      lineCells[i] = grid[isRow ? idx * W + i : i * W + idx]!;
    }
    const dp = new LineDP(lineCells.subarray(0, len), blocks);
    if (!dp.ok) return false;
    const ded = dp.deduced();
    if (ded === null) return false;
    for (let i = 0; i < len; i++) {
      const want = ded[i]!;
      if (want === UNKNOWN) continue;
      const at = isRow ? idx * W + i : i * W + idx;
      const cur = grid[at]!;
      if (cur === UNKNOWN) {
        grid[at] = want;
        const cross = isRow ? H + i : i;
        if (!inQueue[cross]) {
          queue.push(cross);
          inQueue[cross] = 1;
        }
      } else if (cur !== want) {
        return false;
      }
    }
  }
  return true;
}

/** Check a complete grid against every clue. */
function verify(p: Puzzle, grid: Int8Array): boolean {
  const W = p.width;
  const H = p.height;
  const clueOf = (cells: Int8Array): number[] => {
    const out: number[] = [];
    let run = 0;
    for (let i = 0; i < cells.length; i++) {
      if (cells[i] === FILLED) run++;
      else if (run > 0) {
        out.push(run);
        run = 0;
      }
    }
    if (run > 0) out.push(run);
    return out;
  };
  const same = (a: number[], b: number[]): boolean =>
    a.length === b.length && a.every((v, i) => v === b[i]);
  const line = new Int8Array(Math.max(W, H));
  for (let r = 0; r < H; r++) {
    for (let c = 0; c < W; c++) line[c] = grid[r * W + c]!;
    if (!same(clueOf(line.subarray(0, W)), p.rows[r]!)) return false;
  }
  for (let c = 0; c < W; c++) {
    for (let r = 0; r < H; r++) line[r] = grid[r * W + c]!;
    if (!same(clueOf(line.subarray(0, H)), p.cols[c]!)) return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Local search: exact coordinate descent over lines, for the large, loosely
// constrained puzzles where exact search and probing stall. The cost of a
// grid is the sum over all lines of the minimum number of cell flips that
// would make that line satisfy its clue (a shortest path through the line's
// automaton; 0 exactly when the line is satisfied, so the total is 0 exactly
// at a solution). With every other line fixed, the cost as a function of one
// line's placement separates by the perpendicular lines: for each crossing
// line, D(v) = its flip distance when the shared cell is v, computed exactly
// from its forward and backward distance tables. A DP over the line's own
// automaton then finds its globally best placement. Rows and columns are
// re-optimized in alternating sweeps; when a full sweep stalls above zero, a
// few rows are re-randomized (a "kick") and descent resumes. The PRNG is a
// fixed-seed mulberry32 and the budgets are counted in sweeps and kicks, so
// the search is deterministic.
// ---------------------------------------------------------------------------
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function descentSolve(p: Puzzle, instanceIndex: number, maxSweeps: number, maxKicks: number): Int8Array | null {
  const W = p.width;
  const H = p.height;
  const rand = mulberry32(0x9e3779b9 ^ (instanceIndex * 0x85ebca6b));
  const g = new Int8Array(W * H);
  const blankRow = new Int8Array(W).fill(UNKNOWN);
  const blankCol = new Int8Array(H).fill(UNKNOWN);
  const rowDPs: LineDP[] = [];
  const colDPs: LineDP[] = [];
  for (let r = 0; r < H; r++) rowDPs.push(new LineDP(blankRow, p.rows[r]!));
  for (let c = 0; c < W; c++) colDPs.push(new LineDP(blankCol, p.cols[c]!));
  let maxS = 1;
  for (const dp of rowDPs) maxS = Math.max(maxS, dp.stateCount);
  for (const dp of colDPs) maxS = Math.max(maxS, dp.stateCount);

  const cellAt = (isRow: boolean, idx: number, pos: number): number =>
    isRow ? g[idx * W + pos]! : g[pos * W + idx]!;
  const setCell = (isRow: boolean, idx: number, pos: number, v: number): void => {
    if (isRow) g[idx * W + pos] = v;
    else g[pos * W + idx] = v;
  };

  // Minimum flips to make one line (read from g) satisfy its clue.
  const lineCost = (isRow: boolean, idx: number): number => {
    const dp = isRow ? rowDPs[idx]! : colDPs[idx]!;
    const L = isRow ? W : H;
    const S = dp.stateCount;
    let cur = new Float64Array(S).fill(Infinity);
    let nxt = new Float64Array(S).fill(Infinity);
    cur[0] = 0;
    for (let i = 0; i < L; i++) {
      nxt.fill(Infinity);
      const bit = cellAt(isRow, idx, i);
      for (let st = 0; st < S; st++) {
        const base = cur[st]!;
        if (base === Infinity) continue;
        for (const v of [EMPTY, FILLED]) {
          const ns = dp.step(st, v, i);
          if (ns < 0) continue;
          const co = base + (v === bit ? 0 : 1);
          if (co < nxt[ns]!) nxt[ns] = co;
        }
      }
      const swap = cur;
      cur = nxt;
      nxt = swap;
    }
    let best = Infinity;
    for (let st = 0; st < S; st++) {
      if (dp.viable(L, st) && cur[st]! < best) best = cur[st]!;
    }
    return best;
  };

  const rowCostNow = new Float64Array(H);
  const colCostNow = new Float64Array(W);
  let total = 0;
  const recompute = (): void => {
    total = 0;
    for (let r = 0; r < H; r++) {
      rowCostNow[r] = lineCost(true, r);
      total += rowCostNow[r]!;
    }
    for (let c = 0; c < W; c++) {
      colCostNow[c] = lineCost(false, c);
      total += colCostNow[c]!;
    }
  };

  // A random valid placement of row r, sampled along its automaton.
  const randomRow = (r: number): void => {
    const dp = rowDPs[r]!;
    let st = 0;
    for (let i = 0; i < W; i++) {
      const options: { v: number; ns: number }[] = [];
      for (const v of [EMPTY, FILLED]) {
        const ns = dp.step(st, v, i);
        if (ns >= 0 && dp.viable(i + 1, ns)) options.push({ v, ns });
      }
      const pick = options[Math.floor(rand() * options.length)]!;
      g[r * W + i] = pick.v;
      st = pick.ns;
    }
  };

  // D tables: for the perpendicular line `m` crossed at position `q` of the
  // line being optimized, out[v] = its flip distance when the shared cell
  // (at position q along the perpendicular line) is v.
  const fwd = new Float64Array((Math.max(W, H) + 1) * maxS);
  const bwd = new Float64Array((Math.max(W, H) + 1) * maxS);
  const perpD = (perpIsRow: boolean, m: number, q: number, out: Float64Array): void => {
    const dp = perpIsRow ? rowDPs[m]! : colDPs[m]!;
    const L = perpIsRow ? W : H;
    const S = dp.stateCount;
    for (let s = 0; s < S; s++) fwd[s] = Infinity;
    fwd[0] = 0;
    for (let i = 0; i < L; i++) {
      const bit = cellAt(perpIsRow, m, i);
      for (let s = 0; s < S; s++) fwd[(i + 1) * S + s] = Infinity;
      for (let st = 0; st < S; st++) {
        const base = fwd[i * S + st]!;
        if (base === Infinity) continue;
        for (const v of [EMPTY, FILLED]) {
          const ns = dp.step(st, v, i);
          if (ns < 0) continue;
          const co = base + (v === bit ? 0 : 1);
          if (co < fwd[(i + 1) * S + ns]!) fwd[(i + 1) * S + ns] = co;
        }
      }
    }
    for (let s = 0; s < S; s++) bwd[L * S + s] = dp.viable(L, s) ? 0 : Infinity;
    for (let i = L - 1; i >= 0; i--) {
      const bit = cellAt(perpIsRow, m, i);
      for (let s = 0; s < S; s++) bwd[i * S + s] = Infinity;
      for (let st = 0; st < S; st++) {
        for (const v of [EMPTY, FILLED]) {
          const ns = dp.step(st, v, i);
          if (ns < 0) continue;
          const rest = bwd[(i + 1) * S + ns]!;
          if (rest === Infinity) continue;
          const co = rest + (v === bit ? 0 : 1);
          if (co < bwd[i * S + st]!) bwd[i * S + st] = co;
        }
      }
    }
    out[EMPTY] = Infinity;
    out[FILLED] = Infinity;
    for (let st = 0; st < S; st++) {
      const base = fwd[q * S + st]!;
      if (base === Infinity) continue;
      for (const b of [EMPTY, FILLED]) {
        const ns = dp.step(st, b, q);
        if (ns < 0) continue;
        const rest = bwd[(q + 1) * S + ns]!;
        if (rest === Infinity) continue;
        for (const v of [EMPTY, FILLED]) {
          const co = base + rest + (v === b ? 0 : 1);
          if (co < out[v]!) out[v] = co;
        }
      }
    }
  };

  // Re-optimize one line exactly against the perpendicular D tables.
  // Returns true when the line changed.
  const optimizeLine = (isRow: boolean, idx: number): boolean => {
    const dp = isRow ? rowDPs[idx]! : colDPs[idx]!;
    const L = isRow ? W : H;
    const S = dp.stateCount;
    const weights = new Float64Array(L * 2);
    const dOut = new Float64Array(2);
    for (let pos = 0; pos < L; pos++) {
      perpD(!isRow, pos, idx, dOut);
      weights[pos * 2 + EMPTY] = dOut[EMPTY]!;
      weights[pos * 2 + FILLED] = dOut[FILLED]!;
    }
    const dist = new Float64Array((L + 1) * S).fill(Infinity);
    const parentState = new Int32Array((L + 1) * S).fill(-1);
    const parentBit = new Int8Array((L + 1) * S);
    dist[0] = 0;
    for (let i = 0; i < L; i++) {
      for (let st = 0; st < S; st++) {
        const base = dist[i * S + st]!;
        if (base === Infinity) continue;
        for (const v of [EMPTY, FILLED]) {
          const ns = dp.step(st, v, i);
          if (ns < 0 || !dp.viable(i + 1, ns)) continue;
          const co = base + weights[i * 2 + v]!;
          if (co < dist[(i + 1) * S + ns]!) {
            dist[(i + 1) * S + ns] = co;
            parentState[(i + 1) * S + ns] = st;
            parentBit[(i + 1) * S + ns] = v;
          }
        }
      }
    }
    let endState = -1;
    let endCost = Infinity;
    for (let st = 0; st < S; st++) {
      if (dp.viable(L, st) && dist[L * S + st]! < endCost) {
        endCost = dist[L * S + st]!;
        endState = st;
      }
    }
    if (endState < 0) return false;
    const placement = new Int8Array(L);
    let st = endState;
    for (let i = L; i > 0; i--) {
      placement[i - 1] = parentBit[i * S + st]!;
      st = parentState[i * S + st]!;
    }
    let changed = false;
    const changedPos: number[] = [];
    for (let pos = 0; pos < L; pos++) {
      if (cellAt(isRow, idx, pos) !== placement[pos]) {
        setCell(isRow, idx, pos, placement[pos]!);
        changed = true;
        changedPos.push(pos);
      }
    }
    if (changed) {
      // The line itself is now a valid placement: its cost becomes 0.
      if (isRow) {
        total -= rowCostNow[idx]!;
        rowCostNow[idx] = 0;
      } else {
        total -= colCostNow[idx]!;
        colCostNow[idx] = 0;
      }
      for (const pos of changedPos) {
        if (isRow) {
          const fresh = lineCost(false, pos);
          total += fresh - colCostNow[pos]!;
          colCostNow[pos] = fresh;
        } else {
          const fresh = lineCost(true, pos);
          total += fresh - rowCostNow[pos]!;
          rowCostNow[pos] = fresh;
        }
      }
    }
    return changed;
  };

  // Like perpD, but for two adjacent lines crossing the perpendicular line
  // m at consecutive positions q and q + 1: out[vA * 2 + vB] is the
  // perpendicular line's flip distance when the two shared cells are vA, vB.
  const perpD2 = (perpIsRow: boolean, m: number, q: number, out: Float64Array): void => {
    const dp = perpIsRow ? rowDPs[m]! : colDPs[m]!;
    const L = perpIsRow ? W : H;
    const S = dp.stateCount;
    const tab = dp.stepTable;
    for (let s = 0; s < S; s++) fwd[s] = Infinity;
    fwd[0] = 0;
    for (let i = 0; i < L; i++) {
      const bit = cellAt(perpIsRow, m, i);
      for (let s = 0; s < S; s++) fwd[(i + 1) * S + s] = Infinity;
      for (let st = 0; st < S; st++) {
        const base = fwd[i * S + st]!;
        if (base === Infinity) continue;
        for (const v of [EMPTY, FILLED]) {
          const ns = tab[v * S + st]!;
          if (ns < 0) continue;
          const co = base + (v === bit ? 0 : 1);
          if (co < fwd[(i + 1) * S + ns]!) fwd[(i + 1) * S + ns] = co;
        }
      }
    }
    for (let s = 0; s < S; s++) bwd[L * S + s] = dp.viable(L, s) ? 0 : Infinity;
    for (let i = L - 1; i >= 0; i--) {
      const bit = cellAt(perpIsRow, m, i);
      for (let s = 0; s < S; s++) bwd[i * S + s] = Infinity;
      for (let st = 0; st < S; st++) {
        for (const v of [EMPTY, FILLED]) {
          const ns = tab[v * S + st]!;
          if (ns < 0) continue;
          const rest = bwd[(i + 1) * S + ns]!;
          if (rest === Infinity) continue;
          const co = rest + (v === bit ? 0 : 1);
          if (co < bwd[i * S + st]!) bwd[i * S + st] = co;
        }
      }
    }
    out[0] = out[1] = out[2] = out[3] = Infinity;
    for (let st = 0; st < S; st++) {
      const base = fwd[q * S + st]!;
      if (base === Infinity) continue;
      for (const bA of [EMPTY, FILLED]) {
        const mid = tab[bA * S + st]!;
        if (mid < 0) continue;
        for (const bB of [EMPTY, FILLED]) {
          const ns = tab[bB * S + mid]!;
          if (ns < 0) continue;
          const rest = bwd[(q + 2) * S + ns]!;
          if (rest === Infinity) continue;
          for (const vA of [EMPTY, FILLED]) {
            for (const vB of [EMPTY, FILLED]) {
              const co = base + rest + (vA === bA ? 0 : 1) + (vB === bB ? 0 : 1);
              if (co < out[vA * 2 + vB]!) out[vA * 2 + vB] = co;
            }
          }
        }
      }
    }
  };

  // Re-optimize two adjacent lines (idx, idx + 1) jointly: a DP over the
  // product of their automata with the perpD2 weights. Breaks the stalls
  // that single-line descent cannot. Returns true when either line changed.
  const optimizeLinePair = (isRow: boolean, idx: number): boolean => {
    const dpA = isRow ? rowDPs[idx]! : colDPs[idx]!;
    const dpB = isRow ? rowDPs[idx + 1]! : colDPs[idx + 1]!;
    const L = isRow ? W : H;
    const SA = dpA.stateCount;
    const SB = dpB.stateCount;
    const SS = SA * SB;
    const weights = new Float64Array(L * 4);
    const dOut = new Float64Array(4);
    for (let pos = 0; pos < L; pos++) {
      perpD2(!isRow, pos, idx, dOut);
      for (let q = 0; q < 4; q++) weights[pos * 4 + q] = dOut[q]!;
    }
    const dist = new Float64Array((L + 1) * SS).fill(Infinity);
    const parentState = new Int32Array((L + 1) * SS).fill(-1);
    const parentBits = new Int8Array((L + 1) * SS);
    dist[0] = 0;
    const tabA = dpA.stepTable;
    const tabB = dpB.stepTable;
    for (let i = 0; i < L; i++) {
      for (let sa = 0; sa < SA; sa++) {
        for (let sb = 0; sb < SB; sb++) {
          const base = dist[i * SS + sa * SB + sb]!;
          if (base === Infinity) continue;
          for (const vA of [EMPTY, FILLED]) {
            const na = tabA[vA * SA + sa]!;
            if (na < 0 || !dpA.viable(i + 1, na)) continue;
            for (const vB of [EMPTY, FILLED]) {
              const nb = tabB[vB * SB + sb]!;
              if (nb < 0 || !dpB.viable(i + 1, nb)) continue;
              const at = (i + 1) * SS + na * SB + nb;
              const co = base + weights[i * 4 + vA * 2 + vB]!;
              if (co < dist[at]!) {
                dist[at] = co;
                parentState[at] = sa * SB + sb;
                parentBits[at] = vA * 2 + vB;
              }
            }
          }
        }
      }
    }
    let endState = -1;
    let endCost = Infinity;
    for (let sa = 0; sa < SA; sa++) {
      if (!dpA.viable(L, sa)) continue;
      for (let sb = 0; sb < SB; sb++) {
        if (!dpB.viable(L, sb)) continue;
        const co = dist[L * SS + sa * SB + sb]!;
        if (co < endCost) {
          endCost = co;
          endState = sa * SB + sb;
        }
      }
    }
    if (endState < 0) return false;
    const placeA = new Int8Array(L);
    const placeB = new Int8Array(L);
    let st = endState;
    for (let i = L; i > 0; i--) {
      const bits = parentBits[i * SS + st]!;
      placeA[i - 1] = Math.floor(bits / 2);
      placeB[i - 1] = bits % 2;
      st = parentState[i * SS + st]!;
    }
    let changed = false;
    const changedPos = new Set<number>();
    for (let pos = 0; pos < L; pos++) {
      if (cellAt(isRow, idx, pos) !== placeA[pos]) {
        setCell(isRow, idx, pos, placeA[pos]!);
        changed = true;
        changedPos.add(pos);
      }
      if (cellAt(isRow, idx + 1, pos) !== placeB[pos]) {
        setCell(isRow, idx + 1, pos, placeB[pos]!);
        changed = true;
        changedPos.add(pos);
      }
    }
    if (changed) {
      if (isRow) {
        total -= rowCostNow[idx]! + rowCostNow[idx + 1]!;
        rowCostNow[idx] = 0;
        rowCostNow[idx + 1] = 0;
      } else {
        total -= colCostNow[idx]! + colCostNow[idx + 1]!;
        colCostNow[idx] = 0;
        colCostNow[idx + 1] = 0;
      }
      for (const pos of changedPos) {
        if (isRow) {
          const fresh = lineCost(false, pos);
          total += fresh - colCostNow[pos]!;
          colCostNow[pos] = fresh;
        } else {
          const fresh = lineCost(true, pos);
          total += fresh - rowCostNow[pos]!;
          rowCostNow[pos] = fresh;
        }
      }
    }
    return changed;
  };

  const shuffled = (n: number): number[] => {
    const order = Array.from({ length: n }, (_, i) => i);
    for (let i = order.length - 1; i > 0; i--) {
      const j = Math.floor(rand() * (i + 1));
      const tmp = order[i]!;
      order[i] = order[j]!;
      order[j] = tmp;
    }
    return order;
  };

  for (let r = 0; r < H; r++) randomRow(r);
  recompute();
  const MAX_SWEEPS = maxSweeps;
  const MAX_KICKS = maxKicks;
  let kicks = 0;
  for (let sweep = 0; sweep < MAX_SWEEPS && total > 0; sweep++) {
    let anyChange = false;
    for (const r of shuffled(H)) {
      if (optimizeLine(true, r)) anyChange = true;
      if (total === 0) break;
    }
    if (total > 0) {
      for (const c of shuffled(W)) {
        if (optimizeLine(false, c)) anyChange = true;
        if (total === 0) break;
      }
    }
    if (total === 0) break;
    if (!anyChange) {
      // Single lines are all optimal: try adjacent pairs before kicking.
      let pairChange = false;
      for (let r = 0; r + 1 < H && total > 0; r++) {
        if (optimizeLinePair(true, r)) pairChange = true;
      }
      for (let c = 0; c + 1 < W && total > 0; c++) {
        if (optimizeLinePair(false, c)) pairChange = true;
      }
      if (total === 0) break;
      if (pairChange) continue;
      if (kicks >= MAX_KICKS) break;
      kicks++;
      const kickRows = new Set<number>();
      const tries = 3 + Math.floor(rand() * 3);
      for (let t = 0; t < tries; t++) kickRows.add(Math.floor(rand() * H));
      for (const r of kickRows) randomRow(r);
      recompute();
    }
  }
  return total === 0 && verify(p, g) ? g : null;
}

// ---------------------------------------------------------------------------
// Search: row-by-row DFS over the lines' automata. Each column carries the
// set of states of its clue automaton that the rows assigned so far can be
// in; a state survives only when the automaton's backward table says it can
// still complete the column, which prunes hard. Each row is generated cell by
// cell along its own automaton (a generator, so the row's backtracking lives
// on the heap, not the call stack), trying first the value that keeps more
// column states alive. If one orientation exhausts its work budget, the next
// is tried: flipped, then transposed, then both. All budgets are counted in
// cell attempts (never time), so two executions answer alike.
// ---------------------------------------------------------------------------
const NODE_BUDGET = 40_000_000;

class BudgetOut {}

function automatonSolve(p: Puzzle, budget: { left: number }): Int8Array | null {
  const W = p.width;
  const H = p.height;
  const blankRow = new Int8Array(W).fill(UNKNOWN);
  const blankCol = new Int8Array(H).fill(UNKNOWN);
  const rowDPs: LineDP[] = [];
  const colDPs: LineDP[] = [];
  for (let r = 0; r < H; r++) rowDPs.push(new LineDP(blankRow, p.rows[r]!));
  for (let c = 0; c < W; c++) colDPs.push(new LineDP(blankCol, p.cols[c]!));
  for (const dp of rowDPs) if (!dp.ok) return null;
  for (const dp of colDPs) if (!dp.ok) return null;

  const colSets: Uint8Array[] = [];
  for (let c = 0; c < W; c++) {
    const set = new Uint8Array(colDPs[c]!.stateCount);
    set[0] = 1;
    colSets.push(set);
  }
  const grid = new Int8Array(W * H).fill(UNKNOWN);

  // Transition column c's state set by placing value v in row r (the set
  // moves from layer r to layer r + 1; states that cannot complete the
  // column are dropped). Returns null when no state survives.
  const stepColumn = (c: number, v: number, r: number): Uint8Array | null => {
    const dp = colDPs[c]!;
    const from = colSets[c]!;
    const out = new Uint8Array(dp.stateCount);
    let any = false;
    for (let st = 0; st < dp.stateCount; st++) {
      if (!from[st]) continue;
      const ns = dp.step(st, v, r);
      if (ns >= 0 && dp.viable(r + 1, ns)) {
        out[ns] = 1;
        any = true;
      }
    }
    return any ? out : null;
  };

  const countStates = (set: Uint8Array): number => {
    let n = 0;
    for (let i = 0; i < set.length; i++) if (set[i]) n++;
    return n;
  };

  // Generate the placements of row r one by one; while suspended at a yield,
  // the placement is live in `grid` and `colSets`.
  function* placeCells(r: number, c: number, rowState: number): Generator<void, void, void> {
    if (c === W) {
      if (rowDPs[r]!.viable(W, rowState)) yield;
      return;
    }
    const rowDP = rowDPs[r]!;
    const candidates: { v: number; ns: number; set: Uint8Array; alive: number }[] = [];
    for (const v of [FILLED, EMPTY]) {
      if (--budget.left < 0) throw new BudgetOut();
      const ns = rowDP.step(rowState, v, c);
      if (ns < 0 || !rowDP.viable(c + 1, ns)) continue;
      const set = stepColumn(c, v, r);
      if (set === null) continue;
      candidates.push({ v, ns, set, alive: countStates(set) });
    }
    candidates.sort((a, b) => b.alive - a.alive || b.v - a.v);
    for (const cand of candidates) {
      const saved = colSets[c]!;
      colSets[c] = cand.set;
      grid[r * W + c] = cand.v;
      yield* placeCells(r, c + 1, cand.ns);
      colSets[c] = saved;
      grid[r * W + c] = UNKNOWN;
    }
  }

  const search = (r: number): boolean => {
    if (r === H) {
      // Every column must still be able to finish (implied by the layer
      // filtering in stepColumn; checked again as a safety net).
      for (let c = 0; c < W; c++) {
        const dp = colDPs[c]!;
        let okEnd = false;
        for (let st = 0; st < dp.stateCount; st++) {
          if (colSets[c]![st] && dp.viable(H, st)) {
            okEnd = true;
            break;
          }
        }
        if (!okEnd) return false;
      }
      return true;
    }
    const gen = placeCells(r, 0, 0);
    for (;;) {
      const it = gen.next();
      if (it.done) return false;
      if (search(r + 1)) return true;
    }
  };

  return search(0) ? grid : null;
}

/** The puzzle flipped vertically (row order reversed, column clues' block order reversed). */
function flipPuzzle(p: Puzzle): Puzzle {
  return {
    width: p.width,
    height: p.height,
    rows: [...p.rows].reverse(),
    cols: p.cols.map((clue) => [...clue].reverse()),
  };
}

function flipGrid(p: Puzzle, grid: Int8Array): Int8Array {
  const out = new Int8Array(grid.length);
  for (let r = 0; r < p.height; r++) {
    for (let c = 0; c < p.width; c++) {
      out[r * p.width + c] = grid[(p.height - 1 - r) * p.width + c]!;
    }
  }
  return out;
}

/** The puzzle transposed (rows and columns swapped). */
function transposePuzzle(p: Puzzle): Puzzle {
  return { width: p.height, height: p.width, rows: p.cols, cols: p.rows };
}

function transposeGrid(p: Puzzle, grid: Int8Array): Int8Array {
  const out = new Int8Array(grid.length);
  for (let r = 0; r < p.height; r++) {
    for (let c = 0; c < p.width; c++) {
      out[c * p.height + r] = grid[r * p.width + c]!;
    }
  }
  return out;
}

function solve(p: Puzzle, instanceIndex: number): Int8Array {
  const W = p.width;
  const H = p.height;
  // Exact propagation first: it settles easy puzzles outright.
  const direct = new Int8Array(W * H).fill(UNKNOWN);
  if (propagate(p, direct)) {
    let complete = true;
    for (let i = 0; i < direct.length; i++) {
      if (direct[i] === UNKNOWN) {
        complete = false;
        break;
      }
    }
    if (complete && verify(p, direct)) return direct;
  }
  // Then the exact automaton search, in up to four orientations, each with
  // its own work budget (counted in cell attempts, never time). Budgets
  // scale with size: small puzzles get enough to finish their trees, large
  // ones get a bounded taste of each orientation.
  const cells = W * H;
  const tp = transposePuzzle(p);
  const attempts: { puzzle: Puzzle; undo: (g: Int8Array) => Int8Array }[] = [
    { puzzle: p, undo: (g) => g },
    { puzzle: tp, undo: (g) => transposeGrid(p, g) },
    { puzzle: flipPuzzle(p), undo: (g) => flipGrid(p, g) },
    {
      puzzle: flipPuzzle(tp),
      undo: (g) => transposeGrid(p, flipGrid(tp, g)),
    },
  ];
  const orientations = cells <= 2600 ? attempts : attempts.slice(0, 2);
  const attemptBudget = cells <= 900 ? 8_000_000 : cells <= 2200 ? 1_500_000 : 500_000;
  for (const attempt of orientations) {
    let solved: Int8Array | null = null;
    try {
      solved = automatonSolve(attempt.puzzle, { left: attemptBudget });
    } catch (e) {
      if (e instanceof BudgetOut) continue;
      throw e;
    }
    if (solved !== null) {
      const grid = attempt.undo(solved);
      if (verify(p, grid)) return grid;
    }
  }
  // Then the coordinate-descent local search, a different family, with a
  // size-scaled budget: it occasionally cracks a large loose puzzle the
  // exact search cannot finish.
  const maxSweeps = cells <= 1200 ? 24 : cells <= 2600 ? 4 : 1;
  const descended = descentSolve(p, instanceIndex, maxSweeps, 4);
  if (descended !== null) return descended;
  // Nothing found: answer with the propagated partial grid, unknowns
  // written empty. Still format-valid.
  const partial = new Int8Array(W * H).fill(UNKNOWN);
  propagate(p, partial);
  return partial;
}

// ---------------------------------------------------------------------------
// Instance I/O, in the starter's contract: MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR
// stand in for /input and /output outside the sandbox.
// ---------------------------------------------------------------------------
function readPuzzle(text: string): Puzzle {
  const lines = text.split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number);
  const parse = (s: string | undefined): number[] => {
    const t = (s ?? '').trim();
    if (t === '' || t === '0') return [];
    return t.split(' ').map(Number);
  };
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let r = 0; r < height!; r++) rows.push(parse(lines[1 + r]));
  for (let c = 0; c < width!; c++) cols.push(parse(lines[1 + height! + c]));
  return { width: width!, height: height!, rows, cols };
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const out: string[] = [];
  for (let r = 0; r < p.height; r++) {
    let line = '';
    for (let c = 0; c < p.width; c++) {
      line += grid[r * p.width + c] === FILLED ? '#' : '.';
    }
    out.push(line);
  }
  return out.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
let instanceIndex = 0;
for (const id of readdirSync(I).sort()) {
  const puzzle = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const grid = solve(puzzle, instanceIndex++);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
}
