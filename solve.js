// Faster drop-in for makefun-diff 1.0.0: returns exactly the same patch string
// for every { old, new } input, by the same rule (common prefix, common suffix,
// then Myers's greedy search with the deletion winning ties, no edge pruning),
// implemented on integer line ids with typed arrays instead of path objects.
//
// Lines are interned to integer ids (content id * 2 + "no trailing newline"
// flag) so every equality test in the search is an integer compare. The search
// stores, for each edit count d, the furthest old position on every diagonal
// in an Int32Array; the edit script is recovered by walking those rows back
// from the finishing diagonal, re-deriving each step's deletion/insertion
// choice with the same comparison the forward pass used.

const FORMAT = 'makefun-diff/1';
const CONTEXT = 3;
const KEEP = 0;
const DELETE = 1;
const INSERT = 2;
const INVALID = -1000000000;

/** Intern a text's lines: returns { ids, parts, count } (parts lack "\n"). */
function intern(text, map) {
  const parts = text.split('\n');
  const last = parts.length - 1;
  const count = last + (parts[last] !== '' ? 1 : 0);
  const ids = new Int32Array(count);
  for (let i = 0; i < last; i++) {
    const p = parts[i];
    let c = map.get(p);
    if (c === undefined) { c = map.size; map.set(p, c); }
    ids[i] = c * 2;
  }
  if (count > last) {
    const p = parts[last];
    let c = map.get(p);
    if (c === undefined) { c = map.size; map.set(p, c); }
    ids[last] = c * 2 + 1;
  }
  return { ids, parts, count };
}

/**
 * The edit runs of aIds[aOff, aOff+aLen) into bIds[bOff, bOff+bLen) under the
 * reference rule, as [{ kind, count }] in order (kinds merged).
 */
function editRuns(aIds, aOff, aLen, bIds, bOff, bLen) {
  // Row d of the search: oldPos (last old line consumed, -1 for none) for the
  // diagonals k = -d, -d + 2, ..., d, in that order.
  const rows = [];
  let finalD = -1;
  let finalK = 0;

  // d = 0: the initial snake from (-1, -1) on diagonal 0.
  {
    let oldPos = -1;
    let newPos = -1;
    while (newPos + 1 < bLen && oldPos + 1 < aLen && aIds[aOff + oldPos + 1] === bIds[bOff + newPos + 1]) {
      oldPos++;
      newPos++;
    }
    const row = new Int32Array(1);
    row[0] = oldPos;
    rows.push(row);
    if (oldPos + 1 >= aLen && newPos + 1 >= bLen) { finalD = 0; finalK = 0; }
  }

  for (let d = 1; finalD < 0; d++) {
    const prev = rows[d - 1];
    const row = new Int32Array(d + 1);
    for (let i = 0; i <= d; i++) {
      const k = -d + 2 * i;
      const removePos = i > 0 ? prev[i - 1] : INVALID;
      const addPos = i < d ? prev[i] : INVALID;
      const canRemove = removePos !== INVALID && removePos + 1 < aLen;
      const canAdd = addPos !== INVALID && addPos - k < bLen;
      if (!canRemove && !canAdd) { row[i] = INVALID; continue; }
      const byDeletion = canRemove ? removePos + 1 : -2;
      const byInsertion = canAdd ? addPos : -2;
      let oldPos = byDeletion >= byInsertion ? byDeletion : byInsertion;
      let newPos = oldPos - k;
      while (newPos + 1 < bLen && oldPos + 1 < aLen && aIds[aOff + oldPos + 1] === bIds[bOff + newPos + 1]) {
        oldPos++;
        newPos++;
      }
      row[i] = oldPos;
      if (oldPos + 1 >= aLen && newPos + 1 >= bLen) { finalD = d; finalK = k; break; }
    }
    rows.push(row);
  }

  // Walk back from the finish, collecting runs in reverse.
  const rev = [];
  const pushRev = (kind, count) => { if (count > 0) rev.push(kind, count); };
  let d = finalD;
  let k = finalK;
  let x = rows[d][(k + d) / 2] + 1; // old lines consumed
  let y = x - k; // new lines consumed
  while (d > 0) {
    const prev = rows[d - 1];
    const i = (k + d) / 2;
    const removePos = i > 0 ? prev[i - 1] : INVALID;
    const addPos = i < d ? prev[i] : INVALID;
    const canRemove = removePos !== INVALID && removePos + 1 < aLen;
    const canAdd = addPos !== INVALID && addPos - k < bLen;
    const byDeletion = canRemove ? removePos + 1 : -2;
    const byInsertion = canAdd ? addPos : -2;
    if (byDeletion >= byInsertion) {
      // A deletion: before the move the path stood at (removePos + 1, ...).
      const beforeX = removePos + 1;
      pushRev(KEEP, x - (beforeX + 1));
      pushRev(DELETE, 1);
      x = beforeX;
      k = k - 1;
    } else {
      // An insertion: the old position does not move, so the predecessor's
      // consumed count (addPos + 1) is also the count after the move.
      const beforeX = addPos + 1;
      pushRev(KEEP, x - beforeX);
      pushRev(INSERT, 1);
      x = beforeX;
      k = k + 1;
    }
    y = x - k;
    d--;
  }
  pushRev(KEEP, x); // the d = 0 snake (x === y here)

  const runs = [];
  for (let i = rev.length - 2; i >= 0; i -= 2) {
    const kind = rev[i];
    const count = rev[i + 1];
    const lastRun = runs[runs.length - 1];
    if (lastRun !== undefined && lastRun.kind === kind) lastRun.count += count;
    else runs.push({ kind, count });
  }
  return runs;
}

/** makefun-diff 1.0.0's patch of input.old into input.new. */
export function run(input) {
  if (input === null || typeof input !== 'object' || typeof input.old !== 'string' || typeof input.new !== 'string') {
    throw new TypeError('makefun-diff: the input is { old, new }, two strings');
  }
  const map = new Map();
  const a = intern(input.old, map);
  const b = intern(input.new, map);
  const n = a.count;
  const m = b.count;
  const aIds = a.ids;
  const bIds = b.ids;

  let prefix = 0;
  while (prefix < n && prefix < m && aIds[prefix] === bIds[prefix]) prefix++;
  let suffix = 0;
  while (suffix < n - prefix && suffix < m - prefix && aIds[n - 1 - suffix] === bIds[m - 1 - suffix]) suffix++;

  const runs = [];
  if (prefix > 0) runs.push({ kind: KEEP, count: prefix });
  if (prefix + suffix < n || prefix + suffix < m) {
    runs.push(...editRuns(aIds, prefix, n - prefix - suffix, bIds, prefix, m - prefix - suffix));
  }
  if (suffix > 0) runs.push({ kind: KEEP, count: suffix });

  // The change runs: stretches of deletions/insertions between kept lines.
  const changes = [];
  let o = 0;
  let p = 0;
  let deleted = 0;
  let inserted = 0;
  for (const r of runs) {
    if (r.kind === KEEP) { o += r.count; p += r.count; continue; }
    let c = changes[changes.length - 1];
    if (c === undefined || c.o + c.dels !== o || c.p + c.ins !== p) {
      c = { o, p, dels: 0, ins: 0 };
      changes.push(c);
    }
    if (r.kind === DELETE) { c.dels += r.count; o += r.count; deleted += r.count; }
    else { c.ins += r.count; p += r.count; inserted += r.count; }
  }

  // The hunks: change runs at most 2 * CONTEXT kept lines apart share one.
  const hunks = [];
  for (const c of changes) {
    const h = hunks[hunks.length - 1];
    const prev = h !== undefined ? h[h.length - 1] : undefined;
    if (prev !== undefined && c.o - (prev.o + prev.dels) <= 2 * CONTEXT) h.push(c);
    else hunks.push([c]);
  }

  const aParts = a.parts;
  const bParts = b.parts;
  const written = (op, parts, idx) =>
    idx < parts.length - 1 ? `${op}${parts[idx]}\n` : `${op}${parts[idx]}\n%\n`;

  const out = [`${FORMAT} old=${n} new=${m} hunks=${hunks.length} deleted=${deleted} inserted=${inserted}\n`];
  for (const h of hunks) {
    const first = h[0];
    const last = h[h.length - 1];
    const oldStart = Math.max(0, first.o - CONTEXT);
    const newStart = first.p - (first.o - oldStart);
    const after = Math.min(CONTEXT, n - (last.o + last.dels));
    const oldEnd = last.o + last.dels + after;
    const newEnd = last.p + last.ins + after;
    out.push(`@ ${oldStart + 1} ${oldEnd - oldStart} ${newStart + 1} ${newEnd - newStart}\n`);
    let at = oldStart;
    for (const c of h) {
      for (; at < c.o; at++) out.push(written('=', aParts, at));
      for (let i = 0; i < c.dels; i++) out.push(written('-', aParts, c.o + i));
      for (let i = 0; i < c.ins; i++) out.push(written('+', bParts, c.p + i));
      at = c.o + c.dels;
    }
    for (; at < oldEnd; at++) out.push(written('=', aParts, at));
  }
  return out.join('');
}
