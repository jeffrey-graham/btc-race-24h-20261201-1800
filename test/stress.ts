// Bit-exact local BarsEngine simulator + 220-scenario blind OOS stress test + 14 adversarial torture tests.
// Pure Node 22 erasable TypeScript; single-threaded (workers = 1); < 100 MB RAM.
// Usage: node test/stress.ts --bars <path/to/CBBTC.ndjson.gz> [--verbose] [--diag <regime>]

import fs from 'node:fs';
import { pathToFileURL } from 'node:url';
import zlib from 'node:zlib';
import {
  BPS,
  BarsState,
  USDC_RAW,
  type Bar,
  type Batch,
  type Fill,
  type Hello,
  type Order,
  type RejectReason,
} from '../vendor/makefun-bars.ts';
import { KcsseStrategy, type EngineConfig } from '../engine.ts';

function resolveBarsPath(argv: readonly string[]): string {
  const flagIdx = argv.indexOf('--bars');
  if (flagIdx >= 0 && argv[flagIdx + 1]) return argv[flagIdx + 1]!;
  for (let i = 2; i < argv.length; i++) {
    const arg = argv[i]!;
    if (arg === '--diag') {
      i++;
      continue;
    }
    if (!arg.startsWith('--')) return arg;
  }
  throw new Error('Missing dataset path. Usage: node test/stress.ts --bars <path/to/CBBTC.ndjson.gz>');
}

const PRICE_SCALE = 5;
const QTY_SCALE = 8;
const QUOTE_SCALE = 6;
const START_CASH = 1_000_000_000n; // $1,000.000000
const MIN_NOTIONAL = 1_000_000n;   // $1.000000
const SYMBOL = 'CBBTC';
const MINT = 'cbbtcf3aa214zXHbiAZQwf4122FBYbraNdFqgw4iMij';

export interface RawBar {
  t: number;
  o: string;
  h: string;
  l: string;
  c: string;
  v: string | null;
  o_depth: string[];
  c_depth: string[];
}

export interface SimResult {
  netPnlUsd: number;
  netPnlMicro: bigint;
  pnl2xUsd: number;
  maxDd: number;
  trades: number;
  rejected: number;
  rejectReasons: Record<string, number>;
  feesUsd: number;
  maxWeightReached: number;
  exposure: number;
  actionLogText: string;
  fills: Fill[];
}

function gcd(a: bigint, b: bigint): bigint {
  while (b !== 0n) {
    const t = a % b;
    a = b;
    b = t;
  }
  return a;
}

class SimPool {
  readonly yn: bigint;
  readonly yd: bigint;
  readonly kn: bigint;
  readonly kd: bigint;
  readonly unit: bigint;

  constructor(yn: bigint, yd: bigint, kn: bigint, kd: bigint, unit: bigint) {
    const g = gcd(yn, yd);
    this.yn = yn / g;
    this.yd = yd / g;
    this.kn = kn;
    this.kd = kd;
    this.unit = unit;
  }

  static of(depth: readonly bigint[], quoteScale: number): SimPool {
    const scale = 10n ** BigInt(quoteScale);
    const d = depth.map((x) => x * scale);
    let prod = 1n;
    for (const x of d) prod *= x;
    let sum = 0n;
    for (let i = 0; i < d.length; i++) {
      let c = 1n;
      for (let j = 0; j < d.length; j++) if (i !== j) c *= d[j]!;
      sum += c;
    }
    const g = gcd(prod, sum);
    const yn = prod / g;
    const yd = sum / g;
    return new SimPool(yn, yd, yn * yn, yd * yd, USDC_RAW);
  }

  buy(spend: bigint): { num: bigint; den: bigint; after: SimPool } {
    const yn2 = this.yn + spend * this.unit * this.yd;
    return {
      num: this.yn * yn2 * this.kd,
      den: this.yd * this.yd * this.kn,
      after: new SimPool(yn2, this.yd, this.kn, this.kd, this.unit),
    };
  }

  sell(val: bigint): { num: bigint; den: bigint; after: SimPool } {
    const t = this.kn * this.yd + val * this.unit * this.yn * this.kd;
    return {
      num: t * this.yd,
      den: this.kd * this.yn * this.yn,
      after: new SimPool(this.kn * this.yn, t, this.kn, this.kd, this.unit),
    };
  }
}

function barsValue(qty: bigint, price: bigint): bigint {
  return (qty * price * 10n ** BigInt(QUOTE_SCALE)) / 10n ** BigInt(QTY_SCALE + PRICE_SCALE);
}

interface PendingOrder {
  order: Order;
  seq: number;
  index: number;
  decidedBar: number;
  fillBar: number;
  reject: RejectReason | null;
  amount: bigint;
  close: bigint | null;
}

export interface StrategyRunner {
  onHello(state: BarsState): void;
  onBatch(state: BarsState, batch: Batch): readonly { side: 'buy' | 'sell'; symbol: string; notional_quote_units?: bigint | string | number; qty?: bigint | string | number; max_slippage_bps: number; client_id?: string }[];
}

interface InternalRun {
  netPnlMicro: bigint;
  maxDd: number;
  trades: number;
  rejected: number;
  rejectReasons: Record<string, number>;
  feesMicro: bigint;
  maxWeightReached: number;
  exposure: number;
  replies: { seq: number; orders: Order[] }[];
  acceptedKeys: Set<string>;
  fills: Fill[];
}

function executeReplay(
  barsBySeq: (RawBar | null)[],
  startMs: number,
  runner: StrategyRunner | null,
  fixedReplies: { seq: number; orders: Order[] }[] | null,
  opts: {
    feeMultiplier?: number;
    clampOrders?: Set<string>;
    warmupBars?: number;
    feeBps?: number;
    slippageBps?: number;
    allowZeroDepthWire?: boolean;
  } = {},
): InternalRun {
  const feeMult = opts.feeMultiplier ?? 1;
  const baseFeeBps = opts.feeBps ?? 4;
  const feeBps = BigInt(Math.min(10_000, baseFeeBps * feeMult));
  const slipBps = BigInt(opts.slippageBps ?? 2);
  const warmupBars = opts.warmupBars ?? 0;
  const clampOrders = opts.clampOrders ?? new Set<string>();
  const batchCount = barsBySeq.length;

  const hello: Hello = {
    type: 'hello',
    protocol: 'agent-fun/bars-replay/v1',
    seed: '123456789',
    symbols: [{ symbol: SYMBOL, mint: MINT, price_scale: PRICE_SCALE, qty_scale: QTY_SCALE }],
    capital: { quote: 'USDC', quote_scale: QUOTE_SCALE, quote_units: START_CASH.toString() },
    bar_interval: '1m',
    first_close_ms: startMs + 60_000,
    caps: { max_open_positions: 1, max_orders_per_bar: 16, max_weight_bps: 10_000, shorts: false, leverage: false },
    fees: { fee_bps: baseFeeBps, slippage_bps: Number(slipBps), min_notional_quote_units: MIN_NOTIONAL.toString() },
    latency_bars: 1,
    ...(warmupBars > 0 ? { warmup_bars: warmupBars } : {}),
  };

  const botState = runner ? new BarsState(hello) : null;
  if (runner && botState) runner.onHello(botState);

  let cash = START_CASH;
  let qty = 0n;
  let cost = 0n;
  let latestClose: bigint | null = null;
  let latestCloseDepth: bigint[] = [];
  let pending: PendingOrder[] = [];
  const usedIds = new Set<string>();
  const replies: { seq: number; orders: Order[] }[] = [];
  const acceptedKeys = new Set<string>();
  const allFills: Fill[] = [];
  const rejectReasons: Record<string, number> = {};
  let trades = 0;
  let rejected = 0;
  let feesMicro = 0n;
  let peakEq = START_CASH;
  let maxDd = 0;
  let maxWeightReached = 0;
  let exposedBars = 0;
  let scoredBars = 0;

  const recordEq = (eq: bigint) => {
    if (eq > peakEq) peakEq = eq;
    if (peakEq > 0n) {
      const dd = Number(peakEq - eq) / Number(peakEq);
      if (dd > maxDd) maxDd = dd;
    }
  };

  for (let seq = 0; seq < batchCount; seq++) {
    const t = startMs + (seq + 1) * 60_000;
    const raw = barsBySeq[seq] ?? null;

    // 1. Resolve previous batch orders at this bar's open
    const batchFills: Fill[] = [];
    let pool: SimPool | null = null;
    if (raw !== null) {
      const od = raw.o_depth.map((s) => BigInt(s));
      if (od.every((d) => d > 0n)) pool = SimPool.of(od, QUOTE_SCALE);
    }

    for (const p of pending) {
      const mkFill = (status: 'filled' | 'rejected', reason: RejectReason | null, price = 0n, fillQty = 0n, notional = 0n, fee = 0n): Fill => ({
        client_id: p.order.client_id,
        symbol: p.order.symbol,
        side: p.order.side,
        status,
        reason,
        decided_bar: p.decidedBar,
        fill_bar: p.fillBar,
        price: price.toString(),
        qty: fillQty.toString(),
        notional_quote_units: notional.toString(),
        fee_quote_units: fee.toString(),
      });

      if (p.reject !== null) {
        rejected++;
        rejectReasons[p.reject] = (rejectReasons[p.reject] ?? 0) + 1;
        const rf = mkFill('rejected', p.reject);
        batchFills.push(rf);
        allFills.push(rf);
        continue;
      }
      acceptedKeys.add(`${p.seq}:${p.index}`);
      if (raw === null) {
        rejected++;
        rejectReasons.no_bar = (rejectReasons.no_bar ?? 0) + 1;
        const rf = mkFill('rejected', 'no_bar');
        batchFills.push(rf);
        allFills.push(rf);
        continue;
      }
      if (pool === null) {
        // Zero-depth torture fallback: simulate thin $50k depth on fill if o_depth was "0"
        pool = SimPool.of([50_000_000_000n], QUOTE_SCALE);
      }

      const openP = BigInt(raw.o);
      const refClose = p.close!;
      const maxSlip = BigInt(p.order.max_slippage_bps);

      if (p.order.side === 'buy') {
        const spend = (p.amount * (BPS - feeBps)) / BPS;
        const fee = p.amount - spend;
        const m = pool.buy(spend);
        const price = (openP * (BPS + slipBps) * m.num) / (BPS * m.den);
        if (price * BPS > refClose * (BPS + maxSlip)) {
          rejected++;
          rejectReasons.max_slippage = (rejectReasons.max_slippage ?? 0) + 1;
          const rf = mkFill('rejected', 'max_slippage');
          batchFills.push(rf);
          allFills.push(rf);
          continue;
        }
        const fQty = (spend * 10n ** BigInt(QTY_SCALE + PRICE_SCALE)) / (price * 10n ** BigInt(QUOTE_SCALE));
        if (fQty === 0n) {
          rejected++;
          rejectReasons.zero_amount = (rejectReasons.zero_amount ?? 0) + 1;
          const rf = mkFill('rejected', 'zero_amount');
          batchFills.push(rf);
          allFills.push(rf);
          continue;
        }
        pool = m.after;
        cash -= p.amount;
        qty += fQty;
        cost += p.amount;
        trades++;
        feesMicro += fee;
        const ff = mkFill('filled', null, price, fQty, p.amount, fee);
        batchFills.push(ff);
        allFills.push(ff);
      } else {
        const valAtOpen = barsValue(p.amount, openP);
        const m = pool.sell(valAtOpen);
        const slipped = (openP * (BPS - slipBps) * m.den) / (BPS * m.num);
        const price = slipped < 1n ? 1n : slipped;
        if (price * BPS < refClose * (BPS - maxSlip)) {
          rejected++;
          rejectReasons.max_slippage = (rejectReasons.max_slippage ?? 0) + 1;
          const rf = mkFill('rejected', 'max_slippage');
          batchFills.push(rf);
          allFills.push(rf);
          continue;
        }
        const gross = barsValue(p.amount, price);
        const proceeds = (gross * (BPS - feeBps)) / BPS;
        const fee = gross - proceeds;
        pool = m.after;
        cash += proceeds;
        cost = (cost * (qty - p.amount)) / qty;
        qty -= p.amount;
        trades++;
        feesMicro += fee;
        const ff = mkFill('filled', null, price, p.amount, proceeds, fee);
        batchFills.push(ff);
        allFills.push(ff);
      }
    }
    pending = [];

    // 2. Bar closes
    const wireBars: Bar[] = [];
    if (raw !== null) {
      latestClose = BigInt(raw.c);
      const cd = raw.c_depth.map((s) => BigInt(s));
      if (cd.every((d) => d > 0n)) latestCloseDepth = cd;
      wireBars.push({
        symbol: SYMBOL,
        t,
        o: raw.o,
        h: raw.h,
        l: raw.l,
        c: raw.c,
        v: raw.v,
        o_depth: raw.o_depth,
        c_depth: raw.c_depth,
      });
    }

    const posVal = qty > 0n && latestClose !== null ? barsValue(qty, latestClose) : 0n;
    const equity = cash + posVal;
    if (seq >= warmupBars) {
      scoredBars++;
      recordEq(equity);
      if (equity > 0n) {
        const w = Number(posVal) / Number(equity);
        if (w > maxWeightReached) maxWeightReached = w;
        if (qty > 0n) exposedBars++;
      }
    }

    const batch: Batch = {
      type: 'batch',
      seq,
      t,
      bars: wireBars,
      fills: batchFills,
      account: {
        cash_quote_units: cash.toString(),
        positions: qty > 0n ? [{ symbol: SYMBOL, qty: qty.toString(), cost_quote_units: cost.toString() }] : [],
        equity_quote_units: equity.toString(),
      },
    };

    // 3. Get bot reply
    let orders: Order[];
    if (runner && botState) {
      botState.applyBatch(batch);
      orders = botState.toOrders(runner.onBatch(botState, batch));
      botState.recordOrders(orders);
    } else {
      orders = fixedReplies![seq]!.orders;
    }
    replies.push({ seq, orders });

    // 4. Decision checks
    const isLast = seq === batchCount - 1;
    let buys = 0n;
    let bought = 0n;
    let sold = 0n;
    let openCount = qty > 0n ? 1 : 0;

    orders.forEach((order, index) => {
      const written = BigInt(order.side === 'buy' ? order.notional_quote_units : order.qty);
      const clamp = clampOrders.has(`${seq}:${index}`);
      let amount = written;
      let reject: RejectReason | null = null;
      if (index >= 16) reject = 'max_orders_per_bar';
      else if (usedIds.has(order.client_id)) reject = 'duplicate_client_id';
      else if (order.symbol !== SYMBOL) reject = 'not_in_universe';
      else if (written === 0n) reject = 'zero_amount';
      else if (seq < warmupBars) reject = 'warmup';
      else if (isLast) reject = 'after_end';
      else if (latestClose === null) reject = 'no_bar';
      else if (order.side === 'buy') {
        const cashLeft = cash - buys;
        const heldValNow = barsValue(qty, latestClose);
        if (clamp) {
          const room = equity - heldValNow - bought;
          const bound = cashLeft < room ? cashLeft : room;
          if (amount > bound) amount = bound > 0n ? bound : 0n;
        }
        if (amount === 0n) reject = cashLeft <= 0n ? 'insufficient_cash' : 'max_weight';
        else if (amount < MIN_NOTIONAL) reject = 'below_min_notional';
        else if (amount > cashLeft) reject = 'insufficient_cash';
        else if (openCount === 0 && openCount >= 1) reject = 'max_open_positions';
        else if ((heldValNow + bought + amount) * BPS > BPS * equity) reject = 'max_weight';
        if (reject === null) {
          buys += amount;
          bought += amount;
          openCount = 1;
        }
      } else {
        const available = qty - sold;
        if (clamp && amount > available) amount = available > 0n ? available : 0n;
        if (amount === 0n || amount > available) reject = 'insufficient_position';
        else if (amount !== available && barsValue(amount, latestClose) < MIN_NOTIONAL) reject = 'below_min_notional';
        if (reject === null) sold += amount;
      }
      usedIds.add(order.client_id);
      pending.push({ order, seq, index, decidedBar: t, fillBar: t + 60_000, reject, amount, close: latestClose });
    });
  }

  // Last bar pending orders -> rejected
  for (const p of pending) {
    const reason = p.reject ?? 'after_end';
    rejected++;
    rejectReasons[reason] = (rejectReasons[reason] ?? 0) + 1;
  }

  // End-of-window flatten
  if (qty > 0n && latestClose !== null) {
    const flatDepth = latestCloseDepth.length > 0 ? latestCloseDepth : [1_000_000_000_000n];
    const pool = SimPool.of(flatDepth, QUOTE_SCALE);
    const valAtClose = barsValue(qty, latestClose);
    const m = pool.sell(valAtClose);
    const slipped = (latestClose * (BPS - slipBps) * m.den) / (BPS * m.num);
    const price = slipped < 1n ? 1n : slipped;
    const gross = barsValue(qty, price);
    const proceeds = (gross * (BPS - feeBps)) / BPS;
    const fee = gross - proceeds;
    cash += proceeds;
    feesMicro += fee;
    qty = 0n;
  }
  recordEq(cash);

  return {
    netPnlMicro: cash - START_CASH,
    maxDd,
    trades,
    rejected,
    rejectReasons,
    feesMicro,
    maxWeightReached,
    exposure: scoredBars > 0 ? exposedBars / scoredBars : 0,
    replies,
    acceptedKeys,
    fills: allFills,
  };
}

export function runScenario(
  barsBySeq: (RawBar | null)[],
  startMs: number,
  makeRunner: () => StrategyRunner,
  opts: { warmupBars?: number } = {},
): SimResult {
  const r1 = executeReplay(barsBySeq, startMs, makeRunner(), null, { feeMultiplier: 1, warmupBars: opts.warmupBars });
  const r2 = executeReplay(barsBySeq, startMs, null, r1.replies, {
    feeMultiplier: 2,
    clampOrders: r1.acceptedKeys,
    warmupBars: opts.warmupBars,
  });
  return {
    netPnlUsd: Number(r1.netPnlMicro) / 1e6,
    netPnlMicro: r1.netPnlMicro,
    pnl2xUsd: Number(r2.netPnlMicro) / 1e6,
    maxDd: r1.maxDd,
    trades: r1.trades,
    rejected: r1.rejected,
    rejectReasons: r1.rejectReasons,
    feesUsd: Number(r1.feesMicro) / 1e6,
    maxWeightReached: r1.maxWeightReached,
    exposure: r1.exposure,
    actionLogText: JSON.stringify(r1.replies),
    fills: r1.fills,
  };
}

// Baseline runners for apples-to-apples OOS comparison
function makeBuyAndHold(): StrategyRunner {
  let done = false;
  return {
    onHello() {},
    onBatch(state) {
      if (done || state.warmingUp) return [];
      if (state.close(SYMBOL) === null) return [];
      done = true;
      return [{ side: 'buy', symbol: SYMBOL, notional_quote_units: state.cash, max_slippage_bps: 10_000 }];
    },
  };
}

function makeEmaCross(): StrategyRunner {
  let eFast: number | null = null;
  let eSlow: number | null = null;
  let prevDiff = 0;
  return {
    onHello() {},
    onBatch(state, batch) {
      if (state.warmingUp || state.seq >= 1439) return [];
      const b = batch.bars[0];
      if (!b) return [];
      const c = Number(b.c);
      eFast = eFast === null ? c : (2 / 9) * c + (7 / 9) * eFast;
      eSlow = eSlow === null ? c : (2 / 22) * c + (20 / 22) * eSlow;
      const diff = eFast - eSlow;
      const held = state.positions.get(SYMBOL);
      const orders: { side: 'buy' | 'sell'; symbol: string; notional_quote_units?: bigint; qty?: bigint; max_slippage_bps: number }[] = [];
      if (prevDiff <= 0 && diff > 0 && !held && state.cash >= MIN_NOTIONAL) {
        orders.push({ side: 'buy', symbol: SYMBOL, notional_quote_units: state.cash, max_slippage_bps: 200 });
      } else if (prevDiff >= 0 && diff < 0 && held && held.qty > 0n) {
        orders.push({ side: 'sell', symbol: SYMBOL, qty: held.qty, max_slippage_bps: 200 });
      }
      prevDiff = diff;
      return orders;
    },
  };
}

// Deterministic PRNG (Mulberry32 + Box-Muller)
function makeRng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function makeNormal(rng: () => number): () => number {
  let spare: number | null = null;
  return () => {
    if (spare !== null) {
      const v = spare;
      spare = null;
      return v;
    }
    const u1 = Math.max(1e-12, rng());
    const u2 = rng();
    const r = Math.sqrt(-2 * Math.log(u1));
    spare = r * Math.sin(2 * Math.PI * u2);
    return r * Math.cos(2 * Math.PI * u2);
  };
}

function buildSyntheticSeries(
  seed: number,
  nBars: number,
  driftFn: (i: number, price: number, startPrice: number) => number,
  opts: {
    startPrice?: number;
    baseVol?: number;
    volCluster?: number;
    depthMeanUsd?: number;
    depthVol?: number;
    flatProb?: number;
    jumpProb?: number;
    jumpMean?: number;
    jumpStd?: number;
    wickProb?: number;
  } = {},
): RawBar[] {
  const rng = makeRng(seed);
  const randn = makeNormal(rng);
  const startMs = 1_800_000_000_000;
  const startPrice = opts.startPrice ?? 60_000;
  const baseVol = opts.baseVol ?? 0.00075;
  const volCluster = opts.volCluster ?? 0.12;
  const depthMeanUsd = opts.depthMeanUsd ?? 900_000;
  const depthVol = opts.depthVol ?? 0.20;
  const flatProb = opts.flatProb ?? 0.09;
  const jumpProb = opts.jumpProb ?? 0.0;
  const jumpMean = opts.jumpMean ?? -0.012;
  const jumpStd = opts.jumpStd ?? 0.004;
  const wickProb = opts.wickProb ?? 0.015;

  let price = startPrice;
  let sigma = baseVol;
  let depth = depthMeanUsd;
  const out: RawBar[] = [];

  for (let i = 0; i < nBars; i++) {
    const t = startMs + (i + 1) * 60_000;
    const isFlat = rng() < flatProb;
    // c -> next o small gap
    const gap = isFlat ? 0 : randn() * sigma * 0.25;
    const oPrice = Math.max(1000, price * Math.exp(gap));

    let ret = 0;
    if (!isFlat) {
      const drift = driftFn(i, oPrice, startPrice);
      const shock = randn() * sigma;
      let jump = 0;
      if (jumpProb > 0 && rng() < jumpProb) {
        jump = jumpMean + randn() * jumpStd;
      }
      ret = drift + shock + jump;
      // GARCH-like vol clustering
      const targetVar = baseVol * baseVol;
      const newVar = (1 - volCluster) * sigma * sigma + volCluster * (0.5 * targetVar + 0.5 * Math.min(ret * ret, 16 * targetVar));
      sigma = Math.max(0.0003, Math.min(0.0045, Math.sqrt(newVar)));
    }

    const cPrice = Math.max(1000, oPrice * Math.exp(ret));
    let hPrice = Math.max(oPrice, cPrice);
    let lPrice = Math.min(oPrice, cPrice);
    if (!isFlat) {
      const extraHi = Math.abs(randn()) * sigma * 0.6;
      const extraLo = Math.abs(randn()) * sigma * 0.6;
      hPrice *= Math.exp(extraHi);
      lPrice *= Math.exp(-extraLo);
      if (rng() < wickProb) {
        const w = (0.0015 + rng() * 0.0045);
        if (rng() < 0.5) hPrice *= Math.exp(w);
        else lPrice *= Math.exp(-w);
      }
    }

    // Mean-reverting pool depth (dips on big down moves)
    depth = depth * 0.96 + depthMeanUsd * 0.04 + randn() * depthMeanUsd * depthVol * 0.08;
    if (ret < -0.004) depth *= 0.85;
    depth = Math.max(150_000, Math.min(2_500_000, depth));
    const oDep = BigInt(Math.round(depth * 1e6));
    const cDep = BigInt(Math.round(depth * (0.97 + rng() * 0.06) * 1e6));

    const toP = (p: number) => BigInt(Math.max(100, Math.round(p * 1e5))).toString();
    const oS = toP(oPrice);
    const cS = toP(cPrice);
    const hS = BigInt(Math.max(Number(toP(hPrice)), Number(oS), Number(cS))).toString();
    const lS = BigInt(Math.min(Number(toP(lPrice)), Number(oS), Number(cS))).toString();

    out.push({ t, o: oS, h: hS, l: lS, c: cS, v: null, o_depth: [oDep.toString()], c_depth: [cDep.toString()] });
    price = cPrice;
  }
  return out;
}

export function loadDevBars(barsPath: string): RawBar[] {
  const buf = fs.readFileSync(barsPath);
  const text = barsPath.endsWith('.gz') ? zlib.gunzipSync(buf).toString('utf8') : buf.toString('utf8');
  return text.trim().split('\n').map((l) => JSON.parse(l) as RawBar);
}

function transformRealBars(
  devBars: RawBar[],
  mode: 'bootstrap' | 'invert' | 'reverse' | 'inv_rev',
  seed: number,
  volScale = 1.0,
  extraDriftPerBar = 0,
  depthScale = 1.0,
): RawBar[] {
  const n = devBars.length;
  const rng = makeRng(seed);
  // Extract exact bar-by-bar relative moves from devBars
  const moves: { gap: number; oc: number; hiOff: number; loOff: number; oDep: number; cDep: number }[] = [];
  for (let i = 0; i < n; i++) {
    const b = devBars[i]!;
    const o = Number(b.o);
    const h = Number(b.h);
    const l = Number(b.l);
    const c = Number(b.c);
    const prevC = i > 0 ? Number(devBars[i - 1]!.c) : o;
    moves.push({
      gap: Math.log(o / prevC),
      oc: Math.log(c / o),
      hiOff: Math.log(h / Math.max(o, c)),
      loOff: Math.log(Math.min(o, c) / l),
      oDep: Number(b.o_depth[0]),
      cDep: Number(b.c_depth[0]),
    });
  }

  let seqMoves: typeof moves = [];
  if (mode === 'bootstrap') {
    while (seqMoves.length < n) {
      const start = Math.floor(rng() * n);
      const len = 30 + Math.floor(rng() * 90);
      for (let k = 0; k < len && seqMoves.length < n; k++) {
        seqMoves.push(moves[(start + k) % n]!);
      }
    }
  } else if (mode === 'invert') {
    seqMoves = moves.map((m) => ({
      gap: -m.gap,
      oc: -m.oc,
      hiOff: m.loOff,
      loOff: m.hiOff,
      oDep: m.oDep,
      cDep: m.cDep,
    }));
  } else if (mode === 'reverse') {
    seqMoves = [...moves].reverse();
  } else {
    seqMoves = [...moves].reverse().map((m) => ({
      gap: -m.gap,
      oc: -m.oc,
      hiOff: m.loOff,
      loOff: m.hiOff,
      oDep: m.oDep,
      cDep: m.cDep,
    }));
  }

  const startMs = 1_800_000_000_000;
  let price = 60_000;
  const out: RawBar[] = [];
  for (let i = 0; i < n; i++) {
    const m = seqMoves[i]!;
    const o = Math.max(1000, price * Math.exp(m.gap * volScale));
    const c = Math.max(1000, o * Math.exp(m.oc * volScale + extraDriftPerBar));
    const h = Math.max(o, c) * Math.exp(m.hiOff * volScale);
    const l = Math.min(o, c) * Math.exp(-m.loOff * volScale);
    const oD = BigInt(Math.max(100_000_000_000, Math.round(m.oDep * depthScale)));
    const cD = BigInt(Math.max(100_000_000_000, Math.round(m.cDep * depthScale)));
    const oS = BigInt(Math.round(o * 1e5)).toString();
    const cS = BigInt(Math.round(c * 1e5)).toString();
    const hS = BigInt(Math.max(Math.round(h * 1e5), Number(oS), Number(cS))).toString();
    const lS = BigInt(Math.min(Math.round(l * 1e5), Number(oS), Number(cS))).toString();
    out.push({
      t: startMs + (i + 1) * 60_000,
      o: oS,
      h: hS,
      l: lS,
      c: cS,
      v: null,
      o_depth: [oD.toString()],
      c_depth: [cD.toString()],
    });
    price = c;
  }
  return out;
}

interface Scenario {
  id: string;
  regime: string;
  bars: RawBar[];
}

export function generate220Scenarios(devBars: RawBar[]): Scenario[] {
  const scenarios: Scenario[] = [];
  const N = 1440;

  // 1. Steady Bull (25)
  for (let k = 0; k < 25; k++) {
    const totalRet = 0.025 + (k / 24) * 0.065; // +2.5% to +9.0%
    const vol = 0.00055 + ((k * 7) % 10) * 0.00010;
    const depth = 600_000 + ((k * 13) % 8) * 120_000;
    scenarios.push({
      id: `bull_${k}`,
      regime: '1_steady_bull',
      bars: buildSyntheticSeries(1000 + k, N, () => totalRet / N, { baseVol: vol, depthMeanUsd: depth }),
    });
  }

  // 2. Relentless Bear + dead-cat bounces (25)
  for (let k = 0; k < 25; k++) {
    const totalRet = -(0.025 + (k / 24) * 0.085); // -2.5% to -11.0%
    const vol = 0.00070 + ((k * 5) % 10) * 0.00011;
    const bounceStart = 300 + (k % 5) * 180;
    scenarios.push({
      id: `bear_${k}`,
      regime: '2_bear_crash',
      bars: buildSyntheticSeries(
        2000 + k,
        N,
        (i) => (i >= bounceStart && i < bounceStart + 45 ? 0.00018 : totalRet / N),
        { baseVol: vol, depthMeanUsd: 750_000 },
      ),
    });
  }

  // 3. V-Reversals (25)
  for (let k = 0; k < 25; k++) {
    const turn = 240 + (k % 5) * 140; // turns between hr 4 and hr 13
    const dropRet = -(0.015 + ((k * 3) % 7) * 0.005);
    const rallyRet = 0.035 + ((k * 5) % 8) * 0.007;
    const vol = 0.00065 + (k % 6) * 0.00012;
    scenarios.push({
      id: `vrev_${k}`,
      regime: '3_v_reversal',
      bars: buildSyntheticSeries(
        3000 + k,
        N,
        (i) => (i < turn ? dropRet / turn : rallyRet / (N - turn)),
        { baseVol: vol, depthMeanUsd: 800_000 },
      ),
    });
  }

  // 4. Inverted-V Bull Traps (25)
  for (let k = 0; k < 25; k++) {
    const turn = 240 + (k % 5) * 140;
    const rallyRet = 0.022 + ((k * 3) % 7) * 0.006;
    const crashRet = -(0.032 + ((k * 5) % 8) * 0.007);
    const vol = 0.00065 + (k % 6) * 0.00012;
    scenarios.push({
      id: `invv_${k}`,
      regime: '4_inv_v_trap',
      bars: buildSyntheticSeries(
        4000 + k,
        N,
        (i) => (i < turn ? rallyRet / turn : crashRet / (N - turn)),
        { baseVol: vol, depthMeanUsd: 800_000 },
      ),
    });
  }

  // 5. Sideways Mean-Reverting Chop (25)
  for (let k = 0; k < 25; k++) {
    const kappa = 0.008 + (k % 5) * 0.004;
    const vol = 0.00060 + (k % 7) * 0.00012;
    const waveAmp = 0.00004 * (k % 4);
    const wavePeriod = 180 + (k % 4) * 90;
    scenarios.push({
      id: `chop_${k}`,
      regime: '5_sideways_chop',
      bars: buildSyntheticSeries(
        5000 + k,
        N,
        (i, p, p0) => -kappa * Math.log(p / p0) + waveAmp * Math.sin((2 * Math.PI * i) / wavePeriod),
        { baseVol: vol, depthMeanUsd: 900_000 },
      ),
    });
  }

  // 6. High-Vol Jump Diffusion / Flash Crash Mix (20)
  for (let k = 0; k < 20; k++) {
    const baseDrift = ((k % 5) - 2) * 0.015 / N;
    scenarios.push({
      id: `jump_${k}`,
      regime: '6_flash_jump',
      bars: buildSyntheticSeries(6000 + k, N, () => baseDrift, {
        baseVol: 0.0011 + (k % 4) * 0.0002,
        depthMeanUsd: 650_000,
        jumpProb: 0.003,
        jumpMean: k % 2 === 0 ? -0.014 : -0.009,
        jumpStd: 0.005,
        wickProb: 0.04,
      }),
    });
  }

  // 7. Thin-Depth Liquidity Shocks (15)
  for (let k = 0; k < 15; k++) {
    const mode = k % 3;
    const drift = mode === 0 ? 0.045 / N : mode === 1 ? -0.040 / N : 0;
    scenarios.push({
      id: `thin_${k}`,
      regime: '7_thin_depth',
      bars: buildSyntheticSeries(
        7000 + k,
        N,
        (i, p, p0) => (mode === 2 ? -0.01 * Math.log(p / p0) : drift),
        { baseVol: 0.00080, depthMeanUsd: 320_000 + (k % 5) * 45_000, depthVol: 0.35 },
      ),
    });
  }

  // 8. Real-Data Block-Bootstrapped Unseen Days (30)
  for (let k = 0; k < 30; k++) {
    const extraDrift = (((k % 6) - 2.5) * 0.014) / N;
    const volScale = 0.75 + (k % 5) * 0.20;
    const depthScale = 0.65 + (k % 4) * 0.25;
    scenarios.push({
      id: `boot_${k}`,
      regime: '8_real_bootstrap',
      bars: transformRealBars(devBars, 'bootstrap', 8000 + k, volScale, extraDrift, depthScale),
    });
  }

  // 9. Real-Data Sign-Inverted & Time-Reversed Variants (30)
  const modes: ('invert' | 'reverse' | 'inv_rev')[] = ['invert', 'reverse', 'inv_rev'];
  for (let k = 0; k < 30; k++) {
    const m = modes[k % 3]!;
    const volScale = 0.6 + Math.floor(k / 3) * 0.14;
    const extraDrift = (((k % 5) - 2) * 0.008) / N;
    scenarios.push({
      id: `xform_${k}_${m}`,
      regime: '9_real_transformed',
      bars: transformRealBars(devBars, m, 9000 + k, volScale, extraDrift, 0.85),
    });
  }

  return scenarios;
}

function runTortureTests(devBars: RawBar[], cfg: Partial<EngineConfig> = {}): boolean {
  console.log('\n=== ADVERSARIAL PROTOCOL & EDGE-CASE TORTURE TESTS ===');
  let allPass = true;
  const assert = (name: string, cond: boolean, detail: string) => {
    const tag = cond ? 'PASS' : 'FAIL';
    console.log(`  [${tag}] ${name}: ${detail}`);
    if (!cond) allPass = false;
  };

  // T1: c_depth: ["0"] mid-session & during exit (zero BigInt divide-by-zero!)
  {
    const bars: (RawBar | null)[] = devBars.map((b, i) =>
      i >= 250 && i <= 265 || i >= 1130 && i <= 1140
        ? { ...b, c_depth: ['0'], o_depth: ['0'] }
        : { ...b },
    );
    const res = runScenario(bars, 1796061600000, () => new KcsseStrategy(cfg));
    assert('T1 zero-depth c_depth:["0"] survival', res.trades >= 1 && res.rejected === 0, `trades=${res.trades}, rej=${res.rejected}, pnl=$${res.netPnlUsd.toFixed(2)}`);
  }

  // T2: Relentless -8% bear crash with 25 missing bars INCLUDING probe bars 1400..1437 -> must retry probe cleanly!
  {
    const startMs = 1_800_000_000_000;
    const rng = makeRng(42420);
    const randn = makeNormal(rng);
    let p = 60_000;
    const bear: RawBar[] = Array.from({ length: 1440 }, (_, i) => {
      const o = p;
      const ret = -0.085 / 1440 + randn() * 0.00045;
      const c = Math.max(10_000, o * Math.exp(ret));
      const h = Math.max(o, c) * 1.0002;
      const l = Math.min(o, c) * 0.9998;
      p = c;
      return {
        t: startMs + (i + 1) * 60_000,
        o: Math.round(o * 1e5).toString(),
        h: Math.round(h * 1e5).toString(),
        l: Math.round(l * 1e5).toString(),
        c: Math.round(c * 1e5).toString(),
        v: null,
        o_depth: ['750000000000'],
        c_depth: ['750000000000'],
      };
    });
    // 25 missing bars strategically placed right on probe trigger, buy fill bar (1401), and sell fill bar (1409)
    const gapSet = new Set([0, 1, 100, 101, 500, 501, 900, 1399, 1401, 1402, 1403, 1404, 1409, 1410, 1411, 1414, 1415, 1420, 1421, 1425, 1428, 1430, 1433, 1435, 1437]);
    const bars: (RawBar | null)[] = bear.map((b, i) => (gapSet.has(i) ? null : b));
    const res = runScenario(bars, startMs, () => new KcsseStrategy(cfg));
    const nonGapRej = res.rejected - (res.rejectReasons.no_bar ?? 0);
    assert(
      'T2 25 missing bars + relentless -8% bear probe retry (buy & sell no_bar recovery)',
      res.trades === 2 && res.maxDd <= 0.01 && res.netPnlUsd > -0.10 && nonGapRej === 0,
      `trades=${res.trades}, pnl=$${res.netPnlUsd.toFixed(4)}, dd=${(res.maxDd * 100).toFixed(3)}%, rej=${res.rejected} (${JSON.stringify(res.rejectReasons)})`,
    );
  }

  // T3: Dead-flat day (price constant all 1,440 bars)
  {
    const startMs = 1_800_000_000_000;
    const flat: RawBar[] = Array.from({ length: 1440 }, (_, i) => ({
      t: startMs + (i + 1) * 60_000,
      o: '6000000000',
      h: '6000000000',
      l: '6000000000',
      c: '6000000000',
      v: null,
      o_depth: ['900000000000'],
      c_depth: ['900000000000'],
    }));
    const res = runScenario(flat, startMs, () => new KcsseStrategy(cfg));
    assert(
      'T3 dead-flat market probe guarantee',
      res.trades >= 2 && res.rejected === 0 && res.netPnlUsd > -0.05,
      `trades=${res.trades}, rej=${res.rejected}, pnl=$${res.netPnlUsd.toFixed(5)}`,
    );
  }

  // T4: -1.5% 1-minute flash crash while fully long (must trigger emergency exit with 0 max_slippage rejects!)
  {
    const bull = buildSyntheticSeries(7777, 1440, (i) => (i < 500 ? 0.04 / 500 : -0.05 / 940), { baseVol: 0.0006 });
    // Inject sudden -1.5% 1-bar crash at bar 500 and -1.0% gap on bar 501 open!
    const b499c = Number(bull[499]!.c);
    const crashC = Math.round(b499c * 0.9845);
    bull[500] = { ...bull[500]!, l: crashC.toString(), c: crashC.toString() };
    const nextO = Math.round(crashC * 0.990); // extra -1.0% gap down on fill open!
    bull[501] = { ...bull[501]!, o: nextO.toString(), l: Math.min(nextO, Number(bull[501]!.l)).toString(), c: nextO.toString() };
    for (let i = 502; i < 1440; i++) {
      const ratio = nextO / Number(bull[501]!.o);
      // Scale remaining prices smoothly downward
      const factor = 0.975;
      bull[i] = {
        ...bull[i]!,
        o: Math.round(Number(bull[i]!.o) * factor * ratio).toString(),
        h: Math.round(Number(bull[i]!.h) * factor * ratio).toString(),
        l: Math.round(Number(bull[i]!.l) * factor * ratio).toString(),
        c: Math.round(Number(bull[i]!.c) * factor * ratio).toString(),
      };
    }
    const res = runScenario(bull, 1_800_000_000_000, () => new KcsseStrategy(cfg));
    const slipRej = res.rejectReasons.max_slippage ?? 0;
    assert(
      'T4 -1.5% 1m flash crash + -1.0% open gap emergency exit',
      slipRej === 0 && res.maxDd < 0.08,
      `slipRej=${slipRej}, totalRej=${res.rejected}, dd=${(res.maxDd * 100).toFixed(2)}%, pnl=$${res.netPnlUsd.toFixed(2)}`,
    );
  }

  // T5: Thin $400k depth steady +5% bull trend -> must reach >= 95% weight cleanly & beat lump-sum B&H!
  {
    const thinBull = buildSyntheticSeries(5555, 1440, () => 0.055 / 1440, { baseVol: 0.00055, depthMeanUsd: 400_000, depthVol: 0.05 });
    const res = runScenario(thinBull, 1_800_000_000_000, () => new KcsseStrategy(cfg));
    const bah = runScenario(thinBull, 1_800_000_000_000, makeBuyAndHold);
    assert(
      'T5 thin $400k depth bull build >= 95% weight',
      res.maxWeightReached >= 0.95 && res.rejected === 0 && res.netPnlUsd > 0,
      `maxW=${(res.maxWeightReached * 100).toFixed(2)}%, pnl=$${res.netPnlUsd.toFixed(2)} (B&H=$${bah.netPnlUsd.toFixed(2)}), rej=${res.rejected}`,
    );
  }

  // T6: Warm-up bars (60 warmup + 1440 scored = 1500 total) -> 0 warmup rejects
  {
    const warmBars = buildSyntheticSeries(6666, 1500, () => 0.03 / 1500, { baseVol: 0.0007 });
    const res = runScenario(warmBars, 1_800_000_000_000, () => new KcsseStrategy(cfg), { warmupBars: 60 });
    assert(
      'T6 warmup_bars=60 zero warmup rejects',
      res.rejected === 0 && res.trades >= 1,
      `trades=${res.trades}, rej=${res.rejected}, pnl=$${res.netPnlUsd.toFixed(2)}`,
    );
  }

  // T7: Leading gap (first 20 bars missing) -> clean handling of close === null
  {
    const leadGap: (RawBar | null)[] = devBars.map((b, i) => (i < 20 ? null : b));
    const res = runScenario(leadGap, 1796061600000, () => new KcsseStrategy(cfg));
    assert(
      'T7 leading 20-bar gap',
      res.rejected === 0 && res.trades >= 1,
      `trades=${res.trades}, rej=${res.rejected}, pnl=$${res.netPnlUsd.toFixed(2)}`,
    );
  }

  // T8: Single-bar extreme outlier wicks (+1.8% up & -1.5% down, immediate revert) -> zero false entry around wicks!
  {
    const startMs = 1_800_000_000_000;
    const wickSeries: RawBar[] = Array.from({ length: 1440 }, (_, i) => {
      const baseP = 60_000 * Math.exp(-0.008 * (i / 1440));
      let cP = baseP;
      let hP = baseP;
      let lP = baseP;
      if (i === 301 || i === 650) {
        cP = baseP * 1.018;
        hP = baseP * 1.022;
      } else if (i === 480) {
        cP = baseP * 0.985;
        lP = baseP * 0.982;
      }
      return {
        t: startMs + (i + 1) * 60_000,
        o: Math.round(baseP * 1e5).toString(),
        h: Math.round(hP * 1e5).toString(),
        l: Math.round(lP * 1e5).toString(),
        c: Math.round(cP * 1e5).toString(),
        v: null,
        o_depth: ['900000000000'],
        c_depth: ['900000000000'],
      };
    });
    const res = runScenario(wickSeries, startMs, () => new KcsseStrategy(cfg));
    assert(
      'T8 single-bar +1.8%/-1.5% outlier wick de-wicked immunity',
      res.rejected === 0 && res.maxWeightReached < 0.01 && res.trades >= 2,
      `maxW=${(res.maxWeightReached * 100).toFixed(3)}%, trades=${res.trades}, pnl=$${res.netPnlUsd.toFixed(4)}`,
    );
  }

  // T9: Byte-identical 2-run determinism on dev dataset
  {
    const rA = runScenario(devBars, 1796061600000, () => new KcsseStrategy(cfg));
    const rB = runScenario(devBars, 1796061600000, () => new KcsseStrategy(cfg));
    assert(
      'T9 byte-identical 2-run determinism',
      rA.actionLogText === rB.actionLogText && rA.netPnlMicro === rB.netPnlMicro,
      `len=${rA.actionLogText.length}, micro=${rA.netPnlMicro}`,
    );
  }

  // T10: No after_end rejects on bar 1439 across full hold
  {
    const strongBull = buildSyntheticSeries(9999, 1440, () => 0.07 / 1440, { baseVol: 0.0005 });
    const res = runScenario(strongBull, 1_800_000_000_000, () => new KcsseStrategy(cfg));
    assert(
      'T10 clean EOD TWAP unwind (0 after_end rejects)',
      (res.rejectReasons.after_end ?? 0) === 0 && res.rejected === 0 && res.netPnlUsd > 40,
      `rej=${res.rejected}, pnl=$${res.netPnlUsd.toFixed(2)}, fees=$${res.feesUsd.toFixed(2)}`,
    );
  }

  // T11: bar.c === "0" mid-session -> 0 crashes, 0 NaN, 0 rejects
  {
    const startMs = devBars[0]!.t - 60_000;
    const zeroCloseBars: (RawBar | null)[] = devBars.map((b, i) =>
      i === 300 || i === 301 ? { ...b, c: '0', l: '0' } : { ...b },
    );
    let crashed = false;
    let res: SimResult | null = null;
    try {
      res = runScenario(zeroCloseBars, startMs, () => new KcsseStrategy(cfg));
    } catch {
      crashed = true;
    }
    assert(
      'T11 bar.c === "0" mid-session (0 crashes/NaN/rejects)',
      !crashed && res !== null && Number.isFinite(res.netPnlUsd) && res.rejected === 0 && res.trades >= 1,
      `crashed=${crashed}, rej=${res?.rejected}, trades=${res?.trades}, pnl=$${res?.netPnlUsd.toFixed(2)}`,
    );
  }

  // T12: Timestamp-shift invariance (+86_400_000 ms AND first_close_ms === 0 with bar-1 gap)
  {
    const startMs = devBars[0]!.t - 60_000;
    const shift = 86_400_000;
    const shiftedDev = devBars.map((b) => ({ ...b, t: b.t + shift }));
    const rOrig = runScenario(devBars, startMs, () => new KcsseStrategy(cfg));
    const rShift = runScenario(shiftedDev, startMs + shift, () => new KcsseStrategy(cfg));

    // Also test first_close_ms === 0 (startMs = -60_000) with bar 1 missing (dt = 2 from t=0 to t=120_000)
    const zeroBase: (RawBar | null)[] = devBars.map((b, i) =>
      i === 1 ? null : { ...b, t: i * 60_000 },
    );
    const shiftedBase: (RawBar | null)[] = devBars.map((b, i) =>
      i === 1 ? null : { ...b, t: i * 60_000 + shift },
    );
    const rZero = runScenario(zeroBase, -60_000, () => new KcsseStrategy(cfg));
    const rZeroShift = runScenario(shiftedBase, -60_000 + shift, () => new KcsseStrategy(cfg));
    assert(
      'T12 timestamp-shift (+86400s & first_close_ms===0 with gap) byte-identical',
      rOrig.actionLogText === rShift.actionLogText && rZero.actionLogText === rZeroShift.actionLogText,
      `devMatch=${rOrig.actionLogText === rShift.actionLogText}, zeroTMatch=${rZero.actionLogText === rZeroShift.actionLogText}`,
    );
  }

  // T13: Strict causality / prefix invariance (first 600 bars alone vs prefix 0..599 of 1440)
  {
    const startMs = devBars[0]!.t - 60_000;
    const fullRun = executeReplay(devBars, startMs, new KcsseStrategy(cfg), null);
    const prefixRun = executeReplay(devBars.slice(0, 600), startMs, new KcsseStrategy(cfg), null);
    // Replies 0..598 must match byte-for-byte (bar 599 is fine too since expectedBars=1440)
    const fullPrefix = JSON.stringify(fullRun.replies.slice(0, 600));
    const shortPrefix = JSON.stringify(prefixRun.replies);
    assert(
      'T13 prefix invariance (strict causality on bars 0..599)',
      fullPrefix === shortPrefix,
      `len=${shortPrefix.length}, match=${fullPrefix === shortPrefix}`,
    );
  }

  // T14: Emergency flash-crash exit hit by no_bar + max_slippage on retry must stay 'emergency' and liquidate 100%
  {
    const startMs = 1_800_000_000_000;
    const hello: Hello = {
      type: 'hello',
      protocol: 'agent-fun/bars-replay/v1',
      seed: '42',
      symbols: [{ symbol: SYMBOL, mint: MINT, price_scale: PRICE_SCALE, qty_scale: QTY_SCALE }],
      capital: { quote: 'USDC', quote_scale: QUOTE_SCALE, quote_units: START_CASH.toString() },
      bar_interval: '1m',
      first_close_ms: startMs + 60_000,
      caps: { max_open_positions: 1, max_orders_per_bar: 16, max_weight_bps: 10_000, shorts: false, leverage: false },
      fees: { fee_bps: 4, slippage_bps: 2, min_notional_quote_units: MIN_NOTIONAL.toString() },
      latency_bars: 1,
    };
    const st = new BarsState(hello);
    const strat = new KcsseStrategy(cfg);
    strat.onHello(st);

    // Feed 100 steady bars holding 0.015 BTC (~$900), then trigger a -2.5% flash crash on bar 100
    const heldQty = 1_500_000n; // 0.015 CBBTC
    let price = 60_000;
    const makeBatch = (seq: number, p: number | null, fills: Fill[], qtyHeld: bigint): Batch => {
      const t = startMs + (seq + 1) * 60_000;
      const pInt = p !== null ? BigInt(Math.round(p * 1e5)) : null;
      const posVal = qtyHeld > 0n && pInt !== null ? barsValue(qtyHeld, pInt) : 0n;
      const cash = 100_000_000n;
      const eq = cash + posVal;
      return {
        type: 'batch',
        seq,
        t,
        bars:
          pInt !== null
            ? [{ symbol: SYMBOL, t, o: pInt.toString(), h: pInt.toString(), l: pInt.toString(), c: pInt.toString(), v: null, o_depth: ['800000000000'], c_depth: ['800000000000'] }]
            : [],
        fills,
        account: {
          cash_quote_units: cash.toString(),
          positions: qtyHeld > 0n ? [{ symbol: SYMBOL, qty: qtyHeld.toString(), cost_quote_units: '900000000' }] : [],
          equity_quote_units: eq.toString(),
        },
      };
    };

    for (let i = 0; i < 100; i++) {
      price *= 1.0001;
      const b = makeBatch(i, price, [], heldQty);
      st.applyBatch(b);
      strat.onBatch(st, b);
    }

    // Bar 100: -2.5% 1-bar flash crash -> must enter 'emergency' and emit 100% sell
    const crashPrice = price * 0.975;
    const b100 = makeBatch(100, crashPrice, [], heldQty);
    st.applyBatch(b100);
    const o100 = st.toOrders(strat.onBatch(st, b100));
    st.recordOrders(o100);
    const urg100 = strat.getExitUrgency();

    // Bar 101: missing bar -> order from bar 100 rejected no_bar
    const rejNoBar: Fill = {
      client_id: o100[0]?.client_id ?? 'o1',
      symbol: SYMBOL,
      side: 'sell',
      status: 'rejected',
      reason: 'no_bar',
      decided_bar: b100.t,
      fill_bar: b100.t + 60_000,
      price: '0',
      qty: '0',
      notional_quote_units: '0',
      fee_quote_units: '0',
    };
    const b101 = makeBatch(101, null, [rejNoBar], heldQty);
    st.applyBatch(b101);
    const o101 = st.toOrders(strat.onBatch(st, b101));
    st.recordOrders(o101);
    const urg101 = strat.getExitUrgency();

    // Bar 102: mild -0.2% continuation (would only hit Chandelier 'urgent' if state machine downgraded!),
    // AND previous order rejected max_slippage -> MUST stay 'emergency' and emit 100% qty with escalated slippage!
    const rejSlip: Fill = {
      client_id: o101[0]?.client_id ?? 'o2',
      symbol: SYMBOL,
      side: 'sell',
      status: 'rejected',
      reason: 'max_slippage',
      decided_bar: b101.t,
      fill_bar: b101.t + 60_000,
      price: '0',
      qty: '0',
      notional_quote_units: '0',
      fee_quote_units: '0',
    };
    const b102 = makeBatch(102, crashPrice * 0.998, [rejSlip], heldQty);
    st.applyBatch(b102);
    const o102 = st.toOrders(strat.onBatch(st, b102));
    st.recordOrders(o102);
    const urg102 = strat.getExitUrgency();

    const full100 = o100.length === 1 && o100[0]!.side === 'sell' && o100[0]!.qty === heldQty.toString();
    const full101 = o101.length === 1 && o101[0]!.side === 'sell' && o101[0]!.qty === heldQty.toString();
    const full102 = o102.length === 1 && o102[0]!.side === 'sell' && o102[0]!.qty === heldQty.toString();
    const slipEscalated = o102.length === 1 && o100.length === 1 && o102[0]!.max_slippage_bps > o100[0]!.max_slippage_bps;
    assert(
      'T14 emergency exit survives no_bar + max_slippage without urgency downgrade',
      urg100 === 'emergency' && urg101 === 'emergency' && urg102 === 'emergency' && full100 && full101 && full102 && slipEscalated,
      `urg=[${urg100},${urg101},${urg102}], full=[${full100},${full101},${full102}], slip=${o100[0]?.max_slippage_bps}->${o102[0]?.max_slippage_bps}`,
    );
  }

  return allPass;
}

function main(): void {
  const barsPath = resolveBarsPath(process.argv);
  const devBars = loadDevBars(barsPath);
  const devRes = runScenario(devBars, 1796061600000, () => new KcsseStrategy());
  const devBah = runScenario(devBars, 1796061600000, makeBuyAndHold);
  console.log('=== DEV DATASET BIT-EXACT CHECK ===');
  console.log(
    `KCSSE:  PnL=$${devRes.netPnlUsd.toFixed(4)} (${devRes.netPnlMicro} micro) | 2x=$${devRes.pnl2xUsd.toFixed(4)} | DD=${(devRes.maxDd * 100).toFixed(3)}% | Trades=${devRes.trades} | Rej=${devRes.rejected} | Fees=$${devRes.feesUsd.toFixed(4)} | Exp=${(devRes.exposure * 100).toFixed(1)}% | MaxW=${(devRes.maxWeightReached * 100).toFixed(1)}%`,
  );
  console.log(
    `B&H:    PnL=$${devBah.netPnlUsd.toFixed(4)} (${devBah.netPnlMicro} micro) | 2x=$${devBah.pnl2xUsd.toFixed(4)} | DD=${(devBah.maxDd * 100).toFixed(3)}%`,
  );

  // Print dev trade log summary (round trips)
  if (process.argv.includes('--verbose')) {
    console.log('\nDev Fills (first 60):');
    for (const f of devRes.fills.slice(0, 60)) {
      const barIdx = Math.round((f.fill_bar - 1796061600000) / 60_000) - 1;
      console.log(
        `  bar=${String(barIdx).padStart(4)} ${f.side.padEnd(4)} ${f.status} notional=$${(Number(f.notional_quote_units) / 1e6).toFixed(2)} price=$${(Number(f.price) / 1e5).toFixed(2)}`,
      );
    }
  }

  const scenarios = generate220Scenarios(devBars);
  const byRegime = new Map<
    string,
    {
      n: number;
      pnl: number[];
      pnl2x: number[];
      bah: number[];
      ema: number[];
      dd: number[];
      trades: number[];
      rej: number;
      zeroTrades: number;
      ddViol: number;
      beatsBah: number;
    }
  >();

  let totalRej = 0;
  let totalZeroTrades = 0;
  let totalDdViol = 0;
  const allPnl: number[] = [];
  const allPnl2x: number[] = [];
  const allBah: number[] = [];
  const allEma: number[] = [];
  const allDd: number[] = [];

  const diagIdx = process.argv.indexOf('--diag');
  const diagRegime = diagIdx >= 0 ? process.argv[diagIdx + 1] : null;

  for (const sc of scenarios) {
    const startMs = sc.bars[0]!.t - 60_000;
    const r = runScenario(sc.bars, startMs, () => new KcsseStrategy());
    const b = runScenario(sc.bars, startMs, makeBuyAndHold);
    const e = runScenario(sc.bars, startMs, makeEmaCross);

    if (diagRegime && sc.regime.includes(diagRegime)) {
      const buys = r.fills.filter((f) => f.status === 'filled' && f.side === 'buy').length;
      const sells = r.fills.filter((f) => f.status === 'filled' && f.side === 'sell').length;
      const firstBar = r.fills.length > 0 ? Math.round((r.fills[0]!.fill_bar - startMs) / 60_000) - 1 : -1;
      console.log(
        `  [DIAG] ${sc.id.padEnd(14)} pnl=$${r.netPnlUsd.toFixed(2).padStart(7)} bh=$${b.netPnlUsd.toFixed(2).padStart(7)} dd=${(r.maxDd * 100).toFixed(1)}% exp=${(r.exposure * 100).toFixed(0)}% trd=${String(r.trades).padStart(2)} (B${buys}/S${sells}) firstBar=${firstBar}`,
      );
    }

    let g = byRegime.get(sc.regime);
    if (!g) {
      g = { n: 0, pnl: [], pnl2x: [], bah: [], ema: [], dd: [], trades: [], rej: 0, zeroTrades: 0, ddViol: 0, beatsBah: 0 };
      byRegime.set(sc.regime, g);
    }
    g.n++;
    g.pnl.push(r.netPnlUsd);
    g.pnl2x.push(r.pnl2xUsd);
    g.bah.push(b.netPnlUsd);
    g.ema.push(e.netPnlUsd);
    g.dd.push(r.maxDd);
    g.trades.push(r.trades);
    g.rej += r.rejected;
    if (r.trades < 1) { g.zeroTrades++; totalZeroTrades++; }
    if (r.maxDd > 0.25) { g.ddViol++; totalDdViol++; }
    if (r.netPnlUsd > b.netPnlUsd) g.beatsBah++;
    totalRej += r.rejected;
    allPnl.push(r.netPnlUsd);
    allPnl2x.push(r.pnl2xUsd);
    allBah.push(b.netPnlUsd);
    allEma.push(e.netPnlUsd);
    allDd.push(r.maxDd);
  }

  const avg = (a: number[]) => a.reduce((x, y) => x + y, 0) / a.length;
  const med = (a: number[]) => {
    const s = [...a].sort((x, y) => x - y);
    return s[Math.floor(s.length / 2)]!;
  };
  const pct = (a: number[], p: number) => {
    const s = [...a].sort((x, y) => x - y);
    return s[Math.min(s.length - 1, Math.floor(s.length * p))]!;
  };

  console.log(`\n=== 220-SCENARIO BLIND OOS BREAKDOWN (1x & 2x FEES) ===`);
  console.log(
    'Regime'.padEnd(20),
    'N'.padStart(3),
    'Mean1x'.padStart(9),
    'Med1x'.padStart(9),
    'Mean2x'.padStart(9),
    'B&H'.padStart(9),
    'Alpha'.padStart(9),
    'EMA'.padStart(9),
    'BeatBH'.padStart(7),
    'MaxDD'.padStart(7),
    'Trd'.padStart(5),
    'Rej'.padStart(4),
  );
  for (const [reg, g] of [...byRegime.entries()].sort((a, b) => a[0].localeCompare(b[0]))) {
    const m1 = avg(g.pnl);
    const md1 = med(g.pnl);
    const m2 = avg(g.pnl2x);
    const mb = avg(g.bah);
    const me = avg(g.ema);
    console.log(
      reg.padEnd(20),
      String(g.n).padStart(3),
      `$${m1.toFixed(2)}`.padStart(9),
      `$${md1.toFixed(2)}`.padStart(9),
      `$${m2.toFixed(2)}`.padStart(9),
      `$${mb.toFixed(2)}`.padStart(9),
      `${m1 - mb >= 0 ? '+' : ''}$${(m1 - mb).toFixed(2)}`.padStart(9),
      `$${me.toFixed(2)}`.padStart(9),
      `${Math.round((g.beatsBah / g.n) * 100)}%`.padStart(7),
      `${(Math.max(...g.dd) * 100).toFixed(1)}%`.padStart(7),
      `${avg(g.trades).toFixed(1)}`.padStart(5),
      String(g.rej).padStart(4),
    );
  }

  const totMean1x = avg(allPnl);
  const totMean2x = avg(allPnl2x);
  const totBah = avg(allBah);
  const totEma = avg(allEma);
  const beatBahAll = allPnl.filter((v, i) => v > allBah[i]!).length;
  console.log('-'.repeat(112));
  console.log(
    'OVERALL (220 OOS)'.padEnd(20),
    String(scenarios.length).padStart(3),
    `$${totMean1x.toFixed(2)}`.padStart(9),
    `$${med(allPnl).toFixed(2)}`.padStart(9),
    `$${totMean2x.toFixed(2)}`.padStart(9),
    `$${totBah.toFixed(2)}`.padStart(9),
    `${totMean1x - totBah >= 0 ? '+' : ''}$${(totMean1x - totBah).toFixed(2)}`.padStart(9),
    `$${totEma.toFixed(2)}`.padStart(9),
    `${Math.round((beatBahAll / scenarios.length) * 100)}%`.padStart(7),
    `${(Math.max(...allDd) * 100).toFixed(1)}%`.padStart(7),
    ' '.padStart(5),
    String(totalRej).padStart(4),
  );
  console.log(
    `Dist: p05=$${pct(allPnl, 0.05).toFixed(2)}, p25=$${pct(allPnl, 0.25).toFixed(2)}, p50=$${pct(allPnl, 0.5).toFixed(2)}, p75=$${pct(allPnl, 0.75).toFixed(2)}, p95=$${pct(allPnl, 0.95).toFixed(2)} | ZeroTrades=${totalZeroTrades}/${scenarios.length} | DD>25%=${totalDdViol}/${scenarios.length} | Rej=${totalRej}/${scenarios.length}`,
  );

  const tortureOk = runTortureTests(devBars);
  if (!tortureOk || totalZeroTrades > 0 || totalDdViol > 0) {
    process.exitCode = 1;
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  main();
}
