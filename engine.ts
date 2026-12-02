// Kalman-Chandelier Structural State-Space Engine (KCSSE v8)
// 100% original causal 1m cbBTC/USDC Orca Whirlpool strategy & depth-optimal execution engine.
// Pure erasable TypeScript for Node 22; zero external dependencies; fully deterministic.

import {
  BPS,
  USDC_RAW,
  type Bar,
  type BarsState,
  type Batch,
  type BuyInput,
  type OrderInput,
  type SellInput,
} from './vendor/makefun-bars.ts';

export interface EngineConfig {
  readonly expectedBars: number;
  readonly noNewEntryBar: number;
  readonly eodUnwindStartBar: number;
  readonly probeStartBar: number;
  readonly probeHoldBars: number;
  readonly probeNotionalQuoteUnits: bigint;
  readonly minWarmupBars: number;
  readonly fullWeightBps: number;
  readonly probeWeightBps: number;
  readonly normalImpactBudgetBps: number;
  readonly urgentImpactBudgetBps: number;
  readonly minHoldBarsForRegimeExit: number;
  // Asymmetric convexity Chandelier stops: tighter on unproven entries, wider on working trends, ratcheting on big gains
  readonly initTrailSigmaMult: number;
  readonly initTrailMinDist: number;
  readonly initTrailMaxDist: number;
  readonly trendTrailSigmaMult: number;
  readonly trendTrailMinDist: number;
  readonly trendTrailMaxDist: number;
  readonly lockTrailSigmaMult: number;
  readonly lockTrailMinDist: number;
  readonly lockTrailMaxDist: number;
  readonly hardStopSigmaMult: number;
  readonly hardStopMinDist: number;
  readonly hardStopMaxDist: number;
  readonly maxSessionDdFrac: number;
  // Entry & exit thresholds (scale-invariant z-scores & normalized efficiency)
  readonly enterSpreadZ: number;
  readonly enterDriftScore: number;
  readonly fullConvictionDriftScore: number;
  readonly fullConvictionNormEr: number;
  readonly scaleUpDriftScore: number;
  readonly scaleUpGain: number;
  readonly enterT45: number;
  readonly enterT120: number;
  readonly enterStructZ: number;
  readonly enterFastZ: number;
  readonly enterDonchPos: number;
  readonly enterNormEr: number;
  readonly vRevSpreadZ: number;
  readonly vRevT45: number;
  readonly vRevT120: number;
  readonly vRevFastZ: number;
  readonly vRevDonch240Pos: number;
  readonly exitSpreadZ: number;
  readonly exitT45: number;
  readonly maxBlowoffZ: number;
  readonly cooldownNormalBars: number;
  readonly cooldownStopBars: number;
  readonly cooldownCrashBars: number;
}

export const DEFAULT_CONFIG: EngineConfig = {
  expectedBars: 1440,
  noNewEntryBar: 1350,
  eodUnwindStartBar: 1425,
  probeStartBar: 1400,
  probeHoldBars: 3,
  probeNotionalQuoteUnits: 1_500_000n, // $1.50 USDC (> $1.00 min_notional)
  minWarmupBars: 50,
  fullWeightBps: 9980,
  probeWeightBps: 6000,
  normalImpactBudgetBps: 3,
  urgentImpactBudgetBps: 8,
  minHoldBarsForRegimeExit: 50,
  initTrailSigmaMult: 17.5,
  initTrailMinDist: 0.0140,
  initTrailMaxDist: 0.0300,
  trendTrailSigmaMult: 23.5,
  trendTrailMinDist: 0.0180,
  trendTrailMaxDist: 0.0430,
  lockTrailSigmaMult: 15.0,
  lockTrailMinDist: 0.0135,
  lockTrailMaxDist: 0.0300,
  hardStopSigmaMult: 18.0,
  hardStopMinDist: 0.0145,
  hardStopMaxDist: 0.0310,
  maxSessionDdFrac: 0.12,
  enterSpreadZ: 0.20,
  enterDriftScore: 1.45,
  fullConvictionDriftScore: 1.65,
  fullConvictionNormEr: 1.65,
  scaleUpDriftScore: 1.45,
  scaleUpGain: 0.0045,
  enterT45: 0.85,
  enterT120: 0.90,
  enterStructZ: 1.20,
  enterFastZ: 0.75,
  enterDonchPos: 0.68,
  enterNormEr: 1.45,
  vRevSpreadZ: 0.40,
  vRevT45: 1.50,
  vRevT120: 0.95,
  vRevFastZ: 1.35,
  vRevDonch240Pos: 0.55,
  exitSpreadZ: -0.40,
  exitT45: -1.05,
  maxBlowoffZ: 2.6,
  cooldownNormalBars: 30,
  cooldownStopBars: 40,
  cooldownCrashBars: 65,
};

interface KalmanParams {
  readonly phi: number;
  readonly qLevelMul: number;
  readonly qVelMul: number;
  readonly rMul: number;
  readonly huberK: number;
  readonly initVelStd: number;
}

interface KalmanState {
  initialized: boolean;
  level: number;
  vel: number;
  p00: number;
  p01: number;
  p11: number;
}

// Fast Tactical Kalman (~46-minute velocity half-life): tracks intraday turning points
const FAST_KF_PARAMS: KalmanParams = {
  phi: 0.985,
  qLevelMul: 0.15,
  qVelMul: 0.0010,
  rMul: 3.0,
  huberK: 2.5,
  initVelStd: 0.00025,
};

// Structural Regime Kalman (~173-minute / 3-hour velocity half-life): tracks macro 24h drift
const STRUCT_KF_PARAMS: KalmanParams = {
  phi: 0.996,
  qLevelMul: 0.06,
  qVelMul: 0.00008,
  rMul: 6.0,
  huberK: 2.5,
  initVelStd: 0.00015,
};

const SIGMA_PRIOR = 0.00075; // 7.5 bps / 1m bar
const SIGMA_MIN = 0.00035;   // 3.5 bps / 1m bar
const SIGMA_MAX = 0.0060;    // 60 bps / 1m bar
const PARKINSON_DENOM = 2 * Math.sqrt(Math.LN2);
const HISTORY_CAP = 260;
const SQRT_15 = Math.sqrt(15);
const SQRT_45 = Math.sqrt(45);

export type ExitUrgency = 'none' | 'normal' | 'urgent' | 'emergency';
type ProbePhase = 'idle' | 'buy_sent' | 'holding' | 'sell_sent' | 'done';

const EXIT_URGENCY_RANK: Record<ExitUrgency, number> = {
  none: 0,
  normal: 1,
  urgent: 2,
  emergency: 3,
};

function clamp(x: number, lo: number, hi: number): number {
  return x < lo ? lo : x > hi ? hi : x;
}

function median3(a: number, b: number, c: number): number {
  if (a > b) {
    if (b > c) return b;
    return a > c ? c : a;
  }
  if (a > c) return a;
  return b > c ? c : b;
}

function createKalman(): KalmanState {
  return {
    initialized: false,
    level: 0,
    vel: 0,
    p00: 0,
    p01: 0,
    p11: 0,
  };
}

function updateKalman(kf: KalmanState, params: KalmanParams, y: number, sigma: number, dt: number): void {
  const sig2 = sigma * sigma;
  if (!kf.initialized) {
    kf.initialized = true;
    kf.level = y;
    kf.vel = 0;
    kf.p00 = sig2 * params.rMul;
    kf.p01 = 0;
    kf.p11 = params.initVelStd * params.initVelStd;
    return;
  }

  // Exact discrete-time matrix power F^dt for [[1, 1], [0, phi]]
  const steps = dt < 1 ? 1 : dt;
  const a = Math.pow(params.phi, steps);
  const b = params.phi === 1 ? steps : (1 - a) / (1 - params.phi);

  const lPred = kf.level + b * kf.vel;
  const vPred = a * kf.vel;

  const p00Pred = kf.p00 + 2 * b * kf.p01 + b * b * kf.p11 + params.qLevelMul * sig2 * steps;
  const p01Pred = a * (kf.p01 + b * kf.p11);
  const p11Pred = a * a * kf.p11 + params.qVelMul * sig2 * steps;

  // Huber-weighted measurement update (robust to thin-liquidity 1-bar wicks)
  const innov = y - lPred;
  const rBase = params.rMul * sig2;
  const sBase = p00Pred + rBase;
  const stdInnov = Math.abs(innov) / Math.sqrt(sBase > 1e-16 ? sBase : 1e-16);
  const rEff = stdInnov > params.huberK
    ? rBase * (stdInnov / params.huberK) * (stdInnov / params.huberK)
    : rBase;

  const s = p00Pred + rEff;
  const k0 = p00Pred / s;
  const k1 = p01Pred / s;

  kf.level = lPred + k0 * innov;
  kf.vel = vPred + k1 * innov;

  const oneMinusK0 = 1 - k0;
  kf.p00 = Math.max(oneMinusK0 * p00Pred, 1e-14);
  kf.p01 = oneMinusK0 * p01Pred;
  kf.p11 = Math.max(p11Pred - k1 * p01Pred, 1e-16);
}

function kalmanVelZ(kf: KalmanState): number {
  if (!kf.initialized) return 0;
  return kf.vel / Math.sqrt(kf.p11 + 1e-18);
}

/**
 * Compute harmonic effective pool depth in quote units (10^quoteScale).
 * Strictly guards against empty arrays, zero, or invalid entries (never divides by zero).
 */
export function safeEffectiveDepthQuoteUnits(depthRaw: readonly string[] | undefined, quoteScale: number): bigint | null {
  if (!depthRaw || depthRaw.length === 0) return null;
  const hops: bigint[] = [];
  for (const s of depthRaw) {
    let d: bigint;
    try {
      d = BigInt(s);
    } catch {
      return null;
    }
    if (d <= 0n) return null;
    hops.push(d);
  }
  const scaleFactor = 10n ** BigInt(quoteScale);
  let prod = 1n;
  for (const d of hops) prod *= d;
  let sumComp = 0n;
  for (let i = 0; i < hops.length; i++) {
    let comp = 1n;
    for (let j = 0; j < hops.length; j++) {
      if (i !== j) comp *= hops[j]!;
    }
    sumComp += comp;
  }
  if (sumComp <= 0n) return null;
  const dQuote = (prod * scaleFactor) / (sumComp * USDC_RAW);
  return dQuote > 0n ? dQuote : null;
}

/**
 * Ceiling estimate of single-order pool price impact in bps, safe against zero/missing depth.
 */
export function safeImpactBpsCeil(amountQuoteUnits: bigint, effectiveDepthQuoteUnits: bigint | null): number {
  if (amountQuoteUnits <= 0n) return 0;
  if (effectiveDepthQuoteUnits === null || effectiveDepthQuoteUnits <= 0n) return 100;
  const num = amountQuoteUnits * BPS + effectiveDepthQuoteUnits - 1n;
  const bps = num / effectiveDepthQuoteUnits;
  return bps > 10_000n ? 10_000 : Number(bps);
}

export class KcsseStrategy {
  private readonly cfg: EngineConfig;
  private symbol = 'CBBTC';
  private quoteScale = 6;
  private feeBps = 4;
  private slippageBps = 2;
  private minNotional = 1_000_000n;
  private maxWeightBps = 10_000;

  // Causal market observations
  private barsSeen = 0;
  private prevBarT = -1;
  private prevClose = 0;
  private lastClose = 0;
  private lastMed3 = 0;
  private lastLogMed3 = 0;
  private sigma = SIGMA_PRIOR;
  private varEwma = SIGMA_PRIOR * SIGMA_PRIOR;
  private readonly recentCloses: number[] = [];
  private readonly rawLogHistory: number[] = [];
  private readonly med3LogHistory: number[] = [];
  private readonly med3History: number[] = [];
  private readonly kfFast: KalmanState = createKalman();
  private readonly kfStruct: KalmanState = createKalman();
  // Continuous-time multi-hour macro regime anchors (tau = 180m and tau = 360m, gap-aware)
  private macroEmaFast = 0;
  private macroEmaSlow = 0;
  private macroInitialized = false;

  // Position & regime state
  private sessionPeakEquity = 0n;
  private equityShieldTripped = false;
  private filledTrades = 0;
  private inPosition = false;
  private entryBarIdx = -1;
  private entryRefPrice = 0;
  private peakSinceEntry = 0;
  private trailBreachStreak = 0;
  private targetWeightBps = 0;
  private exitUrgency: ExitUrgency = 'none';
  private cooldownUntilBar = -1;
  private consecutiveSellSlipRejects = 0;

  // Late-session minimum-trades probe state machine (retryable, zero deadlock)
  private probePhase: ProbePhase = 'idle';
  private probeOrderId: string | null = null;
  private probeFilledBarIdx = -1;
  private probeBuySlipRejects = 0;

  constructor(cfg: Partial<EngineConfig> = {}) {
    this.cfg = { ...DEFAULT_CONFIG, ...cfg };
  }

  /** Monotonic exit urgency escalation: never downgrades an active emergency/urgent exit on retry. */
  private escalateExitUrgency(next: ExitUrgency): void {
    if (EXIT_URGENCY_RANK[next] > EXIT_URGENCY_RANK[this.exitUrgency]) {
      this.exitUrgency = next;
    }
  }

  /** Read-only diagnostic accessor for state-machine verification tests. */
  getExitUrgency(): ExitUrgency {
    return this.exitUrgency;
  }

  onHello(state: BarsState): void {
    const sym = state.hello.symbols[0];
    if (sym !== undefined) this.symbol = sym.symbol;
    this.quoteScale = state.hello.capital.quote_scale;
    this.feeBps = state.hello.fees.fee_bps;
    this.slippageBps = state.hello.fees.slippage_bps;
    this.minNotional = BigInt(state.hello.fees.min_notional_quote_units);
    this.maxWeightBps = state.hello.caps.max_weight_bps;
    this.sessionPeakEquity = state.equity;
  }

  onBatch(state: BarsState, batch: Batch): OrderInput[] {
    const scoredIdx = state.seq - state.warmupBars;

    // 1. Reconcile fills from previous batch
    this.reconcileFills(state, batch, scoredIdx);

    // 2. Update equity peak (only during scored window)
    if (!state.warmingUp && state.equity > this.sessionPeakEquity) {
      this.sessionPeakEquity = state.equity;
    }

    // 3. Ingest current bar if present
    const bar = batch.bars.find((b) => b.symbol === this.symbol);
    let rawRet1 = 0;
    if (bar !== undefined) {
      rawRet1 = this.ingestBar(bar);
    }

    // 4. Never send orders during warmup or on the final bar (prevents warmup & after_end rejects)
    if (state.warmingUp || scoredIdx >= this.cfg.expectedBars - 1) {
      return [];
    }

    const latestCloseBig = state.close(this.symbol);
    if (latestCloseBig === null || latestCloseBig <= 0n) {
      return [];
    }

    const held = state.positions.get(this.symbol);
    const heldQty = held?.qty ?? 0n;
    const heldVal = heldQty > 0n ? state.value(this.symbol, heldQty, latestCloseBig) : 0n;
    const latestBar = state.latest.get(this.symbol);
    const effDepth = safeEffectiveDepthQuoteUnits(latestBar?.c_depth, this.quoteScale);

    // Sync position lifecycle flags cleanly from authoritative account state
    if (heldQty > 0n && !this.inPosition && this.probePhase === 'idle') {
      this.inPosition = true;
      this.entryBarIdx = scoredIdx;
      this.entryRefPrice = this.lastMed3 > 0 ? this.lastMed3 : this.lastClose;
      this.peakSinceEntry = this.entryRefPrice;
      this.trailBreachStreak = 0;
    } else if (heldQty === 0n && this.inPosition) {
      this.inPosition = false;
      this.entryBarIdx = -1;
      this.entryRefPrice = 0;
      this.peakSinceEntry = 0;
      this.trailBreachStreak = 0;
      if (this.targetWeightBps === 0) {
        this.exitUrgency = 'none';
      }
    }

    // 5. Late-session retryable probe if zero trades filled by probeStartBar
    if (
      this.probePhase !== 'done' &&
      (this.probePhase !== 'idle' || (this.filledTrades === 0 && heldQty === 0n && scoredIdx >= this.cfg.probeStartBar))
    ) {
      return this.handleProbe(state, scoredIdx, heldQty, bar !== undefined, effDepth);
    }

    // 6. End-of-window smooth 14-bar TWAP unwind (bars 1425..1438)
    if (scoredIdx >= this.cfg.eodUnwindStartBar) {
      this.targetWeightBps = 0;
      if (heldQty <= 0n) return [];
      // Skip emitting unwind orders during an interior missing-bar gap, but force attempt in final 3 bars
      if (bar === undefined && scoredIdx < this.cfg.expectedBars - 4) return [];
      const remainingBars = Math.max(1, this.cfg.expectedBars - 1 - scoredIdx);
      const sliceQty = (heldQty + BigInt(remainingBars) - 1n) / BigInt(remainingBars);
      const orderQty = this.finalizeSellQty(state, heldQty, sliceQty, latestCloseBig);
      const slipBps = this.computeSellSlippage(state, orderQty, latestCloseBig, effDepth, 'urgent');
      return [{ side: 'sell', symbol: this.symbol, qty: orderQty, max_slippage_bps: slipBps }];
    }

    // 7. Update signal & regime state
    this.evaluateRegime(state, scoredIdx, heldQty, bar !== undefined, rawRet1, effDepth);

    // 8. Execute target portfolio weight via depth-optimal TWAP
    return this.executeTarget(state, scoredIdx, heldQty, heldVal, latestCloseBig, bar !== undefined, effDepth);
  }

  private reconcileFills(state: BarsState, batch: Batch, scoredIdx: number): void {
    for (const f of batch.fills) {
      if (f.symbol !== this.symbol) continue;
      if (f.status === 'filled') {
        this.filledTrades++;
        if (f.side === 'sell') this.consecutiveSellSlipRejects = 0;
        if (this.probeOrderId !== null && f.client_id === this.probeOrderId) {
          this.probeOrderId = null;
          if (this.probePhase === 'buy_sent') {
            this.probePhase = 'holding';
            this.probeFilledBarIdx = scoredIdx;
            this.probeBuySlipRejects = 0;
          } else if (this.probePhase === 'sell_sent') {
            this.probePhase = 'done';
          }
        }
      } else if (f.status === 'rejected') {
        if (f.side === 'sell' && f.reason === 'max_slippage') {
          this.consecutiveSellSlipRejects = Math.min(8, this.consecutiveSellSlipRejects + 1);
        }
        if (this.probeOrderId !== null && f.client_id === this.probeOrderId) {
          this.probeOrderId = null;
          if (this.probePhase === 'buy_sent') {
            if (f.reason === 'max_slippage') {
              this.probeBuySlipRejects = Math.min(6, this.probeBuySlipRejects + 1);
            }
            this.probePhase = 'idle';
          } else if (this.probePhase === 'sell_sent') {
            this.probePhase = 'holding';
          }
        }
      }
    }
    const heldQty = state.positions.get(this.symbol)?.qty ?? 0n;
    if (this.probePhase === 'holding' && heldQty === 0n) {
      this.probePhase = 'done';
    }
  }

  private ingestBar(bar: Bar): number {
    const c = Number(bar.c);
    const h = Number(bar.h);
    const l = Number(bar.l);
    if (!(c > 0)) return 0;

    const rawLogC = Math.log(c);
    // prevBarT initializes to -1, so >= 0 correctly handles first_close_ms === 0
    const dt = this.prevBarT >= 0 ? Math.max(1, Math.round((bar.t - this.prevBarT) / 60_000)) : 1;
    let rawRet1 = 0;

    if (this.barsSeen > 0 && this.prevClose > 0) {
      rawRet1 = Math.log(c / this.prevClose);
      const normRet = rawRet1 / Math.sqrt(dt);
      const clippedRet = clamp(normRet, -4.0 * this.sigma, 4.0 * this.sigma);
      const hlLog = h > l && l > 0 ? Math.log(h / l) : 0;
      const park = clamp(hlLog / PARKINSON_DENOM, 0, 4.5 * this.sigma);
      const instVar = 0.75 * clippedRet * clippedRet + 0.25 * park * park;

      const alpha = this.barsSeen < 25 ? Math.max(0.04, 1 / (this.barsSeen + 4)) : 0.020;
      this.varEwma = (1 - alpha) * this.varEwma + alpha * instVar;
      this.sigma = clamp(Math.sqrt(this.varEwma), SIGMA_MIN, SIGMA_MAX);
    }

    this.barsSeen++;
    this.prevBarT = bar.t;
    this.prevClose = c;
    this.lastClose = c;

    // 3-bar causal median filter: eliminates single-bar Orca liquidity outlier ticks
    this.recentCloses.push(c);
    if (this.recentCloses.length > 3) this.recentCloses.shift();
    this.lastMed3 =
      this.recentCloses.length === 3
        ? median3(this.recentCloses[0]!, this.recentCloses[1]!, this.recentCloses[2]!)
        : c;
    this.lastLogMed3 = Math.log(this.lastMed3);

    this.rawLogHistory.push(rawLogC);
    if (this.rawLogHistory.length > HISTORY_CAP) this.rawLogHistory.shift();
    this.med3LogHistory.push(this.lastLogMed3);
    if (this.med3LogHistory.length > HISTORY_CAP) this.med3LogHistory.shift();
    this.med3History.push(this.lastMed3);
    if (this.med3History.length > HISTORY_CAP) this.med3History.shift();

    updateKalman(this.kfFast, FAST_KF_PARAMS, this.lastLogMed3, this.sigma, dt);
    updateKalman(this.kfStruct, STRUCT_KF_PARAMS, this.lastLogMed3, this.sigma, dt);

    if (!this.macroInitialized) {
      this.macroInitialized = true;
      this.macroEmaFast = this.lastLogMed3;
      this.macroEmaSlow = this.lastLogMed3;
    } else {
      const aFast = 1 - Math.exp(-dt / 180);
      const aSlow = 1 - Math.exp(-dt / 360);
      this.macroEmaFast += aFast * (this.lastLogMed3 - this.macroEmaFast);
      this.macroEmaSlow += aSlow * (this.lastLogMed3 - this.macroEmaSlow);
    }

    return rawRet1;
  }

  private lookbackRawRet(k: number): number {
    const n = this.rawLogHistory.length;
    if (n <= 1) return 0;
    const idx = Math.max(0, n - 1 - k);
    return this.rawLogHistory[n - 1]! - this.rawLogHistory[idx]!;
  }

  private lookbackMed3TStat(k: number): number {
    const n = this.med3LogHistory.length;
    const w = Math.min(k, n - 1);
    if (w < 1) return 0;
    const ret = this.med3LogHistory[n - 1]! - this.med3LogHistory[n - 1 - w]!;
    return ret / (this.sigma * Math.sqrt(w));
  }

  /**
   * Scale-invariant normalized efficiency ratio: ER(W) * sqrt(W).
   * For a pure random walk, E[ER(W) * sqrt(W)] ~ 1.00 regardless of W.
   * Mean-reverting chop scores < 1.0; directional trends score > 1.3..3.5.
   */
  private normalizedEfficiency(window: number): number {
    const n = this.med3LogHistory.length;
    const w = Math.min(window, n - 1);
    if (w < 10) return 0;
    const start = n - 1 - w;
    const net = Math.abs(this.med3LogHistory[n - 1]! - this.med3LogHistory[start]!);
    let path = 0;
    for (let i = start + 1; i < n; i++) {
      path += Math.abs(this.med3LogHistory[i]! - this.med3LogHistory[i - 1]!);
    }
    return path > 1e-12 ? (net / path) * Math.sqrt(w) : 0;
  }

  private donchianBounds(window: number): { hi: number; lo: number; mid: number; pos: number } {
    const n = this.med3History.length;
    if (n <= 1) return { hi: this.lastMed3, lo: this.lastMed3, mid: this.lastMed3, pos: 0.5 };
    const start = Math.max(0, n - 1 - window);
    let hi = -Infinity;
    let lo = Infinity;
    for (let i = start; i < n - 1; i++) {
      const v = this.med3History[i]!;
      if (v > hi) hi = v;
      if (v < lo) lo = v;
    }
    if (!Number.isFinite(hi)) {
      hi = this.lastMed3;
      lo = this.lastMed3;
    }
    const span = hi - lo;
    const mid = 0.5 * (hi + lo);
    const pos = span > 1e-12 ? clamp((this.lastMed3 - lo) / span, 0, 1) : 0.5;
    return { hi, lo, mid, pos };
  }

  private evaluateRegime(
    state: BarsState,
    scoredIdx: number,
    heldQty: bigint,
    barPresent: boolean,
    rawRet1: number,
    effDepth: bigint | null,
  ): void {
    // Hard session equity drawdown shield (protects 25% guardrail with wide margin)
    if (this.sessionPeakEquity > 0n) {
      const ddFrac = Number(this.sessionPeakEquity - state.equity) / Number(this.sessionPeakEquity);
      if (ddFrac >= this.cfg.maxSessionDdFrac) {
        this.equityShieldTripped = true;
        this.targetWeightBps = 0;
        if (heldQty > 0n) this.escalateExitUrgency('emergency');
        return;
      }
    }
    if (this.equityShieldTripped) {
      this.targetWeightBps = 0;
      if (heldQty > 0n) this.escalateExitUrgency('emergency');
      return;
    }

    if (!barPresent) return;

    const zFast = kalmanVelZ(this.kfFast);
    const zStruct = kalmanVelZ(this.kfStruct);
    const spreadZ = (this.kfFast.level - this.kfStruct.level) / (this.sigma * SQRT_45);
    const t45 = this.lookbackMed3TStat(45);
    const t120 = this.lookbackMed3TStat(120);
    const t240 = this.lookbackMed3TStat(240);
    const driftScore = 0.30 * t45 + 0.40 * t120 + 0.30 * t240;

    // ------------------------------------------------------------------
    // Active position management (3-layer asymmetric convexity exit shield)
    // ------------------------------------------------------------------
    if (heldQty > 0n) {
      const c = this.lastClose;
      const m3 = this.lastMed3;
      if (m3 > this.peakSinceEntry) this.peakSinceEntry = m3;

      // Layer A: Emergency Flash-Crash Circuit Breaker (unclipped raw returns)
      const ret3 = this.lookbackRawRet(3);
      const ret5 = this.lookbackRawRet(5);
      const flash1 = rawRet1 <= -Math.max(0.0085, 6.5 * this.sigma);
      const flash3 = ret3 <= -Math.max(0.0135, 8.0 * this.sigma);
      const flash5 = ret5 <= -Math.max(0.0180, 9.0 * this.sigma);
      if (flash1 || flash3 || flash5) {
        this.targetWeightBps = 0;
        this.escalateExitUrgency('emergency');
        this.cooldownUntilBar = Math.max(this.cooldownUntilBar, scoredIdx + this.cfg.cooldownCrashBars);
        return;
      }

      // Layer B: Asymmetric Convexity Chandelier Stop
      const peakGain = this.entryRefPrice > 0 ? Math.log(Math.max(this.peakSinceEntry, 1) / this.entryRefPrice) : 0;
      let trailDist: number;
      if (peakGain < 0.012) {
        trailDist = clamp(this.cfg.initTrailSigmaMult * this.sigma, this.cfg.initTrailMinDist, this.cfg.initTrailMaxDist);
      } else if (peakGain < 0.035) {
        trailDist = clamp(this.cfg.trendTrailSigmaMult * this.sigma, this.cfg.trendTrailMinDist, this.cfg.trendTrailMaxDist);
      } else {
        const frac = clamp((peakGain - 0.035) / 0.040, 0, 1);
        const mult = this.cfg.trendTrailSigmaMult - frac * (this.cfg.trendTrailSigmaMult - this.cfg.lockTrailSigmaMult);
        const minD = this.cfg.trendTrailMinDist - frac * (this.cfg.trendTrailMinDist - this.cfg.lockTrailMinDist);
        const maxD = this.cfg.trendTrailMaxDist - frac * (this.cfg.trendTrailMaxDist - this.cfg.lockTrailMaxDist);
        trailDist = clamp(mult * this.sigma, minD, maxD);
      }

      const trailStopPrice = this.peakSinceEntry * Math.exp(-trailDist);
      const deepTrailPrice = this.peakSinceEntry * Math.exp(-(trailDist + 0.0045));
      const hardDist = clamp(this.cfg.hardStopSigmaMult * this.sigma, this.cfg.hardStopMinDist, this.cfg.hardStopMaxDist);
      const hardStopPrice = this.entryRefPrice > 0 ? this.entryRefPrice * Math.exp(-hardDist) : 0;

      if (m3 <= hardStopPrice || c <= deepTrailPrice) {
        this.targetWeightBps = 0;
        this.escalateExitUrgency('urgent');
        this.cooldownUntilBar = Math.max(this.cooldownUntilBar, scoredIdx + this.cfg.cooldownStopBars);
        return;
      }

      if (m3 <= trailStopPrice) {
        this.trailBreachStreak++;
        if (this.trailBreachStreak >= 3) {
          this.targetWeightBps = 0;
          this.escalateExitUrgency('urgent');
          this.cooldownUntilBar = Math.max(this.cooldownUntilBar, scoredIdx + this.cfg.cooldownStopBars);
          return;
        }
      } else {
        this.trailBreachStreak = 0;
      }

      // Layer C: Dual-Kalman Structural Regime Flip Exit
      const barsHeld = this.entryBarIdx >= 0 ? scoredIdx - this.entryBarIdx : 0;
      if (barsHeld >= this.cfg.minHoldBarsForRegimeExit) {
        const pullback = this.peakSinceEntry > 0 ? Math.log(this.peakSinceEntry / Math.max(m3, 1)) : 0;
        const donch120 = this.donchianBounds(120);
        const macroTurned = this.kfStruct.vel <= 0;
        const deepSupportBreak = pullback >= Math.max(0.0110, 13.0 * this.sigma) && m3 <= donch120.lo;
        const structFlip =
          spreadZ <= this.cfg.exitSpreadZ &&
          this.kfFast.vel < 0 &&
          t45 <= this.cfg.exitT45 &&
          (macroTurned || deepSupportBreak);
        if (structFlip) {
          this.targetWeightBps = 0;
          this.escalateExitUrgency('normal');
          this.cooldownUntilBar = Math.max(this.cooldownUntilBar, scoredIdx + this.cfg.cooldownNormalBars);
          return;
        }
      }

      // Scale up starter conviction (60%) -> full conviction (99.8%) once trend confirms or moves +0.45% in profit
      if (this.targetWeightBps > 0 && this.targetWeightBps < this.cfg.fullWeightBps) {
        const curGain = this.entryRefPrice > 0 ? Math.log(Math.max(m3, 1) / this.entryRefPrice) : 0;
        if (
          this.kfFast.vel > 0 &&
          this.kfStruct.vel > 0 &&
          (driftScore >= this.cfg.scaleUpDriftScore || curGain >= this.cfg.scaleUpGain)
        ) {
          this.targetWeightBps = Math.max(this.targetWeightBps, this.volAdjustedWeight(this.cfg.fullWeightBps));
        }
      }
      return;
    }

    // ------------------------------------------------------------------
    // Flat -> Macro Uptrend Entry Evaluation
    // ------------------------------------------------------------------
    if (this.targetWeightBps > 0) {
      if (
        scoredIdx >= this.cfg.noNewEntryBar ||
        this.kfFast.vel <= 0 ||
        this.kfStruct.vel <= 0 ||
        spreadZ < 0 ||
        zFast < -0.25
      ) {
        this.targetWeightBps = 0;
      }
      return;
    }

    if (this.barsSeen < this.cfg.minWarmupBars) return;
    if (scoredIdx >= this.cfg.noNewEntryBar) return;
    if (scoredIdx < this.cooldownUntilBar) return;
    if (effDepth === null) return;

    // Universal positive alignment: both Kalman velocities & equilibrium spread positive
    if (this.kfFast.vel <= 0 || this.kfStruct.vel <= 0) return;
    if (this.lastLogMed3 <= this.kfStruct.level) return;
    if (spreadZ < this.cfg.enterSpreadZ) return;

    // Anti-blowoff guard: avoid buying the literal peak of a vertical spike
    const blowoffZ = (this.lastLogMed3 - this.kfFast.level) / (this.sigma * SQRT_15);
    if (blowoffZ > this.cfg.maxBlowoffZ) return;

    // Cost-aware minimum economic drift hurdle
    const estRtBps = 2 * (this.feeBps + this.slippageBps + this.cfg.normalImpactBudgetBps);
    const structVelHrBps = this.kfStruct.vel * 60 * 10_000;
    const fastVelHrBps = this.kfFast.vel * 60 * 10_000;
    if (structVelHrBps < Math.max(8, 0.50 * estRtBps)) return;
    if (fastVelHrBps < Math.max(15, 0.90 * estRtBps)) return;

    // Macro 3h-6h regime anchor: prevents buying dead-cat bounces buried inside deep bear crashes
    const aboveMacroFast = this.lastLogMed3 >= this.macroEmaFast;
    const aboveMacroSlow = this.lastLogMed3 >= this.macroEmaSlow;
    if (!aboveMacroFast) return;

    const donch120 = this.donchianBounds(120);
    const donch240 = this.donchianBounds(240);
    const donch75 = this.donchianBounds(75);
    const normEr = this.normalizedEfficiency(150);

    // Path 1: Scale-Invariant Multi-Horizon Structural Uptrend
    const macroOkForPath1 = this.barsSeen < 180 || aboveMacroSlow;
    const structuralEntry =
      macroOkForPath1 &&
      driftScore >= this.cfg.enterDriftScore &&
      t45 >= this.cfg.enterT45 &&
      t120 >= this.cfg.enterT120 &&
      zStruct >= this.cfg.enterStructZ &&
      zFast >= this.cfg.enterFastZ &&
      donch120.pos >= this.cfg.enterDonchPos &&
      normEr >= this.cfg.enterNormEr;

    // Path 2: Confirmed V-Reversal / Fast Structural Turn
    const vReversalEntry =
      this.barsSeen >= 90 &&
      spreadZ >= this.cfg.vRevSpreadZ &&
      t45 >= this.cfg.vRevT45 &&
      t120 >= this.cfg.vRevT120 &&
      zFast >= this.cfg.vRevFastZ &&
      this.lastMed3 >= donch75.hi &&
      (this.barsSeen < 150 || donch240.pos >= this.cfg.vRevDonch240Pos);

    if (structuralEntry || vReversalEntry) {
      const strong =
        aboveMacroSlow &&
        driftScore >= this.cfg.fullConvictionDriftScore &&
        normEr >= this.cfg.fullConvictionNormEr;
      const baseW = strong ? this.cfg.fullWeightBps : this.cfg.probeWeightBps;
      this.targetWeightBps = this.volAdjustedWeight(baseW);
      this.exitUrgency = 'none';
    }
  }

  private volAdjustedWeight(baseWeightBps: number): number {
    const cap = Math.min(baseWeightBps, this.maxWeightBps);
    const sigmaBps = this.sigma * 10_000;
    // Full conviction up to 11.5 bps/min (~88% annualized); gentle CTA volatility targeting above
    if (sigmaBps <= 11.5) return cap;
    const scaled = Math.floor(cap * Math.pow(11.5 / sigmaBps, 0.75));
    return Math.max(Math.min(4500, cap), Math.min(cap, scaled));
  }

  private executeTarget(
    state: BarsState,
    _scoredIdx: number,
    heldQty: bigint,
    heldVal: bigint,
    latestCloseBig: bigint,
    barPresent: boolean,
    effDepth: bigint | null,
  ): OrderInput[] {
    const targetVal = (state.equity * BigInt(this.targetWeightBps)) / BPS;

    // Selling / Unwinding
    if (this.targetWeightBps === 0 && heldQty > 0n) {
      if (!barPresent && this.exitUrgency === 'normal') return [];

      let sliceQty: bigint;
      if (this.exitUrgency === 'emergency') {
        sliceQty = heldQty;
      } else if (this.exitUrgency === 'urgent') {
        const maxNotional = this.depthSliceNotional(effDepth, this.cfg.urgentImpactBudgetBps, heldVal / 2n);
        sliceQty = heldVal <= 0n || maxNotional >= heldVal ? heldQty : (heldQty * maxNotional) / heldVal;
        if (sliceQty < heldQty / 3n) sliceQty = (heldQty + 2n) / 3n;
      } else {
        const maxNotional = this.depthSliceNotional(effDepth, this.cfg.normalImpactBudgetBps, heldVal / 4n);
        sliceQty = heldVal <= 0n || maxNotional >= heldVal ? heldQty : (heldQty * maxNotional) / heldVal;
        if (sliceQty < heldQty / 6n) sliceQty = (heldQty + 5n) / 6n;
      }

      const orderQty = this.finalizeSellQty(state, heldQty, sliceQty, latestCloseBig);
      const slipBps = this.computeSellSlippage(state, orderQty, latestCloseBig, effDepth, this.exitUrgency);
      return [{ side: 'sell', symbol: this.symbol, qty: orderQty, max_slippage_bps: slipBps }];
    }

    // Buying / Building Target Weight (Depth-Optimal TWAP — never truncates!)
    if (this.targetWeightBps > 0 && targetVal > heldVal) {
      if (!barPresent || effDepth === null) return [];

      const gap = targetVal - heldVal;
      const room = state.weightRoom(this.symbol);
      const maxBuy = state.cash < room ? state.cash : room;
      const needed = gap < maxBuy ? gap : maxBuy;

      const minGap = this.minNotional * 2n;
      if (needed < this.minNotional) return [];
      if (heldVal > 0n && needed < minGap && heldVal * BPS >= targetVal * 9850n) return [];

      let slice = this.depthSliceNotional(effDepth, this.cfg.normalImpactBudgetBps, needed);
      if (slice < this.minNotional) slice = this.minNotional;

      if (slice >= needed || needed - slice < this.minNotional * 2n || (slice * 135n) / 100n >= needed) {
        slice = needed;
      }
      if (slice > maxBuy) slice = maxBuy;
      if (slice < this.minNotional) return [];

      const slipBps = this.computeBuySlippage(slice, effDepth);
      const buyOrder: BuyInput = {
        side: 'buy',
        symbol: this.symbol,
        notional_quote_units: slice,
        max_slippage_bps: slipBps,
      };
      return [buyOrder];
    }

    return [];
  }

  private handleProbe(
    state: BarsState,
    scoredIdx: number,
    heldQty: bigint,
    barPresent: boolean,
    effDepth: bigint | null,
  ): OrderInput[] {
    if (this.probePhase === 'buy_sent' || this.probePhase === 'sell_sent') {
      return [];
    }

    if (this.probePhase === 'idle') {
      if (scoredIdx >= this.cfg.expectedBars - 2) return [];
      if (!barPresent && scoredIdx < this.cfg.expectedBars - 10) return [];
      const room = state.weightRoom(this.symbol);
      const maxBuy = state.cash < room ? state.cash : room;
      const desired = this.cfg.probeNotionalQuoteUnits > this.minNotional
        ? this.cfg.probeNotionalQuoteUnits
        : this.minNotional;
      const notional = desired < maxBuy ? desired : maxBuy;
      if (notional < this.minNotional) {
        this.probePhase = 'done';
        return [];
      }
      const cid = state.clientId();
      this.probeOrderId = cid;
      this.probePhase = 'buy_sent';
      const imp = safeImpactBpsCeil(notional, effDepth);
      const buyBoost = this.probeBuySlipRejects * 200;
      const slipBps = clamp(Math.max(300, imp + this.slippageBps + 250) + buyBoost, 250, 1500);
      return [{ side: 'buy', client_id: cid, symbol: this.symbol, notional_quote_units: notional, max_slippage_bps: slipBps }];
    }

    if (this.probePhase === 'holding') {
      if (heldQty <= 0n) {
        this.probePhase = 'done';
        return [];
      }
      const heldDuration = this.probeFilledBarIdx >= 0 ? scoredIdx - this.probeFilledBarIdx : this.cfg.probeHoldBars;
      const mustExitNow = scoredIdx >= this.cfg.expectedBars - 2;
      if (heldDuration < this.cfg.probeHoldBars && !mustExitNow) return [];
      if (!barPresent && scoredIdx < this.cfg.expectedBars - 4) return [];

      const cid = state.clientId();
      this.probeOrderId = cid;
      this.probePhase = 'sell_sent';
      const sellSlipBps = clamp(350 + this.consecutiveSellSlipRejects * 250, 350, 2000);
      const sellOrder: SellInput = {
        side: 'sell',
        client_id: cid,
        symbol: this.symbol,
        qty: heldQty,
        max_slippage_bps: sellSlipBps,
      };
      return [sellOrder];
    }

    return [];
  }

  private depthSliceNotional(effDepth: bigint | null, impactBudgetBps: number, fallback: bigint): bigint {
    if (effDepth === null || effDepth <= 0n) {
      return fallback > this.minNotional ? fallback : this.minNotional;
    }
    const slice = (effDepth * BigInt(impactBudgetBps)) / BPS;
    return slice > this.minNotional ? slice : this.minNotional;
  }

  private finalizeSellQty(state: BarsState, heldQty: bigint, sliceQty: bigint, latestCloseBig: bigint): bigint {
    if (sliceQty <= 0n || sliceQty >= heldQty) return heldQty;
    const sliceVal = state.value(this.symbol, sliceQty, latestCloseBig);
    const remVal = state.value(this.symbol, heldQty - sliceQty, latestCloseBig);
    if (sliceVal < this.minNotional || remVal < this.minNotional * 2n) {
      return heldQty;
    }
    return sliceQty;
  }

  private computeBuySlippage(notional: bigint, effDepth: bigint | null): number {
    const imp = safeImpactBpsCeil(notional, effDepth);
    const volBuf = Math.ceil(5.5 * this.sigma * 10_000);
    return clamp(imp + this.slippageBps + Math.max(45, volBuf), 55, 160);
  }

  private computeSellSlippage(
    state: BarsState,
    qty: bigint,
    latestCloseBig: bigint,
    effDepth: bigint | null,
    urgency: ExitUrgency,
  ): number {
    const estVal = state.value(this.symbol, qty, latestCloseBig);
    const imp = safeImpactBpsCeil(estVal, effDepth);
    const sigmaBps = this.sigma * 10_000;
    const retryBoost = this.consecutiveSellSlipRejects * 150;
    if (urgency === 'emergency') {
      return clamp(imp + this.slippageBps + retryBoost + Math.max(380, Math.ceil(16 * sigmaBps)), 350, 2000);
    }
    if (urgency === 'urgent') {
      return clamp(imp + this.slippageBps + retryBoost + Math.max(275, Math.ceil(12 * sigmaBps)), 260, 1500);
    }
    return clamp(imp + this.slippageBps + retryBoost + Math.max(250, Math.ceil(10 * sigmaBps)), 250, 1200);
  }
}
