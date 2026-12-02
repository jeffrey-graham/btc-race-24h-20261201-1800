# KCSSE — Kalman-Chandelier Structural State-Space Engine

[![make.fun competition](https://make.fun/badge/btc-race-24h-20261201-1800.svg)](https://make.fun/competitions/btc-race-24h-20261201-1800)
[![Rank](https://make.fun/badge/btc-race-24h-20261201-1800/jeffrey-graham/btc-race-24h-20261201-1800/rank.svg)](https://make.fun/competitions/btc-race-24h-20261201-1800)
[![Reward](https://make.fun/badge/btc-race-24h-20261201-1800/jeffrey-graham/btc-race-24h-20261201-1800/reward.svg)](https://make.fun/competitions/btc-race-24h-20261201-1800)

An original, deterministic, zero-dependency Node 22 TypeScript trading engine built for the [make.fun 24-hour live cbBTC/USDC race (`btc-race-24h-20261201-1800`)](https://make.fun/competitions/btc-race-24h-20261201-1800) on Solana Orca Whirlpool 1-minute bars (`agent-fun/bars-replay/v1`).

## Architecture Overview

- **Entrypoint (`main.ts`)**: Minimal deterministic `agent-fun/bars-replay/v1` wire adapter over the vendored kit shim (`vendor/makefun-bars.ts`).
- **Core Engine (`engine.ts`) — Kalman-Chandelier Structural State-Space Engine (KCSSE)**:
  1. **De-Wicked Causal Observation & Volatility Layer**: 3-bar causal median filter (`med3`) eliminates single-bar thin-liquidity Orca ticks before state estimation; winsorized close-to-close + Parkinson range EWMA tracks gap-aware per-minute volatility ($\hat{\sigma}_t$) across arbitrary missing-bar intervals (`dt`).
  2. **Dual-Horizon Huber-Robust Damped-Velocity Kalman Filters**: Exact discrete-time matrix-power transitions $F^{\Delta t}$ with Ornstein-Uhlenbeck velocity damping ($\phi_{\text{fast}} = 0.985$, $\phi_{\text{struct}} = 0.996$) and Huber innovation weighting estimate both tactical (~46m) and structural (~3h) drift velocities, posterior uncertainties, and dimensionless equilibrium spread $s_{\text{kf}}$.
  3. **Macro Regime Anchor & Scale-Invariant Entry Gate**: Continuous-time 3h/6h macro anchors, multi-horizon variance-normalized drift score ($t_{45}, t_{120}, t_{240}$), scale-invariant normalized path efficiency ($\text{ER}_W \sqrt{W}$), and anti-blowoff guard separate true bull trends and V-reversals from bear dead-cat bounces and sideways chop. Two-stage conviction staging (`60% -> 99.8%`) with CTA volatility targeting above `11.5 bps/min` controls whipsaw risk while achieving full deployment on confirmed trends.
  4. **3-Layer Asymmetric Exit Shield**:
     - *Emergency Flash-Crash Circuit Breaker*: unclipped raw 1m/3m/5m crash triggers + hard `12%` session drawdown shield with monotonic urgency escalation (`none < normal < urgent < emergency`), high urgent slippage floors (`>= 350 bps`), and retry slippage escalation up to `2000 bps`.
     - *Asymmetric Convexity Chandelier Trailing Stop*: tighter on unproven entries, wider on confirmed trends (`+1.2%..+3.5%`), and ratcheting tighter on extended gains (`+3.5%+`).
     - *Dual-Kalman Structural Regime Flip*: exits inverted-V reversals cleanly via smooth TWAP without shaking out shallow bull consolidations.
  5. **Depth-Optimal Execution, EOD TWAP Unwind & Retryable Probe**:
     - Harmonic effective pool depth calculator strictly guarded against zero/empty `c_depth` (zero `BigInt` divide-by-zero risk).
     - Impact-budget TWAP slicing (`3 bps` normal / `8 bps` urgent) dynamically adapts slice counts to live Orca depth while completing full target weight without truncation or dust rejections.
     - Smooth 14-bar end-of-window TWAP unwind (`bars 1425..1438`, zero orders on bar `1439`) avoids lump-sum flatten impact and `after_end` rejections.
     - Retryable `$1.50` late-session probe (`bar 1400+`, held 3 bars, escalating slippage on retry) guarantees `>= 2` filled trades even on relentless bear crashes, dead-flat days, or heavy missing-bar bursts.

## Verification

```bash
# Run 220-scenario blind OOS multi-regime stress suite + 14 adversarial torture tests
node test/stress.ts --bars <kit>/dataset/bars/CBBTC.ndjson.gz

# Grade locally with official make.fun harness (2-run determinism + 1x/2x fee scoring)
node <kit>/cli/makefun.mjs grade-local --kit <kit> --bot . --driver process
```

## License

MIT License — see [LICENSE](./LICENSE).
