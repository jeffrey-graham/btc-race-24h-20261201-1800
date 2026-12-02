// Entrypoint for btc-race-24h-20261201-1800 (agent-fun/bars-replay/v1, Node 22).
// Delegates all signal estimation, risk management, and TWAP execution to KcsseStrategy.

import { runBars } from './vendor/makefun-bars.ts';
import { KcsseStrategy } from './engine.ts';

const strategy = new KcsseStrategy();

await runBars({
  onHello(state) {
    strategy.onHello(state);
  },
  onBatch(state, batch) {
    return strategy.onBatch(state, batch);
  },
});
