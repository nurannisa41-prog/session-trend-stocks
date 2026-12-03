// Slow-trend hybrid bot for stocks-race-24h (agent-fun/bars-replay/v1).
//
// Core (validated on the dev window with a local simulator + grade-local): slow trend
// following on active bars. Tokenized-stock pools print many flat minutes (o==h==l==c);
// those bars are excluded from every indicator window so momentum/EMA readings reflect
// actual trading. Entry: EMA30 > EMA60, price above EMA60, and 120-active-bar momentum
// above 0.30% — a move large enough to clear the ~42bps round-trip cost with room to
// spare. At most 2 concurrent positions at 47.5% of equity each (venue cap 50%), strongest
// momentum first. Exit: volatility-scaled trailing stop from the post-entry peak
// (max(2.5%, 3*g.vol)), 3% hard stop, or an
// EMA30<EMA60 trend flip after a 30-bar minimum hold; 30-bar cooldown after each exit.
// The slow parameters are deliberate: on 1-minute bars, fast signals churn fees away;
// multi-hour trends are what a long-only bot can harvest.
//
// Gemini-plan guardrails layered on top:
//  - US-open lockout: no new entries 14:28-14:35 UTC (bar time from batch.t).
//  - Off-hours deep-dislocation mean reversion (outside 14:35-20:45 UTC): buy a drop of
//    at least max(0.8%, 5*vol15) below the 20-active-bar median while the basket's mean
//    20-bar return is within 0.3%; exit +0.8%, after 15 minutes, or -1.5%. Half size.
//  - Drawdown circuit breaker: 14% peak-to-trough drawdown halves new position size;
//    18% liquidates everything and halts new trades (venue guardrail is 25%).
//  - Trade-count backstop: if filled trades lag (checks at 13:30 UTC >=10, 19:30 UTC
//    >=18, plus bar-count backstops), 2-USDC micro mean-reversion scalps on SPYX/QQQX
//    keep the >=20-filled-trades guardrail safe for about a cent per round trip.
//  - max_slippage_bps 110 on every order; no new entries in the last 30 bars.
//
// Deterministic: no wall clock (batch.t is harness-supplied bar time), no environment,
// no Math.random; fixed-order double arithmetic on integer closes.

import { BPS, runBars, type BarsState, type OrderInput } from './vendor/makefun-bars.ts';

const EMA_F = 30;
const EMA_S = 60;
const MOM_N = 120;
const MOM_MIN = 0.003;
const TRAIL = 0.025;
const HARD = 0.03;
const SIZE_BPS = 4750n; // 47.5% of equity
const MR_SIZE_BPS = 2000n; // 20% for off-hours mean reversion
const MAX_POS = 2;
const MIN_HOLD = 30;
const COOLDOWN = 30;
const MAX_SLIPPAGE_BPS = 110;
const WINDOW_BARS = 1440;
const NO_ENTRY_TAIL = 30;
const MICRO_NOTIONAL = 2_000_000n; // 2 USDC
const LOCK_START = 14 * 60 + 28;
const US_START = 14 * 60 + 35;
const US_END = 20 * 60 + 45;

interface ABar { o: number; h: number; l: number; c: number }
interface Sym {
  bars: ABar[];
  emaF: number;
  emaS: number;
  peak: number;
  entrySeq: number;
  exitSeq: number;
  kind: 'trend' | 'mr' | 'micro' | null;
}
const syms = new Map<string, Sym>();
let fillsSeen = 0;
let peakEquity = 0;
let halted = false;

function symOf(symbol: string): Sym {
  let s = syms.get(symbol);
  if (s === undefined) {
    s = { bars: [], emaF: 0, emaS: 0, peak: 0, entrySeq: -1, exitSeq: -1_000_000, kind: null };
    syms.set(symbol, s);
  }
  return s;
}

function vol15(s: Sym): number {
  const n = s.bars.length;
  if (n < 16) return 0;
  let sum = 0;
  for (let i = n - 15; i < n; i++) {
    const b = s.bars[i]!;
    const pc = s.bars[i - 1]!.c;
    sum += Math.max(b.h - b.l, Math.abs(b.h - pc), Math.abs(b.l - pc)) / pc;
  }
  return (sum / 15) * Math.sqrt(15);
}

function median(xs: number[]): number {
  const a = [...xs].sort((x, y) => x - y);
  const m = a.length >> 1;
  return a.length % 2 ? a[m]! : (a[m - 1]! + a[m]!) / 2;
}

interface Sig { symbol: string; px: number; mom: number; ret20: number; ret5: number; med20: number; vol: number; trendUp: boolean }
function sig(symbol: string): Sig | null {
  const s = symOf(symbol);
  const n = s.bars.length;
  if (n < MOM_N + 5) return null;
  const px = s.bars[n - 1]!.c;
  return {
    symbol, px,
    mom: px / s.bars[n - 1 - MOM_N]!.c - 1,
    ret20: px / s.bars[n - 21]!.c - 1,
    ret5: px / s.bars[n - 6]!.c - 1,
    med20: median(s.bars.slice(n - 20, n).map((b) => b.c)),
    vol: vol15(s),
    trendUp: s.emaF > s.emaS && px > s.emaS,
  };
}

const minuteOfDay = (tMs: number) => Math.floor(tMs / 60000) % 1440;

await runBars({
  onBatch(state: BarsState, batch) {
    const seq = batch.seq;
    const scored = seq - state.warmupBars;
    const mod = minuteOfDay(batch.t);

    for (const f of batch.fills) if (f.status === 'filled') fillsSeen++;

    for (const b of batch.bars) {
      const s = symOf(b.symbol);
      if (b.o === b.h && b.h === b.l && b.l === b.c) continue; // flat bar: not active
      const bar: ABar = { o: Number(b.o), h: Number(b.h), l: Number(b.l), c: Number(b.c) };
      s.bars.push(bar);
      if (s.emaF === 0) { s.emaF = bar.c; s.emaS = bar.c; }
      else {
        s.emaF += (bar.c - s.emaF) * (2 / (EMA_F + 1));
        s.emaS += (bar.c - s.emaS) * (2 / (EMA_S + 1));
      }
    }
    if (state.warmingUp) return [];

    const eq = Number(state.equity);
    if (eq > peakEquity) peakEquity = eq;
    const dd = peakEquity > 0 ? 1 - eq / peakEquity : 0;
    if (dd >= 0.18) halted = true;
    const sizeScale = dd >= 0.14 ? 0.5 : 1;

    const orders: OrderInput[] = [];
    const held = new Set(state.positions.keys());
    const sigs = new Map<string, Sig>();
    for (const { symbol } of state.hello.symbols) {
      const g = sig(symbol);
      if (g !== null) sigs.set(symbol, g);
    }
    const basketRet = sigs.size ? [...sigs.values()].reduce((a, g) => a + g.ret20, 0) / sigs.size : 0;

    // --- exits -------------------------------------------------------------
    for (const [symbol, pos] of state.positions) {
      const s = symOf(symbol);
      const g = sigs.get(symbol);
      if (g === undefined) continue;
      if (g.px > s.peak) s.peak = g.px;
      const heldBars = s.entrySeq >= 0 ? seq - s.entrySeq : MIN_HOLD;
      const gain = pos.cost > 0n ? Number(state.value(symbol, pos.qty)) / Number(pos.cost) - 1 : 0;
      let exit = false;
      if (halted) exit = true;
      else if (s.kind === 'micro') exit = gain >= 0.0025 || gain <= -0.004 || heldBars >= 10;
      else if (s.kind === 'mr') exit = gain >= 0.008 || gain <= -0.015 || heldBars >= 15;
      else {
        const trail = Math.max(TRAIL, 3.0 * g.vol);
        if (s.peak > 0 && g.px < s.peak * (1 - trail)) exit = true;
        else if (gain <= -HARD) exit = true;
        else if (heldBars >= MIN_HOLD && s.emaF < s.emaS) exit = true;
      }
      if (exit) {
        orders.push({ side: 'sell', symbol, qty: pos.qty, max_slippage_bps: MAX_SLIPPAGE_BPS });
        s.exitSeq = seq; s.entrySeq = -1; s.peak = 0; s.kind = null;
        held.delete(symbol);
      }
    }
    if (halted) return orders;
    if (scored >= WINDOW_BARS - NO_ENTRY_TAIL) return orders;

    const lockout = mod >= LOCK_START && mod < US_START;
    const inUS = mod >= US_START && mod <= US_END;
    let cashLeft = state.cash;
    const minNotional = BigInt(state.hello.fees.min_notional_quote_units);
    const tryBuy = (g: Sig, kind: 'trend' | 'mr' | 'micro', notional: bigint) => {
      if (orders.length >= state.hello.caps.max_orders_per_bar) return;
      const room = state.weightRoom(g.symbol);
      let spend = notional < room ? notional : room;
      if (spend > cashLeft) spend = cashLeft;
      if (spend < minNotional) return;
      orders.push({ side: 'buy', symbol: g.symbol, notional_quote_units: spend, max_slippage_bps: MAX_SLIPPAGE_BPS });
      cashLeft -= spend;
      held.add(g.symbol);
      const s = symOf(g.symbol);
      s.entrySeq = seq; s.peak = g.px; s.kind = kind;
    };
    const scaled = (bps: bigint) => (bps * state.equity * BigInt(Math.round(sizeScale * 1000))) / (BPS * 1000n);

    if (!lockout) {
      // Slow-trend entries (all day; trends do not respect session boundaries).
      const trendHeld = [...held].filter((x) => symOf(x).kind === 'trend').length;
      if (trendHeld < MAX_POS) {
        const cands = [...sigs.values()]
          .filter((g) => !held.has(g.symbol) && !state.positions.has(g.symbol) && seq - symOf(g.symbol).exitSeq > COOLDOWN && g.trendUp && g.mom > Math.max(MOM_MIN, 1.5 * g.vol * Math.sqrt(MOM_N / 15)))
          .sort((a, b) => b.mom - a.mom);
        for (const g of cands) {
          if ([...held].filter((x) => symOf(x).kind === 'trend').length >= MAX_POS) break;
          tryBuy(g, 'trend', scaled(SIZE_BPS));
        }
      }
      // Off-hours deep-dislocation mean reversion (one at a time, half size).
      if (!inUS) {
        for (const g of sigs.values()) {
          if (held.has(g.symbol) || state.positions.has(g.symbol)) continue;
          if (seq - symOf(g.symbol).exitSeq <= COOLDOWN) continue;
          const drop = g.px / g.med20 - 1;
          if (drop <= -Math.max(0.008, 5 * g.vol) && Math.abs(basketRet) < 0.003) {
            tryBuy(g, 'mr', scaled(MR_SIZE_BPS));
            break;
          }
        }
      }
    }

    // Trade-count backstop.
    const needPacing =
      (mod >= 13 * 60 + 30 && fillsSeen < 10) ||
      (mod >= 19 * 60 + 30 && fillsSeen < 18) ||
      (scored > 700 && fillsSeen < 14) ||
      (scored > 1100 && fillsSeen < 22);
    if (needPacing) {
      for (const symbol of ['SPYX', 'QQQX']) {
        if (held.has(symbol) || state.positions.has(symbol)) continue;
        const g = sigs.get(symbol);
        if (g === undefined) continue;
        if (seq - symOf(symbol).exitSeq <= COOLDOWN) continue;
        if (g.ret5 < 0 && g.px < g.med20) { tryBuy(g, 'micro', MICRO_NOTIONAL); break; }
      }
    }

    return orders;
  },
});
