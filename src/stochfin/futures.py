"""Executing the pairs trades with single-stock futures.

Indian cash equities cannot be held short overnight, so a real pairs book would use
single-stock futures (all the stocks in the pairs universe trade in NSE's F&O segment).
This module replays the backtest's signals as futures trades, adding the frictions
that cash returns ignore:

* Whole lots. Each stock's lot size is fixed at the start of a trading window so that
  one lot is worth about ``contract_value`` rupees; each leg is a whole number of lots,
  so the hedge ratio can only be matched approximately, and a trade that needs less
  than half a lot on either leg cannot be placed at all.
* Monthly rolls. Positions still open on the last trading day of a month are rolled
  to the next contract, paying ``roll_cost`` (a fraction of notional) on each leg.
* Margin. Each open leg ties up ``margin_rate`` of its notional, reported as a share
  of the capital allotted to the pair.

Stated assumptions (not historical contract data): futures prices move with the
adjusted spot price, so basis risk and the dividend/carry difference between the
two legs are ignored, and lot sizes follow the contract-value rule above. Returns are
on the capital allotted to each pair, as in the cash backtest, and exclude interest
on idle capital in both.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class FuturesExecution:
    capital_per_pair: float  # rupees allotted to each pair slot
    contract_value: float = 7.5e5  # rupee value of one lot when lot sizes are set
    roll_cost: float = 0.0004  # cost per leg per monthly roll, as a fraction of notional
    margin_rate: float = 0.20  # initial margin as a fraction of each leg's notional
    log: dict = field(default_factory=lambda: {"entries": 0, "skipped": 0, "rolls": 0, "hedge_error": [], "margin": []})

    def lot_size(self, price: float) -> int:
        """Shares per lot: one lot is worth about ``contract_value`` at this price."""
        return max(1, int(round(self.contract_value / price)))

    def pair_returns(self, prices: pd.DataFrame, spec, pos: np.ndarray, cost_rate: float) -> pd.Series:
        """Daily return on the pair's capital when the positions ``pos`` are traded in whole futures lots.

        ``prices`` holds the two legs for the trading window, starting at the formation's last
        close (which sets the lot sizes); ``pos[t]`` is the position held from close t to close t+1.
        """
        pa = prices[spec.a].to_numpy(dtype=float)
        pb = prices[spec.b].to_numpy(dtype=float)
        lot_a, lot_b = self.lot_size(pa[0]), self.lot_size(pb[0])
        w_a, w_b = 1 / (1 + spec.hedge), spec.hedge / (1 + spec.hedge)
        months = prices.index.to_period("M")
        month_end = np.append(months[1:] != months[:-1], False)  # last trading day of each month

        n = len(pos)
        pnl = np.zeros(n)
        q_a = q_b = 0.0  # shares held: long spread = long A, short B
        held = 0
        for t in range(n):
            if t > 0:
                pnl[t] += q_a * (pa[t] - pa[t - 1]) + q_b * (pb[t] - pb[t - 1])
            target = int(pos[t])
            if target != held:
                if q_a or q_b:  # close the open position
                    pnl[t] -= cost_rate * (abs(q_a) * pa[t] + abs(q_b) * pb[t])
                q_a = q_b = 0.0
                if target != 0:
                    self.log["entries"] += 1
                    lots_a = int(round(w_a * self.capital_per_pair / (lot_a * pa[t])))
                    lots_b = int(round(w_b * self.capital_per_pair / (lot_b * pb[t])))
                    if lots_a >= 1 and lots_b >= 1:
                        q_a, q_b = target * lots_a * lot_a, -target * lots_b * lot_b
                        pnl[t] -= cost_rate * (abs(q_a) * pa[t] + abs(q_b) * pb[t])
                        achieved = (lots_b * lot_b * pb[t]) / (lots_a * lot_a * pa[t])  # B notional per unit of A
                        self.log["hedge_error"].append(abs(achieved / spec.hedge - 1))
                    else:
                        self.log["skipped"] += 1  # less than half a lot needed on a leg: the trade cannot be placed
                held = target
            elif (q_a or q_b) and month_end[t]:
                pnl[t] -= self.roll_cost * (abs(q_a) * pa[t] + abs(q_b) * pb[t])
                self.log["rolls"] += 1
            if q_a or q_b:
                self.log["margin"].append(self.margin_rate * (abs(q_a) * pa[t] + abs(q_b) * pb[t]) / self.capital_per_pair)
        return pd.Series(pnl / self.capital_per_pair, index=prices.index)

    def summary(self, years: float) -> dict:
        margin = np.asarray(self.log["margin"])
        hedge = np.asarray(self.log["hedge_error"])
        entries = self.log["entries"]
        return {
            "entries": entries,
            "skipped_share": self.log["skipped"] / entries if entries else 0.0,
            "median_hedge_error": float(np.median(hedge)) if len(hedge) else float("nan"),
            "rolls_per_year": self.log["rolls"] / years,
            "mean_margin_while_open": float(margin.mean()) if len(margin) else 0.0,
            "peak_margin": float(margin.max()) if len(margin) else 0.0,
        }
