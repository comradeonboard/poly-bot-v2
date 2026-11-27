"""v2 two-sided inventory machine: fair probability, edge oscillator, hedging.

The development in the reference video is not a directional sniper. It keeps a
fair Up probability, compares it with the book, buys the cheap side, and then
leans the next quote toward the side that reduces inventory imbalance. Matched
Up and Down pairs are merged back into collateral so the machine does not hold
directional risk across a window close.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

from .config import Settings
from .maker import Inventory
from .models import Quote

MIN_P = 0.02
MAX_P = 0.98


@dataclass
class EdgeState:
    logit: float = 0.0
    initialized: bool = False
    last_update: float = 0.0
    fair: float = 0.5
    oscillator: float = 0.0
    turnover: float = 0.0


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _logit(probability: float) -> float:
    p = _clamp(probability, MIN_P, MAX_P)
    return math.log(p / (1.0 - p))


def _sigmoid(value: float) -> float:
    return 1.0 / (1.0 + math.exp(-_clamp(value, -12.0, 12.0)))


def update_fair(state: EdgeState, quote: Quote, settings: Settings, now: float) -> float:
    """State-space style filter on log probability, then a book imbalance tilt."""
    observation = _logit(quote.mid)
    if not state.initialized:
        state.logit = observation
        state.initialized = True
    else:
        state.logit += settings.fair_gain * (observation - state.logit)
    state.fair = _sigmoid(state.logit + settings.book_weight * quote.imbalance)
    state.oscillator = state.fair - quote.mid
    state.last_update = now
    return state.fair


def turnover_score(state: EdgeState, inventory: Inventory, quote: Quote, settings: Settings) -> float:
    """Capital turnover: returned dollar per dollar of pair cost per hour."""
    pair_cost = quote.yes_ask + quote.no_ask
    remaining = max(1.0, inventory.window_end - time.time()) if inventory.window_end else 300.0
    tau_hours = max(remaining / 3600.0, 1.0 / 3600.0)
    gross = max(0.0, 1.0 - pair_cost - settings.fee_buffer)
    return gross / (max(pair_cost, 0.05) * tau_hours)


def v2_quote(
    state: EdgeState,
    inventory: Inventory,
    quote: Quote,
    settings: Settings,
    now: float,
    fresh: bool = False,
) -> tuple[float, float, str]:
    """Return (up_bid, down_bid, reason). One side is zero when there is no edge."""
    if not fresh:
        update_fair(state, quote, settings, now)
    if state.fair <= 0 or state.oscillator is None:
        return 0.0, 0.0, ""

    total = inventory.yes_shares + inventory.no_shares
    tilt = inventory.residual / total if total else 0.0
    imbalance = abs(tilt)

    if imbalance >= settings.hedge_threshold:
        side = "NO" if tilt > 0 else "YES"
        reason = f"hedge {side.lower()} residual {tilt:+.2f}"
    elif state.oscillator >= settings.edge_threshold:
        side = "YES"
        reason = f"up cheap: fair {state.fair:.3f} vs book {quote.mid:.3f}"
    elif state.oscillator <= -settings.edge_threshold:
        side = "NO"
        reason = f"down cheap: fair {state.fair:.3f} vs book {quote.no_mid:.3f}"
    else:
        return 0.0, 0.0, f"no edge {state.oscillator:+.3f}"

    if inventory.pair_cost > 0 and inventory.pair_cost > settings.pair_target:
        return 0.0, 0.0, "pair cost above target"
    if turnover_score(state, inventory, quote, settings) < settings.min_turnover:
        return 0.0, 0.0, "turnover below target"

    fair_price = state.fair if side == "YES" else 1.0 - state.fair
    skew = settings.inventory_skew * tilt * (1 if side == "YES" else -1)
    price = min(quote.mid if side == "YES" else quote.no_mid, fair_price)
    price -= settings.quote_offset + skew
    price = _clamp(price, settings.min_price, settings.max_price)
    up_price = round(price, 2) if side == "YES" else 0.0
    down_price = round(price, 2) if side == "NO" else 0.0
    return up_price, down_price, reason
