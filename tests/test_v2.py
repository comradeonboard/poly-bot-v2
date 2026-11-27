import time

from app.config import Settings
from app.maker import Inventory
from app.models import Quote
from app.v2 import EdgeState, update_fair, v2_quote


def settings():
    return Settings(
        fair_gain=0.5,
        book_weight=0.0,
        edge_threshold=0.02,
        hedge_threshold=0.18,
        min_turnover=0.0,
        quote_offset=0.01,
        inventory_skew=0.03,
        min_price=0.05,
        max_price=0.95,
        fee_buffer=0.01,
    )


def test_fair_filter_moves_toward_book():
    state = EdgeState()
    quote = Quote("m", 0.40, 0.44, 0.56, 0.60)
    update_fair(state, quote, settings(), time.time())
    assert 0.40 < state.fair < 0.44


def test_up_cheap_posts_up_bid_only():
    state = EdgeState(fair=0.48, oscillator=0.05, initialized=True)
    inv = Inventory("m", window_end=time.time() + 300)
    quote = Quote("m", 0.42, 0.44, 0.56, 0.58)
    up, down, reason = v2_quote(state, inv, quote, settings(), time.time(), fresh=True)
    assert up > 0
    assert down == 0
    assert "up cheap" in reason


def test_heavy_inventory_posts_hedge_side():
    state = EdgeState(fair=0.48, oscillator=0.05, initialized=True)
    inv = Inventory(
        "m", yes_shares=20, yes_cost=8.0, no_shares=5, no_cost=2.5,
        window_end=time.time() + 300,
    )
    quote = Quote("m", 0.42, 0.44, 0.56, 0.58)
    up, down, reason = v2_quote(state, inv, quote, settings(), time.time(), fresh=True)
    assert up == 0
    assert down > 0
    assert "hedge" in reason
