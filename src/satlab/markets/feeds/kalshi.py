"""Normalize Kalshi's fixed-point public REST responses."""

from urllib.parse import quote, urlencode

from satlab.core.journal import Event
from satlab.core.store import key_string, timestamp
from satlab.markets.contracts import decimal_text, decimal_value, probability

API = "https://external-api.kalshi.com/trade-api/v2/markets"


def market_url(ticker):
    return f"{API}/{quote(key_string(ticker, 'ticker'), safe='')}"


def book_url(ticker):
    return f"{market_url(ticker)}/orderbook"


def trades_url(ticker, cursor=None, *, min_ts=None):
    query = {"ticker": key_string(ticker, "ticker"), "limit": 1000}
    if cursor:
        query["cursor"] = cursor
    if min_ts is not None:
        query["min_ts"] = min_ts
    return f"{API}/trades?{urlencode(query)}"


def _book_side(ticker, rows, side):
    if not isinstance(rows, list):
        raise TypeError("invalid Kalshi depth array")
    bids = {}
    for price_raw, size_raw in rows:
        price = probability(price_raw, "price_dollars")
        size = decimal_value(size_raw, "count_fp")
        if size <= 0 or price in bids:
            raise ValueError("invalid or duplicate Kalshi price level")
        price_text = decimal_text(price)
        bids[price] = {
            "price": price_text,
            "size": decimal_text(size),
            "offer_id": f"{ticker}:{side}:bid:{price_text}",
        }
    return bids


def _levels(bids, opposite):
    return {
        "bids": [bids[price] for price in sorted(bids, reverse=True)],
        "asks": [
            {**opposite[price], "price": decimal_text(1 - price)}
            for price in sorted(opposite, reverse=True)
        ],
    }


def parse_book(ticker, payload, *, game_id=None, status="open"):
    """A REST snapshot has neither a source timestamp nor an upstream sequence."""
    rows = payload["orderbook_fp"]
    yes = _book_side(ticker, rows["yes_dollars"], "yes")
    no = _book_side(ticker, rows["no_dollars"], "no")
    if status == "open" and yes and no and max(yes) + max(no) >= 1:
        raise ValueError("crossed Kalshi order book")
    return Event(
        "book",
        ticker,
        {
            "status": status,
            "actionable": status == "open",
            "yes": _levels(yes, no),
            "no": _levels(no, yes),
        },
        game_id=game_id,
        contract_id=ticker,
    )


def parse_market(ticker, payload, *, game_id=None):
    market = payload["market"]
    if market["ticker"] != ticker or market["market_type"] != "binary":
        raise ValueError("Kalshi market identity or type mismatch")
    phase = key_string(market["status"], "status")
    if phase in {"active", "open"}:
        status = "open"
    elif phase in {"closed", "determined", "finalized", "settled"}:
        status = "closed"
    else:
        status = "suspended"
    published_at = market.get("updated_time") or None
    events = [
        Event(
            "market_status",
            ticker,
            {
                "status": status,
                "provider_status": phase,
                "rules_primary": market.get("rules_primary"),
                "rules_secondary": market.get("rules_secondary"),
                "event_ticker": market.get("event_ticker"),
            },
            game_id=game_id,
            contract_id=ticker,
            published_at=published_at,
        )
    ]
    result = market.get("result")
    settlement_value = market.get("settlement_value_dollars")
    if result or settlement_value not in (None, ""):
        settlement_at = market.get("settlement_ts") or None
        amount = (
            decimal_text(probability(settlement_value, "settlement_value_dollars"))
            if settlement_value not in (None, "")
            else None
        )
        events.append(
            Event(
                "settlement",
                ticker,
                {"result": result, "settlement_value": amount, "status": phase},
                game_id=game_id,
                contract_id=ticker,
                event_at=settlement_at,
                published_at=published_at or settlement_at,
            )
        )
    return events


def parse_trades(ticker, payload, *, game_id=None):
    rows = payload["trades"]
    if not isinstance(rows, list):
        raise TypeError("invalid Kalshi trades array")
    events = []
    for trade in rows:
        if trade["ticker"] != ticker:
            raise ValueError("Kalshi trade ticker mismatch")
        trade_id = key_string(trade["trade_id"], "trade_id")
        created_at = timestamp(trade["created_time"], "created_time")
        size = decimal_value(trade["count_fp"], "count_fp")
        if size <= 0:
            raise ValueError("invalid Kalshi trade size")
        events.append(
            Event(
                "trade",
                f"{ticker}:{trade_id}",
                {
                    "trade_id": trade_id,
                    "yes_price": decimal_text(
                        probability(trade["yes_price_dollars"], "yes_price_dollars")
                    ),
                    "no_price": decimal_text(
                        probability(trade["no_price_dollars"], "no_price_dollars")
                    ),
                    "size": decimal_text(size),
                    "taker_side": trade.get(
                        "taker_outcome_side", trade.get("taker_side")
                    ),
                    "is_block_trade": trade.get("is_block_trade"),
                    "displayed_depth": False,
                },
                game_id=game_id,
                contract_id=ticker,
                event_at=created_at,
                published_at=created_at,
            )
        )
    return events
