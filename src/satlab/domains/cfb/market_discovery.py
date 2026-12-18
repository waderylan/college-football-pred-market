"""Find capture mappings for one ESPN game on Kalshi and Polymarket.

Team identity reuses the reviewed sportswatch table and its rules: a label must
resolve to exactly one team, and a Kalshi team ID must agree with its label.
"""

import json
import re
from datetime import timedelta
from functools import lru_cache
from importlib.resources import files
from urllib.parse import urlencode

from satlab.core.store import timestamp

KALSHI_EVENTS = "https://external-api.kalshi.com/trade-api/v2/events"
POLYMARKET_EVENTS = "https://gamma-api.polymarket.com/events"
KALSHI_SERIES = "KXNCAAFGAME"
POLYMARKET_TAG = "cfb"
START_TOLERANCE = timedelta(minutes=30)
MAX_PAGES = 20
POLYMARKET_PAGE = 25


def words(value):
    return " ".join(re.findall(r"[a-z0-9]+", str(value).casefold()))


@lru_cache(maxsize=1)
def _index():
    data = json.loads(
        files("satlab.domains.cfb").joinpath("market_teams.json").read_text("utf8")
    )
    by_id = {team["kalshi_id"]: team for team in data["teams"]}
    aliases = {}
    for team in data["teams"]:
        for alias in {words(a) for a in [team["name"], *team["aliases"]]}:
            aliases.setdefault(alias, []).append(team)
    return by_id, aliases


def participant(label, *, kalshi_id=None):
    """Return the one reviewed team for a label or Kalshi ID, else None."""
    by_id, aliases = _index()
    if kalshi_id:
        return by_id.get(kalshi_id)
    matches = aliases.get(words(label or ""), [])
    return matches[0] if len(matches) == 1 else None


def espn_team(team):
    """Resolve an ESPN competitor team from all of its labels; conflicts fail."""
    labels = [
        team.get(key)
        for key in ("displayName", "shortDisplayName", "name", "abbreviation")
    ]
    if team.get("location") and team.get("name"):
        labels.append(f"{team['location']} {team['name']}")
    labels.append(team.get("location"))
    found = {
        hit["kalshi_id"]: hit
        for label in labels
        if label and (hit := participant(label))
    }
    return next(iter(found.values())) if len(found) == 1 else None


def espn_game(event):
    """Game identity from one ESPN scoreboard or summary event."""
    competition = (event.get("competitions") or [event.get("header", {})])[0]
    sides = {}
    for competitor in competition.get("competitors", []):
        team = competitor.get("team", {})
        sides[competitor.get("homeAway")] = (str(team.get("id")), espn_team(team))
    if set(sides) != {"home", "away"}:
        return None
    return {
        "game_id": str(event["id"]),
        "season": int(event["season"]["year"]),
        "kickoff": timestamp(competition.get("date") or event["date"], "kickoff"),
        "home": sides["home"],
        "away": sides["away"],
    }


def _winner_market(market, title):
    label = market.get("yes_sub_title")
    return (
        isinstance(label, str)
        and market.get("market_type", "binary") == "binary"
        and market.get("floor_strike") is None
        and market.get("cap_strike") is None
        and words(market.get("title", "")) in {words(label + " wins"), words(title)}
    )


def kalshi_contracts(event):
    """Map team ID to (ticker, rules) for a two-team winner event, else {}."""
    found = {}
    for market in event.get("markets") or []:
        if market.get("event_ticker") != event.get(
            "event_ticker"
        ) or not _winner_market(market, event.get("title", "")):
            continue
        label = market["yes_sub_title"]
        strike = market.get("custom_strike") or {}
        team = participant(label, kalshi_id=strike.get("football_team"))
        by_label = participant(label)
        if team is None or (by_label and by_label["kalshi_id"] != team["kalshi_id"]):
            continue
        rules = "\n".join(
            text
            for text in (market.get("rules_primary"), market.get("rules_secondary"))
            if text
        )
        found[team["kalshi_id"]] = (market["ticker"], rules)
    return found if len(found) == 2 else {}


def polymarket_contracts(event):
    """Map team ID to (token, market) for the full-game moneyline, else {}."""
    for market in event.get("markets") or []:
        if market.get("sportsMarketType") != "moneyline" or market.get("closed"):
            continue
        try:
            labels = json.loads(market.get("outcomes") or "null")
            tokens = json.loads(market.get("clobTokenIds") or "null")
        except ValueError:
            continue
        if not (isinstance(labels, list) and isinstance(tokens, list)):
            continue
        teams = [participant(label) for label in labels]
        if len(labels) != 2 or len(tokens) != 2 or None in teams:
            continue
        if teams[0]["kalshi_id"] == teams[1]["kalshi_id"]:
            continue
        return {
            team["kalshi_id"]: (str(token), market)
            for team, token in zip(teams, tokens, strict=True)
        }
    return {}


def _base(game, revision):
    home, away = game["home"][1]["kalshi_id"], game["away"][1]["kalshi_id"]
    return {
        "home_id": home,
        "away_id": away,
        "season": game["season"],
        "kickoff": game["kickoff"].isoformat(),
        "period": "full_game",
        "currency": "USD",
        "capture_only": True,
        "mapping_revision": revision,
    }


def mappings(game, kalshi_events, polymarket_events):
    """Capture-only mappings and crosswalk for one game, with skip reasons."""
    if game["home"][1] is None or game["away"][1] is None:
        return None, ["espn_team_not_reviewed"]
    teams = {game["home"][1]["kalshi_id"]: "home", game["away"][1]["kalshi_id"]: "away"}
    revision = f"auto-{game['game_id']}-v1"
    rows, skipped = [], []

    kalshi = [
        c for e in kalshi_events if (c := kalshi_contracts(e)).keys() == teams.keys()
    ]
    if len(kalshi) != 1:
        skipped.append("kalshi_ambiguous" if kalshi else "kalshi_unmatched")
    else:
        for team_id, (ticker, rules) in kalshi[0].items():
            group = ticker.rsplit("-", 1)[0]
            rows.append(
                _base(game, revision)
                | {
                    "venue": "kalshi",
                    "contract_id": ticker,
                    "group_id": group,
                    "side": teams[team_id],
                    "team_id": team_id,
                    "settlement_authority": "Kalshi official final result",
                    "rules_source": "https://kalshi.com/markets/kxncaafgame/x/"
                    + group.lower(),
                    "rules_text": rules,
                    "overtime_policy": "unverified",
                    "push_terms": "unverified",
                    "void_terms": "fair_price"
                    if "fair price" in rules.casefold()
                    else "unverified",
                }
            )

    poly = []
    for event in polymarket_events:
        found = polymarket_contracts(event)
        if found.keys() != teams.keys():
            continue
        market = next(iter(found.values()))[1]
        start = market.get("gameStartTime") or event.get("startTime")
        if (
            start
            and abs(timestamp(start, "start") - game["kickoff"]) <= START_TOLERANCE
        ):
            poly.append(found)
    if len(poly) != 1:
        skipped.append("polymarket_ambiguous" if poly else "polymarket_unmatched")
    else:
        for team_id, (token, market) in poly[0].items():
            text = market.get("description") or ""
            split = "50-50" in text
            rows.append(
                _base(game, revision)
                | {
                    "venue": "polymarket",
                    "contract_id": token,
                    "group_id": market["conditionId"],
                    "side": teams[team_id],
                    "team_id": team_id,
                    "settlement_authority": market.get("resolutionSource")
                    or "Polymarket resolution",
                    "rules_source": "https://polymarket.com/market/" + market["slug"],
                    "rules_text": text,
                    "overtime_policy": "include"
                    if "overtime" in text.casefold()
                    else "unverified",
                    "push_terms": "split_payout" if split else "unverified",
                    "void_terms": "split_payout" if split else "unverified",
                }
            )
    crosswalk = {
        "espn": {
            game[side][0]: game[side][1]["kalshi_id"] for side in ("home", "away")
        },
        "kalshi": {key: key for key in teams},
        "polymarket": {key: key for key in teams},
    }
    return {"market_mappings": rows, "team_crosswalk": crosswalk}, skipped


def fetch_events(get):
    """All open Kalshi and Polymarket college football events, bounded by page."""
    kalshi, cursor = [], None
    for _ in range(MAX_PAGES):
        query = {
            "series_ticker": KALSHI_SERIES,
            "status": "open",
            "with_nested_markets": "true",
            "limit": 200,
        } | ({"cursor": cursor} if cursor else {})
        page = json.loads(get(KALSHI_EVENTS + "?" + urlencode(query)))
        kalshi += page.get("events") or []
        cursor = page.get("cursor")
        if not cursor:
            break
    poly = []
    for page_number in range(MAX_PAGES):
        query = {
            "tag_slug": POLYMARKET_TAG,
            "closed": "false",
            "limit": POLYMARKET_PAGE,
            "offset": POLYMARKET_PAGE * page_number,
        }
        page = json.loads(get(POLYMARKET_EVENTS + "?" + urlencode(query)))
        poly += page
        if len(page) < POLYMARKET_PAGE:
            break
    return kalshi, poly


def discover(game_id, get):
    """Build settings fields for one ESPN game using a raw HTTP GET callable."""
    from satlab.domains.cfb.espn import BASE_URL

    summary = json.loads(get(f"{BASE_URL}/summary?event={int(game_id)}"))
    header = summary["header"]
    game = espn_game(
        {
            "id": header["id"],
            "season": header["season"],
            "date": header["competitions"][0]["date"],
            "competitions": header["competitions"],
        }
    )
    if game is None or game["game_id"] != str(game_id):
        return None, ["espn_game_unavailable"]
    return mappings(game, *fetch_events(get))
