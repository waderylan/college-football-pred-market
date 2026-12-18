"""Join an explicitly sourced winner contract to one scheduled event."""

from collections.abc import Mapping
from datetime import timedelta
from urllib.parse import urlsplit

from satlab.core.journal import Event, Issue
from satlab.core.store import key_string, timestamp
from satlab.markets.contracts import Contract

_VENUES = {
    "kalshi": ("USD", ("kalshi.com",)),
    "polymarket": ("USD", ("polymarket.com",)),
}


def _field(game, key):
    return game[key] if isinstance(game, Mapping) else getattr(game, key)


def match_market(games, candidate, crosswalk, *, tolerance_minutes=30):
    contract_id = candidate.get("contract_id")

    def rejected(reason, game_id=None):
        return None, Issue(
            reason,
            game_id=game_id,
            contract_id=contract_id
            if isinstance(contract_id, str) and contract_id.strip()
            else None,
        )

    try:
        if type(tolerance_minutes) is not int or not 0 <= tolerance_minutes <= 180:
            return rejected("invalid_match_tolerance")
        venue = candidate["venue"]
        expected_currency, authorities = _VENUES[venue]
        venue_ids = crosswalk[venue]
        football_ids = crosswalk["espn"]
        home, away, team = (
            key_string(venue_ids[key_string(candidate[key], key)], key)
            for key in ("home_id", "away_id", "team_id")
        )
        if home == away:
            return rejected("conflicting_participants")
        season = candidate["season"]
        if type(season) is not int:
            return rejected("invalid_match_season")
        kickoff = timestamp(candidate["kickoff"], "kickoff")
        eligible = []
        for game in games.values() if isinstance(games, Mapping) else games:
            side_ids = (
                football_ids.get(_field(game, "home_id")),
                football_ids.get(_field(game, "away_id")),
            )
            if (
                set(side_ids) == {home, away}
                and _field(game, "season") == season
                and abs(timestamp(_field(game, "kickoff"), "kickoff") - kickoff)
                <= timedelta(minutes=tolerance_minutes)
            ):
                eligible.append((game, side_ids))
        if len(eligible) != 1:
            return rejected("ambiguous_market" if eligible else "unmatched_market")
        game, side_ids = eligible[0]
        game_id = _field(game, "game_id")
        side = candidate["side"]
        if side_ids != (home, away) or {"home": home, "away": away}.get(side) != team:
            return rejected("market_side_mismatch", game_id)
        source = urlsplit(candidate["rules_source"])
        if (
            source.scheme != "https"
            or source.username is not None
            or not any(
                source.hostname == host or (source.hostname or "").endswith("." + host)
                for host in authorities
            )
        ):
            return rejected("unverified_market_rules", game_id)
        rules = key_string(candidate["rules_text"], "rules_text")
        revision = key_string(candidate["mapping_revision"], "mapping_revision")
        contract = Contract(
            contract_id,
            candidate["group_id"],
            side,
            candidate["settlement_authority"],
            venue,
            candidate["currency"],
            kickoff,
            period=candidate["period"],
            line=candidate.get("line"),
            overtime_policy=candidate["overtime_policy"],
            push_terms=candidate["push_terms"],
            void_terms=candidate["void_terms"],
        )
        capture_only = candidate.get("capture_only", False)
        if type(capture_only) is not bool:
            return rejected("invalid_capture_scope", game_id)
        capture_winner = (
            capture_only
            and contract.period == "full_game"
            and contract.line is None
            and contract.overtime_policy in {"include", "unverified"}
        )
        if (
            not contract.is_winner and not capture_winner
        ) or contract.currency != expected_currency:
            return rejected("unverified_market_terms", game_id)
    except (KeyError, TypeError, ValueError, AttributeError, OverflowError):
        return rejected("missing_market_evidence")

    payload = {
        "venue": venue,
        "group_id": contract.group_id,
        "home_team": home,
        "away_team": away,
        "winner_team": team,
        "side": contract.side,
        "kickoff": contract.event_start.isoformat(),
        "season": season,
        "period": contract.period,
        "overtime_policy": contract.overtime_policy,
        "push_terms": contract.push_terms,
        "void_terms": contract.void_terms,
        "currency": contract.currency,
        "settlement_authority": contract.settlement_authority,
        "rules_source": candidate["rules_source"],
        "rules_text": rules,
        "mapping_revision": revision,
    }
    if capture_only:
        payload["capture_only"] = True
    return Event(
        "market_match", contract_id, payload, game_id=game_id, contract_id=contract_id
    ), None
