"""Summarize an ESPN archive play for historical and live displays."""

import re

SOURCE_FIELDS = (
    "start.team.id",
    "end.team.id",
    "start.yardLine",
    "end.yardLine",
    "type.text",
    "kickoff_play",
    "kickoff_tb",
    "kickoff_fair_catch",
    "kickoff_downed",
    "kickoff_oob",
    "kickoff_onside",
    "punt_tb",
    "punt_fair_catch",
    "punt_downed",
    "punt_oob",
    "scoring_play",
    "isTurnover",
    "turnover_vec",
    "downs_turnover",
    "homeScore",
    "awayScore",
    "isPenalty",
    "penalty_flag",
    "penalty_enforcement",
    "penalty_negated_play",
    "penalty_no_play",
    "penalty_offset",
    "penalty_declined",
    "penalty_all_declined",
    "penalty_detail",
    "penalty_team_id",
    "yds_penalty",
    "penalty_spot_yardline",
    "penalty_spot_side",
    "orig_play_type",
    "rush",
    "pass",
    "pass_attempt",
    "completion",
    "sack",
    "touchdown",
    "stat_yardage",
    "pos_team_id",
    "start_home_score",
    "start_away_score",
    "start_down",
    "start_distance",
)

_ADMINISTRATIVE = {
    "timeout": "Timeout",
    "official timeout": "Timeout",
    "end of period": "End of period",
    "end of quarter": "End of period",
    "end of half": "End of half",
    "end of game": "End of game",
    "review": "Review",
    "replay review": "Review",
    "administrative": "Administrative",
}
_ATTEMPT = re.compile(
    r"\b(?:rush(?:es)?\s+(?:left|middle|right|for)|pass(?:es)?\s+"
    r"(?:complete|incomplete|intercepted)|sacked\b|punts?\s+\d+\s+yards|"
    r"kickoffs?\s+\d+\s+yards)\b",
    re.IGNORECASE,
)
_PENALTY_MARKER = re.compile(r"\bPENALTY(?=\s+[A-Z0-9][A-Z0-9-]{1,9}\b)")
_NO_PLAY = re.compile(r"(?:^|[.,;(-]\s*)NO PLAY(?=\s*(?:[.,;)]|$))", re.IGNORECASE)
_PENALTY_DETAIL = re.compile(
    r"^\s*(?P<team>[\w-]+)\s+(?P<name>[A-Za-z][A-Za-z :'-]*?)"
    r"(?=\s*(?:\(|\d+\s+yards?\b|declined\b|offset(?:ting|s)?\b|[.;]|$))",
    re.IGNORECASE,
)
_PENALTY_YARDS = re.compile(r"(?<!\w)(\d{1,2})\s+(?:yards?|yds?)\b", re.IGNORECASE)
_ENFORCED_SPOT = re.compile(
    r"\b(?:to(?:\s+the)?|ball\s+at)\s+([A-Z][A-Z0-9-]*?)\s*(\d{1,2})\b",
    re.IGNORECASE,
)
_KICK_OUTCOMES = {
    "tb": ("Touchback", r"\btouchback\b"),
    "fair_catch": ("Fair catch", r"\bfair catch\b"),
    "downed": ("Downed", r"\bdowned\b"),
    "oob": ("Out of bounds", r"\bout of bounds\b"),
}


def _bounded(value, low, high):
    return value if value is not None and low <= value <= high else None


def _action(play_type, row):
    if row.get("kickoff_play") or play_type.startswith("kickoff"):
        return "Kickoff"
    if "punt" in play_type:
        return "Punt"
    if "field goal" in play_type:
        return "Field goal"
    if "extra point" in play_type:
        return "Extra point"
    if "conversion" in play_type or play_type.startswith("two point"):
        return "Conversion"
    if row.get("sack") or play_type == "sack":
        return "Sack"
    if row.get("rush") or play_type.startswith(("rush", "kneel")):
        return "Rush"
    if (
        row.get("pass_attempt")
        or row.get("pass")
        or play_type.startswith(("pass", "interception", "spike"))
    ):
        return "Pass"
    return None


def _yard_line(side, yards):
    if yards == 50:
        return 50
    if side in ("home", "away") and _bounded(yards, 0, 49) is not None:
        return yards if side == "home" else 100 - yards
    return None


def _penalty(row, play_type, clauses, team_sides, game, no_play, inferred):
    enforcement = row.get("penalty_enforcement")
    if not (
        enforcement
        or clauses
        or play_type == "penalty"
        or row.get("isPenalty")
        or row.get("penalty_flag")
    ):
        return None
    status = "unknown"
    if row.get("penalty_offset") or enforcement == "offsetting":
        status = "offsetting"
    elif (
        row.get("penalty_declined")
        or row.get("penalty_all_declined")
        or enforcement == "declined"
    ):
        status = "declined"
    elif enforcement in ("no_play", "negating_foul", "play_stands"):
        status = "accepted"

    # A single marked clause provides a fallback. Multiple fouls can carry
    # separate decisions, and a distance alone does not establish enforcement.
    clause = clauses[0] if len(clauses) == 1 else ""
    name = row.get("penalty_detail") or None
    team = row.get("penalty_team_id")
    team = team if team in (game["home_id"], game["away_id"]) else None
    yards = _bounded(row.get("yds_penalty"), 1, 100)
    spot = _yard_line(row.get("penalty_spot_side"), row.get("penalty_spot_yardline"))
    detail = _PENALTY_DETAIL.match(clause)
    if detail and (side := team_sides.get(detail["team"].upper())):
        if name is None:
            name = detail["name"].strip()
            inferred.append("penalty.name")
        if team is None:
            team = game[f"{side}_id"]
            inferred.append("penalty.team_id")
    if yards is None and (match := _PENALTY_YARDS.search(clause)):
        yards = int(match[1])
        inferred.append("penalty.yards")
    if spot is None and (match := _ENFORCED_SPOT.search(clause)):
        spot = _yard_line(team_sides.get(match[1].upper()), int(match[2]))
        if spot is not None:
            inferred.append("penalty.spot")
    if status == "unknown":
        if re.search(r"\boffset(?:ting|s)?\b", clause, re.IGNORECASE):
            status = "offsetting"
            inferred.append("penalty.status")
        elif re.search(r"\bdeclined\b", clause, re.IGNORECASE):
            status = "declined"
            inferred.append("penalty.status")
        elif spot is not None or (no_play and name and yards is not None):
            status = "accepted"
            if "penalty.spot" in inferred or "no_play" in inferred:
                inferred.append("penalty.status")
    if status == "offsetting":
        inferred[:] = [
            key
            for key in inferred
            if key == "penalty.status" or not key.startswith("penalty.")
        ]
        return {
            "status": status,
            "name": None,
            "team_id": None,
            "yards": None,
            "spot": None,
        }
    if status == "declined":
        spot = None
        if "penalty.spot" in inferred:
            inferred.remove("penalty.spot")
    return {
        "status": status,
        "name": name,
        "team_id": team,
        "yards": yards,
        "spot": spot,
    }


def _result(play_type, action, scoring, turnover):
    if scoring and "touchdown" in play_type:
        return "Touchdown"
    if "interception" in play_type and turnover:
        return "Interception"
    if turnover:
        return "Fumble lost" if "fumble" in play_type else "Turnover"
    if scoring and "safety" in play_type:
        return "Safety"
    if play_type.endswith("good") and scoring:
        return "Good"
    if play_type.endswith("missed"):
        return "Missed"
    if play_type.startswith("blocked"):
        return "Blocked"
    if action == "Pass":
        if "incomplet" in play_type:
            return "Pass incomplete"
        if "completion" in play_type or "reception" in play_type:
            return "Pass complete"
    if play_type.startswith("fumble"):
        return "Fumble"
    return "Score" if scoring else "Result unknown"


def _kick_result(row, kind, play_type, description, inferred):
    if "team fumble recovery" in play_type:
        return "Kicking team recovered"
    if play_type.startswith(f"{kind} return"):
        return "Returned"
    for flag, (label, _) in _KICK_OUTCOMES.items():
        if row.get(f"{kind}_{flag}"):
            return label
    if row.get("kickoff_onside") and kind == "kickoff":
        return "Onside kick"
    for label, marker in (
        *_KICK_OUTCOMES.values(),
        ("Returned", r"\breturn(?:ed)?\s+(?:for\s+)?-?\d+\s+yards?\b"),
        ("Onside kick", r"\bonside kickoff\b"),
    ):
        if re.search(marker, description, re.IGNORECASE):
            inferred.append("result")
            return label
    return "Result unknown"


def summarize_play(row, game, event, abbreviations):
    """Keep display inference separate from the recorded play and model inputs."""
    participants = (game["home_id"], game["away_id"])
    team_sides = {abbr.upper(): side for side, abbr in abbreviations.items() if abbr}
    inferred = []
    play_type = event["type"].strip().lower()
    original_type = (row.get("orig_play_type") or "").strip().lower()
    action = _action(play_type, row) or _action(original_type, row)
    description, *clauses = _PENALTY_MARKER.split(event["text"])
    enforcement = row.get("penalty_enforcement")
    no_play = bool(
        row.get("penalty_no_play")
        or row.get("penalty_negated_play")
        or play_type == "no play"
        or enforcement in ("no_play", "negating_foul")
    )
    if not no_play and _NO_PLAY.search(event["text"]):
        no_play = True
        inferred.append("no_play")
    penalty = _penalty(row, play_type, clauses, team_sides, game, no_play, inferred)
    if penalty and penalty["status"] == "offsetting":
        no_play = True
    if action is None and penalty and (match := _ATTEMPT.search(description)):
        label = match[0].split()[0].lower()
        action = next(
            prefix.title()
            for prefix in ("rush", "pass", "sack", "punt", "kickoff")
            if label.startswith(prefix)
        )
        inferred.append("action")

    admin = _ADMINISTRATIVE.get(play_type)
    kickoff = action == "Kickoff"
    kick = action in ("Kickoff", "Punt")
    start_team = row.get("start.team.id")
    start_team = start_team if start_team in participants else None
    end_team = row.get("end.team.id")
    end_team = end_team if end_team in participants else None
    kicking_team = start_team if kick else None
    receiver = (
        next((team for team in participants if team != kicking_team), None)
        if kicking_team
        else None
    )
    offense = None if kickoff or admin else event["team_id"]
    start_spot = event["start"]
    end_spot = event["end"]
    after_scores = event["home_score"], event["away_score"]
    if no_play:
        after_scores = event["home_before"], event["away_before"]
        if penalty and penalty["status"] == "accepted":
            if penalty["spot"] is not None:
                end_spot = penalty["spot"]
                if "penalty.spot" in inferred:
                    inferred.append("after.spot")
            elif (
                end_team is not None
                and end_team == offense
                and row.get("yds_penalty")
                and not event["scoring"]
                and not event["turnover"]
            ):
                penalty["spot"] = end_spot
            else:
                end_spot = None
        else:
            end_spot = None
        end_team = offense
    # Archives can mark change-of-possession on ordinary kicks. Keep kicks
    # separate from takeaways and use the explicit end team for transitions.
    turnover_on_downs = bool(
        row.get("downs_turnover")
        and offense is not None
        and end_team is not None
        and offense != end_team
        and not kick
    )
    turnover = (
        not no_play
        and not admin
        and bool(
            ("interception" in play_type)
            or ("fumble recovery (opponent)" in play_type)
            or turnover_on_downs
            or (event["turnover"] and action not in ("Kickoff", "Punt"))
        )
    )
    scoring = not no_play and not admin and event["scoring"]
    gain = (
        event["yards"]
        if not no_play
        and not admin
        and (not turnover or turnover_on_downs)
        and play_type != "penalty"
        and action in ("Rush", "Pass", "Sack")
        else None
    )
    if no_play:
        result = "No play"
    elif admin:
        result = admin
    elif turnover_on_downs:
        result = "Turnover on downs"
    elif play_type == "penalty":
        result = "Penalty"
    else:
        result = _result(play_type, action, scoring, turnover)
        if result == "Result unknown" and gain is not None:
            result = "No gain" if gain == 0 else f"{gain:+d} yd"
        elif result == "Result unknown" and kick:
            result = _kick_result(row, action.lower(), play_type, description, inferred)
    return {
        "action": action or ("Administrative" if admin else "Action unknown"),
        "result": result,
        "no_play": no_play,
        "before": {
            "team_id": offense if offense in participants else None,
            "spot": start_spot,
            "home_score": event["home_before"],
            "away_score": event["away_before"],
        },
        "after": {
            "team_id": end_team,
            "spot": end_spot,
            "home_score": after_scores[0],
            "away_score": after_scores[1],
        },
        "down": None if kickoff or admin else event["down"],
        "distance": None if kickoff or admin else event["distance"],
        "gain": gain,
        "turnover": bool(turnover),
        "scoring": bool(scoring),
        "kicking_team_id": kicking_team,
        "receiving_team_id": receiver,
        "penalty": penalty,
        "inferred_from_text": inferred,
    }
