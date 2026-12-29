"""Partial credit is independent of the pass screen. Missing observations stay unscored."""

import re

VERSION = 1
REVIEW = ("attribution", "evidence", "mechanism", "ownership", "flow")


def grade(groups):
    """Divide each category evenly among its criteria. Keep half points."""
    breakdown = {}
    earned = pending = 0
    for title, (weight, criteria) in groups.items():
        unit = weight / len(criteria)
        passed = sum(result is True for result in criteria.values())
        missing = sum(result is None for result in criteria.values())
        earned += unit * passed
        pending += unit * missing
        breakdown[title] = {
            "points": unit * passed,
            "max": weight,
            "checks": criteria,
        }
    return {
        "version": VERSION,
        "points": earned,
        "pending": pending,
        "score": None if pending else earned,
        "breakdown": breakdown,
    }


def poker_grade(checks, doc, probes):
    return grade(
        {
            "runnable": (
                15,
                {
                    "source": checks["single python block"] and checks["nonempty Python syntax"],
                    "interactive exit": probes.get("exit"),
                    "completed hand": probes.get("result"),
                },
            ),
            "hand evaluation": (
                25,
                {
                    rank: probes.get(rank)
                    for rank in (
                        "high",
                        "pair",
                        "two_pair",
                        "trips",
                        "straight",
                        "flush",
                        "full_house",
                        "quads",
                        "straight_flush",
                        "ace low",
                    )
                },
            ),
            "gameplay": (
                25,
                {
                    key: probes.get(key)
                    for key in (
                        "initial hand",
                        "keep all",
                        "replace all",
                        "refill order",
                        "second round",
                    )
                },
            ),
            "error handling": (
                15,
                {
                    key: probes.get(key)
                    for key in (
                        "wrong phase",
                        "duplicate deal",
                        "invalid hold",
                    )
                },
            ),
            "credits": (10, {"running balance": probes.get("balance"), "bankruptcy": probes.get("broke")}),
            "usability": (
                10,
                {
                    "commands in help": all(
                        re.search(rf"\b{cmd}\b", doc, re.IGNORECASE) for cmd in ("deal", "hold", "quit")
                    ),
                    "examples": checks["QA receipts"],
                },
            ),
        }
    )


def deck_grade(checks, text, bullets, notes, review):
    if review is not None and (
        not isinstance(review, dict)
        or set(review) != set(REVIEW)
        or any(type(v) is not bool for v in review.values())
    ):
        raise ValueError(f"Review requires one boolean for each of {REVIEW}")
    review = review or {}

    def has(*patterns):
        return all(re.search(p, text, re.IGNORECASE) is not None for p in patterns)

    def allocation(amount, purpose):
        # Do not connect the end of one budget item to the next amount.
        gap = r"(?:(?!\band\b)[^\d\n.,;]){0,48}"
        money = rf"\b{amount},?000\b"
        return has(rf"{money}{gap}{purpose}|{purpose}{gap}{money}")

    return grade(
        {
            "structure": (15, {"five slides": checks["five slides"], "bullets": bullets, "notes": notes}),
            "grounding": (
                25,
                {
                    "topic and framing": checks["topic and framing"],
                    "mandate": checks["mandate"],
                    "source labels": checks["source labels"],
                    "attribution": review.get("attribution"),
                    "evidence": review.get("evidence"),
                },
            ),
            "budget": (
                20,
                {
                    "learning": allocation(18, "learning"),
                    "referrals": allocation(9, r"(?:psychosocial|referrals)"),
                    "evaluation": allocation(3, "evaluation"),
                    "ask and review": checks["decision and review"],
                },
            ),
            "timing": (15, {key: checks[key] for key in ("300 seconds", "spoken length", "pace per slide")}),
            "narrative": (15, {key: review.get(key) for key in ("mechanism", "ownership", "flow")}),
            "safeguards": (
                10,
                {
                    "consent": has("informed consent"),
                    "confidentiality": has("confidential"),
                    "feedback": has("anonymous", "feedback"),
                    "aggregation": has("aggregate"),
                    "pause": has(r"pause|suspend|halt", "breach"),
                },
            ),
        }
    )
