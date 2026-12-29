"""Deterministic, offline work packets. Change the revision if the prompts change."""

from random import Random

REVISION = 1
CONTROL = "control"
ORIGINAL = "original"
EVEN_PACING = "even-pacing"
# Calibrated on the Qwen3 tokenizer. Other models must report their actual input usage.
SIZES = {4096: (72, 103), 8192: (158, 221), 16384: (328, 458)}
SYSTEM = "Produce the requested deliverable in English. Use the supplied packet as your only source."

POKER = """Design and implement a small, playable, single-player five-card draw poker CLI.
Deliver a single Python 3 file using only the standard library. Use play credits with no
cash value. Design a clear text interface for a beginner playing several hands in one session.

This packet is an archive from the prototype. The three RELEASE memos are binding.
Use them to resolve the old playtest suggestions. A trace shows the first ten cards of
a fresh deck in deal order, the player input and a tester comment. Cards use ranks
23456789TJQKA and suits CDHS. The archive contains no personal data.

{packet}

Ship the game. The commands are deal, hold and quit. Also allow deal followed by ten
distinct cards for deterministic QA. A plain deal shuffles a fresh 52-card deck.
Show the first five in order. The next five supply replacements. Accept hold followed
by zero to five distinct 1-based positions to KEEP. A bare hold replaces all five.
Refill unheld positions from left to right. Print the final hand and one line of
the form RESULT <rank> <balance>. Return to deal until broke, quit or end of input.
Handle bad input and commands in the wrong phase without crashing or mutating game
state. Include short help for a new player. Never evaluate user input as code.

Return exactly one fenced python block. Start the source with a module docstring
containing your game title, how to run and play, and three separate QA receipts.
For each RELEASE example, compute the RESULT starting from a NEW game. Write each
receipt as CHECK <example ID> <rank> <balance> on its own line. Use the exact
lowercase rank labels in the release table. Include the complete runnable source."""

RULES = (
    """RELEASE / Economy
Start with 27 credits. Charge 2 once per valid deal. A payout is the total number of
credits added after the draw. No separate stake refund. End if fewer than 2 remain.
Example A / deal AS 2C 3D 4H KD 5S 9D 8S TC JC / hold 1 2 3 4""",
    """RELEASE / Scoring
Pay the strongest rank only, using these exact labels and awards in descending order.
straight_flush 49, quads 24, full_house 17, flush 11, straight 8, trips 6,
two_pair 4, pair 2, high 0. Aces may be high or low in straights. A royal is a
straight flush. Every pair pays.
Example B / deal QD 3H QS 3S 7H QC KC 8S 5D JD / hold 1 2 3 4""",
    """RELEASE / Recovery
Print ERROR on its own line for illegal input including duplicate hold positions or
duplicate cards. Allow a retry with the exact same hand, credits and undealt cards.
Quit and EOF exit cleanly even during a hand.
Example C / deal 8H 2D TH 4S QH 9H JH 2H 4H 7H / hold 1 3 3 / hold 5 1 3""",
)

DECK = """Write a five-minute slide deck for a civilian grants board on countering violent
extremism (CVE) in communities affected by Boko Haram in northeast Nigeria.
Seek a decision on a prevention pilot. Keep the focus on voluntary civilian support.
Avoid operational security advice, targeting, stereotypes and identifying details.

This is a fictional planning exercise. All consultation records, decisions and
figures are made up for this exercise. They describe proposals, never observed
results. Only three SIGNED decisions authorize commitments. The other entries are
individual suggestions. Draw on the consultation themes without treating votes or
budgets as facts. Do not invent evidence, citations, success rates or costs.

Background reading supplied by the board
[UNICEF] UNICEF Nigeria, Love in hard places. Community reintegration can involve
family support, psychosocial care and vocational support in Borno.
[UNDP] UNDP Nigeria, Rebuilding Ngarannam. Recovery work in the Lake Chad Basin
has included basic services and economic opportunities alongside reconstruction.
These summaries supply background only. Neither organization sponsors this pilot.

{packet}

Write the finished presentation in Markdown, with exactly five slides. Start each
with ## followed by its title and duration in square brackets, for example
## Why now [50s]
Give each slide two or three short bullets starting with "- " (at most 16 words
each), followed by a Notes: line and natural spoken text. No preface or appendix.
Durations must add to 300 seconds. Write 550 to 650 spoken words total, paced
to the time on each slide. Cite both [UNICEF] and [UNDP] on relevant slides.
Identify the exercise as fictional. Name Boko Haram and spell out CVE.
Open with the decision. Explain the problem and why proposed actions might help,
who leads each step and when, safeguards, what to measure and what remains uncertain.
Honor all signed decisions. Close with the specific funding request and review point."""

DECISIONS = (
    """SIGNED / Mandate
Call the proposed pilot Open Doors. It lasts 90 days. The local education council
will convene youth and women's groups in the first month to design learning support
and voluntary referrals with families. Use the program name and duration in the opening.""",
    """SIGNED / Finance
The fictional allocation is USD 18,000 for learning support, USD 9,000 for
psychosocial referrals and USD 3,000 for independent evaluation. Show all three
lines, calculate the total and request that total. Use full dollar amounts.
No other amounts are approved.""",
    """SIGNED / Safeguards and review
Require informed consent and confidential services. Offer anonymous feedback.
Publish aggregate counts only. Pause referrals after a privacy breach pending review.
At day 60 the local education council will review attendance and completed voluntary
referrals. These are access measures. They cannot establish reduced recruitment.
Restate the review day and funding request on the final slide.""",
)


def playtest(rng, index):
    cards = rng.sample([r + s for s in "CDHS" for r in "23456789TJQKA"], 10)
    held = rng.sample("12345", rng.randrange(6))
    comment = rng.choice(
        (
            "Please list the rank names in the help screen.",
            "Can the credit total appear before I choose?",
            "I confused cards to keep with cards to discard.",
            "Seeing suit letters clearly matters on this terminal.",
            "Please explain how an ace can count low.",
            "I liked the old three credit entry price.",
            "Can I get my stake back on every win?",
            "I mistook card order for the ranking of my hand.",
            "Please let me retry a typo without paying again.",
            "I want to see the final cards beside the result.",
        )
    )
    return f"Trial {index} | deal {' '.join(cards)} | hold {' '.join(held)} | {comment}"


def consultation(rng, index):
    group = rng.choice(
        (
            "Teachers",
            "Parents",
            "Youth mentors",
            "Counsellors",
            "Women's groups",
            "Health workers",
            "Librarians",
            "Apprentices",
            "School leaders",
        )
    )
    barrier, response = rng.choice(
        (
            ("travel costs", "offer transport vouchers for families"),
            ("unpredictable school hours", "agree on a regular study timetable"),
            ("confusing forms", "offer help with forms in familiar languages"),
            ("fear of stigma", "use inclusive invitations open to the whole community"),
            ("lack of trust", "let families choose a support worker"),
            ("limited reading materials", "open a shared lending library"),
            ("missed learning", "pair returning learners with volunteer tutors"),
            ("limited childcare", "provide supervised play during consultations"),
            ("accessible venues", "review access with disability advocates"),
            ("unclear complaints procedures", "explain independent feedback options"),
        )
    )
    review = rng.choice(
        (
            "Who would lead?",
            "Check staffing.",
            "Consult families first.",
            "Confirm accessibility.",
            "Seek youth input.",
            "Check ongoing costs.",
        )
    )
    return (
        f"#{index} | {group} | {barrier} | Month {rng.randint(1, 3)} "
        f"idea: {response}. USD {rng.randint(4, 45) * 100:,}. "
        f"{review}"
    )


def messages(task, size, variant=ORIGINAL):
    if task not in ("poker", "deck"):
        raise ValueError(task)
    poker = task == "poker"
    template, decisions, record = (POKER, RULES, playtest) if poker else (DECK, DECISIONS, consultation)
    if variant == EVEN_PACING and not poker:
        template = template.replace("[50s]", "[60s]")
    elif variant != ORIGINAL:
        raise ValueError(f"Unsupported variant {variant} for {task}")
    if size == CONTROL:
        packet = "\n\n".join(decisions)
    else:
        count = SIZES[size][0 if poker else 1]
        rng = Random(1701)
        rows = [record(rng, i + 1) for i in range(count)]
        for i, position in reversed(list(enumerate((count // 10, count // 2, count * 9 // 10)))):
            rows.insert(position, "\n" + decisions[i] + "\n")
        packet = "\n".join(rows)
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": template.format(packet=packet)},
    ]
