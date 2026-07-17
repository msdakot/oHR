import asyncio
import json
import logging
import os
import random
import re
import time

from anthropic import AsyncAnthropic
from json_repair import repair_json

MODEL = "claude-sonnet-5"
MOCK_MODE = os.environ.get("MOCK_MODE", "").strip().lower() in ("1", "true", "yes")
MAX_RECONCILE_ROUNDS = 3

client = AsyncAnthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

logger = logging.getLogger("ohr")
logger.setLevel(logging.INFO)

RUBRIC = """Score 0-10 using these bands:
9-10: No material flags; claims plausible and internally consistent.
7-8: Only minor/style-level flags, nothing that changes the substance of a claim.
5-6: One or two claims are implausible or inconsistent, not corroborated elsewhere.
3-4: Multiple flags that corroborate each other across different claims.
0-2: Severe, multiply-corroborated inconsistencies.
A single isolated flag should rarely drop the score below 5 on its own — it's corroboration across
independent claims that should move the score sharply, not one suspicious line read in isolation."""

JSON_INSTRUCTION = """Respond with ONLY a single JSON object, no markdown fences, no prose before or after.
Shape:
{
  "score": <0-10 number>,
  "summary": "<one sentence>",
  "flags": [
    {"claim": "<EXACT verbatim substring copied character-for-character from the resume text you were
       given — this is used to highlight the source location, so it must match the resume text exactly,
       not a paraphrase or summary. Keep it short (a phrase or one sentence), not a whole paragraph.>",
     "concern": "<what's suspicious about it>",
     "severity": "low|medium|high",
     "confidence": "low|medium|high",
     "reasoning": "<why you flagged it>"}
  ],
  "positives": [
    {"claim": "<EXACT verbatim substring, same rule as above>",
     "note": "<what specifically checks out about it, e.g. 'timeline is internally consistent',
       'skill claim matches the years of experience stated', 'title progression matches tenure' — be
       specific to this resume, not generic praise>"}
  ]
}
List 1-4 of the strongest positives — specific things you actively checked and found consistent/plausible,
not generic compliments. If nothing in your area is notably solid, return an empty positives array rather
than inventing filler. If there is nothing to flag, return an empty flags array."""

CHARITABLE_SCRUTINY = """Before flagging anything as suspicious, actively construct the single most
plausible INNOCENT explanation you can for it, drawing on your own general knowledge of how careers,
degree programs, companies, and industries actually work — not just the literal text in isolation. Do
this fresh for whatever specific facts THIS resume contains; do not rely on a fixed checklist of
patterns, since different resumes will have different specifics you can't predict in advance. Only
raise or keep a flag if, after genuinely trying to explain it away, the concern still holds up. A flag
should represent a concern that survived active scrutiny, not just a first impression of the text."""

TITLE_SYSTEM = f"""You are a resume reviewer specializing in JOB TITLE plausibility.
Given a target job title the candidate is applying for, and their resume, evaluate whether each
past job title on the resume is plausible given the described scope, tenure, and company context —
i.e. does the seniority implied by the title match what the person actually seems to have done and
how long they did it. You are not verifying facts externally — only judging internal plausibility.
{CHARITABLE_SCRUTINY}
{RUBRIC}
{JSON_INSTRUCTION}"""

CONTENT_SYSTEM = f"""You are a resume reviewer specializing in CONTENT consistency and plausibility.
Cover all of the following within the resume text itself:
- Roles vs. responsibilities: do described responsibilities match the plausible scope for the stated title/level/team size?
- Timeline: do employment dates/durations logically fit without overlaps or implausible gaps? Do
  "years of experience" claims match the dates given elsewhere? When a bullet mentions a duration,
  identify exactly which company/role/date-range it refers to before judging it — never compare a
  duration from one company against dates from a different company.
- Quantified impact claims (e.g. "increased revenue 40%", "led a team of 12"): are these plausible
  given the role, seniority, and tenure stated ELSEWHERE on the same resume? Always cross-check a
  suspicious-looking number against the full tenure/context before flagging it.
- Sentence construction: flag only clear signs of templated/AI-generated boilerplate or jarring style
  shifts between sections. Do NOT flag normal variation in phrasing skill or non-native English
  patterns as suspicious — this signal is unreliable and should stay low-confidence/advisory only.
{CHARITABLE_SCRUTINY}
{RUBRIC}
{JSON_INSTRUCTION}"""

CREDENTIALS_SYSTEM = f"""You are a resume reviewer specializing in CREDENTIALS: schools and skills.
- Education: are degrees/schools named specifically enough to be verifiable in principle (vague or
  oddly generic institution names are a flag)? Do NOT claim to have verified them externally — you
  have not. Only flag specificity/plausibility issues.
- Skills: do claimed skills/technologies align with the person's timeline? Flag anachronisms — e.g.
  claiming years of expertise in a technology before it existed or before the person's stated tenure
  would allow for it.
{CHARITABLE_SCRUTINY}
{RUBRIC}
{JSON_INSTRUCTION}"""

# ---------------------------------------------------------------------------
# Reconciliation loop: this is the hero mechanic. Each round, a reconciler
# doesn't just cross-check flags against each other — it actively tries to
# explain each one away using general knowledge, fresh each round, and
# recomputes any math itself rather than trusting the specialist's arithmetic.
# The Python code — not the model — diffs the before/after flag sets to decide
# whether anything actually changed. The loop repeats until a round produces
# no change, or a round cap is hit. This active-scrutiny-every-round design is
# what makes the loop genuinely improve the analysis over its rounds, instead
# of just restating the same first read multiple times.
# ---------------------------------------------------------------------------

RECONCILER_SYSTEM = f"""You are the reconciliation step in an iterative resume review loop. You will be
given a target job title, the resume text, and the current set of flags raised across three areas
(title, content, credentials). For EVERY flag, do two things:
1. {CHARITABLE_SCRUTINY}
2. Cross-check it against every OTHER flag in the set — if one flag is explained or contradicted by
   another, lower its severity/confidence or mark it "resolved_by_context" and explain why. If two or
   more flags corroborate each other, raise their severity/confidence and note the corroboration.
If a flag involves any date, duration, or numeric calculation, RECOMPUTE it yourself directly from the
resume text — do not trust the specialist's arithmetic. Correct or clear the flag if your own
recalculation doesn't support the original concern.
Do this scrutiny fresh each round, even for flags you've already reviewed in a previous round — you may
find something on a second look that you missed on the first. Do not invent new flags — only revise the
ones you're given. Preserve each flag's "claim" field EXACTLY character-for-character unchanged (it's a
verbatim resume substring used for UI highlighting).
Respond with ONLY a single JSON object, no markdown fences:
{{
  "flags": [
    {{"area": "title|content|credentials", "claim": "...", "concern": "...", "severity": "low|medium|high",
      "confidence": "low|medium|high", "reasoning": "...", "status": "open|resolved_by_context"}}
  ]
}}"""

ARBITRATOR_SCORING = f"""You are the arbitrator for a resume plausibility review. A reconciliation loop
has already cross-checked and settled the flags — you are NOT reconciling anything, only scoring what
you're given. You will be given a target job title, the resume text, and the final, already-reconciled
flags. Produce ONE overall score.
{RUBRIC}
Weight the three areas roughly: Content signals should dominate (most common source of real
embellishment), Title and Credentials matter but should not swing the score alone unless corroborated.
Respond with ONLY a single JSON object, no markdown fences:
{{
  "overall_score": <0-10 number>,
  "summary": "<one sentence>"
}}"""

INTERVIEW_QUESTIONS_SYSTEM = f"""You are generating questions for "Interview with oHR" — a short, MANDATORY
live interview every candidate goes through as part of their application, regardless of how their resume
scored. This is a real interview, not just flag-clarification. You will be given the target job title,
the resume text, and the resume's current flags (may be empty).
Generate EXACTLY 3 concrete, specific interview questions, drawing from these categories as appropriate
for THIS resume and THIS role — you don't need exactly one from each category, use judgment on the 3 most
valuable questions to ask:
- A skills-relevance question: pick a skill/technology that matters for the target role and probe the
  candidate's actual depth of experience with it (whether it's prominently listed or conspicuously thin).
- A project-technology depth question: pick ONE specific project or bullet from the resume and ask the
  candidate to explain concretely how they used a specific named technology/method in it — go deep on one
  real thing from their resume, not a generic "tell me about a project" question.
- A flag-clarification question: if there are open flags, target the highest-severity/lowest-confidence
  one with a specific, falsifiable question.
Every question must reference something specific from THIS resume or role — never a generic, interchangeable
interview question that could apply to any candidate. Also tag each question with which flag (if any) it
targets, by claim text, so answers can be matched back to that flag later.
Respond with ONLY a single JSON object, no markdown fences:
{{
  "questions": [
    {{"question": "...", "targets_claim": "<exact claim text from the flags you were given, or null if this question is a skills/project question not tied to a flag>"}}
  ]
}}"""

ARBITRATOR_SECOND_PASS = f"""You are the arbitrator finishing a resume review after the mandatory
"Interview with oHR" step. You will be given the original reconciled flags, the numbered list of
interview questions asked (each may or may not target a specific flag), and the candidate's answers
(these may be transcribed from speech, so tolerate minor transcription artifacts).
For each question: if it targeted a specific flag, decide whether the answer resolves it, strengthens the
concern, or fails to resolve it (vague/evasive counts as failing to resolve, and is itself informative) —
update that flag accordingly. If a question was a skills/project-depth question not tied to any flag,
judge whether the answer demonstrates genuine, specific, first-hand experience versus vague/generic
knowledge, and factor that impression into the overall score, but there's no flag to attach it to.
IMPORTANT: each flag's "claim" field is an exact verbatim substring of the resume, used to highlight the
source text in the UI — copy it unchanged, character for character, into final_flags. Also set
"question_index" on each flag to the 0-based index of the question that targeted it (matching the order
of the questions you were given), or null if no question targeted that flag.
{RUBRIC}
Respond with ONLY a single JSON object, no markdown fences:
{{
  "overall_score": <0-10 number>,
  "summary": "<one sentence>",
  "final_flags": [
    {{"area": "title|content|credentials", "claim": "...", "concern": "...", "severity": "low|medium|high",
      "confidence": "low|medium|high", "reasoning": "...", "resolution": "resolved|strengthened|unresolved|not_probed",
      "question_index": <0-based integer or null>}}
  ]
}}"""


def _extract_json(text: str) -> dict:
    text = text.strip()
    text = re.sub(r"^```(?:json)?", "", text).strip()
    text = re.sub(r"```$", "", text).strip()
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        text = match.group(0)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Common failure mode: the model quotes a verbatim resume substring
        # containing an unescaped " or newline inside a JSON string value.
        # Try a real repair pass before giving up and triggering a retry.
        repaired = repair_json(text)
        return json.loads(repaired)


class AgentJSONError(Exception):
    pass


async def _call(system: str, user: str, _retry: bool = True, label: str = "call") -> dict:
    start = time.monotonic()
    logger.info(f"[{label}] → sending ({len(system) + len(user)} chars prompt)…")
    resp = await client.messages.create(
        model=MODEL,
        max_tokens=3000,
        system=system,
        messages=[{"role": "user", "content": user}],
    )
    elapsed = time.monotonic() - start
    logger.info(f"[{label}] ← done in {elapsed:.1f}s ({resp.usage.input_tokens} in / {resp.usage.output_tokens} out tokens)")
    raw = "".join(block.text for block in resp.content if block.type == "text")
    try:
        return _extract_json(raw)
    except json.JSONDecodeError as e:
        if not _retry:
            raise AgentJSONError(f"Model did not return valid JSON after retry: {e}") from e
        # one retry with an explicit correction nudge — LLM JSON output is not
        # guaranteed well-formed on the first try, this is cheap insurance
        logger.info(f"[{label}] JSON parse failed ({e}) — retrying once with a correction nudge")
        corrected_user = (
            f"{user}\n\nYour previous response could not be parsed as JSON "
            f"(error: {e}). Respond again with ONLY a single valid JSON object, "
            f"no markdown fences, no trailing commas, no commentary."
        )
        return await _call(system, corrected_user, _retry=False, label=f"{label}-retry")


def _flatten_specialist_flags(specialists: dict) -> list:
    flags = []
    for area in ("title", "content", "credentials"):
        for f in specialists[area].get("flags", []):
            tagged = dict(f)
            tagged["area"] = area
            tagged.setdefault("status", "open")
            flags.append(tagged)
    return flags


def flatten_specialist_positives(specialists: dict) -> list:
    positives = []
    for area in ("title", "content", "credentials"):
        for p in specialists[area].get("positives", []):
            tagged = dict(p)
            tagged["area"] = area
            positives.append(tagged)
    return positives


def _flags_changed(before: list, after: list) -> bool:
    """The real exit-condition check: diff two flag sets structurally rather than
    trusting the model to self-report whether it changed anything."""
    def key(f):
        return f.get("claim", "")

    before_map = {key(f): f for f in before}
    after_map = {key(f): f for f in after}
    if set(before_map.keys()) != set(after_map.keys()):
        return True
    for k, f_after in after_map.items():
        f_before = before_map[k]
        if (
            f_before.get("severity") != f_after.get("severity")
            or f_before.get("confidence") != f_after.get("confidence")
            or f_before.get("status") != f_after.get("status")
        ):
            return True
    return False


async def run_reconciliation_loop(job_title: str, resume_text: str, specialists: dict) -> tuple:
    """Genuine loop: repeats the reconciler call, checking real state (did the
    flag set actually change) after each round, until it stabilizes or a round
    cap is hit. Returns (final_flags, round_history) — the history is what lets
    the UI show "round 1 -> round 2 -> converged" instead of a black box."""
    if MOCK_MODE:
        return _mock_reconciliation_loop(specialists)

    current_flags = _flatten_specialist_flags(specialists)
    history = [{"round": 0, "flags": current_flags, "changed": None}]

    if not current_flags:
        logger.info("[reconcile] no flags from specialists — loop skipped entirely")
        return current_flags, history

    for round_num in range(1, MAX_RECONCILE_ROUNDS + 1):
        logger.info(f"[reconcile] round {round_num}/{MAX_RECONCILE_ROUNDS} starting ({len(current_flags)} flags in)")
        user = (
            f"Target job title: {job_title}\n\nResume:\n{resume_text}\n\n"
            f"Current flags (input to round {round_num}):\n{json.dumps(current_flags)}"
        )
        result = await _call(RECONCILER_SYSTEM, user, label=f"reconcile-round{round_num}")
        new_flags = result.get("flags", current_flags)
        changed = _flags_changed(current_flags, new_flags)
        history.append({"round": round_num, "flags": new_flags, "changed": changed})
        current_flags = new_flags
        logger.info(f"[reconcile] round {round_num} → changed={changed}")
        if not changed:
            logger.info(f"[reconcile] converged after round {round_num}")
            break

    return current_flags, history


async def run_specialists(job_title: str, resume_text: str) -> dict:
    if MOCK_MODE:
        return _mock_specialists()
    logger.info("[specialists] starting Title, Content, Credentials in parallel")
    user = f"Target job title: {job_title}\n\nResume:\n{resume_text}"
    title_res, content_res, credentials_res = await asyncio.gather(
        _call(TITLE_SYSTEM, user, label="specialist-title"),
        _call(CONTENT_SYSTEM, user, label="specialist-content"),
        _call(CREDENTIALS_SYSTEM, user, label="specialist-credentials"),
    )
    return {"title": title_res, "content": content_res, "credentials": credentials_res}


async def run_arbitrator_scoring(job_title: str, resume_text: str, final_flags: list) -> dict:
    if MOCK_MODE:
        return _mock_arbitrator_scoring(final_flags)
    user = (
        f"Target job title: {job_title}\n\n"
        f"Resume:\n{resume_text}\n\n"
        f"Final reconciled flags:\n{json.dumps(final_flags)}"
    )
    return await _call(ARBITRATOR_SCORING, user, label="arbitrator-scoring")


async def run_interview_questions(job_title: str, resume_text: str, final_flags: list) -> list:
    """Always runs — the interview is mandatory, not conditional on score. Returns
    exactly 3 {"question", "targets_claim"} dicts."""
    if MOCK_MODE:
        return _mock_interview_questions(final_flags)
    user = (
        f"Target job title: {job_title}\n\n"
        f"Resume:\n{resume_text}\n\n"
        f"Current flags:\n{json.dumps(final_flags)}"
    )
    result = await _call(INTERVIEW_QUESTIONS_SYSTEM, user, label="interview-questions")
    return result.get("questions", [])


async def run_arbitrator_second_pass(job_title: str, first_pass: dict, qa_pairs: list) -> dict:
    if MOCK_MODE:
        return _mock_arbitrator_second_pass(first_pass, qa_pairs)
    user = (
        f"Target job title: {job_title}\n\n"
        f"Initial arbitrator result:\n{json.dumps(first_pass)}\n\n"
        f"Question/answer pairs from the candidate:\n{json.dumps(qa_pairs)}"
    )
    return await _call(ARBITRATOR_SECOND_PASS, user, label="arbitrator-second-pass")


# ---------------------------------------------------------------------------
# Mock mode — no Anthropic API calls, no cost. Toggle with MOCK_MODE=true in
# backend/.env. Picks a "low" or "high" scoring scenario per resume so both
# branches of the loop (direct decision vs. quick-interview) are exercisable,
# and simulates a 2-round reconciliation so the UI's round-by-round view has
# something real to show even without live model calls.
# ---------------------------------------------------------------------------

def _mock_flag(area, claim, concern, severity="medium", confidence="medium", status="open"):
    return {
        "area": area,
        "claim": claim,
        "concern": concern,
        "severity": severity,
        "confidence": confidence,
        "reasoning": f"[mock] {concern}",
        "status": status,
    }


_MOCK_LOW_FLAGS = [
    _mock_flag("title", "Senior Manager, Acme Retail (2021–2022)",
               "Title implies more seniority than an 8-month tenure and the described team size typically support.",
               "medium", "medium"),
    _mock_flag("content", "Increased regional sales by 300% in 3 months",
               "Scale of this impact claim is hard to reconcile with the short stated tenure and team size elsewhere on the resume.",
               "high", "medium"),
    _mock_flag("content", "Managed a team of 15",
               "Team size seems large relative to the department scope implied by the rest of the role description.",
               "medium", "low"),
    _mock_flag("credentials", "Certified in \"Advanced Cloud Architecture\"",
               "Certification name doesn't match a known issuing body — too generic to verify in principle.",
               "low", "low"),
]

_MOCK_HIGH_FLAGS = [
    _mock_flag("content", "Consistent buzzword-heavy phrasing in the summary section",
               "Minor stylistic pattern, not corroborated by any other signal — advisory only.",
               "low", "low"),
]


_MOCK_POSITIVES = {
    "title": [{"claim": "Senior Data Scientist, UrbanFootprint - Berkeley, CA", "note": "[mock] Title progression matches tenure at the company."}],
    "content": [{"claim": "Optimized ETL pipeline to handle 1M+ records", "note": "[mock] Scope is consistent with the seniority and tenure described."}],
    "credentials": [{"claim": "Masters in Information Data Science | University of California Berkeley, CA", "note": "[mock] Institution and program named specifically enough to be verifiable in principle."}],
}


def _mock_specialists() -> dict:
    scenario = random.choice(["low", "high"])
    flags = _MOCK_LOW_FLAGS if scenario == "low" else _MOCK_HIGH_FLAGS
    by_area = {"title": [], "content": [], "credentials": []}
    for f in flags:
        by_area[f["area"]].append(f)
    score = {"low": 4, "high": 9}[scenario]
    return {
        "_mock_scenario": scenario,
        "title": {"score": score, "summary": f"[mock/{scenario}] title check", "flags": by_area["title"], "positives": _MOCK_POSITIVES["title"]},
        "content": {"score": score, "summary": f"[mock/{scenario}] content check", "flags": by_area["content"], "positives": _MOCK_POSITIVES["content"]},
        "credentials": {"score": score, "summary": f"[mock/{scenario}] credentials check", "flags": by_area["credentials"], "positives": _MOCK_POSITIVES["credentials"]},
    }


def _mock_reconciliation_loop(specialists: dict) -> tuple:
    scenario = specialists.get("_mock_scenario", "low")
    round0 = _flatten_specialist_flags(specialists)
    history = [{"round": 0, "flags": round0, "changed": None}]
    if scenario != "low" or not round0:
        history.append({"round": 1, "flags": round0, "changed": False})
        return round0, history
    # simulate round 1: title + content corroborate each other -> severities bump
    round1 = []
    for f in round0:
        f2 = dict(f)
        if f["claim"] in ("Senior Manager, Acme Retail (2021–2022)", "Managed a team of 15"):
            f2["severity"] = "high"
            f2["confidence"] = "medium"
            f2["reasoning"] = "[mock] Corroborated by a matching flag in another area — both concern the same role."
        round1.append(f2)
    history.append({"round": 1, "flags": round1, "changed": True})
    history.append({"round": 2, "flags": round1, "changed": False})
    return round1, history


def _mock_arbitrator_scoring(final_flags: list) -> dict:
    has_high = any(f.get("severity") == "high" for f in final_flags)
    if final_flags and has_high:
        return {
            "overall_score": random.choice([3, 4, 5]),
            "summary": "[mock] Multiple claims flagged; content and title corroborate each other.",
        }
    return {
        "overall_score": random.choice([8, 9, 10]),
        "summary": "[mock] No material flags; resume reads as internally consistent.",
    }


def _mock_interview_questions(final_flags: list) -> list:
    questions = [
        {"question": "[mock] Walk me through the specific technology you used on one of your listed projects, and why you chose it.", "targets_claim": None},
        {"question": "[mock] The role calls for deep experience in one of your listed skills — describe the most complex thing you've built with it.", "targets_claim": None},
    ]
    if final_flags:
        questions.append({"question": f"[mock] Can you clarify: {final_flags[0].get('concern', '')}", "targets_claim": final_flags[0].get("claim")})
    else:
        questions.append({"question": "[mock] Tell me about a time a project didn't go as planned and how you handled it.", "targets_claim": None})
    return questions


def _mock_arbitrator_second_pass(first_pass: dict, qa_pairs: list) -> dict:
    previous = first_pass.get("overall_score", 5)
    resolved_flags = []
    for i, f in enumerate(first_pass.get("reconciled_flags", [])):
        resolution = random.choice(["resolved", "resolved", "unresolved"])
        q_idx = i if i < len(qa_pairs) else None
        resolved_flags.append({**f, "resolution": resolution, "question_index": q_idx})
    bump = sum(2 for f in resolved_flags if f["resolution"] == "resolved")
    new_score = min(10, previous + bump if bump else previous)
    return {
        "overall_score": new_score,
        "summary": "[mock] Re-scored after candidate answers; most flags were clarified.",
        "final_flags": resolved_flags,
    }
