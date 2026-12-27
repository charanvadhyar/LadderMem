"""Session-level fact extraction: one LLM call per session returns its facts and a short summary.

Each fact is (entity, attribute, value) with the turns it came from and a kind:

- state: a property that can change later (where someone works or lives, a relationship, a
  preference, a plan). Versions of the same (entity, attribute) key form a supersession chain.
- event: something that happened at a time (a trip, a purchase, a meeting). Events never
  supersede each other.

Sessions are extracted independently, so all sessions of an episode can run at once. Linking
versions across sessions happens afterwards, in time order, on normalised keys (see graph_memory).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from ..data.schema import Turn
from ..tokens import say_date

PROMPT_VERSION = "x2"   # bump when the prompt changes, so cached builds are not mixed

EXTRACT_PROMPT = """You are building a long-term memory from one conversation session.

Session date: {date}
Speakers: {speakers}

Turns:
{turns}

Extract every fact a person might later ask about. Rules:
- entity: the person or thing the fact is about, by name ("{first}", not "I" or "she"). For the
  human user of an assistant use "user".
- attribute: a short snake_case name. Reuse these when they fit: {vocab}.
- value: a few words, specific (names, numbers, places, durations).
- when: the date the fact happened or started, as "7 May 2023", "May 2023" or "2022", worked out
  from the session date for relative times: "yesterday" in a session on 8 May 2023 is
  "7 May 2023", "last year" is "2022", "four years ago" is "2019". Use "" if no time is given.
- kind: "state" if it can change later (job, home, relationship, plan, preference, possession),
  "event" if it is something that happened or will happen at a time.
- turns: the ids of the turns it comes from.
Skip greetings, small talk and anything not about a person, their life or their requests.

Then write a 2-3 sentence summary of the session.

Reply with JSON only, in this form:
{{"facts": [{{"entity": "...", "attribute": "...", "value": "...", "when": "...", "kind": "state", "turns": ["..."]}}],
 "summary": "..."}}"""

VOCAB = ("works_at, job_title, lives_in, moved_to, studies_at, relationship_status, partner, "
         "has_pet, pet_name, hobby, favorite_food, favorite_book, owns, plans_to, goal, health, "
         "family_member, friend, visited, attended, bought, started, finished, uses, prefers")

ATTRIBUTE_SYNONYMS = {
    "employer": "works_at", "workplace": "works_at", "job": "job_title", "occupation": "job_title",
    "role": "job_title", "profession": "job_title", "home": "lives_in", "city": "lives_in",
    "residence": "lives_in", "location": "lives_in", "lives": "lives_in", "pet": "has_pet",
    "school": "studies_at", "university": "studies_at", "college": "studies_at",
    "plan": "plans_to", "plans": "plans_to", "relationship": "relationship_status",
}


@dataclass
class RawFact:
    entity: str
    attribute: str
    value: str
    kind: str = "state"
    turns: list[str] = field(default_factory=list)
    when: str = ""


@dataclass
class SessionExtraction:
    session_id: str
    facts: list[RawFact]
    summary: str
    ok: bool = True          # False when the reply could not be parsed


def norm_entity(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def norm_attribute(s: str) -> str:
    a = re.sub(r"[^a-z0-9]+", "_", s.strip().lower()).strip("_")
    return ATTRIBUTE_SYNONYMS.get(a, a)


def norm_value(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def build_prompt(turns: list[Turn]) -> str:
    t0 = turns[0]
    date = f"{say_date(t0.timestamp)} ({t0.timestamp:%A})" if t0.timestamp else "unknown"
    speakers = sorted({t.speaker for t in turns})
    first = next((s for s in speakers if s not in ("user", "assistant")), speakers[0])
    lines = "\n".join(f"[{t.turn_id}] {t.speaker}: {t.text}" for t in turns)
    return EXTRACT_PROMPT.format(date=date, speakers=", ".join(speakers), turns=lines, first=first, vocab=VOCAB)


def _json_object(text: str) -> dict | None:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        return json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None


def parse(reply: str, session_id: str, valid_turns: set[str]) -> SessionExtraction:
    obj = _json_object(reply)
    if not isinstance(obj, dict):
        return SessionExtraction(session_id, [], "", ok=False)
    facts = []
    for f in obj.get("facts") or []:
        if not isinstance(f, dict):
            continue
        ent, att, val = (str(f.get(k, "")).strip() for k in ("entity", "attribute", "value"))
        if not (ent and att and val):
            continue
        kind = "event" if str(f.get("kind", "")).lower().startswith("event") else "state"
        turns = [str(t) for t in (f.get("turns") or []) if str(t) in valid_turns]
        when = str(f.get("when") or "").strip()
        facts.append(RawFact(ent, att, val, kind, turns, "" if when.lower() in ("none", "null", "unknown") else when))
    return SessionExtraction(session_id, facts, str(obj.get("summary") or "").strip())
