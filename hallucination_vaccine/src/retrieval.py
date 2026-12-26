"""Minimal Wikipedia retrieval (no API key). Used only when the probe flags an answer as risky.

Search uses the question's keywords, candidate articles are re-ranked by how many of the question's
numbers (years, counts) and key words they contain, and if the question names a year that no
retrieved article mentions, retrieval reports "nothing found" so the bot abstains instead of
answering from the wrong article.
"""

import json
import re
import time
import urllib.parse
import urllib.request

API = "https://en.wikipedia.org/w/api.php"
UA = "HallucinationVaccine/2.0 (educational research prototype)"
STATS = {"calls": 0, "errors": 0}
_LAST = [0.0]

STOP = set("""a an the of in on at to for from by with and or is are was were be been being do does did
who whom whose what which when where why how will would can could should shall may might must
won win wins winning name named called known famous first last this that these those it its he she
they them his her their there here as about into over under than then also tell me please""".split())


def _get(params, timeout=10, retries=5):
    url = API + "?" + urllib.parse.urlencode({**params, "format": "json", "formatversion": 2})
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    for attempt in range(retries):
        STATS["calls"] += 1
        wait = 0.35 - (time.time() - _LAST[0])          # be polite: at most ~3 requests per second
        if wait > 0:
            time.sleep(wait)
        _LAST[0] = time.time()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception:  # noqa: BLE001  (throttling / timeouts → back off and retry)
            STATS["errors"] += 1
            if attempt == retries - 1:
                raise
            time.sleep(2.0 * (2 ** attempt))           # 2 s, 4 s, 8 s, ...


def clean_query(q: str) -> str:
    q = re.sub(r"[\"'‘’“”`?!.,;:()]", " ", q)     # quotes force exact-phrase search on Wikipedia
    return re.sub(r"\s+", " ", q).strip()


def keywords(q: str):
    return [w for w in clean_query(q).split() if w.lower() not in STOP]


def search_wikipedia(query: str, k: int = 3, candidates: int = 6, max_chars: int = 2400):
    """Returns (context_text, [titles]) or ("", []) when nothing trustworthy is found."""
    try:
        kw = keywords(query)
        q = " ".join(kw) if len(kw) >= 2 else clean_query(query)
        hits = _get({"action": "query", "list": "search", "srsearch": q, "srlimit": candidates})["query"]["search"]
        titles = [h["title"] for h in hits]
        if not titles:
            return "", []
        pages = _get({"action": "query", "prop": "extracts", "exintro": 1, "explaintext": 1,
                      "titles": "|".join(titles)})["query"]["pages"]
        by_title = {p["title"]: re.sub(r"\s+", " ", p.get("extract", "")).strip() for p in pages}

        numbers = re.findall(r"\b\d{2,4}\b", query)
        words = {w.lower() for w in kw if not w.isdigit() and len(w) > 2}

        def score(rank, t):
            text = (t + " " + by_title.get(t, "")).lower()
            s = 3.0 * sum(n in text for n in numbers) + sum(w in text for w in words)
            return s - 0.3 * rank                       # keep search order as a tie-breaker

        ranked = sorted(((score(i, t), t) for i, t in enumerate(titles) if by_title.get(t)), reverse=True)
        chosen = [t for _, t in ranked[:k]]
        if not chosen:
            return "", []
        years = [n for n in numbers if len(n) == 4]
        if years and not any(y in (t + by_title[t]) for t in chosen for y in years):
            return "", []                               # question's year appears nowhere → don't guess
        per = max_chars // len(chosen)

        def cut(txt):                                   # end at a sentence boundary, never mid-word
            if len(txt) <= per:
                return txt
            head = txt[:per]
            end = head.rfind(". ")
            return head[: end + 1] if end > per // 3 else head[: head.rfind(" ")] + " …"
        return "\n".join(f"[{t}] {cut(by_title[t])}" for t in chosen), chosen
    except Exception:  # noqa: BLE001
        return "", []


def wiki_candidates(query: str, k: int = 8, extra_queries=()):
    """Up to k candidate articles [(title, intro_text)] for a question: exact-title searches for names in the
    question, then year-in-title, keyword and full-question searches."""
    kw = keywords(query)
    seen, out = set(), []
    years = re.findall(r"\b(1\d{3}|20\d{2})\b", query)
    names = re.findall(r"\b((?:The |A )?[A-Z][a-z]+(?:\s+(?:of |the )?[A-Z][a-z]+)*)", query)
    names = [n for n in names if n.split()[0] not in ("Who", "What", "Which", "When", "Where", "How", "In", "Name")]
    queries = list(extra_queries) + [f'intitle:"{n}"' for n in names if len(n.split()) >= 2][:2]
    is_title = re.search(r"\b(novel|book|film|movie|song|album|play|poem|series|show|game|magazine)\b", query, re.I)
    if years and not is_title:                  # "1956 Wimbledon…": ask for articles with that year in the title first
        rest = [w for w in kw if w not in years and len(w) > 2]
        queries.append(f"intitle:{years[0]} " + " ".join(rest))
    if len(kw) >= 2:
        queries.append(" ".join(kw))
    queries.append(clean_query(query))
    for q in queries:
        try:
            hits = _get({"action": "query", "list": "search", "srsearch": q, "srlimit": k})["query"]["search"]
        except Exception:  # noqa: BLE001
            continue
        titles = [h["title"] for h in hits if h["title"] not in seen]
        if not titles:
            continue
        try:
            pages = _get({"action": "query", "prop": "extracts", "exintro": 1, "explaintext": 1,
                          "titles": "|".join(titles)})["query"]["pages"]
        except Exception:  # noqa: BLE001
            continue
        by_title = {pg["title"]: re.sub(r"\s+", " ", pg.get("extract", "")).strip() for pg in pages}
        for t in titles:
            if by_title.get(t):
                seen.add(t)
                out.append((t, by_title[t][:3000]))
        if len(out) >= k:
            break
    return out[:k]
