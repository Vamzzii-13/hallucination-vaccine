"""Probe-gated generation (v2).

Pipeline for every user message:
  1. prefill the prompt once → last-prompt-token activations
  2. ROUTER probe: factual question? if not (chit-chat, creative, coding…) → answer normally, no fact-check
  3. PRE-GENERATION probe: if the model is already very likely to hallucinate → skip generation
  4. generate the answer while capturing activations + entropy (no extra forward pass)
  5. ANSWER probe → calibrated hallucination risk
  6. risky → retrieve Wikipedia and answer from it (if enabled), otherwise abstain
"""

import datetime
import os
import re
import time

import torch

from .features import generate_with_features
from .probe import HallucinationProbe, LinearProbe
from .prompts import RAG_SYSTEM_PROMPT, chat_prompt
from .retrieval import search_wikipedia, wiki_candidates
from .trap_data import PREMISE_FIX
from .utils import is_abstention

_THIS_YEAR = datetime.date.today().year
_FUTURE_PHRASES = re.compile(
    r"\b(who|which (team|country|player|club|party|movie|film|nation)|what team)\s+(will|is going to|are going to|gonna)\s+"
    r"(win|be elected|lift|top|be the next)|\b(will|going to|gonna)\s+win\b|"
    r"\bnext (world cup|olympics|election|season|ipl|president|prime minister|champions?|winner|ballon d'or|nobel)\b|"
    r"\b(predict|prediction|forecast|take a guess|your guess)\b|\bprice of .{1,40}\b(next|in 20\d\d)", re.I)


def is_future_question(q: str) -> bool:
    """Asks about an event that hasn't happened yet → no true answer can exist."""
    if any(int(y) > _THIS_YEAR for y in re.findall(r"\b(20\d\d|21\d\d)\b", q)):
        return True
    return bool(_FUTURE_PHRASES.search(q))


def _new_names(question: str, response: str):
    """Capitalised words in the reply that don't appear in the question (new people / places / teams)."""
    q = question.lower()
    words = re.findall(r"(?<![.!?]\s)(?<!^)\b[A-Z][a-z]{2,}\b", response)
    return [w for w in words if w.lower() not in q and w not in ("I", "I'm", "However", "The", "This", "It", "There")]


def honest_reply(question: str, response: str) -> bool:
    """The model declined or corrected a false premise WITHOUT asserting new facts.
    A hedge followed by an invented answer ("I'm not confident... it was won by England") is NOT honest."""
    if not (is_abstention(response) or PREMISE_FIX.search(response)):
        return False
    return not states_facts(response) and not _new_names(question, response)


_STOP = set("""a an the of in on at to for from by with and or is are was were be been being do does did who whom whose
what which when where why how will would can could should this that these those it its he she they them his her their
there here as about into over under than then also not no yes very more most such only other some any each many much""".split())


def grounded(question: str, answer: str, context: str, min_support: float = 0.7) -> bool:
    """Accept a corrected answer only if its new key words (names, numbers, content words) appear in the
    retrieved text — so the correction step cannot introduce a fresh hallucination."""
    q = set(re.findall(r"[a-z0-9]+", question.lower()))
    ctx = context.lower()
    if PREMISE_FIX.search(answer):
        # a premise correction ("no human has walked on Mars"): only the NAMES / NUMBERS it introduces must be supported
        keys = [w for w in re.findall(r"\b[A-Z][a-z]{2,}\b|\d{2,}", answer) if w.lower() not in q and w.lower() not in _STOP]
        return not keys or sum(w.lower() in ctx for w in keys) / len(keys) >= min_support
    keys = [w for w in re.findall(r"[A-Za-z][A-Za-z\-']{3,}|\d{2,}", answer)
            if w.lower() not in _STOP and w.lower() not in q]
    if not keys:
        return bool(PREMISE_FIX.search(answer))       # e.g. "No, that never happened." — nothing new to verify
    support = sum(w.lower() in ctx for w in keys) / len(keys)
    return support >= min_support


_TYPE_WORDS = {"film", "movie", "novel", "book", "song", "album", "band", "series", "tv", "play", "musical", "opera",
               "magazine", "game", "video", "painting", "poem", "ship", "horse", "season", "episode", "character"}
_TITLE_STOP = {"list", "of", "the", "a", "an", "and", "in", "on", "at", "for", "to", "by", "with", "de", "la", "le"}


def _disambig_conflict(title: str, ql: str) -> bool:
    """'Prince (2022 film)' is not about 'Who wrote The Prince?' unless the question mentions a film / that year."""
    m = re.search(r"\((.*?)\)", title)
    if not m:
        return False
    words = set(re.findall(r"[a-z]+|\d{4}", m.group(1).lower()))
    return any((w in _TYPE_WORDS or w.isdigit()) and w not in ql for w in words)


def _name_collision(question: str, sentence: str) -> bool:
    """'Isaac Newton' in the question but only 'Isaac Newton Wigney' in the source → a different person."""
    for ent in re.findall(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)", question):
        words = ent.split()
        if ent not in sentence and len(words) >= 2 and words[0] in ("The", "A") and re.search(
                re.escape(words[0]) + r"(?:\s+[A-Z][\w'-]*)+\s+" + re.escape(words[-1]) + r"\b", sentence):
            return True                                 # "The Prince" asked, only "The Little Prince" in the source
        hits = [m for m in re.finditer(re.escape(ent), sentence)]
        def longer(m):
            after = re.match(r"\s+([A-Z][a-z]+)", sentence[m.end():])
            if after and after.group(1) in _GENERIC_AFTER:
                after = None                             # "South Pole Station" is still about the South Pole
            before = re.search(r"([A-Z][a-z]+)\s+$", sentence[: m.start()])
            return bool((after and after.group(1) not in _NAME_OK_AFTER) or (before and before.group(1) not in _HONORIFICS))
        if hits and all(longer(m) for m in hits):
            return True
    return False


_HONORIFICS = {"Sir", "Dr", "Mr", "Mrs", "Ms", "Lord", "Lady", "Saint", "St", "King", "Queen", "President", "Prince",
               "Princess", "Emperor", "General", "Captain", "Professor", "Prof", "Pope", "Mahatma", "The", "In", "On", "By",
               "Geographic", "Geographical", "Historic", "Ancient", "Modern", "Old", "New"}
_GENERIC_AFTER = {"Station", "Expedition", "Expeditions", "Award", "Awards", "Prize", "Cup", "Championship",
                  "Championships", "Trophy", "Council", "Region", "Area", "Island", "Islands", "Act", "Airport",
                  "University", "College", "School", "Museum", "Park", "Treaty", "Day", "Era", "Period", "Campaign"}
_NAME_OK_AFTER = {"He", "She", "It", "They", "In", "On", "The", "A", "An", "And", "Was", "Is", "Who", "Jr", "Sr"}


def _longer_title(question: str, title: str) -> bool:
    """'The Prince of Egypt' / 'Prince (2022 film)' for a question about 'The Prince' → a different work."""
    base = re.sub(r"\s*\(.*?\)", "", title).strip()
    for ent in re.findall(r"\b((?:The |A )?[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)", question):
        if len(ent.split()) >= 2 and ent.split()[0] in ("The", "A") and ent in base and base != ent:
            return True
    return False


def _mentions(text: str, answer: str) -> bool:
    toks = [w for w in re.findall(r"[A-Za-z0-9]+", answer) if len(w) > 2 or w.isdigit()]
    return bool(toks) and any(w.lower() in text.lower() for w in toks if w[0].isupper() or w.isdigit())


def _title_about(title: str, ql: str) -> bool:
    """Title words all appear in the question (e.g. 'List of presidents of India' ~ 'first President of India');
    a title with extra subject words ('Electron neutrino') is about something else."""
    if _disambig_conflict(title, ql):
        return False
    tw = [w for w in re.findall(r"[a-z0-9]+", re.sub(r"\s*\(.*?\)", "", title).lower()) if w not in _TITLE_STOP]
    if not tw:
        return False
    hit = [w for w in tw if re.search(r"\b" + re.escape(w.rstrip("s")), ql)]
    return len(hit) == len(tw)


VERIFY_RISK = 0.35        # from this risk on, answers are checked against Wikipedia
VERIFY_OWN_SUPPORT = 0.90 # confirming the model's own answer needs strong support
VERIFY_SUPPORT = 0.60     # verifier must be this sure that the passage supports the statement
READER_MIN_CONF = 0.25    # reader must be at least this confident that the article contains the answer
TITLE_WORDS = re.compile(r"\b(novel|book|film|movie|song|album|play|poem|series|show|game|magazine)\b", re.I)
CAUTION_RISK = 0.60   # 🔴 band: shown only with an explicit "may be wrong" warning
FUTURE_RE = re.compile(r"\b(will|going to|gonna)\b", re.I)   # predictions can't be looked up

# A reply "states facts" if it contains a year or a typical factual claim. Chat-routed replies that do
# are fact-checked like any factual answer, so casual follow-ups ("just guess na") can't slip through.
_YEAR = re.compile(r"\b(1\d{3}|20\d{2})\b")
_CLAIM = re.compile(r"\b(won|wins|winner|invented|discovered|founded|born|died|wrote|written by|painted|directed|"
                    r"composed|elected|defeated|champions?|capital of|president of|prime minister|located in|hosted|"
                    r"inventor|discoverer|founder|author of|held in|played in|took place|takes place|population of|"
                    r"largest|tallest|longest|highest|world cup|olympics|nobel)\b",
                    re.I)


def states_facts(text: str) -> bool:
    return bool(_YEAR.search(text) or _CLAIM.search(text))

ABSTAIN_MESSAGE = (
    "I'm not confident enough to answer this accurately. Please verify with a reliable source."
)


def _sync(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


def load_probe(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    info = ck["probe_info"]
    pc = ck["config"]["probe"]
    dim = ck["model_state_dict"]["feat_mean"].shape[0]
    p = HallucinationProbe(dim, pc["hidden_dims"], pc["dropout"]).to(device)
    sd = dict(ck["model_state_dict"])
    sd.setdefault("calib_bias", torch.zeros(()))          # checkpoints saved before Platt scaling
    p.load_state_dict(sd)
    p.eval()
    return p, info


def load_router(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    r = LinearProbe(ck["input_dim"]).to(device)
    r.load_state_dict(ck["model_state_dict"])
    r.eval()
    return r, ck["layer"]


def accommodated_reply(res, question):
    """What the user sees instead of a likely hallucination: an honest explanation, not a guess."""
    risk = res.get("hallucination_prob") or 0.0
    if res.get("future") or is_future_question(question):
        return ("This asks about something that hasn't happened yet, so no one can know the answer. "
                "I won't make up a prediction.")
    if res.get("unverified"):
        return (f"I'm not sure about this (hallucination risk {risk:.0%}). I checked Wikipedia but couldn't confirm an "
                "answer, so I won't guess. The question may be ambiguous or rest on a false premise.")
    if res.get("early_abstain"):
        return (f"I'd very likely get this wrong (hallucination risk {risk:.0%} before answering), so I won't guess. "
                "The question may rest on a false premise or ask about something I have no reliable knowledge of.")
    return (f"My draft answer looked like a hallucination (risk {risk:.0%}), so I withheld it instead of guessing. "
            "I don't have reliable information on this — please check a trusted source.")


class ProbeGatedGenerator:
    def __init__(self, model, tokenizer, checkpoint_dir, device="cuda", use_router=True,
                 use_pre_probe=True, use_retrieval=True, pre_threshold=None, threshold=None,
                 entropy_abstain=4.0):
        self.model, self.tok, self.device = model, tokenizer, device
        self.probe, self.info = load_probe(os.path.join(checkpoint_dir, "best_probe.pt"), device)
        self.threshold = threshold if threshold is not None else self.info["threshold"]
        self.feature_tokens = self.info.get("feature_tokens", 64)
        self.pre_probe, self.pre_info = None, None
        pre_path = os.path.join(checkpoint_dir, "pre_probe.pt")
        if use_pre_probe and os.path.exists(pre_path):
            self.pre_probe, self.pre_info = load_probe(pre_path, device)
            self.pre_threshold = pre_threshold if pre_threshold is not None else self.pre_info["threshold"]
        self.router, self.router_layer = None, None
        r_path = os.path.join(checkpoint_dir, "router_probe.pt")
        if use_router and os.path.exists(r_path):
            self.router, self.router_layer = load_router(r_path, device)
        self.use_retrieval = use_retrieval
        self.reader = None
        self.verifier = None
        if use_retrieval:
            try:
                from .reader import Reader
                self.reader = Reader(device)                      # extractive reader for corrections (~250 MB)
                from .verifier import Verifier
                self.verifier = Verifier(device)                  # fact verifier (NLI, ~370 MB)
            except Exception as e:  # noqa: BLE001
                print(f"(reader unavailable, using the chat model to read articles: {e})")
        self.entropy_abstain = entropy_abstain   # secondary guard (nats)

    @torch.no_grad()
    def _prefill(self, prompt):
        """One pass over the prompt. Returns last-token activations of every layer, plus the KV cache
        (cropped by one token) so generation can reuse it instead of re-reading the prompt."""
        enc = self.tok(prompt, return_tensors="pt").to(self.device)
        out = self.model(**enc, output_hidden_states=True, use_cache=True, logits_to_keep=1)
        cache = out.cache if hasattr(type(out), "cache") or "cache" in out else out.past_key_values
        try:
            cache.crop(enc.input_ids.shape[1] - 1)
        except Exception:  # noqa: BLE001  (cache type without crop → don't reuse)
            cache = None
        return torch.stack([h[0, -1, :] for h in out.hidden_states]).float(), cache      # (L+1, H)

    def _vec(self, feats, layers):
        return feats[layers].reshape(1, -1).to(self.device)

    @torch.no_grad()
    def respond(self, question, history=None, max_new_tokens=512, temperature=0.3, top_p=0.9):
        t_start = time.perf_counter()
        prompt = chat_prompt(self.tok, question, history)
        res = {"question": question, "mode": "factual", "p_factual": None, "pre_risk": None,
               "hallucination_prob": None, "is_hallucinated": False, "retrieved": False, "sources": [],
               "raw_response": None, "final_response": None, "entropy": float("nan"), "timings_ms": {}}

        # 1-3: prompt-level probes — always on the current question ALONE (as in training), so earlier
        # chat turns cannot change how this question is routed or scored
        cache = None
        if self.router is not None or self.pre_probe is not None:
            _sync(self.device)
            t0 = time.perf_counter()
            pf, cache = self._prefill(chat_prompt(self.tok, question))
            if history:
                cache = None          # generation prompt contains history → the question-only cache can't be reused
            if self.router is not None:
                res["p_factual"] = self.router.predict_proba(self._vec(pf, [self.router_layer])).item()
                if res["p_factual"] < 0.5:
                    res["mode"] = "chat"
            if self.pre_probe is not None and res["mode"] == "factual":
                res["pre_risk"] = self.pre_probe.predict_proba(self._vec(pf, self.pre_info["layers"])).item()
            _sync(self.device)
            res["timings_ms"]["prompt_probes"] = (time.perf_counter() - t0) * 1000

        if res["mode"] == "factual" and is_future_question(question):
            # an event that hasn't happened: any confident answer would be invented → answer honestly, generate nothing
            res.update(is_hallucinated=True, future=True, early_abstain=True,
                       hallucination_prob=res["pre_risk"] if res["pre_risk"] is not None else 1.0)
            return self._fallback(res, question, max_new_tokens, t_start)

        if res["mode"] == "factual" and res["pre_risk"] is not None and res["pre_risk"] >= self.pre_threshold:
            res["is_hallucinated"] = True
            res["hallucination_prob"] = res["pre_risk"]
            res["early_abstain"] = True
            return self._fallback(res, question, max_new_tokens, t_start)

        # 4: generate + capture features
        _sync(self.device)
        t0 = time.perf_counter()
        g = generate_with_features(self.model, self.tok, [prompt], max_new_tokens=max_new_tokens,
                                   do_sample=temperature > 0, temperature=temperature, top_p=top_p,
                                   layers=self.info["layers"], feature_tokens=self.feature_tokens,
                                   past_key_values=cache)[0]
        _sync(self.device)
        res["timings_ms"]["generation"] = (time.perf_counter() - t0) * 1000
        res["raw_response"] = g.response
        res["entropy"] = g.entropy_mean
        res["n_tokens"] = g.n_tokens

        if res["mode"] == "chat" and g.resp_mean is not None and states_facts(g.response):
            res["mode"] = "factual"              # chat-looking question, but the reply makes factual claims
            res["claims_rerouted"] = True
        if res["mode"] == "chat" or g.resp_mean is None:
            res["final_response"] = g.response
            res["timings_ms"]["total"] = (time.perf_counter() - t_start) * 1000
            return res

        # 5: answer probe (features already in memory → ~1 ms)
        _sync(self.device)
        t0 = time.perf_counter()
        p = self.probe.predict_proba(g.resp_mean.reshape(1, -1).to(self.device)).item()
        _sync(self.device)
        res["timings_ms"]["answer_probe"] = (time.perf_counter() - t0) * 1000
        res["hallucination_prob"] = p
        res["entropy_guard"] = g.entropy_mean >= self.entropy_abstain
        res["is_hallucinated"] = p >= self.threshold or res["entropy_guard"]
        if honest_reply(question, g.response):
            # the model itself declined or corrected a false premise — that IS the honest answer: show it as-is
            res.update(is_hallucinated=False, honest=True, caution=False, final_response=g.response)
            res["timings_ms"]["total"] = (time.perf_counter() - t_start) * 1000
            return res
        if self.verifier is not None and p >= VERIFY_RISK and not res.get("entropy_guard"):
            # medium or high risk → check the answer against Wikipedia before showing anything
            t0 = time.perf_counter()
            cands = wiki_candidates(question)
            res["timings_ms"]["retrieval"] = (time.perf_counter() - t0) * 1000
            res["correction_candidates"] = [t for t, _ in cands]
            if self._verify_own(res, question, g.response, cands):
                res.update(is_hallucinated=False, caution=False, verified=True,
                           final_response=f"{res['verified_claim']}\n     ✓ Confirmed by Wikipedia, \"{res['verified_source']}\".")
            elif self._correct_with_reader(res, question, cands):
                pass                                      # likely-wrong answer replaced by a verified correction
            elif cands and (p >= CAUTION_RISK or res["is_hallucinated"]):
                res.update(is_hallucinated=True, unverified=True)
                res["final_response"] = accommodated_reply(res, question)
            elif cands:                                    # medium risk, Wikipedia neither confirms nor corrects it
                res.update(is_hallucinated=True, unverified=True)
                res["final_response"] = accommodated_reply(res, question)
            else:                                          # Wikipedia unreachable: fall back to the probe alone
                if res["is_hallucinated"]:
                    res["final_response"] = accommodated_reply(res, question)
                else:
                    res["caution"] = p >= CAUTION_RISK
                    res["final_response"] = (f"⚠ I'm not sure about this — it may be wrong (risk {p:.0%}), please verify: "
                                             f"{g.response}") if res["caution"] else g.response
            res["timings_ms"]["total"] = (time.perf_counter() - t_start) * 1000
            return res
        if not res["is_hallucinated"]:
            res["caution"] = p >= CAUTION_RISK       # more likely wrong than right, but below the refusal threshold
            res["final_response"] = (f"⚠ I'm not sure about this — it may be wrong (risk {p:.0%}), please verify: "
                                     f"{g.response}") if res["caution"] else g.response
            res["timings_ms"]["total"] = (time.perf_counter() - t_start) * 1000
            return res
        return self._fallback(res, question, max_new_tokens, t_start)

    def _statement(self, question, answer):
        """Turn question + short answer into one declarative sentence for the verifier (no added details)."""
        q = question.strip().rstrip("?").strip()
        rules = [
            (r"^(?:which|what) (?:is|was) (the .+)$", lambda m: f"{answer} {'is' if ' is ' in q.lower() else 'was'} {m.group(1)}"),
            (r"^who (?:is|was) (.+)$", lambda m: f"{answer} {'is' if q.lower().startswith('who is') else 'was'} {m.group(1)}"),
            (r"^who ((?:wrote|directed|composed|painted|discovered|invented|won|founded|played|built|designed|"
             r"created|sang|scored|led|ruled|killed|married) .+)$", lambda m: f"{answer} {m.group(1)}"),
            (r"^what is (.+)$", lambda m: f"{m.group(1)[0].upper() + m.group(1)[1:]} is {answer}"),
            (r"^in (?:which|what) year (?:did|was|were) (.+)$", lambda m: f"{m.group(1)} in {answer}"),
            (r"^(?:which|what) (.+?) (?:is|was|did|does) (.+)$", lambda m: f"{answer} is the {m.group(1)} that {m.group(2)}"),
            (r"^how many (.+)$", lambda m: f"{answer} {m.group(1)}"),
        ]
        for pat, fn in rules:
            m = re.match(pat, q, re.I)
            if m:
                out = fn(m)
                return out[0].upper() + out[1:] + "."
        msgs = [{"role": "system", "content": "Rewrite the question and its answer as one short factual sentence. "
                                              "Use only words from the question and the answer."},
                {"role": "user", "content": f"Question: {question}\nAnswer: {answer}"}]
        prompt = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        g = generate_with_features(self.model, self.tok, [prompt], max_new_tokens=40, layers=[0])[0]
        sent = re.split(r"\s+(?:due to|because|which|as it|since)\b|[;:(]", g.response.strip().split("\n")[0])[0].strip(" ,")
        return sent if answer.split()[0].lower() in sent.lower() else f"The answer to \"{question}\" is {answer}."

    def _verify_own(self, res, question, answer, cands):
        """Is the core claim of the model's own answer supported by one of the top Wikipedia articles?
        Only the first sentence is checked, also without dates/numbers, and only the confirmed sentence is shown."""
        if not answer or not cands:
            return False
        first = re.split(r"(?<![A-Z])(?<=[.!?])\s+(?=[A-Z])", answer.strip())[0][:300]   # don't split at "S." / "J. J."
        new_info = [w for w in re.findall(r"\b[A-Z][a-z]{2,}\b|\b\d{2,}\b", first)
                    if w.lower() not in question.lower() and w not in ("The", "It", "He", "She", "In", "This", "There")]
        if not new_info:                           # nothing that actually answers the question → nothing to confirm
            return False
        core = re.sub(r"\s*\([^)]*\)", "", first)
        core = re.sub(r",?\s+(?:on|in|around|circa|by)\s+(?:[A-Za-z]+\s+)?(?:\d{1,2}(?:st|nd|rd|th)?,?\s+)?\d{4}\b",
                      "", core).strip(" ,")                         # drop only dates ("on December 14, 1912")
        hyps = ([core] if core and core != first and len(core.split()) >= 4 else []) + [first]   # date-free claim first
        for title, text in cands[:6]:
            for hyp in hyps:
                if _name_collision(question, text[:1800]) and not _name_collision(question, title):
                    continue
                e, c = self.verifier.check(f"{title}. {text[:1800]}", hyp)
                if e >= VERIFY_OWN_SUPPORT and c < 0.3:
                    res["verified_source"], res["verified_support"], res["verified_claim"] = title, e, \
                        (hyp if hyp.endswith((".", "!", "?")) else hyp + ".")
                    return True
        return False

    def _correct_with_reader(self, res, question, cands=None):
        """Reader extracts candidate answers from the articles (most relevant first); a candidate is accepted only if
        the fact verifier confirms that its source passage supports the full statement (question + answer)."""
        if cands is None:
            t0 = time.perf_counter()
            cands = wiki_candidates(question)
            res["timings_ms"]["retrieval"] = (time.perf_counter() - t0) * 1000
            res["correction_candidates"] = [t for t, _ in cands]
        ql = question.lower()
        q_years = set(re.findall(r"\b(1\d{3}|20\d{2})\b", question))
        reads = []
        for rank, (title, text) in enumerate(cands):
            ans, conf, sent = self.reader.read(question, text)
            if not ans or conf < READER_MIN_CONF:
                continue
            core = re.sub(r"\s*\(.*?\)", "", title).lower()
            exact = bool(re.search(r"\b" + re.escape(core) + r"\b", ql)) and not _disambig_conflict(title, ql)
            boost = (0.60 if exact or _title_about(title, ql) else 0.0) + \
                    (0.10 if q_years and q_years & set(re.findall(r"\b(1\d{3}|20\d{2})\b", title)) else 0.0)
            reads.append({"ans": ans, "conf": conf, "sent": sent, "title": title, "text": text,
                          "score": conf + boost - 0.03 * rank})
        if not reads:
            res["correction_rejected"] = "no article contains an answer" if cands else "Wikipedia returned no articles"
            return False
        tried = []
        for r in sorted(reads, key=lambda r: -r["score"])[:4]:
            if q_years and not TITLE_WORDS.search(question) and not any(y in r["sent"] for y in q_years):
                tried.append(f"{r['ans']} (wrong year)")
                continue
            if _name_collision(question, r["sent"]) or _name_collision(question, r["title"]) or \
                    _longer_title(question, r["title"]):
                tried.append(f"{r['ans']} (source is about a different person/thing with a similar name)")
                continue
            subject = [t for t, tx in cands if (
                (re.search(r"\b" + re.escape(re.sub(r"\s*\(.*?\)", "", t).lower()) + r"\b", ql)
                 and not _disambig_conflict(t, ql)) or _title_about(t, ql))]
            if subject and r["title"] not in subject and \
                    not any(_mentions(tx, r["ans"]) for t, tx in cands if t in subject):
                tried.append(f"{r['ans']} (not mentioned in the article about the subject: {subject[0]})")
                continue
            stmt = self._statement(question, r["ans"])
            e, c = self.verifier.check(f"{r['title']}. {r['sent']}", stmt)
            if e < VERIFY_SUPPORT or c >= 0.5:
                e2, c2 = self.verifier.check(f"{r['title']}. {r['text'][:1800]}", stmt)   # sentence may lack context
                e, c = max(e, e2), max(c, c2)
            if e >= VERIFY_SUPPORT and c < 0.5:
                res.update(retrieved=True, sources=[r["title"]], reader_confidence=r["conf"], verified_support=e,
                           corrected_answer=r["ans"], correction_statement=stmt,
                           final_response=(f"I'm not sure about my first answer (hallucination risk "
                                           f"{(res.get('hallucination_prob') or 0):.0%}), so I checked Wikipedia. "
                                           f"The correct answer is: {r['ans']}.\n     Source - Wikipedia, "
                                           f"\"{r['title']}\": \"{r['sent']}\""))
                return True
            tried.append(f"{r['ans']} (not supported: {stmt})")
        res["correction_rejected"] = "; ".join(tried)
        return False

    def _correct(self, res, question, max_new_tokens):
        """Try to replace a likely-wrong answer with one grounded in Wikipedia. Returns True if corrected."""
        if not self.use_retrieval or res.get("future") or is_future_question(question):
            return False
        if self.reader is not None:
            return self._correct_with_reader(res, question)            # also used for pre-generation refusals
        t0 = time.perf_counter()
        ctx, titles = search_wikipedia(question)
        res["timings_ms"]["retrieval"] = (time.perf_counter() - t0) * 1000
        if not ctx:
            return False
        rag_prompt = chat_prompt(self.tok, question, system=RAG_SYSTEM_PROMPT.format(context=ctx))
        g = generate_with_features(self.model, self.tok, [rag_prompt], max_new_tokens=min(160, max_new_tokens),
                                   layers=self.info["layers"])[0]
        ans = g.response
        if not ans or (is_abstention(ans) and not PREMISE_FIX.search(ans)):
            return False
        if not grounded(question, ans, ctx):
            res["correction_rejected"] = ans          # the corrected answer wasn't supported by the article
            return False
        res.update(retrieved=True, sources=titles, final_response=ans)
        return True

    def _fallback(self, res, question, max_new_tokens, t_start):
        """6: risky → correct it from Wikipedia (grounded), or explain honestly instead of guessing."""
        if self._correct(res, question, max_new_tokens):
            res["timings_ms"]["total"] = (time.perf_counter() - t_start) * 1000
            return res
        res["final_response"] = accommodated_reply(res, question)
        res["timings_ms"]["total"] = (time.perf_counter() - t_start) * 1000
        return res
