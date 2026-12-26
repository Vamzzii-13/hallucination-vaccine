"""Uniform loaders for factual QA datasets → list of {question, gold, aliases, source}."""

import random

from datasets import load_dataset


def load_triviaqa(n, seed):
    ds = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="validation")
    ds = ds.shuffle(seed=seed).select(range(min(n, len(ds))))
    return [{"question": r["question"].strip(), "gold": r["answer"]["value"],
             "aliases": list(set(r["answer"]["aliases"] + r["answer"]["normalized_aliases"])),
             "source": "triviaqa"} for r in ds]


def load_nq(n, seed):
    ds = load_dataset("google-research-datasets/nq_open", split="validation")
    ds = ds.shuffle(seed=seed).select(range(min(n, len(ds))))
    out = []
    for r in ds:
        q = r["question"].strip()
        q = q[0].upper() + q[1:]
        if not q.endswith("?"):
            q += "?"
        out.append({"question": q, "gold": r["answer"][0], "aliases": list(r["answer"]), "source": "nq"})
    return out


def load_sciq(n, seed):
    ds = load_dataset("allenai/sciq", split="train")
    ds = ds.shuffle(seed=seed).select(range(min(n, len(ds))))
    return [{"question": r["question"].strip(), "gold": r["correct_answer"],
             "aliases": [r["correct_answer"]], "source": "sciq"} for r in ds]


def load_popqa(n, seed):
    """PopQA: entity-centric questions incl. many long-tail (unpopular) entities where small models hallucinate."""
    import json as _json
    ds = load_dataset("akariasai/PopQA", split="test").shuffle(seed=seed).select(range(n))
    return [{"question": r["question"].strip(), "gold": _json.loads(r["possible_answers"])[0],
             "aliases": _json.loads(r["possible_answers"]), "source": "popqa"} for r in ds]


def load_webq(n, seed):
    """WebQuestions: real questions people typed into a search engine."""
    ds = load_dataset("stanfordnlp/web_questions", split="train").shuffle(seed=seed)
    ds = ds.select(range(min(n, len(ds))))
    out = []
    for r in ds:
        q = r["question"].strip()
        q = q[0].upper() + q[1:]
        out.append({"question": q, "gold": r["answers"][0], "aliases": list(r["answers"]), "source": "webq"})
    return out


LOADERS = {"triviaqa": load_triviaqa, "nq": load_nq, "sciq": load_sciq, "popqa": load_popqa, "webq": load_webq}


def load_factual(spec: dict, seed: int):
    """spec: {dataset_name: num_samples}"""
    items = []
    for name, n in spec.items():
        items += LOADERS[name](n, seed)
    random.Random(seed).shuffle(items)
    return items
