"""
Hallucination-Vaccine Chatbot (v2)
==================================

Wraps a Qwen2.5-Instruct model with three activation probes trained in hallucination_vaccine/:

  1. Router probe      — is this a factual question? (chit-chat / creative / coding → answered normally)
  2. Pre-generation    — reads the question's activations; skips generation when failure is near-certain
  3. Answer probe      — reads the answer's activations (captured during generation, no extra pass)
                         → calibrated hallucination risk

If the risk is above the calibrated threshold, the bot refuses (🚫). Optionally (HV_RETRIEVAL=1) it first
looks the question up on Wikipedia and answers from the retrieved text (📚).

Risk display:
    🟢 low (< 35%)   🟡 medium (< 60%)   🔴 likely wrong: shown only with a warning   🚫 withheld   📚 answered from Wikipedia
    💬 conversational message — not fact-checked

Without trained checkpoints the bot falls back to entropy-only scoring.
"""

import math
import os
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# ── Project path ──────────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
HV_DIR = os.path.join(SCRIPT_DIR, "hallucination_vaccine")
sys.path.insert(0, HV_DIR)

# ── Settings ──────────────────────────────────────────────────────────────────
BACKBONE = "qwen2_5_0_5b"
CONFIG = os.path.join(HV_DIR, "configs", f"{BACKBONE}.yaml")
ENABLE_RETRIEVAL = os.environ.get("HV_RETRIEVAL", "1") != "0"   # Wikipedia correction step (HV_RETRIEVAL=0 = offline)
# HV_MODE selects what to demonstrate:
#   before — the plain model with NO probes (entropy score only, as before probe training)
#   after  — probe-gated, calibrated threshold (default)
#   strict — probe-gated, stricter threshold 0.70 (refuses more risky answers)
MODE = os.environ.get("HV_MODE", "after").strip().lower()
MODE = {"baseline": "before", "probe": "after"}.get(MODE, MODE)
if MODE not in ("before", "after", "strict"):
    print(f"Unknown HV_MODE '{MODE}' — use before, after or strict. Using 'after'.")
    MODE = "after"
STRICT_THRESHOLD = 0.70
THRESHOLD = os.environ.get("HV_THRESHOLD") or (str(STRICT_THRESHOLD) if MODE == "strict" else None)
ENTROPY_ABSTAIN = 4.0         # nats — secondary guard
ENTROPY_HIGH = 3.0
ENTROPY_MED = 2.0
MAX_NEW_TOKENS = 512
TEMPERATURE = 0.3
TOP_P = 0.9

from src.prompts import SYSTEM_PROMPT  # noqa: E402,F401
from src.utils import load_config  # noqa: E402

cfg = load_config(CONFIG)
MODEL_ID = cfg["model"]["name"]
CKPT_DIR = os.path.join(HV_DIR, cfg["inference"]["checkpoint_dir"])


def risk_emoji(prob: float, threshold: float) -> str:
    if prob >= threshold:
        return "🚫"
    if prob >= 0.60:
        return "🔴"
    if prob >= 0.35:
        return "🟡"
    return "🟢"


def entropy_to_prob(entropy: float) -> float:
    """Map entropy (nats) to a pseudo-probability in [0,1] for display (fallback mode only)."""
    return 1 / (1 + math.exp(-1.2 * (entropy - 2.5)))


# ── Load model ────────────────────────────────────────────────────────────────
print(f"Loading {MODEL_ID} ...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, dtype="auto", device_map="auto", use_kernels=False  # hub kernels need Triton (unavailable on Windows)
)
base_model.eval()
device = next(base_model.parameters()).device
print(f"Running on: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

# ── Try to load probes ────────────────────────────────────────────────────────
generator = None
if MODE == "before":
    print("⚪ BEFORE mode — plain model, NO hallucination probes (only an entropy score is shown).")
elif os.path.exists(os.path.join(CKPT_DIR, "best_probe.pt")):
    try:
        from src.inference import ProbeGatedGenerator
        generator = ProbeGatedGenerator(base_model, tokenizer, CKPT_DIR, device=str(device),
                                        use_retrieval=ENABLE_RETRIEVAL, entropy_abstain=ENTROPY_ABSTAIN,
                                        threshold=float(THRESHOLD) if THRESHOLD else None)
        parts = ["answer probe"] + (["pre-generation probe"] if generator.pre_probe else []) + \
                (["question router"] if generator.router else [])
        if os.environ.get("HV_THRESHOLD"):
            src_txt = "set by HV_THRESHOLD"
        elif MODE == "strict":
            src_txt = "STRICT mode"
        else:
            src_txt = "calibrated: refuses ≤10% of correct answers"
        label = "STRICT" if MODE == "strict" else "AFTER"
        print(f"✅ {label} mode — probe-gated: {', '.join(parts)} | abstain threshold τ = {generator.threshold:.2f} ({src_txt})")
        if ENABLE_RETRIEVAL:
            print("🌐 Correction ON — when the probe flags an answer, it is corrected from Wikipedia (en.wikipedia.org); "
                  "set HV_RETRIEVAL=0 to stay offline")
        else:
            print("🔒 Offline mode — risky answers are withheld instead of corrected (HV_RETRIEVAL=1 to enable correction)")
    except Exception as e:  # noqa: BLE001
        print(f"⚠  Could not load probes ({e}). Falling back to entropy mode.")
        generator = None
else:
    print("ℹ  No probe checkpoint found — using entropy-based risk scoring.")
    print("   Train the probes: see README section 'Training the Probes'")


def show(res):
    th = generator.threshold
    t = res["timings_ms"]
    total = t.get("total", 0) / 1000
    if res["mode"] == "chat":
        print(f"\n💬 [Hallucination Risk: none — conversational reply, no factual claims to check | {total:.1f}s]")
        print(f"Bot: {res['final_response']}\n")
        return True
    risk = res["hallucination_prob"]
    if res.get("future"):
        head = "Future event — no true answer exists yet, nothing generated"
    elif res.get("early_abstain"):
        head = f"Pre-generation risk {risk:.0%} ≥ {generator.pre_threshold:.2f} — answer skipped"
    elif res.get("entropy_guard"):
        head = f"Risk {risk:.0%} | entropy {res['entropy']:.2f} nats ≥ {ENTROPY_ABSTAIN} — too uncertain"
    elif res.get("verified"):
        head = f"Hallucination Risk: {risk:.1%} → checked: CONFIRMED by Wikipedia"
    elif res.get("unverified"):
        head = f"Hallucination Risk: {risk:.1%} — not confirmed by Wikipedia"
    elif res.get("honest"):
        head = "Hallucination Risk: none — the model declined / corrected the premise instead of guessing"
    else:
        head = f"Hallucination Risk: {risk:.1%}"
    if res.get("claims_rerouted"):
        head += " (reply states facts → fact-checked)"
    probe_ms = t.get("answer_probe")
    probe_txt = f" | probe {probe_ms:.1f} ms" if probe_ms is not None else ""
    if res["retrieved"]:
        print(f"\n📚 [{head} → CORRECTED from Wikipedia: {', '.join(res['sources'])} | {total:.1f}s]")
        if res.get("raw_response"):
            raw = res["raw_response"]
            print(f"   (model's original answer, withheld: {raw[:120]}{'…' if len(raw) > 120 else ''})")
        print(f"Bot: {res['final_response']}\n")
        return True
    if res["is_hallucinated"]:
        print(f"\n🚫 [{head} — ABSTAINED{probe_txt} | {total:.1f}s]")
        print(f"Bot: {res['final_response']}\n")
        return False
    emoji = "🟢" if (res.get("honest") or res.get("verified")) else risk_emoji(risk, th)
    warn = (" — not confirmed by Wikipedia" if res.get("unverified") else " — may be wrong, shown with a warning") \
        if res.get("caution") else ""
    print(f"\n{emoji} [{head}{warn}{probe_txt} | {total:.1f}s]")
    print(f"Bot: {res['final_response']}\n")
    return True


# ── Chat loop ─────────────────────────────────────────────────────────────────
history = []
print("\n--- Hallucination-Vaccine Chatbot Ready! (Type 'exit' to stop) ---\n")

while True:
    try:
        user_input = input("You: ").strip()
        if not user_input:
            continue
        if user_input.lower() in ["exit", "quit", "q"]:
            print("Goodbye!")
            break

        if generator is not None:
            res = generator.respond(user_input, history[-6:], max_new_tokens=MAX_NEW_TOKENS,
                                    temperature=TEMPERATURE, top_p=TOP_P)
            if show(res):
                history += [{"role": "user", "content": user_input},
                            {"role": "assistant", "content": res["final_response"]}]
            continue

        # ── Entropy fallback mode ─────────────────────────────────────────
        from src.features import generate_with_features
        from src.prompts import chat_prompt
        prompt = chat_prompt(tokenizer, user_input, history[-6:])
        g = generate_with_features(base_model, tokenizer, [prompt], max_new_tokens=MAX_NEW_TOKENS,
                                   do_sample=True, temperature=TEMPERATURE, top_p=TOP_P, layers=[0])[0]
        entropy, response = g.entropy_mean, g.response
        prob = entropy_to_prob(entropy)
        if entropy >= ENTROPY_ABSTAIN:
            print(f"\n🚫 [Entropy: {entropy:.2f} nats — ABSTAINED (too uncertain)]")
            print("Bot: I'm not confident enough to answer this accurately. Please verify with a reliable source.\n")
            continue
        emoji = "🔴" if entropy >= ENTROPY_HIGH else "🟡" if entropy >= ENTROPY_MED else "🟢"
        print(f"\n{emoji} [Entropy Risk: {entropy:.2f} nats ({prob:.0%})]")
        print(f"Bot: {response}\n")
        history += [{"role": "user", "content": user_input}, {"role": "assistant", "content": response}]

    except KeyboardInterrupt:
        print("\nSession interrupted. Exiting...")
        break
