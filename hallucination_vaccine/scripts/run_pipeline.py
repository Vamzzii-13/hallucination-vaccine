"""Run the whole v2 pipeline (Qwen2.5-0.5B), one GPU job at a time. Safe to re-run: finished
steps are skipped and extraction resumes from its last saved shard.

Usage (from hallucination_vaccine/):
    python scripts/run_pipeline.py
"""

import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable
BACKBONES = sys.argv[1:] or ["qwen2_5_0_5b"]
LOG = os.path.join(HERE, "results", "pipeline_log.txt")


def log(msg):
    line = time.strftime("[%Y-%m-%d %H:%M:%S] ") + msg
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run(step, args, done_file, logfile):
    if os.path.exists(os.path.join(HERE, done_file)):
        log(f"skip  {step} (found {done_file})")
        return
    log(f"start {step}")
    t0 = time.time()
    with open(os.path.join(HERE, logfile), "a", encoding="utf-8") as f:
        rc = subprocess.call([PY, *args], cwd=HERE, stdout=f, stderr=subprocess.STDOUT,
                             env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    log(f"end   {step} rc={rc} ({(time.time() - t0) / 60:.1f} min)")
    if rc != 0:
        log("pipeline stopped on error")
        sys.exit(rc)


for b in BACKBONES:
    cfg = f"configs/{b}.yaml"
    run(f"{b}: extract", ["scripts/extract_activations.py", "--config", cfg],
        f"data/{b}/resp_mean.pt", f"results/extract_{b}_log.txt")
    run(f"{b}: web data", ["scripts/extract_activations.py", "--config", cfg, "--extra"],
        f"data/{b}_web/resp_mean.pt", f"results/extract_{b}_web_log.txt")
    run(f"{b}: traps", ["scripts/extract_traps.py", "--config", cfg],
        f"data/{b}_traps/resp_mean.pt", f"results/traps_{b}_log.txt")
    run(f"{b}: router", ["scripts/train_router.py", "--config", cfg],
        f"checkpoints/{b}/router_probe.pt", f"results/router_{b}_log.txt")
    run(f"{b}: experiments", ["scripts/run_experiments.py", "--config", cfg],
        f"results/{b}/metrics.json", f"results/experiments_{b}_log.txt")
    run(f"{b}: system eval", ["scripts/eval_system.py", "--config", cfg, "--n", "250"],
        f"results/{b}/system_eval.json", f"results/system_{b}_log.txt")
    run(f"{b}: trap test", ["scripts/trap_test.py", "--config", cfg],
        f"results/{b}/trap_test.json", f"results/trap_test_{b}_log.txt")
log("pipeline finished")
