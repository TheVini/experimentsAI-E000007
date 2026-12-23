"""E000007 training entry point.

python -m src.main --stage tune  [--arm A]     # 12 random-search trials per arm
python -m src.main --stage final [--arm A]     # 10 seeds per arm with the best tuned config
python -m src.main --stage smoke               # 1 epoch per arm, only to measure speed
"""
import argparse, json, math, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from . import data, runlog
from .model import ARMS, Net

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
SPACE = yaml.safe_load(open(ROOT / "configs" / "search_space.yaml", encoding="utf-8"))
DEV = "cuda"


def sample_trials():
    rng = np.random.default_rng(SPACE["sampler_seed"])
    trials = []
    for _ in range(SPACE["n_trials"]):
        t = {}
        for k in ("lr", "weight_decay", "head_init_mult"):
            lo, hi = SPACE[k]["low"], SPACE[k]["high"]
            t[k] = float(math.exp(rng.uniform(math.log(lo), math.log(hi))))
        trials.append(t)
    return trials


@torch.no_grad()
def evaluate(model, x, y):
    model.eval()
    correct = 0
    for k in range(0, len(x), 1000):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(x[k:k + 1000])
        correct += (out.argmax(1) == y[k:k + 1000]).sum().item()
    return 100.0 * correct / len(x)


def train_one(arm, cfg, seed, epochs, d, eval_on):
    """Train one model. eval_on: 'val' (45k/5k split) or 'test' (50k train, 10k test)."""
    torch.manual_seed(seed); np.random.seed(seed)
    gen = torch.Generator(device=DEV); gen.manual_seed(seed)
    xtr, ytr = d["train"]
    if eval_on == "val":
        perm = torch.randperm(50000, generator=torch.Generator().manual_seed(12345)).to(DEV)  # fixed split
        xva, yva = xtr[perm[45000:]], ytr[perm[45000:]]
        xtr, ytr = xtr[perm[:45000]], ytr[perm[:45000]]
    else:
        xva, yva = d["test"]
    model = Net(arm, cfg["head_init_mult"]).to(DEV).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    bs = SPACE["batch_size"]
    steps = epochs * (len(xtr) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=steps, pct_start=0.15)
    t0 = time.monotonic()
    diverged = False
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(xtr), device=DEV, generator=gen)
        for k in range(len(xtr) // bs):
            idx = perm[k * bs:(k + 1) * bs]
            xb = data.augment(xtr[idx], gen).contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = F.cross_entropy(model(xb), ytr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step(); sched.step()
        if not math.isfinite(loss.item()):
            diverged = True
            break
    torch.cuda.synchronize()
    train_s = time.monotonic() - t0
    acc = 10.0 if diverged else evaluate(model, xva, yva)   # chance level if diverged
    return {"acc": acc, "train_seconds": train_s, "diverged": diverged, "final_loss": float(loss.item())}


def run_logged(name, fn):
    info = runlog.start_info()
    t0 = time.monotonic()
    status, result = 0, {}
    try:
        result = fn()
    except Exception as exc:   # failed runs are logged and count toward processing time
        status, result = 1, {"error": repr(exc)}
        raise
    finally:
        runlog.write({"name": name, **info, "duration_s": round(time.monotonic() - t0, 3), "status": status,
                      **{k: v for k, v in result.items() if k in ("acc", "diverged", "error")}})
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["tune", "final", "smoke"], required=True)
    ap.add_argument("--arm", choices=list(ARMS))
    args = ap.parse_args()
    arms = [args.arm] if args.arm else list(ARMS)
    d = data.load(DEV)
    (RES / "tune").mkdir(parents=True, exist_ok=True)
    (RES / "final").mkdir(parents=True, exist_ok=True)

    if args.stage == "smoke":
        cfg = {"lr": 3e-3, "weight_decay": 1e-4, "head_init_mult": 1.0}
        for arm in arms:
            r = run_logged(f"smoke-{arm}", lambda: train_one(arm, cfg, 0, 1, d, "val"))
            print(arm, r, flush=True)
    elif args.stage == "tune":
        for arm in arms:
            for i, cfg in enumerate(sample_trials()):
                out = RES / "tune" / f"{arm}_trial{i:02d}.json"
                if out.exists():
                    continue
                r = run_logged(f"tune-{arm}-t{i}", lambda: train_one(arm, cfg, SPACE["tune_seed"], SPACE["epochs_tune"], d, "val"))
                out.write_text(json.dumps({"arm": arm, "trial": i, "cfg": cfg, **r}, indent=1), encoding="utf-8")
                print(arm, i, cfg, r, flush=True)
    else:
        for arm in arms:
            trials = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((RES / "tune").glob(f"{arm}_trial*.json"))]
            best = max(trials, key=lambda t: t["acc"])
            cfg = best["cfg"]
            (ROOT / "configs" / f"best_{arm}.yaml").write_text(yaml.safe_dump({"arm": arm, "val_acc": best["acc"], **cfg}), encoding="utf-8")
            for seed in SPACE["final_seeds"]:
                out = RES / "final" / f"{arm}_seed{seed}.json"
                if out.exists():
                    continue
                r = run_logged(f"final-{arm}-s{seed}", lambda: train_one(arm, cfg, seed, SPACE["epochs_final"], d, "test"))
                out.write_text(json.dumps({"arm": arm, "seed": seed, "cfg": cfg, **r}, indent=1), encoding="utf-8")
                print(arm, seed, r, flush=True)


if __name__ == "__main__":
    main()
