"""Cost measurements per model size (training-protocol.md, section 10).

    python -m rulkd.costs --out results --cpu-label "Intel Core i5-11400H"
"""
import argparse
import copy
import json
import os
import platform
import random
import statistics
import tempfile
import time

import torch

from . import amend, model, train

ROUNDS = 21


def size_mb(net):
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "m.pt")
        torch.save(net.state_dict(), path)
        return os.path.getsize(path) / 1048576


def round_median(net, x, warmup=100, calls=1000):
    """Median time of one forward pass, in ms, over `calls` timed calls after `warmup` untimed ones."""
    times = []
    with torch.inference_mode():
        for _ in range(warmup):
            net(x)
        for _ in range(calls):
            t0 = time.perf_counter()
            net(x)
            times.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(times)


def inference_ms(nets, rounds=ROUNDS, seed=0):
    """Interleaved timing (protocol section 16, 2026-10-23): every round measures every model once, in a
    fresh random order, so a change in machine speed during the session falls on all models alike.
    Returns {name: list of round medians}."""
    torch.set_num_threads(1)
    nets = {k: n.cpu().eval() for k, n in nets.items()}
    x = torch.randn(1, model.WINDOW, model.N_SENSORS, generator=torch.Generator().manual_seed(0))
    order = random.Random(seed)
    out = {k: [] for k in nets}
    for _ in range(rounds):
        names = list(nets)
        order.shuffle(names)
        for k in names:
            out[k].append(round_median(nets[k], x))
    return out


def measure(cpu_label=""):
    out = {"cpu": platform.processor() or platform.machine(), "cpu_label": cpu_label, "torch": torch.__version__,
           "threads": 1, "rounds": ROUNDS, "models": {}}
    nets, flops = {}, {}
    for name in model.SIZES:
        nets[name], flops[name] = model.build(name), 2 * model.macs(name)
    # ensembles of section 17.1, measured as deployed: five members evaluated one after another
    for name in model.SIZES:
        key = "ET" if name == "T" else "ES_" + name
        nets[key] = train.Ensemble([model.build(name) for _ in range(amend.N_MEMBERS)])
        flops[key] = 2 * amend.N_MEMBERS * model.macs(name)
    times = inference_ms(nets)
    for k, net in nets.items():
        q1, q2, q3 = statistics.quantiles(times[k], n=4)
        out["models"][k] = {"params": model.count_params(net), "size_mb": size_mb(net), "flops": flops[k],
                            "inference_ms": statistics.median(times[k]), "inference_ms_q1": q1,
                            "inference_ms_q3": q3, "inference_ms_rounds": times[k]}
    return out


class _Predictor:
    """Wraps a callable on a numpy window so inference_ms can time it like a network."""

    def __init__(self, fn):
        self.fn = fn

    def __call__(self, x):
        return self.fn(x.numpy())

    def cpu(self):
        return self

    def eval(self):
        return self


def truncated_gbt(m, best_iter):
    """A copy of a fitted HistGradientBoostingRegressor that keeps only its first best_iter rounds, so that
    predict() equals the staged prediction used for evaluation (checked by the caller)."""
    t = copy.deepcopy(m)
    t._predictors = t._predictors[:best_iter]
    return t


def measure_families(out, cpu_label=""):
    """Section 18.4 item 4: every section 18 configuration and the window-30 models it is compared with,
    interleaved in one session. Networks are timed with their trained architecture (weights do not change
    the time); the GBTs are the trained seed-0 models of each subset, truncated at their best round."""
    import numpy as np
    from . import data, families, reference
    res = {"cpu": platform.processor() or platform.machine(), "cpu_label": cpu_label, "torch": torch.__version__,
           "threads": 1, "rounds": ROUNDS, "models": {}}
    nets, flops, extra = {}, {}, {}
    for m in model.SIZES:
        nets["%s_w30" % m], flops["%s_w30" % m] = model.build(m), 2 * model.macs(m)
    for m, w in families.CONFIGS:
        w = 30 if w is None else w
        nets["%s_w%d" % (m, w)], flops["%s_w%d" % (m, w)] = model.build(m, window=w), 2 * model.macs(m, w)
    for w in (30, 60):
        mlp = reference.MLP(0.0, w)
        nets["MLP_w%d" % w] = mlp
        flops["MLP_w%d" % w] = 2 * sum(l.in_features * l.out_features for l in mlp.modules()
                                       if isinstance(l, torch.nn.Linear))
    data_dir = data.default_data_dir()
    with open(os.path.join(out, "reference", "frozen.json")) as f:
        frozen30 = json.load(f)
    for ds in ("FD001", "FD002"):
        d30 = data.prepare(data_dir, ds, 0)
        g30, r30 = reference.fit("GBT", d30, 0, frozen30["%s GBT" % ds])
        predict60, info60 = reference.load_model(os.path.join(out, "reference_w60"), ds, "GBT", 0, 60)
        with open(os.path.join(out, "reference_w60", reference.model_stem(ds, "GBT", 0, 60) + ".pkl"), "rb") as f:
            import pickle
            g60 = pickle.load(f)
        for w, g, best, xval in ((30, g30, r30["best_iter"], d30["x_val"]),
                                 (60, g60, info60["best_iter"], data.prepare(data_dir, ds, 0, window=60)["x_val"])):
            t = truncated_gbt(g, best)
            assert np.array_equal(t.predict(reference.features(xval)), reference.predict_gbt(g, best, xval)), \
                "truncated GBT differs from its staged prediction"
            key = "GBT_%s_w%d" % (ds, w)
            nets[key] = _Predictor(lambda x, t=t: t.predict(reference.features(x)))
            extra[key] = {"best_iter": best, "tree_nodes": int(sum(len(p.nodes) for it in t._predictors for p in it))}
    times = inference_ms_windows(nets)
    for k, net in nets.items():
        q1, q2, q3 = statistics.quantiles(times[k], n=4)
        entry = {"inference_ms": statistics.median(times[k]), "inference_ms_q1": q1, "inference_ms_q3": q3,
                 "inference_ms_rounds": times[k], **extra.get(k, {})}
        if isinstance(net, torch.nn.Module):
            entry.update(params=model.count_params(net), size_mb=size_mb(net), flops=flops[k])
        res["models"][k] = entry
    return res


def inference_ms_windows(nets, rounds=ROUNDS, seed=0):
    """inference_ms with each model given a window of its own length (30 or 60, from the key's _w suffix)."""
    torch.set_num_threads(1)
    xs = {w: torch.randn(1, w, model.N_SENSORS, generator=torch.Generator().manual_seed(0)) for w in (30, 60)}
    order = random.Random(seed)
    out = {k: [] for k in nets}
    for _ in range(rounds):
        names = list(nets)
        order.shuffle(names)
        for k in names:
            out[k].append(round_median(nets[k].cpu().eval(), xs[int(k.rsplit("_w", 1)[1])]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--cpu-label", default="", help="CPU model name, recorded with the timings")
    ap.add_argument("--families", action="store_true", help="section 18: write costs_families.json")
    args = ap.parse_args()
    if args.families:
        res = measure_families(args.out, args.cpu_label)
        with open(os.path.join(args.out, "costs_families.json"), "w") as f:
            json.dump(res, f, indent=1)
        for name, m in res["models"].items():
            print("%-14s inference_ms %.4f (IQR %.4f-%.4f) %s" % (
                name, m["inference_ms"], m["inference_ms_q1"], m["inference_ms_q3"],
                {k: m[k] for k in ("params", "flops", "best_iter", "tree_nodes") if k in m}))
        return
    res = measure(args.cpu_label)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "costs.json"), "w") as f:
        json.dump(res, f, indent=1)
    for name, m in res["models"].items():
        print("%-5s params %7d  size_mb %.4f  flops %8d  inference_ms %.4f (IQR %.4f-%.4f)" % (
            name, m["params"], m["size_mb"], m["flops"], m["inference_ms"], m["inference_ms_q1"], m["inference_ms_q3"]))


if __name__ == "__main__":
    main()
