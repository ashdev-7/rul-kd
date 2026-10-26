"""One training run (training-protocol.md, sections 5, 6 and 12). Never opens a test file."""
import hashlib
import json
import os
import platform
import random
import time

import numpy as np
import torch

from . import data, model

ARMS = ("alone", "kd_out", "kd_attn", "self")
BATCH = 256
WARMUP_EPOCHS = 3
CLIP = 1.0
EPS = 1e-8

DEFAULTS = {"lr": 1e-3, "dropout": 0.0, "wd": 1e-4, "alpha": 0.0, "beta": 0.0,
            "max_epochs": 60, "patience": 10, "teacher": None, "init": None, "frac": None, "window": None,
            "noise": None, "age": None}
HASH_KEYS = ("dataset", "model", "arm", "seed", "lr", "dropout", "wd", "alpha", "beta",
             "max_epochs", "patience", "teacher")
# Amendment A (section 17), B (section 18), C (section 19) and E (section 21) keys enter the hash only when set,
# so earlier names are unchanged; window None means data.WINDOW (30); noise None means no input noise; age None
# means no cycle-number input
OPTIONAL_KEYS = ("init", "frac", "window", "noise", "age")
ENSEMBLE_SEP = "+"


def run_name(cfg):
    fields = {k: cfg[k] for k in HASH_KEYS}
    fields.update({k: cfg[k] for k in OPTIONAL_KEYS if cfg.get(k) is not None})
    key = json.dumps(fields, sort_keys=True)
    h = hashlib.sha1(key.encode()).hexdigest()[:8]
    return "%s_%s_%s_s%d_%s" % (cfg["dataset"], cfg["model"], cfg["arm"], cfg["seed"], h)


def window_of(cfg):
    return data.WINDOW if cfg.get("window") is None else cfg["window"]


def n_inputs_of(cfg):
    return model.N_SENSORS + 1 if cfg.get("age") else model.N_SENSORS


def add_noise(xb, sigma, age):
    """Section 19.3: fresh Gaussian noise on every training window (z-score units, padded rows included).
    Section 21.2: with age, the cycle-number column gets none."""
    eps = torch.randn(xb.shape, device=xb.device)
    if age:
        eps[..., model.N_SENSORS:] = 0.0
    return xb + sigma * eps


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_run(out_dir, name, device="cpu"):
    """Rebuild the model of a finished run with its best-epoch weights."""
    with open(os.path.join(out_dir, name + ".json")) as f:
        res = json.load(f)
    net = model.build(res["cfg"]["model"], res["cfg"]["dropout"], window_of(res["cfg"]), n_inputs_of(res["cfg"]))
    net.load_state_dict(torch.load(os.path.join(out_dir, name + ".pt"), map_location=device))
    return net.to(device).eval(), res


class Ensemble(torch.nn.Module):
    """Mean output and mean head-averaged last-block attention of several trained runs (section 17.1)."""

    def __init__(self, members):
        super().__init__()
        self.members = torch.nn.ModuleList(members)

    def forward(self, x, return_attn=False):
        outs = [m(x, return_attn=return_attn) for m in self.members]
        if not return_attn:
            return torch.stack(outs).mean(0)
        return torch.stack([o[0] for o in outs]).mean(0), torch.stack([o[1] for o in outs]).mean(0)


def load_teacher(out_dir, teacher, device="cpu"):
    """A single run, or several run names joined by ENSEMBLE_SEP; returns (model, list of results)."""
    loaded = [load_run(out_dir, n, device) for n in teacher.split(ENSEMBLE_SEP)]
    if len(loaded) == 1:
        return loaded[0][0], [loaded[0][1]]
    return Ensemble([m for m, _ in loaded]).to(device).eval(), [r for _, r in loaded]


def attn_kl(p_teacher, p_student):
    """KL(teacher row || student row), mean over rows and batch."""
    return (p_teacher * (torch.log(p_teacher + EPS) - torch.log(p_student + EPS))).sum(-1).mean()


def loss_fn(arm, alpha, beta, y_s, y, y_t=None, a_s=None, a_t=None):
    hard = torch.mean((y_s - y) ** 2)
    if arm == "alone":
        return hard, hard
    loss = (1.0 - alpha) * hard + alpha * torch.mean((y_s - y_t) ** 2)
    if arm == "kd_attn":
        loss = loss + beta * attn_kl(a_t, a_s)
    return loss, hard


@torch.no_grad()
def rmse_cycles(net, x, y, batch=4096):
    net.eval()
    se = 0.0
    for i in range(0, len(x), batch):
        pred = (net(x[i:i + batch]) * data.CAP).clamp(0, data.CAP)
        se += torch.sum((pred - y[i:i + batch] * data.CAP) ** 2).item()
    return (se / len(x)) ** 0.5


def run(cfg, out_dir, data_dir=None, device=None, verbose=False):
    """Train one model. Skips and returns the stored result if the run already exists."""
    cfg = {**DEFAULTS, **cfg}
    assert cfg["arm"] in ARMS and cfg["model"] in model.ALL_MODELS
    assert (cfg["arm"] == "alone") == (cfg["teacher"] is None)
    # section 18 adds only 'alone' runs; distillation stays within the time-attention Transformers
    assert cfg["arm"] == "alone" or model.family(cfg["model"]) == "time_transformer"
    assert cfg["window"] is None or cfg["window"] != data.WINDOW, "use window=None for the default window"
    assert cfg["noise"] is None or cfg["noise"] > 0, "use noise=None for no input noise"
    assert cfg["age"] in (None, True), "use age=None for no cycle-number input"
    # section 21 adds only 'alone' runs of the time-attention Transformers
    assert cfg["age"] is None or (cfg["arm"] == "alone" and model.family(cfg["model"]) == "time_transformer")
    os.makedirs(out_dir, exist_ok=True)
    name = run_name(cfg)
    json_path = os.path.join(out_dir, name + ".json")
    if os.path.exists(json_path):
        with open(json_path) as f:
            return json.load(f)

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = data_dir or data.default_data_dir()
    t0 = time.time()
    d = data.prepare(data_dir, cfg["dataset"], cfg["seed"], cfg["frac"], window_of(cfg), bool(cfg["age"]))
    x_tr = torch.from_numpy(d["x_train"]).to(device)
    y_tr = torch.from_numpy(d["y_train"]).to(device)
    x_va = torch.from_numpy(d["x_val"]).to(device)
    y_va = torch.from_numpy(d["y_val"]).to(device)

    # the 'self' arm keeps the split of seed s and initialises from seed 100 + s;
    # ensemble members (section 17.1) set their initialisation seed explicitly
    if cfg["init"] is not None:
        torch_seed = cfg["init"]
    else:
        torch_seed = cfg["seed"] + 100 if cfg["arm"] == "self" else cfg["seed"]
    set_seed(torch_seed)
    net = model.build(cfg["model"], cfg["dropout"], window_of(cfg), n_inputs_of(cfg)).to(device)

    teacher = None
    if cfg["teacher"] is not None:
        teacher, t_results = load_teacher(out_dir, cfg["teacher"], device)
        for t_res in t_results:
            assert t_res["cfg"]["dataset"] == cfg["dataset"] and t_res["cfg"]["seed"] == cfg["seed"], \
                "teacher and student must share dataset and split"
        for p in teacher.parameters():
            p.requires_grad_(False)

    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], betas=(0.9, 0.999), eps=1e-8,
                            weight_decay=cfg["wd"])
    n = len(x_tr)
    steps_per_epoch = (n + BATCH - 1) // BATCH
    warmup_steps = WARMUP_EPOCHS * steps_per_epoch
    gen = torch.Generator(device="cpu").manual_seed(torch_seed)
    need_attn = cfg["arm"] == "kd_attn"

    best_val, best_epoch, best_state, step = float("inf"), -1, None, 0
    best_train_eval = float("nan")
    history = []
    for epoch in range(cfg["max_epochs"]):
        net.train()
        perm = torch.randperm(n, generator=gen).to(device)
        hard_sum = torch.zeros((), device=device)  # summed on the device: no GPU sync per step
        for i in range(0, n, BATCH):
            idx = perm[i:i + BATCH]
            xb, yb = x_tr[idx], y_tr[idx]
            if cfg["noise"] is not None:
                # a teacher, if any, sees the same noisy window
                xb = add_noise(xb, cfg["noise"], cfg["age"])
            step += 1
            for g in opt.param_groups:
                g["lr"] = cfg["lr"] * min(1.0, step / warmup_steps)
            y_t = a_t = a_s = None
            if teacher is not None:
                with torch.no_grad():
                    if need_attn:
                        y_t, a_t = teacher(xb, return_attn=True)
                    else:
                        y_t = teacher(xb)
            if need_attn:
                y_s, a_s = net(xb, return_attn=True)
            else:
                y_s = net(xb)
            loss, hard = loss_fn(cfg["arm"], cfg["alpha"], cfg["beta"], y_s, yb, y_t, a_s, a_t)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), CLIP)
            opt.step()
            hard_sum += hard.detach() * len(idx)
        train_rmse = (hard_sum.item() / n) ** 0.5 * data.CAP
        val = rmse_cycles(net, x_va, y_va)
        history.append({"epoch": epoch + 1, "train_rmse": train_rmse, "val_rmse": val})
        if verbose:
            print("%s epoch %2d train %.3f val %.3f" % (name, epoch + 1, train_rmse, val), flush=True)
        if val < best_val:
            best_val, best_epoch = val, epoch + 1
            # training error of the kept model with dropout off, comparable with val_rmse
            best_train_eval = rmse_cycles(net, x_tr, y_tr)
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        elif epoch + 1 - best_epoch >= cfg["patience"]:
            break

    torch.save(best_state, os.path.join(out_dir, name + ".pt"))
    res = {"name": name, "cfg": cfg, "val_rmse": best_val, "train_rmse_eval": best_train_eval,
           "best_epoch": best_epoch,
           "epochs_run": len(history), "history": history,
           "params": model.count_params(net), "n_train_windows": n, "n_val_windows": len(x_va),
           "device": str(device), "torch": torch.__version__, "python": platform.python_version(),
           "wall_seconds": time.time() - t0}
    tmp = json_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(res, f, indent=1)
    os.replace(tmp, json_path)
    return res
