"""Forecasts of TimeSSM-10M for the explainer of the site: one hourly series of UCI electricity, read at its own rate,
coarser by 2 and 4 and finer by 2; each rate scored on a causal backtest (the last 72 hours of the context held out),
the two best kept and their medians and quantiles averaged on the native grid (an illustration of RateIN, not its
exact mixture).    anim_data.py <data dir> <out json>"""
import json, sys
import numpy as np, pandas as pd, torch
from timessm import delta_scale, from_pretrained

CTX, H = 384, 72
data, out = sys.argv[1:3]
model = from_pretrained("IUseAMouse/timessm-10m"); model.eval()
d = pd.read_parquet(f"{data}/monash_electricity_hourly/data.parquet")


def strength(x):
    x = (x - x.mean()) / (x.std() + 1e-9); return float(np.mean(x[24:] * x[:-24]))


best = max((np.asarray(t, float)[-(CTX + H) - 2000:-2000] for t in d["target"][:120] if len(t) > CTX + H + 2000),
           key=strength)
ctx, truth = best[:CTX], best[CTX:]
RATES = {"x1/4": 4, "x1/2": 2, "x1": 1, "x2": 0.5}   # factor on the step: >1 coarser, <1 finer


def resample(x, f):
    if f >= 1:
        f = int(f); n = len(x) // f * f; return x[len(x) - n:].reshape(-1, f).mean(1)
    k = int(1 / f); t = np.arange(len(x)); return np.interp(np.arange(0, len(x) - 1 + 1e-9, 1 / k), t, x)


def back(q, f, n):  # forecast on the grid of rate f -> native grid, n steps
    if f >= 1:
        return np.repeat(q, int(f), axis=0)[:n]
    return q[:: int(1 / f)][:n]


def forecast(x, f, h):
    xs = resample(x, f); hs = int(np.ceil(h / f))
    w = delta_scale(24 / f, *model.delta_range)
    with torch.no_grad():
        o = model.forecast(torch.tensor(xs, dtype=torch.float32)[None], hs, w=w)
    return back(o["quantiles_denorm"][0].numpy(), f, h)


res = {}
for name, f in RATES.items():
    bt = forecast(ctx[:-H], f, H)
    res[name] = {"backtest_mae": float(np.abs(bt[:, 4] - ctx[-H:]).mean()), "q": forecast(ctx, f, H)}
keep = sorted(res, key=lambda k: res[k]["backtest_mae"])[:2]
mix = np.mean([res[k]["q"] for k in keep], axis=0)
m, s = np.median(ctx), ctx.std()
z = lambda a: np.round((np.asarray(a) - m) / s, 3).tolist()
json.dump({"ctx": z(ctx), "truth": z(truth), "keep": keep,
           "rates": {k: {"mae": round(v["backtest_mae"] / s, 4), "q": z(v["q"])} for k, v in res.items()},
           "mix": z(mix),
           "crps_native": None}, open(out, "w"))
print({k: round(v["backtest_mae"] / s, 3) for k, v in res.items()}, "keep", keep,
      "mix MAE", round(float(np.abs(mix[:, 4] - truth).mean() / s), 3),
      "native MAE", round(float(np.abs(res["x1"]["q"][:, 4] - truth).mean() / s), 3))
