"""Real S4D kernels of TimeSSM-10M (first layer) at w = 1 and w = 2, for the explainer.   kernel_data.py <out json>"""
import json, sys
import numpy as np, torch
from timessm import from_pretrained

m = from_pretrained("IUseAMouse/timessm-10m"); m.eval()
s4d = m.ssm[0].ssm
L = 48
with torch.no_grad():
    k1 = s4d.kernel(L, torch.tensor([1.0]))[0].numpy()
    k2 = s4d.kernel(L, torch.tensor([2.0]))[0].numpy()
# a channel whose kernel rings: most energy off zero lag and a few sign changes in the first 24 lags
score = [np.abs(k1[h, 1:24]).sum() / (np.abs(k1[h, 0]) + 1e-9) * (np.sum(np.diff(np.sign(k1[h, :24])) != 0) >= 3)
         for h in range(k1.shape[0])]
h = int(np.argmax(score))
z = np.abs(k1[h]).max()
json.dump({"channel": h, "k1": np.round(k1[h] / z, 4).tolist(), "k2": np.round(k2[h] / z, 4).tolist(),
           "n_state": s4d.d_state, "d_model": s4d.d_model}, open(sys.argv[1], "w"))
print(type(m.ssm[0]).__name__, s4d.d_model, s4d.d_state, "channel", h, np.round(k1[h, :12] / z, 2), np.round(k2[h, :12] / z, 2))
ws = np.round(np.linspace(1, 2, 21), 3)
with torch.no_grad():
    ks = s4d.kernel(L, torch.tensor(ws, dtype=torch.float32))[:, h].numpy() / z
d = json.load(open(sys.argv[1])); d["ws"] = ws.tolist(); d["ks"] = np.round(ks, 4).tolist()
json.dump(d, open(sys.argv[1], "w"))
