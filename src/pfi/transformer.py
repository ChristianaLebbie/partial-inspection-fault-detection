"""Causal Transformer for irregularly observed multivariate inspections (a modern sequence baseline, for the papers).

Each machine's inspections are read in time order. At step t the token is built from the current readings with
unmeasured sensors set to 0 (standardised scale), the missingness mask, the last observed value of every sensor
(strictly earlier), the time since each sensor was last observed (log1p, in inspections) and the static inputs.
A linear layer maps the token to d_model, a learned position embedding is added, and a Transformer encoder with a
CAUSAL attention mask (each step attends only to itself and earlier steps) and a padding mask produces a fault logit
at every step. The model therefore uses exactly the information AMA and GRU-D use, in a self-attention architecture
of the kind used by recent irregular-time-series models (e.g. SAITS, mTAN-style encoders).

Training mirrors GRU-D: Adam, mini-batches of machines, class-weighted BCE, early stopping on the PR-AUC of held-out
training machines.
"""
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score


class CausalTransformer(nn.Module):
    def __init__(self, d, d_static, d_model=64, heads=4, layers=2, dropout=0.1, max_len=4096):
        super().__init__()
        self.inp = nn.Linear(4 * d + d_static, d_model)
        self.pos = nn.Embedding(max_len, d_model)
        layer = nn.TransformerEncoderLayer(d_model, heads, 2 * d_model, dropout, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers)
        self.out = nn.Linear(d_model, 1)

    def forward(self, x, m, delta, xlast, static, valid):
        B, T, _ = x.shape
        tok = torch.cat([x * m, m, xlast, torch.log1p(delta), static], -1)
        h = self.inp(tok) + self.pos(torch.arange(T, device=x.device))[None]
        causal = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), 1)
        h = self.enc(h, mask=causal, src_key_padding_mask=~valid)
        return self.out(h).squeeze(-1)


def _sub(s, i):
    return {k: v[i] for k, v in s.items()}


def fit_predict_transformer(seq_tr, y_tr, seq_val, y_val, seq_te, seed, epochs=150, patience=15, lr=1e-3,
                            d_model=64, layers=2, heads=4, dropout=0.1, batch=8, also=None):
    torch.manual_seed(seed); np.random.seed(seed)
    d = seq_tr["x"].shape[2]; ds = seq_tr["static"].shape[2]
    T = max(seq_tr["x"].shape[1], seq_val["x"].shape[1], seq_te["x"].shape[1], also["x"].shape[1] if also is not None else 0)
    net = CausalTransformer(d, ds, d_model, heads, layers, dropout, max_len=T + 1)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    vtr = seq_tr["valid"]; ytr = y_tr[vtr]
    pos_w = torch.tensor(min(20.0, float((ytr == 0).sum() / max(1, (ytr == 1).sum()))))
    lossf = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    args = lambda s: (s["x"], s["m"], s["delta"], s["xlast"], s["static"], s["valid"])
    best, best_state, bad, ep = -1, None, 0, 0
    for ep in range(epochs):
        net.train(); perm = torch.randperm(vtr.shape[0])
        for k in range(0, len(perm), batch):
            i = perm[k:k + batch]; sb = _sub(seq_tr, i); vb = sb["valid"]
            if vb.sum() == 0:
                continue
            opt.zero_grad(); z = net(*args(sb)); loss = lossf(z[vb], y_tr[i][vb]); loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        net.eval()
        with torch.no_grad():
            pv = torch.sigmoid(net(*args(seq_val)))[seq_val["valid"]].numpy()
        yv = y_val[seq_val["valid"]].numpy()
        score = average_precision_score(yv, pv) if yv.sum() > 0 else -loss.item()
        if score > best + 1e-4:
            best, bad = score, 0; best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best_state); net.eval()
    with torch.no_grad():
        pte = torch.sigmoid(net(*args(seq_te))).numpy()
        if also is not None:  # predictions for a second set of sequences from the same fitted network
            return pte, ep + 1, best, torch.sigmoid(net(*args(also))).numpy()
        return pte, ep + 1, best
