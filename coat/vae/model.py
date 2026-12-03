from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from coat.grammar import lang as L

GRAMMAR_ID = "coat-plan-grammar-v2"
COLLAPSE_MEAN = 0.01
COLLAPSE_STD = 0.05
KINK_SCALE = 4.0


def numeric_spec() -> list[dict]:
    out = []
    for name, (vals, scale) in L.PARAMS.items():
        if scale is None:
            continue
        vals = sorted(vals)
        f = math.log2 if scale == "log2" else float
        lo, hi = f(vals[0]), f(vals[-1])
        phi = [0.5] if hi == lo else [(f(v) - lo) / (hi - lo) for v in vals]
        out.append(
            {
                "prefix": name,
                "field": name,
                "scale": scale,
                "values": vals,
                "phi": phi,
                "tokens": [L.INDEX[L.ptoken(name, v)] for v in vals],
            }
        )
    return out


def _tables(vocab: int, numeric: list[dict]):
    is_num = torch.zeros(vocab, dtype=torch.bool)
    name_id = torch.zeros(vocab, dtype=torch.long)
    phi = torch.zeros(vocab)
    for i, f in enumerate(numeric):
        for t, p in zip(f["tokens"], f["phi"]):
            is_num[t], name_id[t], phi[t] = True, i, p
    return is_num, name_id, phi


def _value_mlp(d_model: int, *, zero_out: bool = False) -> nn.Sequential:
    first, last = nn.Linear(1, d_model), nn.Linear(d_model, d_model)
    with torch.no_grad():
        w = torch.randn(d_model) * KINK_SCALE
        first.weight.copy_(w[:, None])
        first.bias.copy_(-w * torch.rand(d_model))
        if zero_out:
            last.weight.zero_()
            last.bias.zero_()
    return nn.Sequential(first, nn.GELU(), last)


class _NumericIn(nn.Module):
    def __init__(self, vocab: int, d_model: int, numeric: list[dict]):
        super().__init__()
        self.tok = nn.Embedding(vocab, d_model)
        self.name = nn.Embedding(max(len(numeric), 1), d_model)
        self.value = _value_mlp(d_model)
        for k, v in zip(("is_num", "name_id", "phi"), _tables(vocab, numeric)):
            self.register_buffer(k, v, persistent=False)

    def table(self) -> torch.Tensor:
        num = self.name(self.name_id) + self.value(
            self.phi[:, None].to(self.tok.weight.dtype)
        )
        return torch.where(self.is_num[:, None], num, self.tok.weight)

    def forward(self, x):
        return F.embedding(x, self.table())


class _NumericOut(nn.Module):
    def __init__(self, vocab: int, d_model: int, numeric: list[dict]):
        super().__init__()
        self.base = nn.Linear(d_model, vocab)
        self.name = nn.Embedding(max(len(numeric), 1), d_model)
        bound = 1.0 / math.sqrt(d_model)
        nn.init.uniform_(self.name.weight, -bound, bound)
        self.value = _value_mlp(d_model, zero_out=True)
        for k, v in zip(("is_num", "name_id", "phi"), _tables(vocab, numeric)):
            self.register_buffer(k, v, persistent=False)

    def forward(self, h):
        num = self.name(self.name_id) + self.value(self.phi[:, None].to(h.dtype))
        w = torch.where(self.is_num[:, None], num, self.base.weight)
        b = torch.where(self.is_num, torch.zeros_like(self.base.bias), self.base.bias)
        return F.linear(h, w, b)


class PlanVAE(nn.Module):
    def __init__(
        self,
        d: int = 32,
        *,
        lambda_ord: float = 1.0,
        d_model: int = 128,
        heads: int = 8,
        layers: int = 6,
        ffn_enc: int = 512,
        ffn_dec: int = 256,
        dropout: float = 0.1,
        mem_tokens: int = 2,
    ):
        super().__init__()
        vocab = len(L.VOCAB)
        numeric = numeric_spec()
        self.vocab = vocab
        self.d = d
        self.d_model = d_model
        self.mem_tokens = mem_tokens
        self.lambda_ord = float(lambda_ord)
        self.cfg = {
            "d_model": d_model,
            "heads": heads,
            "layers": layers,
            "ffn_enc": ffn_enc,
            "ffn_dec": ffn_dec,
            "dropout": dropout,
            "mem_tokens": mem_tokens,
            "lambda_ord": self.lambda_ord,
            "max_len": L.MAX_LEN,
            "vocab": vocab,
            "grammar": GRAMMAR_ID,
        }
        self.tok = _NumericIn(vocab, d_model, numeric)
        self.pos = nn.Embedding(L.MAX_LEN, d_model)
        enc = nn.TransformerEncoderLayer(
            d_model, heads, ffn_enc, dropout, batch_first=True
        )
        dec = nn.TransformerDecoderLayer(
            d_model, heads, ffn_dec, dropout, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(enc, layers)
        self.decoder = nn.TransformerDecoder(dec, layers)
        self.mu = nn.Linear(d_model, d)
        self.logvar = nn.Linear(d_model, d)
        self.z2mem = nn.Linear(d, mem_tokens * d_model)
        self.out = _NumericOut(vocab, d_model, numeric)
        aux = [f for f in numeric if len(f["values"]) > 1]
        self.aux_fields = tuple(f["field"] for f in aux)
        self.aux = nn.Linear(d, len(aux))
        aux_col = torch.full((vocab,), -1, dtype=torch.long)
        for j, f in enumerate(aux):
            aux_col[f["tokens"]] = j
        self.register_buffer("aux_col", aux_col, persistent=False)

    @property
    def is_num(self) -> torch.Tensor:
        return self.tok.is_num

    @property
    def phi(self) -> torch.Tensor:
        return self.tok.phi

    def _emb(self, x):
        return self.tok(x) + self.pos(torch.arange(x.shape[1], device=x.device))[None]

    def encode(self, x):
        pad = x == 0
        h = self.encoder(self._emb(x), src_key_padding_mask=pad)
        h = (h * (~pad)[..., None]).sum(1) / (~pad).sum(1, keepdim=True).clamp(min=1)
        return self.mu(h), self.logvar(h).clamp(-12, 8)

    def encode_mean(self, x):
        return self.encode(x)[0]

    def _decode_logits(self, z, inp):
        mem = self.z2mem(z).view(len(z), self.mem_tokens, self.d_model)
        seq_len = inp.shape[1]
        causal = torch.triu(
            torch.ones((seq_len, seq_len), dtype=torch.bool, device=z.device), 1
        )
        h = self.decoder(
            self._emb(inp), mem, tgt_mask=causal, tgt_key_padding_mask=inp == 0
        )
        return self.out(h)


def aux_targets(model: PlanVAE, x: torch.Tensor):
    col = model.aux_col[x]
    valid = col >= 0
    c = col.clamp(min=0)
    shape = (len(x), len(model.aux_fields))
    phi = model.phi[x].to(model.aux.weight.dtype)
    target = torch.zeros(shape, dtype=phi.dtype, device=x.device).scatter_add(
        1, c, phi * valid
    )
    mask = torch.zeros(shape, dtype=phi.dtype, device=x.device).scatter_add(
        1, c, valid.to(phi.dtype)
    )
    return target, mask


def aux_loss(model: PlanVAE, mu: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    target, mask = aux_targets(model, x)
    se = ((model.aux(mu) - target).pow(2) * mask).sum()
    return se / mask.sum().clamp(min=1.0)


def vae_loss(model: PlanVAE, x: torch.Tensor, beta: float = 0.1):
    xin = x[:, 1:]
    mu, logvar = model.encode(xin)
    z = mu + torch.randn_like(mu) * (0.5 * logvar).exp()
    logits = model._decode_logits(z, x[:, :-1])
    tgt = x[:, 1:]
    ce = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        tgt.reshape(-1),
        ignore_index=0,
        reduction="sum",
    )
    kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum()
    aux = aux_loss(model, mu, xin)
    n = len(x)
    total = (ce + beta * kl) / n + model.lambda_ord * aux
    return total, ce.item() / n, kl.item() / n, aux.item()


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    def rank(v):
        _, inv, cnt = np.unique(
            np.asarray(v, dtype=float), return_inverse=True, return_counts=True
        )
        avg = np.cumsum(cnt) - (cnt - 1) / 2.0
        return avg[inv.ravel()]

    ra, rb = rank(a), rank(b)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def collapse_stats(mu: np.ndarray) -> dict:
    m = np.abs(mu.mean(axis=0))
    s = mu.std(axis=0)
    collapsed = int(((m < COLLAPSE_MEAN) & (s < COLLAPSE_STD)).sum())
    return {
        "active_dims": int(mu.shape[1] - collapsed),
        "collapsed_dims": collapsed,
        "mu_std_min": round(float(s.min()), 4),
        "mu_std_median": round(float(np.median(s)), 4),
    }


def to_matrix(plans) -> np.ndarray:
    x = np.zeros((len(plans), L.MAX_LEN), dtype=np.int64)
    for i, p in enumerate(plans):
        ids = [L.INDEX[L.BOS]] + L.ids_of(p)
        x[i, : len(ids)] = ids
    return x


def plans_from_matrix(x) -> list:
    out = []
    for row in x:
        toks = []
        for i in row[1:]:
            toks.append(L.VOCAB[int(i)])
            if toks[-1] == L.EOS:
                break
        out.append(L.parse(toks))
    return out


@torch.no_grad()
def decode_masked(model: PlanVAE, z: torch.Tensor) -> tuple[list, list[bool]]:
    n = len(z)
    seq = torch.full((n, 1), L.INDEX[L.BOS], dtype=torch.long, device=z.device)
    ms = [L.Machine() for _ in range(n)]
    for _ in range(L.MAX_SEQ):
        live = [i for i, m in enumerate(ms) if not m.finished]
        if not live:
            break
        logits = model._decode_logits(z, seq)[:, -1]
        mask = np.full(tuple(logits.shape), -np.inf, dtype=np.float32)
        for i in live:
            mask[i, ms[i].allowed()] = 0.0
        nxt = (logits.float() + torch.from_numpy(mask).to(z.device)).argmax(-1)
        nxt_cpu = nxt.tolist()
        for i in range(n):
            if ms[i].finished:
                nxt_cpu[i] = 0
            else:
                ms[i].feed(L.VOCAB[nxt_cpu[i]])
        seq = torch.cat([seq, torch.tensor(nxt_cpu, device=z.device)[:, None]], 1)
    if not all(m.finished for m in ms):
        raise RuntimeError("masked decoding did not reach EOS within MAX_SEQ")
    raw = [tuple(m.groups) for m in ms]
    canon = [L.canonicalize(p) for p in raw]
    return canon, [a != b for a, b in zip(raw, canon)]


@torch.no_grad()
def evaluate_vae(model: PlanVAE, plans, batch: int = 512) -> dict:
    model.eval()
    dev = next(model.parameters()).device
    x_all = torch.as_tensor(to_matrix(plans))
    mus, aux, dec, swaps = [], [], [], []
    for i in range(0, len(x_all), batch):
        x = x_all[i : i + batch].to(dev)
        mu = model.encode_mean(x[:, 1:])
        mus.append(mu.float().cpu())
        aux.append(model.aux(mu).float().cpu())
        d, s = decode_masked(model, mu)
        dec += d
        swaps += s
    ok = [a == b for a, b in zip(dec, plans)]
    res = {
        "n": len(plans),
        "exact": sum(ok) / max(len(plans), 1),
        "swap_rate": sum(swaps) / max(len(plans), 1),
        "valid": sum(not L.validate(p) for p in dec) / max(len(plans), 1),
    }
    mu_np = torch.cat(mus).numpy()
    res.update(collapse_stats(mu_np))
    tgt, msk = aux_targets(model, x_all.to(dev))
    tgt_np = tgt.cpu().numpy()
    msk_np = msk.cpu().numpy()
    pred_np = torch.cat(aux).numpy()
    res["aux_spearman"] = {
        f: round(
            float(spearman(pred_np[msk_np[:, j] > 0, j], tgt_np[msk_np[:, j] > 0, j])),
            4,
        )
        for j, f in enumerate(model.aux_fields)
        if (msk_np[:, j] > 0).sum() > 10
    }
    return res


def save_checkpoint(path: str | Path, model: PlanVAE, metrics: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "d": model.d,
            "cfg": model.cfg,
            "metrics": metrics,
        },
        path,
    )


def load_checkpoint(path: str | Path, device: str = "cpu") -> tuple[PlanVAE, dict]:
    ck = torch.load(Path(path), map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    model = PlanVAE(
        d=int(ck["d"]),
        lambda_ord=float(cfg.get("lambda_ord", 1.0)),
        d_model=int(cfg.get("d_model", 128)),
        heads=int(cfg.get("heads", 8)),
        layers=int(cfg.get("layers", 6)),
        ffn_enc=int(cfg.get("ffn_enc", 512)),
        ffn_dec=int(cfg.get("ffn_dec", 256)),
        dropout=float(cfg.get("dropout", 0.1)),
        mem_tokens=int(cfg.get("mem_tokens", 2)),
    )
    model.load_state_dict(ck["state"])
    model.to(device).eval()
    return model, ck.get("metrics", {})
