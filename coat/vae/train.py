from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from coat.config import configure_cpu_threads, load_json_config
from coat.grammar import sampler as S
from coat.vae.model import PlanVAE, evaluate_vae, save_checkpoint, to_matrix, vae_loss


def train_plan_vae(
    *,
    d: int = 32,
    n_train: int = 1_000_000,
    n_val: int = 20_000,
    epochs: int = 15,
    batch_size: int = 512,
    lr: float = 5e-4,
    beta_kl: float = 0.1,
    gamma_ord: float = 1.0,
    layers: int = 6,
    d_model: int = 128,
    heads: int = 8,
    ffn_enc: int = 512,
    ffn_dec: int = 256,
    seed: int = 0,
    device: str = "cpu",
    out_dir: Path | None = None,
) -> tuple[PlanVAE, dict]:
    configure_cpu_threads()
    torch.manual_seed(seed)
    np.random.seed(seed)
    t0 = time.time()
    if n_train <= 1024:
        train_plans, val_plans = S.sample_fast_corpus(n_train, n_val, seed=seed)
    else:
        train_plans, val_plans = S.sample_corpus(n_train, seed, n_valb=n_val)
    x_train = to_matrix(train_plans)
    x_val = to_matrix(val_plans)
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_dir / "corpus.npz", train=x_train, val=x_val)

    x_t = torch.as_tensor(x_train, device=device)
    model = PlanVAE(
        d=d,
        gamma=gamma_ord,
        d_model=d_model,
        heads=heads,
        layers=layers,
        ffn_enc=ffn_enc,
        ffn_dec=ffn_dec,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(epochs, 1))
    history = []
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(x_t), device=device)
        tot_ce = 0.0
        tot_kl = 0.0
        tot_aux = 0.0
        tot_n = 0
        for i in range(0, len(x_t), batch_size):
            xb = x_t[perm[i : i + batch_size]]
            loss, ce, kl, aux = vae_loss(model, xb, beta=beta_kl)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            bs = len(xb)
            tot_ce += ce * bs
            tot_kl += kl * bs
            tot_aux += aux * bs
            tot_n += bs
        sched.step()
        history.append(
            {
                "epoch": ep + 1,
                "ce": round(tot_ce / tot_n, 4),
                "kl": round(tot_kl / tot_n, 4),
                "aux": round(tot_aux / tot_n, 4),
            }
        )

    val_metrics = evaluate_vae(model, val_plans, batch=min(batch_size, 512))
    metrics = {
        "d": d,
        "beta_kl": beta_kl,
        "gamma_ord": gamma_ord,
        "n_train": len(train_plans),
        "n_val": len(val_plans),
        "epochs": epochs,
        "seed": seed,
        "val": val_metrics,
        "history": history,
        "seconds": round(time.time() - t0, 2),
    }
    if out_dir is not None:
        ckpt_path = out_dir / f"vae_d{d}_ep{epochs}.pt"
        save_checkpoint(ckpt_path, model, metrics)
        (out_dir / f"vae_d{d}_metrics.json").write_text(
            json.dumps(metrics, indent=2), encoding="utf-8"
        )
    return model, metrics


def main() -> None:
    defaults = load_json_config("coat_default.json").get("phase1_vae", {})
    ap = argparse.ArgumentParser(
        description="Train Phase I Grammar-Constrained Transformer VAE."
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--d", type=int, default=int(defaults.get("latent_dim", 32)))
    ap.add_argument("--n-train", type=int, default=int(defaults.get("n_train", 1_000_000)))
    ap.add_argument("--n-val", type=int, default=int(defaults.get("n_val", 20_000)))
    ap.add_argument("--epochs", type=int, default=int(defaults.get("epochs", 15)))
    ap.add_argument("--batch-size", type=int, default=int(defaults.get("batch_size", 512)))
    ap.add_argument("--layers", type=int, default=int(defaults.get("layers", 6)))
    ap.add_argument("--d-model", type=int, default=int(defaults.get("d_model", 128)))
    ap.add_argument("--heads", type=int, default=int(defaults.get("heads", 8)))
    ap.add_argument("--ffn-enc", type=int, default=int(defaults.get("ffn_enc", 512)))
    ap.add_argument("--ffn-dec", type=int, default=int(defaults.get("ffn_dec", 256)))
    ap.add_argument("--beta-kl", type=float, default=float(defaults.get("beta_kl", 0.1)))
    ap.add_argument("--gamma-ord", type=float, default=float(defaults.get("gamma_ord", 1.0)))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu"
    )
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.n_train = 48
        args.n_val = 16
        args.epochs = 1
        args.batch_size = 24
        args.layers = 1
        args.d_model = 32
        args.heads = 4
        args.ffn_enc = 64
        args.ffn_dec = 64
        args.device = "cpu"

    _, metrics = train_plan_vae(
        d=args.d,
        n_train=args.n_train,
        n_val=args.n_val,
        epochs=args.epochs,
        batch_size=args.batch_size,
        beta_kl=args.beta_kl,
        gamma_ord=args.gamma_ord,
        layers=args.layers,
        d_model=args.d_model,
        heads=args.heads,
        ffn_enc=args.ffn_enc,
        ffn_dec=args.ffn_dec,
        seed=args.seed,
        device=args.device,
        out_dir=args.out,
    )
    print(
        json.dumps(
            {
                "d": metrics["d"],
                "valid": metrics["val"]["valid"],
                "exact": metrics["val"]["exact"],
                "seconds": metrics["seconds"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
