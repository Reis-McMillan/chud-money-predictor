"""Package a trained order model for the Hugging Face Hub: `model.safetensors`, `config.json`, the training history and a README.

    uv run --with safetensors --with huggingface_hub python scripts/export_hf.py data/full/L_out5/last.pt data/full/hf
    uv run --with safetensors --with huggingface_hub python scripts/export_hf.py data/full/L_out5/last.pt data/full/hf --repo <user>/<name>

Without `--repo` nothing is uploaded. A new repository is created private.
"""
import argparse
import json
import shutil
import subprocess
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--readme", type=Path, help="model card to ship as README.md")
    ap.add_argument("--days", type=Path, help="JSON list of the days trained on, for the config")
    ap.add_argument("--repo")
    ap.add_argument("--public", action="store_true")
    a = ap.parse_args()

    import torch
    from safetensors.torch import load_file, save_file

    from chud_predictor import orders

    d = torch.load(a.checkpoint, map_location="cpu", weights_only=True)
    cfg, mc = d["config"], d["trunk_config"]
    sd = {k: v.contiguous() for k, v in d["model"].items()}
    a.out.mkdir(parents=True, exist_ok=True)
    save_file(sd, a.out / "model.safetensors", metadata={"format": "pt", "step": str(d["step"])})
    sized = bool(cfg.get("sized"))
    config = {
        "model_type": "chud-order-model",
        "architecture": {"encoder": cfg["arch"], "width": cfg["width"], "layers": cfg["layers"], "heads": cfg["heads"], "head_width": cfg["head_width"],
                         "order_features": orders.SIZED_FEATURES if sized else orders.ORDER_FEATURES, "parameters": sum(v.numel() for v in sd.values())},
        "inputs": {**{k: (list(v) if isinstance(v, tuple) else v) for k, v in mc.items()},
                   "tensors": {"events": "(batch, channels, context) float32", "globals": "(batch, globals) float32", "orders": "(batch, n_orders, order_features) float32"}},
        "outputs": {"fill_logits_ms": list(orders.FILL_MS), "value_marks": list(orders.mark_names(tuple(cfg["marks_s"]), cfg["hold_s"], bool(cfg.get("exit")))), "value_unit": "cents per contract",
                    "fill": "sigmoid(logit) is the share of the order filled within each horizon"},
        "labels": {"market": "Kalshi KXBTC15M", "queue": orders.QUEUE, "order_size_contracts": [1, orders.MAX_SIZE] if sized else 10, "hold_s": cfg["hold_s"],
                   "sale_delay_ms": (orders.LIVE_OUT_DELAY_US if cfg.get("exit") else orders.OUT_DELAY_US) // 1000, "round_trip_ms": list(orders.LIVE_DELAY_MS if cfg.get("exit") else orders.DELAY_MS),
                   "taker_fee": "7% * p * (1 - p) per contract on the sale"},
        "training": {**cfg, "step": d["step"], "weights": "EMA of the trained weights", "git": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()},
    }
    if a.days:
        config["training"]["days"] = json.loads(a.days.read_text())
    (a.out / "config.json").write_text(json.dumps(config, indent=1))
    hist = a.checkpoint.parent / "history.json"
    if hist.exists():
        shutil.copy(hist, a.out / "training_history.json")
    if a.readme:
        shutil.copy(a.readme, a.out / "README.md")

    # The file must give back the checkpoint, bit for bit, in a model built from the config alone.
    back = load_file(a.out / "model.safetensors")
    assert back.keys() == sd.keys() and all(torch.equal(back[k], sd[k]) for k in sd)
    m = orders.load_orders(a.checkpoint, device="cpu")
    m.load_state_dict(back)
    print(f"{a.out}: {len(sd)} tensors, {config['architecture']['parameters']:,} parameters, step {d['step']}")

    if a.repo:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(a.repo, private=not a.public, exist_ok=True)
        api.upload_folder(repo_id=a.repo, folder_path=str(a.out), commit_message="Order model weights, config and training history")
        print(f"https://huggingface.co/{a.repo}")


if __name__ == "__main__":
    main()
