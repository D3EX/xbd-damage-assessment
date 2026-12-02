import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import CLASSES
from src.swin_cross_attention import (
    SiameseSwinCrossAttention,
    swin_loss_fn,
    swin_probs_from,
)


def _make_fake_cache(root: Path, split: str, n: int = 24, n_images: int = 6) -> None:
    d = root / split
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    pre = rng.integers(20, 230, size=(n, 128, 128, 3), dtype=np.uint8)
    post = rng.integers(20, 230, size=(n, 128, 128, 3), dtype=np.uint8)
    y = np.arange(n) % 4
    np.savez_compressed(d / "shard_0000.npz", pre=pre, post=post, y=y)
    rows = []
    for i in range(n):
        rows.append(
            dict(
                shard=0,
                idx=i,
                event="hurricane-matthew",
                image=f"hurricane-matthew_{i % n_images:08d}",
                uid=f"uid_{split}_{i}",
                split=split,
                subtype=CLASSES[y[i]],
                y=int(y[i]),
                side=20.0,
                black_pre=0.0,
                black_post=0.0,
            )
        )
    pd.DataFrame(rows).to_csv(d / "meta.csv", index=False)


def test_swin_cross_attention_forward_and_shapes():
    model = SiameseSwinCrossAttention(
        arch="swin_tiny_patch4_window7_224",
        img_size=224,
        pretrained=False,
        attn_dim=128,
        num_heads=4,
        drop=0.1,
        use_ordinal=True,
        bidirectional=True,
    )
    pre = torch.randn(2, 3, 224, 224)
    post = torch.randn(2, 3, 224, 224)

    cls_logits, ord_logits, aux = model(pre, post, return_attn=True)
    assert cls_logits.shape == (2, 4)
    assert ord_logits is not None and ord_logits.shape == (2, 3)
    assert aux["grid_hw"] == (7, 7)
    assert aux["attn_post_to_pre"].shape == (2, 49, 49)
    assert aux["attn_pre_to_post"].shape == (2, 49, 49)


def test_swin_cross_attention_without_ordinal():
    model = SiameseSwinCrossAttention(
        arch="swin_tiny_patch4_window7_224",
        img_size=224,
        pretrained=False,
        attn_dim=128,
        num_heads=4,
        use_ordinal=False,
        bidirectional=False,
    )
    pre = torch.randn(2, 3, 224, 224)
    post = torch.randn(2, 3, 224, 224)
    cls_logits, ord_logits = model(pre, post)
    assert cls_logits.shape == (2, 4)
    assert ord_logits is None

    probs = swin_probs_from(cls_logits, ord_logits)
    assert probs.shape == (2, 4)
    assert torch.allclose(probs.sum(dim=1), torch.ones(2), atol=1e-5)

    loss = swin_loss_fn(cls_logits, ord_logits, torch.tensor([0, 3]))
    assert torch.isfinite(loss)


def test_swin_probs_and_loss_with_ordinal():
    cls_logits = torch.tensor([[2.0, 0.5, -1.0, -2.0], [-1.0, 0.0, 1.5, 2.0]])
    ord_logits = torch.tensor([[-2.0, -3.0, -4.0], [3.0, 2.0, 0.5]])
    probs = swin_probs_from(cls_logits, ord_logits)
    assert probs.shape == (2, 4)
    assert torch.allclose(probs.sum(dim=1), torch.ones(2), atol=1e-5)
    assert (probs >= 0).all()

    y = torch.tensor([0, 3])
    cw = torch.tensor([1.0, 2.0, 2.0, 2.0])
    loss = swin_loss_fn(cls_logits, ord_logits, y, smoothing=0.1, lam_ord=0.5, class_weights=cw)
    assert torch.isfinite(loss) and loss.item() > 0.0


def test_end_to_end_smoke_train_resume_and_evaluate(tmp_path):
    cache_dir = tmp_path / "cache"
    out_dir = tmp_path / "swin_out"
    _make_fake_cache(cache_dir, "train_bal", n=16, n_images=4)
    _make_fake_cache(cache_dir, "test", n=12, n_images=4)

    repo_root = Path(__file__).resolve().parents[1]
    base_cmd = [
        sys.executable,
        str(repo_root / "scripts" / "train_swin.py"),
        "--mode", "cache",
        "--cache", str(cache_dir),
        "--out", str(out_dir),
        "--arch", "swin_tiny_patch4_window7_224",
        "--size", "224",
        "--attn-dim", "64",
        "--num-heads", "4",
        "--bs", "8",
        "--folds", "2",
        "--run-folds", "0",
        "--tta", "1",
        "--seed", "0",
        "--no-pretrained",
        "--class-weights",
    ]

    # Epoch 1
    res1 = subprocess.run(base_cmd + ["--epochs", "1"], capture_output=True, text=True, check=True)
    assert "epoch 1/1" in res1.stdout

    # Resume to epoch 2
    res2 = subprocess.run(base_cmd + ["--epochs", "2", "--resume"], capture_output=True, text=True, check=True)
    assert "[RESUME]" in res2.stdout
    assert "epoch 2/2" in res2.stdout

    # Verify all required artifacts were produced
    for rel in [
        "swin_metrics.json",
        "swin_per_class.csv",
        "swin_confusion_matrix.csv",
        "swin_comparison.csv",
        "loss_curve.png",
        "macro_f1_curve.png",
        "confusion_matrix.png",
        "prediction_examples.png",
    ]:
        assert (out_dir / rel).exists(), f"Missing expected output: {rel}"

    metrics = json.loads((out_dir / "swin_metrics.json").read_text())
    assert "accuracy" in metrics["test_final"]
    assert "macro_f1" in metrics["test_final"]
    assert len(metrics["test_final"]["per_class"]) == 4
    assert len(metrics["test_final"]["confusion_matrix"]) == 4
