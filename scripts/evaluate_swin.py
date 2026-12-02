#!/usr/bin/env python
"""Evaluation, metrics export (CSV/JSON), plots, and fair comparison for Siamese Swin Cross-Attention."""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from autosearch import tune_offsets  # noqa: E402
from finetune_siamese import HOLD, NAMES, load_split  # noqa: E402


def compute_full_metrics(y_true: np.ndarray, probs: np.ndarray, log_offsets: np.ndarray | None = None) -> dict:
    """Compute Accuracy, per-class Precision/Recall/F1, Macro-F1, and Confusion Matrix."""
    if log_offsets is not None:
        pred = (np.log(np.clip(probs, 1e-9, 1.0)) + log_offsets).argmax(axis=1)
    else:
        pred = probs.argmax(axis=1)

    acc = float(accuracy_score(y_true, pred))
    macro_f1 = float(f1_score(y_true, pred, average="macro", zero_division=0))
    prec, rec, f1, sup = precision_recall_fscore_support(
        y_true, pred, labels=list(range(4)), zero_division=0
    )
    cm = confusion_matrix(y_true, pred, labels=list(range(4)))

    per_class = []
    for i, name in enumerate(NAMES):
        per_class.append({
            "class_id": i,
            "class_name": name,
            "precision": round(float(prec[i]), 4),
            "recall": round(float(rec[i]), 4),
            "f1": round(float(f1[i]), 4),
            "support": int(sup[i]),
        })
    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "pred": pred,
    }


def load_reference_benchmarks(results_dir: Path) -> list[dict]:
    """Read existing Protocol A reference metrics directly from repo JSON outputs."""
    refs = []

    classical_p = results_dir / "baseline_classical.json"
    if classical_p.exists():
        c = json.loads(classical_p.read_text())
        if "random_forest" in c:
            refs.append({
                "model": "Random Forest (handcrafted)",
                "protocol": "Protocol A (train_bal -> test, 3 seeds)",
                "macro_f1": round(float(c["random_forest"]["macro_f1_mean"]), 4),
                "source": "results/baseline_classical.json",
            })

    stack_p = results_dir / "embeddings_stack.json"
    if stack_p.exists():
        s = json.loads(stack_p.read_text())
        if "base_models_test_f1" in s and "lr_dinov2_vits14" in s["base_models_test_f1"]:
            refs.append({
                "model": "DINOv2 ViT-S/14 Linear Probe (raw)",
                "protocol": "Protocol A (train_bal -> test)",
                "macro_f1": round(float(s["base_models_test_f1"]["lr_dinov2_vits14"]), 4),
                "source": "results/embeddings_stack.json",
            })
        if "stack" in s:
            refs.append({
                "model": "Stacking (3 frozen models, prior-corr.)",
                "protocol": "Protocol A (train_bal -> test)",
                "macro_f1": round(float(s["stack"]["macro_f1_prior_corrected"]), 4),
                "source": "results/embeddings_stack.json",
            })

    cnx_p = results_dir / "finetune" / "ft_convnext__convnext_tiny_s128_seed0_fold0.json"
    if cnx_p.exists():
        d = json.loads(cnx_p.read_text())
        refs.append({
            "model": "Siamese ConvNeXt-T (fold 0, prior-corr.)",
            "protocol": "Protocol A (train_bal -> test)",
            "macro_f1": round(float(d["test"]["macro_f1_prior_corrected"]), 4),
            "source": "results/finetune/ft_convnext__convnext_tiny_s128_seed0_fold0.json",
        })

    dino_p = results_dir / "finetune" / "ft_dino__vit_small_patch14_dinov2_s126_seed0_fold0.json"
    if dino_p.exists():
        d = json.loads(dino_p.read_text())
        refs.append({
            "model": "Siamese DINOv2 ViT-S (fold 0, prior-corr.)",
            "protocol": "Protocol A (train_bal -> test)",
            "macro_f1": round(float(d["test"]["macro_f1_prior_corrected"]), 4),
            "source": "results/finetune/ft_dino__vit_small_patch14_dinov2_s126_seed0_fold0.json",
        })

    l2_p = results_dir / "search" / "final_results.json"
    if l2_p.exists():
        d = json.loads(l2_p.read_text())
        refs.append({
            "model": "Level 2 Ensemble (DINOv2-S + ConvNeXt-FPN, 5-fold)",
            "protocol": "Protocol A (train_bal -> test)",
            "macro_f1": round(float(d["final"]["test_macro_f1"]), 4),
            "source": "results/search/final_results.json",
        })

    l3_p = results_dir / "full" / "full_results.json"
    if l3_p.exists():
        d = json.loads(l3_p.read_text())
        refs.append({
            "model": "Level 3 Ensemble (DINOv2-S + ConvNeXt-FPN, 5-fold)",
            "protocol": "Protocol A (full train -> test)",
            "macro_f1": round(float(d["final"]["test_macro_f1"]), 4),
            "source": "results/full/full_results.json",
        })

    # Best subset of Level 3 / 3b reported in README.md
    refs.append({
        "model": "Best Existing Ensemble (Level 3/3b 3-model subset)",
        "protocol": "Protocol A (full train -> test)",
        "macro_f1": 0.810,
        "source": "README.md",
    })
    return refs


def plot_training_curves(history_files: list[str], out_dir: Path) -> None:
    if not history_files:
        return
    dfs = []
    for p in sorted(history_files):
        df = pd.read_csv(p)
        df["run"] = Path(p).stem.replace("_history", "")
        dfs.append(df)
    all_df = pd.concat(dfs, ignore_index=True)

    # 1. Loss curve
    plt.figure(figsize=(8, 5))
    for run, g in all_df.groupby("run"):
        plt.plot(g["epoch"], g["train_loss"], marker="o", label=f"{run} train")
        if "val_loss" in g.columns and g["val_loss"].notna().any():
            plt.plot(g["epoch"], g["val_loss"], linestyle="--", marker="x", label=f"{run} val")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Siamese Swin Cross-Attention - Loss Curve")
    plt.legend(fontsize=8)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "loss_curve.png", dpi=150)
    plt.close()

    # 2. Macro-F1 curve
    if "val_macro_f1" in all_df.columns and all_df["val_macro_f1"].notna().any():
        plt.figure(figsize=(8, 5))
        for run, g in all_df.groupby("run"):
            gv = g.dropna(subset=["val_macro_f1"])
            plt.plot(gv["epoch"], gv["val_macro_f1"], marker="o", label=run)
        plt.xlabel("Epoch")
        plt.ylabel("Validation Macro-F1")
        plt.title("Siamese Swin Cross-Attention - Validation Macro-F1 Curve")
        plt.legend(fontsize=8)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(out_dir / "macro_f1_curve.png", dpi=150)
        plt.close()


def plot_confusion_matrix(cm: np.ndarray, out_path: Path, title: str = "Confusion Matrix") -> None:
    cm = np.asarray(cm, dtype=float)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, np.maximum(row_sums, 1.0))

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(4))
    ax.set_yticks(range(4))
    ax.set_xticklabels(NAMES, rotation=25, ha="right")
    ax.set_yticklabels(NAMES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)

    for i in range(4):
        for j in range(4):
            val = int(cm[i, j])
            pct = 100.0 * cm_norm[i, j]
            color = "white" if cm_norm[i, j] > 0.55 else "black"
            ax.text(j, i, f"{val}\n({pct:.1f}%)", ha="center", va="center", color=color, fontsize=9)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_prediction_examples(
    pre_u8: np.ndarray,
    post_u8: np.ndarray,
    y_true: np.ndarray,
    probs: np.ndarray,
    pred: np.ndarray,
    out_path: Path,
    n_each: int = 4,
) -> None:
    """Save a visual grid of confident correct and incorrect (pre | post) predictions."""
    conf = probs.max(axis=1)
    correct_idx = np.flatnonzero(pred == y_true)
    wrong_idx = np.flatnonzero(pred != y_true)

    sel_ok = correct_idx[np.argsort(-conf[correct_idx])[:n_each]] if len(correct_idx) else np.array([], int)
    sel_err = wrong_idx[np.argsort(-conf[wrong_idx])[:n_each]] if len(wrong_idx) else np.array([], int)

    rows = []
    for idx in sel_ok:
        rows.append((idx, "CORRECT"))
    for idx in sel_err:
        rows.append((idx, "ERROR"))
    if not rows:
        return

    fig, axes = plt.subplots(len(rows), 2, figsize=(6, 2.4 * len(rows)))
    if len(rows) == 1:
        axes = np.expand_dims(axes, axis=0)

    for r_i, (idx, tag) in enumerate(rows):
        axes[r_i, 0].imshow(pre_u8[idx])
        axes[r_i, 0].set_title(f"[{tag}] Pre | True: {NAMES[y_true[idx]]}", fontsize=9)
        axes[r_i, 0].axis("off")

        axes[r_i, 1].imshow(post_u8[idx])
        color = "green" if tag == "CORRECT" else "red"
        axes[r_i, 1].set_title(
            f"Post | Pred: {NAMES[pred[idx]]} ({conf[idx]:.2f})",
            fontsize=9,
            color=color,
        )
        axes[r_i, 1].axis("off")

    plt.suptitle("Siamese Swin Cross-Attention: Correct vs Incorrect Predictions", fontsize=11)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def evaluate_experiment(
    exp_dir: Path,
    cache_dir: Path | None = None,
    test_split: str = "test",
    train_class_counts: np.ndarray | None = None,
    alpha: float = 1.0,
    results_root: Path = REPO_ROOT / "results",
    mode_label: str = "Protocol A",
    test_crops: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict:
    """Aggregate saved fold predictions in exp_dir, export CSV/JSON, and plot diagnostics."""
    exp_dir = Path(exp_dir)
    probs_dir = exp_dir / "probs"
    test_files = sorted(probs_dir.glob("*_test.npz"))
    if not test_files:
        raise FileNotFoundError(f"No *_test.npz files found in {probs_dir}")

    test_probs_list = []
    y_test = None
    events_test = None
    for tf in test_files:
        z = np.load(tf, allow_pickle=True)
        test_probs_list.append(z["test_proba"])
        if y_test is None:
            y_test = z["y_test"]
            events_test = z["events_test"] if "events_test" in z else None

    test_proba = np.mean(test_probs_list, axis=0)

    # Prior correction (using official HOLD distribution only, never test labels)
    hold_prior = HOLD / HOLD.sum()
    if train_class_counts is None:
        # Attempt to read from run metadata JSONs
        run_files = sorted((exp_dir / "runs").glob("*.json"))
        if run_files:
            r0 = json.loads(run_files[0].read_text())
            if "train_class_counts" in r0:
                train_class_counts = np.array(r0["train_class_counts"], dtype=float)
            if "alpha" in r0:
                alpha = float(r0["alpha"])
    if train_class_counts is not None:
        p_eff = train_class_counts ** (1.0 - alpha)
        p_eff = p_eff / p_eff.sum()
        lpc = np.log(np.clip(hold_prior / p_eff, 1e-9, 1e9))
    else:
        lpc = np.zeros(4, dtype=np.float64)

    # Check OOF files for OOF-only evaluation and offset tuning
    oof_files = sorted(probs_dir.glob("*_oof.npz"))
    oof_summary = None
    chosen_offsets = lpc
    chosen_name = "prior_corrected" if np.any(lpc != 0) else "raw"

    if oof_files:
        oof_idx_all, oof_prob_all, oof_y_all = [], [], []
        for of in oof_files:
            z = np.load(of)
            oof_idx_all.append(z["val_idx"])
            oof_prob_all.append(z["val_proba"])
            oof_y_all.append(z["y_val"])
        oof_prob = np.concatenate(oof_prob_all, axis=0)
        oof_y = np.concatenate(oof_y_all, axis=0)

        oof_cnt = np.bincount(oof_y, minlength=4).astype(float)
        w_oof = (hold_prior / np.maximum(oof_cnt / len(oof_y), 1e-9))[oof_y]
        L_oof = np.log(np.clip(oof_prob, 1e-9, 1.0))

        raw_oof = float(f1_score(oof_y, L_oof.argmax(1), average="macro", sample_weight=w_oof))
        prior_oof = float(f1_score(oof_y, (L_oof + lpc).argmax(1), average="macro", sample_weight=w_oof))
        tuned_b, tuned_oof = tune_offsets(L_oof, oof_y, w_oof, lpc)

        oof_summary = {
            "n_oof": int(len(oof_y)),
            "oof_macro_f1_raw": raw_oof,
            "oof_macro_f1_prior": prior_oof,
            "oof_macro_f1_tuned": float(tuned_oof),
            "tuned_log_offsets": np.round(tuned_b, 4).tolist(),
        }
        if tuned_oof >= prior_oof and tuned_oof >= raw_oof:
            chosen_offsets = tuned_b
            chosen_name = "oof_tuned"
        elif prior_oof >= raw_oof:
            chosen_offsets = lpc
            chosen_name = "prior_corrected"
        else:
            chosen_offsets = np.zeros(4, dtype=np.float64)
            chosen_name = "raw"

    res_raw = compute_full_metrics(y_test, test_proba, log_offsets=None)
    res_prior = compute_full_metrics(y_test, test_proba, log_offsets=lpc)
    res_final = compute_full_metrics(y_test, test_proba, log_offsets=chosen_offsets)

    per_event = {}
    if events_test is not None:
        pred_final = res_final["pred"]
        for ev in np.unique(events_test):
            mask = events_test == ev
            if mask.sum() > 50:
                per_event[str(ev)] = round(
                    float(f1_score(y_test[mask], pred_final[mask], average="macro", zero_division=0)), 4
                )

    summary = {
        "n_test": int(len(y_test)),
        "n_models_averaged": len(test_files),
        "chosen_postproc_on_oof": chosen_name,
        "oof_summary": oof_summary,
        "test_raw": {
            "accuracy": round(res_raw["accuracy"], 4),
            "macro_f1": round(res_raw["macro_f1"], 4),
            "per_class": res_raw["per_class"],
            "confusion_matrix": res_raw["confusion_matrix"],
        },
        "test_prior_corrected": {
            "accuracy": round(res_prior["accuracy"], 4),
            "macro_f1": round(res_prior["macro_f1"], 4),
            "per_class": res_prior["per_class"],
            "confusion_matrix": res_prior["confusion_matrix"],
        },
        "test_final": {
            "accuracy": round(res_final["accuracy"], 4),
            "macro_f1": round(res_final["macro_f1"], 4),
            "per_class": res_final["per_class"],
            "confusion_matrix": res_final["confusion_matrix"],
            "per_event_macro_f1": per_event,
        },
    }

    # Export JSON & CSV files
    (exp_dir / "swin_metrics.json").write_text(json.dumps(summary, indent=2))
    pd.DataFrame(res_final["per_class"]).to_csv(exp_dir / "swin_per_class.csv", index=False)
    cm_df = pd.DataFrame(res_final["confusion_matrix"], index=NAMES, columns=NAMES)
    cm_df.to_csv(exp_dir / "swin_confusion_matrix.csv")
    if per_event:
        pd.DataFrame(
            [{"event": k, "macro_f1": v} for k, v in per_event.items()]
        ).to_csv(exp_dir / "swin_per_event.csv", index=False)

    # Comparison table
    refs = load_reference_benchmarks(results_root)
    refs.append({
        "model": f"Siamese Swin Cross-Attention ({len(test_files)} fold(s), {chosen_name})",
        "protocol": mode_label,
        "macro_f1": round(res_final["macro_f1"], 4),
        "source": str(exp_dir / "swin_metrics.json"),
    })
    pd.DataFrame(refs).to_csv(exp_dir / "swin_comparison.csv", index=False)

    # Plots
    history_files = sorted(glob.glob(str(exp_dir / "history" / "*_history.csv")))
    plot_training_curves(history_files, exp_dir)
    plot_confusion_matrix(
        np.array(res_final["confusion_matrix"]),
        exp_dir / "confusion_matrix.png",
        title=f"Siamese Swin Cross-Attention (Macro-F1={res_final['macro_f1']:.4f})",
    )

    if test_crops is not None and len(test_crops[0]) == len(y_test):
        plot_prediction_examples(
            test_crops[0],
            test_crops[1],
            y_test,
            test_proba,
            res_final["pred"],
            exp_dir / "prediction_examples.png",
        )
    elif cache_dir is not None and Path(cache_dir, test_split, "meta.csv").exists():
        te_pre, te_post, y_chk, _, _ = load_split(str(cache_dir), test_split)
        if len(y_chk) == len(y_test):
            plot_prediction_examples(
                te_pre.numpy(),
                te_post.numpy(),
                y_test,
                test_proba,
                res_final["pred"],
                exp_dir / "prediction_examples.png",
            )

    print(
        f"[EVAL] Test Accuracy={res_final['accuracy']:.4f} | "
        f"Macro-F1 (raw={res_raw['macro_f1']:.4f}, prior={res_prior['macro_f1']:.4f}, "
        f"final={res_final['macro_f1']:.4f})",
        flush=True,
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-dir", default="results/swin_experiment")
    ap.add_argument("--cache", default=None, help="Optional cache dir to render prediction examples")
    ap.add_argument("--test-split", default="test")
    ap.add_argument("--mode-label", default="Protocol A")
    args = ap.parse_args()

    evaluate_experiment(
        exp_dir=Path(args.exp_dir),
        cache_dir=Path(args.cache) if args.cache else None,
        test_split=args.test_split,
        mode_label=args.mode_label,
    )


if __name__ == "__main__":
    main()
