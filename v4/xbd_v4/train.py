"""Entraînement du modèle v3 (protocole A ou B), avec évaluation, sauvegarde et prédictions finales.

Protocole A : train = bloc 'tr' ; validation = bloc 'val' (images tenues à l'écart) ; test = split officiel test.
Protocole B : on retire un ouragan (--heldout). Entraînement = 'tr' + 'test' des AUTRES événements
              (--b-variant hurricanes : seulement les 2 autres ouragans ; all : tous les autres événements) ;
              test = les crops 'test' de l'ouragan retiré. (Même protocole que le reste du groupe.)

    python -m xbd_v4.train --cache /kaggle/temp/cache --out /kaggle/working/runs/v4_vitb --name v4_vitb
"""
import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch

from .augment import make_views
from .aux import AUX_NAMES, build_aux, ensure_cols, aux_matrix, fit_standardizer
from .config import HURRICANES
from .data import CropDataset, effective_prior, load_meta, sampling_weights, train_loader
from .engine import EMA, apply_prior, build_model, metrics, predict, save_preds
from .losses import damage_loss


ARCH_DEFAULTS = {  # valeurs par défaut selon l'architecture (modifiables en ligne de commande)
    "vit": dict(backbone="vit_small_patch14_dinov2.lvd142m", ctx_size=154, tight_size=112, lr_bb=6e-5, lr_head=6e-4),
    # NOUVEAUTÉ v4 : DINOv2 ViT-Base (86 M de paramètres au lieu de 22 M). Résolution native (126 px) pour garder un coût raisonnable.
    "vitb": dict(backbone="vit_base_patch14_dinov2.lvd142m", ctx_size=126, tight_size=112, lr_bb=4e-5, lr_head=5e-4,
                 grad_ckpt=1, bs=32),
    "unet": dict(backbone="resnet34.a1_in1k", ctx_size=160, tight_size=96, lr_bb=2e-4, lr_head=1e-3),
}


def get_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="run")
    ap.add_argument("--protocol", choices=["A", "B"], default="A")
    ap.add_argument("--heldout", default="hurricane-matthew")
    ap.add_argument("--b-variant", choices=["hurricanes", "all"], default="hurricanes")
    # modèle
    ap.add_argument("--arch", choices=["vit", "vitb", "unet"], default="vitb", help="vit = DINOv2 + cross-attention ; unet = ResNet siamois + décodeur U-Net")
    ap.add_argument("--backbone", default=None)
    ap.add_argument("--pretrained", type=int, default=1)
    ap.add_argument("--scales", type=int, default=2)
    ap.add_argument("--use-mask", type=int, default=1)
    ap.add_argument("--fusion", choices=["late", "xattn"], default="xattn")
    ap.add_argument("--fusion-layers", type=int, default=1)
    ap.add_argument("--drop-path", type=float, default=0.1)
    ap.add_argument("--ctx-size", type=int, default=None)
    ap.add_argument("--tight-size", type=int, default=None)
    # optimisation
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--bs", type=int, default=None)
    ap.add_argument("--grad-ckpt", type=int, default=None, help="1 = économise la mémoire GPU (un peu plus lent)")
    ap.add_argument("--lr-bb", type=float, default=None)
    ap.add_argument("--lr-head", type=float, default=None)
    ap.add_argument("--llrd", type=float, default=0.8)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup", type=float, default=0.05)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--smooth", type=float, default=0.1)
    ap.add_argument("--ord-weight", type=float, default=0.5)
    # NOUVEAUTÉS v3
    ap.add_argument("--aux", type=int, default=1, help="1 = donner au modèle la géométrie de prise de vue (angles, soleil)")
    ap.add_argument("--index", default="", help="index.csv v3 (pour récupérer les angles si le cache n'en contient pas)")
    ap.add_argument("--soft-ordinal", type=int, default=1, help="1 = étiquettes douces ordonnées (voir losses.py)")
    ap.add_argument("--hard-frac", type=float, default=0.35, help="part finale de l'entraînement avec sur-échantillonnage des exemples difficiles (0 = désactivé)")
    ap.add_argument("--hard-alpha", type=float, default=2.0, help="force du sur-échantillonnage : poids x (1 + alpha*difficulté)")
    ap.add_argument("--sampler", default="class_sqrt", choices=["class_sqrt", "class_balanced", "cell_sqrt", "natural"])
    ap.add_argument("--photo", default="mild", choices=["none", "mild", "strong"])
    # exécution
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--tta", type=int, default=8)
    ap.add_argument("--hours", type=float, default=0.0,
                    help="budget de temps en heures (0 = aucun). v4 : le NOMBRE DE PAS est calculé pour que tout (y compris le "
                         "déclin du learning rate et les prédictions finales) tienne dans ce budget")
    ap.add_argument("--predict-parts", nargs="+", default=["val", "test"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", default="")
    a = ap.parse_args(argv)
    d = ARCH_DEFAULTS[a.arch]
    for k, v in d.items():
        if getattr(a, k, None) is None:
            setattr(a, k, v)
    if a.bs is None:
        a.bs = 64
    if a.grad_ckpt is None:
        a.grad_ckpt = 0
    return a


def bench_step_seconds(model, ds, w, a, dev, aux, use_amp, n=10, skip=3):
    """Mesure la durée réelle d'un pas d'entraînement (12 pas d'essai, sans mise à jour des poids)."""
    from torch.utils.data import DataLoader, WeightedRandomSampler
    loader = DataLoader(ds, batch_size=a.bs, sampler=WeightedRandomSampler(torch.as_tensor(w), (n + skip) * a.bs, replacement=True),
                        num_workers=a.workers, drop_last=True)
    model.train()
    ts = []
    for k, (xb, yb, ib) in enumerate(loader):
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t = time.time()
        xb, yb = xb.to(dev), yb.to(dev)
        views = make_views(xb, a.ctx_size, a.tight_size, a.scales, train=True, photo=a.photo)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            lo, oo = model(views, aux=aux[ib.to(dev)] if aux is not None else None)
        damage_loss(lo, oo, yb, a.smooth, a.ord_weight, soft=bool(a.soft_ordinal)).backward()
        model.zero_grad(set_to_none=True)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        if k >= skip:
            ts.append(time.time() - t)
    return float(np.median(ts))


def lr_factor(step, total, warm):
    w = max(1, int(total * warm))
    if step < w:
        return (step + 1) / w
    return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * (step - w) / max(1, total - w)))


def make_tables(a):
    """Retourne (table train, table val, dict {nom: table à prédire})."""
    if a.protocol == "A":
        tr, val = load_meta(a.cache, ["tr"]), load_meta(a.cache, ["val"])
        others = {p: load_meta(a.cache, [p]) for p in a.predict_parts if p not in ("val", "tr")}
        return tr, val, others
    pool = load_meta(a.cache, ["tr", "test"])
    val = load_meta(a.cache, ["val"])
    keep = lambda m: m[(m.event != a.heldout) & (m.event.isin(HURRICANES) if a.b_variant == "hurricanes" else True)]
    test = load_meta(a.cache, ["test"])
    return keep(pool).reset_index(drop=True), keep(val).reset_index(drop=True), \
        {"test": test[test.event == a.heldout].reset_index(drop=True)}


def main(argv=None):
    a = get_args(argv)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = dev.type == "cuda"
    torch.backends.cudnn.benchmark = True
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    tr, val, others = make_tables(a)
    a.aux_dim = len(AUX_NAMES) if a.aux else 0
    aux_std, aux_tr, aux_val, aux_oth = None, None, None, {}
    if a.aux:
        tr, val = ensure_cols(tr, a.index), ensure_cols(val, a.index)
        others = {k: ensure_cols(m, a.index) for k, m in others.items()}
        aux_std = fit_standardizer(aux_matrix(tr))          # statistiques calculées sur le TRAIN uniquement
        to_t = lambda m: torch.from_numpy(build_aux(m, aux_std)).to(dev)
        aux_tr, aux_val = to_t(tr), to_t(val)
        aux_oth = {k: to_t(m) for k, m in others.items()}
        print(f"aux : {a.aux_dim} variables, dont {100 * aux_tr[:, -1].gt(0).float().mean():.1f} % de bâtiments à métadonnées manquantes")
    w = sampling_weights(tr, a.sampler)
    train_prior = effective_prior(tr, w)
    val_prior = np.bincount(val.label_id, minlength=4) / len(val)
    ratio = val_prior / np.clip(train_prior, 1e-9, None)
    print(f"train={len(tr)}  val={len(val)}  prior d'entraînement={train_prior.round(3)}  prior val={val_prior.round(3)}")
    with open(out / "config.json", "w") as f:
        json.dump({"args": vars(a), "train_prior": train_prior.tolist(), "val_prior": val_prior.tolist(),
                   "ratio": ratio.tolist(), "n_train": len(tr), "n_val": len(val), "aux_std": aux_std}, f, indent=1)

    ds_tr, ds_val = CropDataset(a.cache, tr), CropDataset(a.cache, val)
    model = build_model(a, bool(a.pretrained)).to(dev)
    print("paramètres : %.1f M" % (sum(p.numel() for p in model.parameters()) / 1e6))
    opt = torch.optim.AdamW(model.param_groups(a.lr_bb, a.lr_head, a.llrd, a.wd), betas=(0.9, 0.999))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    ema = EMA(model, a.ema)
    step, best, log_rows, ck_w = 0, -1.0, [], None
    if a.resume and Path(a.resume).exists():
        ck = torch.load(a.resume, map_location=dev)
        model.load_state_dict(ck["model"]); ema.module.load_state_dict(ck["ema"]); ema.n = ck["ema_n"]
        opt.load_state_dict(ck["opt"]); scaler.load_state_dict(ck["scaler"])
        step, best, log_rows = ck["step"], ck["best"], ck["log"]
        print(f"reprise au pas {step}")
        ck_w = ck.get("w")

    def evaluate():
        P = predict(ema.module, ds_val, a, dev, tta=1, aux=aux_val)
        raw = metrics(val.label_id.to_numpy(), P)
        adj = metrics(val.label_id.to_numpy(), apply_prior(P, ratio))
        return raw, adj

    @torch.no_grad()
    def hardness():
        """Difficulté de chaque crop d'entraînement = 1 - proba que le modèle (EMA) donne à la BONNE classe.
        Plafonnée à 0.9 : un crop que le modèle rejette totalement est souvent mal étiqueté, inutile d'insister."""
        P = predict(ema.module, ds_tr, a, dev, tta=1, desc="difficulté des exemples", aux=aux_tr)
        return np.clip(1.0 - P[np.arange(len(tr)), tr.label_id.to_numpy()], 0.0, 0.9)

    if a.hours > 0 and not a.resume:
        sec = bench_step_seconds(model, ds_tr, w, a, dev, aux_tr, use_amp)
        n_eval = max(1, a.steps // a.eval_every)
        pred_cost = (len(val) * (1 + a.tta) + sum(len(m) for m in others.values()) * a.tta) * sec / a.bs / 2.0
        hard_cost = len(tr) * sec / a.bs / 2.0 if a.hard_frac > 0 else 0.0
        budget = a.hours * 3600 * 0.93 - pred_cost - hard_cost - n_eval * len(val) * sec / a.bs / 2.0
        auto = int(max(200, budget / sec))
        print(f"vitesse mesurée : {sec:.2f} s/pas -> {auto} pas possibles dans {a.hours} h (demandé : {a.steps})")
        a.steps = min(a.steps, auto)
        a.eval_every = min(a.eval_every, max(100, a.steps // 6))
        with open(out / "config.json") as fh:
            c0 = json.load(fh)
        c0["args"] = vars(a)
        with open(out / "config.json", "w") as fh:
            json.dump(c0, fh, indent=1)
    hard_step = int(a.steps * (1 - a.hard_frac)) if a.hard_frac > 0 else a.steps
    segments = [(0, hard_step)] + ([(hard_step, a.steps)] if hard_step < a.steps else [])
    t0, run_loss, n_loss, stop = time.time(), 0.0, 0, False
    for seg_i, (seg_start, seg_end) in enumerate(segments):
        if step >= seg_end:
            continue
        if seg_i == 1:
            # ---- phase 2 : on insiste sur les exemples que le modèle confond encore ----
            if step > seg_start and ck_w is not None:
                w = ck_w
            else:
                h = hardness()
                w = sampling_weights(tr, a.sampler) * (1 + a.hard_alpha * h)
                w = w / w.sum()
                print(f"phase 2 : difficulté moyenne {h.mean():.3f} ; part des crops difficiles (>0.5) {100 * (h > 0.5).mean():.1f} %")
            train_prior = effective_prior(tr, w)
            ratio = val_prior / np.clip(train_prior, 1e-9, None)      # le prior vu par le modèle a changé : on recalcule
            print(f"nouveau prior d'entraînement {train_prior.round(3)}")
            best = -1.0                                               # best.pt doit correspondre au ratio final
        import gc
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        loader = train_loader(ds_tr, w, a.bs, max(0, seg_end - step), a.workers, seed=a.seed + step)
        for xb, yb, ib in loader:
            f = lr_factor(step, a.steps, a.warmup)
            for g in opt.param_groups:
                g["lr"] = g["base_lr"] * f
            xb, yb = xb.to(dev, non_blocking=True), yb.to(dev, non_blocking=True)
            m = aux_tr[ib.to(dev)] if aux_tr is not None else None
            views = make_views(xb, a.ctx_size, a.tight_size, a.scales, train=True, photo=a.photo)
            model.train()
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                lo, oo = model(views, aux=m)
            loss = damage_loss(lo, oo, yb, a.smooth, a.ord_weight, soft=bool(a.soft_ordinal))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()
            ema.update(model)
            step += 1
            run_loss += loss.item(); n_loss += 1
            if step % 50 == 0:
                print(f"pas {step}/{a.steps}  perte {run_loss / n_loss:.4f}  lr {opt.param_groups[-1]['lr']:.2e}  "
                      f"{(time.time() - t0) / 60:.1f} min", flush=True)
            timeout = a.hours > 0 and (time.time() - t0) > a.hours * 3600
            if step % a.eval_every == 0 or step >= seg_end or timeout:
                raw, adj = evaluate()
                row = {"step": step, "loss": run_loss / max(1, n_loss), "val_f1_raw": raw["macro_f1"],
                       "val_f1_prior": adj["macro_f1"], "minutes": (time.time() - t0) / 60, "phase": seg_i + 1}
                log_rows.append(row); run_loss, n_loss = 0.0, 0
                print(f"  >> val macro-F1  brut {raw['macro_f1']:.4f}  corrigé prior {adj['macro_f1']:.4f}  "
                      f"F1/classe {np.round(adj['f1'], 3).tolist()}", flush=True)
                if adj["macro_f1"] > best:
                    best = adj["macro_f1"]
                    torch.save(ema.module.state_dict(), out / "best.pt")
                torch.save({"model": model.state_dict(), "ema": ema.module.state_dict(), "ema_n": ema.n,
                            "opt": opt.state_dict(), "scaler": scaler.state_dict(), "step": step,
                            "best": best, "log": log_rows, "w": w if seg_i == 1 else None}, out / "last.pt")
                with open(out / "log.json", "w") as fh:
                    json.dump(log_rows, fh, indent=1)
            if timeout:
                print("limite de temps atteinte : arrêt propre"); stop = True; break
        del loader
        if stop:
            break
    # le ratio final (prior de validation / prior d'entraînement réellement utilisé) est celui de best.pt
    with open(out / "config.json") as fh:
        cfg = json.load(fh)
    cfg["ratio"], cfg["train_prior"] = ratio.tolist(), train_prior.tolist()
    with open(out / "config.json", "w") as fh:
        json.dump(cfg, fh, indent=1)

    # ---------- prédictions finales avec le meilleur point de contrôle (poids EMA) ----------
    best_path = out / "best.pt"
    if best_path.exists():
        ema.module.load_state_dict(torch.load(best_path, map_location=dev))
    results = {}
    targets = {"val": (val, ds_val, aux_val)}
    for name, m in others.items():
        targets[name] = (m, CropDataset(a.cache, m), aux_oth.get(name))
    for name, (m, ds, ax) in targets.items():
        P = predict(ema.module, ds, a, dev, tta=a.tta, desc=f"prédiction {name}", aux=ax)
        save_preds(out, f"{a.name}_{name}", m, P)
        y = m.label_id.to_numpy()
        results[name] = {"raw": metrics(y, P), "prior_corrected": metrics(y, apply_prior(P, ratio))}
        print(f"[{name}] macro-F1 brut {results[name]['raw']['macro_f1']:.4f} | "
              f"corrigé prior {results[name]['prior_corrected']['macro_f1']:.4f}")
    with open(out / "metrics.json", "w") as f:
        json.dump({"name": a.name, "protocol": a.protocol, "results": results, "best_val_f1": best}, f, indent=1)
    print("terminé :", out / "metrics.json")


if __name__ == "__main__":
    main()
