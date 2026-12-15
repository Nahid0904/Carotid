from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm

from .datasets import CarotidDataset
from .metrics import binary_metrics
from .models import UNet
from .refinement import clean_components, dynamic_cgbpe, run_cgbpe, tv_probability_refine


class DiceCELoss(torch.nn.Module):
    """Masked Soft Dice + Cross-Entropy loss for imbalanced thin-wall segmentation."""

    def __init__(self, dice_weight: float = 0.65, ce_weight: float = 0.35, fg_weight: float = 1.5):
        super().__init__()
        self.dice_weight = dice_weight
        self.ce_weight = ce_weight
        self.fg_weight = fg_weight

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        valid = target != -100
        if not valid.any():
            return logits.sum() * 0.0

        weight = torch.tensor([1.0, self.fg_weight], device=logits.device, dtype=logits.dtype)
        ce = F.cross_entropy(logits, target, weight=weight, ignore_index=-100)

        probs = torch.softmax(logits, dim=1)[:, 1]
        tgt = torch.where(valid, target, torch.zeros_like(target)).float()
        v = valid.float()
        dims = tuple(range(1, probs.ndim))
        inter = (probs * tgt * v).sum(dim=dims)
        den = (probs * v).sum(dim=dims) + (tgt * v).sum(dim=dims)
        dice_loss = 1.0 - ((2.0 * inter + 1.0) / (den + 1.0)).mean()
        return self.dice_weight * dice_loss + self.ce_weight * ce


def _foreground_crop(x: torch.Tensor, y: torch.Tensor, crop_shape: tuple[int, ...], rng: np.random.Generator):
    """Extract a foreground-biased random crop for training efficiency and balance."""
    spatial = x.shape[1:]
    if all(s <= c for s, c in zip(spatial, crop_shape)):
        return x, y
    target_shape = tuple(min(s, c) for s, c in zip(spatial, crop_shape))
    fg_coords = torch.nonzero(y[0] > 0, as_tuple=False)
    starts = []
    use_fg = len(fg_coords) > 0 and rng.random() < 0.85
    center = fg_coords[int(rng.integers(0, len(fg_coords)))].tolist() if use_fg else None
    for d, (s, cs) in enumerate(zip(spatial, target_shape)):
        if s == cs:
            starts.append(0)
        elif center is not None:
            jitter = int(rng.integers(-cs // 4, cs // 4 + 1))
            lo = max(0, min(s - cs, center[d] - cs // 2 + jitter))
            starts.append(lo)
        else:
            starts.append(int(rng.integers(0, s - cs + 1)))
    slices = (slice(None),) + tuple(slice(st, st + cs) for st, cs in zip(starts, target_shape))
    return x[slices], y[slices]


def _augment_sample(x: torch.Tensor, y: torch.Tensor, rng: np.random.Generator):
    """Apply label-preserving spatial flip and photometric intensity augmentation."""
    if rng.random() < 0.5:
        flip_dim = -1
        x = torch.flip(x, dims=(flip_dim,))
        y = torch.flip(y, dims=(flip_dim,))
    if rng.random() < 0.7:
        scale = float(rng.uniform(0.85, 1.15))
        shift = float(rng.uniform(-0.08, 0.08))
        gamma = float(rng.uniform(0.82, 1.22))
        x = torch.clamp(x, 0.0, 1.0) ** gamma
        x = torch.clamp(x * scale + shift, 0.0, 1.0)
    if rng.random() < 0.4:
        noise = torch.randn_like(x) * float(rng.uniform(0.005, 0.025))
        x = torch.clamp(x + noise, 0.0, 1.0)
    return x, y


class _TrainWrap(torch.utils.data.Dataset):
    def __init__(self, base_ds: CarotidDataset, task: str, seed: int = 42):
        self.base_ds = base_ds
        if task == "cubs":
            self.crop_shape = (256, 384)
        elif task == "ar_plaqsegm1":
            self.crop_shape = (384, 384)
        else:
            self.crop_shape = (160, 160, 48)
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.base_ds)

    def __getitem__(self, idx):
        x, y, case_id, sp = self.base_ds[idx]
        x, y = _foreground_crop(x, y, self.crop_shape, self.rng)
        x, y = _augment_sample(x, y, self.rng)
        return x, y, case_id, sp


def _pad_collate(batch):
    xs, ys, cases, sps = zip(*batch)
    if len(xs) == 1 or len({x.shape for x in xs}) == 1:
        return torch.stack(xs, 0), torch.stack(ys, 0), list(cases), list(zip(*sps))
    ndim = xs[0].ndim - 1
    max_dims = [max(x.shape[d + 1] for x in xs) for d in range(ndim)]
    pxs, pys = [], []
    for x, y in zip(xs, ys):
        pads = []
        for d in reversed(range(ndim)):
            pads.extend([0, max_dims[d] - x.shape[d + 1]])
        pxs.append(torch.nn.functional.pad(x, pads, value=0.0))
        pys.append(torch.nn.functional.pad(y, pads, value=-100))
    return torch.stack(pxs, 0), torch.stack(pys, 0), list(cases), list(zip(*sps))


def make_model(task, device, base: int | None = None):
    dim = 2 if task in ("cubs", "ar_plaqsegm1") else 3
    if base is None:
        base = 24 if dim == 2 else 16
    return UNet(dim=dim, base=base).to(device)


def _predict_tta(model, x: torch.Tensor) -> torch.Tensor:
    """Horizontal-flip test-time augmentation in probability space."""
    p1 = torch.softmax(model(x), dim=1)
    x_flip = torch.flip(x, dims=(-1,))
    p2 = torch.flip(torch.softmax(model(x_flip), dim=1), dims=(-1,))
    return 0.5 * (p1 + p2)


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr_base = CarotidDataset(args.manifest, args.task, "train")
    va = CarotidDataset(args.manifest, args.task, "val")
    tr = _TrainWrap(tr_base, args.task)

    base_ch = getattr(args, "base", None) or (24 if args.task in ("cubs", "ar_plaqsegm1") else 16)
    model = make_model(args.task, device, base=base_ch)
    lr = args.lr if args.lr != 1e-4 else 3e-4
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs), eta_min=1e-5)
    loss_fn = DiceCELoss(dice_weight=0.65, ce_weight=0.35, fg_weight=1.5)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    best = -1.0
    max_steps = getattr(args, "max_steps_per_epoch", 0) or 0
    max_val = getattr(args, "max_val_cases", 0) or 0
    keep_k = 1 if args.task == "cubs" else 2
    min_rel = 0.25 if args.task == "cubs" else 0.15

    for ep in range(args.epochs):
        model.train()
        losses = []
        loader = torch.utils.data.DataLoader(
            tr, batch_size=args.batch_size, shuffle=True, num_workers=0, collate_fn=_pad_collate
        )
        for step_idx, (x, y, _, _) in enumerate(tqdm(loader, leave=False)):
            if max_steps > 0 and step_idx >= max_steps:
                break
            x = x.to(device)
            y = y[:, 0].long().to(device)
            opt.zero_grad()
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.item()))
        sched.step()

        model.eval()
        scores = []
        val_probs, val_gts = [], []
        with torch.no_grad():
            for val_idx, (x, y, _, _) in enumerate(torch.utils.data.DataLoader(va, batch_size=1, shuffle=False)):
                if max_val > 0 and ep + 1 < args.epochs and val_idx >= max_val:
                    break
                p = torch.softmax(model(x.to(device)), 1)[0, 1].cpu().numpy()
                gt_np = y[0, 0].numpy() > 0
                scores.append(binary_metrics(clean_components(p > 0.5, keep_k=keep_k, min_rel=min_rel), gt_np)["dice"])
                if ep + 1 == args.epochs:
                    val_probs.append(p)
                    val_gts.append(gt_np)
        vd = float(np.mean(scores))
        print(f"epoch {ep+1}/{args.epochs} loss={np.mean(losses):.5f} val_dice={vd:.4f}", flush=True)
        if vd > best:
            best = float(vd)
            torch.save(
                {"model": model.state_dict(), "task": args.task, "base": base_ch, "epoch": ep + 1, "val_dice": best, "threshold": 0.5},
                out / "best.pt",
            )
    if val_probs and (out / "best.pt").exists():
        ck_best = torch.load(out / "best.pt", map_location="cpu", weights_only=False)
        if ck_best.get("epoch") == args.epochs:
            best_thr, best_td = 0.5, -1.0
            for thr in (0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75):
                td = float(np.mean([binary_metrics(clean_components(p > thr, keep_k=keep_k, min_rel=min_rel), g)["dice"] for p, g in zip(val_probs, val_gts)]))
                if td > best_td:
                    best_td, best_thr = td, thr
            ck_best["threshold"] = float(best_thr)
            torch.save(ck_best, out / "best.pt")
            print(f"Calibrated validation threshold={best_thr:.2f} (val_dice={best_td:.4f})", flush=True)
    print("Best validation Dice", best, flush=True)


def compare(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = CarotidDataset(args.manifest, args.task, "test")
    ck = torch.load(args.checkpoint, map_location=device, weights_only=False)
    base_ch = ck.get("base", 24 if args.task in ("cubs", "ar_plaqsegm1") else 16)
    thr = float(ck.get("threshold", 0.5))
    keep_k = 1 if args.task == "cubs" else 2
    min_rel = 0.25 if args.task == "cubs" else 0.15
    model = make_model(args.task, device, base=base_ch)
    model.load_state_dict(ck["model"])
    model.eval()

    rows = []
    max_cases = getattr(args, "max_cases", 0) or 0
    for idx, (x, y, case, sp) in enumerate(tqdm(torch.utils.data.DataLoader(ds, batch_size=1, shuffle=False))):
        if max_cases > 0 and idx >= max_cases:
            break
        x = x.to(device)
        gt = y[0, 0].numpy().astype(bool)
        with torch.no_grad():
            p = _predict_tta(model, x)[0].cpu().numpy()
        base = clean_components(p[1] > thr, keep_k=keep_k, min_rel=min_rel)
        pref = tv_probability_refine(p)
        tv = clean_components(pref[1] > thr, keep_k=keep_k, min_rel=min_rel)
        _, pc, st = run_cgbpe(model, x, device)
        cgb = clean_components(pc[1] > thr, keep_k=keep_k, min_rel=min_rel)
        enh, region, st2 = dynamic_cgbpe(x[0, 0].cpu().numpy(), pref)
        xt = torch.from_numpy(enh[None, None]).float().to(device)
        with torch.no_grad():
            p2 = _predict_tta(model, xt)[0].cpu().numpy()
        p_combo = pref.copy()
        if region.any():
            p_combo[:, region] = 0.75 * p2[:, region] + 0.25 * pref[:, region]
            p_combo /= np.maximum(p_combo.sum(axis=0, keepdims=True), 1e-8)
        combo = clean_components(p_combo[1] > thr, keep_k=keep_k, min_rel=min_rel)

        spacing = tuple(float(v[0]) for v in sp) if sp is not None else None
        for name, mask, stats in [
            ("baseline", base, {}),
            ("baseline_tv", tv, {}),
            ("baseline_dynamic_cgbpe", cgb, st),
            ("tv_plus_dynamic_cgbpe", combo, st2),
        ]:
            m = binary_metrics(mask, gt, spacing)
            rows.append({"case_id": case[0], "method": name, **m, **stats})

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "per_case_metrics.csv", index=False)
    print(df.groupby("method").mean(numeric_only=True).to_string(), flush=True)
