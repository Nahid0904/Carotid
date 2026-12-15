"""Carotid CGBPE Studio: Local web UI backend for dataset inspection, splitting, training, comparison, and CGBPE diagnostics."""

from __future__ import annotations

import argparse
import base64
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import mimetypes
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
import urllib.parse
import uuid

import numpy as np
import pandas as pd
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.datasets import load_ar_plaqsegm1, load_cubs, load_segthy
from src.engine import _predict_tta
from src.io import read_array
from src.metrics import binary_metrics
from src.models import UNet
from src.preprocess import is_open_x_polyline, normalize_image
from src.refinement import clean_components, dynamic_cgbpe, entropy, run_cgbpe, tv_probability_refine

UI_DIR = ROOT / "ui"
EPOCH_RE = re.compile(r"epoch\s+(\d+)/(\d+)\s+loss=([0-9.eE+-]+)\s+val_dice=([0-9.eE+-]+)")

_CLINICAL_DF: pd.DataFrame | None = None
_MODEL_CACHE: dict[str, tuple[UNet, str]] = {}
_JOBS_LOCK = threading.Lock()
_JOBS: dict[str, "JobState"] = {}


@dataclass
class JobState:
    id: str
    kind: str
    command: list[str]
    status: str = "running"
    started_at: float = field(default_factory=time.time)
    ended_at: float | None = None
    returncode: int | None = None
    logs: list[str] = field(default_factory=list)
    history: list[dict] = field(default_factory=list)
    out_dir: str = ""
    process: subprocess.Popen | None = None

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "kind": self.kind,
            "command": " ".join(self.command),
            "status": self.status,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "returncode": self.returncode,
            "logs": self.logs[-250:],
            "history": self.history,
            "out_dir": self.out_dir,
        }


def _safe_path(rel_or_abs: str) -> Path:
    p = Path(rel_or_abs)
    if not p.is_absolute():
        p = ROOT / p
    resolved = p.resolve()
    if ROOT not in resolved.parents and resolved != ROOT:
        raise ValueError(f"Path outside workspace is not allowed: {rel_or_abs}")
    return resolved


def _get_clinical_df() -> pd.DataFrame | None:
    global _CLINICAL_DF
    if _CLINICAL_DF is not None:
        return _CLINICAL_DF
    csv_path = ROOT / "data" / "cubs" / "ClinicalDatabase-CUBS.csv"
    if csv_path.exists():
        try:
            df = pd.read_csv(csv_path, sep=";", decimal=",")
            df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
            if "Patient ID" in df.columns:
                df["Patient ID"] = df["Patient ID"].astype(str).str.strip()
            _CLINICAL_DF = df
        except Exception:
            _CLINICAL_DF = pd.DataFrame()
    return _CLINICAL_DF


def _clinical_for_subject(subject_id: str) -> dict:
    df = _get_clinical_df()
    if df is None or "Patient ID" not in df.columns:
        return {}
    hit = df[df["Patient ID"] == str(subject_id).strip()]
    if hit.empty:
        return {}
    row = hit.iloc[0].to_dict()
    clean = {}
    for k, v in row.items():
        if pd.isna(v):
            continue
        clean[str(k)] = v.item() if hasattr(v, "item") else v
    return clean


def _array_to_gray_png_b64(arr: np.ndarray) -> str:
    img = np.clip(np.asarray(arr, dtype=np.float32), 0.0, 1.0)
    u8 = (img * 255.0).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(u8, mode="L").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _mask_to_rgba_png_b64(mask: np.ndarray, rgb: tuple[int, int, int], alpha: int = 190) -> str:
    m = np.asarray(mask, dtype=bool)
    h, w = m.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[m, 0] = rgb[0]
    rgba[m, 1] = rgb[1]
    rgba[m, 2] = rgb[2]
    rgba[m, 3] = alpha
    buf = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _heatmap_to_rgba_png_b64(values: np.ndarray, mask: np.ndarray | None = None) -> str:
    v = np.clip(np.asarray(values, dtype=np.float32), 0.0, 1.0)
    # Teal -> Amber -> Coral plasma-inspired ramp
    r = np.clip(1.6 * v - 0.15, 0.0, 1.0)
    g = np.clip(np.where(v < 0.5, 1.7 * v, 1.7 * (1.0 - v) + 0.15), 0.0, 1.0)
    b = np.clip(0.85 - 1.4 * v, 0.0, 1.0)
    rgba = np.zeros((*v.shape, 4), dtype=np.uint8)
    rgba[..., 0] = (r * 255).astype(np.uint8)
    rgba[..., 1] = (g * 255).astype(np.uint8)
    rgba[..., 2] = (b * 255).astype(np.uint8)
    if mask is not None:
        rgba[..., 3] = np.where(mask, 220, 0).astype(np.uint8)
    else:
        rgba[..., 3] = np.clip(35 + v * 210, 0, 245).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _manifest_summary(path: Path) -> dict:
    if not path.exists():
        return {"exists": False, "path": str(path.relative_to(ROOT)).replace("\\", "/")}
    df = pd.read_csv(path)
    splits = {}
    if "split" in df.columns:
        non_empty = df[df["split"].notna() & (df["split"].astype(str).str.strip() != "")]
        if not non_empty.empty:
            for sp, g in non_empty.groupby(non_empty["split"].astype(str)):
                splits[sp] = {
                    "cases": int(len(g)),
                    "subjects": int(g["subject_id"].nunique()) if "subject_id" in g.columns else int(len(g)),
                }
    return {
        "exists": True,
        "path": str(path.relative_to(ROOT)).replace("\\", "/"),
        "cases": int(len(df)),
        "subjects": int(df["subject_id"].nunique()) if "subject_id" in df.columns else int(len(df)),
        "splits": splits,
    }


def get_overview() -> dict:
    cubs_imgs = len(list((ROOT / "data" / "cubs" / "IMAGES").glob("*.tiff"))) if (ROOT / "data" / "cubs" / "IMAGES").exists() else 0
    segthy_imgs = len(list((ROOT / "data" / "segthy" / "MRI").glob("*.nii.gz"))) if (ROOT / "data" / "segthy" / "MRI").exists() else 0
    ar_train = len([p for p in (ROOT / "data" / "ar_plaqsegm1" / "train").glob("*.png") if not p.name.endswith("_labeled.png")]) if (ROOT / "data" / "ar_plaqsegm1" / "train").exists() else 0
    ar_test = len([p for p in (ROOT / "data" / "ar_plaqsegm1" / "test").glob("*.png") if not p.name.endswith("_labeled.png")]) if (ROOT / "data" / "ar_plaqsegm1" / "test").exists() else 0

    annotators = []
    seg_root = ROOT / "data" / "cubs" / "SEGMENTATIONS"
    if seg_root.exists():
        for d in sorted(seg_root.glob("Manual-*")):
            li_count = len(list(d.glob("*-LI.txt")))
            if li_count > 0:
                annotators.append({"name": d.name, "count": li_count})

    checkpoints = []
    runs_dir = ROOT / "runs"
    if runs_dir.exists():
        for pt in sorted(runs_dir.rglob("*.pt")):
            info = {"path": str(pt.relative_to(ROOT)).replace("\\", "/"), "size_mb": round(pt.stat().st_size / 1e6, 2)}
            try:
                ck = torch.load(pt, map_location="cpu", weights_only=False)
                info["task"] = ck.get("task", "unknown")
                info["epoch"] = ck.get("epoch")
                info["val_dice"] = round(float(ck["val_dice"]), 4) if "val_dice" in ck else None
            except Exception:
                pass
            checkpoints.append(info)

    comparisons = []
    if runs_dir.exists():
        for csv in sorted(runs_dir.rglob("per_case_metrics.csv")):
            comparisons.append(str(csv.relative_to(ROOT)).replace("\\", "/"))

    manifests = []
    for m in sorted((ROOT / "data").glob("*.csv")):
        manifests.append(str(m.relative_to(ROOT)).replace("\\", "/"))

    with _JOBS_LOCK:
        jobs = [j.to_dict() for j in sorted(_JOBS.values(), key=lambda x: x.started_at, reverse=True)]

    return {
        "environment": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "device": "cuda" if torch.cuda.is_available() else "cpu",
        },
        "datasets": {
            "cubs": {
                "images": cubs_imgs,
                "annotators": annotators,
                "manifest": _manifest_summary(ROOT / "data" / "cubs_manifest.csv"),
                "split": _manifest_summary(ROOT / "data" / "cubs_split.csv"),
            },
            "segthy": {
                "volumes": segthy_imgs,
                "manifest": _manifest_summary(ROOT / "data" / "segthy_manifest.csv"),
                "split": _manifest_summary(ROOT / "data" / "segthy_split.csv"),
            },
            "ar_plaqsegm1": {
                "train_images": ar_train,
                "test_images": ar_test,
            },
        },
        "manifests": manifests,
        "checkpoints": checkpoints,
        "comparisons": comparisons,
        "jobs": jobs,
    }


def list_cases(dataset: str, query: str = "", split_filter: str = "", limit: int = 50, offset: int = 0) -> dict:
    q = query.strip().lower()
    if dataset == "ar_plaqsegm1":
        split_csv = ROOT / "data" / "ar_plaqsegm1_split.csv"
        manifest_csv = split_csv if split_csv.exists() else ROOT / "data" / "ar_plaqsegm1_manifest.csv"
        if manifest_csv.exists():
            df = pd.read_csv(manifest_csv)
            if split_filter and "split" in df.columns:
                df = df[df["split"].astype(str) == split_filter]
            if q:
                df = df[df["case_id"].astype(str).str.lower().str.contains(q, na=False)]
            total = int(len(df))
            sub = df.iloc[offset : offset + limit]
            cases = [{"case_id": str(r["case_id"]), "subject_id": str(r["subject_id"]), "split": str(r.get("split", "")), "pixel_spacing_mm": ""} for _, r in sub.iterrows()]
            return {"total": total, "cases": cases, "manifest": str(manifest_csv.relative_to(ROOT)).replace("\\", "/")}
        rows = []
        for sp in ("train", "test"):
            if split_filter and split_filter != sp:
                continue
            p = ROOT / "data" / "ar_plaqsegm1" / sp
            if not p.exists():
                continue
            for img in sorted(p.glob("*.png"), key=lambda f: (0, int(f.stem)) if f.stem.isdigit() else (1, f.stem)):
                if img.name.endswith("_labeled.png"):
                    continue
                cid = f"{sp}_{img.stem}"
                if q and q not in cid.lower() and q not in img.stem.lower():
                    continue
                rows.append({"case_id": cid, "subject_id": img.stem, "split": sp, "pixel_spacing_mm": ""})
        total = len(rows)
        return {"total": total, "cases": rows[offset : offset + limit]}

    if dataset == "cubs":
        split_csv = ROOT / "data" / "cubs_split.csv"
        manifest_csv = split_csv if split_csv.exists() else ROOT / "data" / "cubs_manifest.csv"
    elif dataset == "ar_plaqsegm1":
        split_csv = ROOT / "data" / "ar_plaqsegm1_split.csv"
        manifest_csv = split_csv if split_csv.exists() else ROOT / "data" / "ar_plaqsegm1_manifest.csv"
    else:
        split_csv = ROOT / "data" / "segthy_split.csv"
        manifest_csv = split_csv if split_csv.exists() else ROOT / "data" / "segthy_manifest.csv"

    if not manifest_csv.exists():
        return {"total": 0, "cases": []}

    df = pd.read_csv(manifest_csv)
    if split_filter and "split" in df.columns:
        df = df[df["split"].astype(str) == split_filter]
    if q:
        m = df["case_id"].astype(str).str.lower().str.contains(q, na=False)
        if "subject_id" in df.columns:
            m = m | df["subject_id"].astype(str).str.lower().str.contains(q, na=False)
        df = df[m]
    total = int(len(df))
    sub = df.iloc[offset : offset + limit]
    cases = []
    for _, r in sub.iterrows():
        sp_val = r.get("split", "")
        px_val = r.get("pixel_spacing_mm", "")
        cases.append(
            {
                "case_id": str(r["case_id"]),
                "subject_id": str(r.get("subject_id", "")),
                "split": "" if pd.isna(sp_val) else str(sp_val),
                "pixel_spacing_mm": "" if pd.isna(px_val) else str(px_val),
            }
        )
    return {"total": total, "cases": cases, "manifest": str(manifest_csv.relative_to(ROOT)).replace("\\", "/")}


def _find_case_row(dataset: str, case_id: str) -> pd.Series:
    if dataset == "cubs":
        split_csv = ROOT / "data" / "cubs_split.csv"
        manifest_csv = split_csv if split_csv.exists() else ROOT / "data" / "cubs_manifest.csv"
    elif dataset == "ar_plaqsegm1":
        split_csv = ROOT / "data" / "ar_plaqsegm1_split.csv"
        manifest_csv = split_csv if split_csv.exists() else ROOT / "data" / "ar_plaqsegm1_manifest.csv"
    else:
        split_csv = ROOT / "data" / "segthy_split.csv"
        manifest_csv = split_csv if split_csv.exists() else ROOT / "data" / "segthy_manifest.csv"
    df = pd.read_csv(manifest_csv)
    hit = df[df["case_id"].astype(str) == str(case_id)]
    if hit.empty:
        raise ValueError(f"Case not found: {case_id}")
    row = hit.iloc[0].copy()
    for col in ("image", "li_contour", "ma_contour", "wall_mask", "label", "pixel_spacing_mm"):
        if col in row.index and pd.notna(row[col]) and str(row[col]).strip():
            val = str(row[col]).strip()
            if col == "pixel_spacing_mm":
                try:
                    float(val)
                    continue
                except ValueError:
                    pass
            p = Path(val)
            if not p.is_absolute():
                row[col] = str((ROOT / p).resolve())
    return row


def preview_case(dataset: str, case_id: str, slice_idx: int = -1) -> dict:
    if dataset == "ar_plaqsegm1":
        sp, stem = case_id.split("_", 1)
        img_p = ROOT / "data" / "ar_plaqsegm1" / sp / f"{stem}.png"
        msk_p = ROOT / "data" / "ar_plaqsegm1" / sp / f"{stem}_labeled.png"
        arr = normalize_image(np.asarray(Image.open(img_p).convert("L"), dtype=np.float32))
        msk = np.asarray(Image.open(msk_p).convert("L")) > 0
        return {
            "dataset": dataset,
            "case_id": case_id,
            "subject_id": stem,
            "shape": list(arr.shape),
            "spacing": None,
            "fg_pixels": int(msk.sum()),
            "fg_fraction": round(float(msk.mean()), 6),
            "slice_idx": 0,
            "num_slices": 1,
            "image_png": _array_to_gray_png_b64(arr),
            "mask_png": _mask_to_rgba_png_b64(msk, (16, 224, 178)),
            "li_points": [],
            "ma_points": [],
            "clinical": {},
        }

    row = _find_case_row(dataset, case_id)
    if dataset == "cubs":
        x, y, spacing = load_cubs(row)
        img_2d = x[0]
        mask_2d = y[0] > 0
        li_pts, ma_pts = [], []
        if "li_contour" in row.index and pd.notna(row["li_contour"]) and str(row["li_contour"]).strip():
            pts = np.asarray(read_array(str(row["li_contour"])))
            li_pts = pts.tolist()
        if "ma_contour" in row.index and pd.notna(row["ma_contour"]) and str(row["ma_contour"]).strip():
            pts = np.asarray(read_array(str(row["ma_contour"])))
            ma_pts = pts.tolist()
        return {
            "dataset": "cubs",
            "case_id": case_id,
            "subject_id": str(row.get("subject_id", "")),
            "shape": list(img_2d.shape),
            "spacing": list(spacing) if spacing else None,
            "fg_pixels": int(mask_2d.sum()),
            "fg_fraction": round(float(mask_2d.mean()), 6),
            "slice_idx": 0,
            "num_slices": 1,
            "image_png": _array_to_gray_png_b64(img_2d),
            "mask_png": _mask_to_rgba_png_b64(mask_2d, (16, 224, 178)),
            "li_points": li_pts,
            "ma_points": ma_pts,
            "li_open": bool(is_open_x_polyline(np.asarray(li_pts))) if li_pts else True,
            "clinical": _clinical_for_subject(str(row.get("subject_id", ""))),
        }

    x, y, spacing = load_segthy(row)
    vol_x = x[0]
    vol_y = y[0] > 0
    axis = int(np.argmin(vol_y.shape))
    num_slices = int(vol_y.shape[axis])
    if slice_idx < 0 or slice_idx >= num_slices:
        moved = np.moveaxis(vol_y, axis, 0)
        fg_per_slice = moved.reshape(moved.shape[0], -1).sum(axis=1)
        slice_idx = int(np.argmax(fg_per_slice)) if fg_per_slice.max() > 0 else num_slices // 2
    img_2d = np.take(vol_x, slice_idx, axis=axis)
    mask_2d = np.take(vol_y, slice_idx, axis=axis)
    return {
        "dataset": "segthy",
        "case_id": case_id,
        "subject_id": str(row.get("subject_id", "")),
        "shape": list(vol_x.shape),
        "slice_shape": list(img_2d.shape),
        "spacing": list(spacing) if spacing else None,
        "fg_pixels": int(vol_y.sum()),
        "fg_fraction": round(float(vol_y.mean()), 6),
        "slice_idx": slice_idx,
        "num_slices": num_slices,
        "slice_axis": axis,
        "image_png": _array_to_gray_png_b64(img_2d),
        "mask_png": _mask_to_rgba_png_b64(mask_2d, (16, 224, 178)),
        "li_points": [],
        "ma_points": [],
        "clinical": {},
    }


def _load_model(checkpoint_path: str, task: str) -> tuple[UNet, torch.device, float, str]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    p = _safe_path(checkpoint_path)
    key = str(p)
    if key not in _MODEL_CACHE:
        ck = torch.load(p, map_location=device, weights_only=False)
        ck_task = ck.get("task", task)
        dim = 2 if ck_task in ("cubs", "ar_plaqsegm1") else 3
        base_ch = ck.get("base", 24 if dim == 2 else 16)
        thr = float(ck.get("threshold", 0.5))
        model = UNet(dim=dim, base=base_ch).to(device)
        model.load_state_dict(ck["model"])
        model.eval()
        _MODEL_CACHE[key] = (model, ck_task, thr)
    model, ck_task, thr = _MODEL_CACHE[key]
    return model, device, thr, ck_task


def _run_all_methods(model: UNet, device: torch.device, img_np: np.ndarray, xt: torch.Tensor, thr: float = 0.5, task: str = "cubs"):
    keep_k = 1 if task == "cubs" else 2
    min_rel = 0.25 if task == "cubs" else 0.15
    with torch.no_grad():
        p_base = _predict_tta(model, xt)[0].cpu().numpy()
    base_mask = clean_components(p_base[1] > thr, keep_k=keep_k, min_rel=min_rel)
    p_tv = tv_probability_refine(p_base)
    tv_mask = clean_components(p_tv[1] > thr, keep_k=keep_k, min_rel=min_rel)

    enh, band_cgbpe, st_cgbpe = dynamic_cgbpe(img_np, p_base)
    with torch.no_grad():
        p_enh = _predict_tta(model, torch.from_numpy(enh[None, None]).float().to(device))[0].cpu().numpy()
    p_cgbpe = p_base.copy()
    if band_cgbpe.any():
        ent1 = entropy(p_base)
        ent2 = entropy(p_enh)
        alpha = np.where(ent2[band_cgbpe] <= ent1[band_cgbpe], 0.85, 0.45).astype(np.float32)
        p_cgbpe[:, band_cgbpe] = alpha[None, :] * p_enh[:, band_cgbpe] + (1.0 - alpha[None, :]) * p_base[:, band_cgbpe]
        p_cgbpe /= np.maximum(p_cgbpe.sum(axis=0, keepdims=True), 1e-8)
    cgbpe_mask = clean_components(p_cgbpe[1] > thr, keep_k=keep_k, min_rel=min_rel)

    enh2, band2, _ = dynamic_cgbpe(img_np, p_tv)
    with torch.no_grad():
        p_enh2 = _predict_tta(model, torch.from_numpy(enh2[None, None]).float().to(device))[0].cpu().numpy()
    p_combo = p_tv.copy()
    if band2.any():
        p_combo[:, band2] = 0.75 * p_enh2[:, band2] + 0.25 * p_tv[:, band2]
        p_combo /= np.maximum(p_combo.sum(axis=0, keepdims=True), 1e-8)
    combo_mask = clean_components(p_combo[1] > thr, keep_k=keep_k, min_rel=min_rel)
    return base_mask, tv_mask, cgbpe_mask, combo_mask, entropy(p_base), band_cgbpe, enh, st_cgbpe


def infer_case(payload: dict) -> dict:
    dataset = payload.get("dataset", "cubs")
    case_id = payload["case_id"]
    checkpoint = (payload.get("checkpoint") or "").strip()
    slice_idx = int(payload.get("slice_idx", -1))

    if dataset not in ("cubs", "ar_plaqsegm1", "segthy"):
        raise ValueError("Inference diagnostics support 'cubs', 'ar_plaqsegm1', or 'segthy' cases.")

    row = _find_case_row(dataset, case_id)
    if dataset == "cubs":
        x, y, spacing = load_cubs(row)
    elif dataset == "ar_plaqsegm1":
        x, y, spacing = load_ar_plaqsegm1(row)
    else:
        x, y, spacing = load_segthy(row)

    gt = y[0] > 0
    img_np = x[0]

    if not checkpoint:
        # Fallback: compute CGBPE enhancement preview using a synthetic boundary-band proxy from GT
        prob_proxy = np.stack([1.0 - gt.astype(np.float32) * 0.7 - 0.15, gt.astype(np.float32) * 0.7 + 0.15], axis=0)
        enh, band, stats = dynamic_cgbpe(img_np, prob_proxy)
        ent = entropy(prob_proxy)
        if dataset == "segthy":
            axis = int(np.argmin(gt.shape))
            if slice_idx < 0 or slice_idx >= gt.shape[axis]:
                moved = np.moveaxis(gt, axis, 0)
                fg = moved.reshape(moved.shape[0], -1).sum(axis=1)
                slice_idx = int(np.argmax(fg)) if fg.max() > 0 else gt.shape[axis] // 2
            sl = lambda a: np.take(a, slice_idx, axis=axis)
        else:
            sl = lambda a: a
        return {
            "mode": "cgbpe_preview_only",
            "case_id": case_id,
            "dataset": dataset,
            "spacing": list(spacing) if spacing else None,
            "slice_idx": slice_idx,
            "cgbpe_stats": stats,
            "metrics": {},
            "panels": {
                "image_png": _array_to_gray_png_b64(sl(img_np)),
                "gt_png": _mask_to_rgba_png_b64(sl(gt), (16, 224, 178)),
                "enhanced_png": _array_to_gray_png_b64(sl(enh)),
                "entropy_png": _heatmap_to_rgba_png_b64(sl(ent)),
                "band_png": _mask_to_rgba_png_b64(sl(band), (255, 179, 71), alpha=210),
            },
        }

    model, device, thr, ck_task = _load_model(checkpoint, dataset)
    xt = torch.from_numpy(x[None]).float().to(device)
    base_mask, tv_mask, cgbpe_mask, combo_mask, ent_map, band_cgbpe, enh, st_cgbpe = _run_all_methods(model, device, img_np, xt, thr=thr, task=ck_task)

    metrics = {}
    for name, msk in [
        ("baseline", base_mask),
        ("baseline_tv", tv_mask),
        ("baseline_dynamic_cgbpe", cgbpe_mask),
        ("tv_plus_dynamic_cgbpe", combo_mask),
    ]:
        res = binary_metrics(msk, gt, spacing)
        metrics[name] = {k: (None if np.isnan(v) else round(float(v), 5)) for k, v in res.items()}

    if dataset == "segthy":
        axis = int(np.argmin(gt.shape))
        if slice_idx < 0 or slice_idx >= gt.shape[axis]:
            moved = np.moveaxis(gt, axis, 0)
            fg = moved.reshape(moved.shape[0], -1).sum(axis=1)
            slice_idx = int(np.argmax(fg)) if fg.max() > 0 else gt.shape[axis] // 2
        sl = lambda a: np.take(a, slice_idx, axis=axis)
    else:
        sl = lambda a: a

    return {
        "mode": "full_comparison",
        "case_id": case_id,
        "dataset": dataset,
        "checkpoint": checkpoint,
        "spacing": list(spacing) if spacing else None,
        "slice_idx": slice_idx,
        "cgbpe_stats": {k: round(float(v), 6) if isinstance(v, float) else v for k, v in st_cgbpe.items()},
        "metrics": metrics,
        "panels": {
            "image_png": _array_to_gray_png_b64(sl(img_np)),
            "gt_png": _mask_to_rgba_png_b64(sl(gt), (16, 224, 178)),
            "baseline_png": _mask_to_rgba_png_b64(sl(base_mask), (56, 189, 248)),
            "tv_png": _mask_to_rgba_png_b64(sl(tv_mask), (167, 139, 250)),
            "cgbpe_png": _mask_to_rgba_png_b64(sl(cgbpe_mask), (251, 146, 60)),
            "combo_png": _mask_to_rgba_png_b64(sl(combo_mask), (244, 63, 94)),
            "entropy_png": _heatmap_to_rgba_png_b64(sl(ent_map)),
            "band_png": _mask_to_rgba_png_b64(sl(band_cgbpe), (250, 204, 21), alpha=220),
            "enhanced_png": _array_to_gray_png_b64(sl(enh)),
        },
    }


def upload_infer(payload: dict) -> dict:
    data_url = payload.get("data_b64", "")
    if "," in data_url:
        data_url = data_url.split(",", 1)[1]
    if not data_url:
        raise ValueError("No image data received.")
    raw = base64.b64decode(data_url)
    pil_im = Image.open(io.BytesIO(raw)).convert("L")
    img_np = normalize_image(np.asarray(pil_im, dtype=np.float32))
    filename = payload.get("filename") or "uploaded_image"
    checkpoint = (payload.get("checkpoint") or "").strip()

    if not checkpoint:
        gx, gy = np.gradient(img_np)
        gmag = np.sqrt(gx * gx + gy * gy)
        g_norm = gmag / (float(np.percentile(gmag, 99)) + 1e-8)
        edge_prob = np.clip(0.5 - 0.35 * np.abs(g_norm - 0.5), 0.1, 0.9).astype(np.float32)
        prob_proxy = np.stack([1.0 - edge_prob, edge_prob], axis=0)
        enh, band, stats = dynamic_cgbpe(img_np, prob_proxy)
        ent = entropy(prob_proxy)
        return {
            "mode": "cgbpe_preview_only",
            "case_id": filename,
            "shape": list(img_np.shape),
            "cgbpe_stats": {k: round(float(v), 6) if isinstance(v, float) else v for k, v in stats.items()},
            "pred_stats": {},
            "panels": {
                "image_png": _array_to_gray_png_b64(img_np),
                "enhanced_png": _array_to_gray_png_b64(enh),
                "entropy_png": _heatmap_to_rgba_png_b64(ent),
                "band_png": _mask_to_rgba_png_b64(band, (245, 158, 11), alpha=210),
            },
        }

    model, device, thr, ck_task = _load_model(checkpoint, "cubs")
    xt = torch.from_numpy(img_np[None, None]).float().to(device)
    base_mask, tv_mask, cgbpe_mask, combo_mask, ent_map, band_cgbpe, enh, st_cgbpe = _run_all_methods(model, device, img_np, xt, thr=thr, task=ck_task)
    return {
        "mode": "full_segmentation",
        "case_id": filename,
        "checkpoint": checkpoint,
        "shape": list(img_np.shape),
        "cgbpe_stats": {k: round(float(v), 6) if isinstance(v, float) else v for k, v in st_cgbpe.items()},
        "pred_stats": {
            "baseline_px": int(base_mask.sum()),
            "tv_px": int(tv_mask.sum()),
            "cgbpe_px": int(cgbpe_mask.sum()),
            "combo_px": int(combo_mask.sum()),
        },
        "panels": {
            "image_png": _array_to_gray_png_b64(img_np),
            "enhanced_png": _array_to_gray_png_b64(enh),
            "entropy_png": _heatmap_to_rgba_png_b64(ent_map),
            "band_png": _mask_to_rgba_png_b64(band_cgbpe, (245, 158, 11), alpha=210),
            "baseline_png": _mask_to_rgba_png_b64(base_mask, (56, 189, 248)),
            "tv_png": _mask_to_rgba_png_b64(tv_mask, (167, 139, 250)),
            "cgbpe_png": _mask_to_rgba_png_b64(cgbpe_mask, (16, 224, 178)),
            "combo_png": _mask_to_rgba_png_b64(combo_mask, (244, 63, 94)),
        },
    }


def build_manifest(payload: dict) -> dict:
    task = payload.get("task", "cubs")
    if task == "cubs":
        annotator = payload.get("annotator", "Manual-A1")
        max_subjects = int(payload.get("max_subjects", 0) or 0)
        out_name = payload.get("out", "data/cubs_manifest.csv")
        out_path = _safe_path(out_name)
        seg_dir = ROOT / "data" / "cubs" / "SEGMENTATIONS" / annotator
        if not seg_dir.exists():
            raise ValueError(f"Annotator folder not found: {seg_dir}")
        rows = []
        seen_subjects = []
        for img in sorted((ROOT / "data" / "cubs" / "IMAGES").glob("*.tiff")):
            cid = img.stem
            sid = "_".join(cid.split("_")[:2])
            li = seg_dir / f"{cid}-LI.txt"
            ma = seg_dir / f"{cid}-MA.txt"
            cf = ROOT / "data" / "cubs" / "CF" / f"{cid}_CF.txt"
            if not (li.exists() and ma.exists()):
                continue
            if max_subjects > 0:
                if sid not in seen_subjects:
                    if len(seen_subjects) >= max_subjects:
                        continue
                    seen_subjects.append(sid)
            rows.append(
                {
                    "case_id": cid,
                    "subject_id": sid,
                    "image": str(img.relative_to(ROOT)).replace("\\", "/"),
                    "li_contour": str(li.relative_to(ROOT)).replace("\\", "/"),
                    "ma_contour": str(ma.relative_to(ROOT)).replace("\\", "/"),
                    "wall_mask": "",
                    "pixel_spacing_mm": str(cf.relative_to(ROOT)).replace("\\", "/") if cf.exists() else "",
                    "split": "",
                }
            )
        df = pd.DataFrame(rows)
        df.to_csv(out_path, index=False)
        return {"path": str(out_path.relative_to(ROOT)).replace("\\", "/"), "cases": int(len(df)), "subjects": int(df["subject_id"].nunique()) if not df.empty else 0}

    if task == "segthy":
        out_path = _safe_path(payload.get("out", "data/segthy_manifest.csv"))
        rows = []
        for lbl in sorted((ROOT / "data" / "segthy" / "MRI_thyroid+jugular+carotid_label").glob("*.nii.gz")):
            subj = lbl.name.split("_")[0]
            img = ROOT / "data" / "segthy" / "MRI" / f"{subj}_MRI.nii.gz"
            if not img.exists():
                continue
            rows.append(
                {
                    "case_id": f"segthy_{subj}",
                    "subject_id": f"volunteer_{subj}",
                    "image": str(img.relative_to(ROOT)).replace("\\", "/"),
                    "label": str(lbl.relative_to(ROOT)).replace("\\", "/"),
                    "label_id": "2,4",
                    "spacing_x_mm": "",
                    "spacing_y_mm": "",
                    "spacing_z_mm": "",
                    "split": "",
                }
            )
        df = pd.DataFrame(rows)
        df.to_csv(out_path, index=False)
        return {"path": str(out_path.relative_to(ROOT)).replace("\\", "/"), "cases": int(len(df)), "subjects": int(len(df))}

    raise ValueError(f"Unsupported task: {task}")


def run_splits(payload: dict) -> dict:
    manifest = str(_safe_path(payload["manifest"]))
    out = str(_safe_path(payload["out"]))
    seed = str(int(payload.get("seed", 42)))
    cmd = [sys.executable, str(ROOT / "scripts" / "make_splits.py"), "--manifest", manifest, "--out", out, "--seed", seed]
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr or proc.stdout or "make_splits.py failed")
    return {"output": proc.stdout, "summary": _manifest_summary(Path(out))}


def start_job(payload: dict) -> dict:
    kind = payload["kind"]
    py = sys.executable
    out_dir = payload.get("out", "")
    if kind == "inspect":
        manifest = str(_safe_path(payload["manifest"]))
        task = payload.get("task", "cubs")
        out_dir = payload.get("out", f"runs/inspect_{task}")
        max_cases = str(int(payload.get("max_cases", 20)))
        cmd = [py, "-u", str(ROOT / "scripts" / "inspect_dataset.py"), "--manifest", manifest, "--task", task, "--out", str(_safe_path(out_dir)), "--max-cases", max_cases]
    elif kind == "train":
        manifest = str(_safe_path(payload["manifest"]))
        task = payload.get("task", "cubs")
        out_dir = payload.get("out", f"runs/{task}")
        epochs = str(int(payload.get("epochs", 25)))
        batch_size = str(int(payload.get("batch_size", 2 if task == "cubs" else 1)))
        lr = str(float(payload.get("lr", 1e-4)))
        cmd = [py, "-u", str(ROOT / "train.py"), "--manifest", manifest, "--task", task, "--out", str(_safe_path(out_dir)), "--epochs", epochs, "--batch-size", batch_size, "--lr", lr]
    elif kind == "compare":
        manifest = str(_safe_path(payload["manifest"]))
        task = payload.get("task", "cubs")
        ckpt = str(_safe_path(payload["checkpoint"]))
        out_dir = payload.get("out", f"runs/{task}_comparison")
        cmd = [py, "-u", str(ROOT / "compare.py"), "--manifest", manifest, "--task", task, "--checkpoint", ckpt, "--out", str(_safe_path(out_dir))]
    else:
        raise ValueError(f"Unsupported job kind: {kind}")

    job_id = uuid.uuid4().hex[:10]
    job = JobState(id=job_id, kind=kind, command=cmd, out_dir=out_dir)

    def _runner():
        try:
            proc = subprocess.Popen(
                cmd,
                cwd=str(ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            job.process = proc
            assert proc.stdout is not None
            for raw in proc.stdout:
                line = raw.rstrip("\r\n")
                if not line:
                    continue
                with _JOBS_LOCK:
                    job.logs.append(line)
                    m = EPOCH_RE.search(line)
                    if m:
                        job.history.append(
                            {
                                "epoch": int(m.group(1)),
                                "total_epochs": int(m.group(2)),
                                "loss": float(m.group(3)),
                                "val_dice": float(m.group(4)),
                            }
                        )
            rc = proc.wait()
            with _JOBS_LOCK:
                job.returncode = rc
                if job.status == "running":
                    job.status = "completed" if rc == 0 else "failed"
                job.ended_at = time.time()
                _MODEL_CACHE.clear()
        except Exception as exc:
            with _JOBS_LOCK:
                job.logs.append(f"[ERROR] {exc}")
                job.status = "failed"
                job.ended_at = time.time()

    with _JOBS_LOCK:
        _JOBS[job_id] = job
    threading.Thread(target=_runner, daemon=True).start()
    return job.to_dict()


def stop_job(job_id: str) -> dict:
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if not job:
            raise ValueError(f"Job not found: {job_id}")
        if job.process and job.status == "running":
            job.process.terminate()
            job.status = "stopped"
            job.ended_at = time.time()
        return job.to_dict()


def load_comparison(csv_rel: str) -> dict:
    p = _safe_path(csv_rel)
    if not p.exists():
        raise ValueError(f"Comparison CSV not found: {csv_rel}")
    df = pd.read_csv(p)
    metric_cols = ["dice", "iou", "assd", "hd95", "surface_dice_1mm"]
    cgbpe_cols = [
        "noise_sigma",
        "entropy_threshold",
        "enhancement_strength",
        "diffusion_iterations",
        "conductance",
        "selected_fraction",
        "mean_selected_entropy",
    ]
    summary = []
    base_df = df[df["method"] == "baseline"].set_index("case_id") if "baseline" in df["method"].values else None

    for method in ["baseline", "baseline_tv", "baseline_dynamic_cgbpe", "tv_plus_dynamic_cgbpe"]:
        sub = df[df["method"] == method]
        if sub.empty:
            continue
        item = {"method": method, "n": int(len(sub))}
        for col in metric_cols:
            if col in sub.columns:
                vals = sub[col].dropna()
                item[col] = {
                    "mean": round(float(vals.mean()), 4) if len(vals) else None,
                    "std": round(float(vals.std(ddof=1)), 4) if len(vals) > 1 else 0.0,
                }
                if base_df is not None and method != "baseline" and col in base_df.columns:
                    joined = sub.set_index("case_id")[col] - base_df[col]
                    joined = joined.dropna()
                    item[col]["delta_vs_baseline"] = round(float(joined.mean()), 4) if len(joined) else None
        summary.append(item)

    cgbpe_summary = {}
    cgbpe_sub = df[df["method"] == "baseline_dynamic_cgbpe"]
    for col in cgbpe_cols:
        if col in cgbpe_sub.columns:
            vals = cgbpe_sub[col].dropna()
            if len(vals):
                cgbpe_summary[col] = {
                    "mean": round(float(vals.mean()), 5),
                    "min": round(float(vals.min()), 5),
                    "max": round(float(vals.max()), 5),
                }

    rows = []
    for _, r in df.iterrows():
        clean = {}
        for k, v in r.items():
            if pd.isna(v):
                clean[k] = None
            elif hasattr(v, "item"):
                clean[k] = round(float(v.item()), 5) if isinstance(v.item(), float) else v.item()
            else:
                clean[k] = v
        rows.append(clean)

    return {"path": csv_rel, "summary": summary, "cgbpe_summary": cgbpe_summary, "rows": rows}


class StudioHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
        return

    def _send_json(self, data: dict, status: int = 200) -> None:
        raw = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _send_file(self, path: Path) -> None:
        if not path.exists() or not path.is_file():
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        ctype, _ = mimetypes.guess_type(str(path))
        data = path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", ctype or "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _read_json_body(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        raw = self.rfile.read(length).decode("utf-8")
        return json.loads(raw)

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        qs = urllib.parse.parse_qs(parsed.query)
        try:
            if parsed.path == "/":
                self._send_file(UI_DIR / "index.html")
            elif parsed.path.startswith("/assets/"):
                rel = parsed.path[len("/assets/") :]
                target = (UI_DIR / rel).resolve()
                if UI_DIR.resolve() not in target.parents:
                    self.send_error(HTTPStatus.FORBIDDEN)
                    return
                self._send_file(target)
            elif parsed.path == "/api/overview":
                self._send_json(get_overview())
            elif parsed.path == "/api/cases":
                self._send_json(
                    list_cases(
                        dataset=qs.get("dataset", ["cubs"])[0],
                        query=qs.get("q", [""])[0],
                        split_filter=qs.get("split", [""])[0],
                        limit=int(qs.get("limit", ["60"])[0]),
                        offset=int(qs.get("offset", ["0"])[0]),
                    )
                )
            elif parsed.path == "/api/case_preview":
                self._send_json(
                    preview_case(
                        dataset=qs.get("dataset", ["cubs"])[0],
                        case_id=qs.get("case_id", [""])[0],
                        slice_idx=int(qs.get("slice_idx", ["-1"])[0]),
                    )
                )
            elif parsed.path == "/api/comparisons":
                self._send_json(load_comparison(qs.get("path", [""])[0]))
            elif parsed.path == "/api/jobs":
                with _JOBS_LOCK:
                    jobs = [j.to_dict() for j in sorted(_JOBS.values(), key=lambda x: x.started_at, reverse=True)]
                self._send_json({"jobs": jobs})
            elif parsed.path == "/api/download":
                target = _safe_path(qs.get("path", [""])[0])
                self._send_file(target)
            else:
                self.send_error(HTTPStatus.NOT_FOUND)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=400)

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        try:
            body = self._read_json_body()
            if parsed.path == "/api/build_manifest":
                self._send_json(build_manifest(body))
            elif parsed.path == "/api/run_splits":
                self._send_json(run_splits(body))
            elif parsed.path == "/api/jobs/start":
                self._send_json(start_job(body))
            elif parsed.path == "/api/jobs/stop":
                self._send_json(stop_job(body["id"]))
            elif parsed.path == "/api/infer_case":
                self._send_json(infer_case(body))
            elif parsed.path == "/api/upload_infer":
                self._send_json(upload_infer(body))
            else:
                self.send_error(HTTPStatus.NOT_FOUND)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=400)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Carotid CGBPE Studio web UI.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), StudioHandler)
    print(f"Carotid CGBPE Studio running at http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
