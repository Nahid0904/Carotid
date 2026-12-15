"""Inspect dataset manifests and save visual mask/contour overlay PNGs."""

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.datasets import load_cubs, load_segthy
from src.io import read_array
from src.preprocess import is_open_x_polyline


def _to_uint8_rgb(img_2d: np.ndarray) -> np.ndarray:
    arr = np.asarray(img_2d, dtype=np.float32)
    arr = np.clip(arr, 0.0, 1.0)
    gray = (arr * 255.0).astype(np.uint8)
    return np.stack([gray, gray, gray], axis=-1)


def _overlay_mask(rgb: np.ndarray, mask: np.ndarray, color=(0, 255, 128), alpha=0.35) -> np.ndarray:
    out = rgb.astype(np.float32).copy()
    m = np.asarray(mask, dtype=bool)
    if m.any():
        col = np.array(color, dtype=np.float32)
        out[m] = (1.0 - alpha) * out[m] + alpha * col
    return np.clip(out, 0, 255).astype(np.uint8)


def _draw_contour(pil_img: Image.Image, contour_path, color) -> None:
    if contour_path is None or (isinstance(contour_path, float) and np.isnan(contour_path)):
        return
    text = str(contour_path).strip()
    if not text:
        return
    pts = np.asarray(read_array(text))
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 2:
        return
    draw = ImageDraw.Draw(pil_img)
    coords = [(float(x), float(y)) for x, y in pts]
    if not is_open_x_polyline(pts):
        coords.append(coords[0])
    draw.line(coords, fill=color, width=1)


def _select_segthy_slice(mask_3d: np.ndarray) -> tuple[int, int]:
    axis = int(np.argmin(mask_3d.shape))
    moved = np.moveaxis(mask_3d, axis, 0)
    fg_per_slice = moved.reshape(moved.shape[0], -1).sum(axis=1)
    idx = int(np.argmax(fg_per_slice)) if fg_per_slice.max() > 0 else moved.shape[0] // 2
    return axis, idx


def inspect_manifest(manifest_path: str, task: str, out_dir: str, max_cases: int) -> int:
    df = pd.read_csv(manifest_path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    rows = df if max_cases <= 0 else df.head(max_cases)
    records = []
    failures = 0

    for idx, row in rows.iterrows():
        case_id = str(row.get("case_id", f"row_{idx}"))
        try:
            if task == "cubs":
                x, y, spacing = load_cubs(row)
                img_2d = x[0]
                mask_2d = y[0] > 0
                rgb = _overlay_mask(_to_uint8_rgb(img_2d), mask_2d)
                pil = Image.fromarray(rgb)
                if hasattr(row, "li_contour") and hasattr(row, "ma_contour"):
                    _draw_contour(pil, row.li_contour, color=(0, 220, 255))
                    _draw_contour(pil, row.ma_contour, color=(255, 80, 80))
                slice_note = ""
            else:
                x, y, spacing = load_segthy(row)
                axis, z_idx = _select_segthy_slice(y[0])
                img_2d = np.take(x[0], z_idx, axis=axis)
                mask_2d = np.take(y[0], z_idx, axis=axis) > 0
                rgb = _overlay_mask(_to_uint8_rgb(img_2d), mask_2d)
                pil = Image.fromarray(rgb)
                slice_note = f"axis{axis}={z_idx}"

            out_png = out / f"{case_id}.png"
            pil.save(out_png)
            fg_count = int((y[0] > 0).sum())
            fg_frac = float((y[0] > 0).mean())
            records.append(
                {
                    "case_id": case_id,
                    "status": "ok",
                    "shape": str(tuple(x.shape[1:])),
                    "fg_pixels": fg_count,
                    "fg_fraction": round(fg_frac, 6),
                    "spacing": str(spacing),
                    "overlay_png": str(out_png),
                    "note": slice_note,
                }
            )
            print(f"[OK] {case_id}: shape={tuple(x.shape[1:])}, fg={fg_count}, spacing={spacing} -> {out_png}")
        except Exception as exc:
            failures += 1
            records.append(
                {
                    "case_id": case_id,
                    "status": "error",
                    "shape": "",
                    "fg_pixels": 0,
                    "fg_fraction": 0.0,
                    "spacing": "",
                    "overlay_png": "",
                    "note": str(exc),
                }
            )
            print(f"[ERR] {case_id}: {exc}")

    pd.DataFrame(records).to_csv(out / "inspect_summary.csv", index=False)
    print(f"Inspected {len(records)} case(s): {len(records) - failures} ok, {failures} failed. Summary: {out / 'inspect_summary.csv'}")
    return 1 if failures else 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect manifest entries and generate mask/contour overlay PNGs.")
    parser.add_argument("--manifest", required=True, help="Path to manifest CSV (e.g., data/cubs_manifest.csv)")
    parser.add_argument("--task", choices=["cubs", "segthy"], default="cubs")
    parser.add_argument("--out", default="runs/inspect", help="Directory for overlay PNGs and summary CSV")
    parser.add_argument("--max-cases", type=int, default=20, help="Max rows to inspect (<=0 for all)")
    args = parser.parse_args()
    raise SystemExit(inspect_manifest(args.manifest, args.task, args.out, args.max_cases))


if __name__ == "__main__":
    main()
