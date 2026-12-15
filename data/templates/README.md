# Manifest Templates

Copy the needed template into `data/` and fill one row per image/volume:

- `cubs_manifest_template.csv` -> `data/cubs_manifest.csv`
  - Required: `case_id`, `subject_id`, `image`, and either `wall_mask` OR both `li_contour` and `ma_contour` (using manual analyst contours only).
  - Optional: `pixel_spacing_mm` (mm per pixel or calibration file path once supported), `split`.
- `segthy_manifest_template.csv` -> `data/segthy_manifest.csv`
  - Required: `case_id`, `subject_id`, `image`, `label`.
  - Optional: `label_id`, `spacing_x_mm`, `spacing_y_mm`, `spacing_z_mm`, `split`.
