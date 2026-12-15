# Carotid dual-dataset experiments with dynamic CGBPE

This project contains two separate experiments, not one pooled benchmark.

- **CUBS 2D:** expert LI/MA boundary annotations. Main experiment for boundary segmentation and dynamic CGBPE.
- **SegThy 3D:** manually labelled carotid-artery structures where available. This is a 3D engineering/structure-segmentation experiment. It does NOT provide CAIN-equivalent LIB/MAB wall annotations, so it cannot establish 3D vessel-wall volume (VWV) accuracy.

The current models are 2D/3D U-Nets. They are not the exact Zhou et al. Voxel-FCN. The probability-TV refinement is not Zhou's exact continuous max-flow (CMF). This is an interim research benchmark while CAIN access is pending.

## Official dataset sources
- CUBS 2021 full release: https://data.mendeley.com/datasets/fpv535fss7/1
- CUBS 2022 technical release: https://data.mendeley.com/datasets/m7ndn58sv6/1
- SegThy: https://www.cs.cit.tum.de/en/camp/publications/segthy-dataset/

The CUBS releases differ. The 2021 release description lists images, calibration factors, manual and computerized segmentations. The 2022 technical release describes a 500-image subset with three manual and seven computerized segmentations. Record exactly which release is used.

## CGBPE: dynamic, per-case parameters
1. Baseline model predicts class probabilities.
2. Compute normalized predictive entropy.
3. Identify uncertain voxels/pixels in a predicted boundary band.
4. Estimate noise robustly from high-frequency residuals.
5. Dynamically calculate enhancement strength, diffusion iterations, conductance and entropy threshold from the current case.
6. Apply edge-preserving anisotropic diffusion.
7. Re-run the model on the enhanced image.
8. Replace probabilities only in the selected uncertain boundary region.

Parameter caps are numerical stability limits, not fixed operating values.

## Input manifests

### CUBS `data/cubs_manifest.csv`
Columns: `case_id,subject_id,image,wall_mask` OR `case_id,subject_id,image,li_contour,ma_contour`; optional `pixel_spacing_mm,split`.
Contour paths currently accept `.npy` (N x 2 points), `.csv` (x,y points). The actual CUBS archive may encode contours differently. Inspect its README and adapt `src/datasets.py` if needed. Confirm x/y convention and create visual overlays before training.
Wall mask convention: region inside MA and outside LI. The loader validates nesting.

### SegThy `data/segthy_manifest.csv`
Columns: `case_id,subject_id,image,label`; optional `label_id,split,spacing_x_mm,spacing_y_mm,spacing_z_mm`.
Image and label should be 3D NIfTI volumes on the same grid. Confirm label IDs and select expert carotid structure labels, not thyroid or model-generated labels. Keep all scans from one volunteer in one split.

## Setup
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```
Create subject-level splits:
```bash
python scripts/make_splits.py --manifest data/cubs_manifest.csv --out data/cubs_split.csv
python scripts/make_splits.py --manifest data/segthy_manifest.csv --out data/segthy_split.csv
```
Train:
```bash
python train.py --manifest data/cubs_split.csv --task cubs --out runs/cubs
python train.py --manifest data/segthy_split.csv --task segthy --out runs/segthy --batch-size 1
```
Compare:
```bash
python compare.py --manifest data/cubs_split.csv --task cubs --checkpoint runs/cubs/best.pt --out runs/cubs_comparison
python compare.py --manifest data/segthy_split.csv --task segthy --checkpoint runs/segthy/best.pt --out runs/segthy_comparison
```

## Methods compared on identical test subjects
- baseline U-Net
- baseline + probability-space TV comparator
- baseline + dynamic CGBPE
- baseline + TV comparator + dynamic CGBPE

Metrics: Dice, IoU, ASSD, HD95 and surface Dice at 1 mm (spacing must be correctly supplied for mm interpretation). CUBS may report pixel distances if calibration is absent. SegThy results are carotid-structure metrics, not LIB/MAB metrics.

## Important validity rules
- Split by `subject_id`, never by image/scan.
- Use manual CUBS expert contours as ground truth; do not train/evaluate against computerized contours as if expert.
- Select one expert reference in advance or report each expert separately.
- Inspect mask overlays, label values, orientation and spacing before training.
- Do not combine CUBS and SegThy scores in one mean.
- CGBPE settings are estimated per case; do not tune them on test labels.
- Report paired per-subject comparisons, confidence intervals and ablations.

## CAIN migration
Add a CAIN adapter returning 3-class labels: 0 outside MAB, 1 wall, 2 inside LIB, plus voxel spacing. Keep the experiment runner independent of data paths. To claim Zhou reproduction, still replace the interim U-Net with the exact Voxel-FCN, implement the paper's CMF flow algorithm, and match paper preprocessing/training/evaluation. Merely swapping data is not enough.
