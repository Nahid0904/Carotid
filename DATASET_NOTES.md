# Dataset notes

## CUBS
The 2021 Mendeley release (DOI 10.17632/fpv535fss7.1) describes the full dataset, calibration factors, manual segmentations and computerized segmentations. The 2022 technical release (DOI 10.17632/m7ndn58sv6.1) describes 500 images with three manual and seven computerized segmentations. Do not assume these releases have identical coverage.

Use one expert manual LI/MA annotation as the primary reference. Optionally evaluate separately against each expert. Confirm whether the archive's contours are stored as coordinate arrays, binary masks, or another encoding. `src/datasets.py` includes a simple CSV/NPY contour adapter, not a claim that all CUBS archives use that format.

## SegThy
The official SegThy documentation describes 3D neck ultrasound/MRI. Some ultrasound sub-datasets include manual carotid artery and jugular-vein labels. Label availability varies by sub-dataset. Confirm the label map and select expert carotid masks. These labels are artery structures, not separate LIB and MAB surfaces. No wall volume should be calculated from them.

## Later CAIN integration
Add a CAIN dataset adapter producing a 3-class target: outside MAB=0, wall=1, inside LIB=2, and voxel spacing. Replace only the data adapter for a common experiment harness, but use a separate paper-faithful model and CMF implementation for Zhou reproduction.
