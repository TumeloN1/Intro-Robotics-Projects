# RGB-D Tabletop Instance Segmentation

RGB-D perception project for segmenting tabletop objects from color and depth images.

## What It Implements

- RANSAC plane fitting from random 3D point triples.
- Least-squares plane refinement with SVD over inlier points.
- Table removal and foreground extraction from depth geometry.
- Morphological mask cleanup and connected-component pre-segmentation.
- Custom object clustering using 3D position features, Lab color features, and DBSCAN.

## Project Structure

```text
solution.py              # Custom RGB-D segmentation pipeline
baseline.py              # RANSAC + connected-component baseline
test.py                  # Evaluation runner
config.json              # Default test configuration
utils/
  ransac_plane.py        # Plane model, RANSAC, and SVD refinement
  segmentation.py        # RGB-D segmentation helpers
  evaluation.py          # Evaluation metrics
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install numpy scipy scikit-learn matplotlib
```

## Run

The original OCID-style dataset is not committed to keep the repo lightweight. Place the expected dataset under `dataset/`, then run:

```bash
python test.py --dataset dataset/easy --config config.json
python test.py --dataset dataset/hard --config config.json --visualize --vis-dir visualizations/
```

## Implementation Notes

The core improvement over the baseline is that the custom pipeline does not rely only on connected components after table removal. It clusters candidate foreground pixels in a joint feature space built from backprojected 3D points and Lab color values, which helps separate adjacent tabletop objects.
