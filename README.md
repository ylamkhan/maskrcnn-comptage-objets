# Instance segmentation with Mask R-CNN: object counting (MATLAB)

Subject: *Segmentations d'instances avec Mask R-CNN : comptage d'objets*

## What you need
- MATLAB R2022b or newer (R2023b+ recommended)
- Deep Learning Toolbox, Computer Vision Toolbox, Image Processing Toolbox
- Add-On: **Computer Vision Toolbox Model for Mask R-CNN Instance Segmentation**
  (MATLAB > HOME > Add-Ons > search "Mask R-CNN")
- Optional: NVIDIA GPU + Parallel Computing Toolbox (needed for training in reasonable time)

## Folders
```
segments/
  matlab/     all the code (open MATLAB in this folder)
  data/       datasets (filled by download_datasets.m)
  results/    images, CSV files, trained model
```

## Run in this order (from the matlab/ folder)
| # | File | What it does | Time |
|---|------|--------------|------|
| 1 | `setup_check.m` | Checks toolboxes, Mask R-CNN model, GPU | 1 min |
| 2 | `demo_count_image.m` | Counts objects in one image with the COCO model; effect of the threshold | 1 min |
| 3 | `download_datasets.m` | Downloads Penn-Fudan (53 MB) and COCO val2017 (~1.2 GB) | 5-30 min |
| 4 | `count_folder.m` | Counts every image of a folder -> CSV + annotated images | ~1-3 s/image |
| 5 | `count_video.m` | Counts cars in a video -> annotated MP4 + count-vs-time plot | few min |
| 6 | `evaluate_coco.m` | Counting error (MAE, RMSE) of the COCO model on COCO val2017 | 10-30 min |
| 7 | `train_pennfudan.m` | Fine-tunes Mask R-CNN on Penn-Fudan pedestrians | GPU ~20-60 min |
| 8 | `evaluate_counting.m` | Compares COCO model vs fine-tuned model on the test set | 5-15 min |

Helper functions: `countObjects.m` (the counter), `showCounts.m` (drawing),
`pennFudanRead.m` / `prepare_pennfudan.m` (dataset), `matchMasks.m`,
`countingMetrics.m`, `averagePrecision.m` (metrics).

## Important
The code was written for the MATLAB API (maskrcnn, segmentObjects, trainMaskRCNN)
but was **not executed** when it was written (no MATLAB on that machine).
If a function name or option gives an error in your MATLAB version, check
`doc segmentObjects` / `doc trainMaskRCNN` - names can change slightly between releases.

Fill the result tables of the report with the numbers printed by steps 6 and 8.
