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

## Trained model (no need to retrain)
The fine-tuned model is too big for the repository (126 MB), so it is attached to the
[v1.0 release](https://github.com/ylamkhan/maskrcnn-comptage-objets/releases/tag/v1.0).
Download `maskrcnn_pennfudan.mat` and put it in `results/`, or run from the project folder:
```
gh release download v1.0 -p maskrcnn_pennfudan.mat -D results
```
Then `evaluate_counting.m` and `app_comptage.m` use it directly.

The datasets are not included (their licences do not allow reposting):
run `download_datasets.m` to get them from the official sites.

## Test window
`app_comptage.m` opens a window: choose the model, load an image, set the
threshold, click **Compter**. Masks, total and count per class are shown;
for a Penn-Fudan image the real count and the error are shown too.

## Results (test set, 30 images, 67 pedestrians)
| Model | τ | MAE | Precision | Recall | Exact count |
|---|---|---|---|---|---|
| COCO pre-trained | 0.90 | 0.97 | 68.8 % | 98.5 % | 56.7 % |
| Fine-tuned Penn-Fudan | 0.75 | 0.27 | 94.0 % | 94.0 % | 80.0 % |

All steps were run on MATLAB R2026b, CPU only (~7 s per image, 2 h 40 of training).
The full report is in `rapport_latex/main.pdf`.
