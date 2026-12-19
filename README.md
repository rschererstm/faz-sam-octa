# faz-sam-octa

Training-free segmentation of the foveal avascular zone (FAZ) on en face OCT angiography images with the Segment Anything Model 2.1 (SAM 2.1), guided by point prompts derived automatically from each image.

No fine-tuning, no task-specific training and no manual input are required.

## Method

1. **Prompts.** A vessel map is obtained by Gaussian smoothing (σ = 1.5 px) and Otsu thresholding, discarding components smaller than 30 px. The positive point is placed at the maximum of the distance transform of the vessel-free region, weighted by a Gaussian central prior (σ = 0.20 × image width); the distance at that point is the radius R of the largest vessel-free disc. A five-point prompt adds four points at 0.5 R from the centre.
2. **SAM 2.1.** Each prompt is applied to the original image and to its horizontally and vertically flipped versions (six prompt–view combinations), with three candidate masks per combination.
3. **Selection.** For each combination, candidates are reduced to the connected component containing the point and their holes are filled; candidates that touch the image border, cover more than 25% of the field or do not contain the point are discarded, and the one with the highest SAM score is retained.
4. **Fusion.** The six retained masks are fused pixel-wise:

| Scan | Rule |
|---|---|
| 10° DCP | ≥ 3 of 6 masks, 1-pixel dilation |
| 20° SCP and DCP | ≥ 4 of 6 masks, 2-pixel dilation |
| 10° SCP | union of the three five-point masks, 3-pixel dilation |

SAM 2.1 inference settings: Hiera-Large checkpoint, input size 1024, multimask output, score threshold 0, half precision.

## Installation

```bash
pip install -r requirements.txt
```

Download the SAM 2.1 Hiera-Large checkpoint (`sam2.1_l.pt`) from the [Ultralytics assets release](https://github.com/ultralytics/assets/releases).

## Usage

Command line, for a folder of fovea-centred en face images of one scan type:

```bash
python segment_faz.py --input images/ --output masks/ --field 10 --plexus DCP --weights sam2.1_l.pt
```

Python:

```python
import cv2
from faz_sam import FAZSegmenter

seg = FAZSegmenter("sam2.1_l.pt")          # device=0, half precision
img = cv2.imread("scan.tif")
mask = seg(img, field="10", plexus="DCP")  # boolean FAZ mask
```

`field` is `"10"` or `"20"` (scan size in degrees) and `plexus` is `"SCP"` or `"DCP"`.

## Licence

AGPL-3.0, the licence of the Ultralytics implementation used to run SAM 2.1.

## Citation

If you use this code, please cite the accompanying article (reference to be added on publication).
