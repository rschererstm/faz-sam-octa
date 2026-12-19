"""Segment the FAZ in a folder of en face OCT-A images.

Usage:
    python segment_faz.py --input images/ --output masks/ --field 10 --plexus DCP --weights sam2.1_l.pt
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

from faz_sam import FAZSegmenter

EXTS = {".png", ".tif", ".tiff", ".jpg", ".jpeg", ".bmp"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="folder with fovea-centred en face OCT-A images")
    ap.add_argument("--output", required=True, help="folder for the binary FAZ masks (PNG)")
    ap.add_argument("--field", choices=("10", "20"), required=True, help="scan field in degrees")
    ap.add_argument("--plexus", choices=("SCP", "DCP"), required=True, help="capillary plexus")
    ap.add_argument("--weights", default="sam2.1_l.pt", help="SAM 2.1 Hiera-Large checkpoint")
    ap.add_argument("--device", default="0", help="CUDA device index or 'cpu'")
    args = ap.parse_args()

    device = args.device if args.device == "cpu" else int(args.device)
    seg = FAZSegmenter(args.weights, device=device, half=device != "cpu")
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in Path(args.input).iterdir() if p.suffix.lower() in EXTS)
    for i, p in enumerate(files, 1):
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        mask = seg(img, args.field, args.plexus)
        cv2.imwrite(str(out / f"{p.stem}.png"), mask.astype(np.uint8) * 255)
        print(f"[{i}/{len(files)}] {p.name}: FAZ area {int(mask.sum())} px")


if __name__ == "__main__":
    main()
