# SBMSSR — ZNCC-Based Chromatic Aberration Correction for Fundus Images

This Python program performs **chromatic aberration correction** on fundus (retinal) images using **ZNCC (Zero-mean Normalized Cross-Correlation)** matching. It aligns the Red channel to the Green channel via sub-region correlation matching and perspective warping.

The algorithm was ported from a C# project:  
`FundusImageProcessing` — a fundus image processing tool for chromatic aberration correction, wide-angle stitching, and image quality assessment.

## Pipeline

1. Load a 3-channel RGB fundus image
2. Split into Blue, Green, and Red channels
3. Segment the circular fundus region into stepped rectangular **sub-regions** on both Red and Green channels
4. Generate shifted versions of Red-channel sub-regions within a small search radius
5. For each Green reference sub-region, find the best-matching Red sub-region using **ZNCC**
6. Compute a **homography matrix** (RANSAC) from matched point pairs
7. **Warp** the Red channel to align with the Green channel
8. Merge channels and output the color-corrected image

## Requirements

- Python 3.7+
- OpenCV (`opencv-python`)
- NumPy

Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

Place a 3-channel RGB image named `test.tiff` in the project folder, then run:

```bash
python SBMSSR.py
```

The corrected image will be saved as `{filename}_ZNCC_corrected.png`.

### Custom input

To modify the input image path, edit the `input_path` variable in the `__main__` block of `SBMSSR.py`.

## Parameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| `i_step` | 5 | Number of segmentation steps |
| `i_r` | 10 | Search radius (pixels) |
| `i_radius` | width / 2 | Outer circle radius |

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
