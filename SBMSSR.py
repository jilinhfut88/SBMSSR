"""
ZNCC Chromatic Aberration Correction - Python Implementation
1. Load RGB image
2. Align the Red channel to the Green channel using ZNCC matching
3. Output the color-corrected image

Dependencies: pip install opencv-python numpy
"""

import cv2
import numpy as np
import os
import glob
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import List, Tuple


# ============================================================
# SubRegion class — stores segmented sub-regions and their coordinates
# ============================================================
@dataclass
class SubRegion:
    sub_mat: np.ndarray       # sub-region image (grayscale)
    coordinate: Tuple[float, float]  # sub-region center coordinates (x, y)
    width: float = 0.0
    height: float = 0.0
    x_offset: int = 0
    y_offset: int = 0


# ============================================================
# ZNCC computation — Zero-mean Normalized Cross-Correlation
# ============================================================
def zncc_calc_by_array(mat1: np.ndarray, mat2: np.ndarray) -> float:
    """ZNCC computation using numpy arrays, equivalent to C# ZnccCalcByArrary"""
    if mat1.shape != mat2.shape:
        return -1.0

    mat1 = mat1.astype(np.float64)
    mat2 = mat2.astype(np.float64)

    data1 = mat1.flatten()
    data2 = mat2.flatten()

    mean1 = np.mean(data1)
    mean2 = np.mean(data2)

    diff1 = data1 - mean1
    diff2 = data2 - mean2

    numerator = np.sum(diff1 * diff2)
    denominator = np.sqrt(np.sum(diff1 * diff1) * np.sum(diff2 * diff2))

    if denominator == 0:
        return -1.0

    return numerator / denominator


# ============================================================
# Image segmentation — splits circular fundus region into stepped rectangular sub-regions
# ============================================================
def image_segmentation_by_steps(
    src: np.ndarray,
    i_steps: int,
    i_radius: int,
    inwards: int,
    i_x_bias: int,
    i_y_bias: int
) -> List[SubRegion]:
    """
    Segment the circular region of the image into step-arranged rectangular sub-regions.
    Corresponds to the C# imageSegmentationBySteps method.
    
    Args:
        src: Input grayscale image
        i_steps: Number of steps
        i_radius: Outer circle radius
        inwards: Inward contraction pixels
        i_x_bias: Center offset X
        i_y_bias: Center offset Y
    
    Returns:
        List of SubRegion
    """
    height_img, width_img = src.shape
    segmented_images: List[SubRegion] = []

    # Determine top blank ratio and segment height based on step count
    top_blank_ratio_map = {
        2: 1.0 / 3,
        3: 1.0 / 4,
        4: 1.0 / 6,
        5: 1.0 / 10,
    }
    d_top_blank_ratio = top_blank_ratio_map.get(i_steps, 1.0 / 3)
    d_segment_height = i_radius / (i_steps + d_top_blank_ratio)

    center_x = width_img // 2
    center_y = height_img // 2

    for i in range(i_steps):
        # Compute chord length
        d_tmp = d_segment_height * (i + 1) / (i_radius - inwards)
        if d_tmp > 1:
            d_tmp = 1
        # chord length = 2 * h / tan(asin(h/r))
        d_chord_length = 2 * d_segment_height * (i + 1) / np.tan(np.arcsin(d_tmp))

        i_seg_num_per_step = i_steps - i + 1
        d_seg_width = d_chord_length / i_seg_num_per_step - 1
        if d_seg_width < 2:
            d_seg_width = 2

        for j in range(i_seg_num_per_step):
            # ---- Upper sub-region (top half) ----
            x_start = int(center_x + i_x_bias - (-2 * j + i_seg_num_per_step) * d_seg_width / 2)
            y_start = int(center_y + i_y_bias - d_segment_height * (i + 1))
            w = int(d_seg_width)
            h = int(d_segment_height)

            # Boundary check
            x_start = max(0, x_start)
            y_start = max(0, y_start)
            w = min(w, width_img - x_start)
            h = min(h, height_img - y_start)

            if w > 0 and h > 0:
                sub_mat = src[y_start:y_start + h, x_start:x_start + w].copy()
                coord = (x_start + w / 2, y_start + h / 2)
                segmented_images.append(SubRegion(
                    sub_mat=sub_mat, coordinate=coord,
                    width=d_seg_width, height=d_segment_height,
                    x_offset=i_x_bias, y_offset=i_y_bias
                ))

            # ---- Lower sub-region (bottom half) ----
            x_start2 = int(center_x + i_x_bias - (-2 * j + i_seg_num_per_step) * d_seg_width / 2)
            y_start2 = int(center_y + i_y_bias + d_segment_height * i)
            w2 = int(d_seg_width)
            h2 = int(d_segment_height)

            x_start2 = max(0, x_start2)
            y_start2 = max(0, y_start2)
            w2 = min(w2, width_img - x_start2)
            h2 = min(h2, height_img - y_start2)

            if w2 > 0 and h2 > 0:
                sub_mat2 = src[y_start2:y_start2 + h2, x_start2:x_start2 + w2].copy()
                coord2 = (x_start2 + w2 / 2, y_start2 + h2 / 2)
                segmented_images.append(SubRegion(
                    sub_mat=sub_mat2, coordinate=coord2,
                    width=d_seg_width, height=d_segment_height,
                    x_offset=i_x_bias, y_offset=i_y_bias
                ))

    return segmented_images


# ============================================================
# Move sub-region — generates multiple offset versions within a given radius
# ============================================================
def move_sub_region(
    mat: np.ndarray,
    i_step: int,
    i_r: int,
    i_radius: int
) -> List[List[SubRegion]]:
    """
    Move within a circle of radius i_r and generate multiple segmentation results.
    Corresponds to the C# moveSubRegion method.
    """
    sub_regions_list: List[List[SubRegion]] = []
    for i in range(-i_r, i_r):
        for j in range(-i_r, i_r):
            if np.sqrt(i * i + j * j) < i_r:
                seg = image_segmentation_by_steps(mat, i_step, i_radius, i_r + 5, i, j)
                if seg:
                    sub_regions_list.append(seg)
    return sub_regions_list


# ============================================================
# Compute the best matching point for a single sub-region
# ============================================================
def calc_correlated_points_new(
    ref_sub_region: SubRegion,
    sub_regions_list: List[List[SubRegion]],
    index: int
) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """
    For a single reference sub-region, find the best ZNCC match among all offset versions.
    Corresponds to the C# calcCorrelatedPointsNew.
    
    Returns: (srcCorrelatedPoint, refCorrelatedPoint)
    """
    best_corr = -1.0
    best_idx = 0

    for j, seg_list in enumerate(sub_regions_list):
        if index >= len(seg_list):
            continue
        corr = zncc_calc_by_array(ref_sub_region.sub_mat, seg_list[index].sub_mat)
        if corr > best_corr:
            best_idx = j
            best_corr = corr

    return (sub_regions_list[best_idx][index].coordinate, ref_sub_region.coordinate)


# ============================================================
# Multi-threaded correlation matching
# ============================================================
def get_correlated_points(
    sub_regions_list: List[List[SubRegion]],
    reference_sub_regions: List[SubRegion]
) -> Tuple[List[Tuple[float, float]], List[Tuple[float, float]]]:
    """Use a thread pool to compute matching points for all sub-regions in parallel."""
    src_points: List[Tuple[float, float]] = [None] * len(reference_sub_regions)
    ref_points: List[Tuple[float, float]] = [None] * len(reference_sub_regions)

    with ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as executor:
        futures = {}
        for i, ref_sub in enumerate(reference_sub_regions):
            future = executor.submit(calc_correlated_points_new, ref_sub, sub_regions_list, i)
            futures[future] = i

        for future in as_completed(futures):
            i = futures[future]
            src_pt, ref_pt = future.result()
            src_points[i] = src_pt
            ref_points[i] = ref_pt

    return src_points, ref_points


# ============================================================
# Main workflow
# ============================================================
def zncc_color_correction(image_path: str, output_dir: str = None) -> str:
    """
    ZNCC chromatic aberration correction main function.
    
    Pipeline:
    1. Load RGB image
    2. Split into B/G/R channels
    3. Align R channel to G channel using ZNCC matching
    4. Merge channels and output the corrected image
    
    Args:
        image_path: Path to input image
        output_dir: Output directory, defaults to the input image's directory
        
    Returns:
        Path to output image
    """
    if output_dir is None:
        output_dir = os.path.dirname(image_path) or "."

    os.makedirs(output_dir, exist_ok=True)

    # 1. Load image
    print(f"[INFO] Loading image: {image_path}")
    src = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
    if src is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")
    if src.shape[2] != 3:
        raise ValueError("Input image must be a 3-channel RGB image")

    # 2. Split channels
    b, g, r = cv2.split(src)
    print(f"[INFO] Image size: {src.shape[1]}x{src.shape[0]}, Channels: {src.shape[2]}")

    # 3. Save original image
    timestamp = time.strftime("%Y-%m-%d %H-%M-%S", time.localtime())
    base_name = os.path.splitext(os.path.basename(image_path))[0]

    # 4. Gaussian blur (for feature extraction, but we directly segment the original image)
    # The C# ZNCC button does not apply Gaussian blur; it uses the raw channels

    # 5. Resize check
    resize_ratio = 1
    if src.shape[1] > 1024:
        # In C#, iResizeRatio = 1 here, effectively no scaling, multiplied by 1 later
        resize_ratio = 1
        r_resized = cv2.resize(r, (r.shape[1] // resize_ratio, r.shape[0] // resize_ratio),
                                interpolation=cv2.INTER_CUBIC)
        g_resized = cv2.resize(g, (g.shape[1] // resize_ratio, g.shape[0] // resize_ratio),
                                interpolation=cv2.INTER_CUBIC)
    else:
        r_resized = r.copy()
        g_resized = g.copy()

    # 6. Parameter settings
    i_step = 5           # Number of steps
    i_r = 10             # Search radius
    i_radius = g_resized.shape[1] // 2  # Outer circle radius = half of image width

    print(f"[INFO] Params: step={i_step}, radius={i_r}, outer radius={i_radius}")

    # 7. Start timing
    start_time = time.time()

    # 8. Generate shifted sub-regions on the Red channel
    print("[INFO] Generating shifted sub-regions (Red channel)...")
    sub_regions_list = move_sub_region(r_resized, i_step, i_r, i_radius)
    print(f"[INFO] Shifted sub-regions count: {len(sub_regions_list)}")

    # 9. Generate reference sub-regions on the Green channel
    print("[INFO] Generating reference sub-regions (Green channel)...")
    reference_sub_regions = image_segmentation_by_steps(g_resized, i_step, i_radius, i_r + 5, 0, 0)
    print(f"[INFO] Reference sub-regions count: {len(reference_sub_regions)}")

    # 10. ZNCC correlation matching
    print("[INFO] Running ZNCC matching...")
    src_points, ref_points = get_correlated_points(sub_regions_list, reference_sub_regions)

    # Filter out None values
    valid_src = []
    valid_ref = []
    for sp, rp in zip(src_points, ref_points):
        if sp is not None and rp is not None:
            valid_src.append(sp)
            valid_ref.append(rp)

    print(f"[INFO] Valid matching point pairs: {len(valid_src)}")

    if len(valid_src) < 4:
        raise RuntimeError(f"Insufficient matching points (n={len(valid_src)}), cannot compute homography")

    # 11. Scale restoration (multiply by resize_ratio)
    src_pts_array = np.array(valid_src, dtype=np.float32) * resize_ratio
    ref_pts_array = np.array(valid_ref, dtype=np.float32) * resize_ratio

    # 12. Compute homography matrix (RANSAC)
    print("[INFO] Computing homography matrix...")
    H, mask = cv2.findHomography(src_pts_array, ref_pts_array, cv2.RANSAC, ransacReprojThreshold=3)
    if H is None:
        raise RuntimeError("Homography computation failed")

    print(f"[INFO] Homography matrix:\n{H}")

    # 13. Perspective warp the Red channel
    print("[INFO] Warping Red channel...")
    r_warped = cv2.warpPerspective(r, H, (r.shape[1], r.shape[0]))

    # 14. Merge channels
    result = cv2.merge([b, g, r_warped])

    # 15. End timing
    elapsed = time.time() - start_time
    print(f"[INFO] Processing time: {elapsed:.2f} seconds")

    # 16. Save result
    output_path = os.path.join(output_dir, f"{base_name}_ZNCC_corrected.png")
    cv2.imwrite(output_path, result)
    print(f"[INFO] Result saved to: {output_path}")

    return output_path


# ============================================================
# Utility function: find images in a folder
# ============================================================
def find_images(folder: str) -> List[str]:
    """Find common image files in the given folder"""
    extensions = ['*.png', '*.jpg', '*.jpeg', '*.bmp', '*.tiff', '*.tif']
    images = []
    for ext in extensions:
        images.extend(glob.glob(os.path.join(folder, ext)))
        images.extend(glob.glob(os.path.join(folder, ext.upper())))
    return images


# ============================================================
# Entry point
# ============================================================
if __name__ == "__main__":
    import sys

    # Image path in the current project folder
    script_dir = os.path.dirname(os.path.abspath(__file__))
    input_path = os.path.join(script_dir, "test.tiff")

    if not os.path.isfile(input_path):
        print(f"[ERROR] File not found: {input_path}")
        print("[INFO] Please place test.tiff in the project folder")
        sys.exit(1)

    try:
        output = zncc_color_correction(input_path, output_dir=script_dir)
        print(f"\n[DONE] Processing complete! Output: {output}")
    except Exception as e:
        print(f"\n[FAILED] Processing failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
