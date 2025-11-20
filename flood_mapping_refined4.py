import rasterio
import numpy as np
import cv2
from scipy.ndimage import gaussian_filter
from matplotlib import pyplot as plt
import os
from skimage.morphology import remove_small_objects

# Input images (absolute paths with correct en dash)
base_path = "C:/Project/Computer_vision/Polar_sar_mapper"
vv_images = [
    os.path.join(base_path, "2023-09-12-00_00_2023-09-12-23_59_Sentinel-1_IW_VV+VH_VV_(Raw).tiff"),
    os.path.join(base_path, "2023-09-12-00_00_2023-09-12-23_59_Sentinel-1_IW_VV+VH_VV_-_linear_gamma0_–_orthorectified.tiff")
]
vh_image = os.path.join(base_path, "2023-09-12-00_00_2023-09-12-23_59_Sentinel-1_IW_VV+VH_VH_-_linear_gamma0_–_orthorectified.tiff")

# Output directory
output_dir = os.path.join(base_path, "flood_maps_refined")
os.makedirs(output_dir, exist_ok=True)

# Color palette (RGB)
COLOR_WATER = [0, 0, 255]  # Blue
COLOR_VEGETATION = [0, 255, 0]  # Green
COLOR_URBAN = [255, 0, 0]  # Red
COLOR_BACKGROUND = [0, 0, 0]  # Black

def lee_filter(img, size=9):
    """Apply Lee filter to reduce speckle noise."""
    img_mean = gaussian_filter(img, (size, size))
    img_sqr = img ** 2
    img_mean_sqr = gaussian_filter(img_sqr, (size, size))
    img_variance = img_mean_sqr - img_mean ** 2
    overall_variance = np.var(img)
    img_weights = img_variance / (img_variance + overall_variance)
    return img_mean + img_weights * (img - img_mean)

def calibrate_raw_image(img):
    """Convert raw SAR data to dB scale."""
    return 10 * np.log10(img + 1e-10)

def preprocess_image(img, is_raw=False, is_orthorectified=False):
    """Preprocess image with noise reduction and normalization."""
    if is_raw:
        img = calibrate_raw_image(img)
    img_filtered = lee_filter(img)
    # Increased Gaussian blur for noise reduction
    img_blurred = cv2.GaussianBlur(img_filtered, (7, 7), 0)
    img_norm = cv2.normalize(img_blurred, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if is_orthorectified:
        # Adjusted CLAHE for orthorectified data
        clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
        img_norm = clahe.apply(img_norm)
    return img_norm

def detect_flood(img):
    """Detect water using thresholding and edge refinement."""
    _, water_mask = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    edges = cv2.Canny(img, 50, 150)
    kernel = np.ones((5, 5), np.uint8)
    water_mask = cv2.morphologyEx(water_mask, cv2.MORPH_CLOSE, kernel)
    water_mask[edges == 255] = 255  # Refine with edges
    return water_mask

def segment_land(vv_img, vh_img, is_orthorectified=False):
    """Segment vegetation and urban using VV and VH bands."""
    vegetation_mask = np.zeros_like(vv_img, dtype=np.uint8)
    urban_mask = np.zeros_like(vv_img, dtype=np.uint8)
    
    # Rule-based classification
    vh_norm = cv2.normalize(vh_img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    non_water_mask = (vv_img > 0)  # Assuming water is already masked
    
    # Compute VV/VH ratio for urban detection
    vv_vh_ratio = np.divide(vv_img, vh_img, out=np.zeros_like(vv_img, dtype=float), where=vh_img != 0)
    
    if is_orthorectified:
        # Adjusted thresholds for orthorectified data
        vegetation_threshold = np.percentile(vh_norm[non_water_mask], 55)
        urban_threshold_vv = np.percentile(vv_img[non_water_mask], 70)
        urban_threshold_vh = np.percentile(vh_norm[non_water_mask], 70)
        ratio_threshold = np.percentile(vv_vh_ratio[non_water_mask], 80)
    else:
        # Adjusted thresholds for raw data
        vegetation_threshold = np.percentile(vh_norm[non_water_mask], 50)  # Lowered to 50th percentile
        urban_threshold_vv = np.percentile(vv_img[non_water_mask], 75)  # Increased to 75th percentile
        urban_threshold_vh = np.percentile(vh_norm[non_water_mask], 75)  # Increased to 75th percentile
        ratio_threshold = np.percentile(vv_vh_ratio[non_water_mask], 80)
    
    # Vegetation: High VH (volume scattering)
    vegetation_mask[non_water_mask & (vh_norm > vegetation_threshold)] = 255
    
    # Urban: High VV, high VH, and high VV/VH ratio (double-bounce scattering)
    urban_mask[non_water_mask & (vv_img > urban_threshold_vv) & (vh_img > urban_threshold_vh) & (vv_vh_ratio > ratio_threshold)] = 255
    
    # Remove small noise patches
    vegetation_mask = remove_small_objects(vegetation_mask.astype(bool), min_size=60).astype(np.uint8) * 255  # Adjusted to 60
    urban_mask = remove_small_objects(urban_mask.astype(bool), min_size=60).astype(np.uint8) * 255  # Adjusted to 60
    
    return vegetation_mask, urban_mask

def colorize_image(water_mask, vegetation_mask, urban_mask, height, width):
    """Apply color palette to segmented regions."""
    colorized = np.zeros((height, width, 3), dtype=np.uint8)
    colorized[water_mask == 255] = COLOR_WATER
    colorized[vegetation_mask == 255] = COLOR_VEGETATION
    colorized[urban_mask == 255] = COLOR_URBAN
    colorized[(colorized.sum(axis=2) == 0)] = COLOR_BACKGROUND
    return colorized

def calculate_flooded_area(water_mask, transform):
    """Calculate flooded area in square kilometers."""
    pixel_area = abs(transform[0] * transform[4]) / 1_000_000  # Convert to km²
    flooded_pixels = np.sum(water_mask == 255)
    return flooded_pixels * pixel_area

def process_image(vv_path, vh_path, output_dir):
    """Process a single VV image with VH for land segmentation."""
    base_name = os.path.splitext(os.path.basename(vv_path))[0]
    output_geotiff = os.path.join(output_dir, f"{base_name}_flood_map.tiff")
    output_png = os.path.join(output_dir, f"{base_name}_flood_map.png")
    
    try:
        with rasterio.open(vv_path) as vv_src:
            vv_img = vv_src.read(1)
            transform = vv_src.transform
            profile = vv_src.profile
        with rasterio.open(vh_path) as vh_src:
            vh_img = vh_src.read(1)
    except Exception as e:
        print(f"Error loading {vv_path} or {vh_path}: {e}")
        return
    
    # Preprocessing
    is_raw = "Raw" in vv_path
    is_orthorectified = "orthorectified" in vv_path
    vv_processed = preprocess_image(vv_img, is_raw, is_orthorectified)
    vh_processed = preprocess_image(vh_img, False, is_orthorectified)  # VH is orthorectified
    
    # Flood detection
    water_mask = detect_flood(vv_processed)
    
    # Land segmentation
    vegetation_mask, urban_mask = segment_land(vv_processed, vh_processed, is_orthorectified)
    
    # Colorization
    height, width = vv_img.shape
    colorized = colorize_image(water_mask, vegetation_mask, urban_mask, height, width)
    
    # Calculate flooded area
    flooded_area = calculate_flooded_area(water_mask, transform)
    print(f"{base_name} - Flooded area: {flooded_area:.2f} km²")
    
    # Save as GeoTIFF
    profile.update(dtype=rasterio.uint8, count=3)
    with rasterio.open(output_geotiff, 'w', **profile) as dst:
        for i in range(3):
            dst.write(colorized[:, :, i], i + 1)
    
    # Save as PNG
    plt.imsave(output_png, colorized)
    
    # Display result
    plt.figure()
    plt.imshow(colorized)
    plt.title(f"Flood Map: {base_name}")
    plt.axis('off')
    plt.show()

def main():
    """Process multiple VV images with VH data."""
    # Check if VH image exists
    if not os.path.exists(vh_image):
        print(f"Error: VH image {vh_image} not found. Please check the path.")
        return
    
    for vv_path in vv_images:
        if not os.path.exists(vv_path):
            print(f"Error: VV image {vv_path} not found. Skipping...")
            continue
        print(f"Processing {vv_path}...")
        process_image(vv_path, vh_image, output_dir)
    print("Processing complete.")

if __name__ == "__main__":
    main()