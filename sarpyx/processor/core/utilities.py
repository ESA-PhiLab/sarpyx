from pathlib import Path
import os
import shutil
from zipfile import ZipFile
import subprocess
import random
import numpy as np
import rasterio
import time
from sarpyx.processor.core._shared_utils import command_line, delProd, delete, iterNodes, unzip




def get_annotations(filepath):
    """
    Retrieves the list of annotation files from the .SAFE directory.
    """
    try:
   
        # Find all XML files in annotation folders
        annotations = []
        for root, dirs, files in os.walk(filepath):
            if "annotation" in root and "calibration" not in root and "rfi" not in root:
                for file in files:
                    if file.endswith(".xml"):
                        annotations.append(os.path.join(root, file))
        
        if not annotations:
            raise ValueError("No valid annotation files found in the .SAFE directory.")
        
        return annotations
    except Exception as e:
        raise RuntimeError(f"Failed to get annotations: {e}")


def read_annotation(annotations):
    """
    Reads the content of the first annotation file.
    """
    try:
        # Use the first annotation file found
        annotation_file = annotations[0]
        
        with open(annotation_file, 'r', encoding='utf-8') as file:
            return file.read()
    except Exception as e:
        raise RuntimeError(f"Failed to read annotation file: {e}")


def create_complex_image_from_file(i_path, q_path):
    """
    Create a complex image array from the in-phase and quadrature components files in a beam-dimap file.
    Returns complex64 (not complex128) to conserve memory.
    """
    # Read the in-phase and quadrature components using rasterio.
    with rasterio.open(i_path) as src_i:
        img_i = src_i.read(1).astype(np.float32, copy=False)
    with rasterio.open(q_path) as src_q:
        img_q = src_q.read(1).astype(np.float32, copy=False)

    # Create a complex64 image array (avoids implicit promotion to complex128)
    img_complex = np.empty(img_i.shape, dtype=np.complex64)
    img_complex.real = img_i
    img_complex.imag = img_q

    return img_complex


def get_image_shape_from_file(img_path):
    """
    Return (nRows, nCols) of an ENVI/rasterio image without loading data.
    """
    with rasterio.open(img_path) as src:
        return src.height, src.width


def randomize_subset_origins(file_path, subset_count = 500, sub_dims = 1024):
    """
    Get set of random origins for subsetting to, adjusted to image shape and desired subset dimension (square subset)
    """
    # Get image dimensions using rasterio
    with rasterio.open(file_path) as src:
        img_shape = src.shape
            
    rand_coords = np.zeros([subset_count,2])
    for i in range(subset_count):
        rand_coords[i,0] = round(random.randint(0, img_shape[1]-sub_dims))
        rand_coords[i,1] = round(random.randint(0, img_shape[0]-sub_dims))
    return rand_coords

def find_measurement_image(asset_path):
    '''Get path to a tiff image for an asset.
    
    Args:
        assetPath (str): The path to the asset directory.
        
    Returns:
        Path to the first matching tiff image in the measurement folder.
    '''
            
    tiff_files = list(Path(asset_path).glob("measurement/*.tiff"))
    if not tiff_files:
        raise FileNotFoundError(f"No .tiff files found in {asset_path}/measurement/")
    return tiff_files[0]

def create_complex_image_from_array(i_image, q_image):
    """
    Create a complex64 image array from in-phase and quadrature numpy arrays.
    """
    i = np.asarray(i_image, dtype=np.float32)
    q = np.asarray(q_image, dtype=np.float32)
    img_complex = np.empty(i.shape, dtype=np.complex64)
    img_complex.real = i
    img_complex.imag = q
    return img_complex


def check_file(file_path, max_retries=5, retry_delay=0.5):
    """
    Check for existence and completeness of input file with attempts and time delay. Returns file path.
    """
    
    for attempt in range(max_retries):
        try:
            # Check if file exists and is accessible
            if os.path.exists(file_path) and os.access(file_path, os.R_OK):
                # Additional check: ensure file isn't empty (still being written)
                if os.path.getsize(file_path) > 0:
                    # source = open(file_path, "rb")
                    return file_path
                    
            if attempt < max_retries - 1:  # Don't sleep on last attempt
                time.sleep(retry_delay)
                
        except (FileNotFoundError, PermissionError, OSError) as e:
            if attempt == max_retries - 1:  # Last attempt
                raise e
    
    raise FileNotFoundError(f"Could not access file after {max_retries} attempts: {file_path}")

