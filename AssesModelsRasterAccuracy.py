import rasterio
import os

from ultralytics import YOLO
from util import load_model, load_image, split_geotiff_to_patches

PATCH_SIZE = 640
OVERLAP_RATIO = 0.25

test_img_dir = r'C:\Users\pzu\Documents\01_Projekty\03_HistoricalAerial\02_TestBW\30_26667_M-34-77-B-b-1-4.tif'
yolo_model_dir = r"C:\Users\pzu\OneDrive - Uniwersytet Jagielloński\Badania\04_ArchiwalneZdjecia\02_DataProcessing\best_yolo_simulated.pt"

