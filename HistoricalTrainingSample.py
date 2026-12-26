# -*- coding: utf-8 -*-
"""
Created on Wed Jun  3 22:06:18 2026

@author: PiotrSzubert
"""

import os
import numpy as np
import geopandas as gpd

from ImageConverter import ImageConverter
from GenerateTrainingSmple import *
from util import *
from rasterio.crs import CRS
from Mask_RCNN.convert_annotations import yolo_to_mask
from PIL import Image
from random import choices
from concurrent.futures import ProcessPoolExecutor, as_completed


if __name__ == "__main__":
    PATCH_SIZE = (640, 640)

    test_db_dir = r'C:/Users/pzu/Documents/01_Projekty/03_HistoricalAerial/02_TestBW/Data.gpkg'
    train_db_dir = r'C:/Users/pzu/OneDrive - Uniwersytet Jagielloński/Badania/04_ArchiwalneZdjecia/06_OutData/01_TreningBW_Marta/02_Data.gpkg'
    test_tab = 'obszarytestoweortobw_bdot_00'
    train_tab = 'obszarytreningoweortobw_bdot_00'
    train_images_path = r'C:\Users\pzu\OneDrive - Uniwersytet Jagielloński\Badania\04_ArchiwalneZdjecia\06_OutData\01_TreningBW_Marta\01_OrtoBW'
    test_images_path = r'C:\Users\pzu\Documents\01_Projekty\03_HistoricalAerial\02_TestBW'
    out_dir = r'C:\Users\pzu\Documents\01_Projekty\03_HistoricalAerial\09_hist_dataset'

    ############################################################################
    # TRAINING DATA
    images_out_dir = os.path.join(out_dir, 'images', 'train')
    masks_out_dir = os.path.join(out_dir, 'masks', 'train')
    labels_out_dir = os.path.join(out_dir, 'labels', 'train')

    buildings_tab = gpd.read_file(train_db_dir, layer=train_tab)

    for dir in [images_out_dir, masks_out_dir, labels_out_dir]:
        os.makedirs(dir, exist_ok=True)

    for i, img in enumerate(os.listdir(train_images_path)):
        print_progress_bar(i+1, len(os.listdir(train_images_path)), prefix='Processing training images:')


        if img.endswith('.tif'):
            img_path = os.path.join(train_images_path, img)
            patches = split_geotiff_to_patches(img_path, patch_size=PATCH_SIZE[0], overlap_ratio = 0.25)

            for idx, (patch, transform) in enumerate(patches):

                out_img_path = os.path.join(images_out_dir, f'{img.replace(".tif", "")}_{idx}.png')
                out_mask_path = os.path.join(masks_out_dir, f'{img.replace(".tif", "")}_{idx}.png')
                out_label_path = os.path.join(labels_out_dir, f'{img.replace(".tif", "")}_{idx}.txt')

                patch_extent = get_raster_extent((patch, transform))
                bld_masks_gdf = gpd.clip(buildings_tab, patch_extent)
                bld_masks_gdf = bld_masks_gdf.explode(index_parts=True).reset_index(drop=True)

                # yolo labels
                yolo_label_txt = generate_yolo_labels(PATCH_SIZE[0], transform, bld_masks_gdf)
                yolo_label_txt = yolo_label_txt if yolo_label_txt else ''

                # Save patch and yolo labels
                raster_metadata = {
                    'driver': 'PNG',
                    'dtype': 'uint8', 
                    'nodata': None,
                    'height': patch.shape[0], 
                    'width': patch.shape[1], 
                    'count': 1, 
                    'crs': CRS.from_epsg(2180), 
                    'transform': transform}
                
                with rasterio.open(out_img_path, 'w', **raster_metadata) as dst:
                    dst.write(patch, 1)

                with open(out_label_path, 'w') as f:
                    f.write(yolo_label_txt)

                # generate building masks for Mask R-CNN
                yolo_to_mask(out_label_path, PATCH_SIZE, out_mask_path)
                

    ############################################################################
    # Test DATA
    images_out_dir = os.path.join(out_dir, 'images', 'test')
    masks_out_dir = os.path.join(out_dir, 'masks', 'test')
    labels_out_dir = os.path.join(out_dir, 'labels', 'test')

    buildings_tab = gpd.read_file(test_db_dir, layer=test_tab)

    for dir in [images_out_dir, masks_out_dir, labels_out_dir]:
        os.makedirs(dir, exist_ok=True)

    for i, img in enumerate(os.listdir(test_images_path)):
        print_progress_bar(i+1, len(os.listdir(test_images_path)), prefix='Processing test images:')


        if img.endswith('.tif'):
            img_path = os.path.join(test_images_path, img)
            patches = split_geotiff_to_patches(img_path, patch_size=PATCH_SIZE[0], overlap_ratio = 0.25)

            for idx, (patch, transform) in enumerate(patches):

                out_img_path = os.path.join(images_out_dir, f'{img.replace(".tif", "")}_{idx}.png')
                out_mask_path = os.path.join(masks_out_dir, f'{img.replace(".tif", "")}_{idx}.png')
                out_label_path = os.path.join(labels_out_dir, f'{img.replace(".tif", "")}_{idx}.txt')

                patch_extent = get_raster_extent((patch, transform))
                bld_masks_gdf = gpd.clip(buildings_tab, patch_extent)
                bld_masks_gdf = bld_masks_gdf.explode(index_parts=True).reset_index(drop=True)

                # yolo labels
                yolo_label_txt = generate_yolo_labels(PATCH_SIZE[0], transform, bld_masks_gdf)
                yolo_label_txt = yolo_label_txt if yolo_label_txt else ''

                # Save patch and yolo labels
                raster_metadata = {
                    'driver': 'PNG',
                    'dtype': 'uint8', 
                    'nodata': None,
                    'height': patch.shape[0], 
                    'width': patch.shape[1], 
                    'count': 1, 
                    'crs': CRS.from_epsg(2180), 
                    'transform': transform}
                
                with rasterio.open(out_img_path, 'w', **raster_metadata) as dst:
                    dst.write(patch, 1)

                with open(out_label_path, 'w') as f:
                    f.write(yolo_label_txt)

                # generate building masks for Mask R-CNN
                yolo_to_mask(out_label_path, PATCH_SIZE, out_mask_path)

    print('Training data generation completed.')
    
    
    # display samples
    split = 'train'
    def show_eight_random(out_dir, split):
        img_dir = os.path.join(out_dir, 'images', split)
        yolo_dir = os.path.join(out_dir, 'labels', split)
        mask_dir = os.path.join(out_dir, 'masks', split)
        
        imgs = [_ for _ in os.listdir(img_dir) if _.endswith('.png')]
        imgs = choices(population=imgs, k=8)
        mask_labels = imgs
        yolo_labels = [_.replace('.png', '.txt') for _ in imgs]
    
        imgs = [os.path.join(img_dir, _) for _ in imgs]  
        mask_labels = [os.path.join(mask_dir, _) for _ in mask_labels]
        yolo_labels = [os.path.join(yolo_dir, _) for _ in yolo_labels]
        
        imgs = [Image.open(_) for _ in imgs]
        mask_labels = [Image.open(_) for _ in mask_labels]
        
        display_labels(imgs, yolo_labels, mask_labels)
        
    show_eight_random(out_dir, split)
    
    


