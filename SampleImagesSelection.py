# -*- coding: utf-8 -*-

'''
Select 6 images representing different combination of images statistics
'''

import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import random
import os

from util import load_sqllite_dataframe
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from ImageConverter import ImageConverter

log_dir = r'C:\Users\pzu\Documents\01_Projekty\03_HistoricalAerial\training_logs'
rgb_dir = r'C:\Users\pzu\Documents\01_Projekty\03_HistoricalAerial\03_SampleRGB'
bw_dir = r'C:\Users\pzu\Documents\01_Projekty\03_HistoricalAerial\01_SampleBW'
out_dir = r'C:\Users\pzu\Documents\01_Projekty\03_HistoricalAerial\04_processed'

# load data
db_dir = r"C:\Users\pzu\OneDrive - Uniwersytet Jagielloński\Badania\04_ArchiwalneZdjecia\02_DataProcessing\Data.gpkg"
images_stats_df = load_sqllite_dataframe(db_dir, 'img_BlurSharpTable_04')

# scale data
scaler = StandardScaler()
scaler.set_output(transform='pandas')
stats_scalled = scaler.fit_transform(images_stats_df.loc[:, ["blur", "noise", "contrast"]])

images_stats_df['blur_std'] = stats_scalled['blur']
images_stats_df['noise_std'] = stats_scalled['noise']
images_stats_df['contrast_std'] = stats_scalled['contrast']

# assign classes
kmeans = KMeans(
    n_clusters=5,
    n_init=20,
    random_state=42)
images_stats_df['class'] = kmeans.fit_predict(
    images_stats_df.loc[:, ["blur_std", "noise_std", "contrast_std"]])

# display
def plot_feature_matrix(df, features=("blur", "noise", "contrast"),
                        label_col="class"):
    fig, axes = plt.subplots(3, 3, figsize=(9, 9), sharex="col", sharey="row")

    for i, y in enumerate(features):
        for j, x in enumerate(features):
            ax = axes[i, j]
            sc = ax.scatter(
                df[x],
                df[y],
                c=df[label_col],
                cmap="tab10",
                s=10
            )

            if i == 2:
                ax.set_xlabel(x)
            if j == 0:
                ax.set_ylabel(y)

    plt.tight_layout()
    plt.show()


plot_feature_matrix(images_stats_df)

# choose randomly image from each category 
selected = []

for cat in set(images_stats_df['class'].to_list()):
    filtrated = images_stats_df[images_stats_df['class'] == cat]
    selected_img = random.choice(filtrated['name'].to_list())
    selected.append(selected_img)
    print(selected_img)


###############################################################################
for img_trg in os.listdir(bw_dir)[1:]:
    for src_img in os.listdir(rgb_dir):
        if img_trg.split('_')[-1] == src_img.split('_')[-1]:
            if img_trg.endswith('.tif') and src_img.endswith('.tif'):
                print(f'--------- Converting {img_trg} ---------------')
                
                # with histagram
                IC = ImageConverter(
                    os.path.join(rgb_dir, src_img), 
                    log_dir)
                IC.meassure_trg_img(
                    os.path.join(bw_dir, img_trg))
                IC.find_convertion_values(45, 0.35, True)
                IC.convert_image()
                conv_img, transform = IC.save(
                    os.path.join(out_dir, f'{img_trg}_hist.tif'))
                
                # without histagram
                IC = ImageConverter(
                    os.path.join(rgb_dir, src_img), 
                    log_dir)
                IC.meassure_trg_img(
                    os.path.join(bw_dir, img_trg))
                IC.find_convertion_values(45, 0.35, False)
                IC.convert_image()
                conv_img, transform = IC.save(
                    os.path.join(out_dir, f'{img_trg}_no_hist.tif'))