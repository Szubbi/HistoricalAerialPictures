# -*- coding: utf-8 -*-
"""
Created on Fri Jun 19 16:04:23 2026

@author: PiotrSzubert
"""

import os
import pandas as pd
import matplotlib.pyplot as plt


results_dir = r"C:\Users\pzu\OneDrive - Uniwersytet Jagielloński\Badania\04_ArchiwalneZdjecia\02_DataProcessing\models_accuracy_02.csv"
results_df = pd.read_csv(results_dir)

grouped_results_df = results_df[
    ['model', 'TP', 'FP', 'FN']
    ].groupby(['model']).sum()

grouped_results_df['precision'] = (
    grouped_results_df['TP'] / (grouped_results_df['TP'] + grouped_results_df['FP']))
grouped_results_df['recall'] = (
    grouped_results_df['TP'] / (grouped_results_df['TP'] + grouped_results_df['FN']))
grouped_results_df['f1_score'] = (
    2 * (grouped_results_df['precision'] * grouped_results_df['recall']) / (
        grouped_results_df['precision'] + grouped_results_df['recall']))
grouped_results_df['accuracy'] = (
    grouped_results_df['TP'] / (
        grouped_results_df['TP'] + grouped_results_df['FP'] + grouped_results_df['FN']))


grouped_results_df['IoU'] = results_df[
    ['model', 'IoU']
    ].groupby(['model']).median()

def rename_model(x):
    name = x.split('.')[0]
    name = name.replace('_', ' ')
    name = name.replace('-', ' ')
    
    return name

grouped_results_df['model'] = grouped_results_df.index
grouped_results_df['Model_name'] = grouped_results_df['model'].apply(rename_model)

# bar chart
grouped_results_df.to_csv('model_assesments_grouped_mask.csv')
