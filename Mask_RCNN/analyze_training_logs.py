# -*- coding: utf-8 -*-

import re 
import os
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.ticker import MaxNLocator


def read_training_logs(log_txt: str) -> dict:
    input_params_pattern = re.compile(
        r'INFO:\s*[A-Za-z0-9_]+:Starting\s+exp[A-Za-z0-9_]+\s+with\s+params:\s*\{.*?\}'
    )
    epoch_loss_pattern = re.compile(
        r'INFO:\s*[A-Za-z0-9_]+:Epoch\s+\d+,\s*Batch\s+\d+/\d+,\s*Loss:\s*[\d\.]+$',
        re.MULTILINE
    )
    validation_pattern = re.compile(
        r'INFO:\s*[A-Za-z0-9_]+:Epoch\s+\d+,\s*Validation\s*-\s*IoU:\s*[\d\.]+,\s*Dice:\s*[\d\.]+,\s*Accuracy:\s*[\d\.]+,\s*mAP:\s*[\d\.]+'
    )

    results = {
        'input_params': input_params_pattern.findall(log_txt),
        'epoch_loss': epoch_loss_pattern.findall(log_txt),
        'validation': validation_pattern.findall(log_txt)
    }
    return results



def plot_metrics(df):
    """
    Plots Loss, Dice, IoU, and Accuracy metrics over Epochs for each Experiment.

    Parameters:
    df (DataFrame): A pandas DataFrame with columns ['Experiment', 'Epoch', 'Loss', 'IoU', 'Dice', 'Acc']
    """
    # Clean column names (remove spaces and invisible characters)
    df.columns = df.columns.str.replace(r'[^\w]', '', regex=True).str.strip()
    # Ensure correct types and sorting
    df['Epoch'] = df['Epoch'].astype(int)
    df = df.sort_values(by=['Experiment', 'Epoch'])

    metrics = ['Loss', 'mAP', 'IoU', 'Acc']
    fig, axs = plt.subplots(2, 2, figsize=(14, 10))
    axs = axs.ravel()

    for i, metric in enumerate(metrics):
        for experiment in sorted(df['Experiment'].unique()):
            subset = df[df['Experiment'] == experiment].sort_values('Epoch')
            axs[i].plot(subset['Epoch'].astype(int), subset[metric].astype(float), label=experiment)
        axs[i].set_title(metric)
        axs[i].set_xlabel('Epoch')
        axs[i].set_ylabel(metric)
        axs[i].legend()
        axs[i].grid(True)
        axs[i].yaxis.set_major_locator(MaxNLocator(nbins=5))  # Reduce y-axis tick density

    plt.tight_layout()
    plt.show()



if __name__ == "__main__":
    log_dir = r"C:\Users\pzu\OneDrive - Uniwersytet Jagielloński\Badania\04_ArchiwalneZdjecia\02_DataProcessing\BW_Main_Training_20251206_122023.log"
    
    with open(log_dir) as f:
        log_txt = f.read()
    
    training_log = read_training_logs(log_txt)
    training_statistics = []
           
    loss_pattern = re.compile(
        r'INFO:\s*\(?([A-Za-z0-9_]+)\)?:Epoch\s+(\d+),\s*Batch\s+\d+/\d+,\s*Loss:\s*([\d\.]+)'        )
    valid_pattern = re.compile(
        r'INFO:\s*\(?([A-Za-z0-9_]+)\)?:Epoch\s+(\d+),\s*Validation\s*-\s*IoU:\s*([\d\.]+),\s*Dice:\s*([\d\.]+),\s*Accuracy:\s*([\d\.]+),\s*mAP:\s*([\d\.]+)'        )
    
    for loss, stat in zip(training_log['epoch_loss'], training_log['validation']):
        loss_match = loss_pattern.search(loss)
        valid_match = valid_pattern.search(stat)
    
        
        exp_id, epoch, loss_val = loss_match.groups()
        _exp_id, _epoch, iou, dice, acc, map_val = valid_match.groups()

   
        assert exp_id == _exp_id, 'Experiment do not match'
        assert epoch == _epoch, 'Epoch do not match'
        
        training_statistics.append({
            'Experiment': exp_id,
            'Epoch': epoch,
            'Loss': loss_val,
            'IoU': iou,
            'Dice': dice, 
            'Acc': acc,
            'mAP': map_val})
           
    training_df = pd.DataFrame(training_statistics)
    plot_metrics(training_df)
        

       
    