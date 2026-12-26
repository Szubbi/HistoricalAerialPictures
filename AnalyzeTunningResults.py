# -*- coding: utf-8 -*-
"""
Created on Sun Mar 29 16:03:48 2026

@author: PiotrSzubert
"""

import os 
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def list_results(exp_dir):
    results = []
    
    for root, dirs, files in os.walk(exp_dir):
        for file in files:
            if file == 'results.csv':
                results.append(os.path.join(root, file))
                
    return results


def read_results(results):
    dataframes = []
    
    for exp_result in results:    
        exp_number = exp_result.split('\\')[-2]
        df = pd.read_csv(exp_result)
        df['exp_num'] = exp_number
        
        dataframes.append(df)
    
    concated = pd.concat(dataframes)
    
    return concated

def get_best_params(concated_results, numb_return = 5):
    
    # Composite score weights
    W_RECALL  = 0.1
    W_MAP50   = 0.8
    W_PREC    = 0.1
    
    concated_results = concated
    concated_results["composite_score"] = (
        W_RECALL  * concated_results["metrics/recall(M)"] +
        W_MAP50   * concated_results["metrics/mAP50(M)"] +
        W_PREC    * concated_results["metrics/precision(M)"])
    
    best_experiments = concated_results.groupby("exp_num", as_index = False).first()
    best_experiments = concated_results.sort_values("composite_score", ascending=False)[:numb_return]
    best_experiments = best_experiments['exp_num'].to_list()
    
    best_params = concated.loc[concated['exp_num'].isin(best_experiments)]     
    
    return best_params


METRICS_B = [
    "metrics/precision(B)",
    "metrics/recall(B)",
    "metrics/mAP50(B)",
    "metrics/mAP50-95(B)",
]

METRICS_M = [
    "metrics/precision(M)",
    "metrics/recall(M)",
    "metrics/mAP50(M)",
    "metrics/mAP50-95(M)",
]
    
def plot_yolo_metrics_grid(
    df,
    exp_col="experiment",
    x_col="epoch",
    metrics_left=METRICS_B,
    metrics_right=METRICS_M,
    figsize=(14, 12),
    sharex=True,
    sharey=False,
    legend=True,
    legend_kwargs=None,
    sort_x=True,
    alpha=0.95,
    linewidth=2.0,
):
    """
    Plots 8 YOLO-style metrics in a 4x2 grid:
      - Left column:  B metrics (4 rows)
      - Right column: M metrics (4 rows)

    One line per experiment (exp_col). X-axis defaults to 'epoch'.

    Parameters
    ----------
    df : pandas.DataFrame
        Input dataframe with x_col, exp_col, and metric columns.
    exp_col : str
        Column name with experiment identifier.
    x_col : str
        Column used for X axis (typically 'epoch').
    metrics_left, metrics_right : list[str]
        Metrics for left and right columns (must be same length).
    figsize : tuple
        Figure size.
    sharex, sharey : bool
        Share axes across subplots.
    legend : bool
        Whether to show a legend.
    legend_kwargs : dict
        Passed to fig.legend(...)
    sort_x : bool
        Whether to sort each experiment group by x_col before plotting.
    alpha : float
        Line alpha.
    linewidth : float
        Line width.

    Returns
    -------
    fig, axes : (matplotlib.figure.Figure, np.ndarray of Axes)
    """
    if len(metrics_left) != len(metrics_right):
        raise ValueError("metrics_left and metrics_right must have the same length (same number of rows).")

    nrows = len(metrics_left)
    ncols = 2

    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=figsize, sharex=sharex, sharey=sharey)
    if nrows == 1:
        axes = np.array([axes])  # ensure 2D-ish handling when 1 row

    # Prepare legend handling
    legend_kwargs = legend_kwargs or dict(loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.02))

    # Plot each row: left metric + right metric
    for r in range(nrows):
        for c, metric in enumerate([metrics_left[r], metrics_right[r]]):
            ax = axes[r, c]
            # Plot one line per experiment
            for exp_name, g in df.groupby(exp_col, dropna=False):
                gg = g.sort_values(x_col) if sort_x else g
                ax.plot(
                    gg[x_col].to_numpy(),
                    gg[metric].to_numpy(),
                    label=str(exp_name),
                    alpha=alpha,
                    linewidth=linewidth,
                )

            # Nice titles without the "metrics/" prefix
            title = metric.replace("metrics/", "")
            ax.set_title(title)
            ax.grid(True, which="both", linestyle="--", linewidth=0.6, alpha=0.4)

            if r == nrows - 1:
                ax.set_xlabel(x_col)

            # optional: Y label only on left column
            if c == 0:
                ax.set_ylabel("value")

    # One shared legend for the whole figure (cleaner than repeating)
    if legend:
        handles, labels = axes[0, 0].get_legend_handles_labels()
        if handles:
            fig.legend(handles, labels, **legend_kwargs)

    fig.tight_layout()
    return fig, axes  
  

if __name__ == "__main__":
    results = list_results(r'C:\Users\pzu\OneDrive - Uniwersytet Jagielloński\Badania\04_ArchiwalneZdjecia\02_DataProcessing\001_HPO_conv_Yolo26')    
    concated = read_results(results)
    
    # If your experiment column is named differently, pass exp_col="your_col"
    fig, axes = plot_yolo_metrics_grid(concated, exp_col="exp_num", x_col="epoch", legend=False)
    plt.show()
    
    best_params = get_best_params(concated)
    fig, axes = plot_yolo_metrics_grid(best_params, exp_col="exp_num", x_col="epoch", legend=False)
    plt.show()
    
    
    

