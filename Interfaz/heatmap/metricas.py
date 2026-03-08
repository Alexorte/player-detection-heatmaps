from scipy.stats import pearsonr, wasserstein_distance
import numpy as np

def heatmaps_comparison(heatmap_real, heatmap_video):

    # Normalizar
    heatmap_real /= heatmap_real.max()
    heatmap_video /= heatmap_video.max()

    # Correlation
    corr, _ = pearsonr(heatmap_real.flatten(), heatmap_video.flatten())

    # MSE
    mse = np.mean((heatmap_real - heatmap_video) ** 2)

    # EMD
    emd = wasserstein_distance(heatmap_real.flatten(), heatmap_video.flatten())

    # IoU
    th = 0.6
    bin_real = heatmap_real > th
    bin_video = heatmap_video > th

    intersection = np.logical_and(bin_real, bin_video).sum()
    union = np.logical_or(bin_real, bin_video).sum()
    iou = intersection / union if union > 0 else 0

    return {"pearson": corr, "mse": mse, "emd": emd, "iou": iou}