import numpy as np
import torch
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

def calculate_tta_uncertainty(predictor, input_data, num_augmentations=10):
    predictions = []
    
    for i in range(num_augmentations):
        augmented = apply_augmentation(input_data, i)
        pred = predictor.predict_from_files([[augmented]], save_probabilities=False)[0]
        predictions.append(pred)
    
    predictions = np.array(predictions)
    mean_pred = np.mean(predictions, axis=0)
    std_pred = np.std(predictions, axis=0)
    
    overall_uncertainty = np.mean(std_pred)
    
    tumor_mask = mean_pred > 0
    tumor_boundary = get_boundary_mask(tumor_mask)
    tumor_uncertainty = np.mean(std_pred[tumor_mask]) if np.any(tumor_mask) else 0
    boundary_uncertainty = np.mean(std_pred[tumor_boundary]) if np.any(tumor_boundary) else 0
    
    return {
        'overall': overall_uncertainty,
        'tumor': tumor_uncertainty,
        'boundary': boundary_uncertainty,
        'predictions': predictions,
        'mean': mean_pred,
        'std': std_pred
    }

def apply_augmentation(data, aug_idx):
    if aug_idx == 0:
        return data
    elif aug_idx == 1:
        return np.flip(data, axis=-1)
    elif aug_idx == 2:
        return np.flip(data, axis=-2)
    elif aug_idx == 3:
        return np.flip(data, axis=-3)
    elif aug_idx == 4:
        return np.rot90(data, k=1, axes=(-2, -1))
    elif aug_idx == 5:
        return np.rot90(data, k=2, axes=(-2, -1))
    elif aug_idx == 6:
        return np.rot90(data, k=3, axes=(-2, -1))
    elif aug_idx == 7:
        noise = np.random.normal(0, 0.01, data.shape)
        return data + noise
    elif aug_idx == 8:
        scale = np.random.uniform(0.95, 1.05)
        return data * scale
    else:
        shift = np.random.uniform(-0.05, 0.05)
        return data + shift

def get_boundary_mask(mask, thickness=2):
    from scipy import ndimage
    eroded = ndimage.binary_erosion(mask, iterations=thickness)
    boundary = mask & ~eroded
    return boundary

def analyze_organ_uncertainties(results_dict):
    organ_stats = {}
    
    for organ in ['brain', 'kidney', 'liver']:
        uncertainties = results_dict[organ]
        organ_stats[organ] = {
            'overall': np.mean([u['overall'] for u in uncertainties]),
            'overall_std': np.std([u['overall'] for u in uncertainties]),
            'tumor': np.mean([u['boundary'] for u in uncertainties]),
            'tumor_std': np.std([u['boundary'] for u in uncertainties])
        }
    
    return organ_stats

def calculate_correlation(uncertainties, dice_scores):
    from scipy.stats import pearsonr
    overall_unc = [u['overall'] for u in uncertainties]
    correlation, p_value = pearsonr(overall_unc, dice_scores)
    return correlation, p_value