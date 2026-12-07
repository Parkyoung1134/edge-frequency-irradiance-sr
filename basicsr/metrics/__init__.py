from copy import deepcopy

from basicsr.utils.registry import METRIC_REGISTRY
from .niqe import calculate_niqe
from .physical_metrics import (calculate_mae_norm, calculate_mae_physical, calculate_mse_norm,
                               calculate_mae_physical_norm, calculate_mse_physical, calculate_mse_physical_norm,
                               calculate_masked_mae_norm, calculate_masked_mse_norm, calculate_masked_psnr_norm,
                               calculate_masked_rmse_norm, calculate_masked_ssim_norm, calculate_psnr_norm, calculate_rmse_norm, calculate_rmse_physical,
                               calculate_rmse_physical_norm, calculate_ssim_norm)
from .psnr_ssim import calculate_psnr, calculate_ssim

__all__ = [
    'calculate_psnr',
    'calculate_ssim',
    'calculate_niqe',
    'calculate_psnr_norm',
    'calculate_ssim_norm',
    'calculate_mse_norm',
    'calculate_rmse_norm',
    'calculate_mae_norm',
    'calculate_mse_physical',
    'calculate_rmse_physical',
    'calculate_mae_physical',
    'calculate_mse_physical_norm',
    'calculate_rmse_physical_norm',
    'calculate_mae_physical_norm',
    'calculate_masked_psnr_norm',
    'calculate_masked_rmse_norm',
    'calculate_masked_mae_norm',
    'calculate_masked_ssim_norm',
    'calculate_masked_mse_norm',
]


def calculate_metric(data, opt):
    """Calculate metric from data and options.

    Args:
        opt (dict): Configuration. It must contain:
            type (str): Model type.
    """
    opt = deepcopy(opt)
    metric_type = opt.pop('type')
    metric = METRIC_REGISTRY.get(metric_type)(**data, **opt)
    return metric
