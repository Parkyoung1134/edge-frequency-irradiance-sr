import cv2
import numpy as np

from basicsr.metrics.metric_util import reorder_image
from basicsr.utils.registry import METRIC_REGISTRY


def _masked_values(img, img2, mask):
    pred = np.asarray(img, dtype=np.float64).squeeze()
    target = np.asarray(img2, dtype=np.float64).squeeze()
    valid = np.asarray(mask).squeeze() > 0.5
    valid &= np.isfinite(pred) & np.isfinite(target)
    if not np.any(valid):
        return np.empty((0,), dtype=np.float64)
    return pred[valid] - target[valid]


@METRIC_REGISTRY.register()
def calculate_masked_rmse_norm(img, img2, mask, **kwargs):
    diff = _masked_values(img, img2, mask)
    return float(np.sqrt(np.mean(diff * diff))) if diff.size else float('nan')


@METRIC_REGISTRY.register()
def calculate_masked_mae_norm(img, img2, mask, **kwargs):
    diff = _masked_values(img, img2, mask)
    return float(np.mean(np.abs(diff))) if diff.size else float('nan')


@METRIC_REGISTRY.register()
def calculate_masked_psnr_norm(img, img2, mask, data_range=1.0, **kwargs):
    diff = _masked_values(img, img2, mask)
    if not diff.size:
        return float('nan')
    mse = float(np.mean(diff * diff))
    return float('inf') if mse == 0 else float(10.0 * np.log10((data_range**2) / mse))


@METRIC_REGISTRY.register()
def calculate_masked_mse_norm(img, img2, mask, **kwargs):
    diff = _masked_values(img, img2, mask)
    return float(np.mean(diff * diff)) if diff.size else float('nan')


@METRIC_REGISTRY.register()
def calculate_masked_ssim_norm(img, img2, mask, data_range=1.0, **kwargs):
    pred = np.asarray(img, dtype=np.float64).squeeze()
    target = np.asarray(img2, dtype=np.float64).squeeze()
    valid = np.asarray(mask).squeeze() > 0.5
    valid &= np.isfinite(pred) & np.isfinite(target)
    if not np.any(valid):
        return float('nan')
    pred_adj = pred.copy()
    pred_adj[~valid] = target[~valid]
    return _ssim_float(pred_adj, target, data_range=data_range)


def _prepare_float_images(img, img2, crop_border, input_order='HWC'):
    if img.shape != img2.shape:
        raise AssertionError(f'Image shapes are different: {img.shape}, {img2.shape}.')
    if input_order not in ['HWC', 'CHW']:
        raise ValueError(f'Wrong input_order {input_order}. Supported input_orders are "HWC" and "CHW"')

    img = reorder_image(img, input_order=input_order).astype(np.float64)
    img2 = reorder_image(img2, input_order=input_order).astype(np.float64)

    if crop_border != 0:
        img = img[crop_border:-crop_border, crop_border:-crop_border, ...]
        img2 = img2[crop_border:-crop_border, crop_border:-crop_border, ...]

    return img, img2


def _denormalize_to_physical(img, min_value, max_value, unit_scale=1.0):
    img = img * (max_value - min_value) + min_value
    img = img * unit_scale
    return img


def _physical_range(min_value, max_value, unit_scale=1.0):
    return (max_value - min_value) * unit_scale


def _ssim_float(img, img2, data_range=1.0):
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    kernel = cv2.getGaussianKernel(11, 1.5)
    window = np.outer(kernel, kernel.transpose())

    mu1 = cv2.filter2D(img, -1, window)[5:-5, 5:-5]
    mu2 = cv2.filter2D(img2, -1, window)[5:-5, 5:-5]
    mu1_sq = mu1**2
    mu2_sq = mu2**2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = cv2.filter2D(img**2, -1, window)[5:-5, 5:-5] - mu1_sq
    sigma2_sq = cv2.filter2D(img2**2, -1, window)[5:-5, 5:-5] - mu2_sq
    sigma12 = cv2.filter2D(img * img2, -1, window)[5:-5, 5:-5] - mu1_mu2

    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / ((mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2))
    return float(ssim_map.mean())


@METRIC_REGISTRY.register()
def calculate_psnr_norm(img, img2, crop_border, input_order='HWC', data_range=1.0, **kwargs):
    img, img2 = _prepare_float_images(img, img2, crop_border, input_order=input_order)
    mse = np.mean((img - img2)**2)
    if mse == 0:
        return float('inf')
    return float(10.0 * np.log10((data_range**2) / mse))


@METRIC_REGISTRY.register()
def calculate_ssim_norm(img, img2, crop_border, input_order='HWC', data_range=1.0, **kwargs):
    img, img2 = _prepare_float_images(img, img2, crop_border, input_order=input_order)
    ssims = []
    for i in range(img.shape[2]):
        ssims.append(_ssim_float(img[..., i], img2[..., i], data_range=data_range))
    return float(np.mean(ssims))


@METRIC_REGISTRY.register()
def calculate_mse_norm(img, img2, crop_border, input_order='HWC', **kwargs):
    img, img2 = _prepare_float_images(img, img2, crop_border, input_order=input_order)
    return float(np.mean((img - img2)**2))


@METRIC_REGISTRY.register()
def calculate_rmse_norm(img, img2, crop_border, input_order='HWC', **kwargs):
    img, img2 = _prepare_float_images(img, img2, crop_border, input_order=input_order)
    return float(np.sqrt(np.mean((img - img2)**2)))


@METRIC_REGISTRY.register()
def calculate_mae_norm(img, img2, crop_border, input_order='HWC', **kwargs):
    img, img2 = _prepare_float_images(img, img2, crop_border, input_order=input_order)
    return float(np.mean(np.abs(img - img2)))


@METRIC_REGISTRY.register()
def calculate_mse_physical(
    img,
    img2,
    crop_border,
    input_order='HWC',
    min_value=0.0,
    max_value=1.0,
    unit_scale=1.0,
    **kwargs,
):
    img, img2 = _prepare_float_images(img, img2, crop_border, input_order=input_order)
    img = _denormalize_to_physical(img, min_value=min_value, max_value=max_value, unit_scale=unit_scale)
    img2 = _denormalize_to_physical(img2, min_value=min_value, max_value=max_value, unit_scale=unit_scale)
    return float(np.mean((img - img2)**2))


@METRIC_REGISTRY.register()
def calculate_rmse_physical(
    img,
    img2,
    crop_border,
    input_order='HWC',
    min_value=0.0,
    max_value=1.0,
    unit_scale=1.0,
    **kwargs,
):
    img, img2 = _prepare_float_images(img, img2, crop_border, input_order=input_order)
    img = _denormalize_to_physical(img, min_value=min_value, max_value=max_value, unit_scale=unit_scale)
    img2 = _denormalize_to_physical(img2, min_value=min_value, max_value=max_value, unit_scale=unit_scale)
    return float(np.sqrt(np.mean((img - img2)**2)))


@METRIC_REGISTRY.register()
def calculate_mae_physical(
    img,
    img2,
    crop_border,
    input_order='HWC',
    min_value=0.0,
    max_value=1.0,
    unit_scale=1.0,
    **kwargs,
):
    img, img2 = _prepare_float_images(img, img2, crop_border, input_order=input_order)
    img = _denormalize_to_physical(img, min_value=min_value, max_value=max_value, unit_scale=unit_scale)
    img2 = _denormalize_to_physical(img2, min_value=min_value, max_value=max_value, unit_scale=unit_scale)
    return float(np.mean(np.abs(img - img2)))


@METRIC_REGISTRY.register()
def calculate_mse_physical_norm(
    img,
    img2,
    crop_border,
    input_order='HWC',
    min_value=0.0,
    max_value=1.0,
    unit_scale=1.0,
    **kwargs,
):
    img, img2 = _prepare_float_images(img, img2, crop_border, input_order=input_order)
    img = _denormalize_to_physical(img, min_value=min_value, max_value=max_value, unit_scale=unit_scale)
    img2 = _denormalize_to_physical(img2, min_value=min_value, max_value=max_value, unit_scale=unit_scale)
    physical_range = _physical_range(min_value=min_value, max_value=max_value, unit_scale=unit_scale)
    return float(np.mean(((img - img2) / physical_range) ** 2))


@METRIC_REGISTRY.register()
def calculate_rmse_physical_norm(
    img,
    img2,
    crop_border,
    input_order='HWC',
    min_value=0.0,
    max_value=1.0,
    unit_scale=1.0,
    **kwargs,
):
    img, img2 = _prepare_float_images(img, img2, crop_border, input_order=input_order)
    img = _denormalize_to_physical(img, min_value=min_value, max_value=max_value, unit_scale=unit_scale)
    img2 = _denormalize_to_physical(img2, min_value=min_value, max_value=max_value, unit_scale=unit_scale)
    physical_range = _physical_range(min_value=min_value, max_value=max_value, unit_scale=unit_scale)
    return float(np.sqrt(np.mean(((img - img2) / physical_range) ** 2)))


@METRIC_REGISTRY.register()
def calculate_mae_physical_norm(
    img,
    img2,
    crop_border,
    input_order='HWC',
    min_value=0.0,
    max_value=1.0,
    unit_scale=1.0,
    **kwargs,
):
    img, img2 = _prepare_float_images(img, img2, crop_border, input_order=input_order)
    img = _denormalize_to_physical(img, min_value=min_value, max_value=max_value, unit_scale=unit_scale)
    img2 = _denormalize_to_physical(img2, min_value=min_value, max_value=max_value, unit_scale=unit_scale)
    physical_range = _physical_range(min_value=min_value, max_value=max_value, unit_scale=unit_scale)
    return float(np.mean(np.abs(img - img2) / physical_range))
