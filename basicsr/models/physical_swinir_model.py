from collections import OrderedDict
from os import path as osp

import numpy as np
import torch
from torch.nn.utils import clip_grad_norm_
from torch.nn import functional as F
from tqdm import tqdm

from basicsr.metrics import calculate_metric, calculate_masked_ssim_norm
from basicsr.utils import get_root_logger, imwrite, tensor2img
from basicsr.utils.registry import MODEL_REGISTRY
from .swinir_model import SwinIRModel


def focal_frequency_loss(pred, target, alpha=1.0):
    """Focal Frequency Loss on normalized image tensors.

    This keeps phase information by penalizing the complex FFT residual.
    The focal weight is detached as in the original FFL formulation.
    """
    pred_freq = torch.fft.rfft2(pred.float(), norm='ortho')
    target_freq = torch.fft.rfft2(target.float(), norm='ortho')
    diff = pred_freq - target_freq
    distance = diff.real.square() + diff.imag.square()
    weight = distance.detach().pow(float(alpha))
    weight = weight / (weight.amax(dim=(-2, -1), keepdim=True) + 1e-8)
    weight = weight.clamp(0.0, 1.0)
    return (weight * distance).mean()


@MODEL_REGISTRY.register()
class PhysicalSwinIRModel(SwinIRModel):
    """SwinIR variant that validates on float 0-1 arrays instead of uint8 images.

    This keeps scientific metrics in the same normalized space used by the loader.
    """

    def _forward_with_window_pad(self, net, lq):
        window_size = self.opt['network_g'].get('window_size')
        if window_size is None:
            return net(lq)
        scale = self.opt.get('scale', 1)
        _, _, h, w = lq.size()

        mod_pad_h = (window_size - h % window_size) % window_size
        mod_pad_w = (window_size - w % window_size) % window_size
        if mod_pad_h != 0 or mod_pad_w != 0:
            lq = F.pad(lq, (0, mod_pad_w, 0, mod_pad_h), 'reflect')

        output = net(lq)
        if mod_pad_h != 0 or mod_pad_w != 0:
            output = output[:, :, 0:h * scale, 0:w * scale]
        return output

    def optimize_parameters(self, current_iter):
        self.optimizer_g.zero_grad()
        self.output = self._forward_with_window_pad(self.net_g, self.lq)

        l_total = 0
        loss_dict = OrderedDict()
        if self.cri_pix:
            if hasattr(self, 'valid_mask'):
                mask = self.valid_mask
                if mask.shape[1] != self.output.shape[1]:
                    mask = mask.expand(-1, self.output.shape[1], -1, -1)
                denom = mask.sum().clamp_min(1.0)
                weight = getattr(self.cri_pix, 'loss_weight', 1.0)
                l_pix = weight * (torch.abs(self.output - self.gt) * mask).sum() / denom
            else:
                l_pix = self.cri_pix(self.output, self.gt)
            l_total += l_pix
            loss_dict['l_pix'] = l_pix

        gradient_weight = float(self.opt['train'].get('gradient_loss_weight', 0.0))
        if gradient_weight > 0:
            mask = getattr(self, 'valid_mask', torch.ones_like(self.gt))
            if mask.shape[1] != self.output.shape[1]:
                mask = mask.expand(-1, self.output.shape[1], -1, -1)
            pred_dx = self.output[..., :, 1:] - self.output[..., :, :-1]
            gt_dx = self.gt[..., :, 1:] - self.gt[..., :, :-1]
            mask_dx = mask[..., :, 1:] * mask[..., :, :-1]
            pred_dy = self.output[..., 1:, :] - self.output[..., :-1, :]
            gt_dy = self.gt[..., 1:, :] - self.gt[..., :-1, :]
            mask_dy = mask[..., 1:, :] * mask[..., :-1, :]
            dx = (torch.abs(pred_dx - gt_dx) * mask_dx).sum() / mask_dx.sum().clamp_min(1.0)
            dy = (torch.abs(pred_dy - gt_dy) * mask_dy).sum() / mask_dy.sum().clamp_min(1.0)
            l_grad = gradient_weight * 0.5 * (dx + dy)
            l_total += l_grad
            loss_dict['l_grad'] = l_grad

        frequency_weight = float(self.opt['train'].get('frequency_loss_weight', 0.0))
        if frequency_weight > 0:
            mask = getattr(self, 'valid_mask', torch.ones_like(self.gt))
            if mask.shape[1] != self.output.shape[1]:
                mask = mask.expand(-1, self.output.shape[1], -1, -1)
            residual = (self.output - self.gt) * mask
            spectrum = torch.fft.rfft2(residual, norm='ortho')
            l_freq = frequency_weight * spectrum.abs().mean()
            l_total += l_freq
            loss_dict['l_freq'] = l_freq

        ffl_weight = float(self.opt['train'].get('ffl_loss_weight', 0.0))
        if ffl_weight > 0:
            ffl_alpha = float(self.opt['train'].get('ffl_alpha', 1.0))
            ffl_warmup_iter = int(self.opt['train'].get('ffl_warmup_iter', 0) or 0)
            if ffl_warmup_iter > 0:
                active_weight = ffl_weight * min(1.0, float(current_iter) / float(ffl_warmup_iter))
            else:
                active_weight = ffl_weight
            l_ffl_raw = focal_frequency_loss(self.output, self.gt, alpha=ffl_alpha)
            l_ffl = active_weight * l_ffl_raw
            l_total += l_ffl
            loss_dict['l_ffl_raw'] = l_ffl_raw
            loss_dict['l_ffl'] = l_ffl
        if self.cri_perceptual:
            l_percep, l_style = self.cri_perceptual(self.output, self.gt)
            if l_percep is not None:
                l_total += l_percep
                loss_dict['l_percep'] = l_percep
            if l_style is not None:
                l_total += l_style
                loss_dict['l_style'] = l_style

        self.log_dict = self.reduce_loss_dict(loss_dict)
        if not torch.isfinite(l_total):
            logger = get_root_logger()
            logger.warning(f'Non-finite loss at iter {current_iter}; skip optimizer step.')
            self.optimizer_g.zero_grad(set_to_none=True)
            if hasattr(self, 'output'):
                del self.output
            del l_total
            torch.cuda.empty_cache()
            self._nan_guard_count = getattr(self, '_nan_guard_count', 0) + 1
            max_consecutive = int(self.opt['train'].get('nan_guard_max_consecutive', 0) or 0)
            if max_consecutive and self._nan_guard_count >= max_consecutive:
                raise RuntimeError(
                    f'Non-finite loss for {self._nan_guard_count} consecutive iterations; abort training.'
                )
            return

        self._nan_guard_count = 0

        l_total.backward()
        grad_clip = self.opt['train'].get('grad_clip')
        if grad_clip is not None:
            grad_norm = clip_grad_norm_(self.net_g.parameters(), float(grad_clip))
            if not torch.isfinite(grad_norm):
                logger = get_root_logger()
                logger.warning(f'Non-finite gradient norm at iter {current_iter}; skip optimizer step.')
                self.optimizer_g.zero_grad(set_to_none=True)
                if hasattr(self, 'output'):
                    del self.output
                del l_total
                torch.cuda.empty_cache()
                self._nan_guard_count = getattr(self, '_nan_guard_count', 0) + 1
                max_consecutive = int(self.opt['train'].get('nan_guard_max_consecutive', 0) or 0)
                if max_consecutive and self._nan_guard_count >= max_consecutive:
                    raise RuntimeError(
                        f'Non-finite gradient for {self._nan_guard_count} consecutive iterations; abort training.'
                    )
                return

        self.optimizer_g.step()

        if self.ema_decay > 0:
            self.model_ema(decay=self.ema_decay)

    def feed_data(self, data):
        super().feed_data(data)
        if 'valid_mask' in data:
            self.valid_mask = data['valid_mask'].to(self.device)
        elif hasattr(self, 'valid_mask'):
            del self.valid_mask

    def test(self):
        if hasattr(self, 'net_g_ema'):
            self.net_g_ema.eval()
            with torch.no_grad():
                self.output = self._forward_with_window_pad(self.net_g_ema, self.lq)
        else:
            self.net_g.eval()
            with torch.no_grad():
                self.output = self._forward_with_window_pad(self.net_g, self.lq)
            self.net_g.train()

    def nondist_validation(self, dataloader, current_iter, tb_logger, save_img):
        dataset_name = dataloader.dataset.opt['name']
        with_metrics = self.opt['val'].get('metrics') is not None
        use_pbar = self.opt['val'].get('pbar', False)
        masked_metric_types = {
            'calculate_masked_psnr_norm',
            'calculate_masked_ssim_norm',
            'calculate_masked_rmse_norm',
            'calculate_masked_mae_norm',
            'calculate_masked_mse_norm',
        }
        masked_acc = {'pixels': 0, 'sse': 0.0, 'sae': 0.0}
        regular_metric_counts = {}

        if with_metrics:
            if not hasattr(self, 'metric_results'):
                self.metric_results = {metric: 0 for metric in self.opt['val']['metrics'].keys()}
            self._initialize_best_metric_results(dataset_name)
            self.metric_results = {metric: 0 for metric in self.metric_results}
            regular_metric_counts = {metric: 0 for metric in self.metric_results}

        metric_data = dict()
        if use_pbar:
            pbar = tqdm(total=len(dataloader), unit='image')

        for idx, val_data in enumerate(dataloader):
            img_name = osp.splitext(osp.basename(val_data['lq_path'][0]))[0]
            self.feed_data(val_data)
            self.test()

            visuals = self.get_current_visuals()
            sr_img = tensor2img([visuals['result']], rgb2bgr=False, out_type=np.float32, min_max=(0, 1))
            metric_data['img'] = sr_img
            if 'gt' in visuals:
                gt_img = tensor2img([visuals['gt']], rgb2bgr=False, out_type=np.float32, min_max=(0, 1))
                metric_data['img2'] = gt_img
                del self.gt
            if hasattr(self, 'valid_mask'):
                mask_img = self.valid_mask.detach().cpu().numpy()[0, 0]
                metric_data['mask'] = mask_img
                del self.valid_mask

            del self.lq
            del self.output
            torch.cuda.empty_cache()

            if save_img:
                save_arr = np.clip(sr_img, 0.0, 1.0)
                save_arr = (save_arr * 255.0).round().astype(np.uint8)
                if self.opt['is_train']:
                    save_img_path = osp.join(
                        self.opt['path']['visualization'], img_name, f'{img_name}_{current_iter}.png'
                    )
                else:
                    if self.opt['val']['suffix']:
                        save_img_path = osp.join(
                            self.opt['path']['visualization'],
                            dataset_name,
                            f'{img_name}_{self.opt["val"]["suffix"]}.png',
                        )
                    else:
                        save_img_path = osp.join(
                            self.opt['path']['visualization'], dataset_name, f'{img_name}_{self.opt["name"]}.png'
                        )
                imwrite(save_arr, save_img_path)

            if with_metrics:
                for name, opt_ in self.opt['val']['metrics'].items():
                    if opt_['type'] in masked_metric_types:
                        if 'mask' not in metric_data:
                            raise KeyError(f'Masked validation metric {name} requires valid_mask.')
                        valid = np.asarray(metric_data['mask']).astype(bool, copy=False)
                        valid &= np.isfinite(metric_data['img']) & np.isfinite(metric_data['img2'])
                        pixels = int(valid.sum())
                        if pixels:
                            diff = np.asarray(metric_data['img'], dtype=np.float64) - np.asarray(
                                metric_data['img2'], dtype=np.float64
                            )
                            selected = diff[valid]
                            masked_acc['pixels'] += pixels
                            masked_acc['sse'] += float(np.sum(selected * selected, dtype=np.float64))
                            masked_acc['sae'] += float(np.sum(np.abs(selected), dtype=np.float64))
                            if opt_['type'] == 'calculate_masked_ssim_norm':
                                pred_adj = np.asarray(metric_data['img'], dtype=np.float64).copy()
                                gt_adj = np.asarray(metric_data['img2'], dtype=np.float64)
                                pred_adj[~valid] = gt_adj[~valid]
                                value = calculate_masked_ssim_norm(
                                    pred_adj,
                                    gt_adj,
                                    valid,
                                    data_range=opt_.get('data_range', 1.0),
                                )
                                if np.isfinite(value):
                                    self.metric_results[name] += value
                                    regular_metric_counts[name] += 1
                    else:
                        value = calculate_metric(metric_data, opt_)
                        if np.isfinite(value):
                            self.metric_results[name] += value
                            regular_metric_counts[name] += 1

            if use_pbar:
                pbar.update(1)
                pbar.set_description(f'Test {img_name}')

        if use_pbar:
            pbar.close()

        if with_metrics:
            for metric, opt_ in self.opt['val']['metrics'].items():
                metric_type = opt_['type']
                if metric_type in masked_metric_types:
                    pixels = masked_acc['pixels']
                    if pixels == 0:
                        self.metric_results[metric] = float('nan')
                    elif metric_type == 'calculate_masked_ssim_norm':
                        count = regular_metric_counts[metric]
                        self.metric_results[metric] = self.metric_results[metric] / count if count else float('nan')
                    elif metric_type == 'calculate_masked_rmse_norm':
                        self.metric_results[metric] = float(np.sqrt(masked_acc['sse'] / pixels))
                    elif metric_type == 'calculate_masked_mse_norm':
                        self.metric_results[metric] = float(masked_acc['sse'] / pixels)
                    elif metric_type == 'calculate_masked_mae_norm':
                        self.metric_results[metric] = float(masked_acc['sae'] / pixels)
                    else:
                        mse = masked_acc['sse'] / pixels
                        data_range = float(opt_.get('data_range', 1.0))
                        self.metric_results[metric] = (
                            float('inf') if mse == 0 else float(10.0 * np.log10((data_range**2) / mse))
                        )
                else:
                    count = regular_metric_counts[metric]
                    self.metric_results[metric] = (
                        self.metric_results[metric] / count if count else float('nan')
                    )
                self._update_best_metric_result(dataset_name, metric, self.metric_results[metric], current_iter)

            self._log_validation_metric_values(current_iter, dataset_name, tb_logger)
