from os import path as osp

import numpy as np
import torch
from torch.nn import functional as F
from tqdm import tqdm

from basicsr.metrics import calculate_metric
from basicsr.utils import imwrite, tensor2img
from basicsr.utils.registry import MODEL_REGISTRY
from .sr_model import SRModel


@MODEL_REGISTRY.register()
class PhysicalSRModel(SRModel):
    """Generic SRModel variant with float-domain validation metrics.

    Optionally pads inputs to a window size during train/test when
    network_g.window_size is provided.
    """

    def _forward_physical(self, net, lq):
        window_size = self.opt['network_g'].get('window_size')
        scale = self.opt.get('scale', 1)

        if window_size is None:
            return net(lq)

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
        self.output = self._forward_physical(self.net_g, self.lq)

        l_total = 0
        loss_dict = {}
        if self.cri_pix:
            l_pix = self.cri_pix(self.output, self.gt)
            l_total += l_pix
            loss_dict['l_pix'] = l_pix
        if self.cri_perceptual:
            l_percep, l_style = self.cri_perceptual(self.output, self.gt)
            if l_percep is not None:
                l_total += l_percep
                loss_dict['l_percep'] = l_percep
            if l_style is not None:
                l_total += l_style
                loss_dict['l_style'] = l_style

        l_total.backward()
        self.optimizer_g.step()
        self.log_dict = self.reduce_loss_dict(loss_dict)

        if self.ema_decay > 0:
            self.model_ema(decay=self.ema_decay)

    def test(self):
        if hasattr(self, 'net_g_ema'):
            self.net_g_ema.eval()
            with torch.no_grad():
                self.output = self._forward_physical(self.net_g_ema, self.lq)
        else:
            self.net_g.eval()
            with torch.no_grad():
                self.output = self._forward_physical(self.net_g, self.lq)
            self.net_g.train()

    def nondist_validation(self, dataloader, current_iter, tb_logger, save_img):
        dataset_name = dataloader.dataset.opt['name']
        with_metrics = self.opt['val'].get('metrics') is not None
        use_pbar = self.opt['val'].get('pbar', False)

        if with_metrics:
            if not hasattr(self, 'metric_results'):
                self.metric_results = {metric: 0 for metric in self.opt['val']['metrics'].keys()}
            self._initialize_best_metric_results(dataset_name)
            self.metric_results = {metric: 0 for metric in self.metric_results}

        metric_data = {}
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
                    self.metric_results[name] += calculate_metric(metric_data, opt_)

            if use_pbar:
                pbar.update(1)
                pbar.set_description(f'Test {img_name}')

        if use_pbar:
            pbar.close()

        if with_metrics:
            for metric in self.metric_results.keys():
                self.metric_results[metric] /= (idx + 1)
                self._update_best_metric_result(dataset_name, metric, self.metric_results[metric], current_iter)

            self._log_validation_metric_values(current_iter, dataset_name, tb_logger)
