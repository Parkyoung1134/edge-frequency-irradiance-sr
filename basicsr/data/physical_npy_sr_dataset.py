import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils import data as data

from basicsr.utils.registry import DATASET_REGISTRY


def _paired_random_crop_chw(img_gt, img_lq, gt_size, scale, valid_mask=None):
    """Paired random crop for CHW numpy arrays."""
    if gt_size % scale != 0:
        raise ValueError(f'gt_size={gt_size} must be divisible by scale={scale}.')

    _, h_lq, w_lq = img_lq.shape
    _, h_gt, w_gt = img_gt.shape
    lq_size = gt_size // scale

    if h_gt != h_lq * scale or w_gt != w_lq * scale:
        raise ValueError(
            f'Inconsistent scale relationship: GT={img_gt.shape}, LQ={img_lq.shape}, scale={scale}.'
        )
    if h_lq < lq_size or w_lq < lq_size:
        raise ValueError(
            f'LQ size {img_lq.shape} is smaller than the requested crop {lq_size}x{lq_size}.'
        )

    top = random.randint(0, h_lq - lq_size)
    left = random.randint(0, w_lq - lq_size)
    top_gt = top * scale
    left_gt = left * scale

    img_lq = img_lq[:, top:top + lq_size, left:left + lq_size]
    img_gt = img_gt[:, top_gt:top_gt + gt_size, left_gt:left_gt + gt_size]
    if valid_mask is not None:
        valid_mask = valid_mask[:, top_gt:top_gt + gt_size, left_gt:left_gt + gt_size]
    return img_gt, img_lq, valid_mask


def _augment_chw(img_gt, img_lq, use_hflip=False, use_rot=False, valid_mask=None):
    """Augment paired CHW numpy arrays."""
    if use_hflip and random.random() < 0.5:
        img_gt = np.flip(img_gt, axis=2).copy()
        img_lq = np.flip(img_lq, axis=2).copy()
        if valid_mask is not None:
            valid_mask = np.flip(valid_mask, axis=2).copy()
    if use_rot and random.random() < 0.5:
        img_gt = np.flip(img_gt, axis=1).copy()
        img_lq = np.flip(img_lq, axis=1).copy()
        if valid_mask is not None:
            valid_mask = np.flip(valid_mask, axis=1).copy()
    if use_rot and random.random() < 0.5:
        img_gt = np.transpose(img_gt, (0, 2, 1)).copy()
        img_lq = np.transpose(img_lq, (0, 2, 1)).copy()
        if valid_mask is not None:
            valid_mask = np.transpose(valid_mask, (0, 2, 1)).copy()
    return img_gt, img_lq, valid_mask


def _ensure_chw(array):
    arr = np.asarray(array, dtype=np.float32)
    if arr.ndim == 2:
        return arr[None, ...]
    if arr.ndim == 3:
        return arr
    raise ValueError(f'Expected HWC/CHW sample with 2 or 3 dims after indexing, got shape={arr.shape}')


@DATASET_REGISTRY.register()
class PhysicalNPYSRDataset(data.Dataset):
    """Paired SSRD dataset backed by NPY memmaps, with on-the-fly normalization.

    Expected split directory layout:
        split_root/
          lq.npy   # (N, C, H, W)
          gt.npy   # (N, C, sH, sW)
          time.npy # (N,)

    Example opts:
        name: ssrd_train
        type: PhysicalNPYSRDataset
        dataroot: /abs/path/.../train
        phase: train
        scale: 5
        gt_size: 255
        use_hflip: false
        use_rot: false
        normalization:
          type: minmax
          stats_file: /abs/path/.../normalization_stats.json
          min_key: shared_train_min_clipped_jm2
          max_key: shared_train_max_jm2
          clip_min: 0.0
    """

    def __init__(self, opt):
        super().__init__()
        self.opt = opt
        self.phase = opt['phase']
        self.scale = int(opt['scale'])
        self.split_root = Path(opt['dataroot'])
        self.lq = np.load(self.split_root / 'lq.npy', mmap_mode='r')
        self.gt = np.load(self.split_root / 'gt.npy', mmap_mode='r')
        self.times = np.load(self.split_root / 'time.npy', mmap_mode='r')
        mask_path = self.split_root / 'valid_mask.npy'
        self.valid_mask = np.load(mask_path, mmap_mode='r') if mask_path.exists() else None

        if len(self.lq) != len(self.gt) or len(self.lq) != len(self.times):
            raise ValueError(
                f'Inconsistent split lengths: lq={len(self.lq)}, gt={len(self.gt)}, time={len(self.times)}'
            )
        if self.valid_mask is not None and len(self.valid_mask) != len(self.gt):
            raise ValueError(f'Inconsistent mask length: mask={len(self.valid_mask)}, gt={len(self.gt)}')

        self.normalization = opt.get('normalization', {'type': 'none'})
        self.norm_type = self.normalization.get('type', 'none')
        self.norm_min = None
        self.norm_max = None
        self.clip_min = self.normalization.get('clip_min')
        self.clip_max = self.normalization.get('clip_max')
        self.clip_before_norm = bool(self.normalization.get('clip_before_norm', True))

        if self.norm_type == 'minmax':
            self.norm_min, self.norm_max = self._load_minmax()
            if self.norm_max <= self.norm_min:
                raise ValueError(f'Invalid min-max range: min={self.norm_min}, max={self.norm_max}')
        elif self.norm_type != 'none':
            raise ValueError(f'Unsupported normalization type: {self.norm_type}')

    def _load_minmax(self):
        if 'min_value' in self.normalization and 'max_value' in self.normalization:
            return float(self.normalization['min_value']), float(self.normalization['max_value'])

        stats_file = self.normalization.get('stats_file')
        if not stats_file:
            raise ValueError('Min-max normalization requires either min_value/max_value or normalization.stats_file.')

        with Path(stats_file).open('r', encoding='utf-8') as f:
            stats = json.load(f)

        min_key = self.normalization.get('min_key', 'shared_train_min_clipped_jm2')
        max_key = self.normalization.get('max_key', 'shared_train_max_jm2')
        return float(stats[min_key]), float(stats[max_key])

    def _apply_normalization(self, array):
        arr = np.asarray(array, dtype=np.float32).copy()

        if self.clip_before_norm:
            if self.clip_min is not None:
                arr = np.maximum(arr, np.float32(self.clip_min))
            if self.clip_max is not None:
                arr = np.minimum(arr, np.float32(self.clip_max))

        if self.norm_type == 'minmax':
            arr = (arr - np.float32(self.norm_min)) / np.float32(self.norm_max - self.norm_min)

        return arr

    def __getitem__(self, index):
        img_lq = _ensure_chw(self._apply_normalization(self.lq[index]))
        img_gt = _ensure_chw(self._apply_normalization(self.gt[index]))
        valid_mask = None if self.valid_mask is None else _ensure_chw(self.valid_mask[index])

        if self.phase == 'train':
            gt_size = int(self.opt['gt_size'])
            img_gt, img_lq, valid_mask = _paired_random_crop_chw(
                img_gt, img_lq, gt_size, self.scale, valid_mask=valid_mask
            )
            img_gt, img_lq, valid_mask = _augment_chw(
                img_gt,
                img_lq,
                use_hflip=self.opt.get('use_hflip', False),
                use_rot=self.opt.get('use_rot', False),
                valid_mask=valid_mask,
            )

        img_lq = torch.from_numpy(np.ascontiguousarray(img_lq)).float()
        img_gt = torch.from_numpy(np.ascontiguousarray(img_gt)).float()
        time_value = str(self.times[index])
        sample_id = f'{self.split_root.name}[{index}]'

        sample = {
            'lq': img_lq,
            'gt': img_gt,
            'lq_path': sample_id,
            'gt_path': sample_id,
            'time': time_value,
        }
        if valid_mask is not None:
            sample['valid_mask'] = torch.from_numpy(np.ascontiguousarray(valid_mask).copy()).float()
        return sample

    def __len__(self):
        return len(self.lq)
