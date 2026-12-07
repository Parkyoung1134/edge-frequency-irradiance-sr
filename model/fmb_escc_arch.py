from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn
from torch.nn import functional as F

from basicsr.archs.hit_sir_arch import HiT_SIR, SCC, window_partition, window_reverse
from basicsr.utils.registry import ARCH_REGISTRY


class FMB(nn.Module):

    def __init__(
        self,
        channels: int,
        alpha: float = 0.5,
        ms_kernels: Sequence[int] = (3,),
        cross: bool = True,
        hidden_channels: int | None = None,
        reduction: int = 4,
    ):
        super().__init__()
        if not 0.0 < alpha < 1.0:
            raise ValueError(f"fmb_alpha must be in (0, 1), got {alpha}")
        if not ms_kernels or any(kernel < 1 or kernel % 2 == 0 for kernel in ms_kernels):
            raise ValueError(f"fmb_ms_kernels must contain positive odd values, got {ms_kernels}")
        mixing_channels = channels if hidden_channels is None else int(hidden_channels)
        if mixing_channels < 2:
            raise ValueError(f"fmb_hidden_channels must be at least 2, got {mixing_channels}")

        low_channels = max(1, min(mixing_channels - 1, round(alpha * mixing_channels)))
        high_channels = mixing_channels - low_channels
        self.channels = channels
        self.hidden_channels = mixing_channels
        self.high_channels = high_channels
        self.low_channels = low_channels
        self.cross = cross
        self.reduce = (
            nn.Conv2d(channels, mixing_channels, 1)
            if mixing_channels != channels
            else nn.Identity()
        )
        self.high_branches = nn.ModuleList(
            nn.Conv2d(
                high_channels,
                high_channels,
                kernel,
                padding=kernel // 2,
                groups=high_channels,
            )
            for kernel in ms_kernels
        )
        self.low_branch = nn.Conv2d(low_channels, low_channels, 3, padding=1)
        self.high_to_high = nn.Conv2d(high_channels, high_channels, 1)
        self.low_to_low = nn.Conv2d(low_channels, low_channels, 1)
        if cross:
            self.low_to_high = nn.Conv2d(low_channels, high_channels, 1)
            self.high_to_low = nn.Conv2d(high_channels, low_channels, 1)

        gate_hidden = max(mixing_channels // reduction, 8)
        self.branch_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(mixing_channels, gate_hidden, 1),
            nn.GELU(),
            nn.Conv2d(gate_hidden, 2, 1),
            nn.Sigmoid(),
        )
        self.fuse = nn.Conv2d(mixing_channels, channels, 1)
        nn.init.zeros_(self.fuse.weight)
        nn.init.zeros_(self.fuse.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        height, width = x.shape[-2:]
        mixed = self.reduce(x)
        high, low_full = torch.split(
            mixed,
            (self.high_channels, self.low_channels),
            dim=1,
        )
        low = F.avg_pool2d(low_full, kernel_size=2, stride=2, ceil_mode=True)
        high = sum(branch(high) for branch in self.high_branches) / len(self.high_branches)
        low = self.low_branch(low)

        high_out = self.high_to_high(high)
        low_out = self.low_to_low(low)
        if self.cross:
            high_out = high_out + F.interpolate(
                self.low_to_high(low),
                size=(height, width),
                mode="bilinear",
                align_corners=False,
            )
            low_out = low_out + self.high_to_low(
                F.adaptive_avg_pool2d(high, output_size=low.shape[-2:])
            )

        low_up = F.interpolate(low_out, size=(height, width), mode="bilinear", align_corners=False)
        gates = self.branch_gate(torch.cat((high_out, low_up), dim=1))
        fused = torch.cat((gates[:, 0:1] * high_out, gates[:, 1:2] * low_up), dim=1)
        return self.fuse(fused)
class ESCC(SCC):

    def __init__(
        self,
        dim: int,
        base_win_size: tuple[int, int],
        window_size: tuple[int, int],
        num_heads: int,
        value_drop: float = 0.0,
        proj_drop: float = 0.0,
        relu2_spatial: bool = True,
    ):
        super().__init__(
            dim,
            base_win_size=base_win_size,
            window_size=window_size,
            num_heads=num_heads,
            value_drop=value_drop,
            proj_drop=proj_drop,
        )
        self.relu2_spatial = relu2_spatial
        self.lambda_e = nn.Parameter(torch.zeros(1))
        half_dim = dim // 2
        sobel_x = torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]
        ).view(1, 1, 3, 3)
        sobel_y = torch.tensor(
            [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]
        ).view(1, 1, 3, 3)
        self.register_buffer("sobel_x", sobel_x.repeat(half_dim, 1, 1, 1), persistent=False)
        self.register_buffer("sobel_y", sobel_y.repeat(half_dim, 1, 1, 1), persistent=False)

    @classmethod
    def from_scc(cls, scc: SCC, relu2_spatial: bool = True) -> "ESCC":
        module = cls(
            scc.dim,
            base_win_size=scc.base_win_size,
            window_size=scc.window_size,
            num_heads=scc.num_heads,
            value_drop=scc.value_drop.p,
            proj_drop=scc.proj_drop.p,
            relu2_spatial=relu2_spatial,
        )
        compatible = {
            key: value
            for key, value in scc.state_dict().items()
            if key in module.state_dict() and module.state_dict()[key].shape == value.shape
        }
        module.load_state_dict(compatible, strict=False)
        return module

    def inject_edges(self, v_map: torch.Tensor) -> torch.Tensor:
        feature = v_map.permute(0, 3, 1, 2).contiguous()
        gx = F.conv2d(feature, self.sobel_x, padding=1, groups=feature.shape[1])
        gy = F.conv2d(feature, self.sobel_y, padding=1, groups=feature.shape[1])
        edge = 0.5 * (gx + gy)
        return (feature + self.lambda_e * edge).permute(0, 2, 3, 1).contiguous()

    def spatial_self_correlation(self, q, v):
        B, num_head, L, C = q.shape
        v = self.spatial_linear_projection(v)
        corr_map = (q @ v.transpose(-2, -1)) / self.scale

        position_bias_h = torch.arange(1 - self.H_sp, self.H_sp, device=v.device)
        position_bias_w = torch.arange(1 - self.W_sp, self.W_sp, device=v.device)
        biases = torch.stack(torch.meshgrid([position_bias_h, position_bias_w]))
        rpe_biases = biases.flatten(1).transpose(0, 1).contiguous().float()
        pos = self.pos(rpe_biases)

        coords_h = torch.arange(self.H_sp, device=v.device)
        coords_w = torch.arange(self.W_sp, device=v.device)
        coords = torch.stack(torch.meshgrid([coords_h, coords_w]))
        coords_flatten = torch.flatten(coords, 1)
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += self.H_sp - 1
        relative_coords[:, :, 1] += self.W_sp - 1
        relative_coords[:, :, 0] *= 2 * self.W_sp - 1
        relative_position_index = relative_coords.sum(-1)
        relative_position_bias = pos[relative_position_index.view(-1)].view(
            self.window_size[0] * self.window_size[1],
            self.base_win_size[0],
            self.window_size[0] // self.base_win_size[0],
            self.base_win_size[1],
            self.window_size[1] // self.base_win_size[1],
            -1,
        )
        relative_position_bias = relative_position_bias.permute(0, 1, 3, 5, 2, 4).contiguous().view(
            self.window_size[0] * self.window_size[1],
            self.base_win_size[0] * self.base_win_size[1],
            self.num_heads,
            -1,
        ).mean(-1)
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
        corr_map = corr_map + relative_position_bias.unsqueeze(0)
        if self.relu2_spatial:
            corr_map = F.relu(corr_map).pow(2)

        v_drop = self.value_drop(v)
        x = (corr_map @ v_drop).permute(0, 2, 1, 3).contiguous().view(B, L, -1)
        return x

    def forward(self, x):
        xB, xH, xW, xC = x.shape
        qv = self.qv(x.view(xB, -1, xC), (xH, xW)).view(xB, xH, xW, xC)
        q_map, v_map = torch.split(qv, xC // 2, dim=-1)
        v_map = self.inject_edges(v_map)
        qv = torch.cat((q_map, v_map), dim=-1)

        qv = window_partition(qv, self.window_size)
        qv = qv.view(-1, self.window_size[0] * self.window_size[1], xC)

        B, L, C = qv.shape
        qv = qv.view(B, L, 2, self.num_heads, C // (2 * self.num_heads)).permute(
            2, 0, 3, 1, 4
        ).contiguous()
        q, v = qv[0], qv[1]

        x_spatial = self.spatial_self_correlation(q, v)
        x_spatial = x_spatial.view(-1, self.window_size[0], self.window_size[1], C // 2)
        x_spatial = window_reverse(x_spatial, (self.window_size[0], self.window_size[1]), xH, xW)

        x_channel = self.channel_self_correlation(q, v)
        x_channel = x_channel.view(-1, self.window_size[0], self.window_size[1], C // 2)
        x_channel = window_reverse(x_channel, (self.window_size[0], self.window_size[1]), xH, xW)

        x = torch.cat([x_spatial, x_channel], -1)
        x = self.proj_drop(self.proj(x))
        return x
@ARCH_REGISTRY.register()
class FMBESCCNet(HiT_SIR):

    def __init__(self, use_fmb=True, fmb_placement="addon", fmb_variant="light_v3",
                 fmb_alpha=0.5, fmb_ms_kernels=(3,), fmb_cross=True,
                 use_escc=True, escc_relu2_spatial=True, **kwargs):
        if not (use_fmb and use_escc):
            raise ValueError("This implementation requires FMB and ESCC")
        if fmb_placement != "addon" or fmb_variant != "light_v3":
            raise ValueError("Expected the light_v3 FMB addon")
        super().__init__(**kwargs)
        blocks = [block for layer in self.layers for block in layer.residual_group.blocks]
        for block in blocks:
            block.correlation = ESCC.from_scc(
                block.correlation, relu2_spatial=escc_relu2_spatial
            )
        self.fmb_norms = nn.ModuleList(nn.LayerNorm(self.embed_dim) for _ in blocks)
        self.fmb_blocks = nn.ModuleList(
            FMB(
                self.embed_dim, alpha=fmb_alpha, ms_kernels=tuple(fmb_ms_kernels),
                cross=fmb_cross
            )
            for _ in blocks
        )

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x_size = (x.shape[2], x.shape[3])
        x = self.patch_embed(x)
        if self.ape:
            x = x + self.absolute_pos_embed
        x = self.pos_drop(x)

        fmb_index = 0
        for layer in self.layers:
            group_input = x
            basic_layer = layer.residual_group
            for index, block in enumerate(basic_layer.blocks):
                window_size = (basic_layer.win_hs[index], basic_layer.win_ws[index])
                x = block(x, x_size, window_size)
                normalized = self.fmb_norms[fmb_index](x)
                feature = self.patch_unembed(normalized, x_size)
                feature = self.fmb_blocks[fmb_index](feature)
                x = x + self.patch_embed(feature)
                fmb_index += 1
            if basic_layer.downsample is not None:
                x = basic_layer.downsample(x)
            x = layer.patch_embed(layer.conv(layer.patch_unembed(x, x_size))) + group_input

        x = self.norm(x)
        return self.patch_unembed(x, x_size)
