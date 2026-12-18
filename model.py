"""EM-SNN with threshold-modulated LIF and Sobel-guided spike modulation."""

import torch
from torch import nn
from torch.nn import functional as F


class TimeConv2d(nn.Conv2d):
    """Share one 2D convolution over T and B."""

    def forward(self, x):
        return super().forward(x.flatten(0, 1)).unflatten(0, x.shape[:2])


class TimeBatchNorm2d(nn.BatchNorm2d):
    def forward(self, x):
        return super().forward(x.flatten(0, 1)).unflatten(0, x.shape[:2])


def expand_tensor_cumulative(counts, max_value):
    """Unfold each spike count into D binary events, in time-major order."""
    levels = torch.arange(max_value, device=counts.device).view(1, -1, 1, 1, 1, 1)
    return (counts.unsqueeze(1) > levels).to(counts.dtype).flatten(0, 1)


class SpikeCount(torch.autograd.Function):
    """Integer boundary count with the archived rectangular surrogate gradient."""

    @staticmethod
    def forward(ctx, x, depth):
        ctx.save_for_backward(x)
        ctx.depth = depth
        # Counting boundaries 1, ..., D equals floor followed by clipping.
        return x.floor().clamp_(0, depth)

    @staticmethod
    def backward(ctx, grad):
        (x,) = ctx.saved_tensors
        mask = torch.zeros_like(x, dtype=torch.bool)
        for level in range(1, ctx.depth + 1):
            mask |= (x - level).abs() < 0.5
        return grad * mask, None


class TMLIF(nn.Module):
    """Channel-wise calibration during training, fixed thresholds at evaluation."""

    def __init__(self, channels, steps, depth=4, alpha=0.6, decay=0.25):
        super().__init__()
        self.register_buffer("running_std_per_t", torch.ones(steps, channels, 1, 1))
        self.depth = depth
        self.alpha = alpha
        self.decay = decay

    def forward(self, x):
        spikes = []
        state = 0
        for t, current in enumerate(x.unbind(0)):
            membrane = current + self.decay * state if t else current
            scale = self.running_std_per_t[t]
            if self.training:
                observed = membrane.detach().std(dim=(0, 2, 3), keepdim=False)
                scale.copy_(0.9 * scale + 0.1 * observed.clamp_min(1e-3)[:, None, None])
            threshold = self.alpha * scale
            count = SpikeCount.apply(membrane / threshold, self.depth)
            if t + 1 < x.size(0):
                state = membrane - count.detach() * threshold
            spikes.append(count / self.depth)
        return torch.stack(spikes)


class Feature_Refinement_Block(nn.Module):
    def __init__(self, channel, reduction):
        super().__init__()
        self.ca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channel, channel // reduction, 1, padding=0, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(channel // reduction, channel, 1, padding=0, bias=True),
            nn.Sigmoid(),
        )
        self.sa = nn.Sequential(
            nn.Conv2d(channel, channel, 3, 1, 1),
            nn.Conv2d(channel, channel // 8, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channel // 8, channel, 3, 1, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        a = self.ca(x)
        t = self.sa(x)
        return torch.mul((1 - t), a) + torch.mul(t, x)


class OverlapPatchEmbed(nn.Module):
    def __init__(self, in_c=3, embed_dim=32, stride=1, bias=False):
        super().__init__()
        self.proj = TimeConv2d(
            in_c,
            embed_dim,
            kernel_size=3,
            stride=stride,
            padding=1,
            padding_mode="reflect",
            bias=bias,
        )

    def forward(self, x):
        return self.proj(x)


class SpikeConvNorm(nn.Module):
    def __init__(
        self,
        in_ch,
        out_ch=None,
        *,
        k=3,
        p=1,
        s=1,
        alpha: float = 1,
        D_ILIF=4,
        decay: float = 0.25,
        unfold_on_eval: bool = False,
        time_steps=1,
    ):
        super().__init__()
        out_ch = out_ch or in_ch
        self.unfold_on_eval = bool(unfold_on_eval)
        self._D = int(D_ILIF)

        self.spike = TMLIF(in_ch, time_steps, D_ILIF, alpha, decay)

        self.conv = TimeConv2d(
            in_ch, out_ch, k, s, p, padding_mode="reflect", bias=False
        )
        self.bn = TimeBatchNorm2d(num_features=out_ch, affine=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.spike(x)
        if (not self.training) and self.unfold_on_eval:
            D = self._D
            counts = torch.round(x * D)
            xb = expand_tensor_cumulative(counts, max_value=D)
            xb = self.conv(xb)

            T_D, B, C, H, W = xb.shape
            xb = xb.view(T_D // D, D, B, C, H, W).sum(dim=1) / D
            return self.bn(xb)

        x = self.conv(x)
        x = self.bn(x)
        return x


class FreqGuidedSpikeAttn(nn.Module):
    def __init__(
        self,
        channels,
        ratio=16,
        kernel_size=7,
        pool_over_time=False,
        alpha=0.6,
        time_steps=1,
    ):
        super().__init__()
        self.pool_over_time = pool_over_time

        sobel_x = torch.tensor(
            [[[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]], dtype=torch.float32
        )
        sobel_y = torch.tensor(
            [[[-1, -2, -1], [0, 0, 0], [1, 2, 1]]], dtype=torch.float32
        )
        self.register_buffer("sobel_x", sobel_x.unsqueeze(1))
        self.register_buffer("sobel_y", sobel_y.unsqueeze(1))

        hidden = max(channels // ratio, 1)
        self.channel_mlp = nn.Sequential(
            nn.Conv3d(channels, hidden, kernel_size=1, bias=False),
            nn.Conv3d(hidden, channels, kernel_size=1, bias=False),
        )
        self.gamma_c = nn.Parameter(torch.zeros(1))
        self.lambda_hf = nn.Parameter(torch.ones(1))

        pad = kernel_size // 2

        self.spatial_conv = SpikeConvNorm(
            3, 1, k=kernel_size, p=pad, alpha=alpha, time_steps=time_steps
        )
        self.gamma_s = nn.Parameter(torch.zeros(1))

    def _sobel_mag(self, x2d):
        x_gray = x2d.mean(dim=1, keepdim=True)
        x_pad = F.pad(x_gray, (1, 1, 1, 1), mode="reflect")
        gx = F.conv2d(x_pad, self.sobel_x, padding=0)
        gy = F.conv2d(x_pad, self.sobel_y, padding=0)
        return gx.abs() + gy.abs()

    def forward(self, x):
        T, B, C, H, W = x.shape
        x_btchw = x.permute(1, 0, 2, 3, 4).contiguous()
        x2d = x_btchw.view(B * T, C, H, W)

        hf_2d = self._sobel_mag(x2d)
        hf_5d = hf_2d.view(B, T, 1, H, W)
        hf_norm_2d = hf_2d / (hf_2d.mean(dim=[2, 3], keepdim=True) + 1e-6)

        x_c = x.permute(1, 2, 0, 3, 4).contiguous()
        x_hf_btchw = x_btchw * hf_5d
        x_hf = x_hf_btchw.permute(0, 2, 1, 3, 4).contiguous()

        out_size = (1, 1, 1) if self.pool_over_time else (T, 1, 1)
        gap = F.adaptive_avg_pool3d(x_c, out_size)
        if x_c.device.type == "mps":
            axes = (2, 3, 4) if self.pool_over_time else (3, 4)
            gmp = x_c.amax(dim=axes, keepdim=True)
        else:
            gmp = F.adaptive_max_pool3d(x_c, out_size)
        gap_hf = F.adaptive_avg_pool3d(x_hf, out_size)

        desc = gap + gmp + self.lambda_hf * gap_hf
        att_c = self.channel_mlp(desc)
        y_c = x_c * (1.0 + self.gamma_c * att_c)
        y = y_c.permute(2, 0, 1, 3, 4).contiguous()

        y_btchw = y.permute(1, 0, 2, 3, 4).contiguous()
        y2d = y_btchw.view(B * T, C, H, W)
        avg_map = y2d.mean(dim=1, keepdim=True)
        max_map, _ = y2d.max(dim=1, keepdim=True)

        m = torch.cat([avg_map, max_map, hf_norm_2d], dim=1)
        m_5d = m.view(B, T, 3, H, W).permute(1, 0, 2, 3, 4).contiguous()

        m_5d = self.spatial_conv(m_5d)
        m_2d = m_5d.permute(1, 0, 2, 3, 4).contiguous().view(B * T, 1, H, W)

        M = 1.0 + self.gamma_s * m_2d
        y2d = y2d * M

        y = y2d.view(B, T, C, H, W).permute(1, 0, 2, 3, 4).contiguous()
        return y


class Spiking_Residual_Block(nn.Module):
    def __init__(self, dim, alpha_ms: float, time_steps: int, spatial_alpha: float):
        super().__init__()

        self.res1 = SpikeConvNorm(dim, alpha=alpha_ms, time_steps=time_steps)
        self.res2 = SpikeConvNorm(dim, alpha=alpha_ms, time_steps=time_steps)
        self.shortcut_conv = TimeConv2d(
            dim, dim, 3, 1, 1, padding_mode="reflect", bias=False
        )
        self.shortcut_bn = TimeBatchNorm2d(num_features=dim, affine=True)
        self.attn = FreqGuidedSpikeAttn(
            channels=dim, alpha=spatial_alpha, time_steps=time_steps
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = self.res1(x)
        res = self.res2(res)
        shortcut = self.shortcut_bn(self.shortcut_conv(x))
        out = res + shortcut
        out = self.attn(out)
        return out + x


class DownSampling(nn.Module):
    def __init__(self, dim, alpha_ms: float = 1, time_steps: int = 1):
        super().__init__()
        self.down = SpikeConvNorm(
            dim, out_ch=dim * 2, k=3, p=1, s=2, alpha=alpha_ms, time_steps=time_steps
        )

    def forward(self, x):
        return self.down(x)


class UpSampling(nn.Module):
    def __init__(self, dim, alpha_ms: float = 1, time_steps: int = 1):
        super().__init__()
        self.post = SpikeConvNorm(
            in_ch=dim, out_ch=dim // 2, k=3, p=1, alpha=alpha_ms, time_steps=time_steps
        )

    def forward(self, x):
        T, B, C, H, W = x.shape
        x = x.reshape(T * B, C, H, W)
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = x.view(T, B, C, H * 2, W * 2)
        return self.post(x)


class OutputBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.refinement = Feature_Refinement_Block(channel=in_channels, reduction=8)
        self.output = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, stride=1, padding=1
        )

    def forward(self, x, short):
        x_ref = self.refinement(x.mean(0))
        return self.output(x_ref) + short.detach()


class EMSNN(nn.Module):
    """EM-SNN for RGB dehazing. Spatial dimensions must be multiples of four."""

    def __init__(
        self,
        inp_channels=3,
        out_channels=3,
        dim=32,
        en_num_blocks=(4, 4, 8),
        de_num_blocks=(2, 2),
        T=1,
        alpha_ms: float = 0.6,
        spatial_alpha: float = 2**-0.5,
    ):
        super().__init__()
        self.T = int(T)
        self.alpha_ms = float(alpha_ms)
        n1, n2, n3 = en_num_blocks
        d0, d1 = de_num_blocks

        self.patch_embed = OverlapPatchEmbed(in_c=inp_channels, embed_dim=dim)
        self.encoder_level1 = nn.Sequential(
            *[
                Spiking_Residual_Block(
                    dim=dim,
                    alpha_ms=self.alpha_ms,
                    time_steps=self.T,
                    spatial_alpha=spatial_alpha,
                )
                for _ in range(n1)
            ]
        )
        self.down1_2 = DownSampling(dim, alpha_ms=self.alpha_ms, time_steps=self.T)
        self.encoder_level2 = nn.Sequential(
            *[
                Spiking_Residual_Block(
                    dim=dim * 2,
                    alpha_ms=self.alpha_ms,
                    time_steps=self.T,
                    spatial_alpha=spatial_alpha,
                )
                for _ in range(n2)
            ]
        )
        self.down2_3 = DownSampling(dim * 2, alpha_ms=self.alpha_ms, time_steps=self.T)
        self.encoder_level3 = nn.Sequential(
            *[
                Spiking_Residual_Block(
                    dim=dim * 4,
                    alpha_ms=self.alpha_ms,
                    time_steps=self.T,
                    spatial_alpha=spatial_alpha,
                )
                for _ in range(n3)
            ]
        )
        self.reduce_cha = SpikeConvNorm(
            in_ch=dim * 4,
            out_ch=dim * 2,
            k=1,
            p=0,
            s=1,
            alpha=self.alpha_ms,
            time_steps=self.T,
        )
        self.up3_2 = UpSampling(dim * 4, alpha_ms=self.alpha_ms, time_steps=self.T)
        self.decoder_level2 = nn.Sequential(
            *[
                Spiking_Residual_Block(
                    dim=int(dim * 2),
                    alpha_ms=self.alpha_ms,
                    time_steps=self.T,
                    spatial_alpha=spatial_alpha,
                )
                for _ in range(d1)
            ]
        )
        self.up2_1 = UpSampling(dim * 2, alpha_ms=self.alpha_ms, time_steps=self.T)
        self.decoder_level1 = nn.Sequential(
            *[
                Spiking_Residual_Block(
                    dim=int(dim * 2),
                    alpha_ms=self.alpha_ms,
                    time_steps=self.T,
                    spatial_alpha=spatial_alpha,
                )
                for _ in range(d0)
            ]
        )
        self.output_block = OutputBlock(dim * 2, out_channels)

    def forward(self, inp_img: torch.Tensor):
        if (
            inp_img.ndim not in (4, 5)
            or min(inp_img.shape[-2:]) < 16
            or any(n % 4 for n in inp_img.shape[-2:])
        ):
            raise ValueError("Expected BCHW or TBCHW with H,W >= 16 divisible by four")
        if inp_img.ndim == 5:
            if inp_img.size(0) != self.T:
                raise ValueError("Input time dimension must match T")
            ref_full = inp_img[0]
            x_in = inp_img
        else:
            ref_full = inp_img
            x_in = inp_img.unsqueeze(0).repeat(self.T, 1, 1, 1, 1)

        x = self.patch_embed(x_in)
        skip1 = self.encoder_level1(x)
        x = self.down1_2(skip1)
        skip2 = self.encoder_level2(x)
        x = self.down2_3(skip2)
        x = self.encoder_level3(x)
        x = self.up3_2(x)
        x = self.reduce_cha(torch.cat([x, skip2], dim=2))
        x = self.decoder_level2(x)
        x = self.up2_1(x)
        x = self.decoder_level1(torch.cat([x, skip1], dim=2))
        out_full = self.output_block(x, ref_full)
        return out_full
