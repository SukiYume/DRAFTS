# fmt: off

# 射电时频图异常检测模型与损失：提供 AE/VAE 结构、SmoothL1/KL 损失、异常分数与权重加载。
#   1. ConvNeXtEncoder / ResNet18Encoder：将 (B, 1, H, W) 下采样 32 倍并输出 4 层多尺度特征，H 和 W 需能被 32 整除。
#   2. Decoder：对称上采样解码器，通过可学习门控融合编码器跳连特征，输出 [0, 1] 重建图。
#   3. RadioAutoencoder / VariationalRadioAutoencoder：重建与相邻切片预测共用的 AE/VAE 主模型。
#   4. compute_ae_loss / compute_vae_loss / compute_anomaly_scores / load_model_weights：训练损失、推理打分与权重校验加载。
# 使用：train_ddp.py、run_inference.py、extract_latents.py 调用本模块的模型、损失与加载函数。

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import ConvNeXt_Tiny_Weights, ResNet18_Weights, convnext_tiny, resnet18


# 计算 AE 的 SmoothL1 重建损失，返回 (total, recon, kl)
def compute_ae_loss(recon, target):

    loss = F.smooth_l1_loss(recon, target)

    return loss, loss, torch.zeros_like(loss)


# 计算 beta-VAE 的 SmoothL1 重建损失与 KL 散度损失，返回 (total, recon, kl)
def compute_vae_loss(recon, target, mu, logvar, beta=0.1):

    if beta < 0: raise ValueError(f'beta 不能为负，当前 {beta}')

    recon_loss = F.smooth_l1_loss(recon, target)
    kl_loss    = 0.5 * (mu.square() + logvar.exp() - 1 - logvar).mean()

    return recon_loss + beta * kl_loss, recon_loss, kl_loss


# 计算逐样本异常分数：重建分取逐像素 SmoothL1 误差的均值与 99% 分位数较大值，VAE 再叠加 beta * KL 均值
#   recon  : (B, 1, H, W) 重建张量
#   target : (B, 1, H, W) 目标张量
#   mu     : VAE 潜变量均值，AE 调用时留空
#   logvar : VAE 潜变量对数方差，AE 调用时留空
#   beta   : KL 项权重
#   return : (total_score, recon_score, kl_score)，各为 (B,) 张量
def compute_anomaly_scores(recon, target, mu=None, logvar=None, beta=0.1):

    if (mu is None) != (logvar is None): raise ValueError('mu 和 logvar 必须同时传入或同时省略')
    if beta < 0: raise ValueError(f'beta 不能为负，当前 {beta}')

    error       = F.smooth_l1_loss(recon, target, reduction='none').flatten(1)
    recon_score = torch.maximum(error.mean(dim=1), torch.quantile(error, 0.99, dim=1))
    kl_score    = torch.zeros_like(recon_score) if mu is None else 0.5 * (mu.square() + logvar.exp() - 1 - logvar).flatten(1).mean(dim=1)

    return recon_score + beta * kl_score, recon_score, kl_score


# 按通道数选择可整除的 GroupNorm 分组数
def group_norm(channels, groups=8):

    groups = min(groups, channels)
    while channels % groups and groups > 1:
        groups -= 1

    return nn.GroupNorm(groups, channels)


# 校验 checkpoint 中的 model_config，不一致时抛出带差异详情的异常
def check_model_config(checkpoint, expected):

    config     = checkpoint.get('model_config', {})
    mismatches = {key: (config[key], value) for key, value in expected.items() if key in config and config[key] != value}
    if mismatches: raise ValueError(f'checkpoint 配置不匹配：{mismatches}')


# 加载纯权重或完整 checkpoint 到模型，兼容训练产出的两种保存格式
def load_model_weights(model, model_path, device, expected_config=None):

    checkpoint = torch.load(model_path, map_location=device, weights_only=True)
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        if expected_config is not None: check_model_config(checkpoint, expected_config)
        checkpoint = checkpoint['model_state_dict']
    model.load_state_dict(checkpoint, strict=True)

    return model.to(device)


# ConvNeXt-Tiny 编码器，输出 4 个尺度的特征图
class ConvNeXtEncoder(nn.Module):

    CHANNELS = (96, 192, 384, 768)

    def __init__(self, in_channels=1, pretrained=True):

        super().__init__()
        weights       = ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
        backbone      = convnext_tiny(weights=weights)
        original_conv = backbone.features[0][0]
        self.stem     = nn.Sequential(nn.Conv2d(in_channels, 96, kernel_size=4, stride=4), backbone.features[0][1])

        if pretrained and in_channels == 1:
            with torch.no_grad():
                self.stem[0].weight.copy_(original_conv.weight.mean(dim=1, keepdim=True))
                self.stem[0].bias.copy_(original_conv.bias)

        self.stage0 = backbone.features[1]
        self.down1  = backbone.features[2]
        self.stage1 = backbone.features[3]
        self.down2  = backbone.features[4]
        self.stage2 = backbone.features[5]
        self.down3  = backbone.features[6]
        self.stage3 = backbone.features[7]

    def forward(self, x):

        f0 = self.stage0(self.stem(x))
        f1 = self.stage1(self.down1(f0))
        f2 = self.stage2(self.down2(f1))
        f3 = self.stage3(self.down3(f2))

        return [f0, f1, f2, f3]


# ResNet18 编码器，输出 4 个尺度的特征图
class ResNet18Encoder(nn.Module):

    CHANNELS = (64, 128, 256, 512)

    def __init__(self, in_channels=1, pretrained=True):

        super().__init__()
        weights       = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone      = resnet18(weights=weights)
        original_conv = backbone.conv1
        self.stem     = nn.Sequential(nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False), backbone.bn1, backbone.relu, backbone.maxpool)

        if pretrained and in_channels == 1:
            with torch.no_grad():
                self.stem[0].weight.copy_(original_conv.weight.mean(dim=1, keepdim=True))

        self.stage1 = backbone.layer1
        self.stage2 = backbone.layer2
        self.stage3 = backbone.layer3
        self.stage4 = backbone.layer4

    def forward(self, x):

        f0 = self.stage1(self.stem(x))
        f1 = self.stage2(f0)
        f2 = self.stage3(f1)
        f3 = self.stage4(f2)

        return [f0, f1, f2, f3]


# 单级解码块：2 倍上采样后拼接门控跳连特征并做两层卷积
class DecoderBlock(nn.Module):

    def __init__(self, in_channels, skip_channels, out_channels):

        super().__init__()
        mid_channels = in_channels // 2
        self.up      = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.ReflectionPad2d(1),
            nn.Conv2d(in_channels, mid_channels, 3, bias=False),
            group_norm(mid_channels),
            nn.GELU(),
        )
        self.conv = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(mid_channels + skip_channels, out_channels, 3, bias=False),
            group_norm(out_channels),
            nn.GELU(),
            nn.ReflectionPad2d(1),
            nn.Conv2d(out_channels, out_channels, 3, bias=False),
            group_norm(out_channels),
            nn.GELU(),
        )

    def forward(self, x, skip):

        return self.conv(torch.cat([self.up(x), skip], dim=1))


# 对称解码器：通过 softplus 门控逐级融合 3 层编码器跳连特征，最后 4 倍上采样到原分辨率
class Decoder(nn.Module):

    GATE_INIT = -3.0  # 初始门控偏置，训练初期压低跳连权重防止恒等捷径

    def __init__(self, channels, out_channels=1):

        super().__init__()
        c0, c1, c2, c3 = channels
        self.up1       = DecoderBlock(c3, c2, c2)
        self.up2       = DecoderBlock(c2, c1, c1)
        self.up3       = DecoderBlock(c1, c0, c0)
        self.gates     = nn.Parameter(torch.full((3,), self.GATE_INIT))
        self.final     = nn.Sequential(
            nn.Upsample(scale_factor=4, mode='bilinear', align_corners=False),
            nn.ReflectionPad2d(1),
            nn.Conv2d(c0, c0 // 2, 3, bias=False),
            group_norm(c0 // 2),
            nn.GELU(),
            nn.ReflectionPad2d(1),
            nn.Conv2d(c0 // 2, out_channels, 3),
            nn.Sigmoid(),
        )

    def forward(self, features):

        f0, f1, f2, f3 = features
        gates          = F.softplus(self.gates)
        x              = self.up1(f3, f2 * gates[0])
        x              = self.up2(x, f1 * gates[1])
        x              = self.up3(x, f0 * gates[2])

        return self.final(x)


ENCODERS = {
    'convnext' : ConvNeXtEncoder,
    'resnet18' : ResNet18Encoder,
}


# 卷积自编码器，用于单切片重建或相邻切片预测
class RadioAutoencoder(nn.Module):

    def __init__(self, in_channels=1, pretrained=True, encoder_name='convnext'):

        super().__init__()
        if encoder_name not in ENCODERS: raise ValueError(f'未知编码器：{encoder_name}')
        self.encoder = ENCODERS[encoder_name](in_channels, pretrained)
        self.decoder = Decoder(self.encoder.CHANNELS, out_channels=in_channels)

    def forward(self, x):

        return self.decoder(self.encoder(x))


# 空间潜变量卷积 VAE：训练时重参数化采样，eval() 时固定解码 mu 以保证异常分数可复现
class VariationalRadioAutoencoder(nn.Module):

    def __init__(self, in_channels=1, pretrained=True, latent_ch=128, encoder_name='convnext'):

        super().__init__()
        if encoder_name not in ENCODERS: raise ValueError(f'未知编码器：{encoder_name}')
        if latent_ch <= 0: raise ValueError(f'latent_ch 必须为正整数，当前 {latent_ch}')

        self.encoder        = ENCODERS[encoder_name](in_channels, pretrained)
        bottleneck_channels = self.encoder.CHANNELS[-1]
        self.decoder        = Decoder(self.encoder.CHANNELS, out_channels=in_channels)
        self.to_mu          = nn.Conv2d(bottleneck_channels, latent_ch, 1)
        self.to_logvar      = nn.Conv2d(bottleneck_channels, latent_ch, 1)
        self.from_z         = nn.Conv2d(latent_ch, bottleneck_channels, 1)

    def reparameterize(self, mu, logvar):

        return mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)

    def forward(self, x):

        features     = self.encoder(x)
        mu           = self.to_mu(features[-1])
        logvar       = self.to_logvar(features[-1])
        latent       = self.reparameterize(mu, logvar) if self.training else mu
        features[-1] = self.from_z(latent)

        return self.decoder(features), mu, logvar

# fmt: on
