# fmt: off

# 本文件与 search_pipeline/centernet_model.py、injection_benchmark/search_runtime/centernet_model.py 逐字相同，修改时同步三处。
# CenterNet 中心点检测器：backbone 4 阶段特征 -> 1x1 投影并双线性上采样到 stride-4 相加 -> 两层卷积 -> 中心头。
#   1. backbone 支持 resnet18、convnext_tiny、convnext_small；ImageNet 预训练 3 通道 stem 权重按通道均值转为单通道。
#   2. CenterHead 输出 1 通道 heatmap 与 2 通道亚像素 offset，不回归宽高。
#   3. compute_loss 计算 FP32 penalty-reduced focal loss 与正样本位置上的 offset L1 损失。
# 使用：centernet_train.py、centernet_infer.py 与搜索流水线调用本模块。

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

# ConvNeXt backbone 名称 -> (torchvision 构造函数, 随机深度强度)
CONVNEXT_BACKBONES = {
    'convnext_tiny'  : (torchvision.models.convnext_tiny, 0.25),
    'convnext_small' : (torchvision.models.convnext_small, 0.4),
}


# 把 3 通道卷积换成参数相同的单通道卷积，权重取 RGB 三通道均值
def convert_to_grayscale(conv):

    new_conv = nn.Conv2d(
        1, conv.out_channels,
        conv.kernel_size, conv.stride, conv.padding, conv.dilation, conv.groups,
        bias=conv.bias is not None, padding_mode=conv.padding_mode,
    )
    with torch.no_grad():
        new_conv.weight.copy_(conv.weight.mean(dim=1, keepdim=True))
        if conv.bias is not None: new_conv.bias.copy_(conv.bias)

    return new_conv


# 卷积 + BatchNorm + SiLU，padding 保持空间尺寸
class ConvBNAct(nn.Module):

    def __init__(self, in_ch, out_ch, kernel=3, stride=1):

        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel, stride=stride, padding=kernel // 2, bias=False),
            nn.BatchNorm2d(out_ch), nn.SiLU(inplace=True),
        )

    def forward(self, x):

        return self.block(x)


# resnet18 的 stem（stride 4）与 layer1..4，输出 stride 4 / 8 / 16 / 32 四阶段特征
class ResNet18Stages(nn.Module):

    channels = (64, 128, 256, 512)

    def __init__(self, pretrained):

        super().__init__()
        m           = torchvision.models.resnet18(weights='IMAGENET1K_V1' if pretrained else None)
        m.conv1     = convert_to_grayscale(m.conv1)
        self.stem   = nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool)
        self.stages = nn.ModuleList([m.layer1, m.layer2, m.layer3, m.layer4])

    def forward(self, x):

        x, feats = self.stem(x), []
        for stage in self.stages:
            x = stage(x)
            feats.append(x)

        return feats


# ConvNeXt 的 8 个 features 子模块（4 对 downsample + blocks），输出 stride 4 / 8 / 16 / 32 四阶段特征
class ConvNeXtStages(nn.Module):

    channels = (96, 192, 384, 768)

    def __init__(self, model_fn, stochastic_depth_prob, pretrained):

        super().__init__()
        m                = model_fn(weights='IMAGENET1K_V1' if pretrained else None, stochastic_depth_prob=stochastic_depth_prob)
        m.features[0][0] = convert_to_grayscale(m.features[0][0])
        self.features    = m.features

    def forward(self, x):

        feats = []
        for i, layer in enumerate(self.features):
            x = layer(x)
            if i % 2 == 1: feats.append(x)

        return feats


# 中心头：两层共享卷积后输出 1 通道 heatmap（偏置初始化为 -2.19，压低早期背景响应）与 2 通道 offset
class CenterHead(nn.Module):

    def __init__(self, ch):

        super().__init__()
        self.shared      = nn.Sequential(ConvBNAct(ch, ch), ConvBNAct(ch, ch))
        self.hm_head     = nn.Conv2d(ch, 1, 1)
        self.offset_head = nn.Conv2d(ch, 2, 1)
        nn.init.constant_(self.hm_head.bias, -2.19)

    def forward(self, x):

        x = self.shared(x)

        return {'hm': self.hm_head(x), 'offset': self.offset_head(x)}


# CenterNet 主体：4 阶段特征经 1x1 投影上采样到 stride-4 相加，再经两层卷积送入中心头
class CenterNet(nn.Module):

    def __init__(self, backbone='resnet18', pretrained=False, head_ch=128):

        super().__init__()
        if backbone != 'resnet18' and backbone not in CONVNEXT_BACKBONES: raise ValueError(f"backbone 必须是 {['resnet18', *CONVNEXT_BACKBONES]}，收到 {backbone!r}")
        if pretrained: print(f'Loading ImageNet pretrained weights for {backbone}')
        self.backbone = ResNet18Stages(pretrained) if backbone == 'resnet18' else ConvNeXtStages(*CONVNEXT_BACKBONES[backbone], pretrained)
        self.proj     = nn.ModuleList([nn.Conv2d(c, head_ch, 1, bias=False) for c in self.backbone.channels])
        self.fuse     = nn.Sequential(ConvBNAct(head_ch, head_ch), ConvBNAct(head_ch, head_ch))
        self.head     = CenterHead(head_ch)

    def forward(self, x):

        feats = self.backbone(x)
        fused = self.proj[0](feats[0])
        for proj, feat in zip(self.proj[1:], feats[1:]):
            fused = fused + F.interpolate(proj(feat), size=feats[0].shape[-2:], mode='bilinear', align_corners=False)

        return self.head(self.fuse(fused))


# 构建 CenterNet；down_ratio 固定为 4（各 backbone 最浅特征均为 stride-4）
def build_centernet_model(backbone='resnet18', pretrained=False, down_ratio=4, head_ch=128):

    if down_ratio != 4: raise ValueError(f'down_ratio 固定为 4，收到 {down_ratio}')

    return CenterNet(backbone=backbone, pretrained=pretrained, head_ch=head_ch)


# 计算 CenterNet 损失：heatmap penalty-reduced focal loss（强制 FP32 防 log(0)）+ 正样本 offset L1，返回 (总损失, 日志分项字典)
def compute_loss(outputs, batch, hm_weight=1.0, offset_weight=1.0, hm_pos_weight=1.0, hm_neg_weight=1.0):

    # 1. heatmap focal loss（AMP/FP16 下 1 - 1e-4 会舍入成 1.0，强制在 FP32 中计算）
    target      = batch['hm'].float()
    pred        = torch.sigmoid(outputs['hm'].float()).clamp(1e-4, 1 - 1e-4)
    pos_inds    = target.eq(1).float()
    neg_inds    = target.lt(1).float()
    neg_weights = torch.pow(1 - target, 4)
    pos_loss    = torch.log(pred) * torch.pow(1 - pred, 2) * pos_inds
    neg_loss    = torch.log(1 - pred) * torch.pow(pred, 2) * neg_weights * neg_inds
    hm_loss     = -(hm_pos_weight * pos_loss.sum() + hm_neg_weight * neg_loss.sum()) / torch.clamp(pos_inds.sum(), min=1.0)

    # 2. 正样本位置的亚像素 offset L1 损失
    b, c, h, w = outputs['offset'].shape
    ind        = batch['ind']
    flat       = outputs['offset'].permute(0, 2, 3, 1).contiguous().view(b, h * w, c)
    pred       = flat.gather(1, ind.unsqueeze(2).expand(b, ind.size(1), c)).float()
    mask       = batch['reg_mask'].float().unsqueeze(2)
    off_loss   = F.l1_loss(pred * mask, batch['offset'].float() * mask, reduction='sum') / torch.clamp(mask.sum(), min=1.0)

    return hm_weight * hm_loss + offset_weight * off_loss, {'hm': hm_loss.detach(), 'offset': off_loss.detach()}

# fmt: on
