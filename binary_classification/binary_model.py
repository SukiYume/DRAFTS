# fmt: off

# 本文件与 search_pipeline/binary_model.py、injection_benchmark/search_runtime/binary_model.py 逐字相同，修改时同步三处。
# Binary burst 分类器：基于 torchvision ConvNeXt，将 stem 替换为单通道输入。
#   1. ConvNeXtNet：标准 ConvNeXt，末层线性头替换为 num_classes 类，输入固定尺寸（默认 512x512）。
#   2. SPPConvNeXt：ConvNeXt 特征 + 空间金字塔池化，支持可变输入尺寸，配合 random_resize 做多尺度训练。
#   3. build_binary_model / random_resize：统一模型构造入口与多尺度随机缩放。
# 使用：binary_train.py、binary_infer.py、visual_data.ipynb 及搜索流水线调用本模块。

import numpy as np

import torch
import torchvision
from torchvision import transforms

# ConvNeXt 名称 -> (torchvision 构造函数, 末层特征通道数)
CONVNEXT_MODELS = {
    'convnext_tiny'  : (torchvision.models.convnext_tiny, 768),
    'convnext_small' : (torchvision.models.convnext_small, 768),
    'convnext_base'  : (torchvision.models.convnext_base, 1024),
    'convnext_large' : (torchvision.models.convnext_large, 1536),
}


# 把 3 通道卷积换成参数相同的单通道卷积，权重取 RGB 三通道均值
def convert_to_grayscale(conv):

    new_conv = torch.nn.Conv2d(
        1, conv.out_channels, conv.kernel_size,
        conv.stride, conv.padding, conv.dilation, conv.groups,
        bias=conv.bias is not None, padding_mode=conv.padding_mode,
    )
    with torch.no_grad():
        new_conv.weight.copy_(conv.weight.mean(dim=1, keepdim=True))
        if conv.bias is not None: new_conv.bias.copy_(conv.bias)

    return new_conv


# 构建单通道 stem 的 ConvNeXt，返回 (模型, 末层特征通道数)
def build_convnext_base(model_name, pretrained):

    if model_name not in CONVNEXT_MODELS: raise ValueError(f'不支持的 model_name：{model_name}，可选：{list(CONVNEXT_MODELS)}')
    model_fn, num_ch = CONVNEXT_MODELS[model_name]
    print(f"{'Loading ImageNet pretrained' if pretrained else 'Initializing'} {model_name}")
    basemodel                = model_fn(weights='IMAGENET1K_V1' if pretrained else None)
    basemodel.features[0][0] = convert_to_grayscale(basemodel.features[0][0])

    return basemodel, num_ch


# 标准 ConvNeXt + num_classes 类线性分类头
class ConvNeXtNet(torch.nn.Module):

    def __init__(self, model_name='convnext_tiny', num_classes=2, pretrained=False):

        super().__init__()
        self.base_model, num_ch       = build_convnext_base(model_name, pretrained)
        self.base_model.classifier[2] = torch.nn.Linear(num_ch, num_classes)

    def forward(self, x):

        return self.base_model(x)


# 空间金字塔池化：每个尺度 n 做 n x n 自适应最大池化，展平后拼接
class SpatialPyramidPool2D(torch.nn.Module):

    def __init__(self, out_side):

        super().__init__()
        self.pools = torch.nn.ModuleList([torch.nn.AdaptiveMaxPool2d(output_size=(n, n)) for n in out_side])

    def forward(self, x):

        return torch.cat([p(x).reshape(x.size(0), -1) for p in self.pools], dim=1)


# ConvNeXt 特征 -> 空间金字塔池化（1x1、2x2、6x6）-> dropout -> 线性分类
class SPPConvNeXt(torch.nn.Module):

    def __init__(self, model_name='convnext_tiny', num_classes=2, pool_size=(1, 2, 6), dropout=0.5, pretrained=False):

        super().__init__()
        self.base_model, num_ch = build_convnext_base(model_name, pretrained)
        self.spp                = SpatialPyramidPool2D(out_side=pool_size)
        self.dropout            = torch.nn.Dropout(p=dropout) if dropout > 0 else torch.nn.Identity()
        self.classifier         = torch.nn.Linear(num_ch * sum(n * n for n in pool_size), num_classes)

    def forward(self, x):

        return self.classifier(self.dropout(self.spp(self.base_model.features(x))))


# 按 model_type 构建分类器；dropout 仅用于 SPPConvNeXt
def build_binary_model(model_type='ConvNeXtNet', model_name='convnext_tiny', num_classes=2, pretrained=False, dropout=0.5):

    if model_type == 'ConvNeXtNet': return ConvNeXtNet(model_name=model_name, num_classes=num_classes, pretrained=pretrained)
    if model_type == 'SPPConvNeXt': return SPPConvNeXt(model_name=model_name, num_classes=num_classes, dropout=dropout, pretrained=pretrained)

    raise ValueError(f'model_type 必须为 ConvNeXtNet 或 SPPConvNeXt，当前 {model_type}')


# 多尺度训练：整批随机缩放到同一个 (h, w)，两边各在 128~512 内取值
def random_resize(inputs):

    h, w = np.random.randint(128, 513), np.random.randint(128, 513)

    return torch.stack([transforms.Resize((h, w), antialias=True)(k) for k in inputs])

# fmt: on
