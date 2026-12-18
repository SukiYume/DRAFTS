# fmt: off

# VAE 潜变量导出与二维降维可视化：加载权重 → 一次前向提取池化均值与异常分数 → UMAP/t-SNE 降维 → 绘图并保存。
#   1. 读取 HDF5 切片，加载 VAE 权重并校验模型配置。
#   2. 逐批前向推理，同时收集空间均值池化后的 mu 与统一异常分数。
#   3. 使用 UMAP 或 t-SNE 降维至二维，标记分数前 5% 的异常点并导出 npz 与 png。
# 输出：output_dir 下的 latents.npz、embedding_<method>.npz 与 latent_space_<method>.png。
# 运行：python extract_latents.py --h5_path test.h5 --model_path best_loss_model.pth --method umap

import os, sys, argparse
from pathlib import Path

import numpy as np
from tqdm import tqdm

import matplotlib.pyplot as plt

import torch
from torch.utils.data import DataLoader

from dataset_h5 import H5RadioDataset
from models import VariationalRadioAutoencoder, compute_anomaly_scores, load_model_weights

BASE_DIR = Path(__file__).resolve().parent


# 一次前向同时返回池化后的潜变量均值 (N, latent_dim) 与异常分数 (N,)
def extract_latents(model, loader, device, beta):

    model.eval()
    latent_batches = []
    score_batches  = []

    with torch.no_grad():
        for batch in tqdm(loader, desc='Extracting latents', ascii=True):
            data                       = batch.to(device, non_blocking=True)
            reconstruction, mu, logvar = model(data)
            scores, _, _               = compute_anomaly_scores(reconstruction, data, mu, logvar, beta)
            latent_batches.append(mu.mean(dim=(2, 3)).cpu().numpy())
            score_batches.append(scores.cpu().numpy())

    return np.concatenate(latent_batches), np.concatenate(score_batches)


# 使用 UMAP 或 t-SNE 将高维潜变量降到二维
def reduce_dimensions(latents, method='umap', random_state=42):

    sample_count = latents.shape[0]
    if sample_count < 3: raise ValueError(f'降维至少需要 3 个样本，当前仅 {sample_count} 个')

    print(f'Reducing dimensions with {method.upper()}...')
    if method == 'umap':
        try:
            import umap
        except ImportError as error:
            raise ImportError('使用 UMAP 需要安装 umap-learn') from error
        reducer = umap.UMAP(n_components=2, n_neighbors=min(15, sample_count - 1), min_dist=0.1, metric='euclidean', random_state=random_state, init='random')
    elif method == 'tsne':
        try:
            from sklearn.manifold import TSNE
        except ImportError as error:
            raise ImportError('使用 t-SNE 需要安装 scikit-learn') from error
        reducer = TSNE(n_components=2, perplexity=min(30, sample_count - 1), random_state=random_state)
    else:
        raise ValueError(f'未知降维方法：{method}')

    return reducer.fit_transform(latents)


# 绘制按异常分数着色的二维潜空间散点图，并标出前 5% 高分样本
def visualize(embedding, scores, output_path, title='Latent space'):

    figure, axis = plt.subplots(figsize=(10, 8))
    scatter      = axis.scatter(embedding[:, 0], embedding[:, 1], c=scores, cmap='viridis', s=5, alpha=0.7)
    figure.colorbar(scatter, ax=axis, label='Anomaly score')
    axis.set_xlabel('Component 1')
    axis.set_ylabel('Component 2')
    axis.set_title(title)

    threshold    = np.percentile(scores, 95)
    anomaly_mask = scores > threshold
    if anomaly_mask.any():
        axis.scatter(embedding[anomaly_mask, 0], embedding[anomaly_mask, 1], color='red', s=20, marker='x', label=f'Top 5% (n={anomaly_mask.sum()})')
        axis.legend()

    figure.tight_layout()
    figure.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(figure)
    print(f'Saved: {output_path}')


# 执行潜变量提取、降维与保存
def run_extract(args):

    # 1. 校验参数并创建输出目录
    errors = []
    if not os.path.isfile(args.model_path): errors.append(f'模型权重不存在：{args.model_path}')
    if min(args.batch_size, args.latent_dim) <= 0: errors.append('batch_size 和 latent_dim 必须为正整数')
    if args.num_workers < 0: errors.append(f'num_workers 不能为负，当前 {args.num_workers}')
    if args.kl_weight < 0: errors.append(f'kl_weight 不能为负，当前 {args.kl_weight}')
    if errors: raise ValueError('；'.join(errors))

    device     = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f'Device: {device}')

    # 2. 加载数据与 VAE 权重
    dataset = H5RadioDataset(args.h5_path)
    loader  = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=device.type == 'cuda', persistent_workers=args.num_workers > 0,
    )
    print(f'Samples: {len(dataset)}')

    model = VariationalRadioAutoencoder(pretrained=False, latent_ch=args.latent_dim, encoder_name=args.encoder)
    model = load_model_weights(model, args.model_path, device, expected_config={'model': 'vae', 'encoder': args.encoder, 'latent_dim': args.latent_dim})
    model.eval()

    # 3. 提取潜变量并执行降维与绘图
    latents, scores = extract_latents(model, loader, device, beta=args.kl_weight)
    print(f'Latents: {latents.shape}')
    print(f'Scores: mean={scores.mean():.6f}, std={scores.std():.6f}')
    np.savez(output_dir / 'latents.npz', latents=latents, scores=scores)

    embedding = reduce_dimensions(latents, method=args.method, random_state=args.seed)
    visualize(embedding, scores, output_dir / f'latent_space_{args.method}.png', title=f'VAE latent space ({args.method.upper()})')
    np.savez(output_dir / f'embedding_{args.method}.npz', embedding=embedding, scores=scores)
    print(f'Done: {output_dir}')

    return 0


if __name__ == '__main__':

    parser = argparse.ArgumentParser(description='提取 VAE 潜变量均值并生成 UMAP 或 t-SNE 可视化')
    parser.add_argument('--h5_path', required=True)
    parser.add_argument('--model_path', required=True)
    parser.add_argument('--encoder', default='convnext', choices=['convnext', 'resnet18'])
    parser.add_argument('--latent_dim', type=int, default=128)
    parser.add_argument('--kl_weight', type=float, default=0.1)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--method', default='umap', choices=['umap', 'tsne'])
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output_dir', default=str(BASE_DIR / 'latent_analysis'))
    sys.exit(run_extract(parser.parse_args()))

# fmt: on
