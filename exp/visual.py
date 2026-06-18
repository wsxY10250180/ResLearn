import glob
import shutil
import cv2
import os
import numpy as np
import tifffile as tiff
import random
from matplotlib import cm


def visualize_anomaly_map(score_path, image_path, save_path, alpha=0.5, cmap='jet', percentile=99):
    """
    将异常得分图叠加到原始图像上生成热力图，保存为彩色图像。

    Args:
        score_path (str): 异常得分图文件路径，支持 .tiff/.tif 或 .npy 格式。
        image_path (str): 原始图像路径（例如 .png, .jpg），将被读取为 RGB。
        save_path (str): 输出图像保存路径（建议 .png 或 .jpg）。
        alpha (float): 热力图的透明度，0=完全透明，1=完全不透明。默认 0.5。
        cmap (str): Matplotlib 颜色映射名称，如 'jet', 'viridis', 'hot'。默认 'jet'。
        percentile (float): 归一化时使用的上百分位数（0-100），用于抑制噪声。默认 99。
    """
    # 1. 加载异常得分图
    if score_path.endswith(('.tiff', '.tif')):
        score_map = tiff.imread(score_path).astype(np.float32)
    elif score_path.endswith('.npy'):
        score_map = np.load(score_path).astype(np.float32)
    else:
        raise ValueError("Unsupported score file format. Use .tiff/.tif or .npy")

    # 如果得分图是二维，直接使用；如果是三维（例如单通道），squeeze掉多余维度
    if score_map.ndim == 3 and score_map.shape[0] == 1:
        score_map = score_map.squeeze(0)
    if score_map.ndim != 2:
        raise ValueError(f"Expected 2D anomaly map, got shape {score_map.shape}")

    # 2. 加载原始图像 (RGB)
    original = cv2.imread(image_path)
    if original is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")
    original = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)  # OpenCV 默认 BGR -> RGB

    # 3. 调整异常得分图尺寸与原始图像一致
    if score_map.shape != original.shape[:2]:
        score_map = cv2.resize(score_map, (original.shape[1], original.shape[0]), interpolation=cv2.INTER_LINEAR)

    # 4. 归一化异常得分图 (使用百分位数裁剪，抑制背景噪声)
    vmin = score_map.min()
    vmax = np.percentile(score_map, percentile)
    if vmax <= vmin:
        vmax = vmin + 1e-6
    score_norm = np.clip((score_map - vmin) / (vmax - vmin), 0, 1)

    # 5. 应用 colormap 生成 RGB 热力图
    colormap = cm.get_cmap(cmap)
    heatmap = colormap(score_norm)[:, :, :3]  # 取 RGB，忽略 alpha
    heatmap = (heatmap * 255).astype(np.uint8)

    # 6. 叠加原图与热力图
    overlay = cv2.addWeighted(original, 1 - alpha, heatmap, alpha, 0)

    # 7. 保存结果
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    cv2.imwrite(save_path, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    print(f"Saved visualization to {save_path}")


def select_files(root_dir, k=None):
    selected = []
    for dirpath, dirnames, filenames in os.walk(root_dir):
        if not dirnames:  # 当前目录没有子目录 → 叶子目录
            if k is None:
                # 选择所有文件
                for f in filenames:
                    selected.append(os.path.join(dirpath, f))
            else:
                # 随机选择 k 个（不超过文件总数）
                n = min(k, len(filenames))
                chosen = random.sample(filenames, n)
                for f in chosen:
                    selected.append(os.path.join(dirpath, f))
    return selected


if __name__ == '__main__':
    map_path = '/gpool/home/wangshaoxiong/Repr/ResLearn/results/AMCA_DRPMF/VisA/4-n_shot_1-a_shot_p/anomaly_maps/seed=1'
    data_path = '/gpool/home/wangshaoxiong/dataset/Convert_VisA/1cls'
    output_path = '/gpool/home/wangshaoxiong/Repr/ResLearn/results/AMCA_DRPMF/VisA/4-n_shot_1-a_shot_p/anomaly_maps/vis'

    map_files = select_files(map_path)
    for map_file in map_files:
        file_name = os.path.basename(map_file).split('.')[0]
        file_s_path = os.path.dirname(map_file[len(map_path) + 1:])
        d_file = glob.glob(os.path.join(data_path, file_s_path, file_name) + ".*")[0]
        o_path = os.path.join(output_path, file_s_path)
        if not os.path.exists(o_path):
            os.makedirs(o_path)
        visualize_anomaly_map(map_file, d_file, os.path.join(o_path, os.path.basename(d_file)))
        # shutil.copy2(d_file, os.path.join(o_path, 'o' + os.path.basename(d_file)))
        # m_file = glob.glob(os.path.join(data_path, file_s_path, file_name).replace('test', 'ground_truth') + ".*")
        # if len(m_file) > 0:
        #     m_file = m_file[0]
        #     shutil.copy2(m_file, os.path.join(o_path, 'm' + os.path.basename(m_file)))
