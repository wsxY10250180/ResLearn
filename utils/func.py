import os.path
import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F


def match_maks(img_path):
    test_mask_path = img_path.replace('test', 'ground_truth')
    test_mask_name = os.path.basename(test_mask_path).split('.')[0]
    for name in os.listdir(os.path.dirname(test_mask_path)):
        if test_mask_name in name:
            break
    return os.path.join(os.path.dirname(test_mask_path), name)


def read_mask(anomaly, mask_path, imsize):
    if not anomaly:
        mask = torch.zeros(imsize)
    else:
        mask = torch.tensor(np.array(Image.open(mask_path).convert('L')))
        mask[mask > 0.5] = 1
    return mask


def mask_list_transform(mask_list, img_size):
    mask_tensor = []
    for mask in mask_list:
        mask_tensor.append(F.interpolate(mask.unsqueeze(0).unsqueeze(0).float(), img_size, mode='nearest').squeeze())
    return torch.stack(mask_tensor)
