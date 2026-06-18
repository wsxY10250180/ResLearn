import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
from PIL import Image
import math
import numpy as np
from einops import rearrange
from models.attention_layer import CrossAttentionLayer, SelfAttentionLayer, PositionEmbeddingSine
from utils.loss import FocalLoss, DiceLoss
from torch import nn
import torch.nn.functional as F
import torch


CLIP_MODEL_NAME = 'ViT-L/14@336px'
CLIP_WEIGHT_URL = 'https://openaipublic.azureedge.net/clip/models/3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02/ViT-L-14-336px.pt'
CLIP_BACKBONE_NAMES = {
    'clip_vitl14_336',
    'clip_vit_l14_336',
    'vit-l/14@336px',
    'vit-l-14-336px',
    'vit-l-14-336',
}


def is_clip_backbone(backbone_name):
    return backbone_name.lower() in CLIP_BACKBONE_NAMES


def _load_clip_package():
    try:
        import clip
    except ImportError as exc:
        raise ImportError(
            "CLIP ViT-L/14@336px requires the OpenAI CLIP package. "
            "Install it with: pip install git+https://github.com/openai/CLIP.git"
        ) from exc
    return clip

class NAGL(nn.Module):
    def __init__(self, args):
        super(NAGL, self).__init__()
        self.args = args
        self.backbone_name = args.backbone_name
        self.is_clip_backbone = is_clip_backbone(self.backbone_name)

        if self.is_clip_backbone:
            clip = _load_clip_package()
            download_root = getattr(args, 'clip_download_root', None)
            self.vision_encoder, _ = clip.load(
                CLIP_MODEL_NAME,
                device=getattr(args, 'device', 'cpu'),
                jit=False,
                download_root=download_root,
            )
            self.vision_encoder.float()
            self.hidden_dim = int(self.vision_encoder.text_projection.shape[1])
            self.d_scale = int(self.vision_encoder.visual.conv1.kernel_size[0])
        else:
            self.vision_encoder = torch.hub.load('facebookresearch/dinov2', args.backbone_name)
            self.hidden_dim = 384  # vits14
            self.d_scale = 14
        self.vision_encoder.eval()
        self.vision_encoder.requires_grad_(False)
        self.mask_downsample = nn.Conv2d(1, 1, kernel_size=self.d_scale, stride=self.d_scale, padding=1, bias=False)
        nn.init.constant_(self.mask_downsample.weight, 1.0)
        self.nheads = 4
        self.pre_norm = False
        self.pe_layer = PositionEmbeddingSine(self.hidden_dim // 2, normalize=True)

        self.cross_entropy_loss = nn.CrossEntropyLoss()
        self.focal_loss = FocalLoss()
        self.dice_loss = DiceLoss()

        self.dummy = nn.Parameter(torch.tensor(1.0))

    def forward(self, args, query_image, query_mask, query_label, support_normal, support_abnormal, mode='train'):
        text_prompts = self.con_prompts()
        text_features = self.encode_text_prompts(text_prompts) if text_prompts is not None else None

        query_feat = self.feature_forward(query_image)
        target_size = int(query_feat[0].shape[-2] ** 0.5)

        if mode == 'train':
            q_mask = self.get_mask(query_mask, target_size)
            rev_q_mask = 1 - q_mask
        else:
            q_mask, rev_q_mask = None, None

        support_n_image, support_n_mask_ = support_normal
        support_n_feat = self.feature_forward(support_n_image)

        s_ns = []
        for i in range(len(query_feat)):
            n_pseudo_mask = self.nn_search(query_feat[i], support_n_feat[i])
            s_ns.append(n_pseudo_mask.squeeze(-1))
        s_n = torch.stack(s_ns).mean(dim=0)
        total_scores = 1-s_n
        s_a = 1-s_n

        if mode == 'train':
            loss_i = 0
            loss_p = 0

            # Image Level
            total_scores_topk = torch.topk(total_scores, 20, dim=-1)[0].mean(dim=-1)
            image_level_logits = torch.cat([1 - total_scores_topk, total_scores_topk], dim=-1)
            loss_i += self.cross_entropy_loss(image_level_logits, query_label.long())

            # Pixel Level
            pixel_level_logits = torch.cat([s_n, s_a], dim=1)  # (b, 2, h*w)
            pixel_level_logits = rearrange(pixel_level_logits, 'b n (h w) -> b n h w', h=target_size)
            pixel_level_logits = F.interpolate(pixel_level_logits, size=query_mask.shape[-2:], mode='bilinear')
            query_mask_n = torch.stack([1 - query_mask, query_mask], dim=1)
            loss_p += self.focal_loss(pixel_level_logits, query_mask_n)
            loss_p += self.dice_loss(pixel_level_logits, query_mask_n)

            loss_i += self.dummy + 1e-6

            return image_level_logits, pixel_level_logits, loss_i, loss_p

        elif mode == 'test':
            return {
                'scores': total_scores.squeeze()
            }

    def con_prompts(self):
        return "hello world"

    def attention_module(self):
        return self.cross_atten(), self.self_atten()

    def self_atten(self):
        return SelfAttentionLayer(d_model=self.hidden_dim, nhead=self.nheads, dropout=0.0, normalize_before=self.pre_norm)

    def cross_atten(self):
        return CrossAttentionLayer(d_model=self.hidden_dim, nhead=self.nheads, dropout=0.0, normalize_before=self.pre_norm)

    @torch.no_grad()
    def feature_forward(self, image, n=[11]):
        self.vision_encoder.eval()
        b, num, c, h, w = image.shape
        image = image.view(-1, c, h, w).to(self.args.device)
        if self.is_clip_backbone:
            feat = [self.clip_visual_patch_features(image)]
        else:
            feat = self.vision_encoder.get_intermediate_layers(image, n=n)
        feat = [_.view(b, num, -1, self.hidden_dim) for _ in feat]
        return feat

    @torch.no_grad()
    def clip_visual_patch_features(self, image):
        visual = self.vision_encoder.visual
        x = image.to(device=self.args.device, dtype=visual.conv1.weight.dtype)
        x = visual.conv1(x)
        grid_h, grid_w = x.shape[-2:]
        x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
        class_embedding = visual.class_embedding.to(x.dtype)
        class_embedding = class_embedding + torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device)
        x = torch.cat([class_embedding, x], dim=1)
        x = x + self.interpolate_clip_positional_embedding(grid_h, grid_w, x.dtype, x.device)
        x = visual.ln_pre(x)

        x = x.permute(1, 0, 2)
        x = visual.transformer(x)
        x = x.permute(1, 0, 2)
        x = visual.ln_post(x[:, 1:, :])
        if visual.proj is not None:
            x = x @ visual.proj
        return x.float()

    def interpolate_clip_positional_embedding(self, grid_h, grid_w, dtype, device):
        visual = self.vision_encoder.visual
        pos = visual.positional_embedding.to(device=device, dtype=dtype)
        patch_pos = pos[1:]
        original_size = int(math.sqrt(patch_pos.shape[0]))
        if original_size == grid_h and original_size == grid_w:
            return pos.unsqueeze(0)

        patch_pos = patch_pos.reshape(1, original_size, original_size, -1).permute(0, 3, 1, 2)
        patch_pos = F.interpolate(patch_pos, size=(grid_h, grid_w), mode='bicubic', align_corners=False)
        patch_pos = patch_pos.permute(0, 2, 3, 1).reshape(1, grid_h * grid_w, -1)
        cls_pos = pos[:1].unsqueeze(0)
        return torch.cat([cls_pos, patch_pos], dim=1)

    def tokenize_prompts(self, prompts, truncate=False):
        if not self.is_clip_backbone:
            raise RuntimeError('Text prompt tokenization is only available for CLIP backbones.')
        clip = _load_clip_package()
        if isinstance(prompts, str):
            prompts = [prompts]
        return clip.tokenize(prompts, truncate=truncate).to(self.args.device)

    @torch.no_grad()
    def encode_text_prompts(self, prompts, normalize=True, truncate=False):
        if not self.is_clip_backbone:
            raise RuntimeError('Text feature extraction is only available for CLIP backbones.')
        self.vision_encoder.eval()
        tokens = self.tokenize_prompts(prompts, truncate=truncate)
        text_features = self.vision_encoder.encode_text(tokens).float()
        if normalize:
            text_features = F.normalize(text_features, dim=-1)
        return text_features

    @torch.no_grad()
    def prompt_text_features(self, class_name, templates=None, normalize=True, truncate=False, aggregate=True):
        if templates is None:
            templates = [
                'a photo of a {}.',
                'a close-up photo of a {}.',
                'a photo of the {}.',
                'a cropped photo of a {}.',
            ]
        prompts = [template.format(class_name) for template in templates]
        text_features = self.encode_text_prompts(prompts, normalize=normalize, truncate=truncate)
        if aggregate:
            text_features = text_features.mean(dim=0, keepdim=True)
            if normalize:
                text_features = F.normalize(text_features, dim=-1)
        return text_features

    def get_mask(self, mask, target_size):
        if len(mask.shape) == 4:
            b, _, _, _ = mask.shape
            mask = rearrange(mask, 'b num h w -> (b num) h w')
        mask = self.mask_downsample(mask.unsqueeze(1).to(self.args.device))
        mask[mask >= 1] = 1
        if mask.shape[-2] != target_size:
            mask = F.interpolate(mask, size=(target_size, target_size), mode='nearest', align_corners=True)
        mask = rearrange(mask, '(b num) 1 p_h p_w -> b num (p_h p_w)', b=mask.shape[0]).unsqueeze(-1)
        return mask

    def nn_search(self, query_feat, support_feat, mode='max', mask=None):
        b, num_q, M, c = query_feat.shape
        query_feat = rearrange(F.normalize(query_feat, dim=-1), 'b num_q M c -> b (num_q M) c')
        support_feat = rearrange(F.normalize(support_feat, dim=-1), 'b num_s N c -> b (num_s N) c')
        similarity_map = (1 + torch.einsum('bmc,bnc->bmn', query_feat, support_feat)) / 2
        if mask is not None:
            mask = rearrange(mask,'b m c -> b (m c)')
            mask = mask.unsqueeze(1).repeat(1, similarity_map.shape[1], 1)
            similarity_map[mask == 1] = 0
        if mode == 'max':
            pseudo_mask = similarity_map.max(dim=-1)[0]
        elif mode == 'mean':
            pseudo_mask = similarity_map.mean(dim=-1)
        pseudo_mask = rearrange(pseudo_mask, 'b (num_q M) -> b num_q M 1', num_q=num_q)
        return pseudo_mask

    def attention_forward(self, cross_layer, self_layer, query_embed, key_feat, value_feat, feat_mask=None):
        B, _, _, C = value_feat.shape
        if isinstance(query_embed, nn.Embedding):
            q_supp_out = query_embed.weight.unsqueeze(1).repeat(1, B, 1)
        elif query_embed.dim() == 2:
            q_supp_out = query_embed.unsqueeze(1).repeat(1, B, 1)
        else:
            q_supp_out = query_embed.permute(1, 0, 2)
        key = rearrange(key_feat, 'b num M c -> (num M) b c')
        pos_embedding = self.pe_layer(value_feat, feat_mask)
        value = rearrange(value_feat, 'b num M c -> (num M) b c')
        if feat_mask is not None:
            attn_mask = rearrange(feat_mask.squeeze(-1), 'b num M -> b (num M)')
            attn_mask = -1e9 * (1 - attn_mask.unsqueeze(1).repeat(self.nheads, q_supp_out.shape[0], 1))
        else:
            attn_mask = feat_mask
        output = cross_layer(q_supp_out, key, value, memory_mask=attn_mask, memory_key_padding_mask=None, pos=pos_embedding, query_pos=None)
        output = self_layer(output, tgt_mask=None, tgt_key_padding_mask=None, query_pos=None)
        return output.permute(1, 0, 2)

    def get_res_feat(self, ori_feat, temp_feat):
        b, num, h_w, c = ori_feat.shape
        ori_feat = rearrange(ori_feat, 'b num h_w c -> b (num h_w) c')
        temp_feat = rearrange(temp_feat, 'b num h_w c -> b (num h_w) c')
        sim_map = (1 + torch.einsum('bmc,bnc->bmn', ori_feat, temp_feat)) / 2
        max_idx = sim_map.max(dim=-1)[1]
        most_sim_feat = torch.gather(temp_feat, 1, max_idx.unsqueeze(-1).repeat(1, 1, c))
        res_feat = ori_feat - most_sim_feat
        res_feat = rearrange(res_feat, 'b (num h_w) c -> b num h_w c', b=b, num=num)
        return res_feat

    def prepare_test_image(self, img, transform):
        if isinstance(img, str):
            img = Image.open(img).convert("RGB")
        elif isinstance(img, np.ndarray):
            img = Image.fromarray(img)
        image_tensor = transform(img)
        height, width = image_tensor.shape[1:]  # C x H x W
        cropped_width, cropped_height = width - width % self.d_scale, height - height % self.d_scale
        image_tensor = image_tensor[:, :cropped_height, :cropped_width]
        grid_size = (cropped_height // self.d_scale, cropped_width // self.d_scale)
        return image_tensor, grid_size
