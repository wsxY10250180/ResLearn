CUDA_VISIBLE_DEVICES=1 python test.py \
    --save_path ./outputs/AMCA \
    --image_size 448 \
    --dataset VisA \
    --n_shots 1 \
    --a_shots 1 \
    --num_learnable_proxies 25 \
    --num_seeds 3 \
    --eval_clf \
    --data_root /gpool/home/wangshaoxiong/dataset/Convert_VisA/1cls > ./results/sc_fig.txt 2>&1 &

# CLIP ViT-L/14@336px example: add
#     --backbone_name clip_vitl14_336 --image_size 336 \
#     --text_prompt_templates 'a photo of a {}.' 'a close-up photo of a {}.'
