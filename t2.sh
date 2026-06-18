CUDA_VISIBLE_DEVICES=0 python train.py \
  --data_root /gpool/home/wangshaoxiong/dataset \
  --fold 1 \
  --epoch 20 \
  --batch_size 8 \
  --image_size 448 \
  --print_freq 50 \
  --n_shot 1 \
  --a_shot 1 \
  --learning_rate 1e-5 \
  --num_learnable_proxies 25 \
  --save_path ./outputs/train_time > ./outputs/train_time.log 2>&1 &

# CLIP ViT-L/14@336px example: add
#   --backbone_name clip_vitl14_336 --image_size 336
