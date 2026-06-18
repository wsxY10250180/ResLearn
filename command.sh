#!/bin/bash
#SBATCH --job-name=wsx
#SBATCH --cpus-per-task=1
#SBATCH --output=./results/res.txt

#python utils/patch_score_histogram.py --input /gpool/home/wangshaoxiong/Repr/BiSM/utils/patch_score_records/NN/VisA/1-n_shot_1-a_shot_i/seed=1 --categories pcb2
#python utils/patch_score_histogram.py --input /gpool/home/wangshaoxiong/Repr/BiSM/utils/patch_score_records/NN/VisA/1-n_shot_1-a_shot_i/seed=1 --categories pcb3
#python utils/patch_score_histogram.py --input /gpool/home/wangshaoxiong/Repr/BiSM/utils/patch_score_records/NN/VisA/1-n_shot_1-a_shot_i/seed=1 --categories pcb4
#python utils/patch_score_histogram.py --input /gpool/home/wangshaoxiong/Repr/BiSM/utils/patch_score_records/NN/VisA/1-n_shot_1-a_shot_i/seed=1 --categories macaroni1
#python utils/patch_score_histogram.py --input /gpool/home/wangshaoxiong/Repr/BiSM/utils/patch_score_records/NN/VisA/1-n_shot_1-a_shot_i/seed=1 --categories macaroni2
#
#python utils/patch_score_histogram.py --input /gpool/home/wangshaoxiong/Repr/BiSM/utils/patch_score_records/AMCA_DRPMF/VisA/1-n_shot_1-a_shot_i/seed=0 --categories pcb2
#python utils/patch_score_histogram.py --input /gpool/home/wangshaoxiong/Repr/BiSM/utils/patch_score_records/AMCA_DRPMF/VisA/1-n_shot_1-a_shot_i/seed=0 --categories pcb3
#python utils/patch_score_histogram.py --input /gpool/home/wangshaoxiong/Repr/BiSM/utils/patch_score_records/AMCA_DRPMF/VisA/1-n_shot_1-a_shot_i/seed=0 --categories pcb4
#python utils/patch_score_histogram.py --input /gpool/home/wangshaoxiong/Repr/BiSM/utils/patch_score_records/AMCA_DRPMF/VisA/1-n_shot_1-a_shot_i/seed=0 --categories macaroni1
#python utils/patch_score_histogram.py --input /gpool/home/wangshaoxiong/Repr/BiSM/utils/patch_score_records/AMCA_DRPMF/VisA/1-n_shot_1-a_shot_i/seed=0 --categories macaroni2


#python utils/residual_feature_scatter.py --input /gpool/home/wangshaoxiong/Repr/BiSM/utils/residual_feature_records/AMCA_DRPMF/VisA/1-n_shot_1-a_shot_i/seed=0

#python utils/query_reference_feature_scatter.py --input /gpool/home/wangshaoxiong/Repr/BiSM/utils/query_reference_feature_records/AMCA_DRPMF/VisA/1-n_shot_1-a_shot_i/seed=0

#python utils/roc_curve_image.py \
#  --input-a /gpool/home/wangshaoxiong/Repr/BiSM/utils/patch_score_records/AMCA_DRPMF/VisA/1-n_shot_1-a_shot_i/seed=0 \
#  --input-b /gpool/home/wangshaoxiong/Repr/BiSM/utils/patch_score_records/NN/VisA/1-n_shot_1-a_shot_i/seed=1 \
#  --label-a "BiSM" --label-b "Baseline" \
#  --output roc_image.pdf

python utils/roc_curve_pixel.py \
  --input-a /gpool/home/wangshaoxiong/Repr/NAGL++/results/achieve/mvtec_others/VisA/1-n_shot_1-a_shot_p/anomaly_maps/seed=0 \
  --input-b /gpool/home/wangshaoxiong/Repr/NAGL++/results/achieve/NN/VisA/1-n_shot_1-a_shot_p/anomaly_maps/seed=1 \
  --label-a "BiSM" --label-b "Baseline" \
  --dataset-root /gpool/home/wangshaoxiong/dataset/Convert_VisA/1cls \
  --output roc_pixel.pdf