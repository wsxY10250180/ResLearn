import glob
import os
import time
import cv2
from utils.func import *
from tqdm import tqdm
import tifffile as tiff
from utils.utils import dists2map, get_transform, is_clip_backbone
from utils.post_eval import mean_top1p
from exp.patch_score_histogram import add_patch_score_record, save_patch_score_records
from exp.residual_feature_scatter import save_residual_feature_record
from exp.query_reference_feature_scatter import save_query_feature_record

def get_ref_sample_dir(img_ref_folder, ref_samples, seed):
    if ref_samples == -1:
        img_ref_samples = sorted(glob.glob(os.path.join(img_ref_folder, "*")))
    else:
        img_ref_samples = sorted(glob.glob(os.path.join(img_ref_folder, "*")))[seed*ref_samples:(seed + 1)*ref_samples]
    return img_ref_samples


def build_text_prompts(args, object_name):
    if getattr(args, 'text_prompts', None):
        return args.text_prompts
    templates = getattr(args, 'text_prompt_templates', None)
    if templates:
        return [template.format(object_name) for template in templates]
    return None

def run_anomaly_detection(
        args,
        model,
        object_name,
        data_root,
        object_anomalies,
        plots_dir,
        seed = 0,
        save_patch_dists = True,
        save_tiffs = False):
    """
    Main function to evaluate the anomaly detection performance of a given object/product.
    """

    device = args.device
    transform = get_transform(
        (args.image_size, args.image_size),
        normalize='clip' if is_clip_backbone(args.backbone_name) else 'imagenet',
    )
    text_prompts = build_text_prompts(args, object_name)

    NORMAL_NAME = 'good'
    ref_path = os.path.join(data_root, object_name, 'train', NORMAL_NAME)
    if not os.path.exists(ref_path):
        NORMAL_NAME = 'ok'
        ref_path = os.path.join(data_root, object_name, 'train', 'ok')

    normal_ref_dir = get_ref_sample_dir(ref_path, args.n_shot, seed)
    normal_ref = []
    normal_ref_mask = []
    for ref_dir in normal_ref_dir:
        img_ref, _ = model.prepare_test_image(ref_dir, transform)
        normal_ref.append(img_ref)
        mask_ref = torch.zeros(img_ref.shape[-2:])
        normal_ref_mask.append(mask_ref)
    normal_ref = torch.stack(normal_ref, dim=0).unsqueeze(0).to(device)
    normal_ref_mask = torch.stack(normal_ref_mask, dim=0).unsqueeze(0).to(device)
    support_normal = normal_ref, normal_ref_mask
    # normal_feat = model.feature_forward(torch.stack(normal_ref, dim=0).unsqueeze(0))

    type_anomalies = object_anomalies[object_name].copy()
    original_type_anomalies = type_anomalies.copy()

    type_anomalies.append(NORMAL_NAME)
    # ensure that each type is only evaluated once
    type_anomalies = sorted(list(set(type_anomalies)))
    inference_times = {}
    anomaly_scores = {}
    patch_score_records = []
    residual_feature_record_printed = False
    query_feature_record_printed = False

    # Evaluate anomalies for each anomaly type (and NORMAL_NAME)
    for type_anomaly in tqdm(type_anomalies, desc = f"processing test samples ({object_name})"):
        data_dir = f"{data_root}/{object_name}/test/{type_anomaly}"

        if save_patch_dists or save_tiffs:
            os.makedirs(f"{plots_dir}/anomaly_maps/seed={seed}/{object_name}/test/{type_anomaly}", exist_ok=True)

        support_abnormal = (None, None)
        if args.a_shot > 0:
            if type_anomaly == NORMAL_NAME:
                abnormal_ref_dir = get_ref_sample_dir(os.path.join(data_root, object_name, 'test', np.random.choice(original_type_anomalies)), args.a_shot, seed)
            else:
                abnormal_ref_dir = get_ref_sample_dir(os.path.join(data_root, object_name, 'test', type_anomaly), args.a_shot, seed)
            abnormal_ref = []
            abnormal_ref_mask = []
            for ref_dir in abnormal_ref_dir:
                img_ref, _ =  model.prepare_test_image(ref_dir, transform)
                grid_size1 = img_ref.shape[-2:]
                abnormal_ref.append(img_ref)
                file_name = match_maks(ref_dir)
                mask_ref = cv2.cvtColor(cv2.imread(file_name, cv2.IMREAD_COLOR), cv2.COLOR_BGR2GRAY) # MvTec ViSA
                mask_ref = cv2.resize(mask_ref, (grid_size1[1], grid_size1[0]), interpolation=cv2.INTER_NEAREST)

                abnormal_ref_mask.append(torch.tensor(mask_ref, dtype=torch.float32))

            abnormal_ref = torch.stack(abnormal_ref, dim=0).unsqueeze(0).to(device)
            abnormal_ref_mask = torch.stack(abnormal_ref_mask, dim=0).unsqueeze(0).to(device)
            support_abnormal = (abnormal_ref, abnormal_ref_mask)

        for idx, img_test_nr in enumerate(sorted(os.listdir(data_dir))):
            # start measuring time (inference)
            torch.cuda.synchronize()
            image_test_path = f"{data_dir}/{img_test_nr}"

            # Extract test features
            image_test = cv2.cvtColor(cv2.imread(image_test_path, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            image_tensor2, grid_size2 = model.prepare_test_image(image_test, transform)
            query_image = image_tensor2.unsqueeze(0).unsqueeze(0).to(device)
            # features2 = model.extract_features(image_tensor2)

            if type_anomaly != NORMAL_NAME:
                test_mask_path = match_maks(image_test_path)
                test_label  = 1
            else:
                test_mask_path = None
                test_label = 0

            mask = read_mask(test_label, test_mask_path, query_image.shape[-2:])
            mask = mask_list_transform([mask], query_image.shape[-2:])

            torch.cuda.synchronize()
            start_time = time.time()
            model_outputs = model(
                args,
                query_image,
                mask,
                test_label,
                support_normal,
                support_abnormal,
                mode='test',
                text_prompts=text_prompts,
            )

            # distances, mask = model_outputs['scores'].cpu().detach().numpy(), model_outputs['mask'].cpu().detach().numpy()
            # add_patch_score_record(patch_score_records, object_name, type_anomaly, img_test_nr, image_test_path, distances, mask, test_label)
            # patch_score_record_path = save_patch_score_records(patch_score_records, plots_dir, seed, object_name)
            # if len(patch_score_records) == 1:
            #     print(f"Patch score records will be saved to {patch_score_record_path}")
            #
            # residual_feature_record_path = save_residual_feature_record(plots_dir,seed,object_name,type_anomaly,img_test_nr,image_test_path,model_outputs['res_feat'],mask)
            # if not residual_feature_record_printed:
            #     print(f"Residual feature records will be saved under {os.path.dirname(residual_feature_record_path)}")
            #     residual_feature_record_printed = True
            #
            # q_feat = model_outputs['q_feat']
            # mask = model_outputs['mask']
            # query_feature_record_path = save_query_feature_record(plots_dir,seed,object_name,type_anomaly,img_test_nr,image_test_path,q_feat,mask)
            # if not query_feature_record_printed:
            #     print(f"Query feature records will be saved under {os.path.dirname(query_feature_record_path)}")
            #     query_feature_record_printed = True

            # save inference time
            torch.cuda.synchronize()  # Synchronize CUDA kernels before measuring time
            inf_time = time.time() - start_time

            output_distances = model_outputs['scores'].cpu().detach().numpy().squeeze()
            d_masked = output_distances.reshape(grid_size2)

            inference_times[f"{type_anomaly}/{img_test_nr}"] = inf_time
            anomaly_scores[f"{type_anomaly}/{img_test_nr}"] = mean_top1p(output_distances.flatten())

            # Save the anomaly maps (raw as .npy or full resolution .tiff files)
            img_test_nr = img_test_nr.split(".")[0]
            if save_tiffs:
                anomaly_map = dists2map(d_masked, image_test.shape)
                tiff.imwrite(f"{plots_dir}/anomaly_maps/seed={seed}/{object_name}/test/{type_anomaly}/{img_test_nr}.tiff", anomaly_map)
            if save_patch_dists:
                np.save(f"{plots_dir}/anomaly_maps/seed={seed}/{object_name}/test/{type_anomaly}/{img_test_nr}.npy", d_masked)

    return anomaly_scores, inference_times
