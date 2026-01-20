import argparse
from pathlib import Path
import os

import numpy as np
import torch
from tqdm import tqdm

from ruamel.yaml import YAML

from models.model_re_bbox import Bench
from dataset import create_dataset, create_loader
import utils


def extract_bbox_patch_tokens(model: Bench, data_loader, device, config):

    model.eval()

    token_ratio = float(config.get('vd_token_ratio', config.get('nva_replace_ratio', 0.9)))

    processed_images = set()      # image-level （ caption）
    processed_patches = set()     # patch-level ：(img_id, patch_idx)
    all_features = []

    with torch.no_grad():
        for batch in tqdm(data_loader, desc='Extracting VD tokens'):
            # re_bbox_dataset.py: (image, caption, img_id_int, sens(list), target_bboxes(tensor))
            if not (isinstance(batch, (list, tuple)) and len(batch) >= 5):
                continue
            images = batch[0].to(device)
            img_ids = batch[2]
            target_bboxes = batch[4]

            if torch.is_tensor(img_ids):
                img_ids_list = img_ids.tolist()
            else:
                img_ids_list = list(img_ids)

            if not torch.is_tensor(target_bboxes):
                target_bboxes = torch.as_tensor(target_bboxes)
            target_bboxes = target_bboxes.to(device)

            image_embeds, _ = model.get_vision_embeds(images)  # [B, 145, 1024]

            B = images.size(0)
            for b in range(B):
                img_id = int(img_ids_list[b])
                if img_id in processed_images:
                    continue
                processed_images.add(img_id)

                patch_tokens = image_embeds[b, 1:, :]

                for j in range(min(3, target_bboxes.size(1))):
                    bbox = target_bboxes[b, j]
                    if (bbox < -50).any() or (bbox[0].item() <= 0):
                        continue

                    reg_feat, attn, patch_indices = model.reg_pool_from_bbox(image_embeds[b], bbox)
                    if patch_indices.numel() == 0:
                        continue

                    K = patch_indices.numel()
                    num_select = max(1, int(K * token_ratio))
                    if attn.numel() != K:
                        selected_local = torch.randperm(K, device=device)[:num_select]
                    else:
                        selected_local = torch.topk(attn, k=num_select, largest=True).indices
                    selected_patch_idx = patch_indices.index_select(0, selected_local)

                    unique_idx = []
                    for pidx in selected_patch_idx.tolist():
                        key = (img_id, int(pidx))
                        if key in processed_patches:
                            continue
                        processed_patches.add(key)
                        unique_idx.append(int(pidx))

                    if len(unique_idx) == 0:
                        continue

                    unique_idx_t = torch.tensor(unique_idx, device=device, dtype=torch.long)
                    tokens = patch_tokens.index_select(0, unique_idx_t)  # [N, 1024]
                    tokens = torch.nn.functional.normalize(tokens, dim=-1)
                    all_features.append(tokens.cpu().numpy())

    if len(all_features) == 0:
        raise RuntimeError(' bbox token： bbox，')

    features = np.concatenate(all_features, axis=0)
    print(f"✅  tokens: {features.shape[0]}，: {len(processed_images)}")
    return features


def build_visual_dictionary_faiss(features: np.ndarray, vd_size: int = 2048):
    try:
        import faiss
    except Exception as e:
        raise RuntimeError(' faiss， VD 。 faiss-gpu  faiss-cpu。') from e

    print(f"\n FAISS K-Means ：K={vd_size}")

    faiss.normalize_L2(features)
    dim = features.shape[1]

    kmeans = faiss.Kmeans(
        d=dim,
        k=vd_size,
        niter=300,
        nredo=5,
        verbose=True,
        gpu=torch.cuda.is_available(),
    )
    kmeans.train(features)
    centers = kmeans.centroids  # np.ndarray [K, 1024]
    print(f"✅ ：centers={centers.shape}")
    return centers


def save_vd(centers: np.ndarray, output_path: Path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        'dictionary': torch.from_numpy(centers),
        'size': int(centers.shape[0]),
        'dim': int(centers.shape[1]),
    }
    torch.save(payload, str(output_path))
    print(f"✅ VD ：{output_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True, help='')
    parser.add_argument('--checkpoint', required=True, help='Stage 1 ')
    parser.add_argument('--output_dir', default='output/vd', help='VD ')
    parser.add_argument('--device', default='cuda', help='')
    args = parser.parse_args()

    if hasattr(utils, 'load_config'):
        config = utils.load_config(args.config)
    else:
        yaml = YAML(typ='rt')
        with open(args.config, 'r') as f:
            config = yaml.load(f)
    config['use_vd'] = False
    config['use_nva'] = False
    device = torch.device(args.device)

    print('...')
    train_dataset, _ = create_dataset('re_bbox', config, evaluate=False)
    from torch.utils.data import DataLoader
    vd_batch_size = int(config.get('vd_batch_size', config.get('batch_size_train', 32)))
    num_workers = int(config.get('num_workers', 4))
    train_loader = DataLoader(
        train_dataset,
        batch_size=vd_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
        persistent_workers=bool(config.get('persistent_workers', True)) and (num_workers > 0),
        prefetch_factor=(int(config.get('prefetch_factor', 2)) if (num_workers > 0) else None),
    )
    print(f"### VD init DataLoader: bs={vd_batch_size}, num_workers={num_workers}")

    print(' Stage 1 ...')
    model = Bench(config=config)
    ckpt = torch.load(args.checkpoint, map_location='cpu')
    state_dict = ckpt['model'] if isinstance(ckpt, dict) and ('model' in ckpt) else ckpt
    model.load_state_dict(state_dict, strict=False)
    model = model.to(device)

    features = extract_bbox_patch_tokens(model, train_loader, device, config)
    vd_size = int(config.get('vd_size', 2048))
    centers = build_visual_dictionary_faiss(features, vd_size=vd_size)

    out = Path(args.output_dir)
    save_vd(centers, out / 'vd.pt')

    print('\n✅ VD ')


if __name__ == '__main__':
    main()
