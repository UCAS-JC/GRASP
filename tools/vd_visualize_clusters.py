
import argparse
from ruamel.yaml import YAML
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from PIL import Image

from models.model_re_bbox import Bench
from dataset import create_dataset
import utils


def _denormalize_to_pil(img_tensor: torch.Tensor):
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=img_tensor.device)[:, None, None]
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=img_tensor.device)[:, None, None]
    x = img_tensor * std + mean
    x = x.clamp(0, 1)
    x = (x * 255.0).to(torch.uint8)
    x = x.permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(x)


def _patch_crop(pil_img: Image.Image, patch_idx: int, grid_size: int):
    w, h = pil_img.size
    assert w == h, ''
    patch = w // grid_size
    gy = patch_idx // grid_size
    gx = patch_idx % grid_size
    x0 = gx * patch
    y0 = gy * patch
    return pil_img.crop((x0, y0, x0 + patch, y0 + patch))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--vd_path', required=True)
    parser.add_argument('--output_dir', default='output/vd_vis')

    parser.add_argument('--num_clusters', type=int, default=20)
    parser.add_argument('--topn', type=int, default=10)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='cuda')

    parser.add_argument('--max_images', type=int, default=0, help='>0  N ')
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    yaml = YAML(typ='rt')
    with open(args.config, 'r') as f:
        config = yaml.load(f)
    config['use_vd'] = False
    config['use_nva'] = False
    device = torch.device(args.device)

    payload = torch.load(args.vd_path, map_location='cpu')
    vd = payload['dictionary'] if isinstance(payload, dict) and 'dictionary' in payload else payload
    if not torch.is_tensor(vd):
        raise TypeError('vd_path ： Tensor  dictionary  dict')
    vd = vd.to(dtype=torch.float32)
    vd_norm = F.normalize(vd, dim=1)

    K = vd_norm.size(0)
    num_clusters = min(args.num_clusters, K)
    chosen = random.sample(range(K), k=num_clusters)

    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    best = {cid: [] for cid in chosen}

    train_dataset, _ = create_dataset('re_bbox', config, evaluate=False)

    from torch.utils.data import DataLoader
    vd_batch_size = int(config.get('vd_batch_size', 16))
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
    print(f"### VD vis DataLoader: bs={vd_batch_size}, num_workers={num_workers}")


    model = Bench(config=config)
    ckpt = torch.load(args.checkpoint, map_location='cpu')
    state_dict = ckpt['model'] if isinstance(ckpt, dict) and 'model' in ckpt else ckpt
    model.load_state_dict(state_dict, strict=False)
    model = model.to(device).eval()

    token_ratio = float(config.get('vd_token_ratio', config.get('nva_replace_ratio', 0.9)))

    processed_images = set()
    processed_patches = set()  # (img_id, patch_idx)

    def try_push(cid, sim_val, img_id, patch_idx, img_tensor_cpu):
        arr = best[cid]
        arr.append((float(sim_val), int(img_id), int(patch_idx), img_tensor_cpu))
        arr.sort(key=lambda x: x[0], reverse=True)
        if len(arr) > args.topn:
            arr.pop(-1)

    with torch.no_grad():
        for batch in tqdm(train_loader, desc='Searching nearest patches'):
            images, _, img_ids, sens, target_bboxes = batch
            images = images.to(device)
            target_bboxes = target_bboxes.to(device)

            if torch.is_tensor(img_ids):
                img_ids_list = img_ids.tolist()
            else:
                img_ids_list = list(img_ids)

            image_embeds, _ = model.get_vision_embeds(images)  # [B,145,1024]

            B = images.size(0)
            for b in range(B):
                img_id = int(img_ids_list[b])
                if img_id in processed_images:
                    continue
                processed_images.add(img_id)

                patch_tokens = image_embeds[b, 1:, :]  # [144,1024]
                grid_size = int(math.sqrt(patch_tokens.size(0)))

                candidate_patch_idx = []
                for j in range(min(3, target_bboxes.size(1))):
                    bbox = target_bboxes[b, j]
                    if (bbox < -50).any() or (bbox[0].item() <= 0):
                        continue

                    _, attn, patch_indices = model.reg_pool_from_bbox(image_embeds[b], bbox)
                    if patch_indices.numel() == 0:
                        continue

                    Kroi = patch_indices.numel()
                    num_select = max(1, int(Kroi * token_ratio))
                    if attn.numel() != Kroi:
                        sel_local = torch.randperm(Kroi, device=device)[:num_select]
                    else:
                        sel_local = torch.topk(attn, k=num_select, largest=True).indices
                    sel_patch = patch_indices.index_select(0, sel_local)

                    for pidx in sel_patch.tolist():
                        key = (img_id, int(pidx))
                        if key in processed_patches:
                            continue
                        processed_patches.add(key)
                        candidate_patch_idx.append(int(pidx))

                if len(candidate_patch_idx) == 0:
                    continue

                idx_t = torch.tensor(candidate_patch_idx, device=device, dtype=torch.long)
                toks = patch_tokens.index_select(0, idx_t)  # [N,1024]
                toks = F.normalize(toks, dim=1)

                centers = vd_norm[torch.tensor(chosen, dtype=torch.long)]  # [C,1024] on CPU
                centers = centers.to(device)
                sims = torch.matmul(toks, centers.t())  # [N,C]

                img_cpu = images[b].detach().cpu()

                for cpos, cid in enumerate(chosen):
                    sim_col = sims[:, cpos]
                    top_vals, top_idx = torch.topk(sim_col, k=min(args.topn, sim_col.numel()), largest=True)
                    for sv, ti in zip(top_vals.tolist(), top_idx.tolist()):
                        patch_idx = candidate_patch_idx[int(ti)]
                        try_push(cid, sv, img_id, patch_idx, img_cpu)

            if args.max_images > 0 and len(processed_images) >= args.max_images:
                break

    for cid in chosen:
        cdir = out_root / f'cluster_{cid:04d}'
        cdir.mkdir(parents=True, exist_ok=True)
        items = best[cid]
        for rank, (sv, img_id, patch_idx, img_cpu) in enumerate(items):
            pil = _denormalize_to_pil(img_cpu)
            crop = _patch_crop(pil, patch_idx, grid_size=12)
            save_path = cdir / f'rank_{rank:02d}_sim_{sv:.4f}_img_{img_id}_patch_{patch_idx:03d}.png'
            crop.save(save_path)

        meta = cdir / 'meta.txt'
        with meta.open('w', encoding='utf-8') as f:
            for rank, (sv, img_id, patch_idx, _) in enumerate(items):
                f.write(f'{rank}\tsim={sv:.6f}\timg_id={img_id}\tpatch_idx={patch_idx}\n')

    print(f'✅ ： = {out_root}')


if __name__ == '__main__':
    main()
