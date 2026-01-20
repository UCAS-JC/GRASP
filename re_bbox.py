import argparse
import os
import sys
import math

# import ruamel.yaml as yaml
from ruamel.yaml import YAML
import numpy as np
import random
import time
import datetime
import json
from pathlib import Path

import torch
import torch.nn.functional as F
import torch.backends.cudnn as cudnn
import torch.distributed as dist

from models.model_re_bbox import Bench
import logging
import gc

from models.tokenization_bert import BertTokenizer
from models.tokenization_roberta import RobertaTokenizer

import utils
from utils.nta import NTAAugmenter
from dataset import create_dataset, create_sampler, create_loader
from scheduler import create_scheduler
from optim import create_optimizer


def train(
    model,
    data_loader,
    optimizer,
    tokenizer,
    epoch,
    device,
    scheduler,
    config,
    global_step_start: int = 0,
    step_callback=None,
):
    model.train()

    use_amp = bool(config.get('use_amp', False)) and (device.type == 'cuda')
    amp_dtype_str = str(config.get('amp_dtype', 'fp16')).lower()
    amp_dtype = torch.bfloat16 if amp_dtype_str == 'bf16' else torch.float16
    use_scaler = use_amp and (amp_dtype == torch.float16)
    scaler = torch.amp.GradScaler('cuda', enabled=use_scaler)
    torch.autograd.set_detect_anomaly(False)
    
    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', utils.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    metric_logger.add_meter('loss_itm', utils.SmoothedValue(window_size=1, fmt='{value:.4f}'))

    if bool(config.get('log_detail', False)):
        metric_logger.add_meter('sim_itc_pos', utils.SmoothedValue(window_size=1, fmt='{value:.4f}'))
        metric_logger.add_meter('sim_itc_neg', utils.SmoothedValue(window_size=1, fmt='{value:.4f}'))
        metric_logger.add_meter('sim_nta', utils.SmoothedValue(window_size=1, fmt='{value:.4f}'))
        metric_logger.add_meter('sim_nva', utils.SmoothedValue(window_size=1, fmt='{value:.4f}'))
        metric_logger.add_meter('sim_ritc_pos', utils.SmoothedValue(window_size=1, fmt='{value:.4f}'))
        metric_logger.add_meter('sim_ritc_neg', utils.SmoothedValue(window_size=1, fmt='{value:.4f}'))

    metric_logger.add_meter('loss_itc', utils.SmoothedValue(window_size=1, fmt='{value:.4f}'))
    if config.get('use_region_itc', False):
        metric_logger.add_meter('loss_ritc', utils.SmoothedValue(window_size=1, fmt='{value:.4f}'))
    if config.get('use_rank_loss', False):
        metric_logger.add_meter('loss_rank', utils.SmoothedValue(window_size=1, fmt='{value:.4f}'))
    metric_logger.add_meter('loss', utils.SmoothedValue(window_size=1, fmt='{value:.4f}'))
    metric_logger.add_meter('loss_bb', utils.SmoothedValue(window_size=1, fmt='{value:.4f}'))
    if config.get('use_spatial_loss', False):
        metric_logger.add_meter('loss_spatial', utils.SmoothedValue(window_size=1, fmt='{value:.4f}'))
    
    nta_augmenter = NTAAugmenter(num_replace=int(config.get('nta_num_replacements', 5))) \
        if config.get('use_nta', False) else None

    eval_save_steps = int(config.get('eval_save_steps', 0))

    header = 'Train Epoch: [{}]'.format(epoch)
    print_freq = 50
    step_size = 100
    for i, (image, text, idx, sens, target_bboxes) in enumerate(metric_logger.log_every(data_loader, print_freq, header)):

        sens = [list(i) for i in zip(*sens)]

        batch_length = idx.size(0)
        image = image.to(device, non_blocking=True)
        idx = idx.to(device, non_blocking=True)
        caption = tokenizer(text, padding='longest', max_length=config['max_tokens'], return_tensors="pt").to(device)

        if nta_augmenter is not None:
            text_nta = [nta_augmenter.augment(t) for t in text]
            caption_nta = tokenizer(text_nta, padding='longest', max_length=config['max_tokens'], return_tensors="pt").to(device)
        else:
            caption_nta = None


        pair_img_idx = []
        pair_j = []
        pair_bboxes = []
        pair_sentences = []
        for b in range(batch_length):
            for j in range(3):
                if target_bboxes[b][j][0] > 0 and sens[b][j] != 'NONE':
                    pair_img_idx.append(b)
                    pair_j.append(j)
                    pair_bboxes.append(target_bboxes[b][j])
                    pair_sentences.append(sens[b][j])

        if len(pair_sentences) > 0:
            pair_text = tokenizer(pair_sentences, padding='longest', max_length=config['max_tokens'], return_tensors="pt").to(device)
            pair_img_idx_t = torch.tensor(pair_img_idx, dtype=torch.long, device=device)
            pair_j_t = torch.tensor(pair_j, dtype=torch.long, device=device)
            pair_bbox_t = torch.stack(pair_bboxes, dim=0).to(device)

            stride = int(config['batch_size_train'])
            rank = utils.get_rank()
            gid = (rank * stride + pair_img_idx_t) * 3 + pair_j_t

            pair_batch = {
                'img_idx': pair_img_idx_t,
                'j': pair_j_t,
                'bbox': pair_bbox_t,
                'text_ids': pair_text.input_ids,
                'text_atts': pair_text.attention_mask,
                'gid': gid,
            }
        else:
            pair_batch = {
                'img_idx': torch.empty((0,), dtype=torch.long, device=device),
                'j': torch.empty((0,), dtype=torch.long, device=device),
                'bbox': torch.empty((0, 4), dtype=target_bboxes.dtype, device=device),
                'text_ids': torch.empty((0, 1), dtype=torch.long, device=device),
                'text_atts': torch.empty((0, 1), dtype=torch.long, device=device),
                'gid': torch.empty((0,), dtype=torch.long, device=device),
            }

        with torch.amp.autocast(device_type='cuda', enabled=use_amp, dtype=amp_dtype):
            outputs = model(
                image,
                caption.input_ids,
                caption.attention_mask,
                idx=idx,
                pair=pair_batch,
                nta_text_ids=(caption_nta.input_ids if caption_nta is not None else None),
                nta_text_atts=(caption_nta.attention_mask if caption_nta is not None else None),
                bboxes=target_bboxes.to(device),
                return_stats=bool(config.get('log_detail', False)),
            )

        loss_itc = outputs['loss_itc']
        loss_itm = outputs['loss_itm']
        loss_bb = outputs.get('loss_bb', None)
        loss_spatial = outputs.get('loss_spatial', None)
        loss_ritc = outputs.get('loss_ritc', None)
        loss_rank = outputs.get('loss_rank', None)

        if bool(config.get('log_detail', False)):
            sim_itc_pos = outputs.get('sim_itc_pos', None)
            sim_itc_neg = outputs.get('sim_itc_neg', None)
            sim_nta = outputs.get('sim_nta', None)
            sim_nva = outputs.get('sim_nva', None)
            sim_ritc_pos = outputs.get('sim_ritc_pos', None)
            sim_ritc_neg = outputs.get('sim_ritc_neg', None)

            if sim_itc_pos is not None:
                metric_logger.meters['sim_itc_pos'].update(sim_itc_pos.item())
            if sim_itc_neg is not None:
                metric_logger.meters['sim_itc_neg'].update(sim_itc_neg.item())
            if sim_nta is not None:
                metric_logger.meters['sim_nta'].update(sim_nta.item())
            if sim_nva is not None:
                metric_logger.meters['sim_nva'].update(sim_nva.item())
            if sim_ritc_pos is not None:
                metric_logger.meters['sim_ritc_pos'].update(sim_ritc_pos.item())
            if sim_ritc_neg is not None:
                metric_logger.meters['sim_ritc_neg'].update(sim_ritc_neg.item())


        itc_weight = float(config.get('itc_weight', 1.0))
        itm_weight = float(config.get('itm_weight', 1.0))
        grounding_weight = float(config.get('grounding_weight', 0.1))

        loss = itc_weight * loss_itc + itm_weight * loss_itm
        if loss_bb is not None:
            loss = loss + grounding_weight * loss_bb
        if config.get('use_region_itc', False) and (loss_ritc is not None):
            loss = loss + float(config.get('region_itc_weight', 1.0)) * loss_ritc
        if config.get('use_rank_loss', False) and (loss_rank is not None):
            loss = loss + float(config.get('rank_loss_weight', 1.0)) * loss_rank
        if config.get('use_spatial_loss', False) and (loss_spatial is not None):
            loss = loss + loss_spatial
        

        
        optimizer.zero_grad()

        if scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        scheduler.step()

        global_step = int(global_step_start) + int(i) + 1
        if (eval_save_steps > 0) and (global_step % eval_save_steps == 0) and (step_callback is not None):
            step_callback(global_step=global_step, epoch=epoch, step_in_epoch=i)

        metric_logger.update(loss=loss.item())
        metric_logger.update(loss_itm=loss_itm.item())
        metric_logger.update(loss_itc=loss_itc.item())
        if config.get('use_region_itc', False) and (loss_ritc is not None):
            metric_logger.update(loss_ritc=float(loss_ritc.item()))
        if config.get('use_rank_loss', False) and (loss_rank is not None):
            metric_logger.update(loss_rank=float(loss_rank.item()))
        if 'loss_bb' in locals() and loss_bb is not None:
            metric_logger.update(loss_bb=float(loss_bb.item()))
        else:
            metric_logger.update(loss_bb=0.0)

        if config.get('use_spatial_loss', False) and ('loss_spatial' in locals()) and (loss_spatial is not None):
            metric_logger.update(loss_spatial=float(loss_spatial.item()))

        metric_logger.update(lr=optimizer.param_groups[0]["lr"])


    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger.global_avg())     
    return {k: "{:.5f}".format(meter.global_avg) for k, meter in metric_logger.meters.items()}




@torch.no_grad()
def evaluation(model, data_loader, tokenizer, device, config):
    """ HCCM  rerank ：

    - score_matrix  CPU (float32, init=-100)
    -  batch，topk  cross-encoder(fusion) 
    -  autocast  fp16（ model.half()  dtype）

    ： test path / max_tokens / k_test(topk)。
    """

    eval_distributed = bool(config.get('eval_distributed', False))

    if args.distributed and (not utils.is_main_process()) and (not eval_distributed):
        dist.barrier()
        return None, None

    if args.distributed and eval_distributed:
        return evaluation_distributed_memmap(model, data_loader, tokenizer, device, config)

    model.eval()

    eval_amp = bool(config.get('eval_amp', True))

    def autocast_cm(enabled: bool):
        if hasattr(torch, 'amp') and hasattr(torch.amp, 'autocast'):
            return torch.amp.autocast(device_type='cuda', enabled=enabled)
        return torch.cuda.amp.autocast(enabled=enabled)
    topk = int(config['k_test'])
    load_batch_t2i = int(config.get('eval_load_batch_t2i', 512))
    load_batch_i2t = int(config.get('eval_load_batch_i2t', 256))

    print('Computing features for evaluation...')
    start_time = time.time()

    texts = data_loader.dataset.text
    num_text = len(texts)
    text_bs = config['batch_size_test_text']

    text_feats = []   # token-level (for fusion)
    text_embeds = []  # cls-level projected+norm (for sim)
    text_atts = []

    for i in range(0, num_text, text_bs):
        batch_text = texts[i: min(num_text, i + text_bs)]

        text_input = tokenizer(
            batch_text,
            padding='max_length',
            truncation=True,
            max_length=config['max_tokens'],
            return_tensors='pt',
        ).to(device)

        with autocast_cm(eval_amp):
            text_output = model.text_encoder(
                text_input.input_ids,
                attention_mask=text_input.attention_mask,
                mode='text',
            )
            token_feat = text_output.last_hidden_state
            cls_embed = F.normalize(model.text_proj(token_feat[:, 0, :]))

        text_feats.append(token_feat.cpu())
        text_embeds.append(cls_embed.cpu())
        text_atts.append(text_input.attention_mask.cpu())

    text_feats = torch.cat(text_feats, dim=0)        # [Nt, L, D]
    text_embeds = torch.cat(text_embeds, dim=0)      # [Nt, d]
    text_atts = torch.cat(text_atts, dim=0)          # [Nt, L]

    image_feats = []   # token-level (for fusion)
    image_embeds = []  # cls-level projected+norm (for sim)

    for image, img_id in data_loader:
        image = image.to(device, non_blocking=True)
        with autocast_cm(eval_amp):
            img_tokens = model.vision_encoder(image)
            img_cls = F.normalize(model.vision_proj(img_tokens[:, 0, :]), dim=-1)

        image_feats.append(img_tokens.cpu())
        image_embeds.append(img_cls.cpu())

    image_feats = torch.cat(image_feats, dim=0)      # [Ni, P, D]
    image_embeds = torch.cat(image_embeds, dim=0)    # [Ni, d]

    print('Image embedding over ...')

    @torch.no_grad()
    def compute_score_matrix_i2t(img_feat, img_embeds, text_feat, text_tokens, text_attn_mask, load_batch=256):
        """Images->Text， HCCM compute_score_matrix_i2t"""
        log_every = 50
        score_matrix = torch.full(
            (img_feat.size(0), text_feat.size(0)),
            -100.0,
            device='cpu',
            dtype=torch.float32,
        )

        # HCCM: encoder_batch = load_batch // topk
        encoder_batch = max(1, load_batch // topk)
        num_batches = (img_feat.size(0) + load_batch - 1) // load_batch

        for bi in range(num_batches):
            if (bi % log_every == 0) or (bi == num_batches - 1):
                start_idx_log = bi * load_batch
                end_idx_log = min((bi + 1) * load_batch, img_feat.size(0))
                print(
                    f"[eval][i2t] outer batch {bi + 1}/{num_batches} | "
                    f"images {start_idx_log}:{end_idx_log} | "
                    f"load_batch={load_batch}, topk(k_test)={topk}",
                    flush=True,
                )
            start_idx = bi * load_batch
            end_idx = min((bi + 1) * load_batch, img_feat.size(0))

            img_feat_batch = img_feat[start_idx:end_idx].to(device, non_blocking=True)
            img_embeds_batch = img_embeds[start_idx:end_idx].to(device, non_blocking=True)

            with autocast_cm(eval_amp):
                sim_matrix_batch = img_feat_batch @ text_feat.t().to(device)
                topk_sim, topk_idx = sim_matrix_batch.topk(k=topk, dim=1)

                cur_batch_size = end_idx - start_idx
                num_inner = (cur_batch_size + encoder_batch - 1) // encoder_batch

                for j in range(num_inner):
                    inner_start = j * encoder_batch
                    inner_end = min((j + 1) * encoder_batch, cur_batch_size)
                    inner_bs = inner_end - inner_start

                    cur_img_embeds = img_embeds_batch[inner_start:inner_end]
                    cur_topk_idx = topk_idx[inner_start:inner_end]

                    topk_idx_flat = cur_topk_idx.reshape(-1).cpu()
                    text_embeds_batch = text_tokens[topk_idx_flat].to(device, non_blocking=True)
                    text_attn_batch = text_attn_mask[topk_idx_flat].to(device, non_blocking=True)

                    img_embeds_expand = cur_img_embeds.unsqueeze(1).expand(-1, topk, -1, -1)
                    img_embeds_expand = img_embeds_expand.reshape(-1, cur_img_embeds.size(1), cur_img_embeds.size(2))
                    encoder_att = torch.ones(img_embeds_expand.size()[:-1], dtype=torch.long, device=device)

                    output = model.text_encoder(
                        encoder_embeds=text_embeds_batch,
                        attention_mask=text_attn_batch,
                        encoder_hidden_states=img_embeds_expand,
                        encoder_attention_mask=encoder_att,
                        return_dict=True,
                        mode='fusion',
                    )

                    score = model.itm_head(output.last_hidden_state[:, 0, :])[:, 1]
                    score = score.reshape(inner_bs, topk)

                    rows = torch.arange(start_idx + inner_start, start_idx + inner_end, device='cpu')
                    rows = rows.unsqueeze(1).expand(-1, topk)
                    score_matrix[rows, cur_topk_idx.cpu()] = score.float().cpu()

        return score_matrix

    @torch.no_grad()
    def compute_score_matrix_t2i(img_feat, img_embeds, text_feat, text_tokens, text_attn_mask, load_batch=512):
        """Text->Images， HCCM compute_score_matrix_t2i"""
        log_every = 50
        score_matrix = torch.full(
            (text_feat.size(0), img_feat.size(0)),
            -100.0,
            device='cpu',
            dtype=torch.float32,
        )

        # HCCM: encoder_batch = (load_batch // topk) * 2
        encoder_batch = max(1, (load_batch // topk) * 2)
        num_batches = (text_feat.size(0) + load_batch - 1) // load_batch

        for bi in range(num_batches):
            if (bi % log_every == 0) or (bi == num_batches - 1):
                start_idx_log = bi * load_batch
                end_idx_log = min((bi + 1) * load_batch, text_feat.size(0))
                print(
                    f"[eval][t2i] outer batch {bi + 1}/{num_batches} | "
                    f"texts {start_idx_log}:{end_idx_log} | "
                    f"load_batch={load_batch}, topk(k_test)={topk}",
                    flush=True,
                )
            start_idx = bi * load_batch
            end_idx = min((bi + 1) * load_batch, text_feat.size(0))

            text_feat_batch = text_feat[start_idx:end_idx].to(device, non_blocking=True)
            text_tokens_batch = text_tokens[start_idx:end_idx].to(device, non_blocking=True)
            text_attn_batch = text_attn_mask[start_idx:end_idx].to(device, non_blocking=True)

            with autocast_cm(eval_amp):
                sim_matrix_batch = text_feat_batch @ img_feat.t().to(device)
                topk_sim, topk_idx = sim_matrix_batch.topk(k=topk, dim=1)

                cur_batch_size = end_idx - start_idx
                num_inner = (cur_batch_size + encoder_batch - 1) // encoder_batch

                for j in range(num_inner):
                    inner_start = j * encoder_batch
                    inner_end = min((j + 1) * encoder_batch, cur_batch_size)
                    inner_bs = inner_end - inner_start

                    cur_text_tokens = text_tokens_batch[inner_start:inner_end]
                    cur_text_attn = text_attn_batch[inner_start:inner_end]
                    cur_topk_idx = topk_idx[inner_start:inner_end]

                    topk_idx_flat = cur_topk_idx.reshape(-1).cpu()
                    encoder_output = img_embeds[topk_idx_flat].to(device, non_blocking=True)
                    encoder_att = torch.ones(encoder_output.size()[:-1], dtype=torch.long, device=device)

                    text_embeds_expand = cur_text_tokens.unsqueeze(1).expand(-1, topk, -1, -1)
                    text_embeds_expand = text_embeds_expand.reshape(-1, cur_text_tokens.size(1), cur_text_tokens.size(2))
                    text_attn_expand = cur_text_attn.unsqueeze(1).expand(-1, topk, -1)
                    text_attn_expand = text_attn_expand.reshape(-1, cur_text_attn.size(1))

                    output = model.text_encoder(
                        encoder_embeds=text_embeds_expand,
                        attention_mask=text_attn_expand,
                        encoder_hidden_states=encoder_output,
                        encoder_attention_mask=encoder_att,
                        return_dict=True,
                        mode='fusion',
                    )

                    score = model.itm_head(output.last_hidden_state[:, 0, :])[:, 1]
                    score = score.reshape(inner_bs, topk)

                    rows = torch.arange(start_idx + inner_start, start_idx + inner_end, device='cpu')
                    rows = rows.unsqueeze(1).expand(-1, topk)
                    score_matrix[rows, cur_topk_idx.cpu()] = score.float().cpu()

        return score_matrix

    score_i2t = compute_score_matrix_i2t(
        img_feat=image_embeds,
        img_embeds=image_feats,
        text_feat=text_embeds,
        text_tokens=text_feats,
        text_attn_mask=text_atts,
        load_batch=load_batch_i2t,
    )
    print('i2t score over ...')

    score_t2i = compute_score_matrix_t2i(
        img_feat=image_embeds,
        img_embeds=image_feats,
        text_feat=text_embeds,
        text_tokens=text_feats,
        text_attn_mask=text_atts,
        load_batch=load_batch_t2i,
    )

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('Evaluation time {}'.format(total_time_str))

    if args.distributed:
        dist.barrier()

    return score_i2t.numpy(), score_t2i.numpy()




@torch.no_grad()
def evaluation_distributed_memmap(model, data_loader, tokenizer, device, config):
    """（ topk/max_tokens/）。

    ：
    - i2t、t2i ： outer batch  rank 。
    -  tensor  GPU/CPU 、 rank0-only ， numpy memmap：
      - token-level （text_feats/image_feats） mask ， rank 。
      - score_matrix ，rank0  memmap  itm_eval。

    ：
    - “/”，。
    -  eval_amp、、topk/max_tokens ，。
    """

    assert args.distributed, 'evaluation_distributed_memmap requires distributed launch'

    model.eval()

    eval_amp = bool(config.get('eval_amp', True))

    def autocast_cm(enabled: bool):
        if hasattr(torch, 'amp') and hasattr(torch.amp, 'autocast'):
            return torch.amp.autocast(device_type='cuda', enabled=enabled)
        return torch.cuda.amp.autocast(enabled=enabled)

    rank = utils.get_rank()
    world_size = utils.get_world_size()

    topk = int(config['k_test'])
    load_batch_t2i = int(config.get('eval_load_batch_t2i', 512))
    load_batch_i2t = int(config.get('eval_load_batch_i2t', 256))

    cache_dir = str(config.get('eval_cache_dir', ''))
    if not cache_dir or cache_dir.strip() == '':
        cache_dir = os.path.join(args.output_dir, 'eval_cache')
    cache_reuse = bool(config.get('eval_cache_reuse', False))
    if utils.is_main_process():
        os.makedirs(cache_dir, exist_ok=True)
    dist.barrier()

    texts = data_loader.dataset.text
    num_text = len(texts)
    num_image = len(data_loader.dataset)
    max_tokens = int(config['max_tokens'])
    embed_dim = int(config['embed_dim'])

    meta = None
    if utils.is_main_process():
        # text hidden size
        dummy = tokenizer(
            [texts[0]],
            padding='max_length',
            truncation=True,
            max_length=max_tokens,
            return_tensors='pt',
        ).to(device)
        with autocast_cm(eval_amp):
            out = model.text_encoder(
                dummy.input_ids,
                attention_mask=dummy.attention_mask,
                mode='text',
            )
            text_hidden = int(out.last_hidden_state.shape[-1])

        # image token size
        first_batch = next(iter(data_loader))
        first_img = first_batch[0].to(device, non_blocking=True)
        with autocast_cm(eval_amp):
            img_tokens = model.vision_encoder(first_img)
            img_tokens_len = int(img_tokens.shape[1])
            img_dim = int(img_tokens.shape[-1])

        meta = dict(
            num_text=num_text,
            num_image=num_image,
            max_tokens=max_tokens,
            embed_dim=embed_dim,
            text_hidden=text_hidden,
            img_tokens_len=img_tokens_len,
            img_dim=img_dim,
            eval_amp=eval_amp,
        )

    obj_list = [meta]
    dist.broadcast_object_list(obj_list, src=0)
    meta = obj_list[0]

    num_text = int(meta['num_text'])
    num_image = int(meta['num_image'])
    max_tokens = int(meta['max_tokens'])
    embed_dim = int(meta['embed_dim'])
    text_hidden = int(meta['text_hidden'])
    img_tokens_len = int(meta['img_tokens_len'])
    img_dim = int(meta['img_dim'])
    eval_amp = bool(meta['eval_amp'])

    feat_dtype = np.float16 if eval_amp else np.float32
    embed_dtype = np.float16 if eval_amp else np.float32
    att_dtype = np.int64

    text_feats_path = os.path.join(cache_dir, f'text_feats_{num_text}x{max_tokens}x{text_hidden}_{"fp16" if feat_dtype==np.float16 else "fp32"}.dat')
    text_embeds_path = os.path.join(cache_dir, f'text_embeds_{num_text}x{embed_dim}_{"fp16" if embed_dtype==np.float16 else "fp32"}.dat')
    text_atts_path = os.path.join(cache_dir, f'text_atts_{num_text}x{max_tokens}_int64.dat')

    image_feats_path = os.path.join(cache_dir, f'image_feats_{num_image}x{img_tokens_len}x{img_dim}_{"fp16" if feat_dtype==np.float16 else "fp32"}.dat')
    image_embeds_path = os.path.join(cache_dir, f'image_embeds_{num_image}x{embed_dim}_{"fp16" if embed_dtype==np.float16 else "fp32"}.dat')

    score_i2t_path = os.path.join(cache_dir, f'score_i2t_{num_image}x{num_text}_fp32.dat')
    score_t2i_path = os.path.join(cache_dir, f'score_t2i_{num_text}x{num_image}_fp32.dat')

    if utils.is_main_process():
        def _ensure_memmap(path, dtype, shape):
            if (not cache_reuse) and os.path.exists(path):
                try:
                    os.remove(path)
                except Exception:
                    pass
            if not os.path.exists(path):
                mm = np.memmap(path, dtype=dtype, mode='w+', shape=shape)
                mm.flush()
                del mm

        _ensure_memmap(text_feats_path, feat_dtype, (num_text, max_tokens, text_hidden))
        _ensure_memmap(text_embeds_path, embed_dtype, (num_text, embed_dim))
        _ensure_memmap(text_atts_path, att_dtype, (num_text, max_tokens))

        _ensure_memmap(image_feats_path, feat_dtype, (num_image, img_tokens_len, img_dim))
        _ensure_memmap(image_embeds_path, embed_dtype, (num_image, embed_dim))

        def _init_score(path, shape):
            mm = np.memmap(path, dtype=np.float32, mode='w+', shape=shape)
            chunk = 256
            for st in range(0, shape[0], chunk):
                mm[st:st+chunk, :] = -100.0
            mm.flush()
            del mm

        _init_score(score_i2t_path, (num_image, num_text))
        _init_score(score_t2i_path, (num_text, num_image))

    dist.barrier()

    text_feats_mm = np.memmap(text_feats_path, dtype=feat_dtype, mode='r+', shape=(num_text, max_tokens, text_hidden))
    text_embeds_mm = np.memmap(text_embeds_path, dtype=embed_dtype, mode='r+', shape=(num_text, embed_dim))
    text_atts_mm = np.memmap(text_atts_path, dtype=att_dtype, mode='r+', shape=(num_text, max_tokens))

    image_feats_mm = np.memmap(image_feats_path, dtype=feat_dtype, mode='r+', shape=(num_image, img_tokens_len, img_dim))
    image_embeds_mm = np.memmap(image_embeds_path, dtype=embed_dtype, mode='r+', shape=(num_image, embed_dim))

    # =========================
    # =========================
    if utils.is_main_process():
        print(f"[eval][dist] extracting text features: Nt={num_text}, L={max_tokens}, world_size={world_size}", flush=True)

    text_bs = int(config['batch_size_test_text'])
    for i in range(rank * text_bs, num_text, text_bs * world_size):
        batch_text = texts[i: min(num_text, i + text_bs)]
        if len(batch_text) == 0:
            continue

        text_input = tokenizer(
            batch_text,
            padding='max_length',
            truncation=True,
            max_length=max_tokens,
            return_tensors='pt',
        ).to(device)

        with autocast_cm(eval_amp):
            text_output = model.text_encoder(
                text_input.input_ids,
                attention_mask=text_input.attention_mask,
                mode='text',
            )
            token_feat = text_output.last_hidden_state  # [b, L, text_hidden]
            cls_embed = F.normalize(model.text_proj(token_feat[:, 0, :]))  # [b, embed_dim]

        token_np = token_feat.detach().cpu().numpy().astype(feat_dtype, copy=False)
        cls_np = cls_embed.detach().cpu().numpy().astype(embed_dtype, copy=False)
        att_np = text_input.attention_mask.detach().cpu().numpy().astype(att_dtype, copy=False)

        text_feats_mm[i:i+len(batch_text)] = token_np
        text_embeds_mm[i:i+len(batch_text)] = cls_np
        text_atts_mm[i:i+len(batch_text)] = att_np

    text_feats_mm.flush(); text_embeds_mm.flush(); text_atts_mm.flush()
    dist.barrier()

    # =========================
    # =========================
    if utils.is_main_process():
        print(f"[eval][dist] extracting image features: Ni={num_image}, world_size={world_size}", flush=True)

    global_idx = 0
    for image, img_id in data_loader:
        bsz = int(image.shape[0])
        image = image.to(device, non_blocking=True)

        for j in range(bsz):
            cur_idx = global_idx + j
            if (cur_idx % world_size) != rank:
                continue
            cur_img = image[j:j+1]
            with autocast_cm(eval_amp):
                img_tokens = model.vision_encoder(cur_img)  # [1, P, img_dim]
                img_cls = F.normalize(model.vision_proj(img_tokens[:, 0, :]), dim=-1)  # [1, embed_dim]

            image_feats_mm[cur_idx] = img_tokens.detach().cpu().numpy().astype(feat_dtype, copy=False)[0]
            image_embeds_mm[cur_idx] = img_cls.detach().cpu().numpy().astype(embed_dtype, copy=False)[0]

        global_idx += bsz

    image_feats_mm.flush(); image_embeds_mm.flush()
    dist.barrier()

    if utils.is_main_process():
        print('[eval][dist] feature extraction done; start rerank scoring...', flush=True)

    text_embeds_gpu = torch.from_numpy(np.asarray(text_embeds_mm)).to(device, non_blocking=True)
    image_embeds_gpu = torch.from_numpy(np.asarray(image_embeds_mm)).to(device, non_blocking=True)

    score_i2t_mm = np.memmap(score_i2t_path, dtype=np.float32, mode='r+', shape=(num_image, num_text))
    score_t2i_mm = np.memmap(score_t2i_path, dtype=np.float32, mode='r+', shape=(num_text, num_image))

    # =========================
    # =========================
    log_every = int(config.get('eval_log_every', 50))
    encoder_batch_i2t = max(1, load_batch_i2t // topk)
    num_batches_i2t = (num_image + load_batch_i2t - 1) // load_batch_i2t

    for bi in range(rank, num_batches_i2t, world_size):
        if (bi % log_every == 0) or (bi == num_batches_i2t - 1):
            print(f"[eval][i2t][rank {rank}/{world_size}] outer batch {bi + 1}/{num_batches_i2t}", flush=True)

        start_idx = bi * load_batch_i2t
        end_idx = min((bi + 1) * load_batch_i2t, num_image)

        img_feat_batch = torch.from_numpy(np.asarray(image_embeds_mm[start_idx:end_idx])).to(device, non_blocking=True)
        img_embeds_batch = torch.from_numpy(np.asarray(image_feats_mm[start_idx:end_idx])).to(device, non_blocking=True)

        with autocast_cm(eval_amp):
            sim_matrix_batch = img_feat_batch @ text_embeds_gpu.t()
            topk_sim, topk_idx = sim_matrix_batch.topk(k=topk, dim=1)

            cur_batch_size = end_idx - start_idx
            num_inner = (cur_batch_size + encoder_batch_i2t - 1) // encoder_batch_i2t

            for j in range(num_inner):
                inner_start = j * encoder_batch_i2t
                inner_end = min((j + 1) * encoder_batch_i2t, cur_batch_size)
                inner_bs = inner_end - inner_start

                cur_img_embeds = img_embeds_batch[inner_start:inner_end]
                cur_topk_idx = topk_idx[inner_start:inner_end]

                topk_idx_flat = cur_topk_idx.reshape(-1).detach().cpu().numpy().astype('int64', copy=False)

                text_tokens_np = np.asarray(text_feats_mm[topk_idx_flat])
                text_attn_np = np.asarray(text_atts_mm[topk_idx_flat])
                text_tokens_batch = torch.from_numpy(text_tokens_np).to(device, non_blocking=True)
                text_attn_batch = torch.from_numpy(text_attn_np).to(device, non_blocking=True)

                img_embeds_expand = cur_img_embeds.unsqueeze(1).expand(-1, topk, -1, -1)
                img_embeds_expand = img_embeds_expand.reshape(-1, cur_img_embeds.size(1), cur_img_embeds.size(2))
                encoder_att = torch.ones(img_embeds_expand.size()[:-1], dtype=torch.long, device=device)

                output = model.text_encoder(
                    encoder_embeds=text_tokens_batch,
                    attention_mask=text_attn_batch,
                    encoder_hidden_states=img_embeds_expand,
                    encoder_attention_mask=encoder_att,
                    return_dict=True,
                    mode='fusion',
                )

                score = model.itm_head(output.last_hidden_state[:, 0, :])[:, 1]
                score = score.reshape(inner_bs, topk).float().detach().cpu().numpy()

                rows = np.arange(start_idx + inner_start, start_idx + inner_end, dtype=np.int64)[:, None]
                cols = cur_topk_idx.detach().cpu().numpy().astype(np.int64, copy=False)
                score_i2t_mm[rows, cols] = score

    score_i2t_mm.flush()
    dist.barrier()

    if utils.is_main_process():
        print('[eval][dist] i2t score over ...', flush=True)

    # =========================
    # =========================
    encoder_batch_t2i = max(1, (load_batch_t2i // topk) * 2)
    num_batches_t2i = (num_text + load_batch_t2i - 1) // load_batch_t2i

    for bi in range(rank, num_batches_t2i, world_size):
        if (bi % log_every == 0) or (bi == num_batches_t2i - 1):
            print(f"[eval][t2i][rank {rank}/{world_size}] outer batch {bi + 1}/{num_batches_t2i}", flush=True)

        start_idx = bi * load_batch_t2i
        end_idx = min((bi + 1) * load_batch_t2i, num_text)

        text_feat_batch = torch.from_numpy(np.asarray(text_embeds_mm[start_idx:end_idx])).to(device, non_blocking=True)
        text_tokens_batch = torch.from_numpy(np.asarray(text_feats_mm[start_idx:end_idx])).to(device, non_blocking=True)
        text_attn_batch = torch.from_numpy(np.asarray(text_atts_mm[start_idx:end_idx])).to(device, non_blocking=True)

        with autocast_cm(eval_amp):
            sim_matrix_batch = text_feat_batch @ image_embeds_gpu.t()
            topk_sim, topk_idx = sim_matrix_batch.topk(k=topk, dim=1)

            cur_batch_size = end_idx - start_idx
            num_inner = (cur_batch_size + encoder_batch_t2i - 1) // encoder_batch_t2i

            for j in range(num_inner):
                inner_start = j * encoder_batch_t2i
                inner_end = min((j + 1) * encoder_batch_t2i, cur_batch_size)
                inner_bs = inner_end - inner_start

                cur_text_tokens = text_tokens_batch[inner_start:inner_end]
                cur_text_attn = text_attn_batch[inner_start:inner_end]
                cur_topk_idx = topk_idx[inner_start:inner_end]

                topk_idx_flat = cur_topk_idx.reshape(-1).detach().cpu().numpy().astype('int64', copy=False)

                encoder_output_np = np.asarray(image_feats_mm[topk_idx_flat])
                encoder_output = torch.from_numpy(encoder_output_np).to(device, non_blocking=True)
                encoder_att = torch.ones(encoder_output.size()[:-1], dtype=torch.long, device=device)

                text_embeds_expand = cur_text_tokens.unsqueeze(1).expand(-1, topk, -1, -1)
                text_embeds_expand = text_embeds_expand.reshape(-1, cur_text_tokens.size(1), cur_text_tokens.size(2))
                text_attn_expand = cur_text_attn.unsqueeze(1).expand(-1, topk, -1)
                text_attn_expand = text_attn_expand.reshape(-1, cur_text_attn.size(1))

                output = model.text_encoder(
                    encoder_embeds=text_embeds_expand,
                    attention_mask=text_attn_expand,
                    encoder_hidden_states=encoder_output,
                    encoder_attention_mask=encoder_att,
                    return_dict=True,
                    mode='fusion',
                )

                score = model.itm_head(output.last_hidden_state[:, 0, :])[:, 1]
                score = score.reshape(inner_bs, topk).float().detach().cpu().numpy()

                rows = np.arange(start_idx + inner_start, start_idx + inner_end, dtype=np.int64)[:, None]
                cols = cur_topk_idx.detach().cpu().numpy().astype(np.int64, copy=False)
                score_t2i_mm[rows, cols] = score

    score_t2i_mm.flush()
    dist.barrier()

    if utils.is_main_process():
        print('[eval][dist] t2i score over ...', flush=True)

    if utils.is_main_process():
        return np.asarray(score_i2t_mm), np.asarray(score_t2i_mm)

    return None, None

@torch.no_grad()
def itm_eval(scores_i2t, scores_t2i, txt2img, img2txt,img2building):

    # print(scores_i2t.shape)
    # print(scores_i2t)
    # print(scores_t2i.shape)
    # print(scores_t2i)
    # print(txt2img)
    # print(img2txt)
    # print(img2building)
    # Images->Text
    ranks = np.zeros(scores_i2t.shape[0])
    for index, score in enumerate(scores_i2t):
        inds = np.argsort(score)[::-1]
        # Score
        for i in range(len(inds)):
            inds[i] = img2building[txt2img[inds[i]]]
        target = np.where(inds == img2building[index])[0]
        ranks[index] = target[0]

    # Compute metrics
    tr1 = 100.0 * len(np.where(ranks < 1)[0]) / len(ranks)
    tr5 = 100.0 * len(np.where(ranks < 5)[0]) / len(ranks)
    tr10 = 100.0 * len(np.where(ranks < 10)[0]) / len(ranks)

    # Text->Images
    ranks = np.zeros(scores_t2i.shape[0])

    for index, score in enumerate(scores_t2i):
        inds = np.argsort(score)[::-1]
        for i in range(len(inds)):
            inds[i] = img2building[inds[i]]
        building = img2building[txt2img[index]]            
        ranks[index] = np.where(inds == building)[0][0]
    # Compute metrics
    ir1 = 100.0 * len(np.where(ranks < 1)[0]) / len(ranks)
    ir5 = 100.0 * len(np.where(ranks < 5)[0]) / len(ranks)
    ir10 = 100.0 * len(np.where(ranks < 10)[0]) / len(ranks)

    tr_mean = (tr1 + tr5 + tr10) / 3
    ir_mean = (ir1 + ir5 + ir10) / 3
    r_mean = (tr_mean + ir_mean) / 2

    eval_result = {'txt_r1': tr1,
                   'txt_r5': tr5,
                   'txt_r10': tr10,
                   'txt_r_mean': tr_mean,
                   'img_r1': ir1,
                   'img_r5': ir5,
                   'img_r10': ir10,
                   'img_r_mean': ir_mean,
                   'r_mean': r_mean}
    return eval_result

def main(args, config):
    utils.init_distributed_mode(args)
    device = torch.device(args.device)

    world_size = utils.get_world_size()

    if args.bs > 0:
        config['batch_size_train'] = args.bs // world_size

    seed = args.seed + utils.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    cudnn.benchmark = True

    print("Creating model", flush=True)
    model = Bench(config=config)
    model.load_pretrained(args.checkpoint, config, is_eval=args.evaluate)
    model = model.to(device)
    # if not args.evaluate:
    #     freeze_all_except_spatial_head(model)

    print("### Total Params: ", sum(p.numel() for p in model.parameters() if p.requires_grad))

    model_without_ddp = model
    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu]
        ,find_unused_parameters=True
        )    #change something
        model_without_ddp = model.module

    if config['use_roberta']:
        tokenizer = RobertaTokenizer.from_pretrained(config['text_encoder'])
    else:
        tokenizer = BertTokenizer.from_pretrained(config['text_encoder'])

    print("Creating retrieval dataset", flush=True)
    train_dataset, test_dataset = create_dataset('re_bbox', config, args.evaluate)

    start_time = time.time()
    print("### output_dir, ", args.output_dir, flush=True)

    if args.evaluate:
        print("Start evaluating", flush=True)
        test_loader = create_loader([test_dataset], [None],
                                    batch_size=[config['batch_size_test']],
                                    num_workers=[int(config.get('num_workers', 0))],
                                    persistent_workers=bool(config.get('persistent_workers', True)),
                                    prefetch_factor=int(config.get('prefetch_factor', 2)),
                                    is_trains=[False],
                                    collate_fns=[None])[0]

        # score_val_i2t, score_val_t2i, = evaluation(model_without_ddp, val_loader, tokenizer, device, config)
        score_test_i2t, score_test_t2i = evaluation(model_without_ddp, test_loader, tokenizer, device, config)

        if utils.is_main_process():
            # val_result = itm_eval(score_val_i2t, score_val_t2i, val_loader.dataset.txt2img, val_loader.dataset.img2txt)
            # print(val_result)
            test_result = itm_eval(score_test_i2t, score_test_t2i, test_loader.dataset.txt2img, test_loader.dataset.img2txt, test_loader.dataset.img2building)
            print(test_result)

        dist.barrier()

    else:
        print("Start training", flush=True)

        train_dataset_size = len(train_dataset)

        if utils.is_main_process():
            print(f"### data {train_dataset_size}, batch size, {config['batch_size_train']} x {world_size}")

        if args.distributed:
            num_tasks = utils.get_world_size()
            global_rank = utils.get_rank()
            samplers = create_sampler([train_dataset], [True], num_tasks, global_rank) + [ None]
        else:
            samplers = [None, None]

        train_loader, test_loader = create_loader([train_dataset, test_dataset], samplers,
                                                              batch_size=[config['batch_size_train']] + [
                                                                  config['batch_size_test']],
                                                              num_workers=[int(config.get('num_workers', 0)), int(config.get('num_workers', 0))],
                                                              persistent_workers=bool(config.get('persistent_workers', True)),
                                                              prefetch_factor=int(config.get('prefetch_factor', 2)),
                                                              is_trains=[True, False],
                                                              collate_fns=[None, None])

        arg_opt = utils.AttrDict(config['optimizer'])
        optimizer = create_optimizer(arg_opt, model)
        arg_sche = utils.AttrDict(config['schedular'])
        arg_sche['step_per_epoch'] = math.ceil(train_dataset_size/(config['batch_size_train']*world_size))
        lr_scheduler = create_scheduler(arg_sche, optimizer)
        max_epoch = config['schedular']['epochs']
        best_metric = str(config.get('best_metric', 'r_mean'))
        best = -1.0
        best_epoch = -1

        eval_save_steps = int(config.get('eval_save_steps', 0))
        save_every_epoch = bool(config.get('save_every_epoch', eval_save_steps <= 0))

        def _step_eval_save(*, global_step: int, epoch: int, step_in_epoch: int):
            """ step ： checkpoint。

            ： rank  evaluation()， DDP 。
            """
            nonlocal best, best_epoch

            print(f"[train][step] trigger eval+save @ global_step={global_step} (epoch={epoch}, step_in_epoch={step_in_epoch})", flush=True)

            score_i2t, score_t2i = evaluation(model_without_ddp, test_loader, tokenizer, device, config)

            eval_result = None
            if utils.is_main_process():
                eval_result = itm_eval(
                    score_i2t,
                    score_t2i,
                    test_loader.dataset.txt2img,
                    test_loader.dataset.img2txt,
                    test_loader.dataset.img2building,
                )
                cur = float(eval_result.get(best_metric, float('-inf')))
                if cur > best:
                    best = cur
                    best_epoch = epoch
                    save_obj_best = {
                        'model': model_without_ddp.state_dict(),
                        'optimizer': optimizer.state_dict(),
                        'lr_scheduler': lr_scheduler.state_dict(),
                        'config': config,
                        'epoch': epoch,
                        'global_step': int(global_step),
                        'best_metric': best_metric,
                        'best_value': best,
                    }
                    torch.save(save_obj_best, os.path.join(args.output_dir, 'checkpoint_best.pth'))

                save_obj = {
                    'model': model_without_ddp.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'lr_scheduler': lr_scheduler.state_dict(),
                    'config': config,
                    'epoch': epoch,
                    'global_step': int(global_step),
                    'step_in_epoch': int(step_in_epoch),
                }
                torch.save(save_obj, os.path.join(args.output_dir, f'checkpoint_step_{global_step}.pth'))

                log_stats = {
                    'epoch': int(epoch),
                    'global_step': int(global_step),
                    'step_in_epoch': int(step_in_epoch),
                    'best_metric': best_metric,
                    'best_value': float(best),
                }
                if eval_result is not None:
                    log_stats.update({f'eval_{k}': float(v) for k, v in eval_result.items()})
                with open(os.path.join(args.output_dir, 'log.txt'), 'a') as f:
                    f.write(json.dumps(log_stats) + '\n')

            if args.distributed:
                dist.barrier()
            model.train()

        for epoch in range(0, max_epoch):
            if args.distributed:
                train_loader.sampler.set_epoch(epoch)
            train_stats = train(
                model,
                train_loader,
                optimizer,
                tokenizer,
                epoch,
                device,
                lr_scheduler,
                config,
                global_step_start=epoch * len(train_loader),
                step_callback=(_step_eval_save if eval_save_steps > 0 else None),
            )

            do_eval = bool(config.get('do_eval', False))
            eval_interval = int(config.get('eval_interval', 1))
            eval_result = None
            if do_eval and (eval_interval > 0) and (((epoch + 1) % eval_interval == 0) or (epoch + 1 == max_epoch)):
                score_i2t, score_t2i = evaluation(model_without_ddp, test_loader, tokenizer, device, config)
                if utils.is_main_process():
                    eval_result = itm_eval(
                        score_i2t,
                        score_t2i,
                        test_loader.dataset.txt2img,
                        test_loader.dataset.img2txt,
                        test_loader.dataset.img2building,
                    )
                    cur = float(eval_result.get(best_metric, float('-inf')))
                    if cur > best:
                        best = cur
                        best_epoch = epoch
                        save_obj_best = {
                            'model': model_without_ddp.state_dict(),
                            'optimizer': optimizer.state_dict(),
                            'lr_scheduler': lr_scheduler.state_dict(),
                            'config': config,
                            'epoch': epoch,
                            'best_metric': best_metric,
                            'best_value': best,
                        }
                        torch.save(save_obj_best, os.path.join(args.output_dir, 'checkpoint_best.pth'))


            if utils.is_main_process():


                log_stats = {**{f'train_{k}': v for k, v in train_stats.items()},

                             'epoch': epoch}

                if eval_result is not None:
                    log_stats.update({f'eval_{k}': float(v) for k, v in eval_result.items()})
                    log_stats['best_metric'] = best_metric
                    log_stats['best_value'] = float(best)

                if bool(config.get('use_vd', False)) and hasattr(model_without_ddp, 'vd'):
                    try:
                        log_stats['vd_numel'] = int(model_without_ddp.vd.numel())
                        log_stats['vd_shape0'] = int(model_without_ddp.vd.shape[0]) if model_without_ddp.vd.dim() == 2 else -1
                        log_stats['vd_shape1'] = int(model_without_ddp.vd.shape[1]) if model_without_ddp.vd.dim() == 2 else -1
                    except Exception as e:
                        log_stats['vd_numel'] = -1
                        log_stats['vd_shape0'] = -1
                        log_stats['vd_shape1'] = -1
                        log_stats['vd_err'] = str(e)


                with open(os.path.join(args.output_dir, "log.txt"), "a") as f:
                    f.write(json.dumps(log_stats) + "\n")



                if save_every_epoch and (epoch <= config['schedular']['epochs'] - 1):

                    save_obj = {
                        'model': model_without_ddp.state_dict(),
                        'optimizer': optimizer.state_dict(),
                        'lr_scheduler': lr_scheduler.state_dict(),
                        'config': config,
                        'epoch': epoch,
                    }
                    torch.save(save_obj, os.path.join(args.output_dir, f'checkpoint_{epoch}.pth'))

            dist.barrier()

        if utils.is_main_process():
            with open(os.path.join(args.output_dir, "log.txt"), "a") as f:
                f.write(f"best epoch: {best_epoch}, best_{best_metric}: {best}")

            os.system(f"cat {args.output_dir}/log.txt")

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('### Time {}'.format(total_time_str))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--output_dir', type=str, required=True)  # this script works for both mscoco and flickr30k
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', default=42, type=int)
    parser.add_argument('--world_size', default=1, type=int, help='number of distributed processes')    
    parser.add_argument('--dist_url', default='env://', help='url used to set up distributed training')
    parser.add_argument('--distributed', action='store_false')

    parser.add_argument('--bs', default=-1, type=int, help="for each gpu, batch_size = bs // num_gpus")
    parser.add_argument('--evaluate', action='store_true')

    args = parser.parse_args()

    yaml = YAML(typ='rt')  # Create a YAML object with round-trip type
    with open(args.config, 'r') as file:
        config = yaml.load(file)


    # config = yaml.load(open(args.config, 'r'), Loader=yaml.Loader)

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
        
    yaml.dump(config, open(os.path.join(args.output_dir, 'config.yaml'), 'w'))    

    main(args, config)