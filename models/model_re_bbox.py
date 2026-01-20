import torch
import torch.nn as nn
import math
import os
import torch.nn.functional as F
from models import XVLMBase, load_pretrained
import itertools

def compute_rela(bbox1, bbox2):
    x1, y1, w1, h1 = bbox1
    x2, y2, w2, h2 = bbox2

    len_x = x1 - x2
    len_y = y1 - y2

    # Horizontal relationship
    if abs(len_x) < 0.5 * w1:
        horizontal = 1  # 'Center'
    elif len_x > 0:
        horizontal = 0  # 'Left'
    else:
        horizontal = 2  # 'Right'

    # Vertical relationship
    if abs(len_y) < 0.5 * h1:
        vertical = 1  # 'middle'
    elif len_y > 0:
        vertical = 0  # 'upper'
    else:
        vertical = 2  # 'lower'

    return torch.tensor([horizontal, vertical])

class Bench(XVLMBase):
    def __init__(self, config):
        self.use_spatial_loss = bool(config.get('use_spatial_loss', False))
        super().__init__(config, load_vision_params=False, load_text_params=False,
                         use_contrastive_loss=True, use_matching_loss=True, use_mlm_loss=False, use_bbox_loss=True, use_spatial_loss=self.use_spatial_loss)
        
        self.bbox_collector = self.BBoxCollector(self) if self.use_spatial_loss else None

        # --- GeoText Enhanced: Region ITC / NVA / VD ---
        self.config = config
        self.use_region_itc = bool(config.get('use_region_itc', False))
        self.use_vd = bool(config.get('use_vd', False))
        self.use_nva = bool(config.get('use_nva', False))
        self.reg_token = nn.Parameter(torch.zeros(self.vision_width))
        nn.init.normal_(self.reg_token, std=0.02)

        self.register_buffer('vd', torch.empty(0, self.vision_width), persistent=True)
        if self.use_vd:
            self._load_vd_from_config()

        self.num_attention_heads = self.text_encoder.config.num_attention_heads
        self.init_params = []

    def _load_vd_from_config(self):
        vd_path = self.config.get('vd_path', None)
        if not vd_path:
            raise ValueError('use_vd=True  vd_path')
        if not os.path.exists(vd_path):
            raise FileNotFoundError(f'vd_path ：{vd_path}')

        
        try:
            payload = torch.load(vd_path, map_location='cpu', weights_only=True)
        except Exception as e:
            try:
                payload = torch.load(vd_path, map_location='cpu', weights_only=False)
            except TypeError:
                payload = torch.load(vd_path, map_location='cpu')
            print(f"[WARN] vd torch.load(weights_only=True) failed ({type(e).__name__}: {e}); fallback to weights_only=False")

        if isinstance(payload, dict) and ('dictionary' in payload):
            vd = payload['dictionary']
        else:
            vd = payload
        if not torch.is_tensor(vd):
            raise TypeError('vd.pt ： Tensor  key="dictionary"  dict')

        vd = vd.to(dtype=torch.float32)
        if vd.dim() != 2 or vd.size(1) != self.vision_width:
            raise ValueError(f'vd ： [K,{self.vision_width}]， {tuple(vd.shape)}')
        self.vd = vd

    @torch.no_grad()
    def _vd_ema_update(self, vd_index: int, reg_feat: torch.Tensor):
        """ reg_feat  VD token  EMA （）。"""
        ema = float(self.config.get('vd_ema', 0.995))
        reg_feat = reg_feat.detach().to(self.vd.device, dtype=self.vd.dtype)
        self.vd[vd_index] = ema * self.vd[vd_index] + (1.0 - ema) * reg_feat
    def _build_bbox_reg_cache(self, image_embeds: torch.Tensor, bboxes: torch.Tensor):
        bs = image_embeds.size(0)
        max_regions = min(3, bboxes.size(1))
        cache = [[None for _ in range(max_regions)] for _ in range(bs)]
        for b in range(bs):
            for j in range(max_regions):
                bbox = bboxes[b, j]
                if (bbox < -50).any() or (bbox[0].item() <= 0):
                    continue
                reg_feat, attn, patch_indices = self.reg_pool_from_bbox(image_embeds[b], bbox)
                cache[b][j] = (reg_feat, attn, patch_indices)
        return cache


    def _nva_augment_image_embeds(self, image_embeds: torch.Tensor, bboxes: torch.Tensor, bbox_reg_cache=None):
        if (not self.use_nva) or (not self.use_vd) or (self.vd.numel() == 0):
            return None, None
        if bboxes is None:
            return None, None

        device = image_embeds.device
        vd = self.vd.to(device=device)
        vd_norm = F.normalize(vd, dim=1)

        mix_self = float(self.config.get('nva_mix_self', 0.3))
        mix_neighbor = float(self.config.get('nva_mix_neighbor', 0.7))
        replace_ratio = float(self.config.get('nva_replace_ratio', 0.9))
        topk = int(self.config.get('vd_topk', 3))
        topk = max(1, topk)

        nva_embeds = image_embeds.clone()
        bs = nva_embeds.size(0)
        nva_mask = torch.zeros((bs,), dtype=torch.bool, device=device)

        for b in range(bs):
            valid_any = False
            for j in range(min(3, bboxes.size(1))):
                bbox = bboxes[b, j]
                if (bbox < -50).any() or (bbox[0].item() <= 0):
                    continue
                if (bbox_reg_cache is not None) and (b < len(bbox_reg_cache)) and (j < len(bbox_reg_cache[b])) and (bbox_reg_cache[b][j] is not None):
                    reg_feat, attn, patch_indices = bbox_reg_cache[b][j]
                else:
                    reg_feat, attn, patch_indices = self.reg_pool_from_bbox(image_embeds[b], bbox)
                if patch_indices.numel() == 0:
                    continue

                K = patch_indices.numel()
                num_select = max(1, int(K * replace_ratio))
                if attn.numel() != K:
                    selected_local = torch.randperm(K, device=device)[:num_select]
                else:
                    selected_local = torch.topk(attn, k=num_select, largest=True).indices
                selected_patch_idx = patch_indices.index_select(0, selected_local)

                reg_norm = F.normalize(reg_feat, dim=0)
                sim = torch.matmul(vd_norm, reg_norm)
                a = int(torch.argmax(sim).item())

                sim_a = torch.matmul(vd_norm, vd_norm[a])
                k_eff = min(vd_norm.size(0), topk + 1)
                nn_idx = torch.topk(sim_a, k=k_eff, largest=True).indices
                nn_idx = nn_idx[nn_idx != a]
                if nn_idx.numel() == 0:
                    continue
                pick = int(nn_idx[torch.randint(0, nn_idx.numel(), (1,), device=device)].item())
                neighbor = vd[pick]

                token_idx = selected_patch_idx + 1  #  cls+patch 
                orig = nva_embeds[b].index_select(0, token_idx)
                mixed = mix_self * orig + mix_neighbor * neighbor.unsqueeze(0)
                nva_embeds[b].index_copy_(0, token_idx, mixed)

                self._vd_ema_update(a, reg_feat)
                valid_any = True

            if valid_any:
                nva_embeds[b, 0] = nva_embeds[b, 1:, :].mean(dim=0)
                nva_mask[b] = True

        if not bool(nva_mask.any().item()):
            return None, None
        return nva_embeds, nva_mask

    def load_pretrained(self, ckpt_rpath, config, is_eval=False):
        state_dict = load_pretrained(ckpt_rpath, config, is_eval=is_eval, load_text=True)

        model_state = self.state_dict()
        dropped = []
        for k in list(state_dict.keys()):
            if k not in model_state:
                continue
            v = state_dict[k]
            try:
                if hasattr(v, 'shape') and tuple(v.shape) != tuple(model_state[k].shape):
                    dropped.append((k, tuple(v.shape), tuple(model_state[k].shape)))
                    state_dict.pop(k)
            except Exception:
                continue

        if dropped:
            print('[WARN] drop mismatched keys when loading checkpoint:')
            for k, s_ckpt, s_model in dropped:
                print(f'  - {k}: ckpt{s_ckpt} != model{s_model}')

        msg = self.load_state_dict(state_dict, strict=False)

        if bool(self.config.get('use_vd', False)) and hasattr(self, 'vd'):
            need_reload = (getattr(self.vd, 'numel', lambda: 0)() == 0) or any(k == 'vd' for k, _, _ in dropped)
            if need_reload and self.config.get('vd_path', ''):
                try:
                    self._load_vd_from_config()
                except Exception as e:
                    print(f'[WARN] VD reload failed: {e}')

        print('load checkpoint from %s' % ckpt_rpath)
        print("missing_keys: ", [p for p in msg.missing_keys if 'vision_encoder' not in p])
        print("unexpected_keys: ", msg.unexpected_keys)



    def _bbox_to_patch_indices(self, bbox, grid_size, device):
        cx, cy, w, h = bbox.tolist()
        x0 = max(0.0, cx - w / 2)
        y0 = max(0.0, cy - h / 2)
        x1 = min(1.0, cx + w / 2)
        y1 = min(1.0, cy + h / 2)

        gx0 = int(math.floor(x0 * grid_size))
        gy0 = int(math.floor(y0 * grid_size))
        gx1 = int(math.ceil(x1 * grid_size) - 1)
        gy1 = int(math.ceil(y1 * grid_size) - 1)

        gx0 = max(0, min(grid_size - 1, gx0))
        gy0 = max(0, min(grid_size - 1, gy0))
        gx1 = max(0, min(grid_size - 1, gx1))
        gy1 = max(0, min(grid_size - 1, gy1))

        if gx1 < gx0 or gy1 < gy0:
            return torch.empty((0,), dtype=torch.long, device=device)

        idxs = []
        for gy in range(gy0, gy1 + 1):
            base = gy * grid_size
            for gx in range(gx0, gx1 + 1):
                idxs.append(base + gx)
        return torch.tensor(idxs, dtype=torch.long, device=device)

    def reg_pool_from_bbox(self, image_embed_one, bbox):
        patches = image_embed_one[1:, :]  # [L, 1024]
        grid_size = int(math.sqrt(patches.size(0)))
        patch_indices = self._bbox_to_patch_indices(bbox, grid_size, device=patches.device)

        if patch_indices.numel() == 0:
            reg_feat = patches.mean(dim=0)
            attn = torch.ones((1,), device=patches.device)
            return reg_feat, attn, patch_indices

        bbox_tokens = patches.index_select(0, patch_indices)  # [Nb, 1024]
        logits = (bbox_tokens @ self.reg_token) / math.sqrt(bbox_tokens.size(-1))
        attn = torch.softmax(logits, dim=0)  # [Nb]
        reg_feat = torch.sum(attn.unsqueeze(1) * bbox_tokens, dim=0)  # [1024]
        return reg_feat, attn, patch_indices

    def forward(
        self,
        image,
        text_ids,
        text_atts,
        idx=None,
        pair=None,
        nta_text_ids=None,
        nta_text_atts=None,
        nva_image_embeds=None,
        nva_image_atts=None,
        bboxes=None,
        return_stats=False,
    ):
        image_embeds, image_atts = self.get_vision_embeds(image)
        text_embeds = self.get_text_embeds(text_ids, text_atts)
        image_feat, text_feat = self.get_features(image_embeds, text_embeds)
        bbox_reg_cache = None
        if bboxes is not None and (self.use_nva or (self.use_region_itc and (pair is not None))):
            bbox_reg_cache = self._build_bbox_reg_cache(image_embeds, bboxes)


        nva_mask = None
        if nva_image_embeds is not None:
            nva_mask = torch.ones((image_embeds.size(0),), dtype=torch.bool, device=image_embeds.device)
            if nva_image_atts is None:
                nva_image_atts = image_atts
        elif self.use_nva and (bboxes is not None):
            nva_image_embeds, nva_mask = self._nva_augment_image_embeds(image_embeds, bboxes, bbox_reg_cache=bbox_reg_cache)
            if (nva_image_embeds is not None) and (nva_image_atts is None):
                nva_image_atts = image_atts


        stats = {}
        if bool(return_stats) and bool(self.config.get('log_detail', False)):
            with torch.no_grad():
                if bool(self.config.get('log_detail_itc', True)):
                    bs = image_feat.size(0)
                    if bs > 1:
                        sim = image_feat @ text_feat.t()
                        pos = sim.diag()
                        if idx is None:
                            mask = torch.eye(bs, dtype=torch.bool, device=sim.device)
                        else:
                            idx_ = idx.view(-1, 1)
                            mask = torch.eq(idx_, idx_.t())
                        neg_fill = torch.finfo(sim.dtype).min
                        neg_sim = sim.masked_fill(mask, neg_fill)
                        neg_i2t = neg_sim.max(dim=1).values
                        neg_t2i = neg_sim.max(dim=0).values
                        stats['sim_itc_pos'] = pos.mean()
                        stats['sim_itc_neg'] = (neg_i2t.mean() + neg_t2i.mean()) / 2
                    else:
                        stats['sim_itc_pos'] = (image_feat * text_feat).sum(dim=1).mean()
                        stats['sim_itc_neg'] = torch.zeros((), device=image_feat.device)

                if bool(self.config.get('log_detail_nta', True)) and (nta_text_ids is not None) and (nta_text_atts is not None):
                    text_embeds_nta = self.get_text_embeds(nta_text_ids, nta_text_atts)
                    text_feat_nta = torch.nn.functional.normalize(self.text_proj(text_embeds_nta[:, 0, :]), dim=-1)
                    stats['sim_nta'] = (image_feat * text_feat_nta).sum(dim=1).mean()

                if bool(self.config.get('log_detail_nva', True)) and (nva_image_embeds is not None) and (nva_mask is not None) and bool(nva_mask.any().item()):
                    nva_image_feat = torch.nn.functional.normalize(self.vision_proj(nva_image_embeds[:, 0, :]), dim=-1)
                    stats['sim_nva'] = (nva_image_feat[nva_mask] * text_feat[nva_mask]).sum(dim=1).mean()

        loss_itc = self.get_contrastive_loss(image_feat, text_feat, idx=idx)
        loss_itm = self.get_matching_loss(
            image_embeds, image_atts, image_feat,
            text_embeds, text_atts, text_feat,
            idx=idx,
            nta_text_ids=nta_text_ids,
            nta_text_atts=nta_text_atts,
            nva_image_embeds=nva_image_embeds,
            nva_image_atts=nva_image_atts,
            nva_mask=nva_mask,
        )

        if bool(self.config.get('use_rank_loss', False)):
            margin = float(self.config.get('rank_margin', 0.1))
            losses_rank = self.get_rank_loss(image_feat, text_feat, idx=idx, margin=margin)
        else:
            losses_rank = None

        losses = {
            'loss_itc': loss_itc,
            'loss_itm': loss_itm,
        }
        if len(stats) > 0:
            losses.update(stats)
        if losses_rank is not None:
            losses['loss_rank'] = losses_rank

        if pair is None:
            return losses

        if isinstance(pair, dict):
            pair_img_idx = pair['img_idx']
            pair_text_ids = pair['text_ids']
            pair_text_atts = pair['text_atts']
            pair_bbox = pair['bbox']
            pair_gid = pair.get('gid', None)

            pair_m = int(pair_img_idx.numel())

            pair_text_embeds = None
            if pair_m > 0:
                pair_image_embeds = image_embeds.index_select(0, pair_img_idx)
                pair_text_embeds = self.get_text_embeds(pair_text_ids, pair_text_atts)

                output_coord = self.predict_bbox(pair_image_embeds, pair_text_embeds, pair_text_atts)
                loss_bbox, loss_giou = self.get_bbox_loss(output_coord, pair_bbox)
                losses['loss_bb'] = (loss_bbox + loss_giou)

            if self.use_region_itc and (pair_gid is not None):
                reg_feats = []
                for k in range(pair_img_idx.size(0)):
                    img_i = int(pair_img_idx[k].item())
                    if (bbox_reg_cache is not None) and ('j' in pair):
                        jj = int(pair['j'][k].item())
                        cached = None
                        if (img_i < len(bbox_reg_cache)) and (jj < len(bbox_reg_cache[img_i])):
                            cached = bbox_reg_cache[img_i][jj]
                        if cached is not None:
                            reg_feat = cached[0]
                        else:
                            reg_feat, _, _ = self.reg_pool_from_bbox(image_embeds[img_i], pair_bbox[k])
                    else:
                        reg_feat, _, _ = self.reg_pool_from_bbox(image_embeds[img_i], pair_bbox[k])
                    reg_feats.append(reg_feat)
                if pair_m == 0:
                    region_feat = torch.empty((0, self.embed_dim), device=image_embeds.device, dtype=image_feat.dtype)
                    sentence_feat = torch.empty((0, self.embed_dim), device=image_embeds.device, dtype=image_feat.dtype)
                else:
                    reg_feats = torch.stack(reg_feats, dim=0)  # [M, 1024]
                    region_feat = torch.nn.functional.normalize(self.vision_proj(reg_feats), dim=-1)
                    sentence_feat = torch.nn.functional.normalize(self.text_proj(pair_text_embeds[:, 0, :]), dim=-1)

                losses['loss_ritc'] = self.get_contrastive_loss_varlen(region_feat, sentence_feat, idx=pair_gid)

                if bool(return_stats) and bool(self.config.get('log_detail', False)) and bool(self.config.get('log_detail_ritc', True)):
                    with torch.no_grad():
                        m = region_feat.size(0)
                        if m > 1:
                            sim_r = region_feat @ sentence_feat.t()
                            pos_r = sim_r.diag()
                            gid_ = pair_gid.view(-1, 1)
                            mask_r = torch.eq(gid_, gid_.t())
                            neg_fill = torch.finfo(sim_r.dtype).min
                            neg_r = sim_r.masked_fill(mask_r, neg_fill)
                            neg_i2t_r = neg_r.max(dim=1).values
                            neg_t2i_r = neg_r.max(dim=0).values
                            losses['sim_ritc_pos'] = pos_r.mean()
                            losses['sim_ritc_neg'] = (neg_i2t_r.mean() + neg_t2i_r.mean()) / 2
                        elif m == 1:
                            losses['sim_ritc_pos'] = (region_feat * sentence_feat).sum(dim=1).mean()
                            losses['sim_ritc_neg'] = torch.zeros((), device=region_feat.device)
                        else:
                            losses['sim_ritc_pos'] = torch.zeros((), device=region_feat.device)
                            losses['sim_ritc_neg'] = torch.zeros((), device=region_feat.device)

            return losses

        n = len(pair)
        if n == 0:
            return losses

        loss_bb = 0
        loss_count = 0
        total_spatial_loss = 0
        size = 12
        for i in range(n):
            num = pair[i][0]
            new_image_embed = image_embeds[num].unsqueeze(0)

            sen_token = pair[i][1]
            sen_embeds = self.get_text_embeds(sen_token.input_ids, sen_token.attention_mask)

            output_coord = self.predict_bbox(new_image_embed, sen_embeds, sen_token.attention_mask)
            loss_bbox, loss_giou = self.get_bbox_loss(output_coord, pair[i][2].unsqueeze(0))
            loss_bb += (loss_bbox + loss_giou)

            if self.use_spatial_loss and self.bbox_collector is not None:
                raw_image_embeds = image_embeds[num:num+1, 1:, :]
                features_before_avgpool_reshaped = raw_image_embeds.reshape(1, size, size, 1024)
                feature_map = features_before_avgpool_reshaped.permute(0, 3, 1, 2)

                bbox_info = {
                    'bbox': pair[i][2],
                    'image_feature_map': feature_map,
                    'num': pair[i][0]
                }
                spatial_loss = self.bbox_collector.update_bbox(bbox_info)

                if spatial_loss is not None:
                    total_spatial_loss += spatial_loss
                    loss_count += 1

        losses['loss_bb'] = loss_bb / n

        if self.use_spatial_loss and loss_count > 0:
            losses['loss_spatial'] = total_spatial_loss / loss_count

        return losses

    class BBoxCollector:
        def __init__(self,parent):
            self.collect_bbox = []
            self.current_num = None
            self.parent = parent

        def update_bbox(self, bbox_info):
            new_num = bbox_info['num']


            if not self.collect_bbox:
                self.collect_bbox.append(bbox_info)
                self.current_num = new_num
                return


            if len(self.collect_bbox) == 1:
                if new_num == self.current_num:
                    self.collect_bbox.append(bbox_info)
                    return
                else:

                    self.collect_bbox = [bbox_info]
                    self.current_num = new_num
                    return

            if len(self.collect_bbox) == 2:
                if new_num == self.current_num:
                    self.collect_bbox.append(bbox_info)
                    loss = self.calculate_loss(self.collect_bbox)
                    self.collect_bbox = []
                    return loss

                else:
                    loss = self.calculate_loss(self.collect_bbox)
                    self.collect_bbox = []
                    self.collect_bbox.append(bbox_info)
                    self.current_num = new_num
                    return loss

        def calculate_loss(self, bboxes):
            permutations = list(itertools.permutations(bboxes, 2))
            for pair in permutations:
                target_bbox_A = pair[0]['bbox']
                target_bbox_B = pair[1]['bbox']
                
                feature_map = pair[0]['image_feature_map'] 
                
                target_ids = compute_rela(target_bbox_A, target_bbox_B)

                spatial_loss = self.parent.get_spatial_relation_loss(target_bbox_A, target_bbox_B, feature_map, target_ids)

            return spatial_loss/len(permutations)


        
