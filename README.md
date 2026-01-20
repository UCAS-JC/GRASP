## Environment

- Python 3.8+
- PyTorch (CUDA-enabled recommended)
- Install requirements:

```bash
pip install -r requirements.txt
```

## Dataset Format

The retrieval dataset is a JSON list with fields like:

```json
{
  "image_id": "0839/image-43.jpeg",
  "image": "train/0839/image-43.jpeg",
  "caption": "Global description...",
  "sentences": ["bbox sentence 1", "bbox sentence 2", "bbox sentence 3"],
  "bboxes": [
    [0.4, 0.6, 0.3, 0.5],
    [0.2, 0.3, 0.3, 0.2],
    [0.7, 0.8, 0.5, 0.3]
  ]
}
```

Bounding boxes are normalized `[cx, cy, w, h]`.

## Configuration

- Main task config: configs/re_bbox.yaml
- Vision backbone config: configs/config_swinB_384.json
- Text backbone config: configs/config_bert.json

Replace all placeholder paths with your local paths:
- Dataset JSON files (`train_file`, `test_file`)
- Image root (`image_root`)
- Pretrained weights (`ckpt`, `text_encoder`)
- VD path (`vd_path`) for stage2

## Training

```bash
python3 run.py --task "re_bbox" --dist "l4" --output_dir "output/train" --checkpoint "/path/to/initial_checkpoint.pth"
```

## Evaluation

```bash
python3 run.py --task "re_bbox" --dist "l4" --evaluate --output_dir "output/eval" --checkpoint "/path/to/checkpoint_GRASP_official.pth"
```

### Evaluation Criterion Switch

In configs/re_bbox.yaml:
- `eval_building_level: true` uses building-grouped correctness. （Geotext-1652）
- `eval_building_level: false` uses image-level correctness. (ERA)

This switch affects only metric calculation, not model scoring.

## Visual Dictionary (SPC) Init

Build the VD from a stage1 checkpoint:

```bash
python3 run_vd_init.py --config configs/re_bbox.yaml \
  --checkpoint "/path/to/stage1_checkpoint.pth" \
  --output_dir output/vd
```

## Tools

- Batch evaluation over checkpoints:

```bash
python3 tools/run_eval_all_ckpts.py --ckpt_dir output/train/stage2_run \
  --output_root output/eval_runs --dist l4
```

- VD neighbor similarity statistics:

```bash
python3 tools/vd_neighbor_similarity.py --vd_path /path/to/vd.pt
```

- VD cluster visualization:

```bash
python3 tools/vd_visualize_clusters.py --vd_path /path/to/vd.pt \
  --config configs/re_bbox.yaml --output_dir output/vd_vis
```

## Notes

- This repository is anonymized; update paths before running.
- For large-scale evaluation, consider enabling distributed evaluation in configs/re_bbox.yaml.

