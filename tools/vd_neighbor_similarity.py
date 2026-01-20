
import argparse

import torch
import torch.nn.functional as F


def _safe_torch_load(path: str):

    try:
        return torch.load(path, map_location='cpu', weights_only=True)
    except TypeError:
        return torch.load(path, map_location='cpu')


def _quantiles(x: torch.Tensor, ps):
    out = {}
    for p in ps:
        out[p] = float(torch.quantile(x, torch.tensor(p, device=x.device)).item())
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--vd_path', required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--dup_threshold', type=float, default=0.99, help='(sim>thr)')
    parser.add_argument(
        '--print_dup_pairs',
        action='store_true',
        help=' sim>dup_threshold (i,j,sim)，',
    )
    parser.add_argument(
        '--max_dup_pairs',
        type=int,
        default=50,
        help='print_dup_pairs （）',
    )
    parser.add_argument(
        '--show_top',
        type=int,
        default=0,
        help=' top-N （ top1  top5_mean ）。0 ',
    )
    args = parser.parse_args()

    payload = _safe_torch_load(args.vd_path)
    vd = payload['dictionary'] if isinstance(payload, dict) and 'dictionary' in payload else payload
    if not torch.is_tensor(vd):
        raise TypeError('vd_path ： Tensor  dictionary  dict')

    vd = vd.to(dtype=torch.float32, device=torch.device(args.device))
    vd = F.normalize(vd, dim=1)

    sim = vd @ vd.t()
    sim.fill_diagonal_(torch.finfo(sim.dtype).min)

    top1 = sim.max(dim=1).values  # [K]

    top5 = torch.topk(sim, k=5, dim=1).values  # [K,5]
    top5_mean = top5.mean(dim=1)  # [K]

    thr = float(args.dup_threshold)
    sim_u = torch.triu(sim, diagonal=1)
    dup_pairs = int((sim_u > thr).sum().item())
    dup_centers = int((top1 > thr).sum().item())

    print('VD Neighbor Similarity (Top-1 cosine, exclude self)')
    print(f'K = {vd.size(0)}, dim = {vd.size(1)}')
    print(f'mean = {top1.mean().item():.6f}')
    print(f'std  = {top1.std(unbiased=False).item():.6f}')
    print(f'min  = {top1.min().item():.6f}')
    print(f'max  = {top1.max().item():.6f}')
    print('')

    print('Extra stats:')
    print(f'dup_threshold = {thr:.3f}')
    print(f'dup_pairs(sim>thr, i<j) = {dup_pairs}')
    print(f'centers_with_top1>thr  = {dup_centers} / {vd.size(0)}')
    print(
        f'top5_mean: mean={top5_mean.mean().item():.6f}, '
        f'std={top5_mean.std(unbiased=False).item():.6f}, '
        f'min={top5_mean.min().item():.6f}, '
        f'max={top5_mean.max().item():.6f}'
    )

    ps = [0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]
    print('percentiles:')
    print('  top1:')
    q_top1 = _quantiles(top1, ps)
    for p in ps:
        print(f'    p{int(p*100):02d} = {q_top1[p]:.6f}')
    print('  top5_mean:')
    q_top5 = _quantiles(top5_mean, ps)
    for p in ps:
        print(f'    p{int(p*100):02d} = {q_top5[p]:.6f}')

    if args.show_top and args.show_top > 0:
        n = int(min(args.show_top, vd.size(0)))
        v1, i1 = torch.topk(top1, k=n)
        v5, i5 = torch.topk(top5_mean, k=n)
        print('')
        print(f'top{n} centers by top1:')
        for rank in range(n):
            print(f'  #{rank+1:02d}: idx={int(i1[rank])}, top1={float(v1[rank]):.6f}')
        print(f'top{n} centers by top5_mean:')
        for rank in range(n):
            print(f'  #{rank+1:02d}: idx={int(i5[rank])}, top5_mean={float(v5[rank]):.6f}')

    if args.print_dup_pairs:
        idx = torch.nonzero(sim_u > thr, as_tuple=False)
        if idx.numel() == 0:
            print('')
            print('dup_pairs details: none')
        else:
            sims = sim_u[idx[:, 0], idx[:, 1]]
            order = torch.argsort(sims, descending=True)
            idx = idx[order]
            sims = sims[order]

            print('')
            print('dup_pairs details (sorted by sim desc):')
            limit = int(min(int(args.max_dup_pairs), idx.size(0)))
            for t in range(limit):
                i = int(idx[t, 0])
                j = int(idx[t, 1])
                s = float(sims[t])
                print(f'  i={i}, j={j}, sim={s:.6f}')
            if idx.size(0) > limit:
                print(f'  ... truncated: total dup_pairs={idx.size(0)}, printed={limit}')


if __name__ == '__main__':
    main()
