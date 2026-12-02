"""Tổng hợp kết quả trên cách chia TRONG TỪNG VIDEO (KVASIR_SPLIT=within): baseline, agent tìm tâm DQN/PCL,
ghép theo đồng thuận, và box hoàn chỉnh theo từng nguồn tâm x nguồn kích thước.

Test của cách chia này là 20% frame cuối của mỗi (video, loại bệnh): cùng bệnh nhân với train, khác thời điểm.

Chạy (PowerShell):  $env:KVASIR_SPLIT='within'; .\\run.ps1 within_report.py
"""
import json
import os

import numpy as np
import torch

from center_fusion_quick import fuse
from center_heatmap_baseline import DEV, HIT_PX, Data
from center_heatmap_baseline import RUN as BASELINE_RUN
from center_rl_agent import LARGE_CLASSES
from center_rl_agent import RUN as CENTRE_RUN
from kvasir_center_split import W, fold_indices
from package_paths import EXPERIMENTS
from size_rl_agent import RUN as SIZE_RUN
from size_rl_agent import SizeAgent, best_iou, rollout

OUT = EXPERIMENTS / 'within_video_report'


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    assert os.environ.get('KVASIR_SPLIT') == 'within', 'đặt KVASIR_SPLIT=within trước khi chạy'
    data = Data(normals=False)
    items = data.m['items']
    _, _, te = fold_indices(data.m, 0)
    names = [items[i]['name'] for i in te]
    t = torch.as_tensor(te, device=DEV)
    gt_all, valid = data.box[t], data.valid[t]

    base_run = load(BASELINE_RUN / 'within_main' / 'fold0' / 'result.json')
    base = {x['name']: x for x in base_run['records']}
    rl_runs = {a: load(CENTRE_RUN / f'within_{a}' / 'fold0' / 'result.json') for a in ('dqn', 'pcl')}
    rl = {a: {x['name']: x for x in r['records']} for a, r in rl_runs.items()}
    pred = np.array([base[n]['pred'] for n in names], float)
    gt = np.array([base[n]['gt'] for n in names], float)
    gt_centre, gt_size = (gt[:, :2] + gt[:, 2:]) / 2, gt[:, 2:] - gt[:, :2]
    centres = {'baseline': (pred[:, :2] + pred[:, 2:]) / 2,
               'dqn': np.array([rl['dqn'][n]['centre'] for n in names], float),
               'pcl': np.array([rl['pcl'][n]['centre'] for n in names], float)}
    fused, votes = fuse(np.stack([centres['baseline'], centres['dqn'], centres['pcl']], 1), 16, 0)
    centres['fused'] = fused
    large = np.array([items[i]['cls'] in LARGE_CLASSES for i in te])

    def np_iou(a, b):
        inter = np.clip(np.minimum(a[:, 2:], b[:, 2:]) - np.maximum(a[:, :2], b[:, :2]), 0, None).prod(1)
        return inter / np.clip((a[:, 2:] - a[:, :2]).prod(1) + (b[:, 2:] - b[:, :2]).prod(1) - inter, 1e-6, None)

    def box(c, s):
        return np.clip(np.concatenate([c - s / 2, c + s / 2], 1), 0, W)

    out = {'n_test': len(te), 'centre': {}, 'box': {}}
    print('--- tam (test', len(te), 'anh): dung voi co GT | tam<=8px | khu tru | lon')
    for name, c in centres.items():
        ok = np_iou(box(c, gt_size), gt) >= 0.5
        near = np.abs(c - gt_centre).max(1) <= HIT_PX
        out['centre'][name] = {'success_if_gt_size': float(ok.mean()), 'hits': int(ok.sum()), 'centre_within_8px': float(near.mean()),
                               'focal': float(ok[~large].mean()), 'large': float(ok[large].mean())}
        print(f"{name:<10} {ok.sum():>4} ({ok.mean():.1%})  <=8px {near.mean():.1%}  khu tru {ok[~large].mean():.1%}  lon {ok[large].mean():.1%}")

    sizes = {}
    for algo in ('dqn', 'pcl'):
        path = SIZE_RUN / f'within_{algo}' / 'fold0' / 'best.pt'
        if path.exists():
            model = SizeAgent(pretrained=False).to(DEV)
            model.load_state_dict(torch.load(path, weights_only=True))
            sizes[algo] = model
    base_size = pred[:, 2:] - pred[:, :2]
    print('--- box IoU>=0.5: nguon tam x nguon kich thuoc')
    for cname, c in centres.items():
        row = {}
        v = np_iou(box(c, base_size), gt)
        row['baseline size'] = {'hits': int((v >= 0.5).sum()), 'success': float((v >= 0.5).mean()), 'mean_iou': float(v.mean()),
                                'focal': float((v[~large] >= 0.5).mean()), 'large': float((v[large] >= 0.5).mean())}
        ct = torch.tensor(c, device=DEV, dtype=torch.float32)
        for algo, model in sizes.items():
            b, _ = rollout(model, data, te, ct)
            v = best_iou(b, gt_all, valid).cpu().numpy()
            row[f'RL size ({algo})'] = {'hits': int((v >= 0.5).sum()), 'success': float((v >= 0.5).mean()), 'mean_iou': float(v.mean()),
                                        'focal': float((v[~large] >= 0.5).mean()), 'large': float((v[large] >= 0.5).mean())}
            if cname == 'fused':
                out[f'fused_by_votes_{algo}'] = {int(n): {'share': float((votes == n).mean()), 'box_success': float((v[votes == n] >= 0.5).mean())}
                                                for n in (3, 2, 1) if (votes == n).any()}
        out['box'][cname] = row
        print(f"tam {cname:<9}", ' | '.join(f"{k}: {r['hits']} ({r['success']:.1%}, IoU {r['mean_iou']:.3f}, khu tru {r['focal']:.1%}, lon {r['large']:.1%})" for k, r in row.items()))
    for algo in sizes:
        r = load(SIZE_RUN / f'within_{algo}' / 'fold0' / 'result.json')
        out[f'size_{algo}'] = {'selected_iter': r['selected_iter'], 'train_gt_centre': r['train_probe_gt_centre']['success'],
                               'test_gt_centre': r['test_gt_centre']['success'], 'test_chain': r['test']['success'],
                               'mean_steps': r['test']['mean_steps']}
        print(f"size-{algo}: chon it {r['selected_iter']} | tam GT: train {r['train_probe_gt_centre']['success']:.1%} test {r['test_gt_centre']['success']:.1%} "
              f"| chuoi {r['test']['hits']}/{r['test']['n']} ({r['test']['success']:.1%}) IoU {r['test']['mean_iou']:.3f}")
    print('baseline: box', base_run['test']['hits'], '/', base_run['test']['n'], f"({base_run['test']['success']:.1%}) IoU {base_run['test']['mean_iou']:.3f}",
          f"| kich thuoc voi tam GT {base_run['test']['success_if_gt_centre']:.1%} | train {base_run['train_probe']['success']:.1%}")
    print('so phieu (R=16):', {int(n): f'{(votes == n).mean():.1%}' for n in (3, 2, 1)}, '|', {k: v for k, v in out.items() if k.startswith('fused_by_votes')})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'results.json').write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
