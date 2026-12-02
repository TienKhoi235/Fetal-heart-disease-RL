"""Lai: TÂM từ baseline có giám sát (hoặc tâm ghép 3 mô hình) + KÍCH THƯỚC từ agent RL (DQN) đã huấn luyện.

Không huấn luyện gì thêm. Với mỗi fold: lấy tâm đã dự đoán trên tập test, cho agent kích thước của fold đó chỉnh box.
In mọi tổ hợp để không chọn lọc: tâm baseline / tâm DQN / tâm ghép, mỗi loại đi với kích thước baseline hoặc kích thước RL.

Chạy:  python hybrid_centre_size.py
"""
import json

import numpy as np
import torch

from center_fusion_quick import fuse
from center_heatmap_baseline import DEV, Data
from center_heatmap_baseline import RUN as BASELINE_RUN
from center_rl_agent import LARGE_CLASSES
from center_rl_agent import RUN as CENTRE_RUN
from kvasir_center_split import K, W, fold_indices
from package_paths import EXPERIMENTS
from size_rl_agent import RUN as SIZE_RUN
from size_rl_agent import SizeAgent, best_iou, rollout

OUT = EXPERIMENTS / 'hybrid_centre_size'


def records(path):
    return {x['name']: x for x in json.loads(path.read_text(encoding='utf-8'))['records']}


def main():
    data = Data(normals=False)
    items = data.m['items']
    rows = []
    for fold in range(K):
        _, _, te = fold_indices(data.m, fold)
        names = [items[i]['name'] for i in te]
        base = records(BASELINE_RUN / 'main' / f'fold{fold}' / 'result.json')
        dqn = records(CENTRE_RUN / 'dqn' / f'fold{fold}' / 'result.json')
        pcl = records(CENTRE_RUN / 'pcl' / f'fold{fold}' / 'result.json')
        pred = np.array([base[n]['pred'] for n in names], float)
        c_base = (pred[:, :2] + pred[:, 2:]) / 2
        c_dqn = np.array([dqn[n]['centre'] for n in names], float)
        c_pcl = np.array([pcl[n]['centre'] for n in names], float)
        c_fused, votes = fuse(np.stack([c_base, c_dqn, c_pcl], 1), 16, 0)
        base_size = pred[:, 2:] - pred[:, :2]
        model = SizeAgent(pretrained=False).to(DEV)
        model.load_state_dict(torch.load(SIZE_RUN / 'dqn' / f'fold{fold}' / 'best.pt', weights_only=True))
        t = torch.as_tensor(te, device=DEV)
        gt, valid = data.box[t], data.valid[t]
        out = {}
        for label, centre in (('baseline', c_base), ('dqn', c_dqn), ('fused', c_fused)):
            c = torch.tensor(centre, device=DEV, dtype=torch.float32)
            boxes_rl, _ = rollout(model, data, te, c)
            half = torch.tensor(base_size, device=DEV, dtype=torch.float32) / 2
            boxes_base = torch.cat([c - half, c + half], 1).clamp(0, W)
            out[f'{label} centre + RL size'] = best_iou(boxes_rl, gt, valid).cpu().numpy()
            out[f'{label} centre + baseline size'] = best_iou(boxes_base, gt, valid).cpu().numpy()
        for k, i in enumerate(te):
            rows.append({'name': names[k], 'fold': fold, 'cls': items[i]['cls'], 'votes': int(votes[k]), **{key: float(v[k]) for key, v in out.items()}})
        print('fold', fold, {key: f'{(v >= 0.5).mean():.1%}' for key, v in out.items()}, flush=True)

    keys = [k for k in rows[0] if k not in ('name', 'fold', 'cls', 'votes')]
    large = np.array([r['cls'] in LARGE_CLASSES for r in rows])
    votes = np.array([r['votes'] for r in rows])
    summary = {}
    print('--- gop 5 fold: box IoU>=0.5 | IoU TB | khu tru | lon/lan toa')
    for key in keys:
        v = np.array([r[key] for r in rows])
        summary[key] = {'hits': int((v >= 0.5).sum()), 'success': float((v >= 0.5).mean()), 'mean_iou': float(v.mean()),
                        'focal': float((v[~large] >= 0.5).mean()), 'large': float((v[large] >= 0.5).mean())}
        s = summary[key]
        print(f"{key:<32} {s['hits']:>4} ({s['success']:.1%})  IoU TB {s['mean_iou']:.3f}  khu tru {s['focal']:.1%}  lon {s['large']:.1%}")
    v = np.array([r['fused centre + RL size'] for r in rows])
    print('--- tam ghep + kich thuoc RL, theo so mo hinh dong thuan')
    for n in (3, 2, 1):
        m = votes == n
        print(f'{n} phieu: {m.mean():.1%} so anh | box dung {(v[m] >= 0.5).mean():.1%}')
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'results.json').write_text(json.dumps({'summary': summary, 'records': rows}, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    main()
