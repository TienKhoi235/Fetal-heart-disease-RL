"""Vẽ hình minh họa chuỗi "tìm tâm -> tìm kích thước -> box" cho báo cáo.

Ảnh minh họa được chọn theo QUY TẮC CỐ ĐỊNH, không theo kết quả: frame giữa (theo số frame) của từng video test
trong fold. Vì vậy hình có cả ca đúng lẫn ca sai.

Chạy:  python report_center_pipeline.py --fold 0 --algo dqn
"""
import argparse
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Rectangle

import center_rl_agent as centre_mod
import size_rl_agent as size_mod
from center_heatmap_baseline import DEV, CentreNet, decode, load_images, iou
from center_heatmap_baseline import RUN as BASELINE_RUN
from kvasir_center_split import W, fold_indices, load_split
from package_paths import REPORTS

OUT = REPORTS / '2026-11-26_center-then-box' / 'figures'
LEVEL_COLOUR = ('#ff3b30', '#ff9500', '#ffe600')          # mức 32 / 12 / 4 px
GT_COLOUR, RL_COLOUR, BASE_COLOUR = '#00e676', '#ff3b30', '#40c4ff'


class Mini:
    """Chỉ nạp vài ảnh cần vẽ (không nạp cả bộ dữ liệu lên GPU)."""

    def __init__(self, items):
        self.img = load_images(items).to(DEV)
        m = max(len(x['boxes']) for x in items)
        self.box = torch.zeros(len(items), m, 4, device=DEV)
        self.valid = torch.zeros(len(items), m, dtype=torch.bool, device=DEV)
        for i, x in enumerate(items):
            for j, b in enumerate(x['boxes']):
                self.box[i, j] = torch.tensor(b, dtype=torch.float32)
                self.valid[i, j] = True


def pick_examples(manifest, fold):
    _, _, te = fold_indices(manifest, fold)
    items = manifest['items']
    by_video = {}
    for i in te:
        by_video.setdefault(items[i]['video'], []).append(i)
    chosen = []
    for video in sorted(by_video):
        ids = sorted(by_video[video], key=lambda i: items[i]['frame'])
        chosen.append(ids[len(ids) // 2])
    return chosen


@torch.no_grad()
def centre_paths(model, data):
    """Đường đi của agent tìm tâm từ từng điểm xuất phát: list[start] -> (pos [T+1,n,2], level [T+1,n], length [n])."""
    n = len(data.img)
    rows = torch.arange(n, device=DEV)
    out, finals = [], []
    for start in centre_mod.STARTS:
        envs = centre_mod.Envs(n, data.box.shape[1])
        envs.reset(envs.rows, rows, torch.zeros(n, dtype=torch.long, device=DEV), torch.tensor(start, device=DEV).expand(n, 2), model, data)
        while not envs.done.all():
            envs.step(model.q(envs.fmap, envs.rows, envs.pos, envs.level).argmax(1))
        out.append((envs.path.cpu().numpy(), envs.level_log.cpu().numpy(), envs.t.cpu().numpy()))
        finals.append(envs.pos.clone())
    finals = torch.stack(finals, 1)
    medoid = finals[rows, torch.cdist(finals, finals).sum(2).argmin(1)]
    return out, finals.cpu().numpy(), medoid


@torch.no_grad()
def size_paths(model, data, centres):
    """Chuỗi kích thước từ từng kích thước xuất phát, và box cuối (medoid của 3 lượt)."""
    n = len(data.img)
    rows = torch.arange(n, device=DEV)
    out, finals = [], []
    for start in size_mod.STARTS:
        envs = size_mod.Envs(n, data.box.shape[1])
        envs.reset(envs.rows, rows, torch.zeros(n, dtype=torch.long, device=DEV), torch.tensor(start, device=DEV).expand(n, 2), model, data, centres=centres)
        while not envs.done.all():
            envs.step(model.q(envs.fmap, envs.rows, envs.centre, envs.u, envs.level).argmax(1))
        out.append((envs.path.cpu().numpy(), envs.level_log.cpu().numpy(), envs.t.cpu().numpy()))
        finals.append(envs.u.clone())
    finals = torch.stack(finals, 1)
    pick = torch.cdist(finals, finals).sum(2).argmin(1)
    return out, pick.cpu().numpy(), size_mod.make_box(centres, finals[rows, pick])


def rect(ax, box, colour, style='-', width=2.0, label=None):
    ax.add_patch(Rectangle((box[0], box[1]), box[2] - box[0], box[3] - box[1], fill=False, edgecolor=colour, linestyle=style, linewidth=width, label=label))


def panel(ax, image, title):
    ax.imshow(image)
    ax.set_xlim(0, W)
    ax.set_ylim(W, 0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=8)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--fold', type=int, default=0)
    p.add_argument('--algo', default='dqn')
    p.add_argument('--base-tag', default='main')
    p.add_argument('--centre-tag', default='')
    p.add_argument('--size-tag', default='')
    p.add_argument('--name', default='', help='hậu tố tên tệp hình')
    p.add_argument('--max-examples', type=int, default=6)
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = load_split()
    args.name = args.name or f'fold{args.fold}'
    chosen = pick_examples(manifest, args.fold)
    if len(chosen) > args.max_examples:                              # nhiều video: lấy đều theo thứ tự tên video
        chosen = [chosen[i] for i in sorted(set(np.linspace(0, len(chosen) - 1, args.max_examples).round().astype(int).tolist()))]
    items = [manifest['items'][i] for i in chosen]
    data = Mini(items)
    images = data.img.permute(0, 2, 3, 1).cpu().numpy()
    n = len(items)

    centre_model = centre_mod.Agent(pretrained=False).to(DEV)
    centre_model.load_state_dict(torch.load(centre_mod.RUN / (args.centre_tag or args.algo) / f'fold{args.fold}' / 'best.pt', weights_only=True))
    paths, finals, medoid = centre_paths(centre_model, data)
    size_model = size_mod.SizeAgent(pretrained=False).to(DEV)
    size_model.load_state_dict(torch.load(size_mod.RUN / (args.size_tag or args.algo) / f'fold{args.fold}' / 'best.pt', weights_only=True))
    size_runs, picked, boxes = size_paths(size_model, data, medoid)

    baseline = {x['name']: x for x in json.loads((BASELINE_RUN / args.base_tag / f'fold{args.fold}' / 'result.json').read_text(encoding='utf-8'))['records']}
    rl_iou = size_mod.best_iou(boxes, data.box, data.valid).cpu().numpy()
    metrics = centre_mod.centre_metrics(medoid, data.box, data.valid)
    centre_err = metrics['centre_err'].cpu().numpy()
    gt = metrics['gt'].cpu().numpy()
    medoid_np, boxes_np = medoid.cpu().numpy(), boxes.cpu().numpy()

    # ---- Hình 1: agent tìm tâm đi từ thô đến mịn
    fig, axes = plt.subplots(1, n, figsize=(3.1 * n, 3.7))
    for k, ax in enumerate(axes):
        panel(ax, images[k], f"{items[k]['cls']}\nsai số tâm {centre_err[k]:.0f} px, {paths[0][2][k]} bước")
        rect(ax, gt[k], GT_COLOUR, label='GT')
        for s in range(1, len(paths)):                                   # các điểm xuất phát khác: nét mảnh
            pos, _, length = paths[s]
            ax.plot(pos[k, :length[k] + 1, 0], pos[k, :length[k] + 1, 1], color='white', linewidth=0.6, alpha=0.6)
        pos, level, length = paths[0]                                    # xuất phát từ giữa ảnh: tô màu theo mức bước
        for t in range(length[k]):
            ax.plot(pos[k, t:t + 2, 0], pos[k, t:t + 2, 1], color=LEVEL_COLOUR[level[k, t]], linewidth=1.8, marker='o', markersize=2.5)
        ax.scatter(pos[k, 0, 0], pos[k, 0, 1], s=28, facecolor='white', edgecolor='black', zorder=5)
        ax.scatter(finals[k, :, 0], finals[k, :, 1], s=14, color='white', edgecolor='black', linewidth=0.4, zorder=6)
        ax.scatter(medoid_np[k, 0], medoid_np[k, 1], s=110, marker='*', color=RL_COLOUR, edgecolor='white', linewidth=0.6, zorder=7)
    handles = [plt.Line2D([], [], color=c, linewidth=2, label=f'bước {int(s)} px') for c, s in zip(LEVEL_COLOUR, centre_mod.STEPS)]
    handles += [plt.Line2D([], [], color=GT_COLOUR, linewidth=2, label='GT'),
                plt.Line2D([], [], color=RL_COLOUR, marker='*', linestyle='', markersize=10, label='tâm dự đoán (medoid 5 lượt)')]
    fig.legend(handles=handles, loc='lower center', ncol=5, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    fig.savefig(OUT / f'center_search_{args.name}.png', dpi=200)
    plt.close(fig)

    # ---- Hình 2: agent kích thước nới/thu box quanh tâm đã tìm
    fig, axes = plt.subplots(1, n, figsize=(3.1 * n, 3.7))
    for k, ax in enumerate(axes):
        units, level, length = size_runs[picked[k]]
        panel(ax, images[k], f"{items[k]['cls']}\nIoU cuối {rl_iou[k]:.2f}, {length[k]} bước")
        rect(ax, gt[k], GT_COLOUR)
        centre = medoid[k:k + 1]
        draw = lambda t, colour, style, width: rect(ax, size_mod.make_box(centre, torch.tensor(units[k, t:t + 1], device=DEV))[0].cpu().numpy(), colour, style, width)
        draw(0, 'white', ':', 1.2)
        ends = [t for t in range(1, length[k] + 1) if level[k, t] != level[k, t - 1]]
        for t, colour in zip(ends, LEVEL_COLOUR[1:]):
            draw(t, colour, '--', 1.2)
        rect(ax, boxes_np[k], RL_COLOUR, '-', 2.2)
        ax.scatter(medoid_np[k, 0], medoid_np[k, 1], s=60, marker='*', color=RL_COLOUR, edgecolor='white', linewidth=0.5, zorder=7)
    handles = [plt.Line2D([], [], color='white', linestyle=':', label='box xuất phát', path_effects=None),
               plt.Line2D([], [], color=LEVEL_COLOUR[1], linestyle='--', label='sau mức thô'),
               plt.Line2D([], [], color=LEVEL_COLOUR[2], linestyle='--', label='sau mức vừa'),
               plt.Line2D([], [], color=RL_COLOUR, linewidth=2.2, label='box cuối'),
               plt.Line2D([], [], color=GT_COLOUR, linewidth=2, label='GT')]
    legend = fig.legend(handles=handles, loc='lower center', ncol=5, fontsize=8, frameon=True, facecolor='#888888', edgecolor='none')
    for text in legend.get_texts():
        text.set_color('white')
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    fig.savefig(OUT / f'size_search_{args.name}.png', dpi=200)
    plt.close(fig)

    # ---- Hình 3: box cuối của chuỗi RL so với GT và baseline có giám sát
    fig, axes = plt.subplots(1, n, figsize=(3.1 * n, 3.7))
    summary = []
    for k, ax in enumerate(axes):
        b = baseline[items[k]['name']]
        panel(ax, images[k], f"{items[k]['cls']}\nIoU: RL {rl_iou[k]:.2f} | baseline {b['iou']:.2f}")
        rect(ax, gt[k], GT_COLOUR)
        rect(ax, b['pred'], BASE_COLOUR, '--', 1.8)
        rect(ax, boxes_np[k], RL_COLOUR, '-', 2.0)
        summary.append({'name': items[k]['name'], 'video': items[k]['video'], 'cls': items[k]['cls'], 'centre_err_px': float(centre_err[k]),
                        'rl_iou': float(rl_iou[k]), 'baseline_iou': float(b['iou'])})
    handles = [plt.Line2D([], [], color=GT_COLOUR, linewidth=2, label='GT'),
               plt.Line2D([], [], color=RL_COLOUR, linewidth=2, label=f'chuỗi RL ({args.algo.upper()})'),
               plt.Line2D([], [], color=BASE_COLOUR, linewidth=2, linestyle='--', label='baseline có giám sát')]
    fig.legend(handles=handles, loc='lower center', ncol=3, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    fig.savefig(OUT / f'final_boxes_{args.name}.png', dpi=200)
    plt.close(fig)

    # ---- Hình 4: baseline (hàng trên) và RL (hàng dưới) trên CÙNG ảnh
    base_model = CentreNet(pretrained=False).to(DEV)
    base_model.load_state_dict(torch.load(BASELINE_RUN / args.base_tag / f'fold{args.fold}' / 'best.pt', weights_only=True))
    base_model.eval()
    with torch.no_grad():
        heat, off, size = base_model(data.img.float() / 255)
        base_boxes, _ = decode(heat, off, size)
        heat_up = torch.nn.functional.interpolate(heat.sigmoid(), size=(W, W), mode='bilinear', align_corners=False)[:, 0].cpu().numpy()
        base_iou = size_mod.best_iou(base_boxes, data.box, data.valid).cpu().numpy()
    base_np = base_boxes.cpu().numpy()
    flat = heat.flatten(1).argmax(1).cpu().numpy()
    peak = np.stack([(flat % heat.shape[-1] + 0.5) * 4, (flat // heat.shape[-1] + 0.5) * 4], 1)       # đỉnh heatmap (pixel)
    fig, axes = plt.subplots(2, n, figsize=(3.1 * n, 7.0))
    for k in range(n):
        ax = axes[0, k]
        panel(ax, images[k], f"{items[k]['cls']}\nBaseline: IoU {base_iou[k]:.2f}")
        shown = heat_up[k] / max(heat_up[k].max(), 1e-6)
        ax.imshow(shown, cmap='jet', alpha=np.clip(shown, 0, 1) * 0.6, vmin=0, vmax=1)
        ax.set_xlim(0, W)
        ax.set_ylim(W, 0)
        rect(ax, gt[k], GT_COLOUR)
        rect(ax, base_np[k], BASE_COLOUR, '-', 2.0)
        ax.scatter(peak[k, 0], peak[k, 1], s=90, marker='X', color=BASE_COLOUR, edgecolor='white', linewidth=0.8, zorder=7)
        ax = axes[1, k]
        pos, level, length = paths[0]
        panel(ax, images[k], f"RL (DQN): IoU {rl_iou[k]:.2f}, tâm {length[k]} bước")
        rect(ax, gt[k], GT_COLOUR)
        for t in range(length[k]):
            ax.plot(pos[k, t:t + 2, 0], pos[k, t:t + 2, 1], color=LEVEL_COLOUR[level[k, t]], linewidth=1.8, marker='o', markersize=2.5)
        ax.scatter(pos[k, 0, 0], pos[k, 0, 1], s=28, facecolor='white', edgecolor='black', zorder=5)
        rect(ax, boxes_np[k], RL_COLOUR, '-', 2.0)
        ax.scatter(medoid_np[k, 0], medoid_np[k, 1], s=110, marker='*', color=RL_COLOUR, edgecolor='white', linewidth=0.6, zorder=7)
    handles = [plt.Line2D([], [], color=GT_COLOUR, linewidth=2, label='GT'),
               plt.Line2D([], [], color=BASE_COLOUR, marker='X', linewidth=2, markersize=8, label='baseline: heatmap, đỉnh (tâm) và box'),
               plt.Line2D([], [], color=LEVEL_COLOUR[0], linewidth=2, label='RL: bước 32 px'),
               plt.Line2D([], [], color=LEVEL_COLOUR[1], linewidth=2, label='12 px'),
               plt.Line2D([], [], color=LEVEL_COLOUR[2], linewidth=2, label='4 px'),
               plt.Line2D([], [], color=RL_COLOUR, marker='*', linewidth=2, markersize=10, label='RL: tâm và box')]
    fig.legend(handles=handles, loc='lower center', ncol=6, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.04, 1, 0.98), h_pad=2.2)
    fig.savefig(OUT / f'baseline_vs_rl_{args.name}.png', dpi=180)
    plt.close(fig)

    (OUT / f'examples_{args.name}.json').write_text(json.dumps({'fold': args.fold, 'algo': args.algo, 'rule': 'middle frame of each test video', 'examples': summary},
                                               ensure_ascii=False, indent=2), encoding='utf-8')
    for row in summary:
        print(row)


if __name__ == '__main__':
    main()
