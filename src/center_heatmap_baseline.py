"""Baseline CÓ GIÁM SÁT: heatmap tâm + hồi quy rộng/cao (kiểu CenterNet), trên split kvasir_center_split_v1.

Mốc để so với agent RL tìm tâm: cùng dữ liệu, cùng fold, cùng chỉ số.
Mạng: ResNet18 ImageNet (fine-tune) + FPN nhỏ ra bản đồ stride 4 (84x84) với ba đầu ra:
  heat : xác suất mỗi ô là tâm tổn thương (focal loss, đích Gaussian quanh tâm GT)
  off  : phần lẻ của tâm trong ô (L1)
  size : log(rộng/336), log(cao/336) tại ô tâm (L1 trong không gian log = sai số tương đối)
Suy luận: ô có heat lớn nhất -> tâm -> kích thước -> MỘT box mỗi ảnh. Không đọc GT.

Chọn checkpoint theo validation (số ảnh IoU >= 0,5, hòa thì IoU trung bình), khóa rồi mới chấm test.

Chạy:  python center_heatmap_baseline.py tests
       python center_heatmap_baseline.py train --fold -1        # cả 5 fold
       python center_heatmap_baseline.py finalize
"""
import argparse
import copy
import json
import math
import time
import warnings

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from kvasir_center_split import RUN as SPLIT_RUN
from kvasir_center_split import K, LARGE, W, fold_indices, load_normals, load_split
from package_paths import EXPERIMENTS, TORCH_HUB

RUN = EXPERIMENTS / 'center_heatmap_baseline'
DEV = 'cuda'
STRIDE = 4
G = W // STRIDE                      # 84 ô mỗi chiều
HIT_PX = 8                           # dung sai tâm: lệch tối đa 8 px trên mỗi trục
BATCH = 32


def seed_all(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.hub.set_dir(str(TORCH_HUB))


def iou(a, b):
    inter = (torch.minimum(a[..., 2:], b[..., 2:]) - torch.maximum(a[..., :2], b[..., :2])).clamp_min(0).prod(-1)
    union = (a[..., 2:] - a[..., :2]).prod(-1) + (b[..., 2:] - b[..., :2]).prod(-1) - inter
    return inter / union.clamp_min(1e-6)


def box_from(center, size):
    return torch.cat([center - size / 2, center + size / 2], -1)


# ---------------------------------------------------------------- dữ liệu
def load_images(items):
    img = torch.empty(len(items), 3, W, W, dtype=torch.uint8)
    for i, x in enumerate(items):
        with Image.open(x['path']) as im:
            assert im.size == (W, W), (x['name'], im.size)
            img[i] = torch.from_numpy(np.asarray(im.convert('RGB')).copy()).permute(2, 0, 1)
    return img


class Data:
    def __init__(self, normals=True):
        self.m = load_split()
        items = self.m['items']
        n, m = len(items), max(len(x['boxes']) for x in items)
        self.img = load_images(items).to(DEV)
        # Ảnh không tổn thương (nếu đã chạy `kvasir_center_split.py normals`): giữ trên CPU để tiết kiệm VRAM.
        self.normal_img = None
        if normals and (SPLIT_RUN / 'normals.json').exists():
            normal_items = load_normals()['items']
            self.normal_img = load_images(normal_items)
            self.normal_fold = np.array([x['fold'] for x in normal_items])
            normal_videos = sorted({x['video'] for x in normal_items})
            self.normal_video = np.array([normal_videos.index(x['video']) for x in normal_items])
        self.box = torch.zeros(n, m, 4, device=DEV)
        self.valid = torch.zeros(n, m, dtype=torch.bool, device=DEV)
        for i, x in enumerate(items):
            for j, b in enumerate(x['boxes']):
                self.box[i, j] = torch.tensor(b, dtype=torch.float32)
                self.valid[i, j] = True
        videos = sorted({x['video'] for x in items})
        self.video = np.array([videos.index(x['video']) for x in items])


def affine_augment(img, box, valid, gen):
    """Co giãn 0,77-1,3 lần quanh tâm ảnh rồi dịch tối đa 15% cạnh; phần lộ ra ngoài tô đen.

    Box đổi theo ảnh và được cắt về biên (giống quy ước nhãn gốc: box là phần tổn thương còn nhìn thấy).
    Ảnh nào làm một box hợp lệ mất hơn 40% diện tích hoặc còn cạnh < 8 px thì giữ nguyên, không biến đổi.
    """
    n, c = len(img), W / 2
    rand = lambda *shape: torch.rand(*shape, device=DEV, generator=gen)
    s = torch.exp((rand(n) * 2 - 1) * math.log(1.3))
    t = (rand(n, 2) * 2 - 1) * 0.15 * W
    moved = (box - c) * s[:, None, None] + c + t[:, None, :].repeat(1, 1, 2)
    clipped = moved.clamp(0, W)
    area = lambda b: (b[..., 2] - b[..., 0]).clamp_min(0) * (b[..., 3] - b[..., 1]).clamp_min(0)
    visible = area(clipped) / area(moved).clamp_min(1e-6)
    side = (clipped[..., 2:] - clipped[..., :2]).amin(-1)
    ok = (((visible >= 0.6) & (side >= 8)) | ~valid).all(1)
    s = torch.where(ok, s, torch.ones_like(s))
    t = torch.where(ok[:, None], t, torch.zeros_like(t))
    theta = torch.zeros(n, 2, 3, device=DEV)                       # ánh xạ ngược: tọa độ ảnh ra -> ảnh vào
    theta[:, 0, 0] = theta[:, 1, 1] = 1 / s
    theta[:, :, 2] = -t / (c * s[:, None])
    grid = F.affine_grid(theta, list(img.shape), align_corners=False)
    img = F.grid_sample(img, grid, mode='bilinear', padding_mode='zeros', align_corners=False)
    return img, torch.where(ok[:, None, None], clipped, box)


def colour_augment(img, gen):
    """Đổi sáng, lệch màu từng kênh và gamma: mô phỏng khác biệt tông màu giữa các video."""
    n = len(img)
    rand = lambda *shape: torch.rand(*shape, device=DEV, generator=gen)
    gain = (0.75 + 0.5 * rand(n, 1, 1, 1)) * torch.exp((rand(n, 3, 1, 1) * 2 - 1) * 0.15)
    gamma = torch.exp((rand(n, 1, 1, 1) * 2 - 1) * 0.25)
    return (img * gain).clamp(1e-4, 1) ** gamma


def augment(img, box, gen, color=True, valid=None, strong=False):
    """Lật ngang, lật dọc, chuyển vị (8 phép đối xứng của hình vuông) + đổi sáng nhẹ. Box đổi theo ảnh.

    strong=True thêm co giãn/dịch chuyển và đổi màu mạnh hơn.
    """
    n = len(img)
    if strong:
        img, box = affine_augment(img, box, valid, gen)
    for op in range(3):
        pick = torch.rand(n, device=DEV, generator=gen) < 0.5
        if not pick.any():
            continue
        b = box[pick]
        if op == 0:
            img[pick] = img[pick].flip(-1)
            box[pick] = torch.stack([W - b[..., 2], b[..., 1], W - b[..., 0], b[..., 3]], -1)
        elif op == 1:
            img[pick] = img[pick].flip(-2)
            box[pick] = torch.stack([b[..., 0], W - b[..., 3], b[..., 2], W - b[..., 1]], -1)
        else:
            img[pick] = img[pick].transpose(-1, -2)
            box[pick] = torch.stack([b[..., 1], b[..., 0], b[..., 3], b[..., 2]], -1)
    if color and strong:
        img = colour_augment(img, gen)
    elif color:
        gain = 0.8 + 0.4 * torch.rand(n, 1, 1, 1, device=DEV, generator=gen)
        bias = 0.2 * (torch.rand(n, 1, 1, 1, device=DEV, generator=gen) - 0.5)
        img = (img * gain + bias).clamp(0, 1)
    return img, box


# ---------------------------------------------------------------- đích và giải mã
def encode(box, valid):
    """box [B,M,4] pixel -> heat [B,1,G,G], idx [B,M] (ô tâm), off [B,M,2], size [B,M,2] (log tỉ lệ)."""
    wh = (box[..., 2:] - box[..., :2]).clamp_min(1)
    centre = (box[..., :2] + box[..., 2:]) / 2 / STRIDE
    cell = centre.floor().clamp(0, G - 1)
    off = centre - cell
    sigma = (0.1 * wh.prod(-1).sqrt() / STRIDE).clamp_min(1.0)        # Gaussian rộng theo cỡ box
    grid = torch.arange(G, device=box.device, dtype=torch.float32)
    d2 = (grid[None, None, None, :] - cell[..., 0, None, None]) ** 2 + (grid[None, None, :, None] - cell[..., 1, None, None]) ** 2
    g = torch.exp(-d2 / (2 * sigma[..., None, None] ** 2)) * valid[..., None, None]
    heat = g.amax(1, keepdim=True)
    idx = (cell[..., 1] * G + cell[..., 0]).long()
    return heat, idx, off, torch.log(wh / W)


def decode(heat, off, size):
    """Lấy ô heat lớn nhất -> một box mỗi ảnh (đã cắt về biên ảnh) và điểm tin cậy."""
    n = len(heat)
    score, idx = heat.flatten(1).float().max(1)
    rows = torch.arange(n, device=heat.device)
    o = off.flatten(2).float()[rows, :, idx]
    s = size.flatten(2).float()[rows, :, idx]
    cell = torch.stack([idx % G, idx // G], -1).float()
    centre = (cell + o) * STRIDE
    wh = (W * torch.exp(s.clamp(-6, 0.5))).clamp(4, W)
    return box_from(centre, wh).clamp(0, W), score.sigmoid()


def loss_fn(out, target):
    heat_logit, off, size = (x.float() for x in out)
    heat, idx, off_t, size_t, valid = target
    p = heat_logit.sigmoid().clamp(1e-4, 1 - 1e-4)
    pos = heat.eq(1)
    focal = -(((1 - p) ** 2 * p.log())[pos].sum() + ((1 - heat) ** 4 * p ** 2 * (1 - p).log())[~pos].sum()) / pos.sum().clamp_min(1)

    def at(maps):
        return maps.flatten(2).gather(2, idx[:, None, :].expand(-1, 2, -1)).transpose(1, 2)

    count = valid.sum().clamp_min(1)
    l_off = ((at(off) - off_t).abs().sum(-1) * valid).sum() / count
    l_size = ((at(size) - size_t).abs().sum(-1) * valid).sum() / count
    return focal + l_off + l_size, {'focal': float(focal), 'off': float(l_off), 'size': float(l_size)}


# ---------------------------------------------------------------- mô hình
class CentreNet(nn.Module):
    def __init__(self, pretrained=True, freeze_early=False):
        super().__init__()
        self.freeze_early = freeze_early                         # giữ nguyên stem + layer1 của ImageNet
        r = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool)
        self.layers = nn.ModuleList([r.layer1, r.layer2, r.layer3, r.layer4])
        self.lateral = nn.ModuleList([nn.Conv2d(c, 64, 1) for c in (64, 128, 256, 512)])
        self.smooth = nn.Sequential(nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True))

        def head(channels):
            return nn.Sequential(nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(64, channels, 1))

        self.heat, self.off, self.size = head(1), head(2), head(2)
        self.heat[-1].bias.data.fill_(-2.19)
        self.size[-1].bias.data.fill_(-1.5)                      # khoảng log(73/336)
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        if freeze_early:
            for p in list(self.stem.parameters()) + list(self.layers[0].parameters()):
                p.requires_grad_(False)

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_early:                                    # BatchNorm của phần đóng băng không cập nhật thống kê
            self.stem.eval()
            self.layers[0].eval()
        return self

    def backbone_parameters(self):
        return [p for p in list(self.stem.parameters()) + list(self.layers.parameters()) if p.requires_grad]

    def forward(self, x):
        x = self.stem((x - self.mean) / self.std)
        feats = []
        for layer in self.layers:
            x = layer(x)
            feats.append(x)
        p = self.lateral[3](feats[3])
        for i in (2, 1, 0):
            p = self.lateral[i](feats[i]) + F.interpolate(p, size=feats[i].shape[-2:], mode='nearest')
        p = self.smooth(p)
        return self.heat(p), self.off(p), self.size(p)


# ---------------------------------------------------------------- đánh giá
@torch.no_grad()
def forward_boxes(model, images_u8):
    """images_u8: tensor uint8 [n,3,W,W] (CPU hoặc GPU) -> box [n,4] và điểm heat lớn nhất [n]."""
    model.eval()
    boxes, scores = [], []
    for part in images_u8.split(128):
        with torch.autocast('cuda', dtype=torch.float16):
            out = model(part.to(DEV).float() / 255)
        b, s = decode(*out)
        boxes.append(b)
        scores.append(s)
    return torch.cat(boxes), torch.cat(scores)


def predict(model, data, ids):
    return forward_boxes(model, data.img[torch.as_tensor(ids, device=DEV)])


def auc(pos, neg):
    """P(điểm ảnh bệnh > điểm ảnh thường) + 0,5·P(bằng nhau). Xử lý đúng trường hợp điểm bằng nhau."""
    neg = neg.double().sort().values
    below = torch.searchsorted(neg, pos.double(), right=False)
    upto = torch.searchsorted(neg, pos.double(), right=True)
    return float((below + 0.5 * (upto - below)).double().mean() / len(neg))


def detection_auc(model, data, lesion_ids, fold):
    """Điểm heat lớn nhất có tách được ảnh bệnh (fold này) khỏi ảnh bình thường của CÙNG các video giữ lại không."""
    if data.normal_img is None:
        return None
    held = np.where(data.normal_fold == fold)[0]
    if len(held) == 0:
        return None
    pos = predict(model, data, lesion_ids)[1]
    neg = forward_boxes(model, data.normal_img[torch.as_tensor(held)])[1]
    return {'auc': auc(pos, neg), 'n_lesion': len(lesion_ids), 'n_normal': int(len(held))}


def per_image(pred, gt, valid):
    """Chỉ số từng ảnh so với GT khớp nhất (ảnh nhiều GT: lấy GT có IoU lớn nhất)."""
    v = iou(pred[:, None], gt).masked_fill(~valid, -1)
    best = v.argmax(1)
    g = gt[torch.arange(len(gt), device=gt.device), best]
    pc, gc = (pred[:, :2] + pred[:, 2:]) / 2, (g[:, :2] + g[:, 2:]) / 2
    ps, gs = pred[:, 2:] - pred[:, :2], g[:, 2:] - g[:, :2]
    d = (pc - gc).abs()
    return {'iou': v.amax(1), 'gt': g,
            'centre_err': d.norm(dim=-1), 'centre_cheb': d.amax(-1),
            'centre_in_gt': ((pc >= g[:, :2]) & (pc <= g[:, 2:])).all(-1),
            'iou_pred_centre_gt_size': iou(box_from(pc, gs).clamp(0, W), g),      # chỉ đo chất lượng TÂM
            'iou_gt_centre_pred_size': iou(box_from(gc, ps).clamp(0, W), g),      # chỉ đo chất lượng KÍCH THƯỚC
            'area_frac': gs.prod(-1) / (W * W)}


def summary(r, mask=None):
    pick = (lambda x: x if mask is None else x[mask])
    n = int(len(pick(r['iou'])))
    if n == 0:
        return {'n': 0}
    f = lambda x: float(pick(x).float().mean())
    return {'n': n, 'hits': int((pick(r['iou']) >= 0.5).sum()), 'success': f(r['iou'] >= 0.5), 'mean_iou': f(r['iou']),
            'centre_err_median_px': float(pick(r['centre_err']).median()), 'centre_err_mean_px': f(r['centre_err']),
            'centre_within_8px': f(r['centre_cheb'] <= HIT_PX), 'centre_in_gt': f(r['centre_in_gt']),
            'success_if_gt_size': f(r['iou_pred_centre_gt_size'] >= 0.5),
            'success_if_gt_centre': f(r['iou_gt_centre_pred_size'] >= 0.5)}


def evaluate(model, data, ids):
    pred, score = predict(model, data, ids)
    t = torch.as_tensor(ids, device=DEV)
    r = per_image(pred, data.box[t], data.valid[t])
    return pred, score, r


# ---------------------------------------------------------------- huấn luyện
def train_fold(data, fold, args):
    seed_all(args.seed + fold)
    out_dir = RUN / args.tag / f'fold{fold}'
    out_dir.mkdir(parents=True, exist_ok=True)
    tr, va, te = fold_indices(data.m, fold)
    gen = torch.Generator(device=DEV).manual_seed(args.seed + fold)
    # Lấy mẫu: khối lượng mỗi video tỉ lệ căn bậc hai số ảnh, để video dài không lấn át video ngắn.
    counts = np.bincount(data.video[tr], minlength=data.video.max() + 1)
    weight = torch.tensor(counts[data.video[tr]] ** -0.5, device=DEV, dtype=torch.float32)
    tr_t = torch.as_tensor(tr, device=DEV)
    strong = args.aug == 'strong'
    if args.normals:
        # Ảnh bình thường dùng để train: mọi video trừ video của fold test và fold validation (fold -1 luôn được dùng).
        assert data.normal_img is not None, 'chưa có normals.json: chạy `kvasir_center_split.py normals` trước'
        val_fold = (fold + 1) % K
        normal_pool = np.where((data.normal_fold != fold) & (data.normal_fold != val_fold))[0]
        normal_counts = np.bincount(data.normal_video[normal_pool], minlength=data.normal_video.max() + 1)
        normal_weight = torch.tensor(normal_counts[data.normal_video[normal_pool]] ** -0.5, dtype=torch.float32)
        normal_pool_t = torch.as_tensor(normal_pool)
        cpu_gen = torch.Generator().manual_seed(args.seed + fold)

    model = CentreNet(freeze_early=args.freeze).to(DEV)
    backbone = model.backbone_parameters()
    backbone_ids = {id(p) for p in backbone}
    new = [p for p in model.parameters() if p.requires_grad and id(p) not in backbone_ids]
    opt = torch.optim.AdamW([{'params': backbone, 'lr': args.backbone_lr}, {'params': new, 'lr': 1e-3}], weight_decay=1e-4)
    warm = min(100, args.iters // 10)
    schedule = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: (i + 1) / warm if i < warm else
                                                 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * (i - warm) / max(1, args.iters - warm))))
    scaler = torch.amp.GradScaler('cuda')
    curve, best, best_key, start = [], None, None, time.time()
    probe = np.random.RandomState(0).permutation(tr)[:500]           # mẫu train cố định để đo khoảng cách train-val

    for it in range(1, args.iters + 1):
        model.train()
        ids = tr_t[torch.multinomial(weight, BATCH, replacement=True, generator=gen)]
        img, box, valid = data.img[ids].float() / 255, data.box[ids].clone(), data.valid[ids]
        if args.normals:                                         # thêm ảnh bình thường: đích heatmap toàn 0
            pick = normal_pool_t[torch.multinomial(normal_weight, args.normals, replacement=True, generator=cpu_gen)]
            img = torch.cat([img, data.normal_img[pick].to(DEV).float() / 255])
            box = torch.cat([box, torch.zeros(args.normals, *box.shape[1:], device=DEV)])
            valid = torch.cat([valid, torch.zeros(args.normals, valid.shape[1], dtype=torch.bool, device=DEV)])
        img, box = augment(img, box, gen, valid=valid, strong=strong)
        target = (*encode(box, valid), valid)
        with torch.autocast('cuda', dtype=torch.float16):
            out = model(img)
        loss, parts = loss_fn(out, target)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        schedule.step()
        if it % args.eval_every == 0 or it == args.iters:
            val = summary(evaluate(model, data, va)[2])
            row = {'iter': it, 'loss': float(loss), **parts, 'val_hits': val['hits'], 'val_success': val['success'],
                   'val_mean_iou': val['mean_iou'], 'val_centre_within_8px': val['centre_within_8px'],
                   'elapsed_s': round(time.time() - start)}
            curve.append(row)
            print(f"fold {fold} it {it:5d} loss {float(loss):.3f} | val {val['hits']}/{val['n']} "
                  f"iou {val['mean_iou']:.3f} tam<=8px {val['centre_within_8px']:.3f} | {row['elapsed_s']}s", flush=True)
            key = (val['hits'], val['mean_iou'])
            if best_key is None or key > best_key:
                best_key, best = key, {'iter': it, 'state': copy.deepcopy(model.state_dict()), 'val': val}

    # Khóa lựa chọn theo validation TRƯỚC khi chấm test.
    model.load_state_dict(best['state'])
    torch.save(best['state'], out_dir / 'best.pt')
    pred, score, r = evaluate(model, data, te)
    items = data.m['items']
    records = [{'name': items[i]['name'], 'video': items[i]['video'], 'cls': items[i]['cls'], 'fold': fold,
                'pred': [round(float(v), 2) for v in pred[k]], 'gt': [float(v) for v in r['gt'][k]],
                'score': round(float(score[k]), 4), 'iou': round(float(r['iou'][k]), 4),
                'centre_err': round(float(r['centre_err'][k]), 2), 'centre_cheb': round(float(r['centre_cheb'][k]), 2),
                'centre_in_gt': bool(r['centre_in_gt'][k]),
                'iou_pred_centre_gt_size': round(float(r['iou_pred_centre_gt_size'][k]), 4),
                'iou_gt_centre_pred_size': round(float(r['iou_gt_centre_pred_size'][k]), 4)}
               for k, i in enumerate(te)]
    result = {'fold': fold, 'seed': args.seed + fold, 'iters': args.iters, 'batch': BATCH,
              'config': {'aug': args.aug, 'backbone_lr': args.backbone_lr, 'freeze_early': args.freeze,
                         'normals_per_batch': args.normals, 'eval_every': args.eval_every},
              'detection_auc': {'val': detection_auc(model, data, va, (fold + 1) % K), 'test': detection_auc(model, data, te, fold)},
              'n_train': len(tr), 'n_val': len(va), 'n_test': len(te),
              'selected_iter': best['iter'], 'selection': 'validation hits (IoU>=0.5), then mean IoU; earliest tie',
              'val': best['val'], 'train_probe': summary(evaluate(model, data, probe)[2]), 'test': summary(r),
              'curve': curve, 'seconds': round(time.time() - start), 'records': records}
    (out_dir / 'result.json').write_text(json.dumps(result, ensure_ascii=False), encoding='utf-8')
    print(f"fold {fold} DONE: chon it {best['iter']} | val {best['val']['hits']}/{best['val']['n']} | "
          f"test {result['test']['hits']}/{result['test']['n']} iou {result['test']['mean_iou']:.3f}", flush=True)


def train(args):
    # GradScaler có thể bỏ qua bước tối ưu đầu tiên (gradient fp16 vô hạn) -> PyTorch cảnh báo thứ tự scheduler; vô hại.
    warnings.filterwarnings('ignore', message='Detected call of `lr_scheduler')
    folds = [k for k in (range(K) if args.fold < 0 else [args.fold])
             if args.force or not (RUN / args.tag / f'fold{k}' / 'result.json').exists()]
    if not folds:
        print('Mọi fold được yêu cầu đã có result.json; thêm --force để chạy lại.')
        return
    data = Data()
    for fold in folds:
        train_fold(data, fold, args)


def auc_stage(args):
    """Tính bổ sung AUC bệnh/thường cho một lượt đã train (đọc best.pt), ghi vào result.json của từng fold."""
    data = Data()
    for fold in range(K):
        path = RUN / args.tag / f'fold{fold}' / 'result.json'
        result = json.loads(path.read_text(encoding='utf-8'))
        model = CentreNet(pretrained=False).to(DEV)
        model.load_state_dict(torch.load(path.with_name('best.pt'), weights_only=True))
        _, va, te = fold_indices(data.m, fold)
        result['detection_auc'] = {'val': detection_auc(model, data, va, (fold + 1) % K), 'test': detection_auc(model, data, te, fold)}
        path.write_text(json.dumps(result, ensure_ascii=False), encoding='utf-8')
        print('fold', fold, result['detection_auc'], flush=True)


# ---------------------------------------------------------------- tổng hợp
def table(records, key):
    groups = {}
    for x in records:
        groups.setdefault(key(x), []).append(x)
    out = {}
    for name, xs in sorted(groups.items()):
        v = np.array([x['iou'] for x in xs])
        out[name] = {'n': len(xs), 'hits': int((v >= 0.5).sum()), 'success': float((v >= 0.5).mean()), 'mean_iou': float(v.mean()),
                     'centre_err_median_px': float(np.median([x['centre_err'] for x in xs])),
                     'centre_within_8px': float(np.mean([x['centre_cheb'] <= HIT_PX for x in xs])),
                     'centre_in_gt': float(np.mean([x['centre_in_gt'] for x in xs])),
                     'success_if_gt_size': float(np.mean([x['iou_pred_centre_gt_size'] >= 0.5 for x in xs])),
                     'success_if_gt_centre': float(np.mean([x['iou_gt_centre_pred_size'] >= 0.5 for x in xs]))}
    return out


def reference_rows(manifest):
    """Mốc không cần học: box ở giữa ảnh với kích thước trung vị của train, và box phủ toàn ảnh."""
    items = manifest['items']
    hits_centre = hits_full = 0
    for k in range(K):
        tr, _, te = fold_indices(manifest, k)
        sizes = np.array([[b[2] - b[0], b[3] - b[1]] for i in tr for b in items[i]['boxes']])
        mw, mh = np.median(sizes, 0)
        fixed = torch.tensor([[W / 2 - mw / 2, W / 2 - mh / 2, W / 2 + mw / 2, W / 2 + mh / 2]])
        full = torch.tensor([[0., 0., W, W]])
        for i in te:
            gt = torch.tensor(items[i]['boxes'], dtype=torch.float32)
            hits_centre += bool(iou(fixed, gt).max() >= 0.5)
            hits_full += bool(iou(full, gt).max() >= 0.5)
    n = len(items)
    return {'centre_box_train_median_size': {'n': n, 'hits': hits_centre, 'success': hits_centre / n},
            'full_image_box': {'n': n, 'hits': hits_full, 'success': hits_full / n}}


def finalize(args):
    manifest = load_split()
    folds = [json.loads((RUN / args.tag / f'fold{k}' / 'result.json').read_text(encoding='utf-8')) for k in range(K)]
    records = [x for f in folds for x in f['records']]
    assert len({x['name'] for x in records}) == len(records) == len(manifest['items']), 'mỗi ảnh phải làm test đúng một lần'
    area = lambda x: (x['gt'][2] - x['gt'][0]) * (x['gt'][3] - x['gt'][1]) / (W * W)
    by_video = table(records, lambda x: x['video'])
    result = {'protocol': {'split': manifest['version'], 'k': K, 'model': 'ResNet18-FPN stride 4, centre heatmap + offset + log size',
                           'iters_per_fold': folds[0]['iters'], 'batch': BATCH, 'metric': 'one box per image; hit = IoU >= 0.5 with best-matching GT',
                           'centre_tolerance_px': HIT_PX, 'selection': folds[0]['selection']},
              'pooled': table(records, lambda x: 'all')['all'],
              'macro_over_videos': {m: float(np.mean([v[m] for v in by_video.values()])) for m in
                                    ('success', 'mean_iou', 'centre_within_8px', 'centre_in_gt')},
              'by_fold': table(records, lambda x: x['fold']),
              'by_class': table(records, lambda x: x['cls']),
              'by_size': table(records, lambda x: 'large (>=10% area)' if area(x) >= LARGE else 'small (<10% area)'),
              'by_video': by_video,
              'config': folds[0].get('config', {'aug': 'basic', 'backbone_lr': 2e-4, 'freeze_early': False, 'normals_per_batch': 0}),
              'detection_auc_test_by_fold': [(f.get('detection_auc') or {}).get('test') for f in folds],
              'fold_runs': [{k: f[k] for k in ('fold', 'selected_iter', 'val', 'train_probe', 'test', 'seconds')} for f in folds],
              'references_no_learning': reference_rows(manifest)}
    (RUN / args.tag / 'results.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')

    def line(name, r):
        print(f"{name:<24} n={r['n']:>4}  IoU>=0.5 {r['hits']:>4} ({r['success']:.1%})  IoU TB {r['mean_iou']:.3f}  "
              f"tam<=8px {r['centre_within_8px']:.1%}  tam trong GT {r['centre_in_gt']:.1%}  "
              f"[GT size: {r['success_if_gt_size']:.1%} | GT tam: {r['success_if_gt_centre']:.1%}]  sai so tam {r['centre_err_median_px']:.1f}px")

    line('TAT CA (gop 5 fold)', result['pooled'])
    print('trung binh theo video    ', {k: round(v, 3) for k, v in result['macro_over_videos'].items()})
    for group in ('by_fold', 'by_size', 'by_class'):
        print('---', group)
        for name, r in result[group].items():
            line(str(name), r)
    print('--- train/val/test tung fold')
    for f in result['fold_runs']:
        print(f"fold {f['fold']}: chon it {f['selected_iter']} | train {f['train_probe']['success']:.1%} | "
              f"val {f['val']['success']:.1%} | test {f['test']['success']:.1%} | {f['seconds']}s")
    print('--- moc khong hoc:', {k: f"{v['hits']}/{v['n']} ({v['success']:.1%})" for k, v in result['references_no_learning'].items()})
    aucs = [a['auc'] for a in result['detection_auc_test_by_fold'] if a]
    if aucs:
        print('--- AUC benh/thuong tren test tung fold:', [round(a, 3) for a in aucs], '| trung binh', round(float(np.mean(aucs)), 3))


# ---------------------------------------------------------------- kiểm thử
def tests(args):
    seed_all(0)
    gen = torch.Generator(device=DEV).manual_seed(0)
    same = torch.tensor([[10., 20., 110., 220.]], device=DEV)
    assert torch.allclose(iou(same, same), torch.ones(1, device=DEV))
    assert float(iou(same, same + 1000)) == 0

    # 1) Tăng cường: box sau biến đổi phải trùng đúng hình chữ nhật vẽ trên ảnh.
    box = torch.tensor([[[40., 60., 120., 90.]], [[200., 10., 330., 300.]], [[0., 0., 50., 336.]], [[7., 250., 300., 280.]]], device=DEV).repeat(8, 1, 1)
    img = torch.zeros(len(box), 3, W, W, device=DEV)
    for i, b in enumerate(box[:, 0].long()):
        img[i, :, b[1]:b[3], b[0]:b[2]] = 1
    img2, box2 = augment(img.clone(), box.clone(), gen, color=False)
    assert not torch.equal(box2, box), 'tăng cường không đổi gì'
    for i in range(len(box)):
        ys, xs = torch.nonzero(img2[i, 0], as_tuple=True)
        drawn = torch.stack([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]).float()
        assert torch.equal(drawn, box2[i, 0]), (i, drawn, box2[i, 0])

    # 1b) Co giãn/dịch chuyển: box phải bám hình chữ nhật (sai số nội suy <= 1,5 px); ảnh bị loại thì giữ nguyên.
    ok_valid = torch.ones(len(box), 1, dtype=torch.bool, device=DEV)
    img3, box3 = affine_augment(img.clone(), box.clone(), ok_valid, gen)
    changed = (box3 != box).any(-1).squeeze(1)
    assert changed.any() and (box3 >= 0).all() and (box3 <= W).all()
    for i in range(len(box)):
        ys, xs = torch.nonzero(img3[i, 0] > 0.5, as_tuple=True)
        drawn = torch.stack([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]).float()
        assert (drawn - box3[i, 0]).abs().max() <= 1.5, (i, drawn, box3[i, 0])
    kept = ~changed
    assert torch.allclose(img3[kept], img[kept], atol=1e-4)
    none_valid = torch.zeros(len(box), 1, dtype=torch.bool, device=DEV)          # ảnh bình thường: luôn được biến đổi
    assert not torch.equal(affine_augment(img.clone(), box.clone(), none_valid, gen)[0], img)
    assert colour_augment(torch.rand(4, 3, 8, 8, device=DEV), gen).isfinite().all()

    # 1c) AUC xử lý đúng điểm bằng nhau.
    t = lambda *v: torch.tensor(v)
    assert auc(t(0.5), t(0.5)) == 0.5 and auc(t(0.9, 0.8), t(0.1, 0.2)) == 1.0 and auc(t(0.1), t(0.9, 0.8)) == 0.0
    assert abs(auc(t(0.5, 0.7), t(0.5, 0.6)) - 0.625) < 1e-9

    # 2) Mã hóa rồi giải mã đích phải trả lại đúng box GT.
    gt = torch.tensor([[[40., 60., 121., 91.], [0., 0., 0., 0.]], [[200., 10., 331., 301.], [0., 0., 0., 0.]],
                       [[3., 5., 336., 336.], [0., 0., 0., 0.]], [[100., 100., 104., 104.], [0., 0., 0., 0.]]], device=DEV)
    valid = torch.tensor([[True, False]] * 4, device=DEV)
    heat, idx, off, size = encode(gt, valid)
    assert heat.shape == (4, 1, G, G) and torch.all(heat.flatten(1).amax(1) == 1) and int(heat.eq(1).sum()) == 4
    logit = torch.where(heat.eq(1), 10.0, -10.0)
    off_map = torch.zeros(4, 2, G * G, device=DEV)
    size_map = torch.zeros(4, 2, G * G, device=DEV)
    rows = torch.arange(4, device=DEV)
    off_map[rows, :, idx[:, 0]] = off[:, 0]
    size_map[rows, :, idx[:, 0]] = size[:, 0]
    decoded, _ = decode(logit, off_map.view(4, 2, G, G), size_map.view(4, 2, G, G))
    assert torch.allclose(decoded, gt[:, 0], atol=1e-3), decoded
    perfect = (logit, off_map.view(4, 2, G, G), size_map.view(4, 2, G, G))
    total, parts = loss_fn(perfect, (heat, idx, off, size, valid))
    assert parts['off'] < 1e-5 and parts['size'] < 1e-5 and parts['focal'] < 0.05, parts

    # 3) Chỉ số: dự đoán trùng GT -> đúng hết; lệch tâm 9 px -> ra ngoài dung sai 8 px.
    r = per_image(gt[:, 0], gt, valid)
    assert summary(r)['hits'] == 4 and summary(r)['centre_within_8px'] == 1.0 and float(r['centre_err'].max()) == 0
    moved = gt[:2, 0] + torch.tensor([9., 0., 9., 0.], device=DEV)
    r = per_image(moved, gt[:2], valid[:2])
    assert summary(r)['centre_within_8px'] == 0 and summary(r)['success_if_gt_centre'] == 1.0

    # 4) Mạng chạy được và học được một batch (loss giảm).
    model = CentreNet().to(DEV)
    out = model(torch.rand(2, 3, W, W, device=DEV))
    assert [tuple(o.shape) for o in out] == [(2, 1, G, G), (2, 2, G, G), (2, 2, G, G)]
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = torch.rand(4, 3, W, W, device=DEV)
    target = (heat, idx, off, size, valid)
    first = None
    for _ in range(30):
        loss, _ = loss_fn(model(x), target)
        first = first or float(loss)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert float(loss) < 0.5 * first, (first, float(loss))
    print('BASELINE TESTS PASSED')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=['tests', 'train', 'auc', 'finalize'])
    p.add_argument('--aug', choices=['basic', 'strong'], default='basic')
    p.add_argument('--backbone-lr', type=float, default=2e-4)
    p.add_argument('--freeze', action='store_true', help='đóng băng stem + layer1 của ResNet18')
    p.add_argument('--normals', type=int, default=0, help='số ảnh bình thường thêm vào mỗi batch')
    p.add_argument('--fold', type=int, default=-1, help='-1 = cả 5 fold')
    p.add_argument('--iters', type=int, default=3000)
    p.add_argument('--eval-every', type=int, default=250)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--tag', default='main')
    p.add_argument('--force', action='store_true', help='chạy lại fold đã có result.json')
    args = p.parse_args()
    {'tests': tests, 'train': train, 'auc': auc_stage, 'finalize': finalize}[args.stage](args)
