"""Agent RL tìm TÂM tổn thương trên split kvasir_center_split_v1: so sánh DQN (ε-greedy) với PCL.

Môi trường (giống dò điểm mốc giải phẫu):
  - Agent là một ĐIỂM trên ảnh. 12 hành động = 4 hướng x 3 cỡ bước (32, 12, 4 px). KHÔNG có hành động STOP.
  - Kết thúc khi agent bước vào vị trí đã đi qua (dao động / đụng biên) hoặc hết 30 bước; tâm dự đoán = vị trí cuối.
  - Reward mỗi bước = (khoảng cách tới tâm GT trước − sau) / 32, cắt về [-1, 1]; +1 khi kết thúc trong dung sai 8 px.
  - Quan sát: ba cửa sổ đặc trưng lấy QUANH vị trí agent (vùng nhìn 96, 240, 672 px), 12 cờ "hành động này sẽ kết thúc"
    và số bước đã đi. GT không nằm trong quan sát.
Mạng: ResNet18 ImageNet + FPN ra bản đồ stride 8, học CHỈ từ loss RL (không có đầu ra giám sát nào).

Hai thuật toán dùng chung mạng, dữ liệu, replay và số lần cập nhật; chỉ khác chính sách hành động và hàm loss:
  dqn : Double + Dueling DQN, khai phá ε-greedy (1,0 -> 0,05), mạng đích.
  pcl : Path Consistency Learning hợp nhất (Nachum et al. 2017): V = τ·logsumexp(Q/τ), π = softmax(Q/τ),
        ép nhất quán trên đoạn đường đi d bước; khai phá bằng chính entropy của π, không cần ε và mạng đích.

Suy luận: 5 điểm xuất phát cố định, đi tham lam theo Q, lấy điểm cuối "trung tâm nhất" (medoid) của 5 lượt.
Chọn checkpoint theo validation rồi mới chấm test.

Chạy:  python center_rl_agent.py tests
       python center_rl_agent.py train --algo dqn --fold -1
       python center_rl_agent.py train --algo pcl --fold -1
       python center_rl_agent.py finalize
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
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.ops import roi_align

from center_heatmap_baseline import DEV, HIT_PX, Data, box_from, colour_augment, iou, seed_all
from center_heatmap_baseline import RUN as BASELINE_RUN
from kvasir_center_split import K, LARGE, W, fold_indices
from package_paths import EXPERIMENTS

RUN = EXPERIMENTS / 'center_rl_agent'
STEPS = (32., 12., 4.)
NA = 4 * len(STEPS)
T_MAX = 30
GAMMA = 0.9
R_SCALE = 32.0
BONUS = 1.0
FOVS = (96., 240., 672.)
BINS = 7
FEAT_STRIDE = 8
CHANNELS = 64
STARTS = ((168., 168.), (84., 84.), (252., 84.), (84., 252.), (252., 252.))
LARGE_CLASSES = ('Blood - fresh', 'Polyp', 'Foreign Body')
FAR = -1e4                               # giá trị lấp chỗ trống trong đường đi
MOVES = torch.tensor([[dx * s, dy * s] for s in STEPS for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1))], device=DEV)


def dihedral(img, box, code):
    """Áp một trong 8 phép đối xứng theo mã bit: 1 = lật ngang, 2 = lật dọc, 4 = chuyển vị. img hoặc box có thể None."""
    for bit in (1, 2, 4):
        pick = (code & bit) > 0
        if not pick.any():
            continue
        if img is not None:
            img[pick] = img[pick].flip(-1) if bit == 1 else img[pick].flip(-2) if bit == 2 else img[pick].transpose(-1, -2)
        if box is not None:
            b = box[pick]
            if bit == 1:
                box[pick] = torch.stack([W - b[..., 2], b[..., 1], W - b[..., 0], b[..., 3]], -1)
            elif bit == 2:
                box[pick] = torch.stack([b[..., 0], W - b[..., 3], b[..., 2], W - b[..., 1]], -1)
            else:
                box[pick] = torch.stack([b[..., 1], b[..., 0], b[..., 3], b[..., 2]], -1)
    return img, box


# ---------------------------------------------------------------- mạng
class Agent(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        r = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool)
        self.layers = nn.ModuleList([r.layer1, r.layer2, r.layer3, r.layer4])
        self.lateral = nn.ModuleList([nn.Conv2d(c, CHANNELS, 1) for c in (128, 256, 512)])
        self.smooth = nn.Sequential(nn.Conv2d(CHANNELS, CHANNELS, 3, padding=1), nn.BatchNorm2d(CHANNELS), nn.ReLU(inplace=True))
        self.conv = nn.Sequential(nn.Conv2d(len(FOVS) * CHANNELS, 128, 3, padding=1), nn.ReLU(inplace=True),
                                  nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(inplace=True))
        self.trunk = nn.Sequential(nn.Linear(128 * BINS * BINS + NA + 1, 256), nn.ReLU(inplace=True))
        self.value = nn.Linear(256, 1)
        self.advantage = nn.Linear(256, NA)
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def backbone_parameters(self):
        return list(self.stem.parameters()) + list(self.layers.parameters())

    def encode(self, img):
        """Ảnh [B,3,336,336] trong [0,1] -> bản đồ đặc trưng [B,64,42,42]. Chỉ phụ thuộc ảnh, tính một lần mỗi ảnh."""
        x = self.stem((img - self.mean) / self.std)
        feats = []
        for layer in self.layers:
            x = layer(x)
            feats.append(x)
        p = self.lateral[2](feats[3])
        for i in (2, 1):
            p = self.lateral[i - 1](feats[i]) + F.interpolate(p, size=feats[i].shape[-2:], mode='nearest')
        return self.smooth(p)

    def q(self, fmap, index, pos, flags, t):
        """Q cho N trạng thái: fmap [B,...], index [N] (trạng thái thuộc ảnh nào), pos [N,2] pixel, flags [N,NA], t [N]."""
        pos = pos.clamp(0, W)
        crops = []
        for fov in FOVS:
            rois = torch.cat([index[:, None].float(), pos - fov / 2, pos + fov / 2], 1)
            crops.append(roi_align(fmap.float(), rois, BINS, spatial_scale=1 / FEAT_STRIDE, sampling_ratio=2, aligned=True))
        h = self.conv(torch.cat(crops, 1)).flatten(1)
        h = self.trunk(torch.cat([h, flags.float(), (t.float() / T_MAX)[:, None]], 1))
        adv = self.advantage(h)
        return self.value(h) + adv - adv.mean(1, keepdim=True)


# ---------------------------------------------------------------- môi trường
class Envs:
    """n môi trường song song, mỗi môi trường là một ảnh (đã áp phép đối xứng `code`)."""

    def __init__(self, n, max_boxes):
        z = lambda *shape, dtype=torch.float32: torch.zeros(*shape, device=DEV, dtype=dtype)
        self.n = n
        self.rows = torch.arange(n, device=DEV)
        self.img, self.code, self.t = z(n, dtype=torch.long), z(n, dtype=torch.long), z(n, dtype=torch.long)
        self.pos = z(n, 2)
        self.path = torch.full((n, T_MAX + 1, 2), FAR, device=DEV)
        self.flag_log = z(n, T_MAX + 1, NA, dtype=torch.bool)
        self.act_log = z(n, T_MAX, dtype=torch.long)
        self.rew_log = z(n, T_MAX)
        self.centre, self.size = z(n, max_boxes, 2), z(n, max_boxes, 2)
        self.valid = z(n, max_boxes, dtype=torch.bool)
        self.fmap = torch.zeros(n, CHANNELS, W // FEAT_STRIDE, W // FEAT_STRIDE, device=DEV, dtype=torch.float16)
        self.done = torch.ones(n, device=DEV, dtype=torch.bool)

    @torch.no_grad()
    def reset(self, idx, img_ids, codes, starts, model, data):
        img, box = dihedral(data.img[img_ids].float() / 255, data.box[img_ids].clone(), codes)
        model.eval()
        with torch.autocast('cuda', dtype=torch.float16):
            self.fmap[idx] = model.encode(img).half()
        self.img[idx], self.code[idx], self.t[idx] = img_ids, codes, 0
        self.pos[idx] = starts
        self.path[idx] = FAR
        self.path[idx, 0] = starts
        self.centre[idx] = (box[..., :2] + box[..., 2:]) / 2
        self.size[idx] = box[..., 2:] - box[..., :2]
        self.valid[idx] = data.valid[img_ids]
        self.done[idx] = False

    def candidates(self):
        return (self.pos[:, None, :] + MOVES[None]).clamp(0, W)

    def flags(self):
        """Hành động nào sẽ kết thúc lượt: đích đến đã từng đi qua (gồm cả đứng yên vì đụng biên)."""
        cand = self.candidates()
        return (cand[:, :, None, :] == self.path[:, None, :, :]).all(-1).any(-1)

    def distance(self, p):
        d = (p[:, None, :] - self.centre).norm(dim=-1).masked_fill(~self.valid, float('inf'))
        return d.amin(1)

    def near(self, p):
        cheb = (p[:, None, :] - self.centre).abs().amax(-1).masked_fill(~self.valid, float('inf'))
        return cheb.amin(1) <= HIT_PX

    def step(self, action, flags):
        """Đi một bước ở các môi trường chưa kết thúc. Trả về reward và mặt nạ vừa-kết-thúc."""
        live = ~self.done
        new = self.candidates()[self.rows, action]
        reward = ((self.distance(self.pos) - self.distance(new)) / R_SCALE).clamp(-1, 1)
        t = self.t.clamp(max=T_MAX - 1)
        ended = live & (flags[self.rows, action] | (t + 1 >= T_MAX))
        reward = reward + BONUS * (ended & self.near(new))
        r = self.rows[live]
        self.flag_log[r, t[live]] = flags[live]
        self.act_log[r, t[live]] = action[live]
        self.rew_log[r, t[live]] = reward[live]
        self.path[r, t[live] + 1] = new[live]
        self.pos[live] = new[live]
        self.t[live] += 1
        self.done |= ended
        return reward, ended


class Replay:
    """Lưu nguyên lượt đi (đường đi, cờ, hành động, reward) để lấy đoạn d bước cho cả DQN và PCL."""

    def __init__(self, capacity):
        z = lambda *shape, dtype=torch.float32: torch.zeros(*shape, device=DEV, dtype=dtype)
        self.capacity, self.size, self.head = capacity, 0, 0
        self.img, self.code, self.length = z(capacity, dtype=torch.long), z(capacity, dtype=torch.long), z(capacity, dtype=torch.long)
        self.path = z(capacity, T_MAX + 1, 2)
        self.flags = z(capacity, T_MAX + 1, NA, dtype=torch.bool)
        self.act = z(capacity, T_MAX, dtype=torch.long)
        self.rew = z(capacity, T_MAX)

    def push(self, envs, idx):
        slot = (self.head + torch.arange(len(idx), device=DEV)) % self.capacity
        self.img[slot], self.code[slot], self.length[slot] = envs.img[idx], envs.code[idx], envs.t[idx]
        self.path[slot], self.flags[slot] = envs.path[idx], envs.flag_log[idx]
        self.act[slot], self.rew[slot] = envs.act_log[idx], envs.rew_log[idx]
        self.head = int((self.head + len(idx)) % self.capacity)
        self.size = min(self.capacity, self.size + len(idx))

    def sample(self, batch, d, gen):
        e = torch.randint(0, self.size, (batch,), device=DEV, generator=gen)
        length = self.length[e]
        t0 = (torch.rand(batch, device=DEV, generator=gen) * length).long().clamp(max=length - 1)
        step = t0[:, None] + torch.arange(d + 1, device=DEV)[None]                   # [B, d+1]
        rows = torch.arange(batch, device=DEV)[:, None]
        s = step.clamp(max=T_MAX)
        a = step[:, :d].clamp(max=T_MAX - 1)
        return {'img': self.img[e], 'code': self.code[e], 'pos': self.path[e][rows, s], 'flags': self.flags[e][rows, s], 't': s,
                'act': self.act[e][rows, a], 'rew': self.rew[e][rows, a],
                'valid': step[:, :d] < length[:, None],                              # bước chuyển j có thật
                'nonterminal': step[:, :d] + 1 < length[:, None]}                    # trạng thái sau bước j chưa kết thúc


# ---------------------------------------------------------------- hàm loss
def dqn_loss(q, q_target, act, rew, valid, nonterminal):
    """Double DQN một bước trên mọi bước chuyển của đoạn. q, q_target: [B, d+1, NA]."""
    d = act.shape[1]
    chosen = q[:, :d].gather(2, act[..., None]).squeeze(2)
    best = q[:, 1:].argmax(2, keepdim=True)
    target = rew + GAMMA * q_target[:, 1:].gather(2, best).squeeze(2) * nonterminal
    loss = F.smooth_l1_loss(chosen, target.detach(), reduction='none')
    return (loss * valid).sum() / valid.sum().clamp_min(1)


def pcl_loss(q, act, rew, valid, nonterminal, tau):
    """Nhất quán đường đi: -V(s_0) + γ^d V(s_d) + Σ_j γ^j [r_j − τ·log π(a_j|s_j)] = 0, với τ·log π = Q − V."""
    d = act.shape[1]
    v = tau * torch.logsumexp(q / tau, 2)                                            # [B, d+1]
    log_pi_tau = q[:, :d].gather(2, act[..., None]).squeeze(2) - v[:, :d]
    discount = GAMMA ** torch.arange(d, device=q.device, dtype=q.dtype)[None]
    path_sum = ((rew - log_pi_tau) * discount * valid).sum(1)
    length = valid.sum(1)                                                            # số bước thật của đoạn (>= 1)
    last = (length - 1).clamp_min(0)[:, None]
    bootstrap = v.gather(1, length[:, None]).squeeze(1) * nonterminal.gather(1, last).squeeze(1)
    consistency = -v[:, 0] + GAMMA ** length * bootstrap + path_sum
    return 0.5 * (consistency ** 2).mean()


# ---------------------------------------------------------------- suy luận và chỉ số
@torch.no_grad()
def rollout(model, data, ids, greedy=True, policy=None):
    """Đi tham lam từ 5 điểm xuất phát cho từng ảnh. Trả về tâm medoid, tâm của lượt xuất phát giữa ảnh, và thống kê."""
    model.eval()
    finals, lengths, timeouts = [], [], []
    ids_t = torch.as_tensor(ids, device=DEV)
    for part in ids_t.split(192):
        n = len(part)
        envs = Envs(n, data.box.shape[1])
        f, length, timeout = [], [], []
        for start in STARTS:
            envs.reset(envs.rows, part, torch.zeros(n, dtype=torch.long, device=DEV),
                       torch.tensor(start, device=DEV).expand(n, 2), model, data)
            while not envs.done.all():
                flags = envs.flags()
                q = model.q(envs.fmap, envs.rows, envs.pos, flags, envs.t)
                action = q.argmax(1) if policy is None else policy(q, flags)
                envs.step(action, flags)
            f.append(envs.pos.clone())
            length.append(envs.t.clone())
            timeout.append(envs.t >= T_MAX)
        finals.append(torch.stack(f, 1))
        lengths.append(torch.stack(length, 1))
        timeouts.append(torch.stack(timeout, 1))
    finals, lengths, timeouts = torch.cat(finals), torch.cat(lengths), torch.cat(timeouts)
    spread = torch.cdist(finals, finals).sum(2)                                      # [n, S]
    medoid = finals[torch.arange(len(finals), device=DEV), spread.argmin(1)]
    stats = {'mean_steps': float(lengths.float().mean()), 'timeout_rate': float(timeouts.float().mean()),
             'ended_within_2_steps': float((lengths <= 2).float().mean()),
             'starts_agree_8px': float((torch.cdist(finals, finals).amax((1, 2)) <= HIT_PX).float().mean())}
    return medoid, finals[:, 0], stats


def centre_metrics(centre, gt, valid):
    """Chất lượng TÂM: so với GT khớp nhất khi đặt box cỡ GT tại tâm dự đoán."""
    gt_centre, gt_size = (gt[..., :2] + gt[..., 2:]) / 2, gt[..., 2:] - gt[..., :2]
    placed = box_from(centre[:, None, :].expand_as(gt_centre), gt_size).clamp(0, W)
    v = iou(placed, gt).masked_fill(~valid, -1)
    rows, best = torch.arange(len(gt), device=gt.device), v.argmax(1)
    g = gt[rows, best]
    d = (centre - gt_centre[rows, best]).abs()
    return {'iou_gt_size': v.amax(1), 'centre_err': d.norm(dim=-1), 'centre_cheb': d.amax(-1),
            'centre_in_gt': ((centre >= g[:, :2]) & (centre <= g[:, 2:])).all(-1), 'gt': g}


def summary(r):
    f = lambda x: float(x.float().mean())
    return {'n': len(r['iou_gt_size']), 'hits_gt_size': int((r['iou_gt_size'] >= 0.5).sum()), 'success_if_gt_size': f(r['iou_gt_size'] >= 0.5),
            'centre_within_8px': f(r['centre_cheb'] <= HIT_PX), 'centre_in_gt': f(r['centre_in_gt']),
            'centre_err_median_px': float(r['centre_err'].median()), 'centre_err_mean_px': f(r['centre_err'])}


def evaluate(model, data, ids):
    medoid, single, stats = rollout(model, data, ids)
    t = torch.as_tensor(ids, device=DEV)
    r = centre_metrics(medoid, data.box[t], data.valid[t])
    r_single = centre_metrics(single, data.box[t], data.valid[t])
    return medoid, r, {**summary(r), **stats, 'single_start_success_if_gt_size': float((r_single['iou_gt_size'] >= 0.5).float().mean())}


# ---------------------------------------------------------------- huấn luyện
def train_fold(data, fold, args):
    seed_all(args.seed + fold)
    out_dir = RUN / args.tag / f'fold{fold}'
    out_dir.mkdir(parents=True, exist_ok=True)
    tr, va, te = fold_indices(data.m, fold)
    gen = torch.Generator(device=DEV).manual_seed(args.seed + fold)
    rand = lambda *shape: torch.rand(*shape, device=DEV, generator=gen)
    counts = np.bincount(data.video[tr], minlength=data.video.max() + 1)
    weight = torch.tensor(counts[data.video[tr]] ** -0.5, device=DEV, dtype=torch.float32)
    tr_t = torch.as_tensor(tr, device=DEV)

    model = Agent().to(DEV)
    target = copy.deepcopy(model).eval() if args.algo == 'dqn' else None
    backbone = model.backbone_parameters()
    backbone_ids = {id(p) for p in backbone}
    new = [p for p in model.parameters() if id(p) not in backbone_ids]
    opt = torch.optim.AdamW([{'params': backbone, 'lr': 1e-4}, {'params': new, 'lr': 5e-4}], weight_decay=1e-4)
    scaler = torch.amp.GradScaler('cuda')
    envs, replay = Envs(args.envs, data.box.shape[1]), Replay(args.capacity)

    def reset(idx):
        n = len(idx)
        img_ids = tr_t[torch.multinomial(weight, n, replacement=True, generator=gen)]
        codes = torch.randint(0, 8, (n,), device=DEV, generator=gen)
        starts = torch.randint(0, int(W // 4) + 1, (n, 2), device=DEV, generator=gen).float() * 4
        envs.reset(idx, img_ids, codes, starts, model, data)

    reset(envs.rows)
    curve, best, best_key, start_time = [], None, None, time.time()
    log = {'loss': [], 'return': [], 'length': [], 'entropy': [], 'bonus': []}
    episode_return = torch.zeros(args.envs, device=DEV)
    for it in range(1, args.iters + 1):
        # --- hành động: một bước ở mọi môi trường
        with torch.no_grad():
            flags = envs.flags()
            q = model.q(envs.fmap, envs.rows, envs.pos, flags, envs.t)
            if args.algo == 'dqn':
                eps = max(0.05, 1.0 - 0.95 * it / (0.5 * args.iters))
                action = torch.where(rand(args.envs) < eps, torch.randint(0, NA, (args.envs,), device=DEV, generator=gen), q.argmax(1))
                p = torch.full_like(q, eps / NA).scatter_add(1, q.argmax(1, keepdim=True), torch.full_like(q[:, :1], 1 - eps))
            else:
                p = torch.softmax(q / args.tau, 1)
                action = torch.multinomial(p, 1, generator=gen).squeeze(1)
            log['entropy'].append(float(-(p * p.clamp_min(1e-9).log()).sum(1).mean()))
            reward, ended = envs.step(action, flags)
            episode_return += reward
        if ended.any():
            idx = envs.rows[ended]
            replay.push(envs, idx)
            log['return'] += episode_return[idx].tolist()
            log['length'] += envs.t[idx].tolist()
            log['bonus'] += envs.near(envs.pos)[idx].float().tolist()
            episode_return[idx] = 0
            reset(idx)

        # --- học: một lần cập nhật trên các đoạn d bước lấy từ replay
        if replay.size >= args.warmup:
            b = replay.sample(args.batch, args.d, gen)
            img, _ = dihedral(data.img[b['img']].float() / 255, None, b['code'])
            img = colour_augment(img, gen)
            index = torch.arange(args.batch, device=DEV).repeat_interleave(args.d + 1)
            flat = lambda x: x.reshape(args.batch * (args.d + 1), *x.shape[2:])
            model.train()
            with torch.autocast('cuda', dtype=torch.float16):
                fmap = model.encode(img)
            q_all = model.q(fmap, index, flat(b['pos']), flat(b['flags']), flat(b['t'])).view(args.batch, args.d + 1, NA)
            if args.algo == 'dqn':
                with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
                    fmap_t = target.encode(img)
                with torch.no_grad():
                    q_t = target.q(fmap_t, index, flat(b['pos']), flat(b['flags']), flat(b['t'])).view(args.batch, args.d + 1, NA)
                loss = dqn_loss(q_all, q_t, b['act'], b['rew'], b['valid'], b['nonterminal'])
            else:
                loss = pcl_loss(q_all, b['act'], b['rew'], b['valid'], b['nonterminal'], args.tau)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            scaler.step(opt)
            scaler.update()
            log['loss'].append(float(loss))
            if target is not None and it % args.target_every == 0:
                target.load_state_dict(model.state_dict())

        if it % args.eval_every == 0 or it == args.iters:
            _, _, val = evaluate(model, data, va)
            mean = lambda xs: float(np.mean(xs)) if xs else float('nan')
            row = {'iter': it, 'loss': mean(log['loss']), 'train_return': mean(log['return']), 'train_length': mean(log['length']),
                   'train_end_within_8px': mean(log['bonus']), 'policy_entropy': mean(log['entropy']), 'episodes': len(log['return']),
                   'val': val, 'elapsed_s': round(time.time() - start_time)}
            curve.append(row)
            print(f"{args.algo} fold {fold} it {it:5d} loss {row['loss']:.4f} ret {row['train_return']:.2f} len {row['train_length']:.1f} "
                  f"H {row['policy_entropy']:.2f} | val GTsize {val['hits_gt_size']}/{val['n']} tam<=8px {val['centre_within_8px']:.3f} "
                  f"buoc {val['mean_steps']:.1f} | {row['elapsed_s']}s", flush=True)
            log = {k: [] for k in log}
            key = (val['hits_gt_size'], val['centre_within_8px'])
            if best_key is None or key > best_key:
                best_key, best = key, {'iter': it, 'state': copy.deepcopy(model.state_dict()), 'val': val}

    # Khóa lựa chọn theo validation TRƯỚC khi chấm test.
    model.load_state_dict(best['state'])
    torch.save(best['state'], out_dir / 'best.pt')
    centre, r, test = evaluate(model, data, te)
    probe = np.random.RandomState(0).permutation(tr)[:500]
    items = data.m['items']
    records = [{'name': items[i]['name'], 'video': items[i]['video'], 'cls': items[i]['cls'], 'fold': fold,
                'centre': [round(float(v), 1) for v in centre[k]], 'gt': [float(v) for v in r['gt'][k]],
                'iou_pred_centre_gt_size': round(float(r['iou_gt_size'][k]), 4), 'centre_err': round(float(r['centre_err'][k]), 2),
                'centre_cheb': round(float(r['centre_cheb'][k]), 2), 'centre_in_gt': bool(r['centre_in_gt'][k])}
               for k, i in enumerate(te)]
    result = {'fold': fold, 'algo': args.algo, 'seed': args.seed + fold,
              'config': {'iters': args.iters, 'envs': args.envs, 'batch': args.batch, 'd': args.d, 'tau': args.tau, 'gamma': GAMMA,
                         'steps_px': STEPS, 't_max': T_MAX, 'fovs_px': FOVS, 'target_every': args.target_every,
                         'warmup_episodes': args.warmup, 'reward': 'clip((d_before-d_after)/32,-1,1) + 1 if episode ends within 8 px'},
              'selected_iter': best['iter'], 'selection': 'validation hits with GT size (IoU>=0.5), then centre<=8px; earliest tie',
              'val': best['val'], 'train_probe': evaluate(model, data, probe)[2], 'test': test,
              'curve': curve, 'seconds': round(time.time() - start_time), 'records': records}
    (out_dir / 'result.json').write_text(json.dumps(result, ensure_ascii=False), encoding='utf-8')
    print(f"{args.algo} fold {fold} DONE: chon it {best['iter']} | test GTsize {test['hits_gt_size']}/{test['n']} "
          f"tam<=8px {test['centre_within_8px']:.3f} sai so {test['centre_err_median_px']:.1f}px", flush=True)


def train(args):
    warnings.filterwarnings('ignore', message='Detected call of `lr_scheduler')
    args.tag = args.tag or args.algo
    folds = [k for k in (range(K) if args.fold < 0 else [args.fold])
             if args.force or not (RUN / args.tag / f'fold{k}' / 'result.json').exists()]
    if not folds:
        print('Mọi fold được yêu cầu đã có result.json; thêm --force để chạy lại.')
        return
    data = Data(normals=False)
    for fold in folds:
        train_fold(data, fold, args)


# ---------------------------------------------------------------- tổng hợp
def group_table(records):
    def stats(xs):
        if not xs:
            return {'n': 0}
        return {'n': len(xs), 'success_if_gt_size': float(np.mean([x['iou_pred_centre_gt_size'] >= 0.5 for x in xs])),
                'centre_within_8px': float(np.mean([x['centre_cheb'] <= HIT_PX for x in xs])),
                'centre_in_gt': float(np.mean([x['centre_in_gt'] for x in xs])),
                'centre_err_median_px': float(np.median([x['centre_err'] for x in xs]))}
    out = {'all': stats(records),
           'focal classes': stats([x for x in records if x['cls'] not in LARGE_CLASSES]),
           'large/diffuse classes': stats([x for x in records if x['cls'] in LARGE_CLASSES])}
    for fold in range(K):
        out[f'fold {fold}'] = stats([x for x in records if x['fold'] == fold])
    return out


def load_records(run_dir):
    paths = [run_dir / f'fold{k}' / 'result.json' for k in range(K)]
    if not all(p.exists() for p in paths):
        return None, None
    folds = [json.loads(p.read_text(encoding='utf-8')) for p in paths]
    return folds, [x for f in folds for x in f['records']]


def finalize(args):
    tables, runs = {}, {}
    _, baseline = load_records(BASELINE_RUN / 'main')
    if baseline:
        tables['supervised heatmap (main)'] = group_table(baseline)
    for tag in args.tags.split(','):
        folds, records = load_records(RUN / tag)
        if records is None:
            print('chưa đủ 5 fold cho', tag)
            continue
        tables[tag] = group_table(records)
        runs[tag] = [{'fold': f['fold'], 'selected_iter': f['selected_iter'], 'val': f['val'], 'train_probe': f['train_probe'],
                      'test': f['test'], 'seconds': f['seconds']} for f in folds]
    result ={'metric_note': 'centre-only metrics; success_if_gt_size = IoU>=0.5 when a GT-sized box is placed at the predicted centre',
              'tables': tables, 'fold_runs': runs}
    (RUN / 'comparison.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    for group in ('all', 'focal classes', 'large/diffuse classes', *[f'fold {k}' for k in range(K)]):
        print('---', group)
        for name, t in tables.items():
            r = t[group]
            print(f"{name:<28} n={r['n']:>4}  IoU>=0.5 voi co GT {r['success_if_gt_size']:.1%}  tam<=8px {r['centre_within_8px']:.1%}  "
                  f"tam trong GT {r['centre_in_gt']:.1%}  sai so tam {r['centre_err_median_px']:.1f}px")
    for tag, folds in runs.items():
        print('---', tag, '(train / val / test theo IoU>=0.5 voi co GT; so buoc; ti le het gio; dung trong 2 buoc)')
        for f in folds:
            print(f"fold {f['fold']}: chon it {f['selected_iter']} | {f['train_probe']['success_if_gt_size']:.1%} / {f['val']['success_if_gt_size']:.1%} / "
                  f"{f['test']['success_if_gt_size']:.1%} | {f['test']['mean_steps']:.1f} buoc | het gio {f['test']['timeout_rate']:.1%} | "
                  f"<=2 buoc {f['test']['ended_within_2_steps']:.1%} | 5 diem xuat phat trung nhau {f['test']['starts_agree_8px']:.1%} | {f['seconds']}s")


# ---------------------------------------------------------------- kiểm thử
class _FakeData:
    """Dữ liệu giả cho kiểm thử môi trường: ảnh ngẫu nhiên, mỗi ảnh một box."""

    def __init__(self, boxes):
        self.box = torch.tensor(boxes, device=DEV, dtype=torch.float32)[:, None, :]
        self.valid = torch.ones(len(boxes), 1, dtype=torch.bool, device=DEV)
        self.img = torch.randint(0, 255, (len(boxes), 3, W, W), dtype=torch.uint8, device=DEV)


def tests(args):
    seed_all(0)
    gen = torch.Generator(device=DEV).manual_seed(0)
    model = Agent().to(DEV)
    fake = _FakeData([[40, 60, 120, 90], [200, 10, 330, 300], [0, 0, 50, 336], [150, 150, 190, 200]])
    n = 4
    ids, zero = torch.arange(n, device=DEV), torch.zeros(n, dtype=torch.long, device=DEV)

    # 1) Phép đối xứng: tâm GT trong môi trường khớp với box đã biến đổi; áp hai lần lật thì về như cũ.
    img, box = dihedral(fake.img.float() / 255, fake.box.clone(), torch.tensor([1, 2, 4, 7], device=DEV))
    assert torch.equal(box[0, 0], torch.tensor([216., 60., 296., 90.], device=DEV))
    assert torch.equal(box[1, 0], torch.tensor([200., 36., 330., 326.], device=DEV))
    assert torch.equal(box[2, 0], torch.tensor([0., 0., 336., 50.], device=DEV))
    assert torch.equal(dihedral(None, dihedral(None, fake.box.clone(), zero + 3)[1], zero + 3)[1], fake.box)

    # 2) Môi trường: đụng biên và quay lại vị trí cũ đều bị gắn cờ kết thúc.
    envs = Envs(n, 1)
    envs.reset(envs.rows, ids, zero, torch.tensor([[0., 0.]] * n, device=DEV), model, fake)
    flags = envs.flags()
    assert flags[0].tolist() == [True, False, True, False] * 3                       # trái / lên từ góc (0,0) là đứng yên
    right32 = torch.full((n,), 1, device=DEV)
    _, ended = envs.step(right32, flags)
    assert not ended.any() and torch.equal(envs.pos[0], torch.tensor([32., 0.], device=DEV))
    assert envs.flags()[0, 0], 'bước lùi 32 px về vị trí đã qua phải bị gắn cờ'
    _, ended = envs.step(torch.zeros(n, dtype=torch.long, device=DEV), envs.flags())
    assert ended.all() and envs.done.all() and (envs.t == 2).all()

    # 3) Chính sách "biết đáp án" (luôn chọn bước giảm khoảng cách nhiều nhất) phải tới được tâm trong dung sai:
    #    chứng tỏ tập hành động + luật kết thúc đủ để giải bài toán. Tổng reward khớp quãng đường rút ngắn.
    envs.reset(envs.rows, ids, zero, torch.tensor([[168., 168.]] * n, device=DEV), model, fake)
    start_distance, total = envs.distance(envs.pos), torch.zeros(n, device=DEV)
    while not envs.done.all():
        flags = envs.flags()
        gain = envs.distance(envs.pos)[:, None] - (envs.candidates() - envs.centre[:, :1]).norm(dim=-1)
        live = ~envs.done
        # Còn bước rút ngắn khoảng cách thì đi; hết thì bước lệch ra một nhịp rồi quay lại (bước quay lại là bước kết thúc).
        improving = gain.amax(1) > 1e-6
        reward, _ = envs.step(torch.where(improving, gain.argmax(1), gain.masked_fill(flags, -1e9).argmax(1)), flags)
        total += reward * live
    assert envs.near(envs.pos).all(), envs.pos
    expected = (start_distance - envs.distance(envs.pos)) / R_SCALE + BONUS
    assert torch.allclose(total, expected, atol=1e-4), (total, expected)
    assert (envs.t < T_MAX).all()

    # 4) Replay + loss: PCL với đoạn 1 bước chính là sai số Bellman mềm; trạng thái kết thúc không được bootstrap.
    replay = Replay(16)
    replay.push(envs, envs.rows)
    b = replay.sample(8, 3, gen)
    assert b['pos'].shape == (8, 4, 2) and b['valid'][:, 0].all()
    assert (b['valid'] | ~b['nonterminal']).all(), 'trạng thái chưa kết thúc phải đến từ một bước chuyển có thật'
    assert (b['valid'][:, :-1] | ~b['valid'][:, 1:]).all(), 'các bước có thật phải liền nhau từ đầu đoạn'
    q = torch.randn(5, 2, NA, device=DEV, dtype=torch.float64)
    act, rew = torch.randint(0, NA, (5, 1), device=DEV), torch.randn(5, 1, device=DEV, dtype=torch.float64)
    yes, tau = torch.ones(5, 1, dtype=torch.bool, device=DEV), 0.1
    v = tau * torch.logsumexp(q / tau, 2)
    soft_bellman = rew[:, 0] + GAMMA * v[:, 1] - q[:, 0].gather(1, act).squeeze(1)
    assert torch.allclose(pcl_loss(q, act, rew, yes, yes, tau), 0.5 * (soft_bellman ** 2).mean())
    terminal = rew[:, 0] - q[:, 0].gather(1, act).squeeze(1)
    assert torch.allclose(pcl_loss(q, act, rew, yes, ~yes, tau), 0.5 * (terminal ** 2).mean())
    exact = q.clone()
    exact[:, 0] = exact[:, 0].scatter(1, act, rew)                                   # Q(s,a) = r ở bước kết thúc -> loss DQN = 0
    assert float(dqn_loss(exact, q, act, rew, yes, ~yes)) < 1e-12
    assert float(dqn_loss(q, q, act, rew, yes, yes)) > 0

    # 5) Suy luận không đọc GT: đổi box trong dữ liệu không được làm đổi tâm dự đoán.
    centre_a, _, stats = rollout(model, fake, ids.cpu().numpy())
    other = _FakeData([[1, 1, 9, 9]] * n)
    other.img = fake.img
    centre_b, _, _ = rollout(model, other, ids.cpu().numpy())
    assert torch.equal(centre_a, centre_b) and 0 < stats['mean_steps'] <= T_MAX

    # 6) Chỉ số tâm: đặt tâm đúng GT -> đạt hết; lệch 9 px -> ngoài dung sai.
    gt_centre = (fake.box[:, 0, :2] + fake.box[:, 0, 2:]) / 2
    r = centre_metrics(gt_centre, fake.box, fake.valid)
    assert summary(r)['hits_gt_size'] == n and summary(r)['centre_within_8px'] == 1.0
    assert summary(centre_metrics(gt_centre + torch.tensor([9., 0.], device=DEV), fake.box, fake.valid))['centre_within_8px'] == 0
    print('RL AGENT TESTS PASSED')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=['tests', 'train', 'finalize'])
    p.add_argument('--algo', choices=['dqn', 'pcl'], default='dqn')
    p.add_argument('--fold', type=int, default=-1, help='-1 = cả 5 fold')
    p.add_argument('--iters', type=int, default=3000, help='số bước môi trường = số lần cập nhật')
    p.add_argument('--eval-every', type=int, default=250)
    p.add_argument('--envs', type=int, default=64)
    p.add_argument('--batch', type=int, default=32)
    p.add_argument('--d', type=int, default=5, help='độ dài đoạn đường đi lấy từ replay')
    p.add_argument('--tau', type=float, default=0.1, help='nhiệt độ entropy của PCL')
    p.add_argument('--target-every', type=int, default=200)
    p.add_argument('--warmup', type=int, default=200, help='số lượt đi trong replay trước khi bắt đầu học')
    p.add_argument('--capacity', type=int, default=6000)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--tag', default='')
    p.add_argument('--tags', default='dqn,pcl', help='các lượt đưa vào bảng so sánh ở bước finalize')
    p.add_argument('--force', action='store_true')
    args = p.parse_args()
    {'tests': tests, 'train': train, 'finalize': finalize}[args.stage](args)
