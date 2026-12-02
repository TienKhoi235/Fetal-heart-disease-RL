"""Agent RL tìm TÂM tổn thương trên split kvasir_center_split_v1: so sánh DQN (ε-greedy) với PCL.

Phiên bản 2 (dò thô-đến-mịn, giống dò điểm mốc giải phẫu của Ghesu / Alansary):
  - Agent là một ĐIỂM trên ảnh, có 4 hành động: trái, phải, lên, xuống. KHÔNG có hành động STOP.
  - Ba mức bước 32 -> 12 -> 4 px. Ở mỗi mức, khi agent bước vào vị trí đã qua trong mức đó (dao động / đụng biên)
    hoặc hết số bước cho phép (20, 10, 10) thì chuyển sang mức mịn hơn; ở mức cuối thì kết thúc.
    Tâm dự đoán = vị trí cuối. Việc phát hiện dao động nằm ở môi trường, agent không cần học cách dừng.
  - Reward mỗi bước = (khoảng cách tới tâm GT trước − sau) / cỡ bước hiện tại, trong [-1, 1].
  - Quan sát: ba cửa sổ đặc trưng lấy QUANH vị trí agent (vùng nhìn 56, 168, 672 px) và mức hiện tại.
    GT không nằm trong quan sát. Bài toán được coi là liên tục: mọi bước đều bootstrap (kết thúc = cắt lượt).
Mạng: ResNet18 ImageNet + FPN ra bản đồ stride 4, học CHỈ từ loss RL (không có đầu ra giám sát nào).

Hai thuật toán dùng chung mạng, dữ liệu, replay và số lần cập nhật; chỉ khác chính sách hành động và hàm loss:
  dqn : Double + Dueling DQN, khai phá ε-greedy (1,0 -> 0,05), mạng đích.
  pcl : Path Consistency Learning hợp nhất (Nachum et al. 2017): V = τ·logsumexp(Q/τ), π = softmax(Q/τ),
        ép nhất quán trên đoạn đường đi d bước; khai phá bằng chính entropy của π, không cần ε và mạng đích.

Suy luận: 5 điểm xuất phát cố định, đi tham lam theo Q, lấy điểm cuối "trung tâm nhất" (medoid) của 5 lượt.
Chọn checkpoint theo validation rồi mới chấm test.

Thiết kế 1 (12 hành động tự chọn cỡ bước, kết thúc khi tự quay lại vị trí cũ) được lưu ở
experiments/center_rl_agent/v1_free12/: trên fold 0, 61-100% lượt đi hết giờ mà không kết thúc.

Chạy:  python center_rl_agent.py tests
       python center_rl_agent.py train --algo dqn --fold -1
       python center_rl_agent.py train --algo pcl --fold -1
       python center_rl_agent.py finalize
"""
import argparse
import copy
import json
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
from kvasir_center_split import K, W, fold_indices
from package_paths import EXPERIMENTS

RUN = EXPERIMENTS / 'center_rl_agent'
STEPS = (32., 12., 4.)                   # cỡ bước của từng mức (pixel)
LEVEL_CAP = (20, 10, 10)                 # số bước tối đa ở từng mức
LEVELS = len(STEPS)
T_MAX = sum(LEVEL_CAP)
NA = 4
GAMMA = 0.9
FOVS = (56., 168., 672.)
BINS = 7
FEAT_STRIDE = 4
CHANNELS = 64
STARTS = ((168., 168.), (84., 84.), (252., 84.), (84., 252.), (252., 252.))
LARGE_CLASSES = ('Blood - fresh', 'Polyp', 'Foreign Body')
FAR = -1e4                               # giá trị lấp chỗ trống trong đường đi
DIRS = torch.tensor([[-1., 0.], [1., 0.], [0., -1.], [0., 1.]], device=DEV)
STEP_T = torch.tensor(STEPS, device=DEV)
CAP_T = torch.tensor(LEVEL_CAP, device=DEV)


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
        self.lateral = nn.ModuleList([nn.Conv2d(c, CHANNELS, 1) for c in (64, 128, 256, 512)])
        self.smooth = nn.Sequential(nn.Conv2d(CHANNELS, CHANNELS, 3, padding=1), nn.BatchNorm2d(CHANNELS), nn.ReLU(inplace=True))
        self.conv = nn.Sequential(nn.Conv2d(len(FOVS) * CHANNELS, 128, 3, padding=1), nn.ReLU(inplace=True),
                                  nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(inplace=True))
        self.trunk = nn.Sequential(nn.Linear(128 * BINS * BINS + LEVELS, 256), nn.ReLU(inplace=True))
        self.value = nn.Linear(256, 1)
        self.advantage = nn.Linear(256, NA)
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def backbone_parameters(self):
        return list(self.stem.parameters()) + list(self.layers.parameters())

    def encode(self, img):
        """Ảnh [B,3,336,336] trong [0,1] -> bản đồ đặc trưng [B,64,84,84]. Chỉ phụ thuộc ảnh, tính một lần mỗi ảnh."""
        x = self.stem((img - self.mean) / self.std)
        feats = []
        for layer in self.layers:
            x = layer(x)
            feats.append(x)
        p = self.lateral[3](feats[3])
        for i in (2, 1, 0):
            p = self.lateral[i](feats[i]) + F.interpolate(p, size=feats[i].shape[-2:], mode='nearest')
        return self.smooth(p)

    def q(self, fmap, index, pos, level):
        """Q cho N trạng thái: fmap [B,...], index [N] (trạng thái thuộc ảnh nào), pos [N,2] pixel, level [N]."""
        pos = pos.clamp(0, W)
        crops = []
        for fov in FOVS:
            rois = torch.cat([index[:, None].float(), pos - fov / 2, pos + fov / 2], 1)
            crops.append(roi_align(fmap.float(), rois, BINS, spatial_scale=1 / FEAT_STRIDE, sampling_ratio=2, aligned=True))
        h = self.conv(torch.cat(crops, 1)).flatten(1)
        h = self.trunk(torch.cat([h, F.one_hot(level.clamp(0, LEVELS - 1), LEVELS).float()], 1))
        adv = self.advantage(h)
        return self.value(h) + adv - adv.mean(1, keepdim=True)


# ---------------------------------------------------------------- môi trường
class Envs:
    """n môi trường song song, mỗi môi trường là một ảnh (đã áp phép đối xứng `code`)."""

    def __init__(self, n, max_boxes):
        z = lambda *shape, dtype=torch.float32: torch.zeros(*shape, device=DEV, dtype=dtype)
        self.n = n
        self.rows = torch.arange(n, device=DEV)
        self.img, self.code = z(n, dtype=torch.long), z(n, dtype=torch.long)
        self.t, self.level, self.k = z(n, dtype=torch.long), z(n, dtype=torch.long), z(n, dtype=torch.long)
        self.pos = z(n, 2)
        self.visit = torch.full((n, max(LEVEL_CAP) + 1, 2), FAR, device=DEV)         # các vị trí đã qua ở mức hiện tại
        self.path = torch.full((n, T_MAX + 1, 2), FAR, device=DEV)                   # nhật ký trạng thái: vị trí ...
        self.level_log = z(n, T_MAX + 1, dtype=torch.long)                           # ... và mức
        self.act_log = z(n, T_MAX, dtype=torch.long)
        self.rew_log = z(n, T_MAX)
        self.centre = z(n, max_boxes, 2)
        self.valid = z(n, max_boxes, dtype=torch.bool)
        self.fmap = torch.zeros(n, CHANNELS, W // FEAT_STRIDE, W // FEAT_STRIDE, device=DEV, dtype=torch.float16)
        self.done = torch.ones(n, device=DEV, dtype=torch.bool)
        self.capped = z(n, dtype=torch.bool)                                         # mức cuối kết thúc do hết bước, không phải dao động

    @torch.no_grad()
    def reset(self, idx, img_ids, codes, starts, model, data):
        img, box = dihedral(data.img[img_ids].float() / 255, data.box[img_ids].clone(), codes)
        model.eval()
        with torch.autocast('cuda', dtype=torch.float16):
            self.fmap[idx] = model.encode(img).half()
        self.img[idx], self.code[idx] = img_ids, codes
        self.t[idx], self.level[idx], self.k[idx] = 0, 0, 0
        self.pos[idx] = starts
        self.visit[idx] = FAR
        self.visit[idx, 0] = starts
        self.path[idx] = FAR
        self.path[idx, 0] = starts
        self.level_log[idx] = 0
        self.centre[idx] = (box[..., :2] + box[..., 2:]) / 2
        self.valid[idx] = data.valid[img_ids]
        self.done[idx], self.capped[idx] = False, False

    def distance(self, p):
        d = (p[:, None, :] - self.centre).norm(dim=-1).masked_fill(~self.valid, float('inf'))
        return d.amin(1)

    def near(self, p):
        cheb = (p[:, None, :] - self.centre).abs().amax(-1).masked_fill(~self.valid, float('inf'))
        return cheb.amin(1) <= HIT_PX

    def moved(self, action):
        return (self.pos + DIRS[action] * STEP_T[self.level][:, None]).clamp(0, W)

    def step(self, action):
        """Đi một bước ở các môi trường chưa kết thúc. Trả về reward và mặt nạ vừa-kết-thúc."""
        live = ~self.done
        new = self.moved(action)
        reward = ((self.distance(self.pos) - self.distance(new)) / STEP_T[self.level]).clamp(-1, 1)
        revisit = (new[:, None, :] == self.visit).all(-1).any(-1)                    # gồm cả đứng yên vì đụng biên
        out_of_steps = self.k + 1 >= CAP_T[self.level]
        leave = live & (revisit | out_of_steps)                                      # rời mức hiện tại
        ended = leave & (self.level == LEVELS - 1)
        climb = leave & ~ended
        stay = live & ~leave

        r, t = self.rows[live], self.t[live]
        self.act_log[r, t] = action[live]
        self.rew_log[r, t] = reward[live]
        self.pos[live] = new[live]
        self.t[live] += 1
        self.level[climb] += 1
        self.k[climb] = 0
        self.visit[climb] = FAR
        self.visit[climb, 0] = self.pos[climb]
        self.k[stay] += 1
        self.visit[self.rows[stay], self.k[stay]] = self.pos[stay]
        self.path[r, t + 1] = self.pos[live]
        self.level_log[r, t + 1] = self.level[live]
        self.capped |= ended & ~revisit
        self.done |= ended
        return reward, ended


class Replay:
    """Lưu nguyên lượt đi (vị trí, mức, hành động, reward) để lấy đoạn d bước cho cả DQN và PCL."""

    def __init__(self, capacity):
        z = lambda *shape, dtype=torch.float32: torch.zeros(*shape, device=DEV, dtype=dtype)
        self.capacity, self.size, self.head = capacity, 0, 0
        self.img, self.code, self.length = z(capacity, dtype=torch.long), z(capacity, dtype=torch.long), z(capacity, dtype=torch.long)
        self.path = z(capacity, T_MAX + 1, 2)
        self.level = z(capacity, T_MAX + 1, dtype=torch.long)
        self.act = z(capacity, T_MAX, dtype=torch.long)
        self.rew = z(capacity, T_MAX)

    def push(self, envs, idx):
        slot = (self.head + torch.arange(len(idx), device=DEV)) % self.capacity
        self.img[slot], self.code[slot], self.length[slot] = envs.img[idx], envs.code[idx], envs.t[idx]
        self.path[slot], self.level[slot] = envs.path[idx], envs.level_log[idx]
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
        return {'img': self.img[e], 'code': self.code[e], 'pos': self.path[e][rows, s], 'level': self.level[e][rows, s],
                'act': self.act[e][rows, a], 'rew': self.rew[e][rows, a],
                'valid': step[:, :d] < length[:, None]}                              # bước chuyển j có thật


# ---------------------------------------------------------------- hàm loss
def dqn_loss(q, q_target, act, rew, valid):
    """Double DQN một bước trên mọi bước chuyển của đoạn. q, q_target: [B, d+1, NA]."""
    d = act.shape[1]
    chosen = q[:, :d].gather(2, act[..., None]).squeeze(2)
    best = q[:, 1:].argmax(2, keepdim=True)
    target = rew + GAMMA * q_target[:, 1:].gather(2, best).squeeze(2)
    loss = F.smooth_l1_loss(chosen, target.detach(), reduction='none')
    return (loss * valid).sum() / valid.sum().clamp_min(1)


def pcl_loss(q, act, rew, valid, tau):
    """Nhất quán đường đi: -V(s_0) + γ^d V(s_d) + Σ_j γ^j [r_j − τ·log π(a_j|s_j)] = 0, với τ·log π = Q − V."""
    d = act.shape[1]
    v = tau * torch.logsumexp(q / tau, 2)                                            # [B, d+1]
    log_pi_tau = q[:, :d].gather(2, act[..., None]).squeeze(2) - v[:, :d]
    discount = GAMMA ** torch.arange(d, device=q.device, dtype=q.dtype)[None]
    path_sum = ((rew - log_pi_tau) * discount * valid).sum(1)
    length = valid.sum(1)                                                            # số bước thật của đoạn (>= 1)
    consistency = -v[:, 0] + GAMMA ** length.to(q.dtype) * v.gather(1, length[:, None]).squeeze(1) + path_sum
    return 0.5 * (consistency ** 2).mean()


# ---------------------------------------------------------------- suy luận và chỉ số
@torch.no_grad()
def rollout(model, data, ids):
    """Đi tham lam từ 5 điểm xuất phát cho từng ảnh. Trả về tâm medoid, tâm của lượt xuất phát giữa ảnh, và thống kê."""
    model.eval()
    finals, lengths, capped = [], [], []
    for part in torch.as_tensor(ids, device=DEV).split(128):
        n = len(part)
        envs = Envs(n, data.box.shape[1])
        f, length, cap = [], [], []
        for start in STARTS:
            envs.reset(envs.rows, part, torch.zeros(n, dtype=torch.long, device=DEV),
                       torch.tensor(start, device=DEV).expand(n, 2), model, data)
            while not envs.done.all():
                envs.step(model.q(envs.fmap, envs.rows, envs.pos, envs.level).argmax(1))
            f.append(envs.pos.clone())
            length.append(envs.t.clone())
            cap.append(envs.capped.clone())
        finals.append(torch.stack(f, 1))
        lengths.append(torch.stack(length, 1))
        capped.append(torch.stack(cap, 1))
    finals, lengths, capped = torch.cat(finals), torch.cat(lengths), torch.cat(capped)
    pairwise = torch.cdist(finals, finals)                                           # [n, S, S]
    medoid = finals[torch.arange(len(finals), device=DEV), pairwise.sum(2).argmin(1)]
    stats = {'mean_steps': float(lengths.float().mean()), 'ended_by_step_cap': float(capped.float().mean()),
             'starts_agree_8px': float((pairwise.amax((1, 2)) <= HIT_PX).float().mean())}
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
    log = {'loss': [], 'return': [], 'length': [], 'entropy': [], 'end_near': []}
    episode_return = torch.zeros(args.envs, device=DEV)
    for it in range(1, args.iters + 1):
        # --- hành động: một bước ở mọi môi trường
        with torch.no_grad():
            q = model.q(envs.fmap, envs.rows, envs.pos, envs.level)
            if args.algo == 'dqn':
                eps = max(0.05, 1.0 - 0.95 * it / (0.5 * args.iters))
                action = torch.where(rand(args.envs) < eps, torch.randint(0, NA, (args.envs,), device=DEV, generator=gen), q.argmax(1))
                p = torch.full_like(q, eps / NA).scatter_add(1, q.argmax(1, keepdim=True), torch.full_like(q[:, :1], 1 - eps))
            else:
                p = torch.softmax(q / args.tau, 1)
                action = torch.multinomial(p, 1, generator=gen).squeeze(1)
            log['entropy'].append(float(-(p * p.clamp_min(1e-9).log()).sum(1).mean()))
            reward, ended = envs.step(action)
            episode_return += reward
        if ended.any():
            idx = envs.rows[ended]
            replay.push(envs, idx)
            log['return'] += episode_return[idx].tolist()
            log['length'] += envs.t[idx].tolist()
            log['end_near'] += envs.near(envs.pos)[idx].float().tolist()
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
            q_all = model.q(fmap, index, flat(b['pos']), flat(b['level'])).view(args.batch, args.d + 1, NA)
            if args.algo == 'dqn':
                with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
                    fmap_t = target.encode(img)
                with torch.no_grad():
                    q_t = target.q(fmap_t, index, flat(b['pos']), flat(b['level'])).view(args.batch, args.d + 1, NA)
                loss = dqn_loss(q_all, q_t, b['act'], b['rew'], b['valid'])
            else:
                loss = pcl_loss(q_all, b['act'], b['rew'], b['valid'], args.tau)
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
                   'train_end_within_8px': mean(log['end_near']), 'policy_entropy': mean(log['entropy']), 'episodes': len(log['return']),
                   'val': val, 'elapsed_s': round(time.time() - start_time)}
            curve.append(row)
            print(f"{args.algo} fold {fold} it {it:5d} loss {row['loss']:.4f} ret {row['train_return']:.2f} len {row['train_length']:.1f} "
                  f"H {row['policy_entropy']:.2f} train<=8px {row['train_end_within_8px']:.2f} | val GTsize {val['hits_gt_size']}/{val['n']} "
                  f"tam<=8px {val['centre_within_8px']:.3f} buoc {val['mean_steps']:.1f} | {row['elapsed_s']}s", flush=True)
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
    result = {'fold': fold, 'algo': args.algo, 'seed': args.seed + fold, 'design': 'v2 coarse-to-fine, 4 actions, 3 levels',
              'config': {'iters': args.iters, 'envs': args.envs, 'batch': args.batch, 'd': args.d, 'tau': args.tau, 'gamma': GAMMA,
                         'steps_px': STEPS, 'level_cap': LEVEL_CAP, 'fovs_px': FOVS, 'target_every': args.target_every,
                         'warmup_episodes': args.warmup, 'reward': 'clip((d_before-d_after)/step_px,-1,1); always bootstrap'},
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
    result = {'metric_note': 'centre-only metrics; success_if_gt_size = IoU>=0.5 when a GT-sized box is placed at the predicted centre',
              'tables': tables, 'fold_runs': runs}
    (RUN / 'comparison.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    for group in ('all', 'focal classes', 'large/diffuse classes', *[f'fold {k}' for k in range(K)]):
        print('---', group)
        for name, t in tables.items():
            r = t[group]
            print(f"{name:<28} n={r['n']:>4}  IoU>=0.5 voi co GT {r['success_if_gt_size']:.1%}  tam<=8px {r['centre_within_8px']:.1%}  "
                  f"tam trong GT {r['centre_in_gt']:.1%}  sai so tam {r['centre_err_median_px']:.1f}px")
    for tag, folds in runs.items():
        print('---', tag, '(train / val / test theo IoU>=0.5 voi co GT)')
        for f in folds:
            print(f"fold {f['fold']}: chon it {f['selected_iter']} | {f['train_probe']['success_if_gt_size']:.1%} / {f['val']['success_if_gt_size']:.1%} / "
                  f"{f['test']['success_if_gt_size']:.1%} | {f['test']['mean_steps']:.1f} buoc | het buoc o muc cuoi {f['test']['ended_by_step_cap']:.1%} | "
                  f"5 diem xuat phat trung nhau {f['test']['starts_agree_8px']:.1%} | 1 diem xuat phat {f['test']['single_start_success_if_gt_size']:.1%} | {f['seconds']}s")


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
    fake = _FakeData([[40, 60, 120, 90], [200, 10, 330, 300], [0, 0, 50, 336], [150, 150, 190, 200], [300, 300, 336, 336]])
    n = len(fake.box)
    ids, zero = torch.arange(n, device=DEV), torch.zeros(n, dtype=torch.long, device=DEV)
    act = lambda a: torch.full((n,), a, device=DEV)

    # 1) Phép đối xứng: box biến đổi đúng; áp hai lần cùng phép lật thì về như cũ.
    _, box = dihedral(fake.img.float() / 255, fake.box.clone(), torch.tensor([1, 2, 4, 7, 0], device=DEV))
    assert torch.equal(box[0, 0], torch.tensor([216., 60., 296., 90.], device=DEV))
    assert torch.equal(box[1, 0], torch.tensor([200., 36., 330., 326.], device=DEV))
    assert torch.equal(box[2, 0], torch.tensor([0., 0., 336., 50.], device=DEV))
    assert torch.equal(dihedral(None, dihedral(None, fake.box.clone(), zero + 3)[1], zero + 3)[1], fake.box)

    # 2) Môi trường: đụng biên hoặc quay lại vị trí cũ thì xuống mức mịn hơn; ở mức cuối thì kết thúc.
    envs = Envs(n, 1)
    envs.reset(envs.rows, ids, zero, torch.zeros(n, 2, device=DEV), model, fake)
    _, ended = envs.step(act(0))                                                     # sang trái từ x=0: đứng yên -> lên mức 1
    assert not ended.any() and (envs.level == 1).all() and (envs.pos == 0).all() and (envs.k == 0).all()
    envs.step(act(1))                                                                # phải 12 px
    assert torch.equal(envs.pos[0], torch.tensor([12., 0.], device=DEV)) and (envs.level == 1).all() and (envs.k == 1).all()
    envs.step(act(0))                                                                # lùi về 0 -> dao động -> mức 2
    assert (envs.level == 2).all() and (envs.pos == 0).all()
    envs.step(act(3))                                                                # xuống 4 px
    _, ended = envs.step(act(2))                                                     # lên lại -> dao động ở mức cuối -> kết thúc
    assert ended.all() and envs.done.all() and (envs.t == 5).all() and not envs.capped.any()
    assert envs.level_log[0, :6].tolist() == [0, 1, 1, 2, 2, 2]
    assert envs.path[0, :6].tolist() == [[0., 0.], [0., 0.], [12., 0.], [0., 0.], [0., 4.], [0., 0.]]

    # 2b) Không dao động thì bị giới hạn số bước mỗi mức: đi vòng mãi vẫn phải kết thúc đúng T_MAX bước.
    envs.reset(envs.rows, ids, zero, torch.full((n, 2), 168., device=DEV), model, fake)
    spiral = [1] * 5 + [3] * 5 + [0] * 5 + [2] * 4 + [1]                             # 20 bước ở mức 0, không lặp vị trí
    spiral += [1] * 3 + [3] * 3 + [0] * 2 + [2] * 2                                  # 10 bước ở mức 1
    spiral += [1] * 3 + [3] * 3 + [0] * 2 + [2] * 2                                  # 10 bước ở mức 2
    for a in spiral:
        _, ended = envs.step(act(a))
    assert ended.all() and (envs.t == T_MAX).all() and envs.capped.all(), (envs.t, envs.level, envs.capped)

    # 3) Chính sách "biết đáp án" (luôn chọn bước giảm khoảng cách nhiều nhất) phải tới tâm trong dung sai từ mọi
    #    điểm xuất phát: tập hành động + luật chuyển mức đủ để giải bài toán. Tổng reward khớp quãng đường rút ngắn.
    for start in STARTS:
        envs.reset(envs.rows, ids, zero, torch.tensor(start, device=DEV).expand(n, 2), model, fake)
        expected, total = torch.zeros(n, device=DEV), torch.zeros(n, device=DEV)
        while not envs.done.all():
            live, before, step_px = ~envs.done, envs.distance(envs.pos), STEP_T[envs.level]
            options = torch.stack([envs.distance(envs.moved(act(a))) for a in range(NA)], 1)
            reward, _ = envs.step(options.argmin(1))
            total += reward * live
            expected += (before - envs.distance(envs.pos)) / step_px * live
        assert envs.near(envs.pos).all(), (start, envs.pos, envs.centre[:, 0])
        assert torch.allclose(total, expected, atol=1e-4) and not envs.capped.any()

    # 4) Replay + loss.
    replay = Replay(16)
    replay.push(envs, envs.rows)
    b = replay.sample(8, 3, gen)
    assert b['pos'].shape == (8, 4, 2) and b['level'].shape == (8, 4) and b['valid'][:, 0].all()
    assert (b['valid'][:, :-1] | ~b['valid'][:, 1:]).all(), 'các bước có thật phải liền nhau từ đầu đoạn'
    assert (b['pos'][:, :2] >= 0).all(), 'trạng thái đầu và trạng thái kế tiếp của bước có thật phải là vị trí thật'
    #    PCL với đoạn 1 bước chính là sai số Bellman mềm.
    q = torch.randn(5, 4, NA, device=DEV, dtype=torch.float64)
    a3, r3 = torch.randint(0, NA, (5, 3), device=DEV), torch.randn(5, 3, device=DEV, dtype=torch.float64)
    tau = 0.1
    v = tau * torch.logsumexp(q / tau, 2)
    one = torch.ones(5, 1, dtype=torch.bool, device=DEV)
    soft_bellman = r3[:, 0] + GAMMA * v[:, 1] - q[:, 0].gather(1, a3[:, :1]).squeeze(1)
    assert torch.allclose(pcl_loss(q[:, :2], a3[:, :1], r3[:, :1], one, tau), 0.5 * (soft_bellman ** 2).mean())
    #    PCL 3 bước so với cách tính từng bước; đoạn bị cắt còn 2 bước thì bootstrap ở V(s_2).
    log_pi = torch.log_softmax(q / tau, 2)
    for length in (3, 2):
        c = -v[:, 0] + GAMMA ** length * v[:, length]
        for j in range(length):
            c = c + GAMMA ** j * (r3[:, j] - tau * log_pi[:, j].gather(1, a3[:, j:j + 1]).squeeze(1))
        valid = (torch.arange(3, device=DEV) < length)[None].expand(5, 3)
        assert torch.allclose(pcl_loss(q, a3, r3, valid, tau), 0.5 * (c ** 2).mean()), length
    #    DQN: nếu Q đã thỏa phương trình Bellman theo mạng đích thì loss = 0.
    exact = q.clone()
    best = q[:, 1:].argmax(2, keepdim=True)
    exact[:, :3] = exact[:, :3].scatter(2, a3[..., None], (r3 + GAMMA * q[:, 1:].gather(2, best).squeeze(2))[..., None])
    all3 = torch.ones(5, 3, dtype=torch.bool, device=DEV)
    y = r3 + GAMMA * q[:, 1:].gather(2, exact[:, 1:].argmax(2, keepdim=True)).squeeze(2)
    assert torch.allclose(dqn_loss(exact, q, a3, r3, all3), F.smooth_l1_loss(exact[:, :3].gather(2, a3[..., None]).squeeze(2), y))
    assert float(dqn_loss(q, q, a3, r3, all3)) > 0

    # 5) Suy luận không đọc GT: đổi box trong dữ liệu không được làm đổi tâm dự đoán.
    centre_a, _, stats = rollout(model, fake, ids.cpu().numpy())
    other = _FakeData([[1, 1, 9, 9]] * n)
    other.img = fake.img
    centre_b, _, _ = rollout(model, other, ids.cpu().numpy())
    assert torch.equal(centre_a, centre_b) and LEVELS <= stats['mean_steps'] <= T_MAX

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
    p.add_argument('--tau', type=float, default=0.05, help='nhiệt độ entropy của PCL')
    p.add_argument('--target-every', type=int, default=200)
    p.add_argument('--warmup', type=int, default=200, help='số lượt đi trong replay trước khi bắt đầu học')
    p.add_argument('--capacity', type=int, default=6000)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--tag', default='')
    p.add_argument('--tags', default='dqn,pcl', help='các lượt đưa vào bảng so sánh ở bước finalize')
    p.add_argument('--force', action='store_true')
    args = p.parse_args()
    {'tests': tests, 'train': train, 'finalize': finalize}[args.stage](args)
