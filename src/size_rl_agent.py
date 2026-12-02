"""Agent RL tìm KÍCH THƯỚC box khi đã có tâm: bước thứ hai của chuỗi "tìm tâm -> tìm box".

Cùng khung với center_rl_agent.py (dò thô-đến-mịn 3 mức, không có STOP, DQN so với PCL):
  - Tâm box được GIỮ CỐ ĐỊNH. Trạng thái là (rộng, cao) trên lưới logarit: cạnh = 12·exp(0,04·u) px, u nguyên trong [0, 84].
  - 4 hành động: hẹp lại, rộng ra, thấp xuống, cao lên. Ba mức bước 9 -> 3 -> 1 đơn vị (nhân cạnh ~1,43 / 1,13 / 1,04).
    Khi dao động (bước vào kích thước đã thử ở mức đó, hoặc đụng giới hạn) hay hết số bước (14, 8, 8) thì sang mức mịn hơn.
  - Reward mỗi bước = (log IoU sau − log IoU trước) / độ dài bước log của mức (0,36 / 0,12 / 0,04), trong [-1, 1].
    Dùng log để tín hiệu không phụ thuộc cỡ box: box còn nằm lọt trong GT mà nới ra thì được gần +1, box đã trùm quá GT
    mà nới tiếp thì bị gần -1 (phần nền lấy thừa làm IoU giảm: đây chính là thành phần phạt lấy thừa nền).
    Bản đầu dùng hiệu IoU thô: box nhỏ nằm trong GT lớn gần như không nhận được tín hiệu. Box được cắt về biên ảnh.
  - Quan sát: đặc trưng trong box hiện tại, trong vùng gấp đôi box, toàn ảnh; cùng kích thước hiện tại và mức.
Huấn luyện: tâm = tâm GT lệch ngẫu nhiên tối đa 30% cạnh mỗi trục (để chịu được sai số của agent tìm tâm).
Đánh giá chính: tâm lấy từ agent tìm tâm CÙNG thuật toán (center_rl_agent/<algo>/fold k/best.pt) -> box hoàn chỉnh.
Chọn checkpoint theo validation (cũng với tâm dự đoán) rồi mới chấm test.

Chạy:  python size_rl_agent.py tests
       python size_rl_agent.py train --algo dqn --fold -1
       python size_rl_agent.py train --algo pcl --fold -1
       python size_rl_agent.py finalize
"""
import argparse
import copy
import json
import time
import warnings

import numpy as np
import torch
from torch import nn
from torchvision.ops import roi_align

from center_heatmap_baseline import DEV, Data, box_from, colour_augment, iou, seed_all
from center_heatmap_baseline import RUN as BASELINE_RUN
from center_rl_agent import BINS, CHANNELS, FAR, FEAT_STRIDE, GAMMA, LARGE_CLASSES, NA, Agent, dihedral, dqn_loss, pcl_loss
from center_rl_agent import RUN as CENTRE_RUN
from center_rl_agent import rollout as centre_rollout
from kvasir_center_split import K, W, fold_indices
from package_paths import EXPERIMENTS

RUN = EXPERIMENTS / 'size_rl_agent'
BASE, UNIT, U_MAX = 12.0, 0.04, 84.0     # cạnh (px) = BASE * exp(UNIT * u), u trong [0, U_MAX] -> 12 .. 345 px
STEP_U = (9., 3., 1.)
LEVEL_CAP = (14, 8, 8)
KAPPA = tuple(UNIT * s for s in STEP_U)  # 0,36 / 0,12 / 0,04: mức đổi log(IoU) lớn nhất của một bước ở từng mức
IOU_FLOOR = 1e-3
LEVELS = len(STEP_U)
T_MAX = sum(LEVEL_CAP)
JITTER = 0.30
STARTS = ((35., 35.), (52., 52.), (69., 69.))                                         # box vuông ~49, 96, 190 px
DIRS = torch.tensor([[-1., 0.], [1., 0.], [0., -1.], [0., 1.]], device=DEV)
STEP_T = torch.tensor(STEP_U, device=DEV)
CAP_T = torch.tensor(LEVEL_CAP, device=DEV)
KAPPA_T = torch.tensor(KAPPA, device=DEV)


def size_px(units):
    return BASE * torch.exp(UNIT * units)


def make_box(centre, units):
    return box_from(centre, size_px(units)).clamp(0, W)


def best_iou(box, gt, valid):
    return iou(box[:, None, :], gt).masked_fill(~valid, 0).amax(1)


# ---------------------------------------------------------------- mạng
class SizeAgent(Agent):
    def __init__(self, pretrained=True):
        super().__init__(pretrained)
        self.trunk = nn.Sequential(nn.Linear(128 * BINS * BINS + LEVELS + 2, 256), nn.ReLU(inplace=True))

    def q(self, fmap, index, centre, units, level):
        """Q cho N trạng thái: centre [N,2] pixel (cố định trong lượt), units [N,2] trên lưới log, level [N]."""
        size = size_px(units)
        own = torch.cat([centre - size / 2, centre + size / 2], 1)
        context = torch.cat([centre - size, centre + size], 1)
        whole = torch.tensor([0., 0., W, W], device=centre.device).expand(len(centre), 4)
        crops = [roi_align(fmap.float(), torch.cat([index[:, None].float(), roi], 1), BINS, spatial_scale=1 / FEAT_STRIDE,
                           sampling_ratio=2, aligned=True) for roi in (own, context, whole)]
        h = self.conv(torch.cat(crops, 1)).flatten(1)
        extra = torch.cat([nn.functional.one_hot(level.clamp(0, LEVELS - 1), LEVELS).float(), units / U_MAX], 1)
        h = self.trunk(torch.cat([h, extra], 1))
        adv = self.advantage(h)
        return self.value(h) + adv - adv.mean(1, keepdim=True)


# ---------------------------------------------------------------- môi trường
class Envs:
    """n môi trường song song: mỗi môi trường là một ảnh với một tâm cố định, agent chỉnh (rộng, cao)."""

    def __init__(self, n, max_boxes):
        z = lambda *shape, dtype=torch.float32: torch.zeros(*shape, device=DEV, dtype=dtype)
        self.n = n
        self.rows = torch.arange(n, device=DEV)
        self.img, self.code = z(n, dtype=torch.long), z(n, dtype=torch.long)
        self.t, self.level, self.k = z(n, dtype=torch.long), z(n, dtype=torch.long), z(n, dtype=torch.long)
        self.u = z(n, 2)
        self.centre = z(n, 2)
        self.visit = torch.full((n, max(LEVEL_CAP) + 1, 2), FAR, device=DEV)
        self.path = torch.full((n, T_MAX + 1, 2), FAR, device=DEV)
        self.level_log = z(n, T_MAX + 1, dtype=torch.long)
        self.act_log = z(n, T_MAX, dtype=torch.long)
        self.rew_log = z(n, T_MAX)
        self.gt = z(n, max_boxes, 4)
        self.valid = z(n, max_boxes, dtype=torch.bool)
        self.fmap = torch.zeros(n, CHANNELS, W // FEAT_STRIDE, W // FEAT_STRIDE, device=DEV, dtype=torch.float16)
        self.done = torch.ones(n, device=DEV, dtype=torch.bool)
        self.capped = z(n, dtype=torch.bool)

    @torch.no_grad()
    def reset(self, idx, img_ids, codes, starts, model, data, centres=None, gen=None):
        """centres=None: lấy tâm GT (box đầu tiên) rồi làm lệch ngẫu nhiên; ngược lại dùng tâm được đưa vào (code phải = 0)."""
        img, box = dihedral(data.img[img_ids].float() / 255, data.box[img_ids].clone(), codes)
        model.eval()
        with torch.autocast('cuda', dtype=torch.float16):
            self.fmap[idx] = model.encode(img).half()
        if centres is None:
            first = box[:, 0]
            shift = (torch.rand(len(img_ids), 2, device=DEV, generator=gen) * 2 - 1) * JITTER * (first[:, 2:] - first[:, :2])
            centres = ((first[:, :2] + first[:, 2:]) / 2 + shift).clamp(0, W)
        self.img[idx], self.code[idx] = img_ids, codes
        self.t[idx], self.level[idx], self.k[idx] = 0, 0, 0
        self.u[idx], self.centre[idx] = starts, centres
        self.visit[idx] = FAR
        self.visit[idx, 0] = starts
        self.path[idx] = FAR
        self.path[idx, 0] = starts
        self.level_log[idx] = 0
        self.gt[idx], self.valid[idx] = box, data.valid[img_ids]
        self.done[idx], self.capped[idx] = False, False

    def box(self, units=None):
        return make_box(self.centre, self.u if units is None else units)

    def quality(self, units=None):
        return best_iou(self.box(units), self.gt, self.valid)

    def moved(self, action):
        return (self.u + DIRS[action] * STEP_T[self.level][:, None]).clamp(0, U_MAX)

    def step(self, action):
        live = ~self.done
        new = self.moved(action)
        gain = torch.log(self.quality(new).clamp_min(IOU_FLOOR)) - torch.log(self.quality().clamp_min(IOU_FLOOR))
        reward = (gain / KAPPA_T[self.level]).clamp(-1, 1)
        revisit = (new[:, None, :] == self.visit).all(-1).any(-1)                    # gồm cả đứng yên vì đụng giới hạn
        leave = live & (revisit | (self.k + 1 >= CAP_T[self.level]))
        ended = leave & (self.level == LEVELS - 1)
        climb = leave & ~ended
        stay = live & ~leave

        r, t = self.rows[live], self.t[live]
        self.act_log[r, t] = action[live]
        self.rew_log[r, t] = reward[live]
        self.u[live] = new[live]
        self.t[live] += 1
        self.level[climb] += 1
        self.k[climb] = 0
        self.visit[climb] = FAR
        self.visit[climb, 0] = self.u[climb]
        self.k[stay] += 1
        self.visit[self.rows[stay], self.k[stay]] = self.u[stay]
        self.path[r, t + 1] = self.u[live]
        self.level_log[r, t + 1] = self.level[live]
        self.capped |= ended & ~revisit
        self.done |= ended
        return reward, ended


class Replay:
    def __init__(self, capacity):
        z = lambda *shape, dtype=torch.float32: torch.zeros(*shape, device=DEV, dtype=dtype)
        self.capacity, self.size, self.head = capacity, 0, 0
        self.img, self.code, self.length = z(capacity, dtype=torch.long), z(capacity, dtype=torch.long), z(capacity, dtype=torch.long)
        self.centre = z(capacity, 2)
        self.path = z(capacity, T_MAX + 1, 2)
        self.level = z(capacity, T_MAX + 1, dtype=torch.long)
        self.act = z(capacity, T_MAX, dtype=torch.long)
        self.rew = z(capacity, T_MAX)

    def push(self, envs, idx):
        slot = (self.head + torch.arange(len(idx), device=DEV)) % self.capacity
        self.img[slot], self.code[slot], self.length[slot] = envs.img[idx], envs.code[idx], envs.t[idx]
        self.centre[slot], self.path[slot], self.level[slot] = envs.centre[idx], envs.path[idx], envs.level_log[idx]
        self.act[slot], self.rew[slot] = envs.act_log[idx], envs.rew_log[idx]
        self.head = int((self.head + len(idx)) % self.capacity)
        self.size = min(self.capacity, self.size + len(idx))

    def sample(self, batch, d, gen):
        e = torch.randint(0, self.size, (batch,), device=DEV, generator=gen)
        length = self.length[e]
        t0 = (torch.rand(batch, device=DEV, generator=gen) * length).long().clamp(max=length - 1)
        step = t0[:, None] + torch.arange(d + 1, device=DEV)[None]
        rows = torch.arange(batch, device=DEV)[:, None]
        s = step.clamp(max=T_MAX)
        a = step[:, :d].clamp(max=T_MAX - 1)
        return {'img': self.img[e], 'code': self.code[e], 'centre': self.centre[e][:, None, :].expand(batch, d + 1, 2),
                'units': self.path[e][rows, s].clamp(0, U_MAX), 'level': self.level[e][rows, s],
                'act': self.act[e][rows, a], 'rew': self.rew[e][rows, a], 'valid': step[:, :d] < length[:, None]}


# ---------------------------------------------------------------- suy luận và chỉ số
@torch.no_grad()
def rollout(model, data, ids, centres):
    """Tâm cho trước -> đi tham lam từ 3 kích thước xuất phát -> lấy kích thước medoid -> box (đã cắt về biên ảnh)."""
    model.eval()
    boxes, lengths, capped = [], [], []
    ids_t = torch.as_tensor(ids, device=DEV)
    for part, c in zip(ids_t.split(128), centres.split(128)):
        n = len(part)
        envs = Envs(n, data.box.shape[1])
        finals = []
        for start in STARTS:
            envs.reset(envs.rows, part, torch.zeros(n, dtype=torch.long, device=DEV),
                       torch.tensor(start, device=DEV).expand(n, 2), model, data, centres=c)
            while not envs.done.all():
                envs.step(model.q(envs.fmap, envs.rows, envs.centre, envs.u, envs.level).argmax(1))
            finals.append(envs.u.clone())
            lengths.append(envs.t.clone())
            capped.append(envs.capped.clone())
        finals = torch.stack(finals, 1)
        medoid = finals[torch.arange(n, device=DEV), torch.cdist(finals, finals).sum(2).argmin(1)]
        boxes.append(make_box(c, medoid))
    stats = {'mean_steps': float(torch.cat(lengths).float().mean()), 'ended_by_step_cap': float(torch.cat(capped).float().mean())}
    return torch.cat(boxes), stats


def gt_centres(data, ids):
    b = data.box[torch.as_tensor(ids, device=DEV)][:, 0]
    return (b[:, :2] + b[:, 2:]) / 2


def evaluate(model, data, ids, centres):
    boxes, stats = rollout(model, data, ids, centres)
    t = torch.as_tensor(ids, device=DEV)
    v = best_iou(boxes, data.box[t], data.valid[t])
    return boxes, v, {'n': len(v), 'hits': int((v >= 0.5).sum()), 'success': float((v >= 0.5).float().mean()),
                      'mean_iou': float(v.mean()), **stats}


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

    # Tâm dự đoán cho validation và test: agent tìm tâm cùng thuật toán, cùng fold (đã chốt theo validation của nó).
    centre_model = Agent(pretrained=False).to(DEV)
    centre_model.load_state_dict(torch.load(CENTRE_RUN / (args.centre_tag or args.algo) / f'fold{fold}' / 'best.pt', weights_only=True))
    val_centres, test_centres = centre_rollout(centre_model, data, va)[0], centre_rollout(centre_model, data, te)[0]
    del centre_model

    model = SizeAgent().to(DEV)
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
        starts = torch.randint(0, int(U_MAX) + 1, (n, 2), device=DEV, generator=gen).float()
        envs.reset(idx, img_ids, codes, starts, model, data, gen=gen)

    reset(envs.rows)
    curve, best, best_key, start_time = [], None, None, time.time()
    log = {'loss': [], 'return': [], 'length': [], 'entropy': [], 'end_iou': []}
    episode_return = torch.zeros(args.envs, device=DEV)
    for it in range(1, args.iters + 1):
        with torch.no_grad():
            q = model.q(envs.fmap, envs.rows, envs.centre, envs.u, envs.level)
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
            log['end_iou'] += envs.quality()[idx].tolist()
            episode_return[idx] = 0
            reset(idx)

        if replay.size >= args.warmup:
            b = replay.sample(args.batch, args.d, gen)
            img, _ = dihedral(data.img[b['img']].float() / 255, None, b['code'])
            img = colour_augment(img, gen)
            index = torch.arange(args.batch, device=DEV).repeat_interleave(args.d + 1)
            flat = lambda x: x.reshape(args.batch * (args.d + 1), *x.shape[2:])
            model.train()
            with torch.autocast('cuda', dtype=torch.float16):
                fmap = model.encode(img)
            q_all = model.q(fmap, index, flat(b['centre']), flat(b['units']), flat(b['level'])).view(args.batch, args.d + 1, NA)
            if args.algo == 'dqn':
                with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
                    fmap_t = target.encode(img)
                with torch.no_grad():
                    q_t = target.q(fmap_t, index, flat(b['centre']), flat(b['units']), flat(b['level'])).view(args.batch, args.d + 1, NA)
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
            _, _, val = evaluate(model, data, va, val_centres)
            mean = lambda xs: float(np.mean(xs)) if xs else float('nan')
            row = {'iter': it, 'loss': mean(log['loss']), 'train_return': mean(log['return']), 'train_length': mean(log['length']),
                   'train_end_iou': mean(log['end_iou']), 'policy_entropy': mean(log['entropy']), 'val': val,
                   'elapsed_s': round(time.time() - start_time)}
            curve.append(row)
            print(f"size-{args.algo} fold {fold} it {it:5d} loss {row['loss']:.4f} ret {row['train_return']:.2f} len {row['train_length']:.1f} "
                  f"H {row['policy_entropy']:.2f} trainIoU {row['train_end_iou']:.2f} | val {val['hits']}/{val['n']} iou {val['mean_iou']:.3f} "
                  f"buoc {val['mean_steps']:.1f} | {row['elapsed_s']}s", flush=True)
            log = {k: [] for k in log}
            key = (val['hits'], val['mean_iou'])
            if best_key is None or key > best_key:
                best_key, best = key, {'iter': it, 'state': copy.deepcopy(model.state_dict()), 'val': val}

    # Khóa lựa chọn theo validation TRƯỚC khi chấm test.
    model.load_state_dict(best['state'])
    torch.save(best['state'], out_dir / 'best.pt')
    boxes, v, test = evaluate(model, data, te, test_centres)                         # chuỗi đầy đủ: tâm dự đoán + kích thước dự đoán
    _, v_gt, test_gt = evaluate(model, data, te, gt_centres(data, te))               # chẩn đoán: cho sẵn tâm GT
    probe = np.random.RandomState(0).permutation(tr)[:500]
    items = data.m['items']
    records = [{'name': items[i]['name'], 'video': items[i]['video'], 'cls': items[i]['cls'], 'fold': fold,
                'centre': [round(float(x), 1) for x in test_centres[k]], 'pred': [round(float(x), 1) for x in boxes[k]],
                'iou': round(float(v[k]), 4), 'iou_gt_centre_pred_size': round(float(v_gt[k]), 4)} for k, i in enumerate(te)]
    result = {'fold': fold, 'algo': args.algo, 'seed': args.seed + fold,
              'config': {'iters': args.iters, 'envs': args.envs, 'batch': args.batch, 'd': args.d, 'tau': args.tau, 'gamma': GAMMA,
                         'unit': UNIT, 'base_px': BASE, 'step_units': STEP_U, 'level_cap': LEVEL_CAP, 'kappa': KAPPA,
                         'train_centre_jitter': JITTER, 'centres': f'center_rl_agent/{args.centre_tag or args.algo}',
                         'reward': 'clip((log IoU_after - log IoU_before)/kappa_level,-1,1), IoU floored at 1e-3; always bootstrap'},
              'selected_iter': best['iter'], 'selection': 'validation hits (IoU>=0.5) with predicted centres, then mean IoU; earliest tie',
              'val': best['val'], 'train_probe_gt_centre': evaluate(model, data, probe, gt_centres(data, probe))[2],
              'test': test, 'test_gt_centre': test_gt, 'curve': curve, 'seconds': round(time.time() - start_time), 'records': records}
    (out_dir / 'result.json').write_text(json.dumps(result, ensure_ascii=False), encoding='utf-8')
    print(f"size-{args.algo} fold {fold} DONE: chon it {best['iter']} | test box {test['hits']}/{test['n']} iou {test['mean_iou']:.3f} | "
          f"voi tam GT {test_gt['hits']}/{test_gt['n']}", flush=True)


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
        v = np.array([x['iou'] for x in xs])
        return {'n': len(xs), 'hits': int((v >= 0.5).sum()), 'success': float((v >= 0.5).mean()), 'mean_iou': float(v.mean()),
                'success_if_gt_centre': float(np.mean([x['iou_gt_centre_pred_size'] >= 0.5 for x in xs]))}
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
        tables[f'{tag}: RL centre + RL size'] = group_table(records)
        runs[tag] = [{'fold': f['fold'], 'selected_iter': f['selected_iter'], 'val': f['val'], 'train_probe_gt_centre': f['train_probe_gt_centre'],
                      'test': f['test'], 'test_gt_centre': f['test_gt_centre'], 'seconds': f['seconds']} for f in folds]
    result = {'metric_note': 'one box per image; hit = IoU>=0.5 with best-matching GT; success_if_gt_centre = same size prediction placed at the GT centre',
              'tables': tables, 'fold_runs': runs}
    (RUN / 'comparison.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    for group in ('all', 'focal classes', 'large/diffuse classes', *[f'fold {k}' for k in range(K)]):
        print('---', group)
        for name, t in tables.items():
            r = t[group]
            print(f"{name:<30} n={r['n']:>4}  IoU>=0.5 {r['hits']:>4} ({r['success']:.1%})  IoU TB {r['mean_iou']:.3f}  "
                  f"[neu cho san tam GT: {r['success_if_gt_centre']:.1%}]")
    for tag, folds in runs.items():
        print('---', tag, '(train voi tam GT / val / test; so buoc; het buoc o muc cuoi)')
        for f in folds:
            print(f"fold {f['fold']}: chon it {f['selected_iter']} | {f['train_probe_gt_centre']['success']:.1%} / {f['val']['success']:.1%} / "
                  f"{f['test']['success']:.1%} | {f['test']['mean_steps']:.1f} buoc | het buoc {f['test']['ended_by_step_cap']:.1%} | {f['seconds']}s")


# ---------------------------------------------------------------- kiểm thử
class _FakeData:
    def __init__(self, boxes):
        self.box = torch.tensor(boxes, device=DEV, dtype=torch.float32)[:, None, :]
        self.valid = torch.ones(len(boxes), 1, dtype=torch.bool, device=DEV)
        self.img = torch.randint(0, 255, (len(boxes), 3, W, W), dtype=torch.uint8, device=DEV)


def tests(args):
    seed_all(0)
    gen = torch.Generator(device=DEV).manual_seed(0)
    model = SizeAgent().to(DEV)
    fake = _FakeData([[40, 60, 120, 90], [200, 10, 330, 300], [0, 0, 50, 336], [150, 150, 190, 200], [300, 300, 336, 336], [20, 20, 316, 316]])
    n = len(fake.box)
    ids, zero = torch.arange(n, device=DEV), torch.zeros(n, dtype=torch.long, device=DEV)
    act = lambda a: torch.full((n,), a, device=DEV)
    centres = gt_centres(fake, ids)

    # 1) Lưới kích thước: u=0 -> 12 px; mỗi đơn vị nhân cạnh với exp(0,04); box bị cắt về biên ảnh.
    assert torch.allclose(size_px(torch.tensor([0., 84.])), torch.tensor([12., 12. * float(np.exp(3.36))]))
    box = make_box(torch.tensor([[10., 300.]], device=DEV), torch.tensor([[52., 52.]], device=DEV))
    assert box[0, 0] == 0 and box[0, 3] == W and abs(float(box[0, 2]) - (10 + 96.07 / 2)) < 0.05

    # 2) Môi trường: đụng giới hạn hoặc quay lại kích thước cũ thì xuống mức mịn hơn; mức cuối thì kết thúc.
    envs = Envs(n, 1)
    envs.reset(envs.rows, ids, zero, torch.zeros(n, 2, device=DEV), model, fake, centres=centres)
    _, ended = envs.step(act(0))                                                     # hẹp lại từ u=0: đứng yên -> mức 1
    assert not ended.any() and (envs.level == 1).all() and (envs.u == 0).all()
    envs.step(act(1))
    assert (envs.u[:, 0] == 3).all() and (envs.level == 1).all()
    envs.step(act(0))                                                                # quay lại -> mức 2
    assert (envs.level == 2).all()
    envs.step(act(3))
    _, ended = envs.step(act(2))
    assert ended.all() and (envs.t == 5).all() and (envs.u == 0).all() and not envs.capped.any()
    assert envs.level_log[0, :6].tolist() == [0, 1, 1, 2, 2, 2]

    # 3) Chính sách "biết đáp án" (chọn bước làm IoU cao nhất) đạt IoU >= 0,9 với tâm GT từ mọi kích thước xuất phát,
    #    kể cả box chạm biên: tập hành động + luật chuyển mức đủ để khớp kích thước.
    for start in STARTS:
        envs.reset(envs.rows, ids, zero, torch.tensor(start, device=DEV).expand(n, 2), model, fake, centres=centres)
        while not envs.done.all():
            options = torch.stack([envs.quality(envs.moved(act(a))) for a in range(NA)], 1)
            envs.step(options.argmax(1))
        assert (envs.quality() >= 0.9).all(), (start, envs.quality(), size_px(envs.u))
        assert (envs.t <= T_MAX).all()

    # 3b) Reward đúng dấu: nới box nhỏ về phía GT được thưởng, nới box đã quá to bị phạt (phạt lấy thừa nền).
    envs.reset(envs.rows, ids, zero, torch.zeros(n, 2, device=DEV), model, fake, centres=centres)
    envs.step(act(0))                                                                # về mức 1 mà không đổi kích thước
    grow, _ = envs.step(act(1))
    assert (grow > 0).all(), grow
    envs.reset(envs.rows, ids, zero, torch.full((n, 2), U_MAX - 9, device=DEV), model, fake, centres=centres)
    over, _ = envs.step(act(1))
    assert (over[:5] <= 0).all() and (over[0] < 0), over                             # 5 box đầu đều nhỏ hơn box đang thử

    # 4) Replay.
    envs.reset(envs.rows, ids, zero, torch.full((n, 2), 40., device=DEV), model, fake, gen=gen)
    assert ((envs.centre - centres).abs() <= JITTER * (fake.box[:, 0, 2:] - fake.box[:, 0, :2]) + 1e-4).all()
    while not envs.done.all():
        envs.step(torch.randint(0, NA, (n,), device=DEV, generator=gen))
    replay = Replay(16)
    replay.push(envs, envs.rows)
    b = replay.sample(8, 3, gen)
    assert b['units'].shape == (8, 4, 2) and b['centre'].shape == (8, 4, 2) and b['level'].shape == (8, 4) and b['valid'][:, 0].all()
    q = model.q(envs.fmap, torch.zeros(32, dtype=torch.long, device=DEV), b['centre'].reshape(32, 2), b['units'].reshape(32, 2), b['level'].reshape(32))
    assert q.shape == (32, NA) and q.isfinite().all()

    # 5) Suy luận không đọc GT: đổi box trong dữ liệu không được làm đổi box dự đoán.
    boxes_a, stats = rollout(model, fake, ids.cpu().numpy(), centres)
    other = _FakeData([[1, 1, 9, 9]] * n)
    other.img = fake.img
    boxes_b, _ = rollout(model, other, ids.cpu().numpy(), centres)
    assert torch.equal(boxes_a, boxes_b) and LEVELS <= stats['mean_steps'] <= T_MAX
    print('SIZE AGENT TESTS PASSED')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=['tests', 'train', 'finalize'])
    p.add_argument('--algo', choices=['dqn', 'pcl'], default='dqn')
    p.add_argument('--fold', type=int, default=-1, help='-1 = cả 5 fold')
    p.add_argument('--iters', type=int, default=3000)
    p.add_argument('--eval-every', type=int, default=250)
    p.add_argument('--envs', type=int, default=64)
    p.add_argument('--batch', type=int, default=32)
    p.add_argument('--d', type=int, default=5)
    p.add_argument('--tau', type=float, default=0.05)
    p.add_argument('--target-every', type=int, default=200)
    p.add_argument('--warmup', type=int, default=200)
    p.add_argument('--capacity', type=int, default=6000)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--tag', default='')
    p.add_argument('--tags', default='dqn,pcl')
    p.add_argument('--centre-tag', default='', help='lượt center_rl_agent cấp tâm (mặc định: trùng tên thuật toán)')
    p.add_argument('--force', action='store_true')
    args = p.parse_args()
    {'tests': tests, 'train': train, 'finalize': finalize}[args.stage](args)
