"""Active box localization with the six core Rainbow DQN components.

The agent observes the image and its current crop. Ground truth appears only
inside the training environment's reward and the held-out evaluator.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

from cadica.reward import iou_matrix


ACTIONS = ("up_left", "up_right", "down_left", "down_right", "left", "right",
           "up", "down", "expand", "trigger", "abstain")
TRIGGER = ACTIONS.index("trigger")
ABSTAIN = ACTIONS.index("abstain")


def mask_q_values(q, geometry, max_steps, min_trigger_steps=0, min_abstain_steps=0):
    """Hide unavailable terminal actions using only the observable step count."""
    if not min_trigger_steps and not min_abstain_steps:
        return q
    result = q.clone()
    steps = torch.round(geometry[:, 4] * max_steps).long()
    if result.shape[1] > TRIGGER and min_trigger_steps:
        result[steps < min_trigger_steps, TRIGGER] = -torch.inf
    if result.shape[1] > ABSTAIN and min_abstain_steps:
        result[steps < min_abstain_steps, ABSTAIN] = -torch.inf
    return result


def _distance(box, ground_truth):
    if len(ground_truth) == 0:
        return 0.0
    center = (box[:2] + box[2:]) / 2
    centers = (ground_truth[:, :2] + ground_truth[:, 2:]) / 2
    return float(np.linalg.norm(centers - center, axis=1).min() / np.sqrt(2))


class BoxSearchEnv:
    def __init__(self, image: Image.Image, boxes, max_steps=16, start_box=None,
                 force_trigger_on_timeout=False, image_mode="L", observation_size=64,
                 min_trigger_steps=0, min_abstain_steps=0, reward_profile="legacy"):
        if image_mode not in ("L", "RGB"):
            raise ValueError("image_mode must be L or RGB")
        if observation_size < 32:
            raise ValueError("observation_size must be at least 32")
        if reward_profile not in ("legacy", "shaped"):
            raise ValueError("Unknown reward profile")
        if min(min_trigger_steps, min_abstain_steps) < 0 or max(
                min_trigger_steps, min_abstain_steps) >= max_steps:
            raise ValueError("Terminal-action limits must be between 0 and max_steps - 1")
        self.image = image.convert(image_mode)
        self.image_mode = image_mode
        self.observation_size = observation_size
        self.width, self.height = self.image.size
        if self.width < 2 or self.height < 2:
            raise ValueError("Image is too small")
        self.gt = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        if len(self.gt):
            if (self.gt[:, 2:] <= self.gt[:, :2]).any():
                raise ValueError("Invalid GT box")
            self.gt[:, [0, 2]] /= self.width
            self.gt[:, [1, 3]] /= self.height
        self.max_steps = max_steps
        self.force_trigger_on_timeout = force_trigger_on_timeout
        self.min_trigger_steps = min_trigger_steps
        self.min_abstain_steps = min_abstain_steps
        self.reward_profile = reward_profile
        self.initial_box = np.asarray([0.02, 0.02, 0.98, 0.98] if start_box is None else start_box,
                                      dtype=np.float32)
        self.full = np.asarray(self.image.resize((observation_size, observation_size),
                                                Image.Resampling.BILINEAR), dtype=np.uint8)
        self.reset()

    def reset(self):
        self.box = self.initial_box.copy()
        self.steps = 0
        self.done = False
        self.predicted = None
        return self.observe()

    def _iou(self, box):
        return float(iou_matrix([box], self.gt).max()) if len(self.gt) else 0.0

    def allowed_actions(self, action_count=len(ACTIONS)):
        actions = list(range(action_count))
        if self.steps < self.min_trigger_steps and TRIGGER in actions:
            actions.remove(TRIGGER)
        if self.steps < self.min_abstain_steps and ABSTAIN in actions:
            actions.remove(ABSTAIN)
        return actions

    def _trigger_reward(self, iou):
        if not len(self.gt):
            return -1.5 if self.reward_profile == "shaped" else -1.0
        if self.reward_profile == "shaped":
            return 2.0 * iou + (2.0 if iou >= 0.5 else -1.5)
        return 1.5 + iou if iou >= 0.5 else 2.0 * iou - 1.0

    def observe(self):
        x1, y1, x2, y2 = self.box
        crop = self.image.crop((int(x1 * self.width), int(y1 * self.height),
                                max(int(x1 * self.width) + 1, int(x2 * self.width)),
                                max(int(y1 * self.height) + 1, int(y2 * self.height))))
        crop = np.asarray(crop.resize((self.observation_size, self.observation_size),
                                      Image.Resampling.BILINEAR), dtype=np.uint8)
        pixels = np.stack([self.full, crop]) if self.image_mode == "L" else np.concatenate(
            [self.full, crop], axis=2).transpose(2, 0, 1)
        geometry = np.r_[self.box, self.steps / self.max_steps].astype(np.float32)
        return pixels, geometry

    def _transform(self, action):
        x1, y1, x2, y2 = self.box
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        w, h = x2 - x1, y2 - y1
        if action <= 3:  # zoom into a quadrant, retaining overlap
            cx += (-0.16 if action in (0, 2) else 0.16) * w
            cy += (-0.16 if action in (0, 1) else 0.16) * h
            w *= 0.68
            h *= 0.68
        elif action in (4, 5):
            cx += (-0.22 if action == 4 else 0.22) * w
        elif action in (6, 7):
            cy += (-0.22 if action == 6 else 0.22) * h
        elif action == 8:
            w = min(w * 1.30, 1.0)
            h = min(h * 1.30, 1.0)
        w, h = max(w, 0.025), max(h, 0.025)
        cx = np.clip(cx, w / 2, 1 - w / 2)
        cy = np.clip(cy, h / 2, 1 - h / 2)
        return np.asarray([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dtype=np.float32)

    def step(self, action):
        if self.done:
            raise RuntimeError("Episode already ended")
        if not 0 <= action < len(ACTIONS):
            raise ValueError("Unknown action")
        if action not in self.allowed_actions():
            raise ValueError("Action is not yet available")
        old_iou, old_distance = self._iou(self.box), _distance(self.box, self.gt)
        self.steps += 1
        if action == TRIGGER:
            self.done = True
            self.predicted = self.box.copy()
            reward = self._trigger_reward(old_iou)
        elif action == ABSTAIN:
            self.done = True
            reward = ((0.2 if not len(self.gt) else -2.0)
                      if self.reward_profile == "shaped" else
                      (1.0 if not len(self.gt) else -1.0))
        else:
            self.box = self._transform(action)
            if self.reward_profile == "shaped":
                reward = (4.0 * (self._iou(self.box) - old_iou)
                          + 2.0 * (old_distance - _distance(self.box, self.gt)) - 0.005)
            else:
                reward = (3.0 * (self._iou(self.box) - old_iou)
                          + 0.5 * (old_distance - _distance(self.box, self.gt)) - 0.01)
            if self.steps >= self.max_steps:
                self.done = True
                if self.force_trigger_on_timeout:
                    self.predicted = self.box.copy()
                    final_iou = self._iou(self.box)
                    reward += self._trigger_reward(final_iou)
                else:
                    reward -= 0.5 if len(self.gt) else 0.25
        return self.observe(), float(reward), self.done

    def prediction_pixels(self):
        if self.predicted is None:
            return None
        scale = np.asarray([self.width, self.height, self.width, self.height], dtype=np.float32)
        return (self.predicted * scale).tolist()


def expert_action(env):
    """Training-only GT-guided action for demonstration replay, never inference."""
    if not len(env.gt):
        return ABSTAIN if ABSTAIN in env.allowed_actions() else 8
    if env._iou(env.box) >= 0.5 and TRIGGER in env.allowed_actions():
        return TRIGGER
    target = env.gt[0]
    target_center = (target[:2] + target[2:]) / 2
    target_size = target[2:] - target[:2]
    def score(box):
        center = (box[:2] + box[2:]) / 2
        size = box[2:] - box[:2]
        center_error = np.linalg.norm((center - target_center) / (target_size + 0.15))
        scale_error = np.abs(np.log(size / target_size)).sum()
        return 2.0 * env._iou(box) - 0.45 * center_error - 0.15 * scale_error
    return max(range(TRIGGER), key=lambda action: score(env._transform(action)))


def curriculum_start_box(env, rng, progress):
    """Sample a training-only start box, moving from near-GT to full-image."""
    progress = float(np.clip(progress, 0.0, 1.0))
    if not len(env.gt) or rng.random() < progress:
        return env.initial_box.copy()
    target = env.gt[rng.randrange(len(env.gt))]
    center = (target[:2] + target[2:]) / 2
    target_size = target[2:] - target[:2]
    size = np.maximum(target_size * rng.uniform(2.2, 3.2), 0.20)
    size = np.minimum(size, 0.80)
    jitter = np.asarray([rng.uniform(-0.35, 0.35), rng.uniform(-0.35, 0.35)],
                        dtype=np.float32) * size
    center = center + jitter
    center = np.clip(center, size / 2, 1 - size / 2)
    return np.r_[center - size / 2, center + size / 2].astype(np.float32)


class NoisyLinear(nn.Module):
    def __init__(self, in_features, out_features, sigma=0.5):
        super().__init__()
        self.weight_mu = nn.Parameter(torch.empty(out_features, in_features))
        self.weight_sigma = nn.Parameter(torch.full((out_features, in_features), sigma / np.sqrt(in_features)))
        self.bias_mu = nn.Parameter(torch.empty(out_features))
        self.bias_sigma = nn.Parameter(torch.full((out_features,), sigma / np.sqrt(out_features)))
        self.reset_parameters()

    def reset_parameters(self):
        bound = 1 / np.sqrt(self.weight_mu.shape[1])
        nn.init.uniform_(self.weight_mu, -bound, bound)
        nn.init.uniform_(self.bias_mu, -bound, bound)

    def forward(self, x):
        if not self.training:
            return F.linear(x, self.weight_mu, self.bias_mu)
        def noise(n):
            v = torch.randn(n, device=x.device)
            return v.sign() * v.abs().sqrt()
        no, ni = noise(self.weight_mu.shape[0]), noise(self.weight_mu.shape[1])
        weight = self.weight_mu + self.weight_sigma * torch.outer(no, ni)
        bias = self.bias_mu + self.bias_sigma * no
        return F.linear(x, weight, bias)


class RainbowBoxNet(nn.Module):
    def __init__(self, actions=len(ACTIONS), atoms=51, vmin=-4.0, vmax=4.0,
                 in_channels=2, encoder_type="small", encoder_weights=None,
                 freeze_encoder=False):
        super().__init__()
        if encoder_type not in ("small", "resnet18"):
            raise ValueError("encoder_type must be small or resnet18")
        self.actions, self.atoms = actions, atoms
        self.encoder_type = encoder_type
        self.freeze_encoder = freeze_encoder
        self.register_buffer("support", torch.linspace(vmin, vmax, atoms))
        if encoder_type == "small":
            self.encoder = nn.Sequential(
                nn.Conv2d(in_channels, 16, 5, stride=2, padding=2), nn.ReLU(),
                nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
                nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.ReLU(),
                nn.AdaptiveAvgPool2d((8, 8)), nn.Flatten(),
            )
            feature_size = 32 * 8 * 8
        else:
            from torchvision.models import resnet18
            backbone = resnet18(weights=None)
            if encoder_weights is not None:
                state = torch.load(encoder_weights, map_location="cpu", weights_only=True)
                backbone.load_state_dict(state)
            self.encoder = nn.Sequential(*list(backbone.children())[:-1])
            feature_size = 1024  # shared 512-D features for full image and crop
            if freeze_encoder:
                for parameter in self.encoder.parameters():
                    parameter.requires_grad_(False)
        self.shared = nn.Sequential(nn.Linear(feature_size + 5, 128), nn.ReLU())
        self.value = nn.Sequential(NoisyLinear(128, 64), nn.ReLU(), NoisyLinear(64, atoms))
        self.advantage = nn.Sequential(NoisyLinear(128, 64), nn.ReLU(), NoisyLinear(64, actions * atoms))

    def forward(self, pixels, geometry):
        if self.encoder_type == "small":
            x = self.encoder(pixels.float() / 255.0)
        else:
            channels = pixels.shape[1] // 2
            full, crop = pixels[:, :channels].float() / 255.0, pixels[:, channels:].float() / 255.0
            if channels == 1:
                full, crop = full.repeat(1, 3, 1, 1), crop.repeat(1, 3, 1, 1)
            mean = pixels.new_tensor([0.485, 0.456, 0.406], dtype=torch.float32)[None, :, None, None]
            std = pixels.new_tensor([0.229, 0.224, 0.225], dtype=torch.float32)[None, :, None, None]
            full, crop = (full - mean) / std, (crop - mean) / std
            if self.freeze_encoder:
                self.encoder.eval()
                with torch.no_grad():
                    full_features = self.encoder(full).flatten(1)
                    crop_features = self.encoder(crop).flatten(1)
            else:
                full_features = self.encoder(full).flatten(1)
                crop_features = self.encoder(crop).flatten(1)
            x = torch.cat([full_features, crop_features], dim=1)
        x = self.shared(torch.cat([x, geometry], dim=1))
        value = self.value(x).view(-1, 1, self.atoms)
        advantage = self.advantage(x).view(-1, self.actions, self.atoms)
        logits = value + advantage - advantage.mean(dim=1, keepdim=True)
        return logits.softmax(dim=-1)

    def q_values(self, pixels, geometry):
        return (self.forward(pixels, geometry) * self.support).sum(dim=-1)


@dataclass
class Transition:
    obs: tuple
    action: int
    reward: float
    next_obs: tuple
    done: bool
    discount: float
    demo: bool = False


class PrioritizedReplay:
    def __init__(self, capacity=12_000, alpha=0.6):
        self.capacity, self.alpha = capacity, alpha
        self.data = []
        self.priority = np.zeros(capacity, dtype=np.float32)
        self.cursor = 0

    def __len__(self):
        return len(self.data)

    def add(self, transition):
        priority = float(self.priority[:len(self.data)].max()) if self.data else 1.0
        if len(self.data) < self.capacity:
            self.data.append(transition)
        else:
            self.data[self.cursor] = transition
        self.priority[self.cursor] = max(priority, 1e-3)
        self.cursor = (self.cursor + 1) % self.capacity

    def sample(self, batch, beta=0.4):
        n = len(self.data)
        if n < batch:
            raise ValueError("Replay too small")
        probs = self.priority[:n].astype(np.float64) ** self.alpha
        probs /= probs.sum()
        indices = np.random.choice(n, batch, replace=False, p=probs)
        weights = (n * probs[indices]) ** (-beta)
        weights /= weights.max()
        return [self.data[i] for i in indices], indices, weights.astype(np.float32)

    def update(self, indices, errors):
        self.priority[indices] = np.maximum(np.asarray(errors, dtype=np.float32), 1e-3)


class NStepBuffer:
    def __init__(self, n=3, gamma=0.99):
        self.n, self.gamma = n, gamma
        self.queue = deque()

    def push(self, obs, action, reward, next_obs, done, demo=False):
        self.queue.append((obs, action, reward, next_obs, done, demo))
        output = []
        if len(self.queue) >= self.n or done:
            while self.queue and (done or len(self.queue) >= self.n):
                value, discount, last_obs, terminal = 0.0, 1.0, next_obs, False
                for _, _, r, following, finished, _ in list(self.queue)[:self.n]:
                    value += discount * r
                    discount *= self.gamma
                    last_obs, terminal = following, finished
                    if finished:
                        break
                first = self.queue.popleft()
                output.append(Transition(first[0], first[1], value, last_obs, terminal, discount, first[5]))
        return output


def c51_projection(next_prob, rewards, discounts, dones, support):
    batch, atoms = next_prob.shape
    vmin, vmax = support[0], support[-1]
    dz = (vmax - vmin) / (atoms - 1)
    tz = rewards[:, None] + discounts[:, None] * (~dones)[:, None] * support[None]
    b = ((tz.clamp(vmin, vmax) - vmin) / dz).clamp(0, atoms - 1)
    lower, upper = b.floor().long(), b.ceil().long()
    projected = torch.zeros_like(next_prob)
    offset = torch.arange(batch, device=next_prob.device)[:, None] * atoms
    projected.view(-1).index_add_(0, (lower + offset).flatten(), (next_prob * (upper.float() - b + (lower == upper))).flatten())
    projected.view(-1).index_add_(0, (upper + offset).flatten(), (next_prob * (b - lower.float()) * (lower != upper)).flatten())
    return projected


def rainbow_update(online, target, optimizer, replay, batch_size, device, beta=0.4,
                   imitation_weight=0.0, demo_replay=None, demo_fraction=0.0,
                   max_steps=16, min_trigger_steps=0, min_abstain_steps=0):
    demo_count = min(batch_size - 1, round(batch_size * demo_fraction)) if demo_replay is not None else 0
    online_count = batch_size - demo_count
    samples, indices, weights = replay.sample(online_count, beta)
    if demo_count:
        demo_samples, demo_indices, demo_weights = demo_replay.sample(demo_count, beta)
        samples += demo_samples
        weights = np.concatenate([weights, demo_weights])
    pixels = torch.from_numpy(np.stack([s.obs[0] for s in samples])).to(device)
    geometry = torch.from_numpy(np.stack([s.obs[1] for s in samples])).to(device)
    next_pixels = torch.from_numpy(np.stack([s.next_obs[0] for s in samples])).to(device)
    next_geometry = torch.from_numpy(np.stack([s.next_obs[1] for s in samples])).to(device)
    action = torch.tensor([s.action for s in samples], device=device)
    rewards = torch.tensor([s.reward for s in samples], device=device, dtype=torch.float32)
    discounts = torch.tensor([s.discount for s in samples], device=device, dtype=torch.float32)
    dones = torch.tensor([s.done for s in samples], device=device, dtype=torch.bool)
    demos = torch.tensor([s.demo for s in samples], device=device, dtype=torch.bool)
    iw = torch.from_numpy(weights).to(device)
    online.train(); target.eval()
    distribution = online(pixels, geometry)[torch.arange(batch_size, device=device), action]
    with torch.no_grad():
        # Double DQN: online selects the next action; target evaluates it.
        online.eval()
        next_q = mask_q_values(online.q_values(next_pixels, next_geometry),
                               next_geometry, max_steps, min_trigger_steps,
                               min_abstain_steps)
        next_action = next_q.argmax(dim=1)
        online.train()
        next_distribution = target(next_pixels, next_geometry)[torch.arange(batch_size, device=device), next_action]
        projected = c51_projection(next_distribution, rewards, discounts, dones, online.support)
    per_sample = -(projected * distribution.clamp_min(1e-6).log()).sum(dim=1)
    loss = (iw * per_sample).mean()
    if imitation_weight and demos.any():
        q = (online(pixels[demos], geometry[demos]) * online.support).sum(dim=-1)
        q = mask_q_values(q, geometry[demos], max_steps,
                          min_trigger_steps, min_abstain_steps)
        loss = loss + imitation_weight * F.cross_entropy(q / 0.5, action[demos])
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(online.parameters(), 10.0)
    optimizer.step()
    errors = per_sample.detach().cpu().numpy()
    replay.update(indices, errors[:online_count])
    if demo_count:
        demo_replay.update(demo_indices, errors[online_count:])
    return float(loss.detach())


def behavior_clone_update(online, optimizer, demonstrations, batch_size, device,
                          temperature=0.5, max_steps=16,
                          min_trigger_steps=0, min_abstain_steps=0):
    """Pretrain the action policy from GT-guided train trajectories."""
    samples, indices, weights = demonstrations.sample(batch_size, beta=0.4)
    pixels = torch.from_numpy(np.stack([s.obs[0] for s in samples])).to(device)
    geometry = torch.from_numpy(np.stack([s.obs[1] for s in samples])).to(device)
    actions = torch.tensor([s.action for s in samples], device=device)
    iw = torch.from_numpy(weights).to(device)
    # Disable NoisyLinear sampling during cloning so the mean policy receives a
    # stable supervised signal. eval() does not disable autograd.
    online.eval()
    q = mask_q_values(online.q_values(pixels, geometry), geometry, max_steps,
                      min_trigger_steps, min_abstain_steps)
    per_sample = F.cross_entropy(q / temperature, actions, reduction="none")
    loss = (iw * per_sample).mean()
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(online.parameters(), 10.0)
    optimizer.step()
    demonstrations.update(indices, per_sample.detach().cpu().numpy())
    return float(loss.detach())
