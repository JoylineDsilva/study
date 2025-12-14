# backend/rl_scheduler.py
"""
Toy RL scheduler (DQN) for task scheduling.
Environment:
  - n_slots hourly slots (each with remaining minutes)
  - tasks have duration (mins) and priority (0..2)
  - state = [slots_normalized..., task_duration_norm, task_priority_norm]
Action:
  - choose slot index to place task in
Reward:
  - positive reward if task fits (scaled by priority and earlier placement), negative otherwise
This file contains a corrected environment, DQN, Agent, and training loop.
"""

import random
from collections import deque
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import os

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

CHECKPOINT_PATH = "rl_scheduler.pth"


class ToyScheduleEnv:
    def __init__(self, n_slots=8, slot_length=60):
        """
        n_slots: number of time slots (e.g., 8 hours)
        slot_length: minutes per slot
        """
        self.n_slots = n_slots
        self.slot_length = slot_length
        self.reset()

    def reset(self):
        """Reset all slots to full length and return the normalized state (no task)."""
        self.slots = np.array([self.slot_length] * self.n_slots, dtype=np.float32)
        # No current task on reset; caller must sample a task with sample_task()
        # Return just the slots-normalized (so agent can optionally observe)
        return self._state_from_task(None)

    def sample_task(self):
        """Randomly create a task."""
        duration = random.choice([15, 30, 45, 60, 90, 120])
        priority = random.choice([0, 1, 2])  # 0=Low,1=Medium,2=High
        return {"duration": duration, "priority": priority}

    def _state_from_task(self, task):
        """Return a 1-D numpy state vector (slots normalized + task features)."""
        slots_norm = self.slots / float(self.slot_length)  # shape (n_slots,)
        if task is None:
            # use zeros for task features
            task_vec = np.array([0.0, 0.0], dtype=np.float32)
        else:
            # duration normalized by slot_length, priority normalized by 2
            task_vec = np.array([task["duration"] / float(self.slot_length), task["priority"] / 2.0], dtype=np.float32)
        return np.concatenate([slots_norm.astype(np.float32), task_vec], axis=0)

    def step(self, action: int, task: dict):
        """
        Try to schedule 'task' in slot 'action'.
        Returns: next_state (1D numpy), reward (float), done(bool), info(dict)
        - If task fits in chosen slot: slot reduced, positive reward.
        - If doesn't fit: negative reward, no slot change.
        """
        info = {}
        if action < 0 or action >= self.n_slots:
            return self._state_from_task(task), -1.0, False, {"err": "invalid_action"}

        if self.slots[action] >= task["duration"]:
            # fits: schedule into the slot
            # reward scaled by priority (higher priority gets more) and by how much space remains (encourage fit efficiency)
            remaining_before = self.slots[action]
            self.slots[action] -= task["duration"]
            # earlier slots (lower index) are slightly preferred -> small bonus
            position_bonus = max(0.0, (self.n_slots - action) / float(self.n_slots)) * 0.1
            priority_bonus = 0.5 * (task["priority"] + 1)
            fit_efficiency = (remaining_before - task["duration"]) / float(self.slot_length)
            reward = 1.0 + priority_bonus + position_bonus + 0.2 * (1 - fit_efficiency)
            done = False
            info["scheduled"] = True
            info["slot_before"] = float(remaining_before)
            info["slot_after"] = float(self.slots[action])
        else:
            # cannot fit
            reward = -0.5 - 0.2 * (task["priority"])  # penalize missing high-priority slightly more
            done = False
            info["scheduled"] = False

        next_state = self._state_from_task(None)  # no task in env state after scheduling attempt
        return next_state, float(reward), done, info


# DQN network
class DQN(nn.Module):
    def __init__(self, input_dim: int, out_dim: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, max(64, hidden // 2)),
            nn.ReLU(),
            nn.Linear(max(64, hidden // 2), out_dim)
        )

    def forward(self, x):
        return self.net(x)


class Agent:
    def __init__(self, state_dim, action_dim, device=None, lr=1e-3, replay_size=5000, batch_size=64):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.action_dim = action_dim
        self.model = DQN(state_dim, action_dim).to(self.device)
        self.target = DQN(state_dim, action_dim).to(self.device)
        self.target.load_state_dict(self.model.state_dict())
        self.opt = optim.Adam(self.model.parameters(), lr=lr)
        self.replay = deque(maxlen=replay_size)
        self.gamma = 0.99
        self.batch_size = batch_size
        self.steps = 0

    def act(self, state: np.ndarray, eps: float = 0.1):
        """Epsilon-greedy action selection."""
        if random.random() < eps:
            return random.randrange(0, self.action_dim)
        s = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)  # (1, state_dim)
        with torch.no_grad():
            q = self.model(s).cpu().numpy()[0]
        return int(q.argmax())

    def push(self, s, a, r, s2, done):
        self.replay.append((np.array(s, dtype=np.float32), int(a), float(r), np.array(s2, dtype=np.float32), bool(done)))

    def update(self):
        if len(self.replay) < self.batch_size:
            return None
        batch = random.sample(self.replay, self.batch_size)
        s, a, r, s2, done = zip(*batch)
        s = torch.tensor(np.stack(s), dtype=torch.float32, device=self.device)
        a = torch.tensor(a, dtype=torch.long, device=self.device)
        r = torch.tensor(r, dtype=torch.float32, device=self.device)
        s2 = torch.tensor(np.stack(s2), dtype=torch.float32, device=self.device)
        done_mask = torch.tensor(done, dtype=torch.float32, device=self.device)

        q_vals = self.model(s)
        q = q_vals.gather(1, a.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            q2_vals = self.target(s2)
            q2 = q2_vals.max(1)[0]

        target = r + self.gamma * q2 * (1.0 - done_mask)
        loss = nn.functional.mse_loss(q, target)

        self.opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 2.0)
        self.opt.step()
        self.steps += 1

        # periodic target sync
        if self.steps % 200 == 0:
            self.target.load_state_dict(self.model.state_dict())

        return loss.item()


def train_rl(episodes: int = 300, tasks_per_episode: int = 20, seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    env = ToyScheduleEnv(n_slots=8, slot_length=60)
    state_dim = env.n_slots + 2
    action_dim = env.n_slots
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    agent = Agent(state_dim, action_dim, device=device, lr=1e-3, replay_size=5000, batch_size=64)

    for ep in range(1, episodes + 1):
        # reset environment and replay a fresh schedule for this episode
        env.reset()
        total_reward = 0.0
        eps = max(0.05, 0.3 - (ep / float(episodes)) * 0.25)  # decay eps slightly
        for t in range(tasks_per_episode):
            task = env.sample_task()
            # construct observation including the task
            state = env._state_from_task(task)
            action = agent.act(state, eps=eps)
            next_state, reward, done, info = env.step(action, task)
            agent.push(state, action, reward, next_state, done)
            loss = agent.update()
            total_reward += reward
        if ep % 10 == 0 or ep == 1:
            print(f"Episode {ep}/{episodes} | Total reward: {total_reward:.2f} | eps: {eps:.3f} | replay_size: {len(agent.replay)}")
    # Save model checkpoint
    ckpt = {
        "state_dict": agent.model.state_dict(),
        "state_dim": state_dim,
        "action_dim": action_dim
    }
    torch.save(ckpt, CHECKPOINT_PATH)
    print(f"Saved RL model checkpoint to {CHECKPOINT_PATH}")


if __name__ == "__main__":
    train_rl(episodes=300, tasks_per_episode=20)
