import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import collections
import random

# 经验回放池
class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = collections.deque(maxlen=capacity)

    def add(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        transitions = random.sample(self.buffer, batch_size)
        state, action, reward, next_state, done = zip(*transitions)
        return np.array(state), action, reward, np.array(next_state), done

    def size(self):
        return len(self.buffer)


# TD3 Actor网络：输入状态，输出每个动作的logits（确定性策略选择最大概率动作）
class TD3Actor(nn.Module):
    def __init__(self, n_states, n_hiddens, n_actions):
        super(TD3Actor, self).__init__()
        self.fc1 = nn.Linear(n_states, n_hiddens)
        self.fc2 = nn.Linear(n_hiddens, n_hiddens)
        self.fc3 = nn.Linear(n_hiddens, n_actions)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        logits = self.fc3(x)
        return logits  # 未归一化的logits

    def get_action(self, state, epsilon=0.0):
        """给定状态，返回动作（确定性策略+epsilon噪声探索）"""
        with torch.no_grad():
            logits = self.forward(state)
            probs = F.softmax(logits, dim=-1)
            if epsilon > 0 and np.random.random() < epsilon:
                # 随机探索
                action = np.random.randint(logits.shape[-1])
            else:
                action = torch.argmax(probs, dim=-1).item()
        return action


# TD3 Critic网络：输入状态，输出每个动作的Q值
class TD3Critic(nn.Module):
    def __init__(self, n_states, n_hiddens, n_actions):
        super(TD3Critic, self).__init__()
        self.fc1 = nn.Linear(n_states, n_hiddens)
        self.fc2 = nn.Linear(n_hiddens, n_hiddens)
        self.fc3 = nn.Linear(n_hiddens, n_actions)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        q = self.fc3(x)
        return q  # 输出每个动作的Q值


# TD3核心类
class TD3:
    def __init__(self, n_states, n_hiddens, n_actions,
                 actor_lr, critic_lr, tau, gamma,
                 policy_noise=0.2, noise_clip=0.5, policy_freq=2, device='cpu'):
        self.actor = TD3Actor(n_states, n_hiddens, n_actions).to(device)
        self.actor_target = TD3Actor(n_states, n_hiddens, n_actions).to(device)
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.critic1 = TD3Critic(n_states, n_hiddens, n_actions).to(device)
        self.critic2 = TD3Critic(n_states, n_hiddens, n_actions).to(device)
        self.critic1_target = TD3Critic(n_states, n_hiddens, n_actions).to(device)
        self.critic2_target = TD3Critic(n_states, n_hiddens, n_actions).to(device)
        self.critic1_target.load_state_dict(self.critic1.state_dict())
        self.critic2_target.load_state_dict(self.critic2.state_dict())

        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic1_optimizer = torch.optim.Adam(self.critic1.parameters(), lr=critic_lr)
        self.critic2_optimizer = torch.optim.Adam(self.critic2.parameters(), lr=critic_lr)

        self.tau = tau
        self.gamma = gamma
        self.policy_noise = policy_noise
        self.noise_clip = noise_clip
        self.policy_freq = policy_freq
        self.total_it = 0
        self.device = device
        self.n_actions = n_actions

    def take_action(self, state, explore=False, epsilon=0.1):
        """选择动作，推理时explore=False，训练时探索可设置epsilon"""
        state_tensor = torch.tensor(state[np.newaxis, :], dtype=torch.float).to(self.device)
        if explore:
            action = self.actor.get_action(state_tensor, epsilon=epsilon)
        else:
            action = self.actor.get_action(state_tensor, epsilon=0.0)
        return action

    def update(self, transition_dict):
        states = torch.tensor(transition_dict['states'], dtype=torch.float).to(self.device)
        actions = torch.tensor(transition_dict['actions']).view(-1, 1).to(self.device)
        rewards = torch.tensor(transition_dict['rewards'], dtype=torch.float).view(-1, 1).to(self.device)
        next_states = torch.tensor(transition_dict['next_states'], dtype=torch.float).to(self.device)
        dones = torch.tensor(transition_dict['dones'], dtype=torch.float).view(-1, 1).to(self.device)

        with torch.no_grad():
            # 目标策略平滑：给目标actor的logits添加噪声
            next_logits = self.actor_target(next_states)
            noise = torch.randn_like(next_logits) * self.policy_noise
            noise = noise.clamp(-self.noise_clip, self.noise_clip)
            next_logits_noisy = next_logits + noise
            next_actions = torch.argmax(next_logits_noisy, dim=-1, keepdim=True)

            # 目标Q值
            target_Q1 = self.critic1_target(next_states).gather(1, next_actions)
            target_Q2 = self.critic2_target(next_states).gather(1, next_actions)
            target_Q = torch.min(target_Q1, target_Q2)
            target_Q = rewards + self.gamma * (1 - dones) * target_Q

        # 当前Q值
        current_Q1 = self.critic1(states).gather(1, actions)
        current_Q2 = self.critic2(states).gather(1, actions)
        critic1_loss = F.mse_loss(current_Q1, target_Q)
        critic2_loss = F.mse_loss(current_Q2, target_Q)

        self.critic1_optimizer.zero_grad()
        critic1_loss.backward()
        self.critic1_optimizer.step()

        self.critic2_optimizer.zero_grad()
        critic2_loss.backward()
        self.critic2_optimizer.step()

        self.total_it += 1
        # 延迟策略更新
        if self.total_it % self.policy_freq == 0:
            # 更新Actor：最大化Q值
            logits = self.actor(states)
            actions_pred = torch.argmax(logits, dim=-1, keepdim=True)
            actor_Q = self.critic1(states).gather(1, actions_pred)
            actor_loss = -actor_Q.mean()
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            self.actor_optimizer.step()

            # 软更新目标网络
            self._soft_update(self.actor_target, self.actor, self.tau)
            self._soft_update(self.critic1_target, self.critic1, self.tau)
            self._soft_update(self.critic2_target, self.critic2, self.tau)

    def _soft_update(self, target, source, tau):
        for target_param, param in zip(target.parameters(), source.parameters()):
            target_param.data.copy_(tau * param.data + (1 - tau) * target_param.data)

    def save_model(self, path):
        torch.save({
            'actor': self.actor.state_dict(),
            'actor_target': self.actor_target.state_dict(),
            'critic1': self.critic1.state_dict(),
            'critic2': self.critic2.state_dict(),
            'critic1_target': self.critic1_target.state_dict(),
            'critic2_target': self.critic2_target.state_dict(),
            'actor_optimizer': self.actor_optimizer.state_dict(),
            'critic1_optimizer': self.critic1_optimizer.state_dict(),
            'critic2_optimizer': self.critic2_optimizer.state_dict(),
        }, path)

    def load_model(self, path):
        checkpoint = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(checkpoint['actor'])
        self.actor_target.load_state_dict(checkpoint['actor_target'])
        self.critic1.load_state_dict(checkpoint['critic1'])
        self.critic2.load_state_dict(checkpoint['critic2'])
        self.critic1_target.load_state_dict(checkpoint['critic1_target'])
        self.critic2_target.load_state_dict(checkpoint['critic2_target'])
        self.actor_optimizer.load_state_dict(checkpoint['actor_optimizer'])
        self.critic1_optimizer.load_state_dict(checkpoint['critic1_optimizer'])
        self.critic2_optimizer.load_state_dict(checkpoint['critic2_optimizer'])