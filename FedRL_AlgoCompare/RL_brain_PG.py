import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
import collections
import random

# 经验回放池（PG 中用于存储完整 episode 数据）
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

    def clear(self):
        self.buffer.clear()


# 策略网络（Policy Network）
class PolicyNet(nn.Module):
    def __init__(self, n_states, n_hiddens, n_actions):
        super(PolicyNet, self).__init__()
        self.fc1 = nn.Linear(n_states, n_hiddens)
        self.fc2 = nn.Linear(n_hiddens, n_actions)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return F.softmax(x, dim=1)


# PG 核心类（REINFORCE 算法）
class PG:
    def __init__(self, n_states, n_hiddens, n_actions, lr, gamma, device):
        self.n_actions = n_actions
        self.gamma = gamma
        self.device = device

        # 策略网络
        self.policy_net = PolicyNet(n_states, n_hiddens, n_actions).to(device)
        self.optimizer = torch.optim.Adam(self.policy_net.parameters(), lr=lr)

        # 用于存储当前 episode 的轨迹
        self.episode_states = []   # 每个元素是一个状态向量
        self.episode_actions = []  # 每个元素是一个动作列表（每个无人机一个动作）
        self.episode_rewards = []  # 每个元素是一个标量奖励

    def take_action(self, state):
        """根据当前策略采样动作（单个动作）"""
        state = torch.tensor(state[np.newaxis, :], dtype=torch.float).to(self.device)
        probs = self.policy_net(state)
        action_dist = torch.distributions.Categorical(probs)
        action = action_dist.sample().item()
        return action

    def store_transition(self, state, action, reward, next_state=None, done=None):
        """
        存储一步经验。
        action：可以是一个整数（单无人机）或一个整数列表（多无人机同时决策）。
        """
        self.episode_states.append(state)
        self.episode_actions.append(action)
        self.episode_rewards.append(reward)

    def update(self, transition_dict=None):
        """
        使用存储的完整 episode 数据计算策略梯度并更新网络。
        支持多无人机场景：每个时间步有多个动作，将状态重复对应次数后再计算损失。
        """
        if len(self.episode_states) == 0:
            return

        # 获取每个时间步的状态、动作列表、奖励
        states_list = self.episode_states          # list of state vectors
        actions_list = self.episode_actions        # list of action lists (each is list of ints)
        rewards_list = self.episode_rewards        # list of float

        # 计算每个时间步的动作数量
        num_actions_per_step = [len(act) for act in actions_list]
        total_actions = sum(num_actions_per_step)

        # 将每个状态重复 num_actions_per_step 次，使状态与每个动作一一对应
        repeated_states = []
        for state, n_act in zip(states_list, num_actions_per_step):
            repeated_states.extend([state] * n_act)
        states = torch.tensor(np.array(repeated_states), dtype=torch.float).to(self.device)  # [total_actions, state_dim]

        # 展平所有动作
        flat_actions = [act for sublist in actions_list for act in sublist]
        actions = torch.tensor(flat_actions, dtype=torch.long).view(-1, 1).to(self.device)  # [total_actions, 1]

        # 计算时间步级别的折扣回报（每个时间步一个 reward）
        discounted_returns_step = []
        cumulative = 0
        for r in reversed(rewards_list):
            cumulative = r + self.gamma * cumulative
            discounted_returns_step.insert(0, cumulative)

        # 将每个时间步的回报重复 num_actions_per_step 次，与动作数量对齐
        discounted_returns = []
        for ret, n_act in zip(discounted_returns_step, num_actions_per_step):
            discounted_returns.extend([ret] * n_act)
        discounted_returns = torch.tensor(discounted_returns, dtype=torch.float).to(self.device)

        # 归一化（提高稳定性）
        if discounted_returns.std() > 1e-8:
            discounted_returns = (discounted_returns - discounted_returns.mean()) / (discounted_returns.std() + 1e-8)

        # 计算策略损失
        probs = self.policy_net(states)                     # [total_actions, n_actions]
        log_probs = torch.log(probs.gather(1, actions) + 1e-8).squeeze()
        loss = - (log_probs * discounted_returns).mean()

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # 清空 episode 缓冲区
        self.episode_states.clear()
        self.episode_actions.clear()
        self.episode_rewards.clear()

    def save_model(self, path="pg_trained_model.pth"):
        torch.save({
            'policy_net': self.policy_net.state_dict(),
            'optimizer': self.optimizer.state_dict(),
        }, path)

    def load_model(self, path="pg_trained_model.pth"):
        checkpoint = torch.load(path, map_location=self.device)
        self.policy_net.load_state_dict(checkpoint['policy_net'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])