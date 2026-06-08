import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from config import *


# 工具类
class Normalizer:
    def __init__(self, size, eps=1e-8):
        self.size = size
        self.eps = eps
        self.mean = np.zeros(size, dtype=np.float32)
        self.var = np.ones(size, dtype=np.float32)
        self.count = 0

    def update(self, data):
        data = data.reshape(-1, self.size)
        batch_mean = np.mean(data, axis=0)
        batch_var = np.var(data, axis=0)
        batch_count = data.shape[0]

        self.mean = (self.count * self.mean + batch_count * batch_mean) / (self.count + batch_count)
        self.var = (self.count * self.var + batch_count * batch_var) / (self.count + batch_count)
        self.count += batch_count

    def normalize(self, data):
        return (data - self.mean) / np.sqrt(self.var + self.eps)


#  网络结构
class SACPolicy(nn.Module):
    def __init__(self, state_dim=6, action_dim=2, hidden_dim=128, l2_reg=1e-5):
        super().__init__()
        self.l2_reg = l2_reg
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.bn2 = nn.BatchNorm1d(hidden_dim)
        self.mu = nn.Linear(hidden_dim, action_dim)
        self.log_std = nn.Linear(hidden_dim, action_dim)

    def forward(self, x):
        train_mode = self.training
        if x.size(0) == 1 and train_mode:
            self.bn1.eval()
            self.bn2.eval()

        if x.dim() == 1:
            x = x.unsqueeze(0)
        x = torch.relu(self.bn1(self.fc1(x)))
        x = torch.relu(self.bn2(self.fc2(x)))
        mu = self.mu(x)
        log_std = self.log_std(x).clamp(-20, 2)

        # 恢复训练模式
        if x.size(0) == 1 and train_mode:
            self.bn1.train()
            self.bn2.train()

        # L2正则化
        l2_loss = 0.0
        for param in self.parameters():
            l2_loss += torch.norm(param, p=2) * self.l2_reg
        return mu, log_std, l2_loss


class SACQNetwork(nn.Module):
    def __init__(self, state_dim=6, action_dim=2, hidden_dim=128, l2_reg=1e-5):
        super().__init__()
        self.l2_reg = l2_reg
        self.fc1 = nn.Linear(state_dim + action_dim, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.bn2 = nn.BatchNorm1d(hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, 1)

    def forward(self, x, a):
        x = torch.cat([x, a], dim=1)
        train_mode = self.training
        if x.size(0) == 1 and train_mode:
            self.bn1.eval()
            self.bn2.eval()

        if x.dim() == 1:
            x = x.unsqueeze(0)
        x = torch.relu(self.bn1(self.fc1(x)))
        x = torch.relu(self.bn2(self.fc2(x)))
        q_val = self.fc3(x)

        # 恢复训练模式
        if x.size(0) == 1 and train_mode:
            self.bn1.train()
            self.bn2.train()

        # L2正则化
        l2_loss = 0.0
        for param in self.parameters():
            l2_loss += torch.norm(param, p=2) * self.l2_reg
        return q_val, l2_loss


class PPOPolicy(nn.Module):
    def __init__(self, state_dim=6, action_dim=3, hidden_dim=128, l2_reg=1e-5):
        super().__init__()
        self.l2_reg = l2_reg
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.bn2 = nn.BatchNorm1d(hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, action_dim)

    def forward(self, x):
        train_mode = self.training
        if x.size(0) == 1 and train_mode:
            self.bn1.eval()
            self.bn2.eval()

        if x.dim() == 1:
            x = x.unsqueeze(0)
        x = torch.relu(self.bn1(self.fc1(x)))
        x = torch.relu(self.bn2(self.fc2(x)))
        logits = self.fc3(x)
        prob = torch.softmax(logits, dim=-1)

        # 恢复训练模式
        if x.size(0) == 1 and train_mode:
            self.bn1.train()
            self.bn2.train()

        # L2正则化
        l2_loss = 0.0
        for param in self.parameters():
            l2_loss += torch.norm(param, p=2) * self.l2_reg
        return prob, l2_loss


class PPOValueNetwork(nn.Module):
    def __init__(self, state_dim=6, hidden_dim=128, l2_reg=1e-5):
        super().__init__()
        self.l2_reg = l2_reg
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.bn2 = nn.BatchNorm1d(hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        # 核心修复4：单样本时临时切换BatchNorm到eval模式（解决报错的关键）
        train_mode = self.training
        if x.size(0) == 1 and train_mode:
            self.bn1.eval()
            self.bn2.eval()

        if x.dim() == 1:
            x = x.unsqueeze(0)
        x = torch.relu(self.bn1(self.fc1(x)))
        x = torch.relu(self.bn2(self.fc2(x)))
        value = self.fc3(x)

        # 恢复训练模式，不影响正常批次训练
        if x.size(0) == 1 and train_mode:
            self.bn1.train()
            self.bn2.train()

        # L2正则化
        l2_loss = 0.0
        for param in self.parameters():
            l2_loss += torch.norm(param, p=2) * self.l2_reg
        return value, l2_loss


# SAC-PPO联合优化器
class SACPPOOptimizer:
    def __init__(self, state_dim=6):
        # 超参数（收敛导向）
        self.state_dim = state_dim
        self.sac_action_dim = 2
        self.ppo_action_dim = 3
        self.target_entropy = -self.sac_action_dim * np.log(0.5)
        self.gamma = 0.99
        self.tau = 0.01
        self.ppo_lambda = 0.95
        self.ppo_clip_epsilon = 0.15
        self.hidden_dim = 128
        self.l2_reg = 1e-5

        # 归一化器
        self.state_normalizer = Normalizer(state_dim)
        self.sac_reward_normalizer = Normalizer(1)
        self.ppo_reward_normalizer = Normalizer(1)

        # SAC初始化
        self.sac_policy = SACPolicy(state_dim, self.sac_action_dim, self.hidden_dim, self.l2_reg).to(DEVICE)
        self.sac_q1 = SACQNetwork(state_dim, self.sac_action_dim, self.hidden_dim, self.l2_reg).to(DEVICE)
        self.sac_q2 = SACQNetwork(state_dim, self.sac_action_dim, self.hidden_dim, self.l2_reg).to(DEVICE)
        self.sac_q1_target = SACQNetwork(state_dim, self.sac_action_dim, self.hidden_dim, self.l2_reg).to(DEVICE)
        self.sac_q2_target = SACQNetwork(state_dim, self.sac_action_dim, self.hidden_dim, self.l2_reg).to(DEVICE)
        self.sac_q1_target.load_state_dict(self.sac_q1.state_dict())
        self.sac_q2_target.load_state_dict(self.sac_q2.state_dict())

        # SAC熵温度系数
        self.log_alpha = torch.tensor(np.log(0.2), requires_grad=True, device=DEVICE)
        self.alpha_optimizer = optim.Adam([self.log_alpha], lr=1e-5)

        # PPO初始化
        self.ppo_policy = PPOPolicy(state_dim, self.ppo_action_dim, self.hidden_dim, self.l2_reg).to(DEVICE)
        self.ppo_value = PPOValueNetwork(state_dim, self.hidden_dim, self.l2_reg).to(DEVICE)
        self.ppo_old_policy = PPOPolicy(state_dim, self.ppo_action_dim, self.hidden_dim, self.l2_reg).to(DEVICE)
        self.ppo_old_policy.load_state_dict(self.ppo_policy.state_dict())

        # 优化器
        self.sac_optimizer = optim.Adam(
            list(self.sac_policy.parameters()) + list(self.sac_q1.parameters()) + list(self.sac_q2.parameters()),
            lr=1e-4, weight_decay=0.0
        )
        self.ppo_policy_optimizer = optim.Adam(self.ppo_policy.parameters(), lr=1e-4)
        self.ppo_value_optimizer = optim.Adam(self.ppo_value.parameters(), lr=1e-4)

        # 经验池
        self.sac_buffer = []
        self.ppo_buffer = []
        self.max_buffer_size = 2000

    # SAC核心方法
    def sac_select_action(self, state):
        normalized_state = self.state_normalizer.normalize(state)
        state_tensor = torch.FloatTensor(normalized_state).to(DEVICE).unsqueeze(0)
        self.sac_policy.eval()
        with torch.no_grad():
            mu, log_std, _ = self.sac_policy(state_tensor)
            std = log_std.exp()
            normal = torch.distributions.Normal(mu, std)
            x_t = normal.rsample()
            action = torch.tanh(x_t)
        self.sac_policy.train()
        return action.detach().cpu().numpy()[0]

    def calc_sac_reward(self, aoi, energy, data_size, cache_util, target_cache_util=0.7):
        gaoi = aoi
        e_tot = energy
        i_col = np.log1p(data_size)
        d_col = data_size
        c_s = np.abs(cache_util - target_cache_util)
        reward = - (0.3 * gaoi + 0.2 * e_tot) + 0.2 * i_col + 0.2 * d_col - 0.1 * c_s
        self.sac_reward_normalizer.update(np.array([reward]))
        return self.sac_reward_normalizer.normalize(np.array([reward]))[0]

    def update_sac(self):
        if len(self.sac_buffer) < BATCH_SIZE:
            return

        if len(self.sac_buffer) > self.max_buffer_size:
            self.sac_buffer = self.sac_buffer[-self.max_buffer_size:]

        batch = np.random.choice(len(self.sac_buffer), BATCH_SIZE, replace=False)
        states = np.array([self.sac_buffer[i][0] for i in batch])
        actions = np.array([self.sac_buffer[i][1] for i in batch])
        rewards = np.array([self.sac_buffer[i][2] for i in batch])
        next_states = np.array([self.sac_buffer[i][3] for i in batch])

        normalized_states = self.state_normalizer.normalize(states)
        normalized_next_states = self.state_normalizer.normalize(next_states)
        normalized_rewards = rewards.reshape(-1, 1)

        states_tensor = torch.FloatTensor(normalized_states).to(DEVICE)
        actions_tensor = torch.FloatTensor(actions).to(DEVICE)
        rewards_tensor = torch.FloatTensor(normalized_rewards).to(DEVICE)
        next_states_tensor = torch.FloatTensor(normalized_next_states).to(DEVICE)

        alpha = self.log_alpha.exp()

        with torch.no_grad():
            next_mu, next_log_std, _ = self.sac_policy(next_states_tensor)
            next_std = next_log_std.exp()
            next_normal = torch.distributions.Normal(next_mu, next_std)
            next_x_t = next_normal.rsample()
            next_action = torch.tanh(next_x_t)
            next_log_prob = next_normal.log_prob(next_x_t) - torch.log(1 - next_action.pow(2) + 1e-6)
            next_log_prob = next_log_prob.sum(1, keepdim=True)

            q1_target, _ = self.sac_q1_target(next_states_tensor, next_action)
            q2_target, _ = self.sac_q2_target(next_states_tensor, next_action)
            q_target = rewards_tensor + self.gamma * (torch.min(q1_target, q2_target) - alpha * next_log_prob)

        q1, q1_l2 = self.sac_q1(states_tensor, actions_tensor)
        q2, q2_l2 = self.sac_q2(states_tensor, actions_tensor)
        q1_loss = nn.MSELoss()(q1, q_target) + q1_l2
        q2_loss = nn.MSELoss()(q2, q_target) + q2_l2

        mu, log_std, policy_l2 = self.sac_policy(states_tensor)
        std = log_std.exp()
        normal = torch.distributions.Normal(mu, std)
        x_t = normal.rsample()
        policy_action = torch.tanh(x_t)
        log_prob = normal.log_prob(x_t) - torch.log(1 - policy_action.pow(2) + 1e-6)
        log_prob = log_prob.sum(1, keepdim=True)

        q1_val, _ = self.sac_q1(states_tensor, policy_action)
        q2_val, _ = self.sac_q2(states_tensor, policy_action)
        q_val = torch.min(q1_val, q2_val)
        policy_loss = - (q_val - alpha * log_prob).mean() + policy_l2

        alpha_loss = - (self.log_alpha * (log_prob + self.target_entropy).detach()).mean()

        self.sac_optimizer.zero_grad()
        total_loss = q1_loss + q2_loss + policy_loss
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(self.sac_policy.parameters()) + list(self.sac_q1.parameters()) + list(self.sac_q2.parameters()),
            max_norm=1.0
        )
        self.sac_optimizer.step()

        self.alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.alpha_optimizer.step()

        for param, target_param in zip(self.sac_q1.parameters(), self.sac_q1_target.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
        for param, target_param in zip(self.sac_q2.parameters(), self.sac_q2_target.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

    # PPO核心方法
    def ppo_select_action(self, state):
        normalized_state = self.state_normalizer.normalize(state)
        state_tensor = torch.FloatTensor(normalized_state).to(DEVICE).unsqueeze(0)
        self.ppo_policy.eval()
        with torch.no_grad():
            prob, _ = self.ppo_policy(state_tensor)
            dist = torch.distributions.Categorical(prob)
            action = dist.sample().item()
            action_prob = prob[0][action].item()
        self.ppo_policy.train()
        return action, action_prob

    def calc_ppo_reward(self, cache_util, valid_cache_num, total_data, cached_data, max_cache_size):
        # 有效数据价值
        edv = total_data * (1 if valid_cache_num > 0 else 0) + cached_data * (valid_cache_num / max_cache_size)
        eta_cac = cache_util
        # 利用率奖励,与目标利用率偏差越小奖励越高
        util_bonus = -abs(cache_util - 0.5) * 2.0
        reward = 0.5 * edv + 0.3 * eta_cac + 0.2 * util_bonus
        self.ppo_reward_normalizer.update(np.array([reward]))
        return self.ppo_reward_normalizer.normalize(np.array([reward]))[0]

    def compute_gae(self, rewards, next_states, dones):
        advantages = []
        advantage = 0.0
        next_value = 0.0

        # 批量处理next_states，避免单样本循环（进一步优化）
        normalized_next_states = self.state_normalizer.normalize(next_states)
        next_state_tensors = torch.FloatTensor(normalized_next_states).to(DEVICE)
        with torch.no_grad():
            next_values, _ = self.ppo_value(next_state_tensors)
            next_values = next_values.cpu().numpy().squeeze()

        # 遍历计算优势函数
        for t in reversed(range(len(rewards))):
            if t < len(next_values):
                next_value = next_values[t]
            # 单样本输入已在PPOValueNetwork中处理
            state = self.state_normalizer.normalize(next_states[t])
            state_tensor = torch.FloatTensor(state).to(DEVICE).unsqueeze(0)
            current_value, _ = self.ppo_value(state_tensor)
            current_value = current_value.item()

            delta = rewards[t] + self.gamma * next_value * (1 - dones[t]) - current_value
            advantage = delta + self.gamma * self.ppo_lambda * advantage
            advantages.insert(0, advantage)

        advantages = np.array(advantages)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        returns = advantages + np.array([
            self.ppo_value(torch.FloatTensor(self.state_normalizer.normalize(s)).to(DEVICE).unsqueeze(0))[0].item()
            for s in next_states[:len(rewards)]
        ])
        return advantages, returns

    def update_ppo(self):
        if len(self.ppo_buffer) < BATCH_SIZE:
            return

        if len(self.ppo_buffer) > self.max_buffer_size:
            self.ppo_buffer = self.ppo_buffer[-self.max_buffer_size:]

        states = np.array([item[0] for item in self.ppo_buffer])
        actions = np.array([item[1] for item in self.ppo_buffer])
        old_probs = np.array([item[2] for item in self.ppo_buffer])
        rewards = np.array([item[3] for item in self.ppo_buffer])
        next_states = np.array([item[4] for item in self.ppo_buffer])
        dones = np.zeros_like(rewards)

        advantages, returns = self.compute_gae(rewards, next_states, dones)

        normalized_states = self.state_normalizer.normalize(states)
        states_tensor = torch.FloatTensor(normalized_states).to(DEVICE)
        actions_tensor = torch.LongTensor(actions).to(DEVICE)
        old_probs_tensor = torch.FloatTensor(old_probs).unsqueeze(1).to(DEVICE)
        advantages_tensor = torch.FloatTensor(advantages).unsqueeze(1).to(DEVICE)
        returns_tensor = torch.FloatTensor(returns).unsqueeze(1).to(DEVICE)

        for _ in range(5):
            batch_idx = np.random.choice(len(states_tensor), BATCH_SIZE, replace=False)
            b_states = states_tensor[batch_idx]
            b_actions = actions_tensor[batch_idx]
            b_old_probs = old_probs_tensor[batch_idx]
            b_advantages = advantages_tensor[batch_idx]
            b_returns = returns_tensor[batch_idx]

            curr_probs, policy_l2 = self.ppo_policy(b_states)
            curr_action_probs = curr_probs.gather(1, b_actions.unsqueeze(1))
            ratio = curr_action_probs / (b_old_probs + 1e-10)

            surr1 = ratio * b_advantages
            surr2 = torch.clamp(ratio, 1 - self.ppo_clip_epsilon, 1 + self.ppo_clip_epsilon) * b_advantages
            policy_loss = -torch.min(surr1, surr2).mean() + policy_l2

            curr_values, value_l2 = self.ppo_value(b_states)
            value_loss = nn.MSELoss()(curr_values, b_returns) + value_l2

            total_loss = policy_loss + self.ppo_lambda * value_loss
            self.ppo_policy_optimizer.zero_grad()
            self.ppo_value_optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.ppo_policy.parameters(), max_norm=1.0)
            torch.nn.utils.clip_grad_norm_(self.ppo_value.parameters(), max_norm=1.0)
            self.ppo_policy_optimizer.step()
            self.ppo_value_optimizer.step()

        self.ppo_old_policy.load_state_dict(self.ppo_policy.state_dict())
        self.ppo_buffer.clear()