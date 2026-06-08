import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
import collections
import random

# 经验回放池（复用原结构）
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


# Q 网络（用于 DDQN）
class QNet(nn.Module):
    def __init__(self, n_states, n_hiddens, n_actions):
        super(QNet, self).__init__()
        self.fc1 = nn.Linear(n_states, n_hiddens)
        self.fc2 = nn.Linear(n_hiddens, n_actions)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x


# DDQN 核心类
class DDQN:
    def __init__(self, n_states, n_hiddens, n_actions,
                 lr, gamma, epsilon, epsilon_min, epsilon_decay,
                 target_update, device):
        self.n_actions = n_actions
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.target_update = target_update
        self.device = device
        self.update_cnt = 0

        # 评估网络和目标网络
        self.q_eval = QNet(n_states, n_hiddens, n_actions).to(device)
        self.q_target = QNet(n_states, n_hiddens, n_actions).to(device)
        self.optimizer = torch.optim.Adam(self.q_eval.parameters(), lr=lr)

        # 初始时目标网络与评估网络同步
        self.q_target.load_state_dict(self.q_eval.state_dict())

    def take_action(self, state):
        # epsilon-greedy 策略
        if np.random.random() < self.epsilon:
            action = np.random.randint(self.n_actions)
        else:
            state = torch.tensor(state[np.newaxis, :], dtype=torch.float).to(self.device)
            actions_value = self.q_eval(state)
            action = torch.argmax(actions_value, dim=1).item()
        return action

    def update(self, transition_dict):
        states = torch.tensor(transition_dict['states'], dtype=torch.float).to(self.device)
        actions = torch.tensor(transition_dict['actions']).view(-1, 1).to(self.device)
        rewards = torch.tensor(transition_dict['rewards'], dtype=torch.float).view(-1, 1).to(self.device)
        next_states = torch.tensor(transition_dict['next_states'], dtype=torch.float).to(self.device)
        dones = torch.tensor(transition_dict['dones'], dtype=torch.float).view(-1, 1).to(self.device)

        # DDQN: 用 eval 网络选择最优动作，用 target 网络计算 Q 值
        q_eval = self.q_eval(states).gather(1, actions)
        with torch.no_grad():
            # 选择动作: 使用 eval 网络
            next_actions = self.q_eval(next_states).argmax(dim=1, keepdim=True)
            # 计算目标值: 使用 target 网络
            q_next = self.q_target(next_states).gather(1, next_actions)
            q_target = rewards + self.gamma * q_next * (1 - dones)

        loss = F.mse_loss(q_eval, q_target)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # 更新 epsilon（衰减）
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

        # 延迟更新目标网络
        self.update_cnt += 1
        if self.update_cnt % self.target_update == 0:
            self.q_target.load_state_dict(self.q_eval.state_dict())

    def save_model(self, path="ddqn_trained_model.pth"):
        torch.save({
            'q_eval': self.q_eval.state_dict(),
            'q_target': self.q_target.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
        }, path)

    def load_model(self, path="ddqn_trained_model.pth"):
        checkpoint = torch.load(path, map_location=self.device)
        self.q_eval.load_state_dict(checkpoint['q_eval'])
        self.q_target.load_state_dict(checkpoint['q_target'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.epsilon = checkpoint.get('epsilon', self.epsilon_min)