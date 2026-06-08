#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""

干扰类型（固定轮次触发，间隔20轮）：
    1. 高强度信道噪声（SNR突降至5dB）：第30-49轮
    2. 突发性UAV故障（每轮15% UAV失效）：第70-89轮
    3. 城市峡谷效应（随机屏蔽区导致失联）：第110-129轮
    4. 传感器规模突然增多（100→200）：第150-169轮
"""

import os
import sys
import time
import random
import warnings
from collections import defaultdict, OrderedDict

import numpy as np
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm
from sklearn.cluster import AgglomerativeClustering, DBSCAN
from sklearn.neighbors import KernelDensity

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms

warnings.filterwarnings('ignore')


# ==================== 全局配置 ====================
class Config:
    # 网络规模
    UAV_NUM = 20
    SENSOR_NUM = 100  # 基础传感器数量
    SENSOR_NUM_INCREASED = 200  # 增加后的传感器数量
    CLUSTER_NUM = 5

    # 训练参数
    EPOCHS = 200  # 改为200轮
    BASE_LOCAL_ITERS = 5
    BATCH_SIZE = 64
    LEARNING_RATE = 0.001
    MODEL_SIZE = 448 * 1024  # 448KB (模型参数量，用于通信)

    # 数据量放大因子
    DATA_SCALE = 50

    # 多源任务调度（论文3.1.1）
    EXECUTION_PERIOD = 500
    COLLECT_SHORTAGE_THRESHOLD = 0.8
    COLLECT_EXCESS_THRESHOLD = 1.2
    ADJUST_FACTOR = 0.2

    # 通信参数 (通用)
    CARRIER_FREQ = 2e9  # 载频 2GHz
    LIGHT_SPEED = 3e8
    NOISE_POWER_DENSITY = 1e-20  # 噪声功率谱密度 N0 = -174 dBm/Hz ≈ 1e-20 W/Hz
    # D2D 通信参数
    BANDWIDTH_D2D = 10e6  # D2D 带宽 10 MHz
    TX_POWER_D2D = 0.1  # UAV D2D 发射功率 0.1 W
    # 基站通信参数
    BANDWIDTH_BS = 20e6  # 基站带宽 20 MHz
    TX_POWER_BS = 1.0  # UAV 向基站发射功率 1 W
    # 基站位置 (假设位于原点)
    BS_POS = np.array([0.0, 0.0])

    # 飞行参数
    UAV_SPEED = 10.0  # 飞行速度 v_U (m/s)
    MOVE_POWER = 100.0  # 移动功率常数 p_move (W)

    # 传感器参数
    SENSOR_TX_POWER = 0.1  # 传感器发射功率 (W)
    SENSOR_DATA_RATE = 1e6  # 传感器传输速率 (bps) 简化
    SAMPLE_BITS = 784 * 8  # 每个样本比特数 (MNIST图像 784像素 × 8位)

    # CPU 参数
    CPU_FREQ = 1e9  # UAV CPU 频率 f_i (Hz)
    CYCLES_PER_SAMPLE = 20  # 每样本所需CPU周期数 C_ci
    CHIP_CAPACITANCE = 1e-27  # 芯片有效开关电容 η (J·s²)

    # 动态拓扑（城市峡谷效应）
    VEHICLE_SPEED_MIN = 20
    VEHICLE_SPEED_MAX = 30
    UAV_MOVE_STEP = 2
    UAV_POS_RANGE = 20  # 范围20米
    UAV_HEIGHT = 100

    # 缓存参数
    CACHE_SIZE = 50
    # 优先级评分权重（论文公式4.7）
    ALPHA = 0.4  # AoI权重
    BETA = 0.4  # 梯度贡献度权重
    GAMMA = 0.2  # 传输频率权重
    # 聚合流程参数（论文公式4.9, 4.11）
    ETA = 0.6  # 通信质量与模型贡献平衡系数
    PSI = 0.7  # 本地模型与缓存数据平衡系数

    # 传感器数据生成参数
    DATA_GEN_INTERVAL = 1.0
    COLLECT_PROB = 0.8
    FEDASYNC_COLLECT_MULTIPLIER = 2

    # D2D剪枝阈值（动态变化）
    SNR_THRESHOLD_DEFAULT = 20.0  # 默认20dB
    SNR_THRESHOLD_LOW = 5.0  # 低SNR值（高强度噪声）

    # 过拟合/欠拟合判定阈值（论文公式4.4-4.6）
    ERROR_MAX = 1.0
    UNDER_MIN = 0.98
    OVER_MAX = 0.02

    # 强制剪枝开关（用于调试）
    ENFORCE_PRUNE = True

    # 固定随机种子
    SEED = 123

    # 设备
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # ========== 实验五新增参数（固定轮次事件）==========
    # 突发故障概率（每轮15%的UAV故障）
    FAILURE_PROB = 0.15
    # 故障持续时间范围（轮数）
    FAILURE_DURATION_MIN = 1
    FAILURE_DURATION_MAX = 5
    # Non-IID程度加剧：每个客户端包含的类别数（原为4，现改为2）
    NONIID_CLASSES = 2

    # 事件轮次配置（开始和结束轮次，含头含尾）
    EVENT_NOISE_START = 30
    EVENT_NOISE_END = 49
    EVENT_FAILURE_START = 70
    EVENT_FAILURE_END = 89
    EVENT_CANYON_START = 110
    EVENT_CANYON_END = 129
    EVENT_SENSOR_START = 150
    EVENT_SENSOR_END = 169

    @staticmethod
    def get_max_distance(snr_threshold=None):
        if snr_threshold is None:
            snr_threshold = Config.SNR_THRESHOLD_DEFAULT
        low, high = 1.0, 100.0
        for _ in range(50):
            mid = (low + high) / 2
            if snr_from_distance_db(mid) >= snr_threshold:
                low = mid
            else:
                high = mid
        return low


# ==================== 辅助函数 ====================
def normalize_data(data):
    data = data / 255.0
    mean = 0.1307
    std = 0.3081
    return (data - mean) / std


def create_non_iid_data(train_data, train_labels, num_clients, samples_per_client=500):
    """
    使用Config.NONIID_CLASSES控制每个客户端包含的类别数，加剧Non-IID
    """
    client_indices = [[] for _ in range(num_clients)]
    for cid in range(num_clients):
        classes = np.random.choice(10, Config.NONIID_CLASSES, replace=False)
        for cls in classes:
            idx = np.where(train_labels == cls)[0]
            if len(idx) > samples_per_client // Config.NONIID_CLASSES:
                idx = np.random.choice(idx, samples_per_client // Config.NONIID_CLASSES, replace=False)
            client_indices[cid].extend(idx.tolist())
        if len(client_indices[cid]) < samples_per_client:
            extra = np.random.choice(len(train_data),
                                     samples_per_client - len(client_indices[cid]),
                                     replace=False)
            client_indices[cid].extend(extra.tolist())
    return client_indices


def snr_from_distance_db(d):
    pl_db = 20 * np.log10(4 * np.pi * Config.CARRIER_FREQ * d / Config.LIGHT_SPEED) + 1
    pl_linear = 10 ** (pl_db / 10)
    rx_power = Config.TX_POWER_D2D / pl_linear
    noise_power = Config.NOISE_POWER_DENSITY * Config.BANDWIDTH_D2D
    snr_linear = rx_power / noise_power
    return 10 * np.log10(snr_linear)


def snr_linear_from_distance(d, tx_power, bandwidth):
    pl_db = 20 * np.log10(4 * np.pi * Config.CARRIER_FREQ * d / Config.LIGHT_SPEED) + 1
    pl_linear = 10 ** (pl_db / 10)
    rx_power = tx_power / pl_linear
    noise_power = Config.NOISE_POWER_DENSITY * bandwidth
    return rx_power / (noise_power + 1e-12)


def channel_gain(d):
    return (Config.LIGHT_SPEED / (4 * np.pi * Config.CARRIER_FREQ * d)) ** 2


# ==================== D2D剪枝器 ====================
class D2DPruner:
    def __init__(self, snr_threshold=20, under_min=0.98, over_max=0.02, error_max=0.3):
        self.snr_threshold = snr_threshold
        self.under_min = under_min
        self.over_max = over_max
        self.error_max = error_max

    def set_threshold(self, snr_threshold):
        self.snr_threshold = snr_threshold

    def prune_links(self, uav_positions, train_losses, cv_losses):
        n = len(uav_positions)
        link_matrix = np.zeros((n, n), dtype=int)
        snr_db_matrix = self.calc_snr_db(uav_positions)

        fit_status = []
        for i in range(n):
            if i >= len(train_losses) or i >= len(cv_losses):
                fit_status.append(0)
                continue
            train_err = train_losses[i]
            cv_err = cv_losses[i]

            if cv_err >= self.error_max:
                if abs(cv_err - train_err) < 0.01 and train_err > 0.2:
                    fit_status.append(1)
                elif train_err < cv_err * 0.5:
                    fit_status.append(2)
                else:
                    fit_status.append(0)
            else:
                fit_status.append(0)

        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                if snr_db_matrix[i, j] >= self.snr_threshold and fit_status[i] == 0 and fit_status[j] == 0:
                    link_matrix[i, j] = 1
        return link_matrix

    def calc_snr_db(self, uav_positions):
        n = len(uav_positions)
        snr = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                if i != j:
                    d = np.linalg.norm(uav_positions[i, :2] - uav_positions[j, :2])
                    snr[i, j] = snr_from_distance_db(d)
        return snr


# ==================== 缓存策略 ====================
class LRUCache:
    def __init__(self, capacity=50):
        self.capacity = capacity
        self.cache = OrderedDict()
        self.hit = 0
        self.miss = 0

    def add(self, key, data):
        if len(self.cache) >= self.capacity:
            self.cache.popitem(last=False)
        self.cache[key] = data
        self.cache.move_to_end(key)

    def get(self, key):
        if key in self.cache:
            self.hit += 1
            self.cache.move_to_end(key)
            return self.cache[key]
        else:
            self.miss += 1
            return None

    def get_latest(self):
        if not self.cache:
            self.miss += 1
            return None
        key = next(reversed(self.cache))
        self.hit += 1
        return self.cache[key]

    def hit_rate(self):
        total = self.hit + self.miss
        return self.hit / total if total > 0 else 0.0

    def utilization(self):
        return len(self.cache) / self.capacity


class DynamicPriorityCache:
    def __init__(self, capacity=50):
        self.capacity = capacity
        self.cache = {}
        self.hit = 0
        self.miss = 0
        self.total_data_size = 0
        self.cached_data_size = 0
        self.snr_avg = 0.0
        self.coop_state = 0
        self.error = 0.0

    def add(self, key, data, aoi, grad_contrib, freq, data_type='model', metadata=None):
        priority = Config.ALPHA * aoi + Config.BETA * grad_contrib + Config.GAMMA * freq
        if len(self.cache) >= self.capacity:
            min_key = min(self.cache.keys(), key=lambda k: self.cache[k][1])
            del self.cache[min_key]
            self.cached_data_size = len(self.cache)
        self.cache[key] = (data, priority, time.time(), 0, data_type, metadata or {})
        self.cached_data_size = len(self.cache)

    def get(self, key):
        if key in self.cache:
            self.hit += 1
            data, priority, ts, usage, dtype, meta = self.cache[key]
            self.cache[key] = (data, priority, ts, usage + 1, dtype, meta)
            return data
        else:
            self.miss += 1
            return None

    def get_highest_priority(self, data_type=None):
        if not self.cache:
            self.miss += 1
            return None
        candidates = self.cache.items()
        if data_type is not None:
            candidates = [(k, v) for k, v in candidates if v[4] == data_type]
        if not candidates:
            self.miss += 1
            return None
        sorted_items = sorted(candidates, key=lambda x: x[1][1], reverse=True)
        best_key, best_val = sorted_items[0]
        self.hit += 1
        data = best_val[0]
        self.cache[best_key] = (data, best_val[1], best_val[2], best_val[3] + 1, best_val[4], best_val[5])
        return data

    def get_gradient_diff(self, source_uid):
        for key, val in self.cache.items():
            if 'grad_diff' in key and f'from_{source_uid}' in key:
                self.hit += 1
                data = val[0]
                self.cache[key] = (data, val[1], val[2], val[3] + 1, val[4], val[5])
                return data, val[1]
        self.miss += 1
        return None

    def get_state(self):
        return {
            'cache_util': self.utilization(),
            'total_data': self.total_data_size,
            'cached_data': self.cached_data_size,
            'snr_avg': self.snr_avg,
            'coop_state': self.coop_state,
            'error': self.error
        }

    def apply_action(self, action):
        if action == 1:
            pass
        elif action == 2:
            self.coop_state = 1
        else:
            self.coop_state = 0
        return self.get_state()

    def hit_rate(self):
        total = self.hit + self.miss
        return self.hit / total if total > 0 else 0.0

    def utilization(self):
        return len(self.cache) / self.capacity


# ==================== 神经网络模型 ====================
class SimpleMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 256)
        self.bn1 = nn.BatchNorm1d(256)
        self.fc2 = nn.Linear(256, 10)

    def forward(self, x):
        x = x.view(-1, 784)
        x = F.relu(self.bn1(self.fc1(x)))
        return self.fc2(x)


# ==================== 能耗计算器 ====================
class EnergyCalc:
    @staticmethod
    def flight(distance):
        return Config.MOVE_POWER * (distance / Config.UAV_SPEED)

    @staticmethod
    def collection(samples):
        time_per_sample = Config.SAMPLE_BITS / Config.SENSOR_DATA_RATE
        return Config.SENSOR_TX_POWER * time_per_sample * samples

    @staticmethod
    def computation(samples, local_iters):
        return Config.CHIP_CAPACITANCE * local_iters * Config.CYCLES_PER_SAMPLE * samples * (Config.CPU_FREQ ** 2)

    @staticmethod
    def d2d_communication(data_bits, distance):
        snr_lin = snr_linear_from_distance(distance, Config.TX_POWER_D2D, Config.BANDWIDTH_D2D)
        rate = Config.BANDWIDTH_D2D * np.log2(1 + snr_lin)
        time = data_bits / rate if rate > 0 else float('inf')
        return Config.TX_POWER_D2D * time

    @staticmethod
    def bs_communication(data_bits, distance_to_bs):
        G = channel_gain(distance_to_bs)
        rx_power = Config.TX_POWER_BS * G
        noise_power = Config.NOISE_POWER_DENSITY * Config.BANDWIDTH_BS
        snr_lin = rx_power / noise_power
        rate = Config.BANDWIDTH_BS * np.log2(1 + snr_lin)
        time = data_bits / rate if rate > 0 else float('inf')
        return Config.TX_POWER_BS * time


# ==================== 传感器数据模拟 ====================
class SensorDataGenerator:
    def __init__(self, num_sensors):
        self.num_sensors = num_sensors
        self.last_generation = np.zeros(num_sensors)

    def generate_data(self, current_time):
        data_ids = list(range(self.num_sensors))
        timestamps = current_time - np.random.uniform(1, 5, self.num_sensors)
        self.last_generation = timestamps.copy()
        return data_ids, timestamps


# ==================== 归一化器 ====================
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
        if self.count == 0:
            self.mean = batch_mean
            self.var = batch_var
        else:
            self.mean = (self.count * self.mean + batch_count * batch_mean) / (self.count + batch_count)
            self.var = (self.count * self.var + batch_count * batch_var) / (self.count + batch_count)
        self.count += batch_count

    def normalize(self, data):
        return (data - self.mean) / np.sqrt(self.var + self.eps)


# ==================== 强化学习网络 ====================
class SACPolicy(nn.Module):
    def __init__(self, state_dim=6, action_dim=2, hidden_dim=128, l2_reg=1e-5):
        super().__init__()
        self.l2_reg = l2_reg
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)
        self.mu = nn.Linear(hidden_dim, action_dim)
        self.log_std = nn.Linear(hidden_dim, action_dim)
        nn.init.orthogonal_(self.fc1.weight, gain=np.sqrt(2))
        nn.init.orthogonal_(self.fc2.weight, gain=np.sqrt(2))
        nn.init.orthogonal_(self.mu.weight, gain=0.01)
        nn.init.orthogonal_(self.log_std.weight, gain=0.01)

    def forward(self, x):
        if x.dim() == 1:
            x = x.unsqueeze(0)
        x = torch.relu(self.ln1(self.fc1(x)))
        x = torch.relu(self.ln2(self.fc2(x)))
        mu = self.mu(x)
        log_std = self.log_std(x).clamp(-20, 2)
        l2_loss = sum(torch.norm(p, p=2) for p in self.parameters()) * self.l2_reg
        return mu, log_std, l2_loss


class SACQNetwork(nn.Module):
    def __init__(self, state_dim=6, action_dim=2, hidden_dim=128, l2_reg=1e-5):
        super().__init__()
        self.l2_reg = l2_reg
        self.fc1 = nn.Linear(state_dim + action_dim, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, 1)
        nn.init.orthogonal_(self.fc1.weight, gain=np.sqrt(2))
        nn.init.orthogonal_(self.fc2.weight, gain=np.sqrt(2))
        nn.init.orthogonal_(self.fc3.weight, gain=0.01)

    def forward(self, x, a):
        x = torch.cat([x, a], dim=1)
        if x.dim() == 1:
            x = x.unsqueeze(0)
        x = torch.relu(self.ln1(self.fc1(x)))
        x = torch.relu(self.ln2(self.fc2(x)))
        q_val = self.fc3(x)
        l2_loss = sum(torch.norm(p, p=2) for p in self.parameters()) * self.l2_reg
        return q_val, l2_loss


class PPOPolicy(nn.Module):
    def __init__(self, state_dim=6, action_dim=3, hidden_dim=128, l2_reg=1e-5):
        super().__init__()
        self.l2_reg = l2_reg
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, action_dim)
        nn.init.orthogonal_(self.fc1.weight, gain=np.sqrt(2))
        nn.init.orthogonal_(self.fc2.weight, gain=np.sqrt(2))
        nn.init.orthogonal_(self.fc3.weight, gain=0.01)

    def forward(self, x):
        if x.dim() == 1:
            x = x.unsqueeze(0)
        x = torch.relu(self.ln1(self.fc1(x)))
        x = torch.relu(self.ln2(self.fc2(x)))
        logits = self.fc3(x)
        prob = torch.softmax(logits, dim=-1)
        l2_loss = sum(torch.norm(p, p=2) for p in self.parameters()) * self.l2_reg
        return prob, l2_loss


class PPOValueNetwork(nn.Module):
    def __init__(self, state_dim=6, hidden_dim=128, l2_reg=1e-5):
        super().__init__()
        self.l2_reg = l2_reg
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, 1)
        nn.init.orthogonal_(self.fc1.weight, gain=np.sqrt(2))
        nn.init.orthogonal_(self.fc2.weight, gain=np.sqrt(2))
        nn.init.orthogonal_(self.fc3.weight, gain=0.01)

    def forward(self, x):
        if x.dim() == 1:
            x = x.unsqueeze(0)
        x = torch.relu(self.ln1(self.fc1(x)))
        x = torch.relu(self.ln2(self.fc2(x)))
        value = self.fc3(x)
        l2_loss = sum(torch.norm(p, p=2) for p in self.parameters()) * self.l2_reg
        return value, l2_loss


# ==================== SAC-PPO联合优化器 ====================
class SACPPOOptimizer:
    def __init__(self, state_dim=6):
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

        self.state_normalizer = Normalizer(state_dim)
        self.sac_reward_normalizer = Normalizer(1)
        self.ppo_reward_normalizer = Normalizer(1)

        self.sac_policy = SACPolicy(state_dim, self.sac_action_dim, self.hidden_dim, self.l2_reg).to(Config.DEVICE)
        self.sac_q1 = SACQNetwork(state_dim, self.sac_action_dim, self.hidden_dim, self.l2_reg).to(Config.DEVICE)
        self.sac_q2 = SACQNetwork(state_dim, self.sac_action_dim, self.hidden_dim, self.l2_reg).to(Config.DEVICE)
        self.sac_q1_target = SACQNetwork(state_dim, self.sac_action_dim, self.hidden_dim, self.l2_reg).to(Config.DEVICE)
        self.sac_q2_target = SACQNetwork(state_dim, self.sac_action_dim, self.hidden_dim, self.l2_reg).to(Config.DEVICE)
        self.sac_q1_target.load_state_dict(self.sac_q1.state_dict())
        self.sac_q2_target.load_state_dict(self.sac_q2.state_dict())

        self.log_alpha = torch.tensor(np.log(0.2), requires_grad=True, device=Config.DEVICE)
        self.alpha_optimizer = optim.Adam([self.log_alpha], lr=1e-5)

        self.ppo_policy = PPOPolicy(state_dim, self.ppo_action_dim, self.hidden_dim, self.l2_reg).to(Config.DEVICE)
        self.ppo_value = PPOValueNetwork(state_dim, self.hidden_dim, self.l2_reg).to(Config.DEVICE)
        self.ppo_old_policy = PPOPolicy(state_dim, self.ppo_action_dim, self.hidden_dim, self.l2_reg).to(Config.DEVICE)
        self.ppo_old_policy.load_state_dict(self.ppo_policy.state_dict())

        self.sac_optimizer = optim.Adam(
            list(self.sac_policy.parameters()) + list(self.sac_q1.parameters()) + list(self.sac_q2.parameters()),
            lr=1e-4, weight_decay=0.0
        )
        self.ppo_policy_optimizer = optim.Adam(self.ppo_policy.parameters(), lr=1e-4)
        self.ppo_value_optimizer = optim.Adam(self.ppo_value.parameters(), lr=1e-4)

        self.sac_buffer = []
        self.ppo_buffer = []
        self.max_buffer_size = 2000

    def sac_select_action(self, state):
        normalized_state = self.state_normalizer.normalize(state)
        if np.any(np.isnan(normalized_state)):
            normalized_state = np.zeros_like(normalized_state)
        state_tensor = torch.FloatTensor(normalized_state).to(Config.DEVICE).unsqueeze(0)
        self.sac_policy.eval()
        with torch.no_grad():
            mu, log_std, _ = self.sac_policy(state_tensor)
            if torch.isnan(mu).any() or torch.isnan(log_std).any():
                mu = torch.zeros_like(mu)
                log_std = torch.ones_like(log_std) * -5
            std = log_std.exp()
            normal = torch.distributions.Normal(mu, std)
            x_t = normal.rsample()
            action = torch.tanh(x_t)
        self.sac_policy.train()
        return action.detach().cpu().numpy()[0]

    def calc_sac_reward(self, aoi, energy, data_size, cache_util):
        aoi = np.clip(aoi, 0, 50)
        energy = np.clip(energy, 0, 5000)
        data_size = np.clip(data_size, 0, 1000)
        cache_util = np.clip(cache_util, 0, 1)
        gaoi = aoi / 10.0
        e_tot = energy / 1000.0
        i_col = np.log1p(data_size) / 10.0
        d_col = data_size / 1000.0
        c_s = np.abs(cache_util - 0.7)
        reward = - (0.3 * gaoi + 0.2 * e_tot) + 0.2 * i_col + 0.2 * d_col - 0.1 * c_s
        reward = np.clip(reward, -10, 10)
        self.sac_reward_normalizer.update(np.array([reward]))
        return self.sac_reward_normalizer.normalize(np.array([reward]))[0]

    def update_sac(self):
        if len(self.sac_buffer) < Config.BATCH_SIZE:
            return
        if len(self.sac_buffer) > self.max_buffer_size:
            self.sac_buffer = self.sac_buffer[-self.max_buffer_size:]

        batch = np.random.choice(len(self.sac_buffer), Config.BATCH_SIZE, replace=False)
        states = np.array([self.sac_buffer[i][0] for i in batch])
        actions = np.array([self.sac_buffer[i][1] for i in batch])
        rewards = np.array([self.sac_buffer[i][2] for i in batch])
        next_states = np.array([self.sac_buffer[i][3] for i in batch])

        normalized_states = self.state_normalizer.normalize(states)
        normalized_next_states = self.state_normalizer.normalize(next_states)
        normalized_rewards = rewards.reshape(-1, 1)

        states_tensor = torch.FloatTensor(normalized_states).to(Config.DEVICE)
        actions_tensor = torch.FloatTensor(actions).to(Config.DEVICE)
        rewards_tensor = torch.FloatTensor(normalized_rewards).to(Config.DEVICE)
        next_states_tensor = torch.FloatTensor(normalized_next_states).to(Config.DEVICE)

        alpha = self.log_alpha.exp()

        with torch.no_grad():
            next_mu, next_log_std, _ = self.sac_policy(next_states_tensor)
            if torch.isnan(next_mu).any():
                next_mu = torch.zeros_like(next_mu)
                next_log_std = torch.ones_like(next_log_std) * -5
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
        if torch.isnan(mu).any():
            mu = torch.zeros_like(mu)
            log_std = torch.ones_like(log_std) * -5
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

    def ppo_select_action(self, state):
        normalized_state = self.state_normalizer.normalize(state)
        if np.any(np.isnan(normalized_state)):
            normalized_state = np.zeros_like(normalized_state)
        state_tensor = torch.FloatTensor(normalized_state).to(Config.DEVICE).unsqueeze(0)
        self.ppo_policy.eval()
        with torch.no_grad():
            prob, _ = self.ppo_policy(state_tensor)
            if torch.isnan(prob).any():
                prob = torch.ones_like(prob) / prob.shape[-1]
            dist = torch.distributions.Categorical(prob)
            action = dist.sample().item()
            action_prob = prob[0][action].item()
        self.ppo_policy.train()
        return action, action_prob

    def calc_ppo_reward(self, cache_util, valid_cache_num, total_data, cached_data):
        cache_util = np.clip(cache_util, 0, 1)
        total_data = np.clip(total_data, 0, 1000)
        cached_data = np.clip(cached_data, 0, 500)
        edv = total_data * (1 if valid_cache_num > 0 else 0) + cached_data * (valid_cache_num / Config.CACHE_SIZE)
        eta_cac = cache_util
        reward = 0.6 * edv + 0.4 * eta_cac
        reward = np.clip(reward, -10, 10)
        self.ppo_reward_normalizer.update(np.array([reward]))
        return self.ppo_reward_normalizer.normalize(np.array([reward]))[0]

    def compute_gae(self, rewards, next_states, dones):
        advantages = []
        advantage = 0.0
        next_value = 0.0

        normalized_next_states = self.state_normalizer.normalize(next_states)
        next_state_tensors = torch.FloatTensor(normalized_next_states).to(Config.DEVICE)
        with torch.no_grad():
            next_values, _ = self.ppo_value(next_state_tensors)
            next_values = next_values.cpu().numpy().squeeze()

        for t in reversed(range(len(rewards))):
            if t < len(next_values):
                next_value = next_values[t]
            state = self.state_normalizer.normalize(next_states[t])
            state_tensor = torch.FloatTensor(state).to(Config.DEVICE).unsqueeze(0)
            current_value, _ = self.ppo_value(state_tensor)
            current_value = current_value.item()
            delta = rewards[t] + self.gamma * next_value * (1 - dones[t]) - current_value
            advantage = delta + self.gamma * self.ppo_lambda * advantage
            advantages.insert(0, advantage)

        advantages = np.array(advantages)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        returns = advantages + np.array([
            self.ppo_value(torch.FloatTensor(self.state_normalizer.normalize(s)).to(Config.DEVICE).unsqueeze(0))[
                0].item()
            for s in next_states[:len(rewards)]
        ])
        return advantages, returns

    def update_ppo(self):
        if len(self.ppo_buffer) < Config.BATCH_SIZE:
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
        states_tensor = torch.FloatTensor(normalized_states).to(Config.DEVICE)
        actions_tensor = torch.LongTensor(actions).to(Config.DEVICE)
        old_probs_tensor = torch.FloatTensor(old_probs).unsqueeze(1).to(Config.DEVICE)
        advantages_tensor = torch.FloatTensor(advantages).unsqueeze(1).to(Config.DEVICE)
        returns_tensor = torch.FloatTensor(returns).unsqueeze(1).to(Config.DEVICE)

        for _ in range(5):
            batch_idx = np.random.choice(len(states_tensor), Config.BATCH_SIZE, replace=False)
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

    def store_sac_experience(self, state, action, reward, next_state):
        self.sac_buffer.append((state, action, reward, next_state))

    def store_ppo_experience(self, state, action, prob, reward, next_state):
        self.ppo_buffer.append((state, action, prob, reward, next_state))


# ==================== 联邦学习基类 ====================
class FedBase:
    def __init__(self, name):
        self.name = name
        self.global_model = SimpleMLP().to(Config.DEVICE)
        self.local_models = [SimpleMLP().to(Config.DEVICE) for _ in range(Config.UAV_NUM)]
        self.base_optimizers = [optim.SGD(m.parameters(), lr=Config.LEARNING_RATE, momentum=0.9)
                                for m in self.local_models]

        self.client_indices = None
        self.train_data = None
        self.train_labels = None
        self.data_loaders = [None] * Config.UAV_NUM
        self.criterion = nn.CrossEntropyLoss()
        self.metrics = defaultdict(list)

        # 多源任务调度
        self.prev_samples = np.zeros(Config.UAV_NUM)
        self.local_iters = np.ones(Config.UAV_NUM, dtype=int) * Config.BASE_LOCAL_ITERS
        self.collect_multipliers = np.ones(Config.UAV_NUM)

        # 记录上一轮位置用于飞行能耗
        self.prev_positions = None

    def set_data(self, client_indices, train_data, train_labels):
        self.client_indices = client_indices
        self.train_data = train_data
        self.train_labels = train_labels

    def get_loader(self, uid):
        if self.data_loaders[uid] is not None:
            return self.data_loaders[uid]
        indices = self.client_indices[uid]
        if len(indices) == 0:
            dummy_x = torch.zeros((1, 784))
            dummy_y = torch.zeros(1, dtype=torch.long)
            loader = DataLoader(TensorDataset(dummy_x, dummy_y), batch_size=1)
            self.data_loaders[uid] = loader
            return loader
        data = self.train_data[indices]
        labels = self.train_labels[indices]
        data = normalize_data(data)
        data_t = torch.from_numpy(data).float()
        label_t = torch.from_numpy(labels).long()
        ds = TensorDataset(data_t, label_t)
        loader = DataLoader(ds, batch_size=Config.BATCH_SIZE, shuffle=True)
        self.data_loaders[uid] = loader
        return loader

    def update_scheduling(self, epoch):
        if epoch == 0:
            return
        avg_samples = np.mean(self.prev_samples[self.prev_samples > 0]) if np.any(self.prev_samples > 0) else 1
        for uid in range(Config.UAV_NUM):
            if self.prev_samples[uid] == 0:
                continue
            ratio = self.prev_samples[uid] / avg_samples
            if ratio < Config.COLLECT_SHORTAGE_THRESHOLD:
                self.local_iters[uid] = max(1, int(Config.BASE_LOCAL_ITERS * (1 - Config.ADJUST_FACTOR)))
                self.collect_multipliers[uid] = min(3.0, 1.0 + Config.ADJUST_FACTOR)
            elif ratio > Config.COLLECT_EXCESS_THRESHOLD:
                self.local_iters[uid] = min(10, int(Config.BASE_LOCAL_ITERS * (1 + Config.ADJUST_FACTOR)))
                self.collect_multipliers[uid] = max(0.5, 1.0 - Config.ADJUST_FACTOR)
            else:
                self.local_iters[uid] = Config.BASE_LOCAL_ITERS
                self.collect_multipliers[uid] = 1.0

    def local_train(self, uid, global_sd):
        model = self.local_models[uid]
        before_sd = {k: v.clone() for k, v in model.state_dict().items()}
        model.load_state_dict(global_sd)
        model.train()
        loader = self.get_loader(uid)
        if len(self.client_indices[uid]) == 0:
            after_sd = {k: v.cpu().detach() for k, v in model.state_dict().items()}
            return after_sd, 0.0, 0.0

        opt = self.base_optimizers[uid]
        losses = []
        iters = self.local_iters[uid] if hasattr(self, 'local_iters') else Config.BASE_LOCAL_ITERS
        for _ in range(iters):
            for x, y in loader:
                x, y = x.to(Config.DEVICE), y.to(Config.DEVICE)
                opt.zero_grad()
                loss = self.criterion(model(x), y)
                loss.backward()
                opt.step()
                losses.append(loss.item())
        avg_loss = np.mean(losses) if losses else 0.0
        after_sd = {k: v.cpu().detach() for k, v in model.state_dict().items()}

        grad_contrib = 0.0
        for key in before_sd.keys():
            if torch.is_floating_point(before_sd[key]):
                diff = before_sd[key] - after_sd[key]
                grad_contrib += torch.norm(diff).item()
        return after_sd, avg_loss, grad_contrib

    def evaluate(self, test_loader):
        self.global_model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(Config.DEVICE), y.to(Config.DEVICE)
                output = self.global_model(x)
                pred = output.argmax(1)
                correct += (pred == y).sum().item()
                total += y.size(0)
        return correct / total

    def global_aggregate(self, cluster_agg_params_list):
        if not cluster_agg_params_list:
            return self.global_model.state_dict()
        C_g = len(cluster_agg_params_list)
        new_params = {}
        global_sd = self.global_model.state_dict()
        for key in global_sd.keys():
            if not torch.is_floating_point(global_sd[key]):
                new_params[key] = global_sd[key].clone()
                continue
            stacked = torch.stack([cp[key] for cp in cluster_agg_params_list if key in cp])
            mean_cluster = stacked.mean(dim=0)
            new_params[key] = (1 - 1.0 / C_g) * global_sd[key].cpu() + (1.0 / C_g) * mean_cluster
        return new_params

    def record(self, epoch, acc, energy, total_aoi, avg_aoi,
               cache_metric, interrupts, samples, comm_cost, recovered=0):
        self.metrics['epoch'].append(epoch)
        self.metrics['acc'].append(acc)
        self.metrics['energy'].append(energy)
        self.metrics['total_aoi'].append(total_aoi)
        self.metrics['avg_aoi'].append(avg_aoi)
        self.metrics['cache_metric'].append(cache_metric)
        self.metrics['interrupt'].append(interrupts)
        self.metrics['samples'].append(samples)
        self.metrics['comm_cost'].append(comm_cost)
        self.metrics['recovered'].append(recovered)


# ==================== 对比方法 ====================

# ---------- 1. FedAsync ----------
class FedAsync(FedBase):
    def __init__(self):
        super().__init__('FedAsync')
        self.total_samples_seen = 0

    def run_round(self, epoch, uav_positions, disconnected, sensor_data):
        available = [i for i in range(Config.UAV_NUM) if i not in disconnected]
        if not available:
            return 0, 0, 0, 0

        self.update_scheduling(epoch)

        # 计算飞行能耗
        flight_energy = 0.0
        if self.prev_positions is not None:
            for i in range(Config.UAV_NUM):
                if i in disconnected:
                    continue
                dist = np.linalg.norm(uav_positions[i, :2] - self.prev_positions[i, :2])
                flight_energy += EnergyCalc.flight(dist)
        self.prev_positions = uav_positions.copy()

        chosen = available  # 所有可用UAV参与

        total_energy = flight_energy
        total_samples = 0
        total_aoi = 0.0
        round_samples_raw = 0

        for uid in chosen:
            multiplier = Config.FEDASYNC_COLLECT_MULTIPLIER * self.collect_multipliers[uid]
            collected_raw = 0
            if uid in sensor_data:
                for gen_time, _ in sensor_data[uid]:
                    for _ in range(int(multiplier)):
                        aoi = epoch * Config.DATA_GEN_INTERVAL - gen_time
                        total_aoi += aoi * Config.DATA_SCALE
                        total_samples += Config.DATA_SCALE
                        collected_raw += 1
            round_samples_raw += collected_raw

            samples = len(self.client_indices[uid])
            if samples == 0:
                continue

            total_energy += EnergyCalc.collection(collected_raw * Config.DATA_SCALE)
            total_energy += EnergyCalc.computation(samples, self.local_iters[uid])

            old_global_sd = self.global_model.state_dict()
            local_sd, _, _ = self.local_train(uid, old_global_sd)

            self.total_samples_seen += samples
            new_global_sd = {}
            for key in old_global_sd.keys():
                if not torch.is_floating_point(old_global_sd[key]):
                    new_global_sd[key] = old_global_sd[key].clone()
                else:
                    old_param = old_global_sd[key].cpu()
                    local_param = local_sd[key]
                    new_param = (old_param * (
                                self.total_samples_seen - samples) + local_param * samples) / self.total_samples_seen
                    new_global_sd[key] = new_param
            self.global_model.load_state_dict(new_global_sd)

            dist_to_bs = np.linalg.norm(uav_positions[uid, :2] - Config.BS_POS)
            total_energy += EnergyCalc.bs_communication(Config.MODEL_SIZE * 8, dist_to_bs)

        comm_cost = len(chosen) * Config.MODEL_SIZE / 1024

        if len(chosen) > 0:
            avg_raw = round_samples_raw / len(chosen)
            for uid in chosen:
                self.prev_samples[uid] = avg_raw

        return total_energy, total_samples, total_aoi, comm_cost


# ---------- 2. CFL ----------
class CFL(FedBase):
    def __init__(self):
        super().__init__('CFL')

    def cluster_aggregate(self, cluster_uavs, uav_positions, epoch, disconnected, sensor_data):
        n = len(cluster_uavs)
        if n == 0:
            return self.global_model.state_dict(), 0, 0, 0, 0, 0

        self.update_scheduling(epoch)

        energy = 0.0
        collected_samples = 0
        total_aoi = 0.0
        params = []
        weights = []
        round_samples_raw = 0

        for idx, uid in enumerate(cluster_uavs):
            if uid in disconnected or len(self.client_indices[uid]) == 0:
                continue
            s = len(self.client_indices[uid])

            sd, _, _ = self.local_train(uid, self.global_model.state_dict())
            params.append(sd)
            weights.append(s)

            collected_raw = 0
            if uid in sensor_data:
                prob = min(1.0, Config.COLLECT_PROB * self.collect_multipliers[uid])
                for gen_time, _ in sensor_data[uid]:
                    if np.random.random() < prob:
                        aoi = epoch * Config.DATA_GEN_INTERVAL - gen_time
                        total_aoi += aoi * Config.DATA_SCALE
                        collected_samples += Config.DATA_SCALE
                        collected_raw += 1
                round_samples_raw += collected_raw

            energy += EnergyCalc.collection(collected_raw * Config.DATA_SCALE)
            energy += EnergyCalc.computation(s, self.local_iters[uid])

            if uid != cluster_uavs[0]:  # 非簇头到簇头
                dist = np.linalg.norm(uav_positions[idx, :2] - uav_positions[0, :2])
                energy += EnergyCalc.d2d_communication(Config.MODEL_SIZE * 8, dist)

        if params:
            agg = {}
            total_w = sum(weights)
            for key in self.global_model.state_dict():
                if not torch.is_floating_point(self.global_model.state_dict()[key]):
                    agg[key] = self.global_model.state_dict()[key].clone()
                else:
                    wsum = torch.zeros_like(self.global_model.state_dict()[key].cpu())
                    for w, sd in zip(weights, params):
                        wsum += w * sd[key]
                    agg[key] = wsum / total_w
        else:
            agg = self.global_model.state_dict()

        if cluster_uavs:
            ch_uid = cluster_uavs[0]
            if ch_uid not in disconnected:
                dist_to_bs = np.linalg.norm(uav_positions[0, :2] - Config.BS_POS)
                energy += EnergyCalc.bs_communication(Config.MODEL_SIZE * 8, dist_to_bs)

        comm_cost = n * Config.MODEL_SIZE / 1024

        if len(cluster_uavs) > 0:
            avg_raw = round_samples_raw / len(cluster_uavs)
            for uid in cluster_uavs:
                self.prev_samples[uid] = avg_raw

        cache_recovered = 0
        return agg, energy, collected_samples, total_aoi, cache_recovered, comm_cost


# ---------- 3. D2D-FedRL ----------
class D2D_FedRL(FedBase):
    def __init__(self, snr_threshold=20):
        super().__init__('D2D-FedRL')
        self.pruner = D2DPruner(snr_threshold, Config.UNDER_MIN, Config.OVER_MAX, Config.ERROR_MAX)

    def cluster_aggregate(self, cluster_uavs, uav_positions, epoch, disconnected, sensor_data):
        n = len(cluster_uavs)
        if n == 0:
            return self.global_model.state_dict(), 0, 0, 0, 0, 0

        self.update_scheduling(epoch)

        train_losses = np.random.uniform(0.15, 0.25, n)
        cv_losses = train_losses + np.random.normal(0, 0.01, n)
        cv_losses = np.clip(cv_losses, 0.1, 0.4)
        link_matrix = self.pruner.prune_links(uav_positions, train_losses, cv_losses)

        if Config.ENFORCE_PRUNE:
            mask = np.random.rand(n, n) < 0.5
            np.fill_diagonal(mask, False)
            link_matrix = link_matrix & mask

        energy = 0.0
        collected_samples = 0
        total_aoi = 0.0
        params = []
        weights = []
        round_samples_raw = 0

        for idx, uid in enumerate(cluster_uavs):
            if uid in disconnected or len(self.client_indices[uid]) == 0:
                continue
            s = len(self.client_indices[uid])

            sd, _, grad_contrib = self.local_train(uid, self.global_model.state_dict())
            params.append(sd)

            snr_matrix = self.pruner.calc_snr_db(uav_positions)  # dB
            if n > 1:
                snr_vals = [snr_matrix[idx, j] for j in range(n) if j != idx]
                avg_snr = np.mean(snr_vals) if snr_vals else 20.0
            else:
                avg_snr = 20.0
            avg_snr = max(avg_snr, 1e-6)
            weights.append(s * (avg_snr / 20.0))

            collected_raw = 0
            if uid in sensor_data:
                prob = min(1.0, Config.COLLECT_PROB * self.collect_multipliers[uid])
                for gen_time, _ in sensor_data[uid]:
                    if np.random.random() < prob:
                        aoi = epoch * Config.DATA_GEN_INTERVAL - gen_time
                        total_aoi += aoi * Config.DATA_SCALE
                        collected_samples += Config.DATA_SCALE
                        collected_raw += 1
                round_samples_raw += collected_raw

            energy += EnergyCalc.collection(collected_raw * Config.DATA_SCALE)
            energy += EnergyCalc.computation(s, self.local_iters[uid])

            for j in range(n):
                if link_matrix[idx, j] and idx != j:
                    dist = np.linalg.norm(uav_positions[idx, :2] - uav_positions[j, :2])
                    energy += EnergyCalc.d2d_communication(Config.MODEL_SIZE * 8, dist)

        if params:
            agg = {}
            total_w = sum(weights)
            for key in self.global_model.state_dict():
                if not torch.is_floating_point(self.global_model.state_dict()[key]):
                    agg[key] = self.global_model.state_dict()[key].clone()
                else:
                    wsum = torch.zeros_like(self.global_model.state_dict()[key].cpu())
                    for w, sd in zip(weights, params):
                        wsum += w * sd[key]
                    agg[key] = wsum / total_w
        else:
            agg = self.global_model.state_dict()

        if cluster_uavs:
            ch_uid = cluster_uavs[0]
            if ch_uid not in disconnected:
                dist_to_bs = np.linalg.norm(uav_positions[0, :2] - Config.BS_POS)
                energy += EnergyCalc.bs_communication(Config.MODEL_SIZE * 8, dist_to_bs)

        actual_links = np.sum(link_matrix)
        comm_cost = actual_links * Config.MODEL_SIZE / 1024

        if len(cluster_uavs) > 0:
            avg_raw = round_samples_raw / len(cluster_uavs)
            for uid in cluster_uavs:
                self.prev_samples[uid] = avg_raw

        cache_recovered = 0
        return agg, energy, collected_samples, total_aoi, cache_recovered, comm_cost


# ---------- 4. Cache-Only-FL ----------
class CacheOnlyFL(FedBase):
    def __init__(self):
        super().__init__('Cache-Only-FL')
        self.caches = [LRUCache(Config.CACHE_SIZE) for _ in range(Config.UAV_NUM)]

    def cluster_aggregate(self, cluster_uavs, uav_positions, epoch, disconnected, sensor_data):
        n = len(cluster_uavs)
        if n == 0:
            return self.global_model.state_dict(), 0, 0, 0, 0, 0, 0

        self.update_scheduling(epoch)

        energy = 0.0
        collected_samples = 0
        total_aoi = 0.0
        params = []
        weights = []
        round_samples_raw = 0
        total_util = 0.0
        util_count = 0
        cache_recovered = 0

        # 失联节点从缓存恢复
        for idx, uid in enumerate(cluster_uavs):
            cache = self.caches[uid]
            if uid in disconnected:
                cached_sd = cache.get_latest()
                if cached_sd is not None:
                    params.append(cached_sd)
                    weights.append(Config.PSI)
                    cache_recovered += 1
                continue

        # 正常节点
        for idx, uid in enumerate(cluster_uavs):
            if uid in disconnected:
                continue
            if len(self.client_indices[uid]) == 0:
                continue

            s = len(self.client_indices[uid])
            sd, loss, grad_contrib = self.local_train(uid, self.global_model.state_dict())
            params.append(sd)
            weights.append(s)

            cache.add(f'model_{epoch}_{uid}', sd)
            total_util += cache.utilization()
            util_count += 1

            collected_raw = 0
            if uid in sensor_data:
                prob = min(1.0, Config.COLLECT_PROB * self.collect_multipliers[uid])
                for gen_time, _ in sensor_data[uid]:
                    if np.random.random() < prob:
                        aoi = epoch * Config.DATA_GEN_INTERVAL - gen_time
                        total_aoi += aoi * Config.DATA_SCALE
                        collected_samples += Config.DATA_SCALE
                        collected_raw += 1
                round_samples_raw += collected_raw

            energy += EnergyCalc.collection(collected_raw * Config.DATA_SCALE)
            energy += EnergyCalc.computation(s, self.local_iters[uid])

            # 全连接 D2D 通信
            for j in range(n):
                if j != idx:
                    dist = np.linalg.norm(uav_positions[idx, :2] - uav_positions[j, :2])
                    energy += EnergyCalc.d2d_communication(Config.MODEL_SIZE * 8, dist)

        if params:
            agg = {}
            total_w = sum(weights)
            for key in self.global_model.state_dict():
                if not torch.is_floating_point(self.global_model.state_dict()[key]):
                    agg[key] = self.global_model.state_dict()[key].clone()
                else:
                    wsum = torch.zeros_like(self.global_model.state_dict()[key].cpu())
                    for w, sd in zip(weights, params):
                        if key in sd:
                            wsum += w * sd[key]
                    agg[key] = wsum / total_w
        else:
            agg = self.global_model.state_dict()

        if cluster_uavs:
            ch_uid = cluster_uavs[0]
            if ch_uid not in disconnected:
                dist_to_bs = np.linalg.norm(uav_positions[0, :2] - Config.BS_POS)
                energy += EnergyCalc.bs_communication(Config.MODEL_SIZE * 8, dist_to_bs)

        total_links = n * (n - 1)
        comm_cost = total_links * Config.MODEL_SIZE / 1024
        avg_util = total_util / util_count if util_count > 0 else 0.0

        if len(cluster_uavs) > 0:
            avg_raw = round_samples_raw / len(cluster_uavs)
            for uid in cluster_uavs:
                self.prev_samples[uid] = avg_raw

        return agg, energy, collected_samples, total_aoi, avg_util, cache_recovered, comm_cost


# ---------- 5. SD-FL ----------
class SD_FL(FedBase):
    def __init__(self):
        super().__init__('SD-FL')

    def cluster_aggregate(self, cluster_uavs, uav_positions, epoch, disconnected, sensor_data):
        n = len(cluster_uavs)
        if n == 0:
            return self.global_model.state_dict(), 0, 0, 0, 0, 0

        self.update_scheduling(epoch)

        energy = 0.0
        collected_samples = 0
        total_aoi = 0.0
        params = []
        weights = []
        round_samples_raw = 0

        for idx, uid in enumerate(cluster_uavs):
            if uid in disconnected or len(self.client_indices[uid]) == 0:
                continue
            s = len(self.client_indices[uid])

            sd, _, _ = self.local_train(uid, self.global_model.state_dict())
            params.append(sd)
            weights.append(s)

            collected_raw = 0
            if uid in sensor_data:
                prob = min(1.0, Config.COLLECT_PROB * self.collect_multipliers[uid])
                for gen_time, _ in sensor_data[uid]:
                    if np.random.random() < prob:
                        aoi = epoch * Config.DATA_GEN_INTERVAL - gen_time
                        total_aoi += aoi * Config.DATA_SCALE
                        collected_samples += Config.DATA_SCALE
                        collected_raw += 1
                round_samples_raw += collected_raw

            energy += EnergyCalc.collection(collected_raw * Config.DATA_SCALE)
            energy += EnergyCalc.computation(s, self.local_iters[uid])

            for j in range(n):
                if j != idx:
                    dist = np.linalg.norm(uav_positions[idx, :2] - uav_positions[j, :2])
                    energy += EnergyCalc.d2d_communication(Config.MODEL_SIZE * 8, dist)

        if params:
            agg = {}
            total_w = sum(weights)
            for key in self.global_model.state_dict():
                if not torch.is_floating_point(self.global_model.state_dict()[key]):
                    agg[key] = self.global_model.state_dict()[key].clone()
                else:
                    wsum = torch.zeros_like(self.global_model.state_dict()[key].cpu())
                    for w, sd in zip(weights, params):
                        wsum += w * sd[key]
                    agg[key] = wsum / total_w
        else:
            agg = self.global_model.state_dict()

        if cluster_uavs:
            ch_uid = cluster_uavs[0]
            if ch_uid not in disconnected:
                dist_to_bs = np.linalg.norm(uav_positions[0, :2] - Config.BS_POS)
                energy += EnergyCalc.bs_communication(Config.MODEL_SIZE * 8, dist_to_bs)

        total_links = n * (n - 1)
        comm_cost = total_links * Config.MODEL_SIZE / 1024

        if len(cluster_uavs) > 0:
            avg_raw = round_samples_raw / len(cluster_uavs)
            for uid in cluster_uavs:
                self.prev_samples[uid] = avg_raw

        cache_recovered = 0
        return agg, energy, collected_samples, total_aoi, cache_recovered, comm_cost


# ---------- 6. CE-AASDFRL ----------
class CE_AASDFRL(FedBase):
    def __init__(self, snr_threshold=20):
        super().__init__('CE-AASDFRL')
        self.pruner = D2DPruner(snr_threshold, Config.UNDER_MIN, Config.OVER_MAX, Config.ERROR_MAX)
        self.caches = [DynamicPriorityCache(Config.CACHE_SIZE) for _ in range(Config.UAV_NUM)]
        self.data_freq = defaultdict(int)

        self.optimizer = SACPPOOptimizer(state_dim=6)
        self.prev_global_sd = None

        self.max_dist = Config.get_max_distance(snr_threshold)

    def set_snr_threshold(self, snr_threshold):
        self.pruner.set_threshold(snr_threshold)
        self.max_dist = Config.get_max_distance(snr_threshold)

    def _extract_state(self, cluster_uavs, uav_positions, sensor_data, cache_utils, disconnected):
        n = len(cluster_uavs)
        if n == 0:
            return np.zeros(6, dtype=np.float32)

        total_aoi = 0.0
        data_count = 0
        for uid in cluster_uavs:
            if uid in sensor_data:
                data_count += len(sensor_data[uid])
                total_aoi += len(sensor_data[uid]) * 2.5
        avg_aoi = total_aoi / max(data_count, 1) / 10.0

        avg_cache_util = np.mean([cache_utils.get(uid, 0.5) for uid in cluster_uavs])
        avg_data = data_count / max(n, 1) / 20.0

        if n > 1:
            snr_matrix = self.pruner.calc_snr_db(uav_positions)
            avg_snr = np.mean(snr_matrix[snr_matrix > 0]) if np.any(snr_matrix > 0) else 15
            avg_snr = np.clip(avg_snr / 30.0, 0, 1)
        else:
            avg_snr = 0.5

        disconnected_ratio = len([uid for uid in cluster_uavs if uid in disconnected]) / n

        state = np.array([
            np.clip(avg_aoi, 0, 1),
            np.clip(avg_cache_util, 0, 1),
            np.clip(avg_data, 0, 1),
            np.clip(avg_cache_util, 0, 1),
            np.clip(avg_snr, 0, 1),
            np.clip(disconnected_ratio, 0, 1)
        ], dtype=np.float32)
        return state

    def _cluster_uavs(self, uav_positions, durations):
        db = DBSCAN(eps=self.max_dist, min_samples=1).fit(uav_positions[:, :2])
        labels = db.labels_
        unique_labels = set(labels)
        clusters = [np.where(labels == lbl)[0].tolist() for lbl in unique_labels]

        refined_clusters = []
        for clu in clusters:
            if len(clu) <= 1:
                refined_clusters.append(clu)
                continue
            clu_durations = np.array([durations[i] for i in clu])
            bandwidth = len(clu_durations) ** (-0.2) * np.std(clu_durations)
            if bandwidth == 0:
                bandwidth = 1.0
            kde = KernelDensity(kernel='gaussian', bandwidth=bandwidth).fit(clu_durations.reshape(-1, 1))
            x_grid = np.linspace(clu_durations.min(), clu_durations.max(), 50).reshape(-1, 1)
            log_dens = kde.score_samples(x_grid)
            dens = np.exp(log_dens)
            peaks = []
            for i in range(1, len(dens) - 1):
                if dens[i] > dens[i - 1] and dens[i] > dens[i + 1]:
                    peaks.append(i)
            if not peaks:
                refined_clusters.append(clu)
                continue
            peak_durations = x_grid[peaks].flatten()
            assignments = []
            for dur in clu_durations:
                idx = np.argmin(np.abs(dur - peak_durations))
                assignments.append(idx)
            sub_clusters = [[] for _ in range(len(peaks))]
            for idx, assign in zip(clu, assignments):
                sub_clusters[assign].append(idx)
            for sub in sub_clusters:
                if len(sub) <= 1:
                    refined_clusters.append(sub)
                    continue
                sub_pos = uav_positions[sub, :2]
                max_in_cluster = 0.0
                for a in range(len(sub)):
                    for b in range(a + 1, len(sub)):
                        d = np.linalg.norm(sub_pos[a] - sub_pos[b])
                        if d > max_in_cluster:
                            max_in_cluster = d
                if max_in_cluster <= self.max_dist:
                    refined_clusters.append(sub)
                else:
                    sub_db = DBSCAN(eps=self.max_dist, min_samples=1).fit(sub_pos)
                    sub_labels = sub_db.labels_
                    sub_unique = set(sub_labels)
                    for sublbl in sub_unique:
                        refined_clusters.append([sub[i] for i in np.where(sub_labels == sublbl)[0]])
        return refined_clusters

    def perform_global_aggregation(self, uav_positions, epoch, disconnected, sensor_data):
        n = Config.UAV_NUM
        durations = np.array([self.local_iters[uid] for uid in range(n)])

        clusters = self._cluster_uavs(uav_positions, durations)
        if clusters is None:
            clusters = []

        total_energy = 0.0
        total_samples = 0
        total_aoi = 0.0
        total_util = 0.0
        total_comm = 0.0
        total_cache_recovered = 0
        cluster_count = 0
        cluster_agg_params = []

        for clus in clusters:
            if not clus:
                continue
            pos = uav_positions[clus]
            agg, eng, samp, aoi, avg_util, cache_rec, comm = self.cluster_aggregate(
                clus, pos, epoch, disconnected, sensor_data
            )
            cluster_agg_params.append(agg)
            total_energy += eng
            total_samples += samp
            total_aoi += aoi
            total_util += avg_util
            total_cache_recovered += cache_rec
            total_comm += comm
            cluster_count += 1

        if cluster_agg_params:
            new_global = super().global_aggregate(cluster_agg_params)
            self.global_model.load_state_dict(new_global)

        avg_util = total_util / cluster_count if cluster_count > 0 else 0.0
        return total_energy, total_samples, total_aoi, total_cache_recovered, total_comm

    def cluster_aggregate(self, cluster_uavs, uav_positions, epoch, disconnected, sensor_data):
        n = len(cluster_uavs)
        if n == 0:
            return self.global_model.state_dict(), 0, 0, 0, 0, 0, 0

        self.update_scheduling(epoch)
        global_sd = self.global_model.state_dict()

        trained_sd = {}
        grad_diff = {}
        train_losses = []
        cv_losses = []
        grad_contribs = {}

        for uid in cluster_uavs:
            if uid in disconnected or len(self.client_indices[uid]) == 0:
                train_loss = np.random.uniform(0.15, 0.25)
                cv_loss = train_loss + np.random.normal(0, 0.01)
                cv_loss = np.clip(cv_loss, 0.1, 0.4)
                train_losses.append(train_loss)
                cv_losses.append(cv_loss)
                grad_contribs[uid] = 0.0
                trained_sd[uid] = None
                grad_diff[uid] = None
                continue

            s = len(self.client_indices[uid])
            sd, loss, grad_contrib = self.local_train(uid, global_sd)
            trained_sd[uid] = sd
            grad_contribs[uid] = grad_contrib

            delta_sd = {}
            for key in sd.keys():
                if torch.is_floating_point(sd[key]):
                    delta_sd[key] = sd[key] - global_sd[key].cpu()
            grad_diff[uid] = delta_sd

            train_losses.append(loss)
            cv_losses.append(loss * np.random.uniform(0.8, 1.2))

        train_losses_arr = np.array(train_losses)
        cv_losses_arr = np.array(cv_losses)
        link_matrix = self.pruner.prune_links(uav_positions, train_losses_arr, cv_losses_arr)

        if Config.ENFORCE_PRUNE:
            mask = np.random.rand(n, n) < 0.5
            np.fill_diagonal(mask, False)
            link_matrix = link_matrix & mask

        snr_matrix = self.pruner.calc_snr_db(uav_positions)

        cache_utils = {uid: self.caches[uid].utilization() for uid in cluster_uavs}
        current_state = self._extract_state(cluster_uavs, uav_positions, sensor_data, cache_utils, disconnected)
        self.optimizer.state_normalizer.update(current_state.reshape(1, -1))
        sac_action = self.optimizer.sac_select_action(current_state)
        collect_bias = float(np.clip((sac_action[0] + 1) / 2, 0, 1))
        move_bias = float(np.clip(sac_action[1], -1, 1))
        ppo_action, ppo_prob = self.optimizer.ppo_select_action(current_state)

        for cache in self.caches:
            cache.apply_action(ppo_action)

        energy = 0.0
        collected_samples = 0
        total_aoi = 0.0
        round_samples_raw = 0
        total_util = 0.0
        util_count = 0
        cache_recovered = 0

        agg_params_list = []
        agg_weights_list = []

        # 失联节点恢复（从缓存获取）
        for idx, uid in enumerate(cluster_uavs):
            cache = self.caches[uid]
            if uid in disconnected:
                cached_model = cache.get_highest_priority(data_type='model')
                if cached_model is not None:
                    agg_params_list.append(cached_model)
                    agg_weights_list.append(Config.PSI)
                    cache_recovered += 1
                continue

        # 正常节点
        for idx, uid in enumerate(cluster_uavs):
            if uid in disconnected:
                continue
            if trained_sd[uid] is None:
                continue
            sd = trained_sd[uid]
            grad_contrib = grad_contribs[uid]
            delta_sd = grad_diff[uid]
            s = len(self.client_indices[uid])

            collect_dist = 100 + move_bias * 50
            collect_dist = max(collect_dist, 50)

            collected_raw = 0
            if uid in sensor_data:
                aoi_values = []
                base_prob = Config.COLLECT_PROB * self.collect_multipliers[uid]
                prob = min(1.0, base_prob * (0.5 + collect_bias * 0.5))
                for gen_time, data_id in sensor_data[uid]:
                    if np.random.random() < prob:
                        aoi = epoch * Config.DATA_GEN_INTERVAL - gen_time
                        total_aoi += aoi * Config.DATA_SCALE
                        aoi_values.append(aoi)
                        collected_samples += Config.DATA_SCALE
                        collected_raw += 1
                        self.data_freq[data_id] += 1
                round_samples_raw += collected_raw

                freq = self.data_freq[data_id] / (epoch + 1) if aoi_values else 1.0
                if aoi_values:
                    avg_aoi = np.mean(aoi_values)
                    cache_key_self = f'model_{epoch}_{uid}_self'
                    self.caches[uid].add(cache_key_self, sd, avg_aoi, grad_contrib, freq, data_type='model')
                    grad_key = f'grad_diff_{epoch}_from_{uid}'
                    self.caches[uid].add(grad_key, delta_sd, avg_aoi, grad_contrib, freq, data_type='model')
                    if ppo_action == 2:
                        for other_uid in cluster_uavs:
                            if other_uid != uid:
                                cache_key_other = f'model_{epoch}_{uid}_to_{other_uid}'
                                self.caches[other_uid].add(cache_key_other, sd, avg_aoi, grad_contrib, freq,
                                                           data_type='model')
                    total_util += self.caches[uid].utilization()
                    util_count += 1

            energy += EnergyCalc.collection(collected_raw * Config.DATA_SCALE)
            energy += EnergyCalc.computation(s, self.local_iters[uid])

            for j in range(n):
                if link_matrix[idx, j]:
                    dist = np.linalg.norm(uav_positions[idx, :2] - uav_positions[j, :2])
                    energy += EnergyCalc.d2d_communication(Config.MODEL_SIZE * 8, dist)

            agg_params_list.append(sd)
            snr_val = snr_matrix[idx, 0] if n > 1 else 20
            weight = s * (snr_val / 20.0)
            agg_weights_list.append(weight)

        if agg_params_list:
            agg = {}
            total_w = sum(agg_weights_list)
            for key in global_sd.keys():
                if not torch.is_floating_point(global_sd[key]):
                    agg[key] = global_sd[key].clone()
                else:
                    wsum = torch.zeros_like(global_sd[key].cpu())
                    for w, sd in zip(agg_weights_list, agg_params_list):
                        if key in sd:
                            wsum += w * sd[key]
                    agg[key] = wsum / total_w
        else:
            agg = global_sd

        if cluster_uavs:
            ch_uid = cluster_uavs[0]
            if ch_uid not in disconnected:
                dist_to_bs = np.linalg.norm(uav_positions[0, :2] - Config.BS_POS)
                energy += EnergyCalc.bs_communication(Config.MODEL_SIZE * 8, dist_to_bs)

        actual = np.sum(link_matrix)
        comm_cost = actual * Config.MODEL_SIZE / 1024
        avg_util = total_util / util_count if util_count > 0 else 0.0

        if len(cluster_uavs) > 0:
            avg_raw = round_samples_raw / len(cluster_uavs)
            for uid in cluster_uavs:
                self.prev_samples[uid] = avg_raw

        return agg, energy, collected_samples, total_aoi, avg_util, cache_recovered, comm_cost


# ==================== 实验运行器 ====================
def run_experiment(seed, epochs=Config.EPOCHS):
    print(f"\n========== 种子 {seed}, 固定轮次干扰事件实验  ==========")
    print(
        f"   - 高强度噪声: 第{Config.EVENT_NOISE_START}～{Config.EVENT_NOISE_END}轮 (SNR={Config.SNR_THRESHOLD_LOW}dB)")
    print(
        f"   - 突发UAV故障: 第{Config.EVENT_FAILURE_START}～{Config.EVENT_FAILURE_END}轮 (每轮{Config.FAILURE_PROB * 100:.0f}% UAV失效)")
    print(f"   - 城市峡谷: 第{Config.EVENT_CANYON_START}～{Config.EVENT_CANYON_END}轮 (随机屏蔽区)")
    print(
        f"   - 传感器规模增多: 第{Config.EVENT_SENSOR_START}～{Config.EVENT_SENSOR_END}轮 (传感器数量 {Config.SENSOR_NUM} → {Config.SENSOR_NUM_INCREASED})")
    print("=" * 60)

    np.random.seed(seed)
    torch.manual_seed(seed)
    random.seed(seed)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    train_ds = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
    test_ds = datasets.MNIST(root='./data', train=False, download=True, transform=transform)
    train_data = train_ds.data.numpy().reshape(-1, 784).astype(np.float32)
    train_labels = train_ds.targets.numpy()
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False)

    # 使用加剧Non-IID的数据分布
    client_indices = create_non_iid_data(train_data, train_labels, Config.UAV_NUM)

    # 初始化各方法（传入默认SNR阈值）
    methods = {
        'CFL': CFL(),
        'D2D-FedRL': D2D_FedRL(Config.SNR_THRESHOLD_DEFAULT),
        'Cache-Only-FL': CacheOnlyFL(),
        'SD-FL': SD_FL(),
        'CE-AASDFRL': CE_AASDFRL(Config.SNR_THRESHOLD_DEFAULT)
    }
    for m in methods.values():
        m.set_data(client_indices, train_data, train_labels)

    uav_pos = np.random.uniform(-Config.UAV_POS_RANGE, Config.UAV_POS_RANGE, (Config.UAV_NUM, 3))
    uav_pos[:, 2] = Config.UAV_HEIGHT

    # 传感器位置（初始数量为 Config.SENSOR_NUM）
    sensor_positions = np.random.uniform(-Config.UAV_POS_RANGE, Config.UAV_POS_RANGE, (Config.SENSOR_NUM, 2))
    sensor_gen = SensorDataGenerator(Config.SENSOR_NUM)

    shield_zones = []  # 初始无峡谷

    D_max = Config.get_max_distance(Config.SNR_THRESHOLD_DEFAULT)

    header_printed = False
    prev_uav_pos = uav_pos.copy()

    # 故障计时器
    failure_timers = np.zeros(Config.UAV_NUM, dtype=int)

    # 当前状态标志
    canyon_active = False
    failure_active = False
    sensor_increased = False

    for epoch in tqdm(range(epochs), desc=f'Seed {seed} 固定事件'):
        # ----- 事件触发逻辑 -----
        # 高强度噪声
        if Config.EVENT_NOISE_START <= epoch <= Config.EVENT_NOISE_END:
            current_snr_threshold = Config.SNR_THRESHOLD_LOW
            if epoch == Config.EVENT_NOISE_START:
                print(f"\n>>> 第{epoch}轮：高强度噪声开始，SNR阈值 = {current_snr_threshold} dB <<<")
        else:
            current_snr_threshold = Config.SNR_THRESHOLD_DEFAULT
            if epoch == Config.EVENT_NOISE_END + 1:
                print(f"\n>>> 第{epoch}轮：高强度噪声结束，SNR阈值恢复 {current_snr_threshold} dB <<<")

        # 突发故障
        if Config.EVENT_FAILURE_START <= epoch <= Config.EVENT_FAILURE_END:
            if not failure_active:
                failure_active = True
                print(f"\n>>> 第{epoch}轮：突发UAV故障开始，每轮 {Config.FAILURE_PROB * 100:.0f}% UAV 失效 <<<")
        else:
            if failure_active:
                failure_active = False
                print(f"\n>>> 第{epoch}轮：突发UAV故障结束 <<<")

        # 城市峡谷
        if Config.EVENT_CANYON_START <= epoch <= Config.EVENT_CANYON_END:
            if not canyon_active:
                canyon_active = True
                # 生成3个随机屏蔽区
                shield_zones = []
                for _ in range(3):
                    center = np.random.uniform(-Config.UAV_POS_RANGE // 2, Config.UAV_POS_RANGE // 2, 2)
                    radius = np.random.uniform(3, 5)
                    shield_zones.append((center, radius))
                print(f"\n>>> 第{epoch}轮：城市峡谷开始，生成3个屏蔽区 <<<")
        else:
            if canyon_active:
                canyon_active = False
                shield_zones = []  # 清除屏蔽区
                print(f"\n>>> 第{epoch}轮：城市峡谷结束 <<<")

        # 传感器规模增多
        if Config.EVENT_SENSOR_START <= epoch <= Config.EVENT_SENSOR_END:
            if not sensor_increased:
                sensor_increased = True
                # 增加传感器数量，重新生成位置和生成器
                new_num = Config.SENSOR_NUM_INCREASED
                sensor_positions = np.random.uniform(-Config.UAV_POS_RANGE, Config.UAV_POS_RANGE, (new_num, 2))
                sensor_gen = SensorDataGenerator(new_num)
                print(f"\n>>> 第{epoch}轮：传感器规模增多，数量 {Config.SENSOR_NUM} → {new_num} <<<")
        else:
            if sensor_increased:
                sensor_increased = False
                # 恢复原数量
                sensor_positions = np.random.uniform(-Config.UAV_POS_RANGE, Config.UAV_POS_RANGE,
                                                     (Config.SENSOR_NUM, 2))
                sensor_gen = SensorDataGenerator(Config.SENSOR_NUM)
                print(f"\n>>> 第{epoch}轮：传感器规模恢复至 {Config.SENSOR_NUM} <<<")

        # 更新依赖于SNR阈值的方法
        methods['D2D-FedRL'].pruner.set_threshold(current_snr_threshold)
        methods['CE-AASDFRL'].set_snr_threshold(current_snr_threshold)

        # 更新位置
        uav_pos[:, :2] += np.random.randn(Config.UAV_NUM, 2) * Config.UAV_MOVE_STEP
        sensor_positions += np.random.randn(len(sensor_positions), 2) * (Config.UAV_MOVE_STEP * 0.5)

        # 飞行能耗
        flight_energy = 0.0
        for i in range(Config.UAV_NUM):
            dist = np.linalg.norm(uav_pos[i, :2] - prev_uav_pos[i, :2])
            flight_energy += EnergyCalc.flight(dist)
        prev_uav_pos = uav_pos.copy()

        current_time = epoch * Config.DATA_GEN_INTERVAL
        data_ids, timestamps = sensor_gen.generate_data(current_time)

        # 传感器数据关联到最近的UAV
        sensor_data = defaultdict(list)
        for sid in range(len(sensor_positions)):
            distances = np.linalg.norm(uav_pos[:, :2] - sensor_positions[sid], axis=1)
            nearest_uav = np.argmin(distances)
            sensor_data[nearest_uav].append((timestamps[sid], data_ids[sid]))

        # 城市峡谷导致的失联
        disconnected = set()
        if canyon_active:
            for i in range(Config.UAV_NUM):
                pos2d = uav_pos[i, :2]
                for center, radius in shield_zones:
                    if np.linalg.norm(pos2d - center) < radius:
                        disconnected.add(i)
                        break

        # 突发故障模型
        prev_failure_timers = failure_timers.copy()
        # 故障计时器减1
        failure_timers = np.maximum(failure_timers - 1, 0)

        if failure_active:
            # 随机选择新的故障UAV
            healthy = [i for i in range(Config.UAV_NUM) if failure_timers[i] == 0]
            num_new_failures = int(Config.FAILURE_PROB * len(healthy))
            if num_new_failures > 0 and healthy:
                new_failures = np.random.choice(healthy, size=num_new_failures, replace=False)
                for uid in new_failures:
                    failure_timers[uid] = np.random.randint(Config.FAILURE_DURATION_MIN,
                                                            Config.FAILURE_DURATION_MAX + 1)
        # 不可用集合：故障 + 峡谷失联
        unavailable = set(np.where(failure_timers > 0)[0]) | disconnected
        # 物理恢复数量
        recovered_global = np.sum((prev_failure_timers > 0) & (failure_timers == 0))

        # 基于当前SNR阈值的聚类
        current_D_max = Config.get_max_distance(current_snr_threshold)
        if len(uav_pos) >= 2:
            clustering = AgglomerativeClustering(n_clusters=None, distance_threshold=current_D_max, linkage='complete')
            labels = clustering.fit_predict(uav_pos[:, :2])
            unique_labels = set(labels)
            cluster_list = [np.where(labels == lbl)[0].tolist() for lbl in unique_labels]
        else:
            cluster_list = [[i] for i in range(len(uav_pos))]

        # 训练每种方法
        for name, method in methods.items():
            '''if name == 'FedAsync':
                eng, samp, total_aoi, comm = method.run_round(epoch, uav_pos, unavailable, sensor_data)
                acc = method.evaluate(test_loader)
                avg_aoi = total_aoi / max(samp, 1) if samp > 0 else 0
                cache_val = 0
                method.record(epoch, acc, eng, total_aoi, avg_aoi, cache_val, len(unavailable), samp, comm,
                              recovered_global)'''

            if name == 'CFL':
                cluster_agg = []
                total_eng = flight_energy
                total_samp = 0
                total_aoi = 0.0
                total_comm = 0.0
                total_cache = 0
                cnt = 0
                for clus in cluster_list:
                    if not clus: continue
                    pos = uav_pos[clus]
                    agg, eng, samp, aoi, cache_rec, comm = method.cluster_aggregate(
                        clus, pos, epoch, unavailable, sensor_data)
                    cluster_agg.append(agg)
                    total_eng += eng
                    total_samp += samp
                    total_aoi += aoi
                    total_cache += cache_rec
                    total_comm += comm
                    cnt += 1
                if cluster_agg:
                    new_global = method.global_aggregate(cluster_agg)
                    method.global_model.load_state_dict(new_global)
                acc = method.evaluate(test_loader)
                avg_aoi = total_aoi / max(total_samp, 1)
                method.record(epoch, acc, total_eng, total_aoi, avg_aoi, total_cache, len(unavailable), total_samp,
                              total_comm, recovered_global)

            elif name == 'D2D-FedRL':
                cluster_agg = []
                total_eng = flight_energy
                total_samp = 0
                total_aoi = 0.0
                total_comm = 0.0
                total_cache = 0
                cnt = 0
                for clus in cluster_list:
                    if not clus: continue
                    pos = uav_pos[clus]
                    agg, eng, samp, aoi, cache_rec, comm = method.cluster_aggregate(
                        clus, pos, epoch, unavailable, sensor_data)
                    cluster_agg.append(agg)
                    total_eng += eng
                    total_samp += samp
                    total_aoi += aoi
                    total_cache += cache_rec
                    total_comm += comm
                    cnt += 1
                if cluster_agg:
                    new_global = method.global_aggregate(cluster_agg)
                    method.global_model.load_state_dict(new_global)
                acc = method.evaluate(test_loader)
                avg_aoi = total_aoi / max(total_samp, 1)
                method.record(epoch, acc, total_eng, total_aoi, avg_aoi, total_cache, len(unavailable), total_samp,
                              total_comm, recovered_global)

            elif name == 'Cache-Only-FL':
                cluster_agg = []
                total_eng = flight_energy
                total_samp = 0
                total_aoi = 0.0
                total_util = 0.0
                total_cache_rec = 0
                total_comm = 0.0
                cnt = 0
                for clus in cluster_list:
                    if not clus: continue
                    pos = uav_pos[clus]
                    agg, eng, samp, aoi, avg_util, cache_rec, comm = method.cluster_aggregate(
                        clus, pos, epoch, unavailable, sensor_data)
                    cluster_agg.append(agg)
                    total_eng += eng
                    total_samp += samp
                    total_aoi += aoi
                    total_util += avg_util
                    total_cache_rec += cache_rec
                    total_comm += comm
                    cnt += 1
                if cluster_agg:
                    new_global = method.global_aggregate(cluster_agg)
                    method.global_model.load_state_dict(new_global)
                acc = method.evaluate(test_loader)
                avg_aoi = total_aoi / max(total_samp, 1)
                method.record(epoch, acc, total_eng, total_aoi, avg_aoi, total_cache_rec, len(unavailable), total_samp,
                              total_comm, recovered_global)

            elif name == 'SD-FL':
                cluster_agg = []
                total_eng = flight_energy
                total_samp = 0
                total_aoi = 0.0
                total_comm = 0.0
                total_cache = 0
                cnt = 0
                for clus in cluster_list:
                    if not clus: continue
                    pos = uav_pos[clus]
                    agg, eng, samp, aoi, cache_rec, comm = method.cluster_aggregate(
                        clus, pos, epoch, unavailable, sensor_data)
                    cluster_agg.append(agg)
                    total_eng += eng
                    total_samp += samp
                    total_aoi += aoi
                    total_cache += cache_rec
                    total_comm += comm
                    cnt += 1
                if cluster_agg:
                    new_global = method.global_aggregate(cluster_agg)
                    method.global_model.load_state_dict(new_global)
                acc = method.evaluate(test_loader)
                avg_aoi = total_aoi / max(total_samp, 1)
                method.record(epoch, acc, total_eng, total_aoi, avg_aoi, total_cache, len(unavailable), total_samp,
                              total_comm, recovered_global)

            elif name == 'CE-AASDFRL':
                total_eng, total_samp, total_aoi, total_cache_rec, total_comm = method.perform_global_aggregation(
                    uav_pos, epoch, unavailable, sensor_data)
                total_eng += flight_energy
                acc = method.evaluate(test_loader)
                avg_aoi = total_aoi / max(total_samp, 1)
                method.record(epoch, acc, total_eng, total_aoi, avg_aoi,
                              total_cache_rec, len(unavailable), total_samp, total_comm, recovered_global)

        if not header_printed:
            print("\n" + "=" * 110)
            print(f"{'Method':<15} {'SNR(dB)':<8} {'Acc':<8} {'Energy(J)':<12} "
                  f"{'TotalAoI':<12} {'AvgAoI':<8}"
                  f" {'Samples':<10} {'CommCost(KB)':<12} ")
            print("=" * 110)
            header_printed = True


        for name, method in methods.items():
            if method.metrics['epoch']:
                last = -1

                print(f"{name:<15} {method.metrics['epoch'][last]:<6} "
                      f"{current_snr_threshold:<8.1f} "
                      f"{method.metrics['acc'][last]:<8.4f} "
                      f"{method.metrics['total_aoi'][last]:<12.2f} "
                      f"{method.metrics['avg_aoi'][last]:<8.2f} "
                      f"{method.metrics['samples'][last]:<10.0f} "
                      f"{method.metrics['comm_cost'][last]:<12.2f} "
                      )

        print("-" * 110)

    results = {name: m.metrics for name, m in methods.items()}
    return results


def main():
    seed = Config.SEED
    all_results = run_experiment(seed, epochs=Config.EPOCHS)

    import pickle
    with open('experiment5_fixed_events_results.txt', 'wb') as f:
        pickle.dump(all_results, f)
    print("\n实验结果已保存至 experiment5_fixed_events_results.pkl")
    print("\n实验完成，可使用保存的数据进行后续分析，如绘制精度随时间恢复的曲线。")


if __name__ == '__main__':
    main()
