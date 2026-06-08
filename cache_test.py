# experiment_1_cache_performance.py
"""
实验一：缓存机制性能验证
基于 d2d_test.py 的核心框架，聚焦缓存命中率、恢复效率与信息时效性。
对比方法：CFL, D2D-FedRL, Cache-Only-FL, SD-FL, CE-AASDFRL
固定 SNR 阈值 = 10 dB，动态拓扑 + 信号屏蔽区，完整能耗模型。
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
from sklearn.cluster import AgglomerativeClustering, DBSCAN
from sklearn.neighbors import KernelDensity

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms

from config import *
from getData import GetDataSet
from base_models import LocalModel, GlobalAggregator
from fed_rl import D2DPruner, DynamicSensor, DynamicCache
from sac_ppo_optimizer import SACPPOOptimizer

warnings.filterwarnings('ignore')

# ==================== 实验配置（固定参数，突出缓存性能） ====================
LIGHT_SPEED = 3e8
NOISE_POWER_DENSITY = 1e-20
BANDWIDTH_D2D = 10e6
TX_POWER_D2D = 0.1
BANDWIDTH_BS = 20e6
TX_POWER_BS = 1.0
BS_POS = np.array([0.0, 0.0])

UAV_SPEED = 10.0
MOVE_POWER = 100.0

CPU_FREQ = 1e9
CYCLES_PER_SAMPLE = 20
CHIP_CAPACITANCE = 1e-27

SENSOR_TX_POWER = 0.1
SENSOR_DATA_RATE = 1e6
SAMPLE_BITS = 784 * 8

UAV_NUM = 20
SENSOR_NUM = 100
EPOCHS = 50
BASE_LOCAL_ITERS = 5
MODEL_SIZE = 448 * 1024
DATA_SCALE = 50
COLLECT_PROB = 0.8
DATA_GEN_INTERVAL = 1.0

SNR_THRESHOLD = 10
ERROR_MAX = 1.0
UNDER_MIN = 0.98
OVER_MAX = 0.02
ENFORCE_PRUNE = True

CACHE_SIZE = 50
ALPHA = 0.4
BETA = 0.4
GAMMA = 0.2
PSI = 0.7

COLLECT_SHORTAGE_THRESHOLD = 0.8
COLLECT_EXCESS_THRESHOLD = 1.2
ADJUST_FACTOR = 0.2

SEED = 42

# ==================== 辅助函数 ====================
def normalize_data(data):
    data = data / 255.0
    mean = 0.1307
    std = 0.3081
    return (data - mean) / std

def create_non_iid_data(train_data, train_labels, num_clients, samples_per_client=500):
    client_indices = [[] for _ in range(num_clients)]
    for cid in range(num_clients):
        classes = np.random.choice(10, 4, replace=False)
        for cls in classes:
            idx = np.where(train_labels == cls)[0]
            if len(idx) > samples_per_client // 2:
                idx = np.random.choice(idx, samples_per_client // 2, replace=False)
            client_indices[cid].extend(idx.tolist())
        if len(client_indices[cid]) < samples_per_client:
            extra = np.random.choice(len(train_data),
                                     samples_per_client - len(client_indices[cid]),
                                     replace=False)
            client_indices[cid].extend(extra.tolist())
    return client_indices

def snr_from_distance_db(d):
    pl_db = 20 * np.log10(4 * np.pi * CARRIER_FREQ * d / LIGHT_SPEED) + 1
    pl_linear = 10 ** (pl_db / 10)
    rx_power = TX_POWER_D2D / pl_linear
    noise_power = NOISE_POWER_DENSITY * BANDWIDTH_D2D
    snr_linear = rx_power / noise_power
    return 10 * np.log10(snr_linear)

def snr_linear_from_distance(d, tx_power, bandwidth):
    pl_db = 20 * np.log10(4 * np.pi * CARRIER_FREQ * d / LIGHT_SPEED) + 1
    pl_linear = 10 ** (pl_db / 10)
    rx_power = tx_power / pl_linear
    noise_power = NOISE_POWER_DENSITY * bandwidth
    return rx_power / (noise_power + 1e-12)

def channel_gain(d):
    return (LIGHT_SPEED / (4 * np.pi * CARRIER_FREQ * d)) ** 2

def get_max_distance():
    target_snr = SNR_THRESHOLD
    low, high = 1.0, 100.0
    for _ in range(50):
        mid = (low + high) / 2
        if snr_from_distance_db(mid) >= target_snr:
            low = mid
        else:
            high = mid
    return low

MAX_D2D_DIST = get_max_distance()
print(f"最大 D2D 通信距离: {MAX_D2D_DIST:.2f} m")

# ==================== 能耗计算器 ====================
class EnergyCalc:
    @staticmethod
    def flight(distance):
        return MOVE_POWER * (distance / UAV_SPEED)
    @staticmethod
    def collection(samples):
        time_per_sample = SAMPLE_BITS / SENSOR_DATA_RATE
        return SENSOR_TX_POWER * time_per_sample * samples
    @staticmethod
    def computation(samples, local_iters):
        return CHIP_CAPACITANCE * local_iters * CYCLES_PER_SAMPLE * samples * (CPU_FREQ ** 2)
    @staticmethod
    def d2d_communication(data_bits, distance):
        snr_lin = snr_linear_from_distance(distance, TX_POWER_D2D, BANDWIDTH_D2D)
        rate = BANDWIDTH_D2D * np.log2(1 + snr_lin)
        time = data_bits / rate if rate > 0 else float('inf')
        return TX_POWER_D2D * time
    @staticmethod
    def bs_communication(data_bits, distance_to_bs):
        G = channel_gain(distance_to_bs)
        rx_power = TX_POWER_BS * G
        noise_power = NOISE_POWER_DENSITY * BANDWIDTH_BS
        snr_lin = rx_power / noise_power
        rate = BANDWIDTH_BS * np.log2(1 + snr_lin)
        time = data_bits / rate if rate > 0 else float('inf')
        return TX_POWER_BS * time

# ==================== 联邦学习基类（扩展缓存指标） ====================
class FedBase:
    def __init__(self, name):
        self.name = name
        self.global_model = LocalModel(input_dim=784, output_dim=10).to(DEVICE)
        self.local_models = [LocalModel(input_dim=784, output_dim=10).to(DEVICE) for _ in range(UAV_NUM)]
        self.base_optimizers = [optim.SGD(m.parameters(), lr=LEARNING_RATE, momentum=0.9) for m in self.local_models]

        self.client_indices = None
        self.train_data = None
        self.train_labels = None
        self.data_loaders = [None] * UAV_NUM
        self.criterion = nn.CrossEntropyLoss()
        self.metrics = defaultdict(list)

        self.prev_samples = np.zeros(UAV_NUM)
        self.local_iters = np.ones(UAV_NUM, dtype=int) * BASE_LOCAL_ITERS
        self.collect_multipliers = np.ones(UAV_NUM)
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
        loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True)
        self.data_loaders[uid] = loader
        return loader

    def update_scheduling(self, epoch):
        if epoch == 0:
            return
        avg_samples = np.mean(self.prev_samples[self.prev_samples > 0]) if np.any(self.prev_samples > 0) else 1
        for uid in range(UAV_NUM):
            if self.prev_samples[uid] == 0:
                continue
            ratio = self.prev_samples[uid] / avg_samples
            if ratio < COLLECT_SHORTAGE_THRESHOLD:
                self.local_iters[uid] = max(1, int(BASE_LOCAL_ITERS * (1 - ADJUST_FACTOR)))
                self.collect_multipliers[uid] = min(3.0, 1.0 + ADJUST_FACTOR)
            elif ratio > COLLECT_EXCESS_THRESHOLD:
                self.local_iters[uid] = min(10, int(BASE_LOCAL_ITERS * (1 + ADJUST_FACTOR)))
                self.collect_multipliers[uid] = max(0.5, 1.0 - ADJUST_FACTOR)
            else:
                self.local_iters[uid] = BASE_LOCAL_ITERS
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
        iters = self.local_iters[uid]
        for _ in range(iters):
            for x, y in loader:
                x, y = x.to(DEVICE), y.to(DEVICE)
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
                x, y = x.to(DEVICE), y.to(DEVICE)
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
            new_params[key] = (1 - 1.0/C_g) * global_sd[key].cpu() + (1.0/C_g) * mean_cluster
        return new_params

    def record(self, epoch, acc, energy, total_aoi, avg_aoi, samples, comm_cost,
               cache_hit_rate=0.0, cache_util=0.0, recovery_count=0):
        self.metrics['epoch'].append(epoch)
        self.metrics['acc'].append(acc)
        self.metrics['energy'].append(energy)
        self.metrics['total_aoi'].append(total_aoi)
        self.metrics['avg_aoi'].append(avg_aoi)
        self.metrics['samples'].append(samples)
        self.metrics['comm_cost'].append(comm_cost)
        self.metrics['cache_hit_rate'].append(cache_hit_rate)
        self.metrics['cache_utilization'].append(cache_util)
        self.metrics['recovery_count'].append(recovery_count)

# ==================== 五种对比方法（完整实现，与 d2d_test.py 一致） ====================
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
                prob = min(1.0, COLLECT_PROB * self.collect_multipliers[uid])
                for gen_time, _ in sensor_data[uid]:
                    if np.random.random() < prob:
                        aoi = epoch * DATA_GEN_INTERVAL - gen_time
                        total_aoi += aoi * DATA_SCALE
                        collected_samples += DATA_SCALE
                        collected_raw += 1
                round_samples_raw += collected_raw

            energy += EnergyCalc.collection(collected_raw * DATA_SCALE)
            energy += EnergyCalc.computation(s, self.local_iters[uid])

            if uid != cluster_uavs[0]:
                dist = np.linalg.norm(uav_positions[idx, :2] - uav_positions[0, :2])
                energy += EnergyCalc.d2d_communication(MODEL_SIZE * 8, dist)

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
                dist_to_bs = np.linalg.norm(uav_positions[0, :2] - BS_POS)
                energy += EnergyCalc.bs_communication(MODEL_SIZE * 8, dist_to_bs)

        comm_cost = n * MODEL_SIZE / 1024
        if len(cluster_uavs) > 0:
            avg_raw = round_samples_raw / len(cluster_uavs)
            for uid in cluster_uavs:
                self.prev_samples[uid] = avg_raw
        return agg, energy, collected_samples, total_aoi, 0, comm_cost

class D2D_FedRL(FedBase):
    def __init__(self, snr_threshold=20):
        super().__init__('D2D-FedRL')
        self.pruner = D2DPruner()
        self.pruner.min_snr = snr_threshold

    def cluster_aggregate(self, cluster_uavs, uav_positions, epoch, disconnected, sensor_data):
        n = len(cluster_uavs)
        if n == 0:
            return self.global_model.state_dict(), 0, 0, 0, 0, 0

        self.update_scheduling(epoch)

        train_losses = np.random.uniform(0.15, 0.25, n)
        cv_losses = train_losses + np.random.normal(0, 0.01, n)
        cv_losses = np.clip(cv_losses, 0.1, 0.4)
        link_matrix = self.pruner.prune_links(uav_positions, train_losses, cv_losses)
        if ENFORCE_PRUNE:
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

            snr_matrix = self.pruner.calc_snr(uav_positions)
            if n > 1:
                snr_vals = [snr_matrix[idx, j] for j in range(n) if j != idx]
                avg_snr = np.mean(snr_vals) if snr_vals else 20.0
            else:
                avg_snr = 20.0
            avg_snr = max(avg_snr, 1e-6)
            weights.append(s * (avg_snr / self.pruner.min_snr))

            collected_raw = 0
            if uid in sensor_data:
                prob = min(1.0, COLLECT_PROB * self.collect_multipliers[uid])
                for gen_time, _ in sensor_data[uid]:
                    if np.random.random() < prob:
                        aoi = epoch * DATA_GEN_INTERVAL - gen_time
                        total_aoi += aoi * DATA_SCALE
                        collected_samples += DATA_SCALE
                        collected_raw += 1
                round_samples_raw += collected_raw

            energy += EnergyCalc.collection(collected_raw * DATA_SCALE)
            energy += EnergyCalc.computation(s, self.local_iters[uid])

            for j in range(n):
                if link_matrix[idx, j] and idx != j:
                    dist = np.linalg.norm(uav_positions[idx, :2] - uav_positions[j, :2])
                    energy += EnergyCalc.d2d_communication(MODEL_SIZE * 8, dist)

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
                dist_to_bs = np.linalg.norm(uav_positions[0, :2] - BS_POS)
                energy += EnergyCalc.bs_communication(MODEL_SIZE * 8, dist_to_bs)

        actual_links = np.sum(link_matrix)
        comm_cost = actual_links * MODEL_SIZE / 1024
        if len(cluster_uavs) > 0:
            avg_raw = round_samples_raw / len(cluster_uavs)
            for uid in cluster_uavs:
                self.prev_samples[uid] = avg_raw
        return agg, energy, collected_samples, total_aoi, 0, comm_cost

class CacheOnlyFL(FedBase):
    def __init__(self):
        super().__init__('Cache-Only-FL')
        self.caches = [DynamicCache(max_size=CACHE_SIZE) for _ in range(UAV_NUM)]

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
        recovered_count = 0

        # 失联节点从缓存恢复
        for uid in cluster_uavs:
            if uid in disconnected:
                cached_data = self.caches[uid].get_valid_model_cache()
                if cached_data:
                    _, cached_model = cached_data[0]
                    if isinstance(cached_model, dict):
                        params.append(cached_model)
                        weights.append(PSI)
                        recovered_count += 1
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

            self.caches[uid].add_item("model", f"model_{epoch}_{uid}", sd,
                                      aoi=np.random.uniform(1,5), grad_contrib=1/(loss+1e-6))

            collected_raw = 0
            if uid in sensor_data:
                prob = min(1.0, COLLECT_PROB * self.collect_multipliers[uid])
                for gen_time, _ in sensor_data[uid]:
                    if np.random.random() < prob:
                        aoi = epoch * DATA_GEN_INTERVAL - gen_time
                        total_aoi += aoi * DATA_SCALE
                        collected_samples += DATA_SCALE
                        collected_raw += 1
                round_samples_raw += collected_raw

            energy += EnergyCalc.collection(collected_raw * DATA_SCALE)
            energy += EnergyCalc.computation(s, self.local_iters[uid])

            for j in range(n):
                if j != idx:
                    dist = np.linalg.norm(uav_positions[idx, :2] - uav_positions[j, :2])
                    energy += EnergyCalc.d2d_communication(MODEL_SIZE * 8, dist)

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
                dist_to_bs = np.linalg.norm(uav_positions[0, :2] - BS_POS)
                energy += EnergyCalc.bs_communication(MODEL_SIZE * 8, dist_to_bs)

        total_links = n * (n - 1)
        comm_cost = total_links * MODEL_SIZE / 1024
        if len(cluster_uavs) > 0:
            avg_raw = round_samples_raw / len(cluster_uavs)
            for uid in cluster_uavs:
                self.prev_samples[uid] = avg_raw
        return agg, energy, collected_samples, total_aoi, recovered_count, comm_cost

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
                prob = min(1.0, COLLECT_PROB * self.collect_multipliers[uid])
                for gen_time, _ in sensor_data[uid]:
                    if np.random.random() < prob:
                        aoi = epoch * DATA_GEN_INTERVAL - gen_time
                        total_aoi += aoi * DATA_SCALE
                        collected_samples += DATA_SCALE
                        collected_raw += 1
                round_samples_raw += collected_raw

            energy += EnergyCalc.collection(collected_raw * DATA_SCALE)
            energy += EnergyCalc.computation(s, self.local_iters[uid])

            for j in range(n):
                if j != idx:
                    dist = np.linalg.norm(uav_positions[idx, :2] - uav_positions[j, :2])
                    energy += EnergyCalc.d2d_communication(MODEL_SIZE * 8, dist)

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
                dist_to_bs = np.linalg.norm(uav_positions[0, :2] - BS_POS)
                energy += EnergyCalc.bs_communication(MODEL_SIZE * 8, dist_to_bs)

        total_links = n * (n - 1)
        comm_cost = total_links * MODEL_SIZE / 1024
        if len(cluster_uavs) > 0:
            avg_raw = round_samples_raw / len(cluster_uavs)
            for uid in cluster_uavs:
                self.prev_samples[uid] = avg_raw
        return agg, energy, collected_samples, total_aoi, 0, comm_cost

class CE_AASDFRL(FedBase):
    def __init__(self, snr_threshold=20):
        super().__init__('CE-AASDFRL')
        self.pruner = D2DPruner()
        self.pruner.min_snr = snr_threshold
        self.caches = [DynamicCache(max_size=CACHE_SIZE) for _ in range(UAV_NUM)]
        self.data_freq = defaultdict(int)
        self.optimizer = SACPPOOptimizer(state_dim=6)
        self.max_dist = MAX_D2D_DIST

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
            snr_matrix = self.pruner.calc_snr(uav_positions)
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
            kde = KernelDensity(kernel='gaussian', bandwidth=bandwidth).fit(clu_durations.reshape(-1,1))
            x_grid = np.linspace(clu_durations.min(), clu_durations.max(), 50).reshape(-1,1)
            log_dens = kde.score_samples(x_grid)
            dens = np.exp(log_dens)
            peaks = []
            for i in range(1, len(dens)-1):
                if dens[i] > dens[i-1] and dens[i] > dens[i+1]:
                    peaks.append(i)
            if not peaks:
                refined_clusters.append(clu)
                continue
            peak_durations = x_grid[peaks].flatten()
            assignments = [np.argmin(np.abs(dur - peak_durations)) for dur in clu_durations]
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
                    for b in range(a+1, len(sub)):
                        d = np.linalg.norm(sub_pos[a] - sub_pos[b])
                        if d > max_in_cluster:
                            max_in_cluster = d
                if max_in_cluster <= self.max_dist:
                    refined_clusters.append(sub)
                else:
                    sub_db = DBSCAN(eps=self.max_dist, min_samples=1).fit(sub_pos)
                    sub_labels = sub_db.labels_
                    for sublbl in set(sub_labels):
                        refined_clusters.append([sub[i] for i in np.where(sub_labels == sublbl)[0]])
        return refined_clusters

    def perform_global_aggregation(self, uav_positions, epoch, disconnected, sensor_data):
        n = UAV_NUM
        durations = np.array([self.local_iters[uid] for uid in range(n)])
        clusters = self._cluster_uavs(uav_positions, durations)
        if clusters is None:
            clusters = []

        total_energy = 0.0
        total_samples = 0
        total_aoi = 0.0
        total_comm = 0.0
        cluster_agg_params = []

        for clus in clusters:
            if not clus:
                continue
            pos = uav_positions[clus]
            agg, eng, samp, aoi, _, comm = self.cluster_aggregate(
                clus, pos, epoch, disconnected, sensor_data)
            cluster_agg_params.append(agg)
            total_energy += eng
            total_samples += samp
            total_aoi += aoi
            total_comm += comm

        if cluster_agg_params:
            new_global = super().global_aggregate(cluster_agg_params)
            self.global_model.load_state_dict(new_global)

        return total_energy, total_samples, total_aoi, total_comm

    def cluster_aggregate(self, cluster_uavs, uav_positions, epoch, disconnected, sensor_data):
        n = len(cluster_uavs)
        if n == 0:
            return self.global_model.state_dict(), 0, 0, 0, 0, 0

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
        snr_matrix = self.pruner.calc_snr(uav_positions)

        cache_utils = {uid: self.caches[uid].get_used_size() / CACHE_SIZE for uid in cluster_uavs}
        current_state = self._extract_state(cluster_uavs, uav_positions, sensor_data, cache_utils, disconnected)
        self.optimizer.state_normalizer.update(current_state.reshape(1, -1))
        sac_action = self.optimizer.sac_select_action(current_state)
        collect_bias = float(np.clip((sac_action[0] + 1) / 2, 0, 1))
        ppo_action, ppo_prob = self.optimizer.ppo_select_action(current_state)

        for cache in self.caches:
            cache.apply_ppo_action(ppo_action)

        energy = 0.0
        collected_samples = 0
        total_aoi = 0.0
        round_samples_raw = 0

        agg_params_list = []
        agg_weights_list = []

        # 失联节点恢复
        for uid in cluster_uavs:
            if uid in disconnected:
                cached_models = self.caches[uid].get_valid_model_cache()
                if cached_models:
                    _, cached_model = cached_models[0]
                    agg_params_list.append(cached_model)
                    agg_weights_list.append(PSI)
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

            collected_raw = 0
            if uid in sensor_data:
                aoi_values = []
                base_prob = COLLECT_PROB * self.collect_multipliers[uid]
                prob = min(1.0, base_prob * (0.5 + collect_bias * 0.5))
                for gen_time, data_id in sensor_data[uid]:
                    if np.random.random() < prob:
                        aoi = epoch * DATA_GEN_INTERVAL - gen_time
                        total_aoi += aoi * DATA_SCALE
                        aoi_values.append(aoi)
                        collected_samples += DATA_SCALE
                        collected_raw += 1
                        self.data_freq[data_id] += 1
                round_samples_raw += collected_raw

                freq = self.data_freq[data_id] / (epoch + 1) if aoi_values else 1.0
                if aoi_values:
                    avg_aoi = np.mean(aoi_values)
                    self.caches[uid].add_item("model", f"model_{epoch}_{uid}", sd,
                                              aoi=avg_aoi, grad_contrib=grad_contrib)
                    self.caches[uid].add_item("model", f"grad_{epoch}_{uid}", delta_sd,
                                              aoi=avg_aoi, grad_contrib=grad_contrib)
                    if ppo_action == 2:
                        for other_uid in cluster_uavs:
                            if other_uid != uid:
                                self.caches[other_uid].add_item("model", f"model_{epoch}_{uid}_to_{other_uid}", sd,
                                                                aoi=avg_aoi, grad_contrib=grad_contrib)

            energy += EnergyCalc.collection(collected_raw * DATA_SCALE)
            energy += EnergyCalc.computation(s, self.local_iters[uid])

            for j in range(n):
                if link_matrix[idx, j]:
                    dist = np.linalg.norm(uav_positions[idx, :2] - uav_positions[j, :2])
                    energy += EnergyCalc.d2d_communication(MODEL_SIZE * 8, dist)

            agg_params_list.append(sd)
            snr_val = snr_matrix[idx, 0] if n > 1 else 20
            weight = s * (snr_val / self.pruner.min_snr)
            agg_weights_list.append(weight)

        # 簇内聚合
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
                dist_to_bs = np.linalg.norm(uav_positions[0, :2] - BS_POS)
                energy += EnergyCalc.bs_communication(MODEL_SIZE * 8, dist_to_bs)

        actual_links = np.sum(link_matrix)
        comm_cost = actual_links * MODEL_SIZE / 1024

        if len(cluster_uavs) > 0:
            avg_raw = round_samples_raw / len(cluster_uavs)
            for uid in cluster_uavs:
                self.prev_samples[uid] = avg_raw

        # 更新强化学习经验
        next_state = self._extract_state(cluster_uavs, uav_positions, sensor_data, cache_utils, disconnected)
        sac_reward = self.optimizer.calc_sac_reward(
            total_aoi / max(collected_samples, 1), energy, collected_samples,
            np.mean([self.caches[uid].get_used_size() / CACHE_SIZE for uid in cluster_uavs])
        )
        self.optimizer.sac_buffer.append((current_state.copy(), sac_action.copy(), sac_reward, next_state.copy()))
        if len(self.optimizer.sac_buffer) > self.optimizer.max_buffer_size:
            self.optimizer.sac_buffer = self.optimizer.sac_buffer[-self.optimizer.max_buffer_size:]

        ppo_reward = self.optimizer.calc_ppo_reward(
            np.mean([self.caches[uid].get_used_size() / CACHE_SIZE for uid in cluster_uavs]),
            0, collected_samples, len(agg_params_list), CACHE_SIZE
        )
        self.optimizer.ppo_buffer.append((current_state.copy(), ppo_action, ppo_prob, ppo_reward, next_state.copy()))
        if len(self.optimizer.ppo_buffer) > self.optimizer.max_buffer_size:
            self.optimizer.ppo_buffer = self.optimizer.ppo_buffer[-self.optimizer.max_buffer_size:]

        self.optimizer.update_sac()
        self.optimizer.update_ppo()

        return agg, energy, collected_samples, total_aoi, 0, comm_cost

# ==================== 实验运行器 ====================
def run_cache_experiment(seed, epochs=EPOCHS):
    print(f"\n========== 实验一：缓存性能验证 (种子 {seed}) ==========")
    np.random.seed(seed)
    torch.manual_seed(seed)
    random.seed(seed)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
        transforms.Lambda(lambda x: x.view(-1))
    ])
    train_ds = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
    test_ds = datasets.MNIST(root='./data', train=False, download=True, transform=transform)

    train_data = train_ds.data.numpy().reshape(-1, 784).astype(np.float32)
    train_labels = train_ds.targets.numpy()
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False)

    client_indices = create_non_iid_data(train_data, train_labels, UAV_NUM)

    methods = {
        'CFL': CFL(),
        'D2D-FedRL': D2D_FedRL(SNR_THRESHOLD),
        'Cache-Only-FL': CacheOnlyFL(),
        'SD-FL': SD_FL(),
        'CE-AASDFRL': CE_AASDFRL(SNR_THRESHOLD)
    }
    for m in methods.values():
        m.set_data(client_indices, train_data, train_labels)

    uav_pos = np.random.uniform(-20, 20, (UAV_NUM, 3))
    uav_pos[:, 2] = 100
    sensor_positions = np.random.uniform(-20, 20, (SENSOR_NUM, 2))
    shield_zones = []
    for _ in range(3):
        center = np.random.uniform(-10, 10, 2)
        radius = np.random.uniform(3, 5)
        shield_zones.append((center, radius))

    class SimpleSensorGen:
        def __init__(self, num_sensors):
            self.num_sensors = num_sensors
        def generate_data(self, current_time):
            return list(range(self.num_sensors)), [current_time - np.random.uniform(1,5) for _ in range(self.num_sensors)]
    sensor_gen = SimpleSensorGen(SENSOR_NUM)

    header_printed = False
    prev_uav_pos = uav_pos.copy()

    for epoch in range(epochs):
        uav_pos[:, :2] += np.random.randn(UAV_NUM, 2) * 2
        sensor_positions += np.random.randn(SENSOR_NUM, 2) * 1

        flight_energy = 0.0
        for i in range(UAV_NUM):
            dist = np.linalg.norm(uav_pos[i, :2] - prev_uav_pos[i, :2])
            flight_energy += EnergyCalc.flight(dist)
        prev_uav_pos = uav_pos.copy()

        current_time = epoch * DATA_GEN_INTERVAL
        data_ids, timestamps = sensor_gen.generate_data(current_time)

        sensor_data = defaultdict(list)
        for sid in range(SENSOR_NUM):
            distances = np.linalg.norm(uav_pos[:, :2] - sensor_positions[sid], axis=1)
            nearest_uav = np.argmin(distances)
            sensor_data[nearest_uav].append((timestamps[sid], data_ids[sid]))

        disconnected = set()
        for i in range(UAV_NUM):
            pos2d = uav_pos[i, :2]
            for center, radius in shield_zones:
                if np.linalg.norm(pos2d - center) < radius:
                    disconnected.add(i)
                    break

        if len(uav_pos) >= 2:
            clustering = AgglomerativeClustering(n_clusters=None, distance_threshold=MAX_D2D_DIST, linkage='complete')
            labels = clustering.fit_predict(uav_pos[:, :2])
            unique_labels = set(labels)
            cluster_list = [np.where(labels == lbl)[0].tolist() for lbl in unique_labels]
        else:
            cluster_list = [[i] for i in range(len(uav_pos))]

        method_results = {}

        for name, method in methods.items():
            if name in ['CFL', 'D2D-FedRL', 'Cache-Only-FL', 'SD-FL']:
                cluster_agg = []
                total_eng = flight_energy
                total_samp = 0
                total_aoi = 0.0
                total_comm = 0.0
                total_cache_hit = 0.0
                total_cache_util = 0.0
                total_recovery = 0
                for clus in cluster_list:
                    if not clus:
                        continue
                    pos = uav_pos[clus]
                    agg, eng, samp, aoi, cache_metric, comm = method.cluster_aggregate(clus, pos, epoch, disconnected, sensor_data)
                    cluster_agg.append(agg)
                    total_eng += eng
                    total_samp += samp
                    total_aoi += aoi
                    total_comm += comm
                    if name == 'Cache-Only-FL':
                        total_recovery += cache_metric
                        # 获取缓存命中率和利用率（取簇中第一个UAV的缓存作为代表）
                        if clus and hasattr(method, 'caches'):
                            cache = method.caches[clus[0]]
                            metrics = cache.get_cache_metrics()
                            total_cache_hit += metrics["hit_rate"]
                            total_cache_util += metrics["utilization"]
                if cluster_agg:
                    new_global = method.global_aggregate(cluster_agg)
                    method.global_model.load_state_dict(new_global)
                acc = method.evaluate(test_loader)
                avg_aoi = total_aoi / max(total_samp, 1)
                if name == 'Cache-Only-FL':
                    avg_cache_hit = total_cache_hit / len(cluster_list) if cluster_list else 0
                    avg_cache_util = total_cache_util / len(cluster_list) if cluster_list else 0
                    recov = total_recovery
                else:
                    avg_cache_hit = 0.0
                    avg_cache_util = 0.0
                    recov = 0
                method_results[name] = (acc, total_eng, total_aoi, avg_aoi, total_samp, total_comm,
                                        avg_cache_hit, avg_cache_util, recov)

            elif name == 'CE-AASDFRL':
                total_eng, total_samp, total_aoi, total_comm = method.perform_global_aggregation(
                    uav_pos, epoch, disconnected, sensor_data)
                total_eng += flight_energy
                acc = method.evaluate(test_loader)
                avg_aoi = total_aoi / max(total_samp, 1)
                # 收集缓存指标
                if hasattr(method, 'caches') and method.caches:
                    metrics_list = [c.get_cache_metrics() for c in method.caches]
                    avg_cache_hit = np.mean([m["hit_rate"] for m in metrics_list])
                    avg_cache_util = np.mean([m["utilization"] for m in metrics_list])
                else:
                    avg_cache_hit = avg_cache_util = 0.0
                # 恢复次数粗略估算：每个簇中失联节点从缓存恢复的数量（可通过遍历缓存命中统计，简化这里不统计）
                recov = 0
                method_results[name] = (acc, total_eng, total_aoi, avg_aoi, total_samp, total_comm,
                                        avg_cache_hit, avg_cache_util, recov)

        # 记录指标
        for name, (acc, eng, total_aoi, avg_aoi, samp, comm, chit, cutil, recov) in method_results.items():
            methods[name].record(epoch, acc, eng, total_aoi, avg_aoi, samp, comm,
                                 cache_hit_rate=chit, cache_util=cutil, recovery_count=recov)

        if not header_printed:
            print("\n" + "=" * 140)
            print(f"{'Method':<15} {'Epoch':<6} {'Acc':<8} {'Energy(J)':<10} "
                  f"{'TotalAoI':<10} {'AvgAoI':<8} {'Samples':<8} {'CommCost(KB)':<12} "
                  f"{'CacheHit%':<10} {'CacheUtil%':<10} {'Recoveries':<10}")
            print("=" * 140)
            header_printed = True

        for name, method in methods.items():
            if method.metrics['epoch']:
                last = -1
                print(f"{name:<15} {method.metrics['epoch'][last]+1:<6} "
                      f"{method.metrics['acc'][last]:<8.4f} "
                      f"{method.metrics['energy'][last]:<10.2f} "
                      f"{method.metrics['total_aoi'][last]:<10.2f} "
                      f"{method.metrics['avg_aoi'][last]:<8.2f} "
                      f"{method.metrics['samples'][last]:<8.0f} "
                      f"{method.metrics['comm_cost'][last]:<12.2f} "
                      f"{method.metrics['cache_hit_rate'][last]*100:<10.1f} "
                      f"{method.metrics['cache_utilization'][last]*100:<10.1f} "
                      f"{method.metrics['recovery_count'][last]:<10.0f}")
        print("-" * 140)

    results = {name: m.metrics for name, m in methods.items()}
    return results

def main():
    all_results = run_cache_experiment(SEED, epochs=EPOCHS)
    import pickle
    with open('experiment1_cache_results.pkl', 'wb') as f:
        pickle.dump(all_results, f)
    print("\n实验结果已保存至 experiment1_cache_results.pkl")

if __name__ == '__main__':
    main()