import random
import torch
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from config import *
from fed_rl import AsyncSemiDecentralizedFL
from sac_ppo_optimizer import SACPPOOptimizer
from getData import GetDataSet
from torch.utils.data import TensorDataset, DataLoader

SEED = 42
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
np.random.seed(SEED)
random.seed(SEED)

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


def calc_system_energy(flight_distance, collected_data, local_iter=LOCAL_ITER):
    flight_energy = flight_distance * 0.01
    compute_energy = collected_data * local_iter * 0.005
    return flight_energy + compute_energy


def calc_uav_to_sensor_distance(uav_pos, sensor_pos):
    uav_xy = uav_pos[:2]
    return np.linalg.norm(uav_xy - sensor_pos)


def generate_dynamic_positions(epoch):
    uav_positions = np.zeros((UAV_NUM, 3))
    center = np.array([AREA_SIZE / 2, AREA_SIZE / 2, UAV_HEIGHT])
    for i in range(UAV_NUM):
        angle = epoch * 0.1 + i * (2 * np.pi / UAV_NUM)
        radius = 100 + 50 * np.sin(epoch * 0.05 + i)
        uav_positions[i] = center + np.array([radius * np.cos(angle), radius * np.sin(angle), 0])
    sensor_positions = np.random.uniform(0, AREA_SIZE, (SENSOR_NUM, 2))
    return uav_positions, sensor_positions


def create_test_loader():
    mnist_data = GetDataSet(DATASET_NAME, isIID=False)
    test_data = mnist_data.test_data
    test_label = np.argmax(mnist_data.test_label, axis=1)
    test_x = torch.from_numpy(test_data).float()
    test_y = torch.from_numpy(test_label).long()
    dataset = TensorDataset(test_x, test_y)
    return DataLoader(dataset, batch_size=64, shuffle=False)


def main():
    fl_framework = AsyncSemiDecentralizedFL(is_iid=False)
    optimizer = SACPPOOptimizer(state_dim=6)
    test_loader = create_test_loader()

    sac_metrics = {
        "collected_data": [], "flight_distance": [], "efficiency": [],
        "accuracy": [], "avg_aoi": [], "total_energy": []
    }
    ppo_metrics = {
        "hit_rate": [], "utilization": [], "lost_loss": [], "update_count": []
    }

    for epoch in range(GLOBAL_EPOCH):
        tqdm.write(f"================ round {epoch+1} ================")
        pbar = tqdm(total=7, desc=f"Epoch {epoch+1}", position=0, leave=True, ncols=80)
        try:
            # 阶段1：生成位置和聚类
            uav_positions, sensor_positions = generate_dynamic_positions(epoch)
            clusters = fl_framework.cluster_partition(uav_positions)
            pbar.update(1)

            # 阶段2：生成传感器数据（自动增加年龄和生成新数据）
            fl_framework._generate_sensor_data(epoch)
            pbar.update(1)

            # 阶段3：SAC 动作选择并收集数据（UAV 循环）
            uav_paths = {}
            current_flight_distance = 0.0
            for uav_id in range(UAV_NUM):
                current_avg_aoi = np.mean([s.get_current_aoi() for s in fl_framework.sensors])
                state = np.concatenate([
                    uav_positions[uav_id][:2] / AREA_SIZE,
                    np.mean(sensor_positions, axis=0) / AREA_SIZE,
                    np.array([current_avg_aoi / 50.0]),
                    np.array([fl_framework.caches[uav_id].get_used_size() / CACHE_MAX_SIZE])
                ])
                sac_action = optimizer.sac_select_action(state)
                selected = fl_framework.select_sensors_by_sac_action(
                    uav_id, uav_positions[uav_id], sensor_positions, sac_action
                )
                uav_paths[uav_id] = selected
                if selected:
                    dist = calc_uav_to_sensor_distance(uav_positions[uav_id], sensor_positions[selected[0]])
                    current_flight_distance += dist
            pbar.update(1)

            # 阶段4：集群内聚合
            cluster_agg_params = []
            for cluster in clusters:
                train_losses = np.random.uniform(0.01, 0.5, len(cluster))
                cv_losses = np.random.uniform(0.01, 0.6, len(cluster))
                cluster_agg = fl_framework.intra_cluster_aggregate(
                    cluster, uav_positions, train_losses, cv_losses, epoch, uav_paths
                )
                cluster_agg_params.append(cluster_agg)
            global_params = fl_framework.global_aggregate(cluster_agg_params)
            pbar.update(1)

            # 阶段5：PPO 动作与缓存更新（UAV 循环）
            for uav_id in range(UAV_NUM):
                current_avg_aoi = np.mean([s.get_current_aoi() for s in fl_framework.sensors])
                state = np.concatenate([
                    uav_positions[uav_id][:2] / AREA_SIZE,
                    np.mean(sensor_positions, axis=0) / AREA_SIZE,
                    np.array([current_avg_aoi / 50.0]),
                    np.array([fl_framework.caches[uav_id].get_used_size() / CACHE_MAX_ENTRIES])
                ])
                sac_action = optimizer.sac_select_action(state)
                ppo_action, ppo_prob = optimizer.ppo_select_action(state)

                # 增加一个随机扰动：以 0.2 的概率强制选择 action=0（不删除），避免过度清空
                if np.random.rand() < 0.2:
                    ppo_action = 0

                fl_framework.caches[uav_id].apply_ppo_action(ppo_action)

                current_uav_data = fl_framework.get_uav_data_size(uav_id)
                aoi = current_avg_aoi
                energy = current_flight_distance / 1000
                cache_util = fl_framework.caches[uav_id].get_used_size() / CACHE_MAX_ENTRIES
                sac_reward = optimizer.calc_sac_reward(aoi, energy, current_uav_data, cache_util)
                valid_cache_num = len(fl_framework.caches[uav_id].get_valid_model_cache())
                total_data = float(current_uav_data)
                cached_data = float(valid_cache_num)
                ppo_reward = optimizer.calc_ppo_reward(cache_util, valid_cache_num, total_data, cached_data,
                                                       CACHE_MAX_ENTRIES)
                next_state = state + np.random.normal(0, 0.01, size=state.shape)
                optimizer.sac_buffer.append((state, sac_action, sac_reward, next_state))
                optimizer.ppo_buffer.append((state, ppo_action, ppo_prob, ppo_reward, next_state))
                if len(optimizer.sac_buffer) > BUFFER_SIZE:
                    optimizer.sac_buffer.pop(0)
                if len(optimizer.ppo_buffer) > BUFFER_SIZE:
                    optimizer.ppo_buffer.pop(0)
            pbar.update(1)

            # 阶段6：更新优化器
            optimizer.update_sac()
            optimizer.update_ppo()
            pbar.update(1)

            # 阶段7：评估与指标记录
            accuracy = fl_framework.evaluate_accuracy(test_loader)

            current_collected = sum(fl_framework.get_uav_data_size(uav_id) for uav_id in range(UAV_NUM))
            current_efficiency = current_collected / max(current_flight_distance, 1e-6)
            all_sensor_aois = [sensor.get_current_aoi() for sensor in fl_framework.sensors]
            current_avg_aoi = np.mean(all_sensor_aois)
            current_total_energy = calc_system_energy(current_flight_distance, current_collected, LOCAL_ITER)

            total_hit_rate = 0.0
            total_utilization = 0.0
            total_update = 0.0
            for uav_id in range(UAV_NUM):
                metrics = fl_framework.caches[uav_id].get_cache_metrics()
                total_hit_rate += metrics["hit_rate"]
                total_utilization += metrics["utilization"]
                total_update += metrics["update_count"]
            current_hit_rate = total_hit_rate / UAV_NUM
            current_utilization = total_utilization / UAV_NUM
            current_lost_loss = 0.01 + (1 - current_hit_rate) * 0.05

            pbar.update(1)
        finally:
            pbar.close()

        # 输出指标
        tqdm.write(f"SAC: 采集数据量={current_collected}, "
                   f"飞行距离={current_flight_distance:.2f}, "
                   f"效率={current_efficiency:.4f}")
        tqdm.write(f"PPO: 缓存命中率={current_hit_rate:.4f}, "
                   f"利用率={current_utilization:.4f}, 更新次数={total_update}")
        total_aoi = current_avg_aoi * current_collected
        tqdm.write(f"FL: 准确率={accuracy:.4f}, 总AoI={total_aoi:.2f}, 能耗={current_total_energy:.2f}J")

        # 记录指标
        sac_metrics["collected_data"].append(current_collected)
        sac_metrics["flight_distance"].append(current_flight_distance)
        sac_metrics["efficiency"].append(current_efficiency)
        sac_metrics["accuracy"].append(accuracy)
        sac_metrics["avg_aoi"].append(current_avg_aoi)
        sac_metrics["total_energy"].append(current_total_energy)

        ppo_metrics["hit_rate"].append(current_hit_rate)
        ppo_metrics["utilization"].append(current_utilization)
        ppo_metrics["lost_loss"].append(current_lost_loss)
        ppo_metrics["update_count"].append(total_update)

        fl_framework.clear_sensors_data()
        fl_framework.clear_uav_local_data()

    tqdm.write(f"训练完成！最终准确率：{sac_metrics['accuracy'][-1]:.4f}, "
               f"平均AoI：{sac_metrics['avg_aoi'][-1]:.2f}, 能耗：{sac_metrics['total_energy'][-1]:.2f}J")


if __name__ == "__main__":
    main()