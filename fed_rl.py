
import torch
import numpy as np
import time
from config import *
from base_models import LocalModel, GlobalAggregator
from getData import GetDataSet
from torch.utils.data import TensorDataset, DataLoader

class D2DPruner:
    def __init__(self):
        self.min_snr = SNR_MIN
        self.max_distance = 500

    def calc_snr(self, uav_positions):
        uav_num = len(uav_positions)
        snr_matrix = np.ones((uav_num, uav_num)) * self.min_snr * 1.5
        for i in range(uav_num):
            for j in range(uav_num):
                if i != j:
                    distance = np.linalg.norm(uav_positions[i] - uav_positions[j])
                    snr = self.min_snr * (self.max_distance / max(distance, 10))
                    snr_matrix[i][j] = np.clip(snr, self.min_snr, self.min_snr * 2)
        return snr_matrix

    def prune_links(self, uav_positions, train_losses, cv_losses):
        cluster_uav_num = len(train_losses)
        link_matrix = np.ones((cluster_uav_num, cluster_uav_num), dtype=bool)
        snr_matrix = self.calc_snr(uav_positions)
        for i in range(cluster_uav_num):
            for j in range(cluster_uav_num):
                if i != j:
                    snr = snr_matrix[i][j] if i < len(snr_matrix) and j < len(snr_matrix) else self.min_snr - 1
                    if snr < self.min_snr:
                        link_matrix[i][j] = False
                    if train_losses[i] > 0.4 or cv_losses[i] > 0.5:
                        link_matrix[i][j] = False
        return link_matrix


from config import CACHE_MAX_ENTRIES, LINK_EXPIRE, MODEL_EXPIRE
import time

class DynamicCache:
    def __init__(self, max_size=CACHE_MAX_ENTRIES):
        self.max_size = max_size
        self.cache = {}
        self.hit_count = 0
        self.miss_count = 0
        self.update_count = 0

    def _evict_oldest(self):
        # 淘汰最旧的条目（时间戳最早）
        if not self.cache:
            return
        oldest_key = min(self.cache.keys(), key=lambda k: self.cache[k][1])
        del self.cache[oldest_key]

    def add_item(self, type_key, data_id, data, aoi, grad_contrib):
        # 压缩模型参数
        if type_key == "model" and isinstance(data, dict):
            compressed_data = {}
            for k, v in data.items():
                if isinstance(v, torch.Tensor):
                    compressed_data[k] = v.half().cpu()
                else:
                    compressed_data[k] = v
        else:
            compressed_data = data

        # 如果容量已满，淘汰最旧的条目
        if len(self.cache) >= self.max_size:
            self._evict_oldest()
        self.cache[data_id] = (compressed_data, time.time(), aoi, grad_contrib)
        self.update_count += 1

    def get_valid_model_cache(self):
        valid = []
        now = time.time()
        for data_id, (data, ts, aoi, contrib) in self.cache.items():
            if data_id.startswith("param_") or data_id.startswith("grad_"):
                # 检查是否过期
                if now - ts <= MODEL_EXPIRE:
                    # 解压缩
                    if isinstance(data, dict):
                        restored_data = {}
                        for k, v in data.items():
                            if isinstance(v, torch.Tensor):
                                restored_data[k] = v.float()
                            else:
                                restored_data[k] = v
                    else:
                        restored_data = data
                    valid.append((data_id, restored_data))
        if valid:
            self.hit_count += 1
        else:
            self.miss_count += 1
        return valid

    def get_used_size(self):
        # 返回当前缓存条目数
        return len(self.cache)

    def get_cache_metrics(self):
        total = self.hit_count + self.miss_count
        hit_rate = self.hit_count / max(total, 1e-6)
        utilization = len(self.cache) / self.max_size
        return {
            "hit_rate": hit_rate,
            "utilization": utilization,
            "update_count": self.update_count
        }

    def apply_ppo_action(self, action):
        # PPO动作：0-无操作，1-删除最旧条目，2-删除低优先级条目
        if action == 1 and len(self.cache) > 0:
            # 删除最旧的
            oldest_key = min(self.cache.keys(), key=lambda k: self.cache[k][1])
            del self.cache[oldest_key]
            self.update_count += 1
        elif action == 2 and len(self.cache) > self.max_size // 4:
            # 删除优先级最低条目
            to_remove = sorted(self.cache.items(), key=lambda x: x[1][1])[:max(1, len(self.cache)//5)]
            for key, _ in to_remove:
                del self.cache[key]
                self.update_count += 1


class DynamicSensor:
    def __init__(self, sensor_id, total_sensors, train_data, train_labels, feature_dim):
        self.sensor_id = sensor_id
        self.data_growth_rate = 300
        self.train_data = train_data
        self.train_labels = train_labels
        self.feature_dim = feature_dim

        np.random.seed(sensor_id)
        indices = np.random.choice(len(train_data), self.data_growth_rate, replace=False)
        self.fixed_data = train_data[indices]
        self.fixed_labels = train_labels[indices]
        np.random.seed()

        self.cumulative_data = []
        self.cumulative_labels = []
        self.current_aoi = np.random.uniform(0, 10)

    def generate_data(self, epoch):
        self.current_aoi += 1.0
        self.cumulative_data.extend(list(self.fixed_data))
        self.cumulative_labels.extend(list(self.fixed_labels))

    def collect_all_data(self):
        """修改：返回数据副本，不清空内部缓存，允许多个 UAV 共享数据"""
        if not self.cumulative_data:
            return np.array([]), np.array([]), 0.0
        data = np.array(self.cumulative_data)       # 副本
        labels = np.array(self.cumulative_labels)   # 副本
        collected_aoi = self.current_aoi
        self.current_aoi = 0.0                      # 重置 AoI，表示已收集
        # 注意：不清空 cumulative_data，其他 UAV 仍可收集
        # self.cumulative_data = []
        # self.cumulative_labels = []
        return data, labels, collected_aoi

    def clear_data(self):
        self.cumulative_data = []
        self.cumulative_labels = []

    def get_current_aoi(self):
        return self.current_aoi


class AsyncSemiDecentralizedFL:
    def __init__(self, is_iid=True):
        self.data = GetDataSet(DATASET_NAME, is_iid)
        self.train_data = self.data.train_data
        self.train_labels = np.argmax(self.data.train_label, axis=1)
        self.test_data = self.data.test_data
        self.test_labels = np.argmax(self.data.test_label, axis=1)

        self.feature_dim = self.train_data.shape[1]
        self.num_classes = len(np.unique(self.train_labels))

        self.local_models = [LocalModel(input_dim=self.feature_dim, output_dim=self.num_classes).to(DEVICE)
                             for _ in range(UAV_NUM)]
        self.global_aggregator = GlobalAggregator(self.local_models[0]).to(DEVICE)
        self.d2d_pruner = D2DPruner()
        self.caches = [DynamicCache(max_size=2000) for _ in range(UAV_NUM)]

        self.sensor_num = SENSOR_NUM
        self.sensors = [
            DynamicSensor(sid, self.sensor_num, self.train_data, self.train_labels, self.feature_dim)
            for sid in range(self.sensor_num)
        ]
        self.uav_local_data = [{"data": [], "labels": []} for _ in range(UAV_NUM)]

    def clear_uav_local_data(self):
        for uav_id in range(UAV_NUM):
            self.uav_local_data[uav_id]["data"] = []
            self.uav_local_data[uav_id]["labels"] = []

    def _generate_sensor_data(self, epoch):
        for sensor in self.sensors:
            sensor.generate_data(epoch)

    def clear_sensors_data(self):
        for sensor in self.sensors:
            sensor.clear_data()

    def _uav_collect_data(self, uav_id, sensor_ids):
        collected_data = []
        collected_labels = []
        collected_aois = []
        for sid in sensor_ids[:4]:
            if 0 <= sid < self.sensor_num:
                sensor = self.sensors[sid]
                data, labels, aoi = sensor.collect_all_data()
                if len(data) > 0:
                    collected_data.extend(data)
                    collected_labels.extend(labels)
                    collected_aois.append(aoi)
        self.uav_local_data[uav_id]["data"].extend(collected_data)
        self.uav_local_data[uav_id]["labels"].extend(collected_labels)
        avg_collected_aoi = np.mean(collected_aois) if collected_aois else 0.0
        return len(collected_data), avg_collected_aoi

    def get_uav_data_size(self, uav_id):
        if 0 <= uav_id < UAV_NUM:
            return len(self.uav_local_data[uav_id]["data"])
        return 0

    def cluster_partition(self, uav_positions):
        from sklearn.cluster import AgglomerativeClustering
        clustering = AgglomerativeClustering(n_clusters=CLUSTER_NUM, linkage="ward")
        labels = clustering.fit_predict(uav_positions[:, :2])
        clusters = [[] for _ in range(CLUSTER_NUM)]
        for uav_id, label in enumerate(labels):
            clusters[label].append(uav_id)
        return clusters

    def select_sensors_by_sac_action(self, uav_id, uav_pos, sensor_positions, sac_action):
        distances = []
        for sid, sp in enumerate(sensor_positions):
            dist = np.linalg.norm(uav_pos[:2] - sp)
            distances.append((sid, dist))
        distances.sort(key=lambda x: x[1])
        if sac_action[0] < -0.5:
            distances.reverse()
        top_k = min(8, len(distances))
        candidates = distances[:top_k]
        if sac_action[1] > 0.5:
            np.random.shuffle(candidates)
            selected = [sid for sid, _ in candidates[:4]]
        else:
            selected = [sid for sid, _ in candidates[:4]]
        while len(selected) < 4:
            selected.append(0)
        return selected[:4]

    def intra_cluster_aggregate(self, cluster_uavs, uav_positions, train_losses, cv_losses, epoch, uav_paths):
        cluster_params = []
        cluster_weights = []
        global_params = self.global_aggregator.global_params

        for idx, uav_id in enumerate(cluster_uavs):
            local_model = self.local_models[uav_id]
            cache = self.caches[uav_id]

            if np.random.random() < 0.1:
                valid_caches = cache.get_valid_model_cache()
                if valid_caches:
                    data_id, cache_params = valid_caches[0]
                    if isinstance(cache_params, dict):
                        cluster_params.append(cache_params)
                        cluster_weights.append(0.5)
                continue

            sensor_ids_to_collect = uav_paths.get(uav_id, [])
            collected_size, _ = self._uav_collect_data(uav_id, sensor_ids_to_collect)

            # 没有收集到数据则跳过该 UAV，不加入聚合
            if self.get_uav_data_size(uav_id) == 0:
                continue

            data_loader = self._get_uav_data_loader(uav_id)
            local_params, grad_delta, loss = local_model.local_train(data_loader, global_params)

            cache.add_item("model", f"param_{uav_id}_epoch{epoch}", local_params,
                           aoi=np.random.uniform(1, 5), grad_contrib=1 / loss)
            cache.add_item("model", f"grad_{uav_id}_epoch{epoch}", grad_delta,
                           aoi=np.random.uniform(1, 5), grad_contrib=1 / loss)

            snr = self.d2d_pruner.calc_snr(uav_positions)[idx][0] if idx < len(
                self.d2d_pruner.calc_snr(uav_positions)) else SNR_MIN
            snr = np.clip(snr, SNR_MIN, SNR_MIN * 2)
            loss = max(loss, 1e-6)
            weight = 0.6 * (snr / SNR_MIN) + 0.4 * (1 / loss)
            weight = np.nan_to_num(weight, nan=1.0, posinf=1.0, neginf=1.0)
            weight = np.clip(weight, 0.1, 10.0)

            cluster_params.append(local_params)
            cluster_weights.append(weight)

        if not cluster_params:
            return global_params

        cluster_weights = np.array(cluster_weights)
        weight_sum = cluster_weights.sum()
        if weight_sum == 0 or np.isnan(weight_sum) or np.isinf(weight_sum):
            cluster_weights = np.ones_like(cluster_weights) / len(cluster_weights)
        else:
            cluster_weights = cluster_weights / weight_sum

        return self.global_aggregator.cluster_aggregate(cluster_params, cluster_weights)

    def global_aggregate(self, cluster_agg_params):
        return self.global_aggregator.global_aggregate(cluster_agg_params)

    def _get_uav_data_loader(self, uav_id):
        uav_data = self.uav_local_data[uav_id]
        data_arr = np.array(uav_data["data"])
        labels_arr = np.array(uav_data["labels"])
        data = torch.from_numpy(data_arr).float()
        labels = torch.from_numpy(labels_arr).long()
        dataset = TensorDataset(data, labels)
        return DataLoader(dataset, batch_size=64, shuffle=True)

    def evaluate_accuracy(self, test_loader):
        self.local_models[0].load_state_dict(self.global_aggregator.global_params)
        self.local_models[0].eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(DEVICE), y.to(DEVICE)
                y = y.long()
                pred = self.local_models[0](x)
                _, predicted = torch.max(pred.data, 1)
                total += y.size(0)
                correct += (predicted == y).sum().item()
        accuracy = correct / total
        return np.clip(accuracy, 0.0, 1.0)