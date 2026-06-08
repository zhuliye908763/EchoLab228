import torch
import time
from collections import defaultdict
from config import *
# 优先级评分：数据新鲜度、训练价值、复用价值综合排序
# 超时失效，避免过期数据干扰训练与强化学习决策
# 改进PPO算法
class DynamicCache:
    def __init__(self, cache_size=CACHE_MAX_SIZE):
        self.cache_size = cache_size
        self.cache = defaultdict(list)  # 分类缓存
        self.priority = {}  # 缓存项优先级
        self.timestamp = {}  # 缓存项时间戳，用于超时判断
        # 统计指标
        self.hit_count = 0
        self.miss_count = 0
        self.update_count = 0
    # 计算缓存优先级，优先保留高时效、高训练价值、高复用率的数据
    def calc_priority(self, aoi, grad_contrib, trans_freq):
        return ALPHA * (1/aoi) + BETA * grad_contrib + GAMMA * trans_freq
    # 容量满则淘汰低优先级数据
    # 容量检查→计算优先级→存储→排序
    def add_item(self, data_type, data_id, data, aoi, grad_contrib=0, trans_freq=1):
        if self.get_used_size() >= self.cache_size:
            self._evict_low_priority()
        priority = self.calc_priority(aoi, grad_contrib, trans_freq)
        key = (data_type, data_id)
        self.cache[data_type].append((data_id, data))
        self.priority[key] = priority
        self.timestamp[key] = time.time()
        self.cache[data_type].sort(key=lambda x: self.priority[(data_type, x[0])], reverse=True)
        self.update_count += 1

    def get_used_size(self):
        size = 0
        for data_type in self.cache:
            for _, data in self.cache[data_type]:
                if isinstance(data, dict):
                    size += sum(p.numel() * 4 / 1024 for p in data.values())
                else:
                    size += len(data) * 4 / 1024
        return size

    def _get_used_size(self):
        return self.get_used_size()

    def _evict_low_priority(self):
        if not self.priority:
            return
        min_key = min(self.priority.keys(), key=lambda k: self.priority[k])
        data_type, data_id = min_key
        self.cache[data_type] = [(id_, d) for id_, d in self.cache[data_type] if id_ != data_id]
        del self.priority[min_key]
        del self.timestamp[min_key]

    def get_item(self, data_type, data_id):
        key = (data_type, data_id)
        if key not in self.priority:
            self.miss_count += 1
            return None
        now = time.time()
        if data_type == "link" and (now - self.timestamp[key] > LINK_EXPIRE):
            self._evict_low_priority()
            self.miss_count += 1
            return None
        if data_type == "model" and (now - self.timestamp[key] > MODEL_EXPIRE):
            self._evict_low_priority()
            self.miss_count += 1
            return None
        self.hit_count += 1
        for id_, data in self.cache[data_type]:
            if id_ == data_id:
                return data
        self.miss_count += 1
        return None

    def get_valid_model_cache(self):
        valid = []
        now = time.time()
        for data_id, data in self.cache["model"]:
            key = ("model", data_id)
            if now - self.timestamp[key] <= MODEL_EXPIRE:
                valid.append((data_id, data))
        if valid:
            self.hit_count += 1
        else:
            self.miss_count += 1
        return valid

    def get_cache_metrics(self):
        total_requests = self.hit_count + self.miss_count
        hit_rate = self.hit_count / max(total_requests, 1e-6)
        utilization = len(self.priority) / self.cache_size
        return {
            "hit_rate": hit_rate,
            "utilization": utilization,
            "update_count": self.update_count
        }

    # PPO 动作控制
    def apply_ppo_action(self, action):
        if action == 1 and len(self.priority) > 0:
            oldest_key = max(self.priority.keys(), key=lambda k: self.timestamp[k])
            data_type, data_id = oldest_key
            self.cache[data_type] = [(id_, d) for id_, d in self.cache[data_type] if id_ != data_id]
            del self.priority[oldest_key]
            del self.timestamp[oldest_key]
            self.update_count += 1
        elif action == 2 and len(self.priority) > self.cache_size // 2:
            to_remove = sorted(self.priority.keys(), key=lambda k: self.priority[k])[:self.cache_size//4]
            for key in to_remove:
                data_type, data_id = key
                self.cache[data_type] = [(id_, d) for id_, d in self.cache[data_type] if id_ != data_id]
                del self.priority[key]
                del self.timestamp[key]
                self.update_count += 1