# base_models.py (修改后)
import torch
import torch.nn as nn
import torch.optim as optim
from config import *

class LocalModel(nn.Module):
    # UAV本地训练模型，输入维度动态确定
    def __init__(self, input_dim=784, hidden_dim=256, output_dim=10):   # hidden_dim 256
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, output_dim)
        )
        self.loss_fn = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(self.parameters(), lr=LEARNING_RATE)

    def forward(self, x):
        return self.net(x)

    # 加入近邻正则损失：约束本地参数与全局参数偏差，解决联邦漂移问题,避免本地模型个性化过强，保障全局模型收敛
    def local_train(self, data_loader, global_params, epochs=LOCAL_ITER):
        # 加载全局参数时剥离梯度，避免继承计算图历史
        global_params_detached = {k: v.detach().clone() for k, v in global_params.items()}
        self.load_state_dict(global_params_detached)

        for epoch in range(epochs):
            for x, y in data_loader:
                x, y = x.to(DEVICE), y.to(DEVICE)
                # x 已经是展平后的向量，无需 reshape
                y = y.long()

                pred = self(x)
                # 近邻项，使用剥离梯度后的全局参数，系数大幅降低以适应参数量级
                reg_loss = 0.0001 * sum(torch.norm(p - global_params_detached[k]) ** 2
                                       for k, p in self.named_parameters())
                loss = self.loss_fn(pred, y) + reg_loss
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

        local_params_detached = {k: v.detach().clone() for k, v in self.state_dict().items()}
        grad_delta = {k: local_params_detached[k] - global_params_detached[k] for k in global_params_detached.keys()}
        return local_params_detached, grad_delta, loss.item()


class GlobalAggregator(nn.Module):
    # 全局聚合器
    def __init__(self, local_model):
        super().__init__()
        self.global_params = {k: v.detach().clone() for k, v in local_model.state_dict().items()}
    # 簇内聚合
    def cluster_aggregate(self, cluster_params, cluster_weights):
        agg_params = {}
        for k in self.global_params.keys():
            agg_params[k] = sum(w * p[k].detach().clone() for w, p in zip(cluster_weights, cluster_params))
        return agg_params

    # 全局聚合
    def global_aggregate(self, cluster_agg_params):
        c = len(cluster_agg_params)
        if c == 0:
            return self.global_params
        # 直接取平均，加速收敛
        for k in self.global_params.keys():
            self.global_params[k] = (1.0 / c) * sum(p[k].detach().clone() for p in cluster_agg_params)
        return self.global_params