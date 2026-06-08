import torch

# 基础环境参数
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
UAV_NUM = 10                     # UAV集群数量
SENSOR_NUM = 50                  # 车载传感器数量
AREA_SIZE = 1000                 # 部署区域
UAV_HEIGHT = 100                 # UAV飞行高度（m）
UAV_SPEED = 15                   # UAV飞行速度（m/s）
SENSOR_SPEED_RANGE = (5, 15)     # 传感器移动速度范围（m/s）

# 数据集选择
DATASET_NAME = 'cifar10'         # 'mnist' 或 'cifar10'

# 通信参数
CARRIER_FREQ = 2e9               # 载波频率（2GHz）
LOS_LOSS = 1                     # LoS附加损耗（dB）
NLOS_LOSS = 20                   # NLoS附加损耗（dB）
NOISE_POWER = -110               # 高斯噪声功率（dBm）
SNR_MIN = 20                     # 链路最小信噪比（dB）
TOTAL_BANDWIDTH = 1e6            # 总通信带宽（1MHz）

# 缓存参数
CACHE_MAX_SIZE = 1024          # 单UAV最大缓存容量
DELTA1 = 0.5                     # 模型类数据存储占比阈值
DELTA2 = 0.4                     # 样本类数据存储占比阈值
DELTA3 = 0.1                     # 链路类数据存储占比阈值
ALPHA = 0.3                      # AoI权重
BETA = 0.5                       # 模型贡献权重
GAMMA = 0.2                      # 传输频率权重
LINK_EXPIRE = 30                 # 链路数据失效时长（s）
MODEL_EXPIRE = 60                # 模型数据失效时长（s）
CACHE_MAX_ENTRIES = 200

# 联邦学习参数
LEARNING_RATE = 0.001           # 降低学习率，更稳定
LOCAL_ITER = 40                 # 增加本地迭代次数
GLOBAL_EPOCH = 500              # 总轮数
EXEC_CYCLE = 300                 # 执行周期（T=300）
CLUSTER_NUM = 4                  # 集群数量
ERROR_MAX = 0.1                  # 模型拟合异常阈值
UNDER_MIN = 0.98                 # 欠拟合判定阈值
OVER_MAX = 0.02                  # 过拟合判定阈值

# 强化学习参数
GAMMA_RL = 0.99                  # 奖励折扣因子
TAU = 0.005                      # 软更新系数
ALPHA_SAC = 0.2                  # SAC熵温度系数
EPS_PPO = 0.2                    # PPO裁剪系数
BATCH_SIZE = 64                  # 批处理大小
BUFFER_SIZE = 10000              # 经验回放池大小