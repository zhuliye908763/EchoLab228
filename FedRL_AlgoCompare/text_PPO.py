import math
import numpy as np
import torch
from RL_brain_PPO import PPO, ReplayBuffer
from RL_env import EnvUav
import os
from tqdm import tqdm

os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

# ========== 文件保障函数（仅用于初始化，确保行数正确） ==========
def ensure_file_lines(filepath, required, default):
    if not os.path.exists(filepath):
        with open(filepath, 'w') as f:
            for _ in range(required):
                f.write(default)
    else:
        with open(filepath, 'r') as f:
            lines = f.readlines()
        if len(lines) < required:
            with open(filepath, 'w') as f:
                for i in range(required):
                    if i < len(lines):
                        f.write(lines[i])
                    else:
                        f.write(default)

# 确保关键文件有足够行数（仅启动时执行一次）
ensure_file_lines('start_time.txt', 1, '0\n')
ensure_file_lines('../uav_data.txt', 20, '0\n')
ensure_file_lines('../uav_x.txt', 20, '50\n')
ensure_file_lines('../uav_y.txt', 20, '50\n')
ensure_file_lines('../sensor_x.txt', 100, '0\n')
ensure_file_lines('../sensor_y.txt', 100, '0\n')
ensure_file_lines('../sensor_data.txt', 100, '0\n')
ensure_file_lines('collected_time.txt', 100, '0\n')

# 根据 clusters.txt 中的最大 UAV ID 扩展文件（防止索引越界）
if os.path.exists("clusters.txt"):
    with open("clusters.txt", 'r') as f:
        cluster_lines = f.readlines()
    all_ids = []
    for line in cluster_lines:
        all_ids.extend(map(int, line.strip().split()))
    if all_ids:
        max_id = max(all_ids)
        ensure_file_lines('../uav_x.txt', max_id, '50\n')
        ensure_file_lines('../uav_y.txt', max_id, '50\n')
        ensure_file_lines('../uav_data.txt', max_id, '0\n')
else:
    raise FileNotFoundError("clusters.txt not found")

# ========== 训练超参数 ==========
capacity = 500
min_size = 200
batch_size = 64
n_hiddens = 128
actor_lr = 3e-4
critic_lr = 1e-3
gamma = 0.99
lmbda = 0.95
eps_clip = 0.2
K_epochs = 10
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

num_episodes = 100
num_sensor = 100
time_limit = 200
base_x, base_y = 50, 50
max_agents = 20

model_dir = "ppo_models"
os.makedirs(model_dir, exist_ok=True)

max_reward = -float('inf')
best_model_path = os.path.join(model_dir, "ppo_model_global_best.pth")

pbar_episode = tqdm(range(num_episodes), desc="PPO Training", unit="episode")
MAX_STEPS_PER_EPISODE = 500

for episode in pbar_episode:
    # 重置数据（fuzhi.py 可能会修改文件，但只应在训练开始前重置一次）
    os.system('python tools/fuzhi.py')
    episode_reward_total = 0

    for line in cluster_lines:
        order = list(map(int, line.strip().split()))
        num = len(order)

        # 从文件读取 UAV 坐标（仅用于计算 min_dis 和 total_time）
        with open("../uav_x.txt", "r") as f:
            ux_lines = f.readlines()
        with open("../uav_y.txt", "r") as f:
            uy_lines = f.readlines()
        cl_ux = [int(float(ux_lines[int(id)-1])) for id in order]
        cl_uy = [int(float(uy_lines[int(id)-1])) for id in order]
        dis_cd = [math.sqrt((cl_ux[u]-base_x)**2 + (cl_uy[u]-base_y)**2) for u in range(num)]
        min_dis = min(dis_cd)  # 原代码中用到了，这里保留

        with open("../uav_data.txt", "r") as f:
            ud_lines = f.readlines()
        ud = [int(ud_lines[int(id)-1].strip()) for id in order]
        max_data = max(ud) if ud else 0
        total_time = 2 * time_limit - int(max_data / 10)
        if max_data >= time_limit * 10 + 1:
            total_time = time_limit

        with open('start_time.txt', 'r') as f:
            st = f.readline().strip() or '0'

        env = EnvUav(num, order, total_time, st, max_agents=max_agents)
        agent = PPO(n_states=max_agents, n_hiddens=n_hiddens, n_actions=num_sensor,
                    actor_lr=actor_lr, critic_lr=critic_lr, lmbda=lmbda,
                    eps_clip=eps_clip, K_epochs=K_epochs, gamma=gamma, device=device)
        buffer = ReplayBuffer(capacity)
        state = env.reset()
        done = False
        episode_reward = 0
        step = 0

        while not done and step < MAX_STEPS_PER_EPISODE:
            actions = []
            sensor_state = np.zeros(num_sensor)
            for _ in range(num):
                act = agent.take_action(state)
                act = max(0, min(act, num_sensor-1))
                while sensor_state[act] == 1:
                    act = agent.take_action(state)
                    act = max(0, min(act, num_sensor-1))
                sensor_state[act] = 1
                actions.append(act)
            next_state, reward, done, energy = env.step(actions)
            buffer.add(state, actions, reward, next_state, done)
            state = next_state
            episode_reward += reward
            step += 1

        if buffer.size() > min_size:
            s, a, r, ns, d = buffer.sample(batch_size)
            agent.update({'states': s, 'actions': a, 'rewards': r,
                          'next_states': ns, 'dones': d})
        episode_reward_total += episode_reward

    if episode_reward_total > max_reward:
        max_reward = episode_reward_total
        agent.save_model(best_model_path)

pbar_episode.close()
print("PPO Training finished.")