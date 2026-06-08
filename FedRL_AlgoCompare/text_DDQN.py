import math
import numpy as np
import torch
from RL_brain_DDQN import DDQN, ReplayBuffer
from RL_env import EnvUav
import os
from tqdm import tqdm

os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

# 训练超参数
capacity = 500
min_size = 200
batch_size = 64
n_hiddens = 128
lr = 1e-3
gamma = 0.9
epsilon_start = 0.9
epsilon_end = 0.01
epsilon_decay = 0.995
target_update = 10
device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

num_episodes = 100
num_sensor = 100
time_limit = 200
base_x, base_y = 50, 50
max_agents = 20

# DDQN 模型文件夹
model_dir = "ddqn_models"
os.makedirs(model_dir, exist_ok=True)

with open("clusters.txt", 'r') as f:
    cluster_lines = f.readlines()
num_clusters = len(cluster_lines)

max_reward = -float('inf')
best_model_path = os.path.join(model_dir, "ddqn_model_global_best.pth")

pbar_episode = tqdm(
    range(num_episodes),
    desc="DDQN Training",
    unit="episode",
    leave=True,
    dynamic_ncols=True,
    ascii=False,
    bar_format='{l_bar}{bar}| {percentage:3.0f}% [{elapsed}<{remaining}]'
)
MAX_STEPS_PER_EPISODE = 500

for episode in pbar_episode:
    os.system('python tools/fuzhi.py')
    episode_reward_total = 0

    for iu in range(num_clusters):
        order = list(map(int, cluster_lines[iu].strip().split()))
        num = len(order)

        cl_ux = []
        cl_uy = []
        for kko in range(num):
            with open("../uav_x.txt", "r") as f:
                cl_ux.append(int(float(f.readlines()[int(order[kko]) - 1])))
        for kky in range(num):
            with open("../uav_y.txt", "r") as f:
                cl_uy.append(int(float(f.readlines()[int(order[kky]) - 1])))

        dis_cd = [math.sqrt((cl_ux[u] - base_x)**2 + (cl_uy[u] - base_y)**2) for u in range(num)]
        min_dis = min(dis_cd)

        with open("../uav_data.txt", "r") as f:
            ud = [int(line.strip()) for line in f.readlines()]
        max_data = max(ud[int(order[ia]) - 1] for ia in range(num))
        total_time = 2 * time_limit - int(max_data / 10)
        if max_data >= time_limit * 10 + 1:
            total_time = time_limit

        with open('start_time.txt', 'r') as f:
            st = f.readline().strip()
        env = EnvUav(num, order, total_time, st, max_agents=max_agents)

        # 实例化 DDQN 智能体（每个 cluster 新建，epsilon 独立）
        agent = DDQN(n_states=max_agents,
                     n_hiddens=n_hiddens,
                     n_actions=num_sensor,
                     lr=lr,
                     gamma=gamma,
                     epsilon=epsilon_start,
                     epsilon_min=epsilon_end,
                     epsilon_decay=epsilon_decay,
                     target_update=target_update,
                     device=device)
        buffer = ReplayBuffer(capacity)
        state = env.reset()
        done = False
        episode_reward = 0
        step_counter = 0

        while not done and step_counter < MAX_STEPS_PER_EPISODE:
            actions = []
            sensor_state = np.zeros(num_sensor)
            for _ in range(num):
                act = agent.take_action(state)
                while sensor_state[act] == 1:
                    act = agent.take_action(state)
                sensor_state[act] = 1
                actions.append(act)
            next_state, reward, done, energy = env.step(actions)
            buffer.add(state, actions, reward, next_state, done)
            state = next_state
            episode_reward += reward
            step_counter += 1

        if buffer.size() > min_size:
            s, a, r, ns, d = buffer.sample(batch_size)
            transition_dict = {
                'states': s,
                'actions': a,
                'rewards': r,
                'next_states': ns,
                'dones': d,
            }
            agent.update(transition_dict)

        episode_reward_total += episode_reward

    # 保存最佳 DDQN 模型
    if episode_reward_total > max_reward:
        max_reward = episode_reward_total
        agent.save_model(best_model_path)

pbar_episode.close()
print("DDQN Training finished.")