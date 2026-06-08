import math
import numpy as np
import torch
from RL_brain_TD3 import TD3, ReplayBuffer
from RL_env import EnvUav
import os
from tqdm import tqdm

os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

# 训练超参数
capacity = 500
min_size = 200
batch_size = 64
n_hiddens = 128
actor_lr = 1e-3
critic_lr = 1e-2
tau = 0.005
gamma = 0.9
policy_noise = 0.2
noise_clip = 0.5
policy_freq = 2
device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

num_episodes = 100
num_sensor = 100
time_limit = 200
base_x, base_y = 50, 50
max_agents = 20

model_dir = "td3_models"
os.makedirs(model_dir, exist_ok=True)

with open("clusters.txt", 'r') as f:
    cluster_lines = f.readlines()
num_clusters = len(cluster_lines)

max_reward = -float('inf')
best_model_path = os.path.join(model_dir, "td3_model_global_best.pth")

pbar_episode = tqdm(
    range(num_episodes),
    desc="TD3 Training",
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
    epsilon = max(0.01, 1.0 - episode / num_episodes)  # 探索率逐渐衰减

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

        agent = TD3(n_states=max_agents,
                    n_hiddens=n_hiddens,
                    n_actions=num_sensor,
                    actor_lr=actor_lr,
                    critic_lr=critic_lr,
                    tau=tau,
                    gamma=gamma,
                    policy_noise=policy_noise,
                    noise_clip=noise_clip,
                    policy_freq=policy_freq,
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
                act = agent.take_action(state, explore=True, epsilon=epsilon)
                while sensor_state[act] == 1:
                    act = agent.take_action(state, explore=True, epsilon=epsilon)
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

    if episode_reward_total > max_reward:
        max_reward = episode_reward_total
        agent.save_model(best_model_path)

pbar_episode.close()
print("TD3 Training finished.")