# FedAsyn.py - 异步联邦学习对比实验（聚合方式：逐个客户端即时更新全局模型）
# 与 propose.py 保持相同的环境、进度条、超时重试、强化学习调用及输出格式

import math
import os
import argparse
import sys
import time
import random
import subprocess
import numpy as np
import torch
import torch.nn.functional as F
from torch import optim
from tqdm import tqdm
from Models import Mnist_2NN, Mnist_CNN, Cifar_CNN
from clients import ClientsGroup
from model.WideResNet import WideResNet
import warnings
from RL_brain_SAC import SAC

sys.tracebacklimit = 0

# 固定随机种子
torch.manual_seed(0)
np.random.seed(0)
random.seed(0)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(0)
warnings.filterwarnings("ignore")

# 超时配置
ROUND_TIMEOUT = 600          # 每一轮最大允许秒数，超时则重新执行本轮
MAX_RETRY = 10               # 客户端初始化最大重试次数
INFINITE = 10000

# ----------------------------- 辅助函数 ---------------------------------
def test_mkdir(path):
    if not os.path.isdir(path):
        os.mkdir(path)

def clear_file_content(file_path):
    try:
        with open(file_path, 'w', encoding='utf-8') as f:
            f.truncate(0)
    except Exception as e:
        print(f"清空文件 {file_path} 失败: {e}", file=sys.stderr)

def uudistant(u_x, u_y, num):
    """计算无人机之间的距离矩阵"""
    uudis = np.zeros((num, num), float)
    for i in range(num):
        for j in range(num):
            if i == j:
                uudis[i][j] = INFINITE
            else:
                uudis[i][j] = math.sqrt((float(u_x[j]) - float(u_x[i])) ** 2 +
                                        (float(u_y[j]) - float(u_y[i])) ** 2)
                uudis[i][j] = '%.2f' % uudis[i][j]
    return uudis

# 模型存在性检查与自动训练
def ensure_model_exists():
    model_path = "sac_models/sac_model_global_best.pth"
    if os.path.exists(model_path):
        print("全局SAC模型已存在，直接加载。")
        return True
    else:
        print("未找到全局SAC模型，正在运行 text_SAC.py 进行训练...")
        if not os.path.exists("clusters.txt"):
            raise FileNotFoundError("clusters.txt 不存在，无法训练强化学习模型，请先运行聚类脚本。")
        result = subprocess.run(['python', 'text_SAC.py'])
        if result.returncode != 0:
            print("训练失败，错误信息请查看上方输出", file=sys.stderr)
            raise RuntimeError("无法训练SAC模型，请检查 text_SAC.py 是否能正常运行")
        else:
            print("SAC模型训练完成。")
            return True

# 初始化客户端
def init_clients(dataset_name, iid_flag, client_num, device, index_arr, max_retry=10):
    myClients = None
    testDataLoader = None
    retry_count = 0
    while retry_count < max_retry:
        try:
            myClients = ClientsGroup(dataset_name, iid_flag, client_num, device, index_arr)
            testDataLoader = myClients.test_data_loader
            if myClients is not None and testDataLoader is not None:
                return myClients, testDataLoader
            raise RuntimeError("ClientsGroup初始化返回None")
        except Exception as e:
            retry_count += 1
            print(f"客户端初始化失败 (尝试 {retry_count}/{max_retry}): {e}")
            time.sleep(min(0.2 * (2 ** (retry_count - 1)), 2.0))
    raise RuntimeError(f"客户端初始化失败！已重试{max_retry}次，请检查数据集或客户端配置。")

# 重启脚本
def restart_script():
    print("客户端初始化失败，正在重新启动脚本...")
    time.sleep(2)
    subprocess.run([sys.executable, __file__] + sys.argv[1:])
    sys.exit(0)

# 加载预训练SAC模型进行推理
def run_sac_inference(max_agents=20, num_sensor=100, time_limit=200):
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    base_x, base_y = 50, 50
    total_energy = 0
    total_reward = 0
    model_path = "sac_models/sac_model_global_best.pth"

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"模型文件 {model_path} 不存在，请先运行 text_SAC.py 训练模型！")
    agent = SAC(n_states=max_agents,
                n_hiddens=128,
                n_actions=num_sensor,
                actor_lr=1e-3,
                critic_lr=1e-2,
                alpha_lr=1e-2,
                target_entropy=-1,
                tau=0.005,
                gamma=0.9,
                device=device)
    agent.load_model(model_path)
    with open("clusters.txt", "r") as f:
        cluster_lines = f.readlines()
    num_clusters = len(cluster_lines)
    for cluster_idx in range(num_clusters):
        order = list(map(int, cluster_lines[cluster_idx].strip().split()))
        num = len(order)
        cl_ux = []
        cl_uy = []
        MAX_STEPS_PER_CLUSTER = 500
        for kko in range(num):
            with open("../uav_x.txt", "r") as f:
                cl_ux.append(int(float(f.readlines()[int(order[kko]) - 1])))
        for kky in range(num):
            with open("../uav_y.txt", "r") as f:
                cl_uy.append(int(float(f.readlines()[int(order[kky]) - 1])))
        dis_cd = [math.sqrt((cl_ux[u] - base_x)**2 + (cl_uy[u] - base_y)**2) for u in range(num)]
        min_dis = min(dis_cd)
        total_energy += min_dis * 10 * 2
        with open("../uav_data.txt", "r") as f:
            ud = [int(line.strip()) for line in f.readlines()]
        for ia in range(num):
            total_energy += 0.1 * ud[int(order[ia]) - 1]
        max_data = max(ud[int(order[ia]) - 1] for ia in range(num))
        total_time = 2 * time_limit - int(max_data / 10)
        if max_data >= time_limit * 10 + 1:
            total_time = time_limit
        with open('start_time.txt', 'r') as f:
            start_time_str = f.readline().strip()
        from RL_env import EnvUav
        env = EnvUav(num, order, total_time, start_time_str, max_agents=max_agents)
        state = env.reset()
        done = False
        episode_reward = 0
        sensor_state = np.zeros(num_sensor)
        step_counter = 0
        while not done and step_counter < MAX_STEPS_PER_CLUSTER:
            actions = []
            for _ in range(num):
                action = agent.take_action(state)
                while sensor_state[action] == 1:
                    action = agent.take_action(state)
                sensor_state[action] = 1
                actions.append(action)
            next_state, reward, done, energy = env.step(actions)
            total_energy += energy
            episode_reward += reward
            state = next_state
            step_counter += 1
        total_reward += episode_reward
    with open('SAC_enery.txt', 'a') as f:
        f.write(str(total_energy) + '\n')
    with open('SAC_reward.txt', 'a') as f:
        f.write(str(total_reward) + '\n')

# ----------------------------- 主程序 ---------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter,
                                     description="FedAsyn (Asynchronous Federated Learning)")
    parser.add_argument('-g', '--gpu', type=str, default='0', help='gpu id to use(e.g. 0,1,2,3)')
    parser.add_argument('-nc', '--num_of_clients', type=int, default=20, help='number of the clients')
    parser.add_argument('-E', '--epoch', type=int, default=5, help='local train epoch')
    parser.add_argument('-B', '--batchsize', type=int, default=10, help='local train batch size')
    parser.add_argument('-mn', '--model_name', type=str, default='mnist_2nn', help='the model to train')
    parser.add_argument('-lr', "--learning_rate", type=float, default=0.01, help="learning rate")
    parser.add_argument('-vf', "--val_freq", type=int, default=5, help="model validation frequency")
    parser.add_argument('-sf', '--save_freq', type=int, default=20, help='global model save frequency')
    parser.add_argument('-ncomm', '--num_comm', type=int, default=10, help='number of communications')
    parser.add_argument('-sp', '--save_path', type=str, default='./checkpoints', help='the saving path of checkpoints')
    parser.add_argument('-iid', '--IID', type=int, default=0, help='the way to allocate data to clients')
    args = parser.parse_args()
    args = args.__dict__

    # 清空目标文件（与propose一致）
    target_files = [
        "SAC_reward.txt",
        "SAC_enery.txt",
        "Propose_aoi.txt",
        "num_clusters.txt"
    ]
    for file in target_files:
        clear_file_content(file)
    os.system('python tools/fuzhi6.py')
    os.system('python tools/fuzhi.py')
    os.system('python tools/fuzhi3.py')
    if not os.path.exists("local"):
        os.makedirs("local")
    if not os.path.exists("global"):
        os.makedirs("global")

    ensure_model_exists()

    test_txt = open("test_accuracy_FedAsyn.txt", mode="a")
    test_mkdir(args['save_path'])
    os.environ['CUDA_VISIBLE_DEVICES'] = args['gpu']
    dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    # 初始化模型
    net = None
    if args['model_name'] == 'mnist_2nn':
        net = Mnist_2NN()
    elif args['model_name'] == 'mnist_cnn':
        net = Mnist_CNN()
    elif args['model_name'] == 'cifar_cnn':
        net = Cifar_CNN()
    elif args['model_name'] == 'wideResNet':
        net = WideResNet(depth=28, num_classes=10).to(dev)
    net = net.to(dev)
    loss_func = F.cross_entropy
    opti = optim.Adam(net.parameters(), lr=args['learning_rate'])

    uav_num = 20
    index = np.arange(uav_num + 1)
    # 首次初始化客户端
    try:
        myClients, testDataLoader = init_clients(
            dataset_name='mnist',
            iid_flag=args['IID'],
            client_num=uav_num + 1,
            device=dev,
            index_arr=index,
            max_retry=MAX_RETRY
        )
    except Exception as e:
        print(f"初始化失败: {e}")
        restart_script()

    # 全局模型参数
    global_parameters = {k: v.clone() for k, v in net.state_dict().items()}

    # 读取初始聚类数（即便异步聚合不使用，但后续SAC推理需要）
    num_clusters = 0
    with open("clusters.txt", 'r') as f:
        num_clusters = sum(1 for _ in f)

    oo = 0  # 已完成的总轮数（每个完整轮次：处理完所有客户端）
    # 主训练循环（200轮，与propose一致）
    while oo < 200:
        round_success = False
        while not round_success:
            round_start_time = time.time()
            try:
                # 读取无人机当前数据量（用于排序，实现异步顺序）
                with open('../uav_data.txt', 'r') as f:
                    ud_lines = f.readlines()
                ud_values = [int(line.strip()) for line in ud_lines[:uav_num]]
                # 按数据量升序排序，数据量最小的优先训练（模拟异步到达）
                sorted_indices = np.argsort(ud_values)  # 返回索引排序
                order = [int(idx) + 1 for idx in sorted_indices]   # 客户端编号从1开始

                clients_in_comm = [f'client{i}' for i in order]
                total_tasks = len(clients_in_comm) + 4    # 客户端训练+后续步骤
                pbar = tqdm(total=total_tasks, desc=f"Round {oo+1} (Async)", unit="task", delay=0.05, leave=True)

                # 异步聚合：每个客户端到达后立即训练并更新全局模型
                current_global = {k: v.clone() for k, v in global_parameters.items()}
                w = 1   # 已处理客户端计数，用于平均
                for client_name in clients_in_comm:
                    # 超时检查
                    if time.time() - round_start_time > ROUND_TIMEOUT:
                        raise TimeoutError(f"第 {oo+1} 轮超时 ({ROUND_TIMEOUT}秒)")

                    # 本地训练
                    local_params, _ = myClients.clients_set[client_name].localUpdate(
                        args['epoch'], len(clients_in_comm), net, loss_func, opti, current_global
                    )
                    # 保存本地参数
                    w_idx = int(client_name.split('t')[1])
                    torch.save(local_params, f"local/para{w_idx}.pth")

                    # 异步更新：新参数与当前全局参数加权平均
                    if w == 1:
                        current_global = {k: v.clone() for k, v in local_params.items()}
                    else:
                        for var in current_global:
                            current_global[var] = (current_global[var] * (w-1) + local_params[var]) / w
                    w += 1
                    pbar.update(1)

                    # 每聚合一个客户端立即测试当前全局模型
                    net.load_state_dict(current_global, strict=True)
                    sum_accu = 0
                    num = 0
                    with torch.no_grad():
                        for data, label in testDataLoader:
                            data, label = data.to(dev), label.to(dev)
                            preds = torch.argmax(net(data), dim=1)
                            sum_accu += (preds == label).float().mean()
                            num += 1
                    acc = sum_accu / num


                # 更新全局参数
                global_parameters = current_global

                # 聚合完所有客户端后，进行强化学习推理
                if time.time() - round_start_time > ROUND_TIMEOUT:
                    raise TimeoutError(f"第 {oo+1} 轮在SAC推理前超时")
                run_sac_inference(max_agents=20, num_sensor=100, time_limit=200)
                pbar.update(1)  # SAC推理消耗几个任务步

                # 计算本轮的总能量、奖励、数据量等
                cluster_num = 0
                with open("clusters.txt", 'r') as f:
                    cluster_num = sum(1 for _ in f)
                total_energy = 0.0
                if os.path.exists('SAC_enery.txt'):
                    lines = open('SAC_enery.txt', 'r').readlines()
                    if lines and cluster_num > 0:
                        total_energy = sum(float(line.strip()) for line in lines[-cluster_num:])
                with open('../uav_data_reward.txt', 'r') as f:
                    uav_data_lines = f.readlines()
                total_data = sum(int(line.strip()) for line in uav_data_lines if line.strip().isdigit())
                current_aoi = 0.0
                if os.path.getsize('AOI.txt') > 0:
                    current_aoi = float(open('AOI.txt', 'r').readline().strip())
                current_reward = 0.0
                if os.path.getsize('SAC_reward.txt') > 0:
                    current_reward = float(open('SAC_reward.txt', 'r').readlines()[-1].strip())

                # 再次测试最终准确率
                net.load_state_dict(global_parameters, strict=True)
                sum_accu = 0
                num = 0
                with torch.no_grad():
                    for data, label in testDataLoader:
                        data, label = data.to(dev), label.to(dev)
                        preds = torch.argmax(net(data), dim=1)
                        sum_accu += (preds == label).float().mean()
                        num += 1
                final_acc = sum_accu / num
                pbar.update(1)

                # 输出与保存
                if oo == 0:
                    tqdm.write(f'round{oo+1} | energy:{total_energy:.2f} | AOI:{current_aoi:.2f} | reward:{current_reward:.2f} | data_volume:{total_data}')
                    test_txt.write(f"round{oo+1}\taccuracy:{final_acc:.4f}\tenergy:{total_energy:.2f}\tAOI:{current_aoi:.2f}\treward:{current_reward:.2f}\tdata:{total_data}\n")
                else:
                    tqdm.write(f'round{oo+1} | accuracy:{final_acc:.4f} | energy:{total_energy:.2f} | AOI:{current_aoi:.2f} | reward:{current_reward:.2f} | data_volume:{total_data}')
                    test_txt.write(f"round{oo+1}\taccuracy:{final_acc:.4f}\tenergy:{total_energy:.2f}\tAOI:{current_aoi:.2f}\treward:{current_reward:.2f}\tdata:{total_data}\n")

                # 保存模型（按频率）
                if (oo + 1) % args['save_freq'] == 0:
                    torch.save(net, os.path.join(args['save_path'],
                                                 f"{args['model_name']}_num_comm{oo}_E{args['epoch']}_B{args['batchsize']}_lr{args['learning_rate']}_num_clients{args['num_of_clients']}_cf{len(clients_in_comm)/args['num_of_clients']}"))

                # 环境重置
                os.system('python tools/fuzhi1.py')
                os.system('python tools/fuzhi4.py')
                os.system('python tools/fuzhi5.py')
                os.system('python clustering.py')          # 重新聚类
                pbar.update(1)
                with open('../uav_data.txt', 'r+') as f:
                    flist = f.readlines()
                    for fu_0 in range(20):
                        flist[fu_0] = '0\n'
                    f.seek(0)
                    f.writelines(flist)
                    f.truncate()
                with open('start_time.txt', 'r+') as f:
                    flist = f.readlines()
                    cc = int(flist[0].strip()) + 400
                    flist[0] = f"{cc}\n"
                    f.seek(0)
                    f.writelines(flist)
                    f.truncate()
                pbar.update(1)
                # 重新初始化客户端
                try:
                    myClients, testDataLoader = init_clients(
                        dataset_name='mnist',
                        iid_flag=args['IID'],
                        client_num=uav_num + 1,
                        device=dev,
                        index_arr=np.arange(uav_num + 1),
                        max_retry=MAX_RETRY
                    )
                except Exception as e:
                    print(f"重新初始化客户端失败: {e}")
                    restart_script()
                pbar.update(1)

                pbar.close()
                round_success = True
                oo += 1
                sys.stdout.flush()

            except TimeoutError as e:
                print(f"\n超时异常: {e}")
                print(f"正在重新执行第 {oo+1} 轮...\n")
                time.sleep(1)
                continue
            except Exception as e:
                print(f"\n第 {oo+1} 轮发生未知错误: {e}")
                print("将重新执行本轮...")
                time.sleep(1)
                continue

    test_txt.close()
    total_energy_sum = 0.0
    if os.path.exists('SAC_enery.txt'):
        total_energy_sum = sum(float(line.strip()) for line in open('SAC_enery.txt', 'r').readlines())
    print(f"SAC/FedAsyn-total_energy={total_energy_sum}")