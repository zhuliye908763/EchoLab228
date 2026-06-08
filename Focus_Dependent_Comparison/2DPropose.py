import math
import os
import argparse
from tqdm import tqdm
import numpy as np
import torch
import torch.nn.functional as F
from torch import optim
from Models import Mnist_2NN, Mnist_CNN, Cifar_CNN
from clients import ClientsGroup, client
from model.WideResNet import WideResNet
import warnings
import sys
import time
import random
import subprocess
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
ROUND_TIMEOUT = 600  # 每一轮最大允许秒数，超过则重新执行本轮

# 模型存在性检查与自动训练
def ensure_model_exists():
    model_path = "data_sac_models/sac_model_global_best.pth"
    if os.path.exists(model_path):
        print("全局SAC模型已存在，直接加载。")
        return True
    else:
        print("未找到全局SAC模型，正在运行 text_SData.py 进行训练...")
        if not os.path.exists("clusters.txt"):
            raise FileNotFoundError("clusters.txt 不存在，无法训练强化学习模型，请先运行聚类脚本。")
        result = subprocess.run(['python', 'text_SData.py'])
        if result.returncode != 0:
            print("训练失败，错误信息请查看上方输出", file=sys.stderr)
            raise RuntimeError("无法训练SAC模型，请检查 text_SData.py 是否能正常运行")
        else:
            print("SAC模型训练完成。")
            return True

def clear_file_content(file_path):
    try:
        with open(file_path, 'w', encoding='utf-8') as f:
            f.truncate(0)
    except Exception as e:
        print(f"清空文件 {file_path} 失败: {e}", file=sys.stderr)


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

# 创建一个解析器

parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter, description="D2DFed")
# 多gpu时，给gpu编号
parser.add_argument('-g', '--gpu', type=str, default='0', help='gpu id to use(e.g. 0,1,2,3)')
# parser.add_argument('-g', '--gpu', type=str, default='0', help='gpu id to use(e.g. 0,1,2,3)')
parser.add_argument('-nc', '--num_of_clients', type=int, default=20, help='numer of the clients')
# parser.add_argument('-cf', '--cfraction', type=float, default=0.1, help='C fraction, 0 means 1 client, 1 means total clients')
# E表示客户端更新本地模型的参数时，在本地数据集上训练E轮
parser.add_argument('-E', '--epoch', type=int, default=5, help='local train epoch')
# B表示客户端更新本地模型的参数时，本地数据集batch大小
parser.add_argument('-B', '--batchsize', type=int, default=10, help='local train batch size')
# 模型名称,默认为mnist_2nn
parser.add_argument('-mn', '--model_name', type=str, default='mnist_2nn', help='the model to train')
# 学习率
parser.add_argument('-lr', "--learning_rate", type=float, default=0.01, help="learning rate, \
                    use value from origin paper as default")
# 模型验证频率（通信）
parser.add_argument('-vf', "--val_freq", type=int, default=5, help="model validation frequency(of communications)")
# 全局模型保存频率
parser.add_argument('-sf', '--save_freq', type=int, default=20, help='global model save frequency(of communication)')
# 通信次数
parser.add_argument('-ncomm', '--num_comm', type=int, default=10, help='number of communications')
# sp表示保存路径，checkpoint不仅保存模型的参数，优化器参数，还有loss，epoch等（相当于一个保存模型的文件夹）
parser.add_argument('-sp', '--save_path', type=str, default='./checkpoints', help='the saving path of checkpoints')
# 将数据分配给客户端的方法，默认为iid
parser.add_argument('-iid', '--IID', type=int, default=0, help='the way to allocate data to clients')
Infinite = 10000


def find(key, data1):
    for i in range(len(data1)):
        if int(data1[i].split('t')[1]) == key:
            return i
    return 0


def uudistant(u_x, u_y, num):
    uudis = np.zeros((num, num), float)
    for i in range(0, num):
        for j in range(0, num):
            if i == j:
                uudis[i][j] = Infinite
            else:
                uudis[i][j] = float(
                    math.sqrt((float(u_x[j]) - float(u_x[i])) ** 2 + (float(u_y[j]) - float(u_y[i])) ** 2))
                uudis[i][j] = '%.2f' % uudis[i][j]
    return uudis


def test_mkdir(path):
    if not os.path.isdir(path):
        os.mkdir(path)


def init_clients(dataset_name, iid_flag, client_num, device, index_arr, max_retry=10):
    if dataset_name == "mnist":
        mnist_path = os.path.join(os.getcwd(), "../data", "mnist")
        if not os.path.exists(mnist_path):
            raise FileNotFoundError(f"MNIST数据集路径不存在: {mnist_path}，请先下载数据集！")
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
            # print(f"客户端初始化失败 (尝试 {retry_count}/{max_retry}): {e}")
            time.sleep(min(0.2 * (2 ** (retry_count - 1)), 2.0))
    raise RuntimeError(f"客户端初始化失败！已重试{max_retry}次，请检查数据集或客户端配置。")

# 加载预训练的全局SAC模型
def run_sac_inference(max_agents=20, num_sensor=100, time_limit=200):
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    base_x, base_y = 50, 50
    total_energy = 0
    total_reward = 0
    model_path = "data_sac_models/sac_model_global_best.pth"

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
        from RL_env_Data import EnvUav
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


# 重启脚本
def restart_script():
    # 重新启动当前脚本，传递原始命令行参数
    print("客户端初始化失败，正在重新启动脚本...")
    time.sleep(2)  # 短暂延迟，避免疯狂重启
    subprocess.run([sys.executable, __file__] + sys.argv[1:])
    sys.exit(0)


if __name__ == "__main__":
    args = parser.parse_args()
    args = args.__dict__
    test_txt = open("test_accuracy_Propose.txt", mode="a")
    test_mkdir(args['save_path'])
    os.environ['CUDA_VISIBLE_DEVICES'] = args['gpu']
    dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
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
    # 交叉熵作为损失函数
    loss_func = F.cross_entropy
    # 优化算法的，使用Adam下降法
    opti = optim.Adam(net.parameters(), lr=args['learning_rate'])
    # 创建Clients群
    uav_num = 20
    index = np.zeros(uav_num + 1)
    for i in range(0, uav_num + 1):
        index[i] = i
    # 第一次初始化客户端，失败则重启
    try:
        myClients, testDataLoader = init_clients(
            dataset_name='mnist',
            iid_flag=args['IID'],
            client_num=uav_num + 1,
            device=dev,
            index_arr=index,
            max_retry=10
        )
    except Exception as e:
        print(f"初始化失败: {e}")
        restart_script()




    # 得到全局的参数
    global_parameters = {k: v.clone() for k, v in net.state_dict().items()}
    Global_parameters = {k: v.clone() for k, v in net.state_dict().items()}
    num_clusters = 0
    with open("clusters.txt", 'r') as fileHandler:
        for line in fileHandler:
            num_clusters += 1
    k = 0
    oo = 0
    total_pbar = None
    # 主训练循环，包含超时重试
    while oo < 200:
        round_success = False
        while not round_success:
            round_start_time = time.time()
            try:
                # 重置本轮所需的状态变量
                k = 0
                total_pbar = None
                # 重新读取簇的数量
                num_clusters = 0
                with open("clusters.txt", 'r') as fileHandler:
                    for line in fileHandler:
                        num_clusters += 1
                # 本轮内部循环：依次处理每个簇
                while k < num_clusters:
                    # 检查是否超时
                    if time.time() - round_start_time > ROUND_TIMEOUT:
                        raise TimeoutError(f"第 {oo+1} 轮超时 ({ROUND_TIMEOUT}秒)，将重新执行本轮")
                    if k == 0:
                        print(f"===== communicate round {oo + 1} =====")
                        sys.stdout.flush()
                        total_tasks = num_clusters * 2 + 10
                        total_pbar = tqdm(
                            total=total_tasks,
                            desc=f"Round {oo + 1} Total",
                            unit="task",
                            delay=0.05,
                            leave=True,
                            position=0
                        )
                    with open("clusters.txt", "r") as f:
                        lines = f.readlines()[k]
                        order = list(map(int, lines.strip().split()))
                    clients_in_comm = ['client{}'.format(i) for i in order]
                    sum_parameters = None
                    Sum_parameters = None
                    with open('../uav_x.txt', 'r') as f:
                        ux = f.readlines()
                    with open('../uav_y.txt', 'r') as f:
                        uy = f.readlines()
                    with open('../uav_data.txt', 'r') as f:
                        ud = f.readlines()
                    dis = uudistant(ux, uy, uav_num)
                    weight = np.zeros((len(order), len(order)))
                    for c in range(len(order)):
                        for d in range(len(order)):
                            if c == d:
                                weight[c][d] = 1
                        # D2D剪枝1（剪掉数据速率发送低的链路）
                        if len(order) > 2:
                            find1 = np.zeros((len(order), len(order)))
                            for ii in range(len(order)):
                                for jj in range(len(order)):
                                    if ii == jj:
                                        find1[ii][jj] = 0
                                    else:
                                        find1[ii][jj] = int(dis[int(order[ii]) - 1][int(order[jj]) - 1]) * int(
                                            ud[int(order[ii]) - 1])
                            z = np.where(find1 == np.max(find1))
                            if int(ud[z[0][0]]) < 3500:
                                weight[int(z[0][0])][int(z[1][0])] = 1
                            if int(ud[z[1][0]]) < 3500:
                                weight[int(z[1][0])][int(z[0][0])] = 1
                            # D2D剪枝2（被识别为过欠拟合的客户端）
                            #  增加数据量, 大部分过拟合产生的原因是因为数据量太少了. 如果我们有成千上万的数据, 线也会慢慢被拉直, 变得没那么扭曲
                            # dropout方法解决过欠拟合问题（参考来源https://blog.csdn.net/willduan1/article/details/53070777）
                            # https://blog.csdn.net/LEEANG121/article/details/102710769
                            for ee in range(len(order)):
                                if int(ud[int(order[ee]) - 1]) <= 1000:
                                    for kk in range(len(order)):
                                        if int(ud[int(order[ee]) - 1]) == 0:
                                            weight[ee][kk] = 1
                                            continue
                                        if int(int(ud[kk]) / int(ud[int(order[ee]) - 1])) >= 2 and int(
                                                int(ud[kk]) / int(ud[int(order[ee]) - 1])) >= 5:
                                            weight[ee][kk] = 1
                    for client in clients_in_comm:
                        # 超时检查
                        if time.time() - round_start_time > ROUND_TIMEOUT:
                            raise TimeoutError(f"第 {oo+1} 轮在本地训练阶段超时")
                        local_parameters, ll = myClients.clients_set[client].localUpdate(
                            args['epoch'], len(order), net, loss_func, opti, global_parameters
                        )
                        w = int(client.split('t')[1])
                        torch.save(local_parameters, f"local/para{w}.pth")
                        # D2D剪枝3（减去模型梯度改变小）
                        if len(order) > 2 and (ll >= 20 or ll <= 2):
                            for ff in range(len(order)):
                                weight[order.index(int(client.split('t')[1]))][ff] = 1
                    if total_pbar:
                        total_pbar.update(1)
                    enery = 0
                    cl_ux = np.zeros(len(order))
                    cl_uy = np.zeros(len(order))
                    for kko in range(len(order)):
                        with open("../uav_x.txt", "r") as f:
                            cl_ux[kko] = int(float(f.readlines()[int(order[kko]) - 1]))
                    for kky in range(len(order)):
                        with open("../uav_y.txt", "r") as f:
                            cl_uy[kky] = int(float(f.readlines()[int(order[kky]) - 1]))
                    for euy in range(len(order)):
                        for kuy in range(len(order)):
                            if weight[euy][kuy] == 0:
                                enery += math.sqrt((cl_ux[euy] - cl_ux[kuy]) ** 2 + (cl_uy[euy] - cl_uy[kuy]) ** 2) * 10
                    with open('SAC_enery.txt', 'a') as file:
                        file.write(str(enery) + '\n')
                    total = 0
                    for client in clients_in_comm:
                        w = int(client.split('t')[1])
                        local_parameters = torch.load(f"local/para{w}.pth")
                        if sum_parameters is None:
                            sum_parameters = {k: v.clone() for k, v in local_parameters.items()}
                        else:
                            for var in sum_parameters:
                                sum_parameters[var] += local_parameters[var]
                    if total_pbar:
                        total_pbar.update(1)
                    total = len(order)
                    for var in global_parameters:
                        global_parameters[var] = sum_parameters[var] / total
                    torch.save(global_parameters, f"global/para{k}.pth")
                    # 检查是否为最后一个簇
                    if (k + 1) == num_clusters:
                        all_sum = sum(range(1, num_clusters + 1))
                        hight = np.zeros(num_clusters)
                        state_arr = np.zeros(num_clusters)
                        ct_data = np.zeros(num_clusters)
                        for iy in range(num_clusters):
                            with open("clusters.txt", "r") as f:
                                order1 = list(map(int, f.readlines()[iy].strip().split()))
                            for ix in range(len(order1)):
                                ct_data[iy] += int(ud[int(order1[ix]) - 1])
                            ct_data[iy] = int(ct_data[iy] / len(order1))
                        for gh in range(num_clusters):
                            for ol in range(num_clusters):
                                if ct_data[gh] > ct_data[ol]:
                                    hight[gh] += 1
                            if state_arr[int(hight[gh])] == 0:
                                state_arr[int(hight[gh])] = 1
                            else:
                                hight[gh] += 1
                            hight[gh] += 1
                        wpoi = 0
                        for iz in range(num_clusters):
                            iqw = next((iv for iv in range(len(hight)) if hight[iv] == iz + 1), 0)
                            global_parameters = torch.load(f"global/para{iqw}.pth")
                            if Sum_parameters is None:
                                Sum_parameters = {k: v.clone() for k, v in global_parameters.items()}
                            else:
                                for var in Sum_parameters:
                                    for iwi in range(int(iz + 1)):
                                        Sum_parameters[var] += global_parameters[var]
                                        wpoi += 1
                        for var in Global_parameters:
                            Global_parameters[var] = Sum_parameters[var] / all_sum
                        sum_accu = 0
                        num = 0
                        with torch.no_grad():
                            for data, label in testDataLoader:
                                net.load_state_dict(Global_parameters, strict=True)
                                data, label = data.to(dev), label.to(dev)
                                preds = torch.argmax(net(data), dim=1)
                                sum_accu += (preds == label).float().mean()
                                num += 1
                        # 强化学习推理
                        if time.time() - round_start_time > ROUND_TIMEOUT:
                            raise TimeoutError(f"第 {oo+1} 轮在SAC推理前超时")
                        total_steps = 10
                        run_sac_inference(max_agents=20, num_sensor=100, time_limit=200)
                        if total_pbar:
                            total_pbar.update(total_steps)
                        if total_pbar:
                            total_pbar.close()
                        time.sleep(0.01)
                        sys.stdout.flush()
                        total_pbar = None
                        if (oo + 1) % args['save_freq'] == 0:
                            torch.save(net, os.path.join(args['save_path'],
                                                         f"{args['model_name']}_num_comm{oo}_E{args['epoch']}_B{args['batchsize']}_lr{args['learning_rate']}_num_clients{args['num_of_clients']}_cf{len(order) / args['num_of_clients']}"))
                        os.system('python tools/fuzhi1.py')
                        os.system('python tools/fuzhi4.py')
                        os.system('python tools/fuzhi5.py')
                        os.system('python clustering.py')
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
                        # 重新初始化客户端，失败则重启脚本
                        try:
                            myClients, testDataLoader = init_clients(
                                dataset_name='mnist',
                                iid_flag=args['IID'],
                                client_num=uav_num + 1,
                                device=dev,
                                index_arr=np.arange(uav_num + 1),
                                max_retry=10
                            )
                        except Exception as e:
                            print(f"重新初始化客户端失败: {e}")
                            restart_script()


                        cluster_num = num_clusters
                        total_energy = sum([float(line.strip()) for line in
                                            open('SAC_enery.txt', 'r').readlines()[-cluster_num:]]) if cluster_num > 0 else 0
                        with open('../uav_data_reward.txt', 'r') as f:
                            uav_data_lines = f.readlines()
                        total_data = sum([int(line.strip()) for line in uav_data_lines if line.strip().isdigit()])
                        current_aoi = float(open('AOI.txt', 'r').readline().strip()) if os.path.getsize('AOI.txt') > 0 else 0
                        current_reward = float(open('SAC_reward.txt', 'r').readlines()[-1].strip()) if os.path.getsize(
                            'SAC_reward.txt') > 0 else 0
                        acc = sum_accu / num
                        if oo == 0:
                            tqdm.write(
                                f'round{oo + 1} |  energy:{total_energy:.2f} | AOI:{current_aoi:.2f} | reward:{current_reward:.2f} | data_volume:{total_data}')
                            test_txt.write(
                                f"round{oo + 1}\taccuracy:{acc:.4f}\tenergy:{total_energy:.2f}\tAOI:{current_aoi:.2f}\treward:{current_reward:.2f}\tdata:{total_data}\n")
                        else:
                            tqdm.write(
                                f'round{oo + 1} | accuracy:{acc:.4f} | energy:{total_energy:.2f} | AOI:{current_aoi:.2f} | reward:{current_reward:.2f} | data_volume:{total_data}')
                            test_txt.write(
                                f"round{oo + 1}\taccuracy:{acc:.4f}\tenergy:{total_energy:.2f}\tAOI:{current_aoi:.2f}\treward:{current_reward:.2f}\tdata:{total_data}\n")
                        round_success = True
                        k = 0
                        oo += 1
                        sys.stdout.flush()
                        break
                    else:
                        k += 1
                if not round_success and k >= num_clusters:
                    round_success = True
                    oo += 1
                    k = 0
            except TimeoutError as e:
                print(f"\n超时异常: {e}")
                print(f"正在重新执行第 {oo+1} 轮...\n")
                time.sleep(1)
                continue  # 重新开始当前轮
            except Exception as e:
                print(f"\n第 {oo+1} 轮发生未知错误: {e}")
                print("将重新执行本轮...")
                time.sleep(1)
                continue
        # 重新读取簇数量以用于下一轮
        num_clusters = 0
        with open("clusters.txt", 'r') as fileHandler:
            for line in fileHandler:
                num_clusters += 1
    test_txt.close()
    total_enery = sum([int(float(line.strip())) for line in open('SAC_enery.txt', 'r').readlines()])
    print(f"SAC/FedAT-total_enery={total_enery}")