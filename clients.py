import numpy as np
from torch.utils.data import TensorDataset
from torch.utils.data import DataLoader
from getData import GetDataSet
import torch


# client类(单无人机)
# localUpdate方法：加载全局参数→本地迭代训练→反向传播→更新本地参数；
# 支持自定义本地轮数、批次大小，适配无人机算力差异；
class client(object):
    def __init__(self, trainDataSet, dev):
        # 训练数据集
        self.train_ds = trainDataSet
        # 训练设备
        self.dev = dev
        # 训练数据载入
        self.train_dl = None
        # 本地参数
        self.local_parameters = None

    # 本地更新
    def localUpdate(self, localEpoch, localBatchSize, Net, lossFun, opti, global_parameters):
        # 加载当前通信中最新全局参数,传入网络模型，并加载当前通讯中最全局参数
        # 簇内模型是其相邻客户端上一轮训练好的模型加权聚合后给他的全局模型
        Net.load_state_dict(global_parameters, strict=True)
        # 载入客户端自有数据集,加载本地数据,localBatchSize表示一次性读取多少个数据,shuffle为true表示下一轮迭代会把数据打乱
        self.train_dl = DataLoader(self.train_ds, batch_size=localBatchSize, shuffle=True)
        # 设置迭代次数,localEpoch表示局部训练最大迭代次数
        LL = 0
        for epoch in range(localEpoch):
            # 遍历载入的数据集的数据和标签
            for data, label in self.train_dl:
                # 将数据和标签内容赋值给训练设备，即将数据和标签加载到GPU上
                data, label = data.to(self.dev), label.to(self.dev)
                # 模型上传入数据
                preds = Net(data)
                # 计算损失函数
                loss = lossFun(preds, label)
                LL = loss + LL
                # 反向传播
                loss.backward()
                # 计算梯度，并更新梯度
                opti.step()
                # 将梯度归零，初始化梯度
                opti.zero_grad()

        # 返回当前客户端基于自己的数据训练得到的新的模型参数
        return Net.state_dict(), LL

# ClientsGroup类（无人机集群）
# dataSetBalanceAllocation：读取无人机当前轮次采集的数据量，动态分配本地数据切片；
# 加载测试集，构建数据加载器；
# 支持 MNIST/CIFAR-10 双数据集切换
class ClientsGroup(object):
    def __init__(self, dataSetName, isIID, numOfClients, dev, indexOfClients):
        # 数据集名称
        self.data_set_name = dataSetName
        # 数据集是否符合独立同分布
        self.is_iid = isIID
        # 客户端数量
        self.num_of_clients = numOfClients
        # 训练设备
        self.dev = dev
        # 客户端序列
        self.clients_name = indexOfClients
        # 客户端名称
        self.clients_set = {}
        # 测试数据载入
        self.test_data_loader = None
        # 数据分配
        self.dataSetBalanceAllocation()

    def dataSetBalanceAllocation(self):
        # 得到已经被重新分配的数据
        # 对于mnist数据集
        with open('uav_data.txt', 'r') as f:
            ud = f.readlines()

        if self.data_set_name == 'mnist':
            # 获取数据集
            mnistDataSet = GetDataSet(self.data_set_name, self.is_iid)
            # 测试数据
            test_data = torch.tensor(mnistDataSet.test_data)
            # 测试数据标签
            test_label = torch.argmax(torch.tensor(mnistDataSet.test_label), dim=1)
            # 加载测试数据
            self.test_data_loader = DataLoader(TensorDataset(test_data, test_label), batch_size=1, shuffle=False)
            # 获取训练数据
            train_data = mnistDataSet.train_data
            # 获取训练数据标签
            train_label = mnistDataSet.train_label
            # 将数据分配给每一个无人机
            for i in range(self.num_of_clients):
                # 给无人机分配切片
                k = int(int(ud[int(int(self.clients_name[i]) - 1)].strip()) * 2)
                # 然后将其划分为两个切片
                shard_size = k // 2
                if k < 20:
                    shard_size = 10
                shards_id = np.random.permutation(mnistDataSet.train_data_size // shard_size)
                shards_id1 = shards_id[i * 2]
                shards_id2 = shards_id[i * 2 + 1]
                data_shards1 = train_data[shards_id1 * shard_size: shards_id1 * shard_size + shard_size]
                data_shards2 = train_data[shards_id2 * shard_size: shards_id2 * shard_size + shard_size]
                label_shards1 = train_label[shards_id1 * shard_size: shards_id1 * shard_size + shard_size]
                label_shards2 = train_label[shards_id2 * shard_size: shards_id2 * shard_size + shard_size]
                local_data, local_label = np.vstack((data_shards1, data_shards2)), np.vstack(
                    (label_shards1, label_shards2))
                local_label = np.argmax(local_label, axis=1)
                someone = client(TensorDataset(torch.tensor(local_data), torch.tensor(local_label)), self.dev)
                self.clients_set['client{}'.format(i)] = someone
        # 对于cifar10数据集
        elif self.data_set_name == 'cifar10':
            # 获取数据集
            cifar10DataSet = GetDataSet(self.data_set_name, self.is_iid)
            # 测试数据
            test_data = torch.tensor(cifar10DataSet.test_data)
            # 测试数据标签
            test_label = torch.argmax(torch.tensor(cifar10DataSet.test_label), dim=1)
            # 加载测试数据
            self.test_data_loader = DataLoader(TensorDataset(test_data, test_label), batch_size=1, shuffle=False)
            # 获取训练数据
            train_data = cifar10DataSet.train_data
            # 获取训练数据标签
            train_label = cifar10DataSet.train_label
            # 将数据分配给每一个无人机
            for i in range(self.num_of_clients):
                # 给无人机分配切片
                k = int(ud[int(self.clients_name[i] - 1)])
                # 然后将其划分为两个切片
                shard_size = k // 2
                shards_id = np.random.permutation(cifar10DataSet.train_data_size // shard_size)
                shards_id1 = shards_id[i * 2]
                shards_id2 = shards_id[i * 2 + 1]
                data_shards1 = train_data[shards_id1 * shard_size: shards_id1 * shard_size + shard_size]
                data_shards2 = train_data[shards_id2 * shard_size: shards_id2 * shard_size + shard_size]
                label_shards1 = train_label[shards_id1 * shard_size: shards_id1 * shard_size + shard_size]
                label_shards2 = train_label[shards_id2 * shard_size: shards_id2 * shard_size + shard_size]
                local_data, local_label = np.vstack((data_shards1, data_shards2)), np.vstack(
                    (label_shards1, label_shards2))
                local_label = np.argmax(local_label, axis=1)
                someone = client(TensorDataset(torch.tensor(local_data), torch.tensor(local_label)), self.dev)
                self.clients_set['client{}'.format(i)] = someone


if __name__ == "__main__":
    index = [2, 3, 4, 8, 20]
    '''MyClients = ClientsGroup('mnist', True, 5, 1,index)
    print('client0')
    print(MyClients.clients_set['client0'].train_ds[0:50])
    print('client1')
    print(MyClients.clients_set['client1'].train_ds[0:50])
    print('client2')
    print(MyClients.clients_set['client2'].train_ds[0:50])
    print('client3')
    print(MyClients.clients_set['client3'].train_ds[0:100])
    print('client4')
    print(MyClients.clients_set['client4'].train_ds[0:50])'''
    CiClients = ClientsGroup('cifar10', True, 5, 1, index)
    print('client0')
    print(CiClients.clients_set['client0'].train_ds[0:50])
    print('client1')
    print(CiClients.clients_set['client1'].train_ds[0:50])
    print('client2')
    print(CiClients.clients_set['client2'].train_ds[0:50])
    print('client3')
    print(CiClients.clients_set['client3'].train_ds[0:100])
    print('client4')
    print(CiClients.clients_set['client4'].train_ds[0:450])
