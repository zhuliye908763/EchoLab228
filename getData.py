import numpy as np
import gzip
import os
import torchvision
from torchvision import transforms as transforms


class GetDataSet(object):
    def __init__(self, dataSetName, isIID):
        # 训练数据集名称
        self.name = dataSetName
        # 训练数据集
        self.train_data = None
        # 训练数据标签
        self.train_label = None
        # 训练数据集大小
        self.train_data_size = None
        # 测试数据集
        self.test_data = None
        # 测试数据标签
        self.test_label = None
        # 测试数据集大小
        self.test_data_size = None
        # 第N轮训练
        self._index_in_train_epoch = 0
        # 判断是否是minst数据
        if self.name == 'mnist':
            self.mnistDataSetConstruct(isIID)
        elif self.name == 'cifar10':
            self.cifar10DataSetConstruct(isIID)
        else:
            pass

    # 加载mnist的数据
    # 加载并预处理MNIST数据集，支持IID/非IID划分
    # 预处理步骤：解压数据→维度调整→归一化→标签独热编码→数据划分
    def mnistDataSetConstruct(self, isIID):
        # 存放mnist数据集文件夹
        data_dir = r'.\data\MNIST'
        # 训练图片路径
        train_images_path = os.path.join(data_dir, 'train-images-idx3-ubyte.gz')
        # 训练标签路径
        train_labels_path = os.path.join(data_dir, 'train-labels-idx1-ubyte.gz')
        # 测试图片路径
        test_images_path = os.path.join(data_dir, 't10k-images-idx3-ubyte.gz')
        # 测试标签路径
        test_labels_path = os.path.join(data_dir, 't10k-labels-idx1-ubyte.gz')
        # 提取训练图像至数组
        train_images = extract_images(train_images_path)
        # 提取训练标签至数组
        train_labels = extract_labels(train_labels_path)
        # 提取测试图像至数组
        test_images = extract_images(test_images_path)
        # 提取测试标签至数组
        test_labels = extract_labels(test_labels_path)
        # shape[0]读取矩阵第一维的长度index
        assert train_images.shape[0] == train_labels.shape[0]
        assert test_images.shape[0] == test_labels.shape[0]

        # 训练数据大小
        self.train_data_size = train_images.shape[0]
        self.test_data_size = test_images.shape[0]

        # shape[0]读取矩阵第三维的长度depth
        assert train_images.shape[3] == 1
        assert test_images.shape[3] == 1
        # 数据重组(60000,28*28)
        train_images = train_images.reshape(train_images.shape[0], train_images.shape[1] * train_images.shape[2])
        test_images = test_images.reshape(test_images.shape[0], test_images.shape[1] * test_images.shape[2])

        # 数组对应元素位置相乘
        train_images = train_images.astype(np.float32)
        train_images = np.multiply(train_images, 1.0 / 255.0)
        test_images = test_images.astype(np.float32)
        test_images = np.multiply(test_images, 1.0 / 255.0)

        # 根据是否为独立同分布，定义训练数据集、训练数据标签
        if isIID:
            # 如果是独立同分布，则把数据集打乱，再给每个客户端分配数据
            order = np.arange(self.train_data_size)
            np.random.shuffle(order)
            self.train_data = train_images[order]
            self.train_label = train_labels[order]
        else:
            # 如果不是独立同分布，则根据数据标签将数据集排序，再将数据集划分为大小为m的切片，给每个客户端分配n个切片
            labels = np.argmax(train_labels, axis=1)
            order = np.argsort(labels)
            self.train_data = train_images[order]
            self.train_label = train_labels[order]
        # 定义测试数据
        self.test_data = test_images
        # 定义测试数据标签
        self.test_label = test_labels


    # 加载cifar10的数据
    # 加载并预处理CIFAR10数据集，支持IID/非IID划分
    # 预处理步骤：数据增强→维度调整→归一化→标签独热编码→数据划分
    def cifar10DataSetConstruct(self, isIID):
        # 串联多个图片变换的操作
        train_transform = transforms.Compose([transforms.RandomHorizontalFlip(), transforms.ToTensor()])
        test_transform = transforms.Compose([transforms.ToTensor()])
        # 数据集的下载
        train_set = torchvision.datasets.CIFAR10(root='./data', train=True, download=False,
                                                 transform=train_transform)
        test_set = torchvision.datasets.CIFAR10(root='./data', train=False, download=False, transform=test_transform)
        # 训练数据、标签
        train_data = train_set.data
        train_label = train_set.targets
        train_label = np.array(train_label)
        train_labels = np.zeros((train_data.shape[0], train_data.shape[1]))
        for i in range(0, train_data.shape[0]):
            train_labels[i][train_label[i]] = 1
        # 测试数据、标签
        test_data = test_set.data
        test_label = test_set.targets
        test_label = np.array(test_label)
        test_labels = np.zeros((test_data.shape[0], test_data.shape[1]))
        for i in range(0, test_data.shape[0]):
                test_labels[i][test_label[i]] = 1
        # 训练数据集大小、测试数据集大小
        self.train_data_size = train_data.shape[0]
        self.test_data_size = test_data.shape[0]
        # 将训练集转化为（50000，32*32*3）矩阵
        train_images = train_data.reshape(train_data.shape[0],
                                          train_data.shape[1] * train_data.shape[2] * train_data.shape[3])
        test_images = test_data.reshape(test_data.shape[0],
                                        test_data.shape[1] * test_data.shape[2] * test_data.shape[3])
        # 归一化处理
        train_images = train_images.astype(np.float32)
        # 数组对应元素位置相乘
        train_images = np.multiply(train_images, 1.0 / 255.0)
        test_images = test_images.astype(np.float32)
        test_images = np.multiply(test_images, 1.0 / 255.0)
        if isIID:
            # 如果是独立同分布，则将50000个训练集随机打乱，再分配给客户端
            order = np.arange(self.train_data_size)
            np.random.shuffle(order)
            self.train_data = train_images[order]
            self.train_label = train_labels[order]
        else:
            # 如果不是独立同分布，则先对数据标签进行排序，再对数据集进行切片处理，切片大小为m，为每个客户端分配n个切片
            order = np.argsort(train_labels)
            self.train_data = train_images[order]
            self.train_label = train_labels[order]
        # 定义测试数据
        self.test_data = test_images
        # 定义测试数据标签
        self.test_label = test_labels

# 读取MNIST二进制文件的32位无符号整数
def _read32(bytestream):
    dt = np.dtype(np.uint32).newbyteorder('>')
    return np.frombuffer(bytestream.read(4), dtype=dt)[0]


def extract_images(filename):
    # 从MNIST的gz文件中提取图像数据，转为四维数组[index, y, x, depth]
    with gzip.open(filename) as bytestream:
        magic = _read32(bytestream)
        if magic != 2051:
            raise ValueError(
                'Invalid magic number %d in MNIST image file: %s' %
                (magic, filename))
        num_images = _read32(bytestream)
        rows = _read32(bytestream)
        cols = _read32(bytestream)
        buf = bytestream.read(rows * cols * num_images)
        data = np.frombuffer(buf, dtype=np.uint8)
        data = data.reshape(num_images, rows, cols, 1)
        return data


def dense_to_one_hot(labels_dense, num_classes=10):
    # 将类标签从标量转换为one-hot向量，使得标签格式和神经网络输出匹配
    num_labels = labels_dense.shape[0]
    index_offset = np.arange(num_labels) * num_classes
    labels_one_hot = np.zeros((num_labels, num_classes))
    labels_one_hot.flat[index_offset + labels_dense.ravel()] = 1
    return labels_one_hot


# 提取数据标签时，进行一热编码处理
def extract_labels(filename):
    # 提取标签到一维数组[index]
    with gzip.open(filename) as bytestream:
        magic = _read32(bytestream)
        if magic != 2049:
            raise ValueError(
                'Invalid magic number %d in MNIST label file: %s' %
                (magic, filename))
        num_items = _read32(bytestream)
        buf = bytestream.read(num_items)
        labels = np.frombuffer(buf, dtype=np.uint8)
        return dense_to_one_hot(labels)


if __name__ == "__main__":
    'test data set'
    print('MNIST dataset:')
    mnistDataSet = GetDataSet('mnist', True)  # test NON-IID
    if type(mnistDataSet.train_data) is np.ndarray and type(mnistDataSet.test_data) is np.ndarray and \
            type(mnistDataSet.train_label) is np.ndarray and type(mnistDataSet.test_label) is np.ndarray:
        print('the type of data is numpy ndarray')
    else:
        print('the type of data is not numpy ndarray')
    print('the shape of the train data set is {}'.format(mnistDataSet.train_data.shape))
    print('the shape of the test data set is {}'.format(mnistDataSet.test_data.shape))
    # print(mnistDataSet.train_label[0:100], mnistDataSet.train_label[11000:11100])
    print('CIFAR10 dataset:')
    cifar10DataSet = GetDataSet('cifar10', True)
    if type(cifar10DataSet.train_data) is np.ndarray and type(cifar10DataSet.test_data) is np.ndarray and \
            type(cifar10DataSet.train_label) is np.ndarray and type(cifar10DataSet.test_label) is np.ndarray:
        print('the type of data is numpy ndarray')
    else:
        print('the type of data is not numpy ndarray')
    print('the shape of the train data set is {}'.format(cifar10DataSet.train_data.shape))
    print('the shape of the test data set is {}'.format(cifar10DataSet.test_data.shape))
