import numpy as np
import gzip
import os
import torchvision
from torchvision import transforms as transforms


class GetDataSet(object):
    def __init__(self, dataSetName, isIID):
        self.name = dataSetName
        self.train_data = None
        self.train_label = None
        self.train_data_size = None
        self.test_data = None
        self.test_label = None
        self.test_data_size = None
        self._index_in_train_epoch = 0

        if self.name == 'mnist':
            self.mnistDataSetConstruct(isIID)
        elif self.name == 'cifar10':
            self.cifar10DataSetConstruct(isIID)
        else:
            pass

    def mnistDataSetConstruct(self, isIID):
        data_dir = r'.\data\MNIST'
        train_images_path = os.path.join(data_dir, 'train-images-idx3-ubyte.gz')
        train_labels_path = os.path.join(data_dir, 'train-labels-idx1-ubyte.gz')
        test_images_path = os.path.join(data_dir, 't10k-images-idx3-ubyte.gz')
        test_labels_path = os.path.join(data_dir, 't10k-labels-idx1-ubyte.gz')

        train_images = extract_images(train_images_path)
        train_labels = extract_labels(train_labels_path)
        test_images = extract_images(test_images_path)
        test_labels = extract_labels(test_labels_path)

        assert train_images.shape[0] == train_labels.shape[0]
        assert test_images.shape[0] == test_labels.shape[0]

        self.train_data_size = train_images.shape[0]
        self.test_data_size = test_images.shape[0]

        assert train_images.shape[3] == 1
        assert test_images.shape[3] == 1

        # 展平： (N,28,28,1) -> (N,784)
        train_images = train_images.reshape(train_images.shape[0], -1)
        test_images = test_images.reshape(test_images.shape[0], -1)

        train_images = train_images.astype(np.float32)
        train_images = np.multiply(train_images, 1.0 / 255.0)
        test_images = test_images.astype(np.float32)
        test_images = np.multiply(test_images, 1.0 / 255.0)

        if isIID:
            order = np.arange(self.train_data_size)
            np.random.shuffle(order)
            self.train_data = train_images[order]
            self.train_label = train_labels[order]
        else:
            labels = np.argmax(train_labels, axis=1)
            order = np.argsort(labels)
            self.train_data = train_images[order]
            self.train_label = train_labels[order]

        self.test_data = test_images
        self.test_label = test_labels

    def cifar10DataSetConstruct(self, isIID):
        # 注意：transform 不影响 .data 属性，仅用于迭代返回，此处可简化
        train_set = torchvision.datasets.CIFAR10(
            root='./data', train=True, download=True,
            transform=transforms.ToTensor()
        )
        test_set = torchvision.datasets.CIFAR10(
            root='./data', train=False, download=True,
            transform=transforms.ToTensor()
        )

        # 原始数据形状：(50000, 32, 32, 3)  uint8
        train_data = train_set.data
        train_label = np.array(train_set.targets)          # (50000,)
        test_data = test_set.data
        test_label = np.array(test_set.targets)

        # 将标签转为 one-hot
        train_labels = np.zeros((train_data.shape[0], 10), dtype=np.float32)
        train_labels[np.arange(train_data.shape[0]), train_label] = 1
        test_labels = np.zeros((test_data.shape[0], 10), dtype=np.float32)
        test_labels[np.arange(test_data.shape[0]), test_label] = 1

        self.train_data_size = train_data.shape[0]
        self.test_data_size = test_data.shape[0]

        # 展平图像： (N,32,32,3) -> (N,3072)
        train_images = train_data.reshape(train_data.shape[0], -1)
        test_images = test_data.reshape(test_data.shape[0], -1)

        # 归一化到 [0,1]
        train_images = train_images.astype(np.float32) / 255.0
        test_images = test_images.astype(np.float32) / 255.0

        if isIID:
            order = np.arange(self.train_data_size)
            np.random.shuffle(order)
            self.train_data = train_images[order]
            self.train_label = train_labels[order]
        else:
            # 按标签排序，实现 non-IID 划分
            order = np.argsort(train_label)
            self.train_data = train_images[order]
            self.train_label = train_labels[order]

        self.test_data = test_images
        self.test_label = test_labels


def _read32(bytestream):
    dt = np.dtype(np.uint32).newbyteorder('>')
    return np.frombuffer(bytestream.read(4), dtype=dt)[0]


def extract_images(filename):
    with gzip.open(filename) as bytestream:
        magic = _read32(bytestream)
        if magic != 2051:
            raise ValueError('Invalid magic number %d in MNIST image file: %s' % (magic, filename))
        num_images = _read32(bytestream)
        rows = _read32(bytestream)
        cols = _read32(bytestream)
        buf = bytestream.read(rows * cols * num_images)
        data = np.frombuffer(buf, dtype=np.uint8)
        data = data.reshape(num_images, rows, cols, 1)
        return data


def dense_to_one_hot(labels_dense, num_classes=10):
    num_labels = labels_dense.shape[0]
    index_offset = np.arange(num_labels) * num_classes
    labels_one_hot = np.zeros((num_labels, num_classes))
    labels_one_hot.flat[index_offset + labels_dense.ravel()] = 1
    return labels_one_hot


def extract_labels(filename):
    with gzip.open(filename) as bytestream:
        magic = _read32(bytestream)
        if magic != 2049:
            raise ValueError('Invalid magic number %d in MNIST label file: %s' % (magic, filename))
        num_items = _read32(bytestream)
        buf = bytestream.read(num_items)
        labels = np.frombuffer(buf, dtype=np.uint8)
        return dense_to_one_hot(labels)


if __name__ == "__main__":
    print('MNIST dataset:')
    mnistDataSet = GetDataSet('mnist', True)
    print('the shape of the train data set is {}'.format(mnistDataSet.train_data.shape))
    print('the shape of the test data set is {}'.format(mnistDataSet.test_data.shape))

    print('CIFAR10 dataset:')
    cifar10DataSet = GetDataSet('cifar10', True)
    print('the shape of the train data set is {}'.format(cifar10DataSet.train_data.shape))
    print('the shape of the test data set is {}'.format(cifar10DataSet.test_data.shape))