# 分层聚类算法和k-means算法对比，数据预处理标准化和归一化对比
import os
import math
import random
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import numpy as np
import warnings

warnings.filterwarnings("ignore")
open('clusters.txt', 'w').close()
open('num_clusters.txt', 'w').close()
open('Propose_aoi.txt', 'w').close()
open('test_accuracy_Propose.txt', 'w').close()
with open('../uav_x.txt', 'r') as f:
    ux = f.readlines()  # 以列表形式返回所有行
with open('../uav_y.txt', 'r') as f:
    uy = f.readlines()
uav_num = 20
Infinite = 10000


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


data = np.zeros((uav_num, 2))
for i in range(0, uav_num):
    for j in range(0, 2):
        if j == 0:
            data[i][j] = ux[i]
        else:
            data[i][j] = uy[i]

# 数据标准化
# 实例化一个转换器
transfer = StandardScaler()
# 调用transform转换
new_data = transfer.fit_transform(data)



def findCentroids(data_get, k):  # 获取k个质心
    m = random.sample(data_get, k)
    return np.array(m)


def distEclud(vecA, vecB):  # 计算距离--欧式距离
    return np.sqrt(sum(np.power(vecA - vecB, 2)))


def Kmeans(data_get, centroidsList):  # 划分簇
    distculde = {}  # 建立一个字典
    flag = 0  # 元素分类标记，记录与相应聚类距离最近的那个类
    for data in data_get:
        vecA = np.array(data)
        minDis = float('inf')  # 始化为最大值
        for i in range(len(centroidsList)):
            vecB = centroidsList[i]
            distance = distEclud(vecA, vecB)  # 计算距离
            if distance < minDis:  # 直至找出距离最小的质点
                minDis = distance
                flag = i
        if flag not in distculde.keys():
            distculde[flag] = list()
        distculde[flag].append(data)
    return distculde


def getCentroids(distculde):  # 得到新的质心
    newcentroidsList = []  # 建立新质点集
    for key in distculde:
        cent = np.array(distculde[key])  # 将列表转为数组，便于计算
        newcentroid = np.mean(cent, axis=0)  # 计算新质点，对x和y分别求和，再平均
        newcentroidsList.append(newcentroid.tolist())  # 添加每个质心，得从数组转化为列表添加
    return np.array(newcentroidsList)  # 返回新质点数组


def calculate_Var(distculde, centroidsList):
    # 计算聚类间的均方误差
    item_sum = 0.0
    for key in distculde:
        vecA = centroidsList[key]
        dist = 0.0
        for item in distculde[key]:
            vecB = np.array(item)
            dist += distEclud(vecA, vecB)
        item_sum += dist
    return item_sum


def indexUav(distculde, k):
    ind = np.zeros((k, uav_num))
    num = np.zeros(k)
    for i in distculde:
        for item in distculde[i]:
            num[i] = len(list(distculde.values())[i])
    for i in distculde:
        for item in distculde[i]:
            id = len(list(distculde.values())[i])
            for j in range(0, id):
                for k in range(0, uav_num):
                    if new_data[k][0] == list(distculde.values())[i][j][0] and new_data[k][1] == \
                            list(distculde.values())[i][j][1]:
                        ind[i][j] = k + 1
    return num, ind


def showCluster(distculde, centroidsList):
    x = []
    y = []
    x.append(centroidsList[:, 0].tolist())
    y.append(centroidsList[:, 1].tolist())
    plt.plot(x, y, 'k*')  # 画质点，为黑色*
    colourList = ['bo', 'ro', 'yo', 'co']
    for i in distculde:
        # 获取每簇
        centx = []
        centy = []
        for item in distculde[i]:
            centx.append(item[0])
            centy.append(item[1])
        plt.plot(centx, centy, colourList[i])  # 画簇
    plt.show()


def cluster(new_data, k):
    datMat = list(new_data)
    centroidsList = findCentroids(datMat, k)  # 随机获得k个聚类中心
    distculde = Kmeans(datMat, centroidsList)  # 第一次聚类迭代
    newVar = calculate_Var(distculde, centroidsList)
    oldVar = -0.0001  # 初始化均方误差
    while abs(newVar - oldVar) >= 0.0001:
        centroidsList = getCentroids(distculde)
        distculde = Kmeans(datMat, centroidsList)
        oldVar = newVar
        newVar = calculate_Var(distculde, centroidsList)
    num, ind = indexUav(distculde, k)
    return num, ind


# k-means聚类算法
# 按照训练时间进行进一步的分层
with open('../uav_data.txt', 'r') as f:
    ud = f.read().splitlines()
f.close()
# 返回簇内无人机编码
k = 3
num, ind = cluster(new_data, k)
wind = 1
temp = False
while temp == False and wind <= 3:
    temp = True
    for i in range(0, k):
        if num[i] < 5:
            temp = False
    if temp == False:
        num, ind = cluster(new_data, k)
        wind = wind + 1

# HC聚类算法
# 核密度估计Kernel Density Estimation
# 找到对应序列号
tire = np.zeros((int(uav_num / 2), uav_num))
tir = 0

for i in range(0, k):
    aa = ind.take([i], axis=0)
    bil = np.arange(int(num[i]))
    c = aa.take(bil)
    d = np.zeros(len(c))
    for ij in range(0, len(c)):
        d[ij] = ud[int(c[ij] - 1)]
    if len(c) == 1:
        tire[tir][0] = c[0]
        continue
    if 2 <= len(c) <= 3:
        for ik in range(0, len(c)):
            tire[tir][ik] = c[ik]
        tir = tir + 1
    if 3 < len(c) < 8:
        max_index = 0
        second_max_index = 0
        for iu in range(0, len(c)):
            if d[max_index] < d[iu]:
                max_index = iu
        max = d[max_index]
        d[max_index] = 0
        for ir in range(0, len(c)):
            if d[ir] == max:
                second_max_index = ir
                continue
            if d[second_max_index] < d[ir]:
                second_max_index = ir
        tire[tir][0] = c[max_index]
        tire[tir][1] = c[second_max_index]
        tir = tir + 1
        count = 0
        for ip in range(0, len(c)):
            if ip == second_max_index or ip == max_index:
                continue
            tire[tir][count] = c[ip]
            count = count + 1
        tir = tir + 1
    if len(c) >= 8:
        middle = np.median(d)
        counta = 0
        countb = 0
        for zu in range(0, len(c)):
            if d[zu] < middle:
                tire[tir][counta] = c[zu]
                counta = counta + 1
            if d[zu] >= middle:
                tire[tir + 1][countb] = c[zu]
                countb = countb + 1
        tir = tir + 2



os.remove(r'clusters.txt')
clusters = open('clusters.txt', 'w')
for i in range(0, tir):
    for j in range(0, uav_num):
        if int(tire[i][j]) != 0 and int(tire[i][j + 1]) != 0:
            print(int(tire[i][j]), file=clusters, end=' ')
        if int(tire[i][j]) != 0 and int(tire[i][j + 1]) == 0:
            print(int(tire[i][j]), file=clusters)
            break

