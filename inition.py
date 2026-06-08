from gym.spaces import Space
import numpy as np
import matplotlib.pyplot as plt


class start(Space):

    def __init__(self, uav_num, clu_num):
        # 初始化,uav_num表示无人机数量,clu_num表示传感器数量
        assert uav_num > 0
        self.uav_num = uav_num
        assert clu_num > 0
        self.clu_num = clu_num

    def clocation(self):
        t = np.random.random(size=self.clu_num) * 2 * np.pi - np.pi
        x = np.cos(t)
        y = np.sin(t)
        i_set = np.arange(0, self.clu_num, 1)
        # 创建空列表存放坐标点
        cpoints = []
        sensors_x = open('sensor_x.txt', 'w')
        sensors_y = open('sensor_y.txt', 'w')
        sensors_x1 = open('sensor_x_reward.txt', 'w')
        sensors_y1 = open('sensor_y_reward.txt', 'w')
        sensors_x2 = open('sensor_x_initation.txt', 'w')
        sensors_y2 = open('sensor_y_initation.txt', 'w')
        sensors_x3 = open('sensor_x_temp.txt', 'w')
        sensors_y3 = open('sensor_y_temp.txt', 'w')
        for i in i_set:
            len = np.sqrt(np.random.random())
            x[i] = x[i] * len
            y[i] = y[i] * len
            plt.scatter(abs(x[i] * 100), abs(y[i] * 100))
            # 将坐标添加到列表中
            val_x = abs(x[i] * 100)
            val_y = abs(y[i] * 100)
            print(val_x, file=sensors_x)
            print(val_y, file=sensors_y)
            print(val_x, file=sensors_x1)
            print(val_y, file=sensors_y1)
            print(val_x, file=sensors_x2)
            print(val_y, file=sensors_y2)
            print(val_x, file=sensors_x2)
            print(val_y, file=sensors_y2)
            print(val_x, file=sensors_x3)
            print(val_y, file=sensors_y3)
            cpoints.append((val_x, val_y))
        sensors_x.close()
        sensors_y.close()
        sensors_x1.close()
        sensors_y1.close()
        sensors_x2.close()
        sensors_y2.close()
        sensors_x3.close()
        sensors_y3.close()



    def ulocation(self):
        t = np.random.random(size=self.uav_num) * 2 * np.pi - np.pi
        x = np.cos(t)
        y = np.sin(t)
        i_set = np.arange(0, self.uav_num, 1)
        upoints = []
        uav_x = open('uav_x.txt', 'w')
        uav_y = open('uav_y.txt', 'w')
        uav_x1 = open('uav_x_reward.txt', 'w')
        uav_y1 = open('uav_y_reward.txt', 'w')
        uav_x2 = open('uav_x_initation.txt', 'w')
        uav_y2 = open('uav_y_initation.txt', 'w')
        uav_x3 = open('uav_x_temp.txt', 'w')
        uav_y3 = open('uav_y_temp.txt', 'w')
        for i in i_set:
            len = np.sqrt(np.random.random())
            x[i] = x[i] * len
            y[i] = y[i] * len
            plt.scatter(abs(x[i] * 100), abs(y[i] * 100))
            val_x = abs(x[i] * 100)
            val_y = abs(y[i] * 100)
            print(val_x, file=uav_x)
            print(val_y, file=uav_y)
            print(val_x, file=uav_x1)
            print(val_y, file=uav_y1)
            print(val_x, file=uav_x2)
            print(val_y, file=uav_y2)
            print(val_x, file=uav_x2)
            print(val_y, file=uav_y2)
            print(val_x, file=uav_x3)
            print(val_y, file=uav_y3)
            upoints.append((val_x, val_y))
        uav_x.close()
        uav_y.close()
        uav_x1.close()
        uav_y1.close()
        uav_x2.close()
        uav_y2.close()
        uav_x3.close()
        uav_y3.close()



    def cdata(self):
        data_volume = [i for i in range(0, self.clu_num)]
        sensor_data = open('sensor_data.txt', 'w')
        sensor_data1 = open('sensor_data_reward.txt', 'w')
        sensor_data2 = open('sensor_data_initation.txt', 'w')
        sensor_data3 = open('sensor_data_temp.txt', 'w')
        for i in range(0, self.clu_num):
            data_volume[i] = np.random.randint(1, 10) * 10
            val = data_volume[i]
            print(val, file=sensor_data)
            print(val, file=sensor_data1)
            print(val, file=sensor_data2)
            print(val, file=sensor_data2)
            print(val, file=sensor_data3)
        sensor_data.close()
        sensor_data1.close()
        sensor_data2.close()
        sensor_data3.close()

    def udata(self):
        data_volume = [i for i in range(0, self.uav_num)]
        uav_data = open('uav_data.txt', 'w')
        uav_data1 = open('uav_data_reward.txt', 'w')
        uav_data2 = open('uav_data_initation.txt', 'w')
        uav_data3 = open('uav_data_temp.txt', 'w')
        for i in range(0, self.uav_num):
            data_volume[i] = 0
            val = data_volume[i]
            print(val, file=uav_data)
            print(val, file=uav_data1)
            print(val, file=uav_data2)
            print(val, file=uav_data2)
            print(val, file=uav_data3)
        uav_data.close()
        uav_data1.close()
        uav_data2.close()
        uav_data3.close()

    def uudata(self):
        data_volume = [i for i in range(0, self.uav_num)]
        uav_data = open('uav_data.txt', 'w')
        uav_data1 = open('uav_data_reward.txt', 'w')
        uav_data2 = open('uav_data_initation.txt', 'w')
        uav_data3 = open('uav_data_temp.txt', 'w')
        for i in range(0, self.uav_num):
            data_volume[i] = np.random.randint(1, 10) * 10
            val = data_volume[i]
            print(val, file=uav_data)
            print(val, file=uav_data1)
            print(val, file=uav_data2)
            print(val, file=uav_data2)
            print(val, file=uav_data3)
        uav_data.close()
        uav_data1.close()
        uav_data2.close()
        uav_data3.close()

    def collection_time(self):
        f = open('collected_time.txt', 'w')
        f1 = open('collected_time_reward.txt', 'w')
        f2 = open('collected_time_initation.txt', 'w')
        f3 = open('collected_time_temp.txt', 'w')

        for i in range(0, self.clu_num):
            val = 0
            print(val, file=f)
            print(val, file=f1)
            print(val, file=f2)
            print(val, file=f2)
            print(val, file=f3)
        f.close()
        f1.close()
        f2.close()
        f3.close()

    def start_time(self):
        f = open('start_time.txt', 'w')
        f1 = open('start_time_reward.txt', 'w')
        f2 = open('start_time_initation.txt', 'w')
        f3 = open('start_time_temp.txt', 'w')
        val = 0
        print(val, file=f)
        print(val, file=f1)
        print(val, file=f2)
        print(val, file=f2)
        print(val, file=f3)
        f.close()
        f1.close()
        f2.close()
        f3.close()

    def aoi(self):
        f = open('AOI.txt', 'w')
        f1 = open('AOI_reward.txt', 'w')
        f2 = open('AOI_initation.txt', 'w')
        f3 = open('AOI_temp.txt', 'w')
        val = 0
        print(val, file=f)
        print(val, file=f1)
        print(val, file=f2)
        print(val, file=f2)
        print(val, file=f3)
        f.close()
        f1.close()
        f2.close()
        f3.close()


t = start(20, 100)
t.clocation()
t.ulocation()
t.cdata()
t.uudata()
t.aoi()
t.collection_time()
t.start_time()