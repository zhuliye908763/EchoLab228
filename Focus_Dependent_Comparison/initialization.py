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
t.aoi()
t.collection_time()
t.start_time()