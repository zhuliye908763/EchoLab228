import math
import numpy as np

with open('../sensor_data.txt', 'r') as f:
    sd_temp = f.readlines()
with open('../uav_x.txt', 'r') as f:
    ux_temp = f.readlines()
with open('../uav_y.txt', 'r') as f:
    uy_temp = f.readlines()
with open('../sensor_x.txt', 'r') as f:
    sx_temp = f.readlines()
with open('../sensor_y.txt', 'r') as f:
    sy_temp = f.readlines()
with open('collected_time.txt', 'r') as f:
    ct_temp = f.readlines()


class EnvUav(object):
    def __init__(self, agents_num, agents_order, time, start_time, max_agents=20):
        with open('../sensor_data.txt', 'r') as f:
            sd = f.readlines()
        self.sensor_data = sd
        with open('../uav_x.txt', 'r') as f:
            ux = f.readlines()
        self.uav_x = ux
        with open('../uav_y.txt', 'r') as f:
            uy = f.readlines()
        self.uav_y = uy
        with open('../sensor_x.txt', 'r') as f:
            sx = f.readlines()
        self.sensor_x = sx
        with open('../sensor_y.txt', 'r') as f:
            sy = f.readlines()
        self.sensor_y = sy
        with open('collected_time.txt', 'r') as f:
            ct = f.readlines()
        self.collected_time = ct
        self.done = False
        self.agents_num = agents_num
        self.agents_order = agents_order
        self.time = time
        self.start_time = start_time
        self.max_agents = max_agents
        # 状态向量长度为 max_agents
        self.state = np.zeros(self.max_agents)
        self.acq_time = np.zeros(self.max_agents)
        for i in range(self.agents_num):
            self.acq_time[i] = self.time

    def step(self, action_list):
        enery = 0
        total_reward = 0
        for i in range(0, self.agents_num):
            if self.acq_time[i] < 0:
                print(self.acq_time[i], self.time)
            if self.state[i] == 1:
                continue
            arrive_time = float(math.sqrt(
                (float(self.uav_x[int(self.agents_order[i]) - 1]) - float(self.sensor_x[int(action_list[i])])) ** 2 + (
                        float(self.uav_y[int(self.agents_order[i]) - 1]) - float(
                    self.sensor_y[int(action_list[i])])) ** 2))

            if self.acq_time[i] <= arrive_time:
                enery = enery + self.acq_time[i] * 50
                self.state[i] = 1
                ratio = float(self.acq_time[i] / arrive_time)
                ratio = '%.2f' % ratio
                new_ux = float(self.uav_x[int(self.agents_order[i]) - 1].strip()) + float(ratio) * float(
                    float(self.sensor_x[int(action_list[i])].strip()) - float(
                        self.uav_x[int(self.agents_order[i]) - 1].strip()))
                new_uy = float(self.uav_y[int(self.agents_order[i]) - 1].strip()) + float(ratio) * float(
                    (float(self.sensor_y[int(action_list[i])].strip()) - float(
                        self.uav_y[int(self.agents_order[i]) - 1].strip())))
                f = open('../uav_x.txt', 'r+')
                flist = f.readlines()
                flist[int(self.agents_order[i]) - 1] = str(new_ux) + '\n'
                f.close()
                f = open('../uav_x.txt', 'w+')
                f.writelines(flist)
                f.close()
                f = open('../uav_y.txt', 'r+')
                flist = f.readlines()
                flist[int(self.agents_order[i]) - 1] = str(new_uy) + '\n'
                f.close()
                f = open('../uav_y.txt', 'w+')
                f.writelines(flist)
                f.close()
                continue

            if self.acq_time[i] > arrive_time:
                final_time = int(self.start_time) + int(self.time) - int(self.acq_time[i]) + arrive_time
                self.acq_time[i] = self.acq_time[i] - arrive_time
                f = open('../uav_x.txt', 'r+')
                flist = f.readlines()
                flist[int(self.agents_order[i]) - 1] = str(
                    int(float(self.sensor_x[int(action_list[i])].strip()))) + '\n'
                f.close()
                f = open('../uav_x.txt', 'w+')
                f.writelines(flist)
                f.close()
                f = open('../uav_y.txt', 'r+')
                flist = f.readlines()
                flist[int(self.agents_order[i]) - 1] = str(
                    int(float(self.sensor_y[int(action_list[i])].strip()))) + '\n'
                f.close()
                f = open('../uav_y.txt', 'w+')
                f.writelines(flist)
                f.close()
                f = open('collected_time.txt', 'r+')
                flist = f.readlines()
                oi = int(int(final_time) - int(float(flist[int(action_list[i])].strip())))
                f.close()
                if oi <= 0:
                    enery = enery + abs(int(oi)) * 30
                    aoi = 0
                    total_reward = total_reward + 0.1 * int(oi)
                    ff = open('AOI.txt', 'r+')
                    flistf = ff.readline()
                    cc = int(flistf) + int(aoi)
                    flistf = str(cc) + '\n'
                    ff.close()
                    ff = open('AOI.txt', 'w+')
                    ff.writelines(flistf)
                    ff.close()
                elif oi > 0:
                    enery = enery + int(oi) * 50
                    aoi = ((1 + oi) * (oi / 2)) / oi
                    log_aoi = np.log(aoi + 1)
                    total_reward = total_reward - 0.4 * log_aoi + 0.6 * oi
                    ff = open('AOI.txt', 'r+')
                    flistf = ff.readline()
                    cc = int(flistf) + int(aoi)
                    flistf = str(cc) + '\n'
                    ff.close()
                    ff = open('AOI.txt', 'w+')
                    ff.writelines(flistf)
                    ff.close()
                    f = open('collected_time.txt', 'r+')
                    flist = f.readlines()
                    flist[int(action_list[i])] = str(final_time) + '\n'
                    f.close()
                    f = open('collected_time.txt', 'w+')
                    f.writelines(flist)
                    f.close()
                    f = open('../uav_data.txt', 'r+')
                    flist = f.readlines()
                    cc = abs(int(int(flist[int(self.agents_order[i]) - 1]) + int(oi)))
                    flist[int(self.agents_order[i]) - 1] = str(cc) + '\n'
                    f.close()
                    f = open('../uav_data.txt', 'w+')
                    f.writelines(flist)
                    f.close()
                    f = open('../sensor_data.txt', 'r+')
                    flist = f.readlines()
                    flist[int(action_list[i])] = '0\n'
                    f.close()
                    f = open('../sensor_data.txt', 'w+')
                    f.writelines(flist)
                    f.close()
        self.done = True
        for i in range(self.agents_num):
            if self.state[i] == 0:
                self.done = False
        return self.state, total_reward, self.done, enery

    def reset(self):
        self.state = np.zeros(self.max_agents)
        self.acq_time = np.zeros(self.max_agents)
        for i in range(self.agents_num):
            self.acq_time[i] = self.time
        with open('collected_time.txt', 'r') as f:
            ct = f.readlines()
        self.collected_time = ct
        with open('../sensor_data.txt', 'r') as f:
            sd = f.readlines()
        self.sensor_data = sd
        with open('../uav_x.txt', 'r') as f:
            ux = f.readlines()
        self.uav_x = ux
        with open('../uav_y.txt', 'r') as f:
            uy = f.readlines()
        self.uav_y = uy
        with open('../sensor_x.txt', 'r') as f:
            sx = f.readlines()
        self.sensor_x = sx
        with open('../sensor_y.txt', 'r') as f:
            sy = f.readlines()
        self.sensor_y = sy
        return self.state