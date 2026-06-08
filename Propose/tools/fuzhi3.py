

with open('../sensor_data.txt', 'r') as f:
    sd_temp = f.readlines()
    with open('../sensor_data_temp.txt', 'w+') as f1:
        f1.writelines(sd_temp)

f1.close()
f.close()


with open('../uav_x.txt', 'r') as f:
    ux_temp = f.readlines()
    with open('../uav_x_temp.txt', 'w+') as f1:
        f1.writelines(ux_temp)

f1.close()
f.close()
# 无人机横坐标

with open('../uav_y.txt', 'r') as f:
    uy_temp = f.readlines()
    with open('../uav_y_temp.txt', 'w+') as f1:
        f1.writelines(uy_temp)

f1.close()
f.close()
# 无人机纵坐标

with open('../sensor_x.txt', 'r') as f:
    sx_temp = f.readlines()
    with open('../sensor_x_temp.txt', 'w+') as f1:
        f1.writelines(sx_temp)

f1.close()
f.close()

with open('AOI.txt', 'r') as f:
    aoi_temp = f.readlines()
    with open('AOI_temp.txt', 'w+') as f1:
        f1.writelines(aoi_temp)

f1.close()
f.close()
# 传感器横坐标

with open('../sensor_y.txt', 'r') as f:
    sy_temp = f.readlines()
    with open('../sensor_y_temp.txt', 'w+') as f1:
        f1.writelines(sy_temp)

f1.close()
f.close()
# 传感器纵坐标
with open('collected_time.txt', 'r') as f:
    ct_temp = f.readlines()
    with open('collected_time_temp.txt', 'w+') as f1:
        f1.writelines(ct_temp)

f1.close()
f.close()
with open('../uav_data.txt', 'r') as f:
    uav_data_temp = f.readlines()
    with open('../uav_data_temp.txt', 'w+') as f1:
        f1.writelines(uav_data_temp)

f1.close()
f.close()



with open('../sensor_data.txt', 'r') as f:
    sd_temp = f.readlines()
    with open('../sensor_data_reward.txt', 'w+') as f1:
        f1.writelines(sd_temp)

f1.close()
f.close()


with open('../uav_x.txt', 'r') as f:
    ux_temp = f.readlines()
    with open('../uav_x_reward.txt', 'w+') as f1:
        f1.writelines(ux_temp)

f1.close()
f.close()
# 无人机横坐标

with open('../uav_y.txt', 'r') as f:
    uy_temp = f.readlines()
    with open('../uav_y_reward.txt', 'w+') as f1:
        f1.writelines(uy_temp)

f1.close()
f.close()
# 无人机纵坐标

with open('../sensor_x.txt', 'r') as f:
    sx_temp = f.readlines()
    with open('../sensor_x_reward.txt', 'w+') as f1:
        f1.writelines(sx_temp)

f1.close()
f.close()

with open('AOI.txt', 'r') as f:
    aoi_temp = f.readlines()
    with open('AOI_reward.txt', 'w+') as f1:
        f1.writelines(aoi_temp)

f1.close()
f.close()
# 传感器横坐标

with open('../sensor_y.txt', 'r') as f:
    sy_temp = f.readlines()
    with open('../sensor_y_reward.txt', 'w+') as f1:
        f1.writelines(sy_temp)

f1.close()
f.close()
# 传感器纵坐标
with open('collected_time.txt', 'r') as f:
    ct_temp = f.readlines()
    with open('collected_time_reward.txt', 'w+') as f1:
        f1.writelines(ct_temp)

f1.close()
f.close()
with open('../uav_data.txt', 'r') as f:
    uav_data_temp = f.readlines()
    with open('../uav_data_reward.txt', 'w+') as f1:
        f1.writelines(uav_data_temp)

f1.close()
f.close()