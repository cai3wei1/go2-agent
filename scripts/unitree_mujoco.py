#!/usr/bin/env python3
"""
完整仿真主程序，集成 UDP 控制。
基于你原有的 simulation 代码，增加 UDP 监听线程。
"""
import time
import json
import socket
import threading
from threading import Thread, Lock

import mujoco
import mujoco.viewer

from unitree_sdk2py.core.channel import ChannelFactoryInitialize
from unitree_sdk2py_bridge import UnitreeSdk2Bridge, ElasticBand

import config

# ------------------ 全局变量 ------------------
locker = Lock()
mj_model = mujoco.MjModel.from_xml_path(config.ROBOT_SCENE)
mj_data = mujoco.MjData(mj_model)

# UDP 控制相关
udp_sock = None
udp_running = True
UDP_PORT = 9999          # 与 CLI 保持一致

# 关节名称列表（请根据你的模型修改！这里以 Go2 为例）
# 你可以通过 mj_model.joint(i).name 打印所有关节名，然后填入
JOINT_NAMES = [
    "hip_joint_r", "hip_joint_l", 
    "knee_joint_r", "knee_joint_l",
    # ... 完整列表请自行补充
]
# 预计算关节 ID 映射
JOINT_ID_MAP = {}
for name in JOINT_NAMES:
    try:
        JOINT_ID_MAP[name] = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, name)
    except:
        print(f"警告：关节 {name} 不存在，请检查模型")

# ------------------ 动作控制函数（核心） ------------------
def set_joint_angles(target_angles: dict):
    """
    设置关节角度目标（位置控制）
    target_angles: {关节名: 角度值(弧度)}
    """
    with locker:
        for name, angle in target_angles.items():
            if name in JOINT_ID_MAP:
                jid = JOINT_ID_MAP[name]
                mj_data.ctrl[jid] = angle
            else:
                print(f"忽略未知关节: {name}")

def execute_action(api_id, params):
    """
    根据 api_id 执行预设动作
    """
    print(f"执行动作 api_id={api_id}, params={params}")
    # ---------- 预设姿势（请替换为实际角度） ----------
    # 这些数值是示例，你需要根据真实 Go2 关节角度调整
    STAND_ANGLES = {
        "hip_joint_r": 0.0, "hip_joint_l": 0.0,
        "knee_joint_r": 0.0, "knee_joint_l": 0.0,
        # ...
    }
    SIT_ANGLES = {
        "hip_joint_r": 0.5, "hip_joint_l": -0.5,
        "knee_joint_r": 1.2, "knee_joint_l": -1.2,
        # ...
    }
    DAMP_ANGLES = {
        "hip_joint_r": 0.0, "hip_joint_l": 0.0,
        "knee_joint_r": 0.0, "knee_joint_l": 0.0,
        # 实际趴下应使腿部弯曲更多
    }
    # ... 其他动作类似

    if api_id == 1001:      # Damp（趴下）
        set_joint_angles(DAMP_ANGLES)
    elif api_id == 1002:    # BalanceStand（平衡站立）
        set_joint_angles(STAND_ANGLES)
    elif api_id == 1006:    # RecoveryStand（恢复站立）
        # 通常先趴下再站立，这里简单执行站立
        set_joint_angles(STAND_ANGLES)
    elif api_id == 1008:    # Move（移动/旋转）
        x = params.get('x', 0.0)
        y = params.get('y', 0.0)
        yaw = params.get('yaw', 0.0)
        print(f"Move 指令: x={x}, y={y}, yaw={yaw}")
        # 此处应调用行走控制器，若没有则忽略
    elif api_id == 1009:    # Sit（蹲下）
        set_joint_angles(SIT_ANGLES)
    elif api_id == 1016:    # Hello（招手）
        print("执行 Hello 动作（招手）")
        # 可以编写一个简单关节轨迹：例如抬高右前肢
    elif api_id == 1020:    # Content（满足）
        print("执行 Content 动作（满足）")
    elif api_id == 1022:    # Dance1（舞蹈1）
        print("执行 Dance1")
    elif api_id == 1030:    # FrontFlip（前空翻）
        print("执行 FrontFlip（前空翻）")
    elif api_id == 1036:    # Heart（比心）
        print("执行 Heart（比心）")
    else:
        print(f"未知 api_id: {api_id}")

# ------------------ UDP 监听线程 ------------------
def udp_listener():
    global udp_sock, udp_running
    udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    udp_sock.bind(('0.0.0.0', UDP_PORT))
    print(f"[UDP] 监听端口 {UDP_PORT} 启动")
    while udp_running:
        try:
            data, addr = udp_sock.recvfrom(4096)
            msg = json.loads(data.decode('utf-8'))
            api_id = msg.get('api_id')
            params = msg.get('parameter', {})
            execute_action(api_id, params)
        except Exception as e:
            print(f"[UDP] 处理出错: {e}")

# ------------------ 原有仿真线程（略作调整） ------------------
if config.ENABLE_ELASTIC_BAND:
    elastic_band = ElasticBand()
    if config.ROBOT == "h1" or config.ROBOT == "g1":
        band_attached_link = mj_model.body("torso_link").id
    else:
        band_attached_link = mj_model.body("base_link").id
    viewer = mujoco.viewer.launch_passive(
        mj_model, mj_data, key_callback=elastic_band.MujuocoKeyCallback
    )
else:
    viewer = mujoco.viewer.launch_passive(mj_model, mj_data)

mj_model.opt.timestep = config.SIMULATE_DT
num_motor_ = mj_model.nu
dim_motor_sensor_ = 3 * num_motor_
time.sleep(0.2)

def SimulationThread():
    global mj_data, mj_model
    ChannelFactoryInitialize(config.DOMAIN_ID, config.INTERFACE)
    unitree = UnitreeSdk2Bridge(mj_model, mj_data)
    if config.USE_JOYSTICK:
        unitree.SetupJoystick(device_id=0, js_type=config.JOYSTICK_TYPE)
    if config.PRINT_SCENE_INFORMATION:
        unitree.PrintSceneInformation()

    while viewer.is_running():
        step_start = time.perf_counter()

        locker.acquire()
        if config.ENABLE_ELASTIC_BAND:
            if elastic_band.enable:
                mj_data.xfrc_applied[band_attached_link, :3] = elastic_band.Advance(
                    mj_data.qpos[:3], mj_data.qvel[:3]
                )
        mujoco.mj_step(mj_model, mj_data)
        locker.release()

        time_until_next_step = mj_model.opt.timestep - (time.perf_counter() - step_start)
        if time_until_next_step > 0:
            time.sleep(time_until_next_step)

def PhysicsViewerThread():
    while viewer.is_running():
        locker.acquire()
        viewer.sync()
        locker.release()
        time.sleep(config.VIEWER_DT)

# ------------------ 主启动 ------------------
if __name__ == "__main__":
    # 启动 UDP 监听线程
    udp_thread = Thread(target=udp_listener, daemon=True)
    udp_thread.start()

    viewer_thread = Thread(target=PhysicsViewerThread)
    sim_thread = Thread(target=SimulationThread)

    viewer_thread.start()
    sim_thread.start()

    try:
        viewer_thread.join()
        sim_thread.join()
    except KeyboardInterrupt:
        print("退出程序...")
    finally:
        udp_running = False
        if udp_sock:
            udp_sock.close()
        viewer.close()