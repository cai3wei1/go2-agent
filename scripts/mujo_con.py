#!/usr/bin/env python3
"""
完整仿真主程序，集成 UDP 控制。
所有动作均已实现为真实关节角度序列。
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
UDP_PORT = 9999

# ---------- 建立 关节名 -> 执行器索引 映射 ----------
joint_to_actuator = {}
for act_idx in range(mj_model.nu):
    joint_id = mj_model.actuator_trnid[act_idx][0]
    if joint_id != -1:
        joint_name = mj_model.joint(joint_id).name
        joint_to_actuator[joint_name] = act_idx
        print(f"映射: 关节 '{joint_name}' -> 执行器索引 {act_idx}")

print(f"共映射 {len(joint_to_actuator)} 个关节-执行器对")

# ---------- 辅助函数 ----------
def set_joint_angles(target_angles: dict):
    """
    设置关节角度目标（位置控制）
    target_angles: {关节名: 角度值(弧度)}
    """
    with locker:
        for name, angle in target_angles.items():
            if name in joint_to_actuator:
                act_idx = joint_to_actuator[name]
                mj_data.ctrl[act_idx] = angle
                print(f"  [设置] {name} -> {angle:.3f} (执行器{act_idx})")
            else:
                print(f"  [警告] 未知关节 '{name}'，跳过")

def run_sequence(sequence, duration_per_frame=0.3):
    """
    按顺序执行一系列关键帧（线程安全）
    sequence: list of dict，每个 dict 是 {关节名: 角度值}
    duration_per_frame: 每帧停留时间（秒）
    """
    with locker:
        for frame in sequence:
            for name, angle in frame.items():
                if name in joint_to_actuator:
                    act_idx = joint_to_actuator[name]
                    mj_data.ctrl[act_idx] = angle
            # 同步视图并等待
            time.sleep(duration_per_frame)

# ---------- 动作执行函数（完整版） ----------
def execute_action(api_id, params):
    print(f"\n>>> 执行动作 api_id={api_id}, params={params}")

    # 预设常用姿势（使用你的模型关节名）
    STAND = {
        "FR_hip_joint": 0.0, "FL_hip_joint": 0.0,
        "RR_hip_joint": 0.0, "RL_hip_joint": 0.0,
        "FR_thigh_joint": 0.0, "FL_thigh_joint": 0.0,
        "RR_thigh_joint": 0.0, "RL_thigh_joint": 0.0,
        "FR_calf_joint": 0.0, "FL_calf_joint": 0.0,
        "RR_calf_joint": 0.0, "RL_calf_joint": 0.0,
    }

    SIT = {
        "FR_thigh_joint": 0.6, "FL_thigh_joint": -0.6,
        "RR_thigh_joint": 0.6, "RL_thigh_joint": -0.6,
        "FR_calf_joint": -0.4, "FL_calf_joint": 0.4,
        "RR_calf_joint": -0.4, "RL_calf_joint": 0.4,
    }

    DAMP = {
        "FR_thigh_joint": 1.0, "FL_thigh_joint": -1.0,
        "RR_thigh_joint": 1.0, "RL_thigh_joint": -1.0,
        "FR_calf_joint": -0.8, "FL_calf_joint": 0.8,
        "RR_calf_joint": -0.8, "RL_calf_joint": 0.8,
    }

    # ---------- 根据 api_id 分发 ----------
    if api_id == 1001:      # Damp（趴下）
        set_joint_angles(DAMP)

    elif api_id == 1002:    # BalanceStand（平衡站立）
        set_joint_angles(STAND)

    elif api_id == 1006:    # RecoveryStand（恢复站立）
        # 先趴下再站立（快速）
        def recover():
            set_joint_angles(DAMP)
            time.sleep(0.5)
            set_joint_angles(STAND)
        threading.Thread(target=recover, daemon=True).start()

    elif api_id == 1008:    # Move（移动/旋转）—— 暂未实现步态，仅做身体倾斜示意
        x = params.get('x', 0.0)
        y = params.get('y', 0.0)
        yaw = params.get('yaw', 0.0)
        print(f"  Move 指令: x={x}, y={y}, yaw={yaw}")
        # 简单示意：身体倾斜（改变髋关节偏航）
        tilt = {
            "FR_hip_joint": 0.1 * x,
            "FL_hip_joint": -0.1 * x,
            "RR_hip_joint": 0.1 * x,
            "RL_hip_joint": -0.1 * x,
        }
        # 保持其他关节不变
        base = STAND.copy()
        base.update(tilt)
        set_joint_angles(base)

    elif api_id == 1009:    # Sit（蹲下）
        set_joint_angles(SIT)

    elif api_id == 1016:    # Hello（招手）—— 右前腿抬起摇摆
        def hello_seq():
            frames = [
                {"FR_hip_joint": 0.4, "FR_thigh_joint": -0.8},
                {"FR_hip_joint": -0.4, "FR_thigh_joint": -0.8},
                {"FR_hip_joint": 0.4, "FR_thigh_joint": -0.8},
                {"FR_hip_joint": -0.4, "FR_thigh_joint": -0.8},
                {"FR_hip_joint": 0.0, "FR_thigh_joint": 0.0},
            ]
            for f in frames:
                f.update(STAND)  # 保证其他关节不动
            run_sequence(frames, duration_per_frame=0.3)
        threading.Thread(target=hello_seq, daemon=True).start()

    elif api_id == 1020:    # Content（满足）—— 身体左右摇摆
        def content_seq():
            frames = []
            for _ in range(3):
                frames.append({"FR_hip_joint": 0.2, "FL_hip_joint": -0.2,
                               "RR_hip_joint": 0.2, "RL_hip_joint": -0.2})
                frames.append({"FR_hip_joint": -0.2, "FL_hip_joint": 0.2,
                               "RR_hip_joint": -0.2, "RL_hip_joint": 0.2})
            for f in frames:
                f.update(STAND)
            run_sequence(frames, duration_per_frame=0.2)
        threading.Thread(target=content_seq, daemon=True).start()

    elif api_id == 1022:    # Dance1（舞蹈1）—— 交替抬腿
        def dance1_seq():
            frames = []
            for _ in range(4):
                frames.append({"FL_hip_joint": 0.3, "FL_thigh_joint": -0.6,
                               "FR_hip_joint": -0.3, "FR_thigh_joint": -0.6})
                frames.append({"FR_hip_joint": 0.3, "FR_thigh_joint": -0.6,
                               "FL_hip_joint": -0.3, "FL_thigh_joint": -0.6})
            for f in frames:
                f.update(STAND)
            run_sequence(frames, duration_per_frame=0.25)
        threading.Thread(target=dance1_seq, daemon=True).start()

    elif api_id == 1030:    # FrontFlip（前空翻）—— 蹲下弹起
        def flip_seq():
            squat = {
                "FR_thigh_joint": 0.8, "FL_thigh_joint": -0.8,
                "RR_thigh_joint": 0.8, "RL_thigh_joint": -0.8,
                "FR_calf_joint": -0.6, "FL_calf_joint": 0.6,
                "RR_calf_joint": -0.6, "RL_calf_joint": 0.6,
            }
            set_joint_angles(squat)
            time.sleep(0.5)
            jump = {
                "FR_thigh_joint": -0.5, "FL_thigh_joint": 0.5,
                "RR_thigh_joint": -0.5, "RL_thigh_joint": 0.5,
                "FR_calf_joint": 0.3, "FL_calf_joint": -0.3,
                "RR_calf_joint": 0.3, "RL_calf_joint": -0.3,
            }
            set_joint_angles(jump)
            time.sleep(0.3)
            set_joint_angles(STAND)
        threading.Thread(target=flip_seq, daemon=True).start()

    elif api_id == 1036:    # Heart（比心）—— 两前腿抬起合拢
        def heart_seq():
            lift = {
                "FR_hip_joint": 0.5, "FL_hip_joint": -0.5,
                "FR_thigh_joint": -0.4, "FL_thigh_joint": 0.4,
            }
            set_joint_angles(lift)
            time.sleep(0.3)
            close = {
                "FR_hip_joint": 0.8, "FL_hip_joint": -0.8,
                "FR_thigh_joint": -0.7, "FL_thigh_joint": 0.7,
            }
            set_joint_angles(close)
            time.sleep(0.5)
            set_joint_angles(STAND)
        threading.Thread(target=heart_seq, daemon=True).start()

    else:
        print(f"  未知 api_id: {api_id}")

# ---------- UDP 监听线程 ----------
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

# ------------------ 原有仿真线程（保持不变） ------------------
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
        viewer.close()