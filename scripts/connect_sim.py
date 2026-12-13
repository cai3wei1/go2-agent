#!/usr/bin/env python3
"""
CLI 控制脚本，通过 UDP 向仿真发送命令。
基于你提供的 Go2Controller 重构，连接模式改为 UDP。
"""
import asyncio
import sys
import json
import shlex
import socket

# ---------- 命令 ID 映射（与你提供的表格一致） ----------
SPORT_CMD = {
    "Damp": 1001,
    "BalanceStand": 1002,
    "RecoveryStand": 1006,
    "Move": 1008,
    "Sit": 1009,
    "Hello": 1016,
    "Content": 1020,
    "Dance1": 1022,
    "FrontFlip": 1030,
    "Heart": 1036,
}

class Go2SimController:
    def __init__(self, udp_ip='127.0.0.1', udp_port=9999):
        self.udp_ip = udp_ip
        self.udp_port = udp_port
        self.sock = None
        self.connected = False

    def connect(self):
        """建立 UDP 连接（实际上只是创建 socket）"""
        if self.connected:
            return True
        try:
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.connected = True
            print("✅ 已连接到仿真 UDP 服务")
            return True
        except Exception as e:
            print(f"❌ 连接失败: {e}")
            return False

    def disconnect(self):
        if self.sock:
            self.sock.close()
            self.sock = None
        self.connected = False
        print("🔌 已断开")

    def send_command(self, api_id, params=None):
        """发送 JSON 命令到仿真"""
        if not self.connected or not self.sock:
            print("❌ 未连接")
            return
        data = {"api_id": api_id}
        if params:
            data["parameter"] = params
        try:
            msg = json.dumps(data).encode('utf-8')
            self.sock.sendto(msg, (self.udp_ip, self.udp_port))
            print(f"📤 发送命令: api_id={api_id}, params={params}")
        except Exception as e:
            print(f"❌ 发送失败: {e}")

    # ---------- 便捷方法 ----------
    def stand_up(self):
        self.send_command(SPORT_CMD["BalanceStand"])
    def sit(self):
        self.send_command(SPORT_CMD["Sit"])
    def down(self):
        self.send_command(SPORT_CMD["Damp"])
    def hello(self):
        self.send_command(SPORT_CMD["Hello"])
    def dance1(self):
        self.send_command(SPORT_CMD["Dance1"])
    def backflip(self):   # 注意：你给的映射里没有 BackFlip，但你可以添加
        self.send_command(SPORT_CMD["FrontFlip"])   # 使用 FrontFlip 代替？
    def heart(self):
        self.send_command(SPORT_CMD["Heart"])
    def move(self, x=0.0, y=0.0, yaw=0.0):
        self.send_command(SPORT_CMD["Move"], {"x": x, "y": y, "yaw": yaw})
    def stop(self):
        # 停止移动：可以发送速度为零的 Move 或专用停止命令（如果有）
        self.move(0.0, 0.0, 0.0)

# ---------- CLI 交互 ----------
class CLI:
    def __init__(self):
        self.controller = Go2SimController()
        self.running = True
        self.command_help = {
            "connect": "连接仿真 UDP 服务",
            "disconnect": "断开连接",
            "forward [dist]": "前进（默认0.3）",
            "backward [dist]": "后退（默认0.3）",
            "left [angle]": "左转（默认0.4弧度）",
            "right [angle]": "右转（默认0.4弧度）",
            "leftshift [dist]": "左移（默认0.3）",
            "rightshift [dist]": "右移（默认0.3）",
            "stop": "停止移动",
            "stand": "站立",
            "sit": "蹲下",
            "down": "趴下",
            "hello": "打招呼",
            "dance1": "舞蹈1",
            "backflip": "前空翻（使用FrontFlip）",
            "heart": "比心",
            "help": "显示帮助",
            "quit": "退出"
        }

    def print_help(self):
        print("\n可用命令:")
        for cmd, desc in self.command_help.items():
            print(f"  {cmd:20} - {desc}")
        print()

    async def run(self):
        print("🐕 Go2 仿真控制 CLI (UDP)")
        print("输入 help 查看命令")
        while self.running:
            try:
                cmd_line = await asyncio.get_event_loop().run_in_executor(None, input, "> ")
                if not cmd_line:
                    continue
                parts = shlex.split(cmd_line)
                cmd = parts[0].lower()
                args = parts[1:]

                if cmd in ("quit", "q", "exit"):
                    self.running = False
                    break
                elif cmd == "help":
                    self.print_help()
                elif cmd == "connect":
                    self.controller.connect()
                elif cmd == "disconnect":
                    self.controller.disconnect()
                elif cmd == "forward":
                    dist = float(args[0]) if args else 0.3
                    self.controller.move(x=dist)
                elif cmd == "backward":
                    dist = float(args[0]) if args else 0.3
                    self.controller.move(x=-dist)
                elif cmd == "left":
                    angle = float(args[0]) if args else 0.4
                    self.controller.move(yaw=angle)
                elif cmd == "right":
                    angle = float(args[0]) if args else 0.4
                    self.controller.move(yaw=-angle)
                elif cmd == "leftshift":
                    dist = float(args[0]) if args else 0.3
                    self.controller.move(y=dist)
                elif cmd == "rightshift":
                    dist = float(args[0]) if args else 0.3
                    self.controller.move(y=-dist)
                elif cmd == "stop":
                    self.controller.stop()
                elif cmd == "stand":
                    self.controller.stand_up()
                elif cmd == "sit":
                    self.controller.sit()
                elif cmd == "down":
                    self.controller.down()
                elif cmd == "hello":
                    self.controller.hello()
                elif cmd == "dance1":
                    self.controller.dance1()
                elif cmd == "backflip":
                    self.controller.backflip()
                elif cmd == "heart":
                    self.controller.heart()
                else:
                    print(f"未知命令: {cmd}，输入 help 查看帮助")
            except KeyboardInterrupt:
                print("\n退出...")
                self.running = False
                break
            except Exception as e:
                print(f"错误: {e}")

        self.controller.disconnect()
        print("程序退出")

def main():
    cli = CLI()
    try:
        asyncio.run(cli.run())
    except KeyboardInterrupt:
        print("\n用户中断")
        sys.exit(0)

if __name__ == "__main__":
    main()