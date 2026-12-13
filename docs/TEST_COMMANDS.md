# ============================================================
#  Go2 动作测试命令表（29 个动作）
#  用法：进入 WSL，先 cd 到项目目录，然后逐条复制粘贴
# ============================================================

cd /home/student/unitree_project

# ------------------------------------------------------------
# 通用说明
# ------------------------------------------------------------
# 单动作：  ./myenv/bin/python do_action.py <动作名> --arg K=V --arg K=V
# 多动作：  ./myenv/bin/python verify_actions.py <动作1> <动作2> ... --set K=V
#           （多动作只连一次，避免反复连接触发狗的 429 限流）
# 干跑：    加 --dry-run   （不连狗，只看会发什么指令）
# 危险动作：默认拒绝执行；要真跑需加 --yes，且现场必须清空 2 米
# 中断：    Ctrl-C 会自动释放会话（否则狗会占着会话位，导致后续连接全部失败）
# 连接失败：等 30~60 秒再试（报 DataChannelTimeoutError / NoSdpAnswerError / 429）
# 紧急停止：./myenv/bin/python -m go2_agent.safe_stop
#
# 注：以下动作经实机验证无法执行，已从代码中删除：
#     wiggle_hips（扭屁股）、moonwalk（太空步）、right_flip（右侧翻）
#     —— 本固件的 MCF 空间只定义了 LeftFlip(2041)，没有右侧翻。


# ============================================================
#  一、姿态类 posture（6 个）
# ============================================================

./myenv/bin/python do_action.py stand_up
./myenv/bin/python do_action.py stand_down
./myenv/bin/python do_action.py damp
./myenv/bin/python do_action.py balance_stand
./myenv/bin/python do_action.py recovery_stand
./myenv/bin/python do_action.py ensure_standing

# 带参数的写法（wait = 动作后等待秒数，0~15）
./myenv/bin/python do_action.py stand_up --arg wait=4 --arg settle=1


# ============================================================
#  二、移动类 locomotion（9 个）
# ============================================================

# 前进（distance 米 0.05~5，speed 米/秒 0.05~1）
./myenv/bin/python do_action.py walk_forward --arg distance=0.5 --arg speed=0.3

# 后退
./myenv/bin/python do_action.py walk_backward --arg distance=0.5 --arg speed=0.3

# 横向平移（direction = left 或 right，speed 上限 0.5）
./myenv/bin/python do_action.py strafe --arg distance=0.5 --arg direction=left --arg speed=0.25
./myenv/bin/python do_action.py strafe --arg distance=0.5 --arg direction=right --arg speed=0.25

# 带角度转向（degrees 正=左转，负=右转；rate 弧度/秒 0.1~1.5）
./myenv/bin/python do_action.py turn --arg degrees=90
./myenv/bin/python do_action.py turn --arg degrees=-90

# 左转 / 右转（degrees 只接受正数，方向由动作名决定）
./myenv/bin/python do_action.py turn_left --arg degrees=90
./myenv/bin/python do_action.py turn_right --arg degrees=90

# 原地转圈（turns 正=左转，负=右转；1.0 = 整圈 360°）
./myenv/bin/python do_action.py spin --arg turns=1.0
./myenv/bin/python do_action.py spin --arg turns=-1.0

# 立即停止
./myenv/bin/python do_action.py stop

# 底层速度接口（秒数 0.05~10）
./myenv/bin/python do_action.py move_velocity --arg vx=0.2 --arg seconds=1.5
./myenv/bin/python do_action.py move_velocity --arg vx=0.2 --arg vy=0.2 --arg vyaw=0.5 --arg seconds=2


# ============================================================
#  三、花活类 tricks（6 个）
# ============================================================

./myenv/bin/python do_action.py hello
./myenv/bin/python do_action.py stretch
./myenv/bin/python do_action.py content
./myenv/bin/python do_action.py heart

# 跳舞（which = 1 或 2；默认等待：舞1 = 8 秒，舞2 = 16 秒）
./myenv/bin/python do_action.py dance --arg which=1
./myenv/bin/python do_action.py dance --arg which=2

# 倒立（enable=True 进入，False 退出；已改用 MCF 正确的 api_id 2044）
./myenv/bin/python do_action.py handstand --arg enable=True
./myenv/bin/python do_action.py handstand --arg enable=False


# ============================================================
#  四、组合类 compound（4 个）
# ============================================================

# 语义化转向
./myenv/bin/python do_action.py face_direction --arg degrees=90
./myenv/bin/python do_action.py face_direction --arg degrees=-90

# 走正方形（side 边长 0.2~3）
./myenv/bin/python do_action.py walk_square --arg side=0.4 --arg speed=0.25

# 演示串：站立→前进→停→转圈→停→打招呼
./myenv/bin/python do_action.py demo_show --arg forward=0.4 --arg spin_turns=1.0

# 巡逻（legs 是路径点列表，可混入任意动作名）
./myenv/bin/python do_action.py patrol --arg 'legs=[{"forward":0.4},{"turn":90},{"forward":0.4},{"turn":-90},{"action":"hello","params":{}}]'


# ============================================================
#  五、倒立与翻跟头（已修正 api_id；翻跟头属危险动作，需 --yes）
#      现场务必清空周围 2 米，狗状态正常，电量充足
# ============================================================

# 倒立（不算危险动作，可直接跑）
./myenv/bin/python do_action.py handstand --arg enable=True

# 翻跟头（必须 --yes 才真跑）
./myenv/bin/python do_action.py left_flip  --yes
./myenv/bin/python do_action.py backflip   --yes

# 前跳 / 前扑
./myenv/bin/python do_action.py front_jump   --yes
./myenv/bin/python do_action.py front_pounce --yes

# 不加 --yes 时应该被拒绝（用来验证安全门禁是否生效）
./myenv/bin/python do_action.py backflip


# ============================================================
#  六、批量：一次连接跑一组（推荐，效率高且少触发限流）
# ============================================================

# 姿态一组（注意：会真的站起、趴下、卸力）
./myenv/bin/python verify_actions.py damp stand_up balance_stand stand_down ensure_standing recovery_stand --pause 2

# 移动一组
./myenv/bin/python verify_actions.py walk_forward walk_backward strafe turn_left turn_right spin stop --pause 2

# 花活一组
./myenv/bin/python verify_actions.py hello stretch content heart dance handstand --pause 2

# 组合一组（注意：会移动约 2 米并转圈，场地要够）
./myenv/bin/python verify_actions.py face_direction walk_square demo_show --pause 2

# 带统一参数
./myenv/bin/python verify_actions.py walk_forward walk_backward --set distance=0.5 --set speed=0.3 --pause 2

# 每个动作之间按回车才继续（想逐条仔细看时用）
./myenv/bin/python verify_actions.py turn_left turn_right --enter


# ============================================================
#  七、辅助命令
# ============================================================

# 交互菜单（自己挑着跑）
./myenv/bin/python go2_actions_menu.py

# 列出所有动作及参数
./myenv/bin/python do_action.py --list
./myenv/bin/python verify_actions.py --list

# 导出 LLM 工具 schema（将来做自然语言 Agent 用）
./myenv/bin/python do_action.py --schema

# 只读状态查询（不发任何运动指令）
./myenv/bin/python -m go2_agent.query_robot

# 紧急停止（任何时候都能用）
./myenv/bin/python -m go2_agent.safe_stop
./myenv/bin/python -m go2_agent.safe_stop --stand-down
./myenv/bin/python -m go2_agent.safe_stop --stop-only
