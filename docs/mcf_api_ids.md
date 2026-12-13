# MCF 模式与普通模式的 api_id 差异

> 本文原为一个文件名被写坏的文本文件（文件名本身就是一条 Windows 路径），
> 内容来自 `C:\Users\Student\AppData\Local\Temp\go2_stage\actions_research.txt`，重命名为正常文件后保留。
>
> 这份对照表是本项目能让翻跟头、跨步等动作真正生效的关键依据：
> 机器狗运行在 MCF 模式下，同一个动作的 api_id 与常规模式**不同**，
> 用错 id 会表现为"命令发出但狗毫无反应"，不会报错。

==============================================================================
1. api_id DELTAS between normal and MCF (same command, different id)
==============================================================================
  BackFlip             normal=1044   MCF=2043
  CrossStep            normal=1302   MCF=2051
  EconomicGait         normal=1035   MCF=1063
  FreeWalk             normal=1045   MCF=2045
  LeadFollow           normal=1045   MCF=2056
  LeftFlip             normal=1042   MCF=2041

==============================================================================
2. commands in MCF only (normal mode has no equivalent)
==============================================================================
  BackStand            MCF=2050
  ClassicWalk          MCF=2049
  FreeAvoid            MCF=2048
  FreeBound            MCF=2046
  FreeJump             MCF=2047
  GetAutoRecovery      MCF=2055
  HandStand            MCF=2044
  Heart                MCF=1036
  SetAutoRecovery      MCF=2054
  StaticWalk           MCF=1061
  SwitchAvoidMode      MCF=2058
  TrotRun              MCF=1062

==============================================================================
3. commands in normal only (no MCF id -- unusable on this robot)
==============================================================================
  BodyHeight           normal=1013
  Bound                normal=1304
  CrossWalk            normal=1051
  FingerHeart          normal=1036
  FootRaiseHeight      normal=1014
  GetBodyHeight        normal=1024
  GetFootRaiseHeight   normal=1025
  Handstand            normal=1301
  MoonWalk             normal=1305
  OnesidedStep         normal=1303
  RightFlip            normal=1043
  StandOut             normal=1039
  Standup              normal=1050
  SwitchGait           normal=1011
  TrajectoryFollow     normal=1018
  Trigger              normal=1012
  Wallow               normal=1021
  WiggleHips           normal=1033

==============================================================================
4. MCF commands NOT exposed by this project
==============================================================================
  BackStand            MCF=2050
  ClassicWalk          MCF=2049
  ContinuousGait       MCF=1019
  CrossStep            MCF=2051
  EconomicGait         MCF=1063
  Euler                MCF=1007
  FreeAvoid            MCF=2048
  FreeBound            MCF=2046
  FreeJump             MCF=2047
  FreeWalk             MCF=2045
  FrontFlip            MCF=1030
  GetAutoRecovery      MCF=2055
  GetSpeedLevel        MCF=1026
  GetState             MCF=1034
  LeadFollow           MCF=2056
  Pose                 MCF=1028
  Scrape               MCF=1029
  SetAutoRecovery      MCF=2054
  SpeedLevel           MCF=1015
  StaticWalk           MCF=1061
  SwitchAvoidMode      MCF=2058
  SwitchJoystick       MCF=1027
  TrotRun              MCF=1062

==============================================================================
5. what we expose, and which command each maps to
==============================================================================
  backflip           cmd=BackFlip         settles=False dangerous=True  params: wait
  balance_stand      cmd=BalanceStand     settles=False dangerous=False params: wait
  content            cmd=Content          settles=False dangerous=False params: wait
  damp               cmd=Damp             settles=False dangerous=False params: wait
  dance              cmd=Dance1           settles=False dangerous=False params: which, wait
  demo_show          cmd=Dance2           settles=True  dangerous=False params: forward, spin_turns, speed
  ensure_standing    cmd=?                settles=False dangerous=False params: wait
  face_direction     cmd=?                settles=True  dangerous=False params: degrees
  front_jump         cmd=FrontJump        settles=False dangerous=True  params: wait
  front_pounce       cmd=FrontPounce      settles=False dangerous=True  params: wait
  handstand          cmd=HandStand        settles=False dangerous=False params: enable, wait
  heart              cmd=Heart            settles=False dangerous=False params: wait
  hello              cmd=Hello            settles=False dangerous=False params: wait
  left_flip          cmd=LeftFlip         settles=False dangerous=True  params: wait
  move_velocity      cmd=Move             settles=True  dangerous=False params: vx, vy, vyaw, seconds
  patrol             cmd=?                settles=True  dangerous=False params: legs, speed
  recovery_stand     cmd=RecoveryStand    settles=False dangerous=False params: wait
  rise_sit           cmd=RiseSit          settles=False dangerous=False params: wait
  sit                cmd=Sit              settles=False dangerous=False params: wait
  spin               cmd=?                settles=True  dangerous=False params: turns, rate
  stand_down         cmd=StandDown        settles=False dangerous=False params: wait
  stand_up           cmd=StandUp          settles=False dangerous=False params: wait, settle
  stop               cmd=StopMove         settles=True  dangerous=False params: (none)
  strafe             cmd=Move             settles=True  dangerous=False params: distance, direction, speed
  stretch            cmd=Stretch          settles=False dangerous=False params: wait
  turn               cmd=Move             settles=True  dangerous=False params: degrees, rate
  turn_left          cmd=Move             settles=True  dangerous=False params: degrees, rate
  turn_right         cmd=Move             settles=True  dangerous=False params: degrees, rate
  walk_backward      cmd=Move             settles=True  dangerous=False params: distance, speed
  walk_forward       cmd=Move             settles=True  dangerous=False params: distance, speed
  walk_square        cmd=?                settles=True  dangerous=False params: side, speed, turns

==============================================================================
6. obstacle-avoidance API (separate topic, not used yet)
==============================================================================
  SWITCH_SET                       1001
  SWITCH_GET                       1002
  MOVE                             1003
  USE_REMOTE_COMMAND_FROM_API      1004

totals: normal=49 mcf=43 exposed=31 mcf_not_exposed=23
