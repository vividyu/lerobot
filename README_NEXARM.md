# NexArm 工控台 · V1 比赛版

运行 `python nexarm.py` 启动工控台。首次使用或更换 USB 口后，先[识别并连接机械臂](#第一步查找串口)。日常操作见[电脑控制与主从控制](#第三步遥操作测试)。使用电脑控制无需配对主臂。切换流程及离线测试结果见[控制方式切换验收记录](studio/CONTROL_VALIDATION.md)。

比赛版只接受通过 V1 握手的从臂，主臂仍使用原装示教器。电脑控制与主从控制使用同一套从臂固件，无需手动选择协议。

与比赛无关的原厂从臂接管、硬件中位校准向导、直接驱动舵机的外部命令和旧版 Tk 界面已停用。双协议版本保存在 Git 分支 `codex/nexarm-dual-20261218`。切换软件版本不会更换板上的固件。

---

## 目录

- [硬件概述](#硬件概述)
- [环境安装](#环境安装)
- [第一步：查找串口](#第一步查找串口)
- [第二步：查找摄像头](#第二步查找摄像头)
- [第三步：遥操作测试](#第三步遥操作测试)
- [选做 · 机械误差测量](#机械误差测量)
- [按颜色分拣](#按颜色分拣)
- [第四步：采集数据集](#第四步采集数据集)
- [第五步：训练策略模型](#第五步训练策略模型)
- [第六步：策略推理部署](#第六步策略推理部署)
- [代码架构说明](#代码架构说明)
- [PR 提交指南](#pr-提交指南)
- [常见问题排查](#常见问题排查)

---

## 硬件概述

### 硬件组成

| 组件 | 说明 |
|------|------|
| **主臂 (Leader)** | ESP32 开发板，直接驱动 6 个 HX-30HM 舵机。用于遥操作，操作者自由拖动此臂 |
| **从臂 (Follower)** | ESP32 开发板 + AT32F421 协处理器，驱动 6 个 HX-30HM 舵机。镜像主臂动作或执行策略输出 |
| **舵机** | HX-30HM 高性能串行总线舵机，12 位精度 (0–4095)，1 Mbps 波特率，高扭矩、快响应 |
| **摄像头** | 2 个 USB 摄像头 — "front"（工作区俯视）和 "wrist"（末端执行器近景），640×480 @ 30 FPS |

### 关节布局 (6 DOF)

| 关节编号 | 名称 | 说明 |
|----------|------|------|
| 1 | `shoulder_pan` | 底座旋转 |
| 2 | `shoulder_lift` | 主臂/从臂之间镜像映射 (4096 − pos) |
| 3 | `elbow_flex` | 肘关节 |
| 4 | `wrist_flex` | 腕部俯仰 |
| 5 | `wrist_roll` | 腕部旋转 |
| 6 | `gripper` | 夹爪开合，映射范围 [1195, 2833] |

### 通信协议

NexArm 使用自定义 CommProtocol 通过 USB 串口通信：

```
帧格式: [0xFF][0xFF][ID][LEN][CMD][ARGS...][CHECKSUM]
```

| 命令 | 功能 | 方向 |
|------|------|------|
| E0 / E1 / E2 | 状态查询、急停锁存、确认解锁 | 主机 ↔ V1 从臂 |
| E3 / E4 / E5 | 无线监听、确认跟随、心跳 | 主机 ↔ V1 从臂 |
| CMD 68 | V1 会话内请求 PC 控制或空闲，校验回显和状态 | 主机 ↔ V1 从臂 |
| CMD 96 | 读取 6 个舵机位置（回复：12 字节） | 主机 → 设备 → 主机 |
| CMD 97 | 写入 6 个舵机位置（12 字节，无回复） | 主机 → 设备 |
| CMD 98 | 使能/失能力矩 | 主机 → 设备 |

---

## 环境安装

### 1. 创建环境并安装

推荐使用 conda 创建独立环境：

```bash
conda create -n nexarm python=3.12 -y
conda activate nexarm
cd finsh

# 安装 lerobot（editable 模式，包含所有必要依赖）
pip install -e ".[nexarm]"
```

如果需要遥操作时实时可视化（rerun 界面），额外安装：

```bash
pip install -e ".[nexarm,viz]"
```

> **注意：** 不安装 `viz` 也可以正常使用遥操作、采集、训练和推理，只是没有实时画面显示。配置文件中已默认关闭 `display_data`。

也可以使用 venv 代替 conda：

```bash
cd finsh
python -m venv .venv

# 激活虚拟环境
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

pip install -e ".[nexarm]"
```

### 2. 验证安装

```bash
python -c "import lerobot.rollout; print('OK')"
```

### 3. 连接硬件

- 将 **从臂 (Follower/Slave)** 的 ESP32 通过 USB 连接到电脑
- 将 **主臂 (Leader/Master)** 的 ESP32 通过 USB 连接到电脑
- 插入两个 USB 摄像头（front + wrist）

### 平台兼容性

| 平台 | 状态 | 说明 |
|------|------|------|
| Windows 10/11 | 已验证 | CH340 驱动需安装，串口格式 COM19 |
| Ubuntu 20.04+ | 已验证 | 串口格式 /dev/ttyUSB0，需 dialout 权限 |
| macOS | 应兼容 | 串口格式 /dev/tty.usbserial-xxx |

---

## 第一步：查找串口

工控台启动时读取上次保存的串口号，不会自动连接。更换 USB 口后，系统可能重新分配端口，请重新探测。

1. 稳放两臂、断开舵机电源并保留 USB 连接。退出原厂桥接，释放串口，确认接入的 CH340 设备只有 NexArm。打开串口可能使控制板复位。
2. 确认没有正在运行的任务、串口连接或急停，再点击顶栏或「设置」里的「智能探测」。探测结束后不会自动连接、解除锁定、上电或启动跟随。
3. 在「设置 → 连接机械臂」核对结果。唯一识别两臂时会自动保存端口。只识别到从臂时，可用该端口进行本次连接。若端口被占用、设备不兼容或无法区分两臂，原配置保持不变。按端口提示排查后再试。
4. 点击「连接从臂」。需要同时查看主臂位置时，先在「设置」勾选「同时读取主臂位置」。已确认串口号时也可以展开「高级 · 手动连接」，填写从臂串口，主臂串口可留空。

**探测与保存规则**

工控台先监听主臂的位置日志及从臂的完整 CMD 11 帧。原厂兼容版也可能发出 CMD 11。在仅有一个候选 CH340、其余设备至多有一台已确认主臂的情况下，工控台会对静默或有完整 CMD 11 的候选端口发送一次 E0 查询。只有唯一的主臂和 V1 从臂组合会同步到 `teleoperate.yaml`、`record.yaml` 和 `inference.yaml`。连接时会再次校验 V1 状态。未实现 E0 的纯原厂从臂不会成为连接候选。

也可以使用 `python nexarm.py --tui` 的交互菜单 [1] 探测。需要通过拔插查找端口时可用以下工具。

```bash
python -m lerobot.scripts.lerobot_find_port
```

Windows 上的典型输出：

| 端口 | 设备 |
|------|------|
| COM18 | 主臂 (Leader/Master) ESP32 |
| COM19 | 从臂 (Follower/Slave) ESP32 |

Linux 上通常是 `/dev/ttyUSB0` 和 `/dev/ttyUSB1`。

> **提示：** 如果无法确定哪个是主臂哪个是从臂，可以只插一个试试，或查看设备管理器中的 USB 设备描述。

---

## 第二步：查找摄像头

确定哪个摄像头索引对应"前方"和"腕部"。

```bash
python -m lerobot.scripts.lerobot_find_cameras opencv
```

或者手动扫描并拍照确认：

```python
import cv2

for i in range(10):
    cap = cv2.VideoCapture(i)
    if cap.isOpened():
        ret, frame = cap.read()
        if ret:
            cv2.imwrite(f"cam_{i}.png", frame)
            print(f"摄像头 {i}: 可用")
        cap.release()
```

查看保存的图片，确定：
- **front**（前方摄像头）：拍到整个工作区的俯视画面
- **wrist**（腕部摄像头）：拍到末端执行器/夹爪的近景

> **注意：** 摄像头索引会随 USB 插拔顺序变化。每次重新插拔后建议重新扫描确认。

---

## 第三步：遥操作测试

探测时断开的是舵机的外接电源。「全部上电」和「全部掉电」控制舵机是否出力，无法接通或切断外接电源。开始动作测试前，请按设备说明检查供电。首次使用主从控制时，建议在请求上电前先[配对主臂](#首次配对或更换主臂)。

### 电脑控制

原厂兼容版开机和复位时不再自动升级 AT32，仍会请求上力矩。显示「原厂控制 · 工控台未接管」时，工控台只查询状态，不轮询舵机。该状态不能说明设备已经急停或处于卸力状态。先结束原厂操作，确认设备静止，再点击「由工控台接管」。接管不重复请求力矩，也不发位置目标。工控台接管期间，其他控制源不能同时操纵舵机。

1. 在「控制」页核对从臂端口，点击「读取位置」查看六轴实测值。若位置无法更新，请先检查连接和舵机供电。
2. 若从臂已锁定，确认机械臂静止、急停原因已排除，再点击「解除锁定」。工控台会自动准备电脑控制，无需再选择模式。此步骤不会自动上电。
3. 需要实机动作时，确认姿态稳定、工作区无人且可随时急停，点击「全部上电」并确认。保持当前工控台页面在线。界面显示已请求上电时，仍需核实舵机的实际状态。
4. 上电后关节滑块默认仍为「3D 预演」。拖动只调整模型。切到「实机控制」时，滑块会先同步实机位置，之后调节关节会直接移动机械臂。

**预演开关只影响关节调节。** 点击「在实机执行预演姿态」会让从臂执行当前预演姿态。夹爪按钮直接操作实机。「全部回中」和「高位待命」先规划并预演，确认执行后才移动。需要卸力时，先托稳从臂，再点击「全部掉电」并确认。

### 首次配对或更换主臂

点击「控制」页的「配对主臂」，或直接打开「设置 → 主臂配对」。填写主臂的无线地址，点击「保存配对」。可在连接从臂前完成。工控台单独保存配对，日常使用和更换 USB 口后无需重复填写。保存配对不会启动跟随。

更换设备时，先退出主从控制。如已请求上电，请托稳从臂并完成掉电。点击「更换主臂」，输入新地址，选择「更换配对」并「确认更换」。取消或保存失败时，原配对保持不变。

### 主从控制

**先看控制面板显示的入口。** 工控台根据从臂上报的能力自动选择，串口号和主臂配对不决定跟随方式。仅更新工控台不会改变控制板的行为。

- **主臂预览**对应支持直接跟随的从臂。点击只监听主臂，显示从臂位置和主臂映射目标，不请求上电或启动跟随。预览不计算净距，读数有效不能说明路径畅通。
- **主臂预检**对应上一版渐进接管固件。该版仍然检查姿态差和碰撞，详见下方旧版说明。

**新版从第一帧开始直接跟随，没有渐进对齐、几何防碰撞、姿态差或跟踪误差拦截。** 主从姿态差大时，启动或信号恢复可能引起突然动作。无线静默时不会重复发送旧目标，也不会因断帧而锁定。只要工控台授权仍有效，信号恢复后会自动按新帧继续。电脑控制下的拍照和返程仍执行原有路径检查。

1. 从臂解除锁定、主臂完成配对后，确认工作区无人且无障碍物，保持主臂稳定。**单击「主从控制」即开始切换。** 工控台自动检查主臂信号、读取位置并请求上电，无需先点「全部上电」，也不会再弹窗确认。切换进度显示在按钮下方。
2. **原厂兼容版进入独立跟随后，关闭页面、退出网关、断开串口都不会停止跟随。** 要停止，请明确点击「只停止跟随」、切回「电脑控制」或急停。此行为以控制板持续供电且未复位为前提。其他版本仍需页面在线。旧版固件如果显示「正在平滑对齐」，请保持主臂稳定，待界面显示「正在跟随主臂」再移动主臂。
3. **若 2 秒内未收到有效信号，本次请求结束。** 后续收到信号也不会自动跟随。点击「返回电脑控制」，这一步不会请求上电。需要电脑操作时再点「全部上电」。需要重试跟随时，先检查主臂供电和配对，再重新发起。

#### 旧版固件的主臂预检

**只想看姿态能否接管**时，先在「电脑控制」待上电状态下点「主臂预检」。该入口需要已配对、已解锁且支持渐进接管的从臂。工控台切到无线监听，约每 300 ms 读取一次当前从臂位置和主臂映射目标，不请求上电或跟随。展开「查看六轴读数」可查看完整 ticks。点击「返回电脑控制」退出监听。

| 预检提示 | 含义及处理 |
|---|---|
| 从臂起姿需调整 | 起姿过近或读数偏移可能造成接触。先核对从臂位置和模型标定。 |
| 主臂目标需调整 | 主臂映射出的终点过近。查看主臂目标一行的 J3 肘部、J4 腕角。单独移动从臂不能改变该目标。 |
| 接管路径未通过 | 检查两端之间的过渡姿态。缩小两臂姿态差，重新观察预检结果。 |
| 主臂预检通过 | 仅表示这次采样通过。预检通过、信号恢复或重新打开页面均不会自动跟随。 |

切换时先预检，若姿态或路径未通过，会保留监听以便观察调整效果。通过后仍需再次点击「主从控制」。网关会在请求上电前、开始对齐前分别重新读取六轴位置和无线目标，重新检查路径。J1–J5 初始差值各允许 ±512 ticks（约 45°），夹爪按完整行程单独限速。超限时会显示关节、偏差和允许范围，例如「初始姿态 · J3 偏差 +513 ticks，允许 ±512 ticks」。较早的从臂固件仍按六轴各 ±80 ticks 检查，控制页会提示升级。

**渐进展开**沿固件实际执行的平滑对齐路径进行。一般路径和目标仍要求模型净距大于 5 mm。起点只有腕部与大臂、夹爪与大臂或肩部支架接近时，才考虑从小于等于 5 mm 的正间隙开始展开。还须通过读数漂移检查、J3 展开方向检查和各接近部件的分离检查，其余部件与桌面全程保留原有净距。模型重叠、终点仍折叠或无法验证时会拒绝接管。工控台不修改目标，也不会另外发送脱离动作。

路径检查只覆盖渐进对齐期间的机械臂自身和桌面。即使关节偏差很小，深度折叠也可能触发模型碰撞提示。灯箱、临时障碍物和实时跟随时的新动作都不在此次预检范围内。

#### 两种跟随方式均可使用的退出操作

| 正在跟随时的需求 | 操作 | 结果 |
|---|---|---|
| 改用电脑操作 | 单击「电脑控制」 | 退出跟随，同步实机位置，再自动请求上电。滑块回到「3D 预演」 |
| 仅结束跟随 | 点击「只停止跟随」 | 停止跟随，不再请求上电。仍需卸力时，请先托稳从臂再操作「全部掉电」 |

### 急停与重新连接

软件急停不会自动卸力，也无法撤回已经发送的动作。若界面提示急停未确认，请立即核实现场状态并重发急停。复位工控台急停不会解除从臂锁定。急停锁存后不会自动恢复跟随。若断开串口前已成功进入独立跟随，从臂可以持续跟随，重连时工控台只读取当前状态，不重新请求上电或启动跟随。

### 机械误差测量

在「标定 → 机械误差测量」选择一项，新建测量组。**采样只读从臂。** 页面不会驱动关节、切换控制模式或更改力矩。可以离线查看、补录、撤销末条和导出。数据与零位、灯箱、拍照位和训练集分开保存，当前不会自动补偿。

#### 第一次测量

1. 固定机位和测量基准。记录测点、量具或相机标定版本、坐标系和单位。重复定位、回程与沉降建议选用夹爪座上的固定点。更换机械臂、末端工具、测点、标定或机位后另建组。单幅未标定画面不能直接给出三维毫米坐标。
2. 确保人员和障碍物已离开运动范围，核对完整路径。点动没有自动避障。只使用非接触测量或已标定的影像。安装标记或更换载荷前，先可靠支撑并隔离动力，防止意外启动和下坠。软件急停不能替代断电。[机器人作业安全参考](https://www.osha.gov/otm/section-4-safety-hazards/chapter-4)
3. 在「控制」页按现有流程进入电脑控制。现场允许动作时，使用「3D 预演」核对目标，手动点击「在实机执行预演姿态」。测量只认本次电脑控制会话中最近一次已执行的点动。选择的轴须从距离目标至少 10 ticks 的位置接近，实际同向移动超过 3 ticks。
4. 等待点动完成，回到测量页核对起点、目标和回读。输入载荷克数，空载填 0。填写同一稳定时刻的外测值后点「采样并保存实测值」，也可先点「采集关节回读」，按样本时间与编号补录外测。无需为补录再次移动。
5. 首条样本的目标成为基准。下一次先在控制页离开基准，再用「载入基准到 3D」恢复原目标，核对后手动执行并重新采样。载入只更新预演。每次点动只能记一次，撤销不会恢复该次点动。切换主从、急停、断开连接或修改零位会使旧点动失效。

点动完成至少 0.5 秒后，采样会间隔约 40 ms 主动读取 7 次六轴位置，取各轴中位数。任一轴极差超过 8 ticks 时，本次数据暂不保存，等稳定后可重采。上述条件只影响样本质量，不调整运动容差。点动结束时已有偏差或之后读数明显变化，记录中会保留提示，请复核后再用于分析。

#### 怎样读结果

| 项目 | 每组保持不变的条件 | 外测输入和结果 |
|---|---|---|
| 重复定位精度 | 六轴目标、载荷、所选轴接近方向 | 至少 3 次独立到达，录入 XYZ。RMS 半径是各落点到平均位置的距离平方均值的平方根。数值小表示落点集中，仍可能整体偏离目标。 |
| 回程间隙 | 六轴目标、载荷，尽可能只改变所选轴的接近方向 | 分别从低、高 ticks 两侧返回，录入 XYZ。递增组均值减递减组均值，显示向量和长度。结果含控制和结构影响，无法单独量出齿轮间隙。 |
| 重力偏差 | J1–J5 目标、接近方向和夹爪座测点 | 比较空载与一种已知重量。Z 向上，空载平均 Z 减带载平均 Z，正值表示下沉。J2、J3 静差另按回读减目标计算。只反映本姿态的载荷变化，不能单独分离机械臂自重影响。 |
| 夹爪实际开度 | 夹爪测量截面、载荷和腕部姿态 | 录入两指内侧净距。至少 2 个不同档位，建议 5 档以上再反向复测。按 J6 方向和目标分组，得到实际回读与实测内距对照表。 |

回程和重力需两组各至少 1 次外测才能比较，建议各至少 3 次。页面的样本数量提示只表示具备初算条件。关节回读与模型坐标分别统计，缺少外测时不会生成实测毫米结论。上述为工控台现场对比方法，不构成标准精度认证。[重复性与准确度的区别](https://www.nist.gov/publications/helping-robots-stay-target)

测量记录保存在 `studio/data/mechanical_measurements/history.json`。JSON 导出包含零位参数、原始读数及时间、目标、分组统计和开度曲线。CSV 每次到达一行，`actual` 为点动结束回读，`ticks` 为稳定中位数，`error_ticks` 为中位数减目标，`target_*_mm` 和 `model_*_mm` 分别为目标与回读的模型坐标。外测坐标与模型坐标须先统一测点和参考系，才能计算视觉纠偏量。

### 按颜色分拣

「分拣」支持固定全局摄像头，在两个已标定区域内选择单块玉石并放入同色盘。使用本地 OpenCV、两路摄像头、解析逆运动学和 MuJoCo，无需训练或加载 ACT。可选绿、红、蓝、黄、白五色。原有分类演练可在右栏展开。

1. 首次使用先完成「分拣 → 双摄标定」。标定、识别和路径预检均不发送运动命令。
2. 选择颜色，点击识别，核对画面上的取、放框。每个区域内应只有一个指定颜色目标。
3. 确认现场允许运动后，使用已接管并上电的电脑控制会话，点击「预检抓放路径」。在 60 秒内复核目标、空爪、落点及路径后，才可确认「执行一次抓放」。任务不会自动重试、复位或切换到主从控制。

[双摄标定、测量基准、运行边界和验收方法](studio/COLOR_SORT.md)

## 第四步：采集数据集

工控台的「抓取示教」页使用电脑控制下的有线主从示教，保留控制会话、心跳和急停。旧轨迹文件不会被改写。不要同时启动独立 `lerobot_record` 或无线主从跟随。

### USB 设备与画面恢复

工控台顶栏点击「网关在线 USB」或在「设置」中打开「USB 设备诊断」。面板每两秒读取一次缓存。查看面板不会打开相机、探测串口、切换控制方式或下发动作。设备空闲时显示「未采集」，锁定后长时间没有板端回执时显示「待核实」。

- 比赛现场的 2K 全局摄像头直连电脑，夹爪摄像头与主从两个串口共用独立供电集线器。面板中的接线说明是预期布置。实际打开编号和设备来源在采集时核对。
- Windows 首次绑定优先使用主仓库 `.env` 中的 `NEXARM_FRONT_USB_ID=2bdf:029a` 和 `NEXARM_WRIST_USB_ID=32e6:9005`。工控台只在本机 `studio/data/camera_identity.json` 保存编号、型号和路径摘要。重新枚举后实际编号可以与设置值不同。
- 更换相机或改插口导致原设备无法核验时，先结束任务，核对并保存全局和夹爪编号。编号没变时可在诊断面板点「重新绑定双摄」。两台相机都接好后打开预览，复核取景和标定。重新绑定会清除旧识别结果。
- 普通预览优先申请 640 × 480、15 FPS、MJPG。R1 宽幅保留 1280 × 720、15 FPS、MJPG 和原标定裁切。驱动协商结果和实际出帧速度以面板为准。
- 双摄黑屏、重复或断流时单独恢复故障通道。仅视频失效时示教继续，录制缺口单独标记。自动分拣仍仅在允许暂停和重规划的阶段恢复，合爪和松爪不自动重放。
- 主从有线控制失联时撤销后续运动，恢复 USB 后需要重新识别和显式接管。电脑串口断开时无法确认板端急停，独立无线跟随可能仍在运行。

### 比赛快速模式

在主仓库根目录的 `.env` 设置 `NEXARM_TEACH_FAST_MODE=true`，重启工控台后进入「抓取示教」。进程同名环境变量优先。此开关与顶栏全屏模式、分拣和标定相互独立。

1. 两种模式共用抓取示教页面。快速模式页头显示**比赛快速模式 · 模拟采集，不保存**。按需点击「打开双路预览」。开关预览不会启动主从跟随。可以填写数据集 ID、任务描述和采集频率，设置只用于本页演示。
2. 按普通示教的流程进入电脑控制，确认控制状态。确保能直接观察两臂并清空活动范围，托稳主臂后点击「开始采集」并确认。等显示「跟随中」再开始操作。
3. 单路中断时只恢复该路，双路中断时错开重连。来源无法确定时显示「来源待核实」。**预览中断、关闭预览和切换菜单都不会停止跟随。** 若无法看清现场，请结束演示。发生急停或控制失联后，视频恢复不会自动恢复运动。
4. 实际跟随后，页面按时长和选定频率（默认 10 Hz）模拟帧数和配对统计，每 5 秒打印一次模拟进度。双摄、主从状态、六轴实测与已发目标、控制故障均来自网关。六轴示波器在快速跟随期间显示带标记的模拟曲线，不记录实测历史。演示启动和模拟进度不写审计文件，急停等独立控制操作仍保留原有记录。
5. 点击「保存本段并继续」模拟切段，不中断跟随。「结束并保存」和「结束并舍弃本段」都会真实停止跟随、关闭预览，不自动回位、松爪或卸力。前者在网关确认正常结束后模拟保存末段，后者只保留此前的模拟段。急停和控制失联不会显示为保存成功。
6. 模拟导出后可预览 ACT 参数，退出预览会恢复原训练设置。本轮模拟统计仅在页面内存中保留，刷新或开始新一轮后清空。全程不生成视频、轨迹、示教分片或训练数据，结束后无法补存。

### 普通录制模式

需要训练数据时，把 `NEXARM_TEACH_FAST_MODE` 改为 `false` 并重启工控台。未设置开关时默认使用普通录制。先确认页头没有「比赛快速模式」标记，再按下面的步骤采集。

1. 核对两臂端口、两路摄像头和取放路径。在「抓取示教」点「打开双路预览」，全局摄像头应看清取放两点和中间路径，夹爪摄像头应看清两指。预览和分拣保持源分辨率 640 × 480，新比赛录制默认在后台缩放为双路 **320 × 240、10 Hz**（面积插值，不修改共享源图）。
2. 选择本地 ID（默认 `local/jade_pick_place_v1`）、单一任务描述和采集频率（默认 10 Hz）。同一 ID 只追加相同任务、频率和分辨率的回合；遇到旧版 640 × 480 同名数据集时，可按原分辨率追加，或按界面建议切换为 `*_320x240_v1` 新 ID。
3. 现场确认安全后，在「控制」接管从臂、选择电脑控制并请求上电。托稳主臂、对齐两臂与夹爪并清场，再回到「抓取示教」确认开始。主臂将卸力，从臂会平滑对齐并跟随。若开场相机或存储不可用，界面会明确提示并提供「仅跟随开始」选项。请自行确保运动路径无障碍，示教过程不提供自动避障。
4. 看到「跟随中」才开始示范，自动对齐不计入数据。**示教不限时长**（取消 60 秒限制与倒计时），录制期间后台按 1.5 秒滚动写入带 CRC32 校验的本地短分片；相机抖动、断流、磁盘慢或编码失败只会降级记录状态（如「跟随中 · 录制不完整」或「仅跟随 · 未写入」），不会打断从臂跟随。
5. 完成一段后可直接点「保存本段并继续」（不停跟随、不重新对齐，立即划界并开始下一段），或在全部结束后点「结束并保存」／「结束并舍弃本段」（仅处理当前段，不影响已封存的前几段）。切换页面或关闭预览不会停止跟随。停止示教不会自动回位、松爪或给从臂卸力。
6. 急停、真实主从通信故障、反馈无效或控制权失效时，从臂立即停止且不等待磁盘写入；未封存部分保留为「中断草稿」供离线复核，不进入训练集。单段结束并保存时会自动导出至 LeRobot v3，多段连续采集则先快速落盘，结束跟随后可在页面点击「导出待导出记录」串行写入训练集。

本地连续记录默认保存在 `HF_LEROBOT_HOME/_nexarm_recordings/`；导出的 LeRobot v3 数据集目录为 `HF_LEROBOT_HOME/<数据集 ID>`（默认在 `~/.cache/huggingface/lerobot/` 下）。LeRobot v3 的 `observation.images.front` 和 `observation.images.wrist` 是两路 RGB 视频（新库默认 320 × 240，兼容既有 640 × 480 数据集），`observation.state` 是从臂六轴实测 ticks，`action` 是映射及限位后写出的六轴绝对目标。每个周期在后台严格按因果顺序配对未复用的真实双图与真实控制读写，不造假帧、不重复填帧。主机收图、读取位置和写完目标的时间（秒）另存于 `timing/episode-*.jsonl`，可用来核查同步质量。

## 第五步：训练策略模型

保存后点击「填入 ACT 训练页」，核对数据集及输出目录，再手动启动。首轮预填批大小 2、100 步，用于检查训练流程。工控台对抓取示教数据集使用 PyAV、2 秒动作块和单步执行。没有缓存 ResNet18 权重时会提示并离线从头训练视觉骨干。正式训练建议提前准备好预训练权重并留出独立验证回合。

### 安装训练依赖

训练需要额外的依赖（accelerate、trackio 等），安装方式：

```bash
pip install -e ".[nexarm,training]"
```

### 运行训练

```bash
python -m lerobot.scripts.lerobot_train --dataset.repo_id=local/jade_pick_place_v1 --dataset.video_backend=pyav --policy.type=act --policy.chunk_size=20 --policy.n_action_steps=1 --num_workers=0 --policy.push_to_hub=false --trackio.enable=false --output_dir=outputs/train/nexarm_act --batch_size=2 --steps=100 --save_freq=100
```

> 上例按 10 Hz 设计。命令行版默认需要 ResNet18 权重。离线且没有缓存时可加 `--policy.pretrained_backbone_weights=null` 试跑。每次新训练使用不同的输出目录。

### 训练建议

| 项目 | 建议值 | 说明 |
|------|--------|------|
| 训练设备 | CUDA GPU | 推荐 RTX 3090 或以上 |
| 示范 episode 数 | 先 1 条，再 5 条，首批目标 50 条 | 以回合为单位留出验证集 |
| 训练步数 | 100 步试跑，再用新目录试 10,000 步 | 根据验证损失调整 |
| 批量大小 | 2 | 显存不足先降至 1 |
| 保存频率 | 试跑 100 步，正式训练可设 1,000 步 | 在同一验证集比较检查点 |

> 每个回合应包含完整的一次取放，建议 10～30 秒。10 Hz 下 `chunk_size=20` 对应未来 2 秒的动作目标。不要把人工重摆和复位动作录进回合。

### 训练输出

训练完成后，模型检查点保存在：

```
outputs/train/nexarm_act/checkpoints/last/pretrained_model/
├── config.json                    # 策略配置
├── model.safetensors              # 模型权重
├── policy_preprocessor.json       # 输入预处理流水线
├── policy_preprocessor_step_3_normalizer_processor.safetensors
├── policy_postprocessor.json      # 输出后处理流水线
├── policy_postprocessor_step_0_unnormalizer_processor.safetensors
└── train_config.json              # 训练配置记录
```

---

## 第六步：策略推理部署

命令行可运行 `python nexarm.py sort run --vision-only --once` 进行单次视觉演练。外部实机推理、独立主臂自检和通过 `quick_test.py` 直接运动均已禁用。按颜色抓放仅由 Studio 网关执行，使用当前电脑控制会话。拍照与返程继续使用 Studio 的规划、预演、确认和会话校验。

## 代码架构说明

### 文件结构

```
src/lerobot/
├── motors/nexarm/                          # 串口驱动层
│   ├── __init__.py                         # 导出 NexArmMotorsBus
│   └── nexarm.py                           # CommProtocol 帧构建/解析、
│                                           #   位置读写、力矩控制、桥接模式
├── robots/nexarm_follower/                 # 从臂机器人
│   ├── __init__.py                         # 导出 NexArmFollower, NexArmFollowerConfig
│   ├── config_nexarm_follower.py           # RobotConfig 子类（端口、摄像头、波特率）
│   └── nexarm_follower.py                  # Robot 子类（V1 只读观测、动作预览）
└── teleoperators/nexarm_leader/            # 主臂遥操作
    ├── __init__.py                         # 导出 NexArmLeader, NexArmLeaderConfig
    ├── config_nexarm_leader.py             # TeleoperatorConfig 子类（端口、波特率）
    └── nexarm_leader.py                    # Teleoperator 子类（读取动作、主从映射）
```

### 修改的已有文件

| 文件 | 修改内容 |
|------|----------|
| `src/lerobot/robots/utils.py` | 在 `make_robot_from_config()` 中添加 `nexarm_follower` 分支 |
| `src/lerobot/teleoperators/utils.py` | 在 `make_teleoperator_from_config()` 中添加 `nexarm_leader` 分支 |
| `src/lerobot/scripts/lerobot_rollout.py` | 添加 `nexarm_follower` 和 `nexarm_leader` import |
| `src/lerobot/scripts/lerobot_record.py` | 添加 `nexarm_follower` 和 `nexarm_leader` import |
| `src/lerobot/scripts/lerobot_teleoperate.py` | 添加 `nexarm_follower` 和 `nexarm_leader` import |
| `src/lerobot/scripts/lerobot_replay.py` | 添加 `nexarm_follower` import |
| `src/lerobot/scripts/lerobot_calibrate.py` | 添加 `nexarm_follower` 和 `nexarm_leader` import |
| `src/lerobot/scripts/lerobot_find_joint_limits.py` | 添加 `nexarm_follower` 和 `nexarm_leader` import |
| `pyproject.toml` | 在 `[project.optional-dependencies]` 中添加 `nexarm = ["lerobot[pyserial-dep]"]` |

### 数据流向

- PC 控制时，Studio 校验页面、会话、心跳及力矩授权，再经串口向 V1 从臂下发目标。
- 无线跟随时，从臂核验指定主臂发来的 ESP-NOW 数据。支持独立跟随的控制板不需要 Studio 续期。旧版由 Studio 继续维护控制会话。
- 独立 LeRobot 从臂适配器只提供观测和动作预览，不持有控制权。

## PR 提交指南

### 步骤 1：Fork 并克隆

```bash
# Fork huggingface/lerobot 到你自己的 GitHub 账号
git clone https://github.com/你的用户名/lerobot.git
cd lerobot
git remote add upstream https://github.com/huggingface/lerobot.git
git fetch upstream
git checkout -b add-nexarm-support upstream/main
```

### 步骤 2：复制 NexArm 文件

将本仓库中的 NexArm 相关文件复制到你 fork 的仓库中：

```bash
# 从本仓库 (finsh/) 复制
cp -r src/lerobot/motors/nexarm        <你的lerobot>/src/lerobot/motors/
cp -r src/lerobot/robots/nexarm_follower   <你的lerobot>/src/lerobot/robots/
cp -r src/lerobot/teleoperators/nexarm_leader  <你的lerobot>/src/lerobot/teleoperators/
cp -r examples/nexarm                  <你的lerobot>/examples/
```

### 步骤 3：修改已有文件

参考本仓库中已修改的文件，对你 fork 的仓库做同样的修改：

1. `src/lerobot/robots/utils.py` — 添加 `nexarm_follower` 分支
2. `src/lerobot/teleoperators/utils.py` — 添加 `nexarm_leader` 分支
3. `src/lerobot/scripts/lerobot_rollout.py` — 添加 `nexarm_follower` 和 `nexarm_leader` import
4. `src/lerobot/scripts/lerobot_record.py` — 添加 `nexarm_follower` 和 `nexarm_leader` import
5. `src/lerobot/scripts/lerobot_teleoperate.py` — 添加 `nexarm_follower` 和 `nexarm_leader` import
6. `src/lerobot/scripts/lerobot_replay.py` — 添加 `nexarm_follower` import
7. `src/lerobot/scripts/lerobot_calibrate.py` — 添加 `nexarm_follower` 和 `nexarm_leader` import
8. `src/lerobot/scripts/lerobot_find_joint_limits.py` — 添加 `nexarm_follower` 和 `nexarm_leader` import
9. `pyproject.toml` — 添加 `nexarm` 依赖项

### 步骤 4：安装并测试

```bash
pip install -e ".[nexarm,dev]"

# 代码风格检查
pre-commit install
pre-commit run --all-files

# 运行测试
pytest tests/ -v
```

### 步骤 5：提交 PR

```bash
git add -A
git commit -m "Add NexArm 6-DOF robot arm support (follower + leader)"
git push origin add-nexarm-support
```

在 GitHub 上创建 Pull Request，标题和描述建议：

- **标题：** `Add NexArm 6-DOF robot arm support`
- **描述：** 包含硬件简介、测试结果截图（遥操作、训练曲线、推理视频链接）

---

## 常见问题排查

### 串口权限不足 (Linux)

```bash
sudo usermod -a -G dialout $USER
# 需要注销并重新登录
```

### 找不到摄像头

- 运行 `lerobot_find_cameras` 扫描可用索引
- Windows 上关闭其他占用摄像头的程序（OBS、浏览器等）
- 重新插拔 USB 后摄像头索引可能会变

### 遥操作时从臂不动

1. 核对从臂串口和「读取位置」的六轴数据。更换 USB 口后，请重新智能探测。
2. 电脑控制时，确认已解除锁定并请求上电。滑块停留在「3D 预演」时，拖动只改变模型。
3. 主从控制时，核对主臂供电和配对，查看是否已开始跟随。若检查信号超时，请点击「返回电脑控制」，排查后再重新确认跟随。
4. 保持发起操作的工控台页面在线。如提示连接中断、急停或设备异常，请先核实机械臂已停止，再按页面提示处理。

### 采集数据时主臂报 TimeoutError

```
TimeoutError: No position reply from NexArm
```

**原因：** 主臂 ESP32 固件在 LeRobot 模式下仍会每秒通过 Serial 打印调试信息（`[WARN]`、`[POS]`），这些文本会污染协议帧，导致 PC 端解析超时。

**解决方案（已内置）：** 驱动程序 `nexarm.py` 的 `read_positions()` 已内置 3 次重试机制，单次超时后会自动重发 CMD 96。绝大多数情况下重试即可恢复。

**彻底修复（固件侧）：** 在主臂固件 `Nex_Arm.ino` 的 `loop()` 中，将 LeRobot 模式下的 `Serial.printf` 调试输出注释掉或改用 `Serial2`：

```cpp
// 在 lerobotMode == true 的分支中，删除或注释以下行：
// Serial.printf("[WARN] ID%d read fail...");
// Serial.printf("[POS] %d %d %d %d %d %d\n", ...);
```

修改后重新烧录固件，即可完全消除此问题。

### 训练 loss 不下降

- 确保有足够的示范 episode（建议 50+ 个）
- 检查数据集中的摄像头画面是否正常（非黑屏/模糊）
- 尝试提高学习率（如 `--policy.optimizer_lr=1e-4`）

### 推理时机械臂犹犹豫豫/动作幅度很小

这通常是模型"坍缩到均值"——输出的动作接近训练数据的平均值，没有学到完整的时序轨迹。排查和调整方法：

**1. 检查训练数据质量**

```bash
# 查看数据集统计，确认 observation.state 和 action 的值范围接近
python -c "
from safetensors.torch import load_file
stats = load_file('outputs/train/nexarm_act/checkpoints/last/pretrained_model/policy_preprocessor_step_3_normalizer_processor.safetensors')
print('state mean:', stats['observation.state.mean'].tolist())
print('action mean:', stats['action.mean'].tolist())
# 两者应该很接近（差距 < 100），否则说明采集时位置反馈有问题
"
```

**2. 增大 batch_size**

batch_size 越大，VAE 的 latent space 学得越稳定，模型越不容易坍缩。

```bash
--batch_size=32    # 默认值，显存不足可用 16
--batch_size=64    # 如果显存够（24GB+），效果更好
```

**3. 调整 kl_weight**

kl_weight 控制 VAE 正则化强度。太大会让模型输出过于保守（接近均值），太小会让动作不连贯。

```bash
--policy.kl_weight=10.0   # 默认值
--policy.kl_weight=5.0    # 如果动作太保守，尝试降低
--policy.kl_weight=1.0    # 进一步降低，让模型更大胆
```

**4. 提高学习率**

默认 1e-5 比较保守，可以适当提高：

```bash
--policy.optimizer_lr=5e-5     # 适度提高
--policy.optimizer_lr=1e-4     # 更激进，注意观察 loss 是否震荡
```

**5. 增加训练步数**

如果 loss 还在下降但还没收敛：

```bash
--steps=200000    # 从 100k 增加到 200k
```

**6. 增加训练数据**

50 个 episode 是下限。如果任务复杂（多步骤、多物体），建议：

```bash
--dataset.num_episodes=100    # 或更多
```

**7. 确保采集数据动作一致**

- 每个 episode 都应包含完整的任务动作（伸手→抓取→抬起→放置）
- 起始位置尽量一致
- 避免 episode 中有大量空闲/等待时间
- 动作速度保持均匀，不要忽快忽慢

### CPU 推理帧率低于预期

ACT 策略使用 action chunking（chunk_size=100），正常情况下 CPU 也能达到 20-30 Hz。如果帧率异常低：

- 确认 `inference.yaml` 中设置了 `device: cpu`
- 检查是否有其他程序占用 CPU（如后台编码、杀毒软件）
- 双摄像头采集本身需要 ~45ms，这是正常开销

### 串口通信校验和错误

主臂固件存在一个已知的校验和 bug（`tx_packet_complete` 使用了 `rx_packet.elements.length` 而非 `tx_packet.elements.length`）。驱动程序同时接受正确和错误的校验和以保持兼容性。
