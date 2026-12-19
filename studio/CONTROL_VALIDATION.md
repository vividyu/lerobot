# NexArm 控制方式切换 · 离线验收记录

> **当前界面已改为一键切换。** 下文 A06、A07 和 B01 记录的是改版前的确认流程。现版单击「主从控制」或「电脑控制」即发起切换，检查和上电请求仍按原顺序执行。当前浏览器脚本在「全部掉电」弹窗验证取消、Esc、关闭及心跳保持，在控制方式按钮验证直接发起请求和双击防重。使用说明见 [主从控制](../README_NEXARM.md#主从控制)。

2026-12-18，Windows 11，主仓库基线 `40812cc`，子模块 `feat/nexarm` 基线 `5e8fd7c37` 加工作区改动。已保留实施前的单实例改动。操作入口见 [电脑控制与主从控制](../README_NEXARM.md#第三步遥操作测试)。

**离线通过，实机待验收。** 运行真实 FastAPI 网关、网页、串口驱动和 C++ 从臂控制器。USB、主臂数据和舵机反馈由模拟器产生。测试使用临时目录、随机回环端口和独立浏览器配置。现场网关未重启，未连接真实串口或相机，没有向实机写入。没有烧录、修改固件、运动速度、容差或碰撞策略。实机是否已锁定、是否静止、舵机是否实际出力均需另行核实。

## 结果与证据

| 检查 | 最终结果 | 证据文件 |
| --- | --- | --- |
| 固件原生测试与联合模拟器重建 | 25 组通过。模拟器 SHA-256 起始为 `7af10b483e403b3d` | `native.log` |
| 工控台、驱动、示教、视觉与分拣 | 396 通过，0 失败，0 跳过。包含 76 项 C++ 联合模拟、34 项交接测试、12 项单实例测试。14 条警告均为 PyTorch 的 `script_method` 弃用提示 | `release.log`、`release.xml`、`joint-final.log` |
| 固件维护工具 | 20 项通过，全部使用合成设备和内存 Flash | `flash-test.log` |
| 前端 | Vue 类型检查和 Vite 生产构建通过。临时输出目录位于前端工程外，Vite 提示不会自动清空。使用全新目录。发布的首页和 5 个资源逐个通过 SHA-256 比对 | `build3.log`、`passed.sha256.json` |
| Chrome 159.0.8154.59 和 Edge 159.0.4402.55 | 两者均从未连接、未配对开始，均完成全部流程。页面异常和真实设备访问尝试均为 0 | 各浏览器目录内的 `browser.json`、`wire.json` 和截图 |
| 文件保护 | 11 个文件与开始前备份逐字节相同，含 4 个 YAML、拍照位、分拣配置及待命位和关节限制、灯箱轨迹、2 个标定文件和 2 个示例脚本 | `config-before-and-after.sha256.json` |

两款浏览器分别运行一次完整脚本，以下是**每次完整流程**的计数，含故障注入与恢复。解锁 E2 共 4 次、转电脑 68 共 7 次、无线准备 E3 共 6 次、跟随 E4 共 4 次、急停 E1 共 5 次。模拟舵机收到 6 次上电和 1 次掉电请求。电脑发送的 21 帧位置目标全部来自一次主动拖动 J3。控制方式切换没有写入位置。模拟舵机总计收到 33 帧位置目标，其中 12 帧来自固件跟随。E5 均为 73 次。**上电请求回执只说明控制板接受请求。**

## 逐项验收

下表均为本次通过的离线用例。浏览器证据用流程名或截图名标识。其余文件位于 `tests/robots`，具体测试名及结果可在 `release.xml` 中查询。

| 编号 | 前置条件与操作 | 实际结果 | 证据 |
| --- | --- | --- | --- |
| A01 | 未连接、端口占用、错误设备 | 面板无固件选择或“空闲”。拒绝不兼容设备，端口占用时提示处理方法，每次明确连接只尝试一次 | `test_nexarm_v1.py`、`test_nexarm_studio_backend.py` |
| A02 | 开机锁定、急停后恢复 | 连接只查询 E0、96。确认解锁后准备电脑控制，默认预演，98、97、E4 均为零 | `locked.png`、`unlock` |
| A03 | 电脑控制，取消再确认上电和掉电 | 取消零写入。确认后各一次，掉电前提醒托稳，未声称测得实际力矩 | `power`、`power down` |
| A04 | 预演改 J3 后切实机 | 先恢复实际位置，切换零目标。主动拖动才从 1060 调整至 1095 ticks | `preview`、`slider` |
| A05 | 保存、重开、换串口、取消改绑 | 只使用原配对地址，旧会话和错臂不能启动。损坏或写入失败不自动改绑 | `pairing.png`、`test_nexarm_handover.py` |
| A06 | 电脑切主从 | 一次确认，E3、有效信号、96、请求上电、E4、核验成功后跟随。E3、上电和 E4 各一次 | `radio restored, double click`、`following.png` |
| A07 | 跟随时选电脑控制 | 确认后一次 68，读取新会话位置，同步滑块并请求上电一次。无掉电、回中或旧目标，回到预演 | `controlled handoff` |
| A08 | 只停止跟随 | 请求电脑控制并主动读位，不再接收新无线目标，上电、掉电和目标写入均为零 | `stop only`、`test_v1_joint_follow_heartbeat_and_pc_handoff` |
| B01 | 已上电，弹窗取消、Esc、关闭、双击及乱序请求 | 三种取消均保留原电脑会话，期间各浏览器共 8 次页面心跳。双击只受理一次，拒绝重放 | `confirm-follow.png`、`test_nexarm_handover.py` |
| B02 | 无信号、错误来源、重复序号或迟到 | 等待上限 2 秒，未发上电或跟随，不自动续用旧确认。返回电脑后按需重新操作。2 个样本无效，3 个有效，119 ms 有效、120 ms 过期 | `no-signal.png`、原生测试、`test_v1_handoff_radio_boundary` |
| B03 | 六轴数据无效或过期 | 标记旧读数，保留最后有效位置，阻止使用旧数据上电或控制实机 | `test_servo_controls_single_request_and_read_only_feedback`、`test_v1_stale_pose_cannot_authorize_power` |
| B04 | 两次起姿核对分别只改变 J3 | 80 ticks 允许跟随，81 ticks 锁定，无自动对齐或掉电，原始偏差原因保留 | `test_v1_handoff_alignment_boundary`、`test_original_pose_error_survives_stop_confirmation_and_locked_read` |
| B05 | 无线准备、上电前后、等待跟随、切回电脑读位时中断 | 急停或取消使未完成操作失效。迟到结果不能继续上电、跟随或发送目标 | `interrupted.png`、交接测试、`test_v1_interrupt_handoff` |
| B06 | 丢失急停回执，或板端已跟随但浏览器未得到 HTTP 成功回复 | 未确认时隐藏解锁，明确重发急停后核实。延迟跟随回复时 E4 不重发，两浏览器分别在 3814 和 3876 ms 锁定模拟板，期间均有 13 次页面心跳 | `stop-unconfirmed.png`、`late-follow-locked.png` |
| B07 | 转电脑后注入旧位置、忙碌、超时或无效读数 | 旧帧被丢弃，主动读取只尝试一次，读位失败不自动上电。新读位有效后恢复 | `test_v1_handoff_ignores_old_position_when_new_read_fails` |
| B08 | 真实浏览器后台、同页重连、旁观页、失联 | 隐藏页短断期间最大页面心跳间隔分别 280 和 279 ms。其他页不能接管。停止投递有效遥测后按原 1.2 秒失联保护锁定 | `observer`、`latched.png`、页面归属测试 |
| B09 | 点动、录制、回放、规划、执行、外部任务占用 | 在发送切换指令前拒绝，原计划与已保存姿态保留，不排队补发，急停可用 | `test_nexarm_handover.py` |
| B10 | 重复启动、旧网关退出缓慢和旧窗口 | 旧网关未退出不启动替代进程，旧窗口不能向新网关发控制请求 | `test_nexarm_single_instance.py` |

回归还覆盖夹爪、拍照位、普通和高位待命、碰撞拦截、判类、录制及回放。换口测试初版漏掉了断开后必须确认的“允许重新连接”，被网关按设计拒绝。补齐该操作并增加拒绝断言后全量复测通过。Edge 测试进程曾在退出时报告连接清理超时，调整隔离测试的事件循环和退出顺序后复测正常。

## 复测与回退

本次环境使用 Python 3.12.16（nexarm）、Node 22.22.3、npm 10.9.8、Playwright 1.62.1、esptool 4.8.1。依赖使用本机环境。浏览器脚本需要本机 Chrome、Edge 和 Node 可解析的 Playwright。下列命令从主仓库根目录运行，使用已激活的项目环境。先在隔离副本中阻断真实串口、相机和现场网关访问。浏览器脚本自带隔离。不要启动现场网关。

```powershell
Push-Location firmware/nexarm-follower
python -B build.py --test-only
python -B build_sim.py
python -B -m unittest discover -v -s tests -p "test_flash*.py"
$env:NEXARM_SIMULATOR = (Resolve-Path .build/simulator.exe).Path
Pop-Location
Push-Location robot/finsh
$env:PYTHONPATH = "$PWD/src;$PWD"
python -B -m pytest -v -rs tests/robots/test_nexarm_v1.py
$tests = Get-ChildItem tests/robots,tests/motors -Filter "test_nexarm*.py" -File
python -B -m pytest -q -ra $tests.FullName
$out = Join-Path $env:TEMP ([guid]::NewGuid().ToString())
npm.cmd --prefix studio/frontend run build -- --outDir "$out/dist"
python -B tests/robots/nexarm_browser.py --browser chrome --dist "$out/dist" --out "$out/chrome"
python -B tests/robots/nexarm_browser.py --browser edge --dist "$out/dist" --out "$out/edge"
Pop-Location
```

本次本地证据位于主仓库 `firmware/nexarm-follower/.build/control-ui-approval-1710/`，浏览器结果见 `final-chrome/chrome-tcf7l5be` 和 `final-edge/edge-2ql4g945`。该目录属于本地构建缓存。回退时在停止使用设备后，成套恢复同目录 `prechange.zip` 内的前后端程序与原生产包，保留单实例实现和现场数据，勿用旧配置覆盖当前标定、轨迹或配对文件。

**待实机验收** H01 核对实际设备、主臂无线地址和锁定回执，H02 电脑控制及上电，H03 双向切换，H04 急停恢复。四项均未执行。实机测试另行确认。首次配对需使用实际主臂无线地址，无法从 USB 端口推算。
