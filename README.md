# LandslideAligner

滑坡 DIC（数字图像相关）多期图像机位统一与对齐工具，提供 **原生 Win32 C/C++ 独立可执行版** 与 **Python PySide6 桌面端** 两种运行形态。

## 核心对齐模式

1. **纯图像多期自标定 + 参考面视差补偿（默认，无需 JSON）**
   - 三维模式下将“参考几何”留空，仅输入不同期次图片与主体/屏蔽区域即可运行。
   - 第一阶段只使用主体外静态区域：固定尺度的二维刚体 Soft-L1 粗对齐、空间均衡 RootSIFT、宽基线种子像对初始化，以及带内参先验的 Soft-L1 Schur 补束调整（BA）。主体纹理不参与相机位姿估计。
   - 自动区分纯旋转 `pure_rotation`、近共面背景 `planar_static_homography` 与完整三维静态 BA；退化时会记录模型选择或回退原因。
   - 第二阶段 KG-IDR 利用有相机跳变的三帧轨迹估计反深度参考面，在满足覆盖度、正深度及残差改善检查时升级为二次曲面。它使用主体纹理，并假设短时间内主体运动近似恒速，不预设水平或垂直位移为零。
   - 两帧或有效三帧轨迹不足时使用纯静态边界平面 `static_boundary_plane`，不代表已经恢复主体真实深度。
2. **独立参考几何 + 静态三维控制点（可选）**
   - 导入独立标定 JSON，固定内参与参考坡面，仅使用主体外的静态控制点估计各期相机位姿。
   - 此模式不使用跨期滑坡纹理反推深度，也不将某个真实位移方向当作零位移约束。
   - 指定的几何文件无效、控制点不足或质量检查失败时停止，不静默切换到图像自标定或二维模式。
   - 固定参考面的补偿不是三维位移测量；明显离面变形仍需同步双目/多目 DIC。
3. **2D 静态背景单应性（Homography）**
   - 适用于平面或相机平移视差可忽略的场景。必须手动选择，不保证非平面坡面的定量精度。

### 纯图像模式的适用边界

- 应正确圈出整个可能变形的主体，并屏蔽时间戳、水印、传感器固定遮挡及背景干扰物。无需外部几何 JSON 不等于无需区域设置。
- 三维自标定需要有纹理、分布充分的静态背景和足够视差。纯旋转、近共面背景、基线过短及焦距/畸变耦合会降低可观测性；输出尺度不等同于实测长度。
- KG-IDR 的局部恒速假设在突然加速、崩塌、遮挡和纹理消失时可能失效。文件名可解析出时间戳时按实际间隔处理，否则使用等间隔索引；输入顺序应为时间顺序。
- `ba_median_px` 是静态特征的拟合误差。图像模式的 `surface_error_px` 是运动学拟合残差，不是独立检核的坡面误差，也不保证主体位移精度。低 BA 残差不能排除参考面或位姿偏差，应使用未参与拟合的独立检查点验收。
- 元数据中的 `surface_model`（Python 为 `surface_metrics.model`）、`subject_used_for_pose`、`subject_used_for_estimation` 及回退原因用于区分实际采用的算法。不同参考帧仍需检查结果一致性。

## 独立参考几何

Python 与原生界面均提供可选的“参考几何”文件选择，原生 CLI 使用 `--geometry path.json`。
留空时三维模式使用图像自标定；旧项目仍可打开，已有独立几何设置会保留。

格式见 `reference_geometry.example.json`，示例数值仅用于解释格式，不能用于真实实验：

- `reference_image`、`width`、`height` 必须与选定参考帧匹配，更换参考帧后必须重新表达几何。
- `f`、`cx`、`cy`、`k1`、`k2` 为独立标定值，运行期间固定。当前支持 `fx=fy=f`、无切向畸变的针孔径向模型；不支持的镜头不能直接套用本格式。
- `static_points` 至少 12 个，坐标在参考相机坐标系下，Z 向前为正；必须静止、有可跟踪纹理、不共线且分布充分。控制点及其 31×31 像素补丁不能接触主体或屏蔽区。
- `inverse_depth` 为固定参考面的六个系数：`1/Z = c0+c1*x+c2*y+c3*x*x+c4*x*y+c5*y*y`，其中 `x=(u-cx)/f`、`y=(v-cy)/f` 是去畸变参考画布坐标。参考面必须在测量 ROI 有正深度。
- 若独立测得平面 `nx*X+ny*Y+nz*Z=d`，对应系数为 `[nz/d,nx/d,ny/d,0,0,0]`，不是对深度 Z 作线性拟合。
- 控制点 XYZ、参考面深度及求得的平移必须使用同一长度单位和尺度。几何应来自变形前静态多视图、同步立体摄影或实测；不得由待测跨期位移反求。
- `provenance` 记录测量来源。程序能核对格式、尺寸、参考帧、控制点位置及重投影质量，不能证明输入几何真实准确。请用未参与拟合的独立检查点验证精度。

控制点采用全分辨率 NCC 补丁匹配、二维相关峰亚像素细化、前后向检查及 PnP RANSAC。
默认检查包括：NCC ≥ 0.8、峰值歧义差 ≥ 0.05、往返误差 ≤ 0.5 px、至少 12 个跟踪点、
至少 10 个且占比 ≥ 70% 的 PnP 内点、细化后 P95 重投影误差 ≤ 1.5 px。
这些门槛不是精度保证。匹配只在粗位移预测附近 ±64 px 搜索；大旋转、大外观变化可能触发停止，需要改善采集或控制点布置。
元数据记录参考几何、来源和各帧位姿，未独立测得的坡面误差记为 `null`，不再伪报 0。

运行回归测试：

```bash
python -m unittest discover -s tests -v
```

真实实验数据不随仓库分发。`tests/verify_real_datasets.py` 可手动验收 `3_1.jpg` 至 `3_6.jpg` 和 `test2/`（10 张图），支持 `python` / `native` 后端及 `seq1` / `test2` 数据组：

```powershell
python tests/verify_real_datasets.py python seq1 --data-root "D:\experiment" --output-root "D:\verification-run"
```

输出目录必须与数据目录分离，且不能含同名旧结果。脚本对这组实验的水平标记点、曲面模型、零越界 ROI 和参考帧焦距稳定性做检查；这些判据不适用于任意场景，也不构成独立计量精度证明。原生独立几何测试需编译 CMake 目标 `LandslideReferenceTest`（`LANDSLIDE_BUILD_TESTS=ON`），并设置 `LANDSLIDE_NATIVE_TEST_EXE` 后运行测试。

## 主要功能

- **多边形 / 矩形掩膜绘制**：支持主体滑坡区（Subject）、传感器遮挡区（Sensor mask）、背景干扰区（Scene mask）及 ROI 裁剪框交互式标注，支持撤销与自动 ROI。
- **参考帧管理**：支持批量导入文件或文件夹、自由调整帧顺序与指定参考帧。
- **项目保存与恢复**：保存图像序列、参考帧、区域掩膜、ROI 与配准导出参数，并支持相对路径项目迁移。
- **原生 Win32 项目与诊断**：原生版本使用 `.laproj` 文件恢复帧顺序、参考帧、掩膜、ROI 和导出设置，并提供 2D 内点统计及 3D 观测数、重投影误差与 RMSE 逐帧诊断。
- **逐帧配准质量诊断**：查看静态匹配数量、内点比例、重投影误差、RMSE 与粗位移，并提示需复核的帧。
- **可视化质检**：内置原图（Raw）、对齐后（Aligned）、红青立体叠加（Anaglyph）三视图切换及闪烁（Blink）对比模式，支持缩放与适应窗口。
- **中文 / Unicode 路径安全**：原生支持 Windows 中文目录与文件名读写。
- **批量导出**：支持 `PNG` / `TIF` / `JPG` 格式导出完整对齐帧、零越界公共有效 ROI、红青叠加对比图（PNG + PDF）以及对齐元数据 JSON。叠影 PDF 中的照片仍是位图，不是可无损放大的矢量影像；Python 图表文字设置 TrueType 字体嵌入。

## 使用方式

### 方式一：独立 Windows 可执行文件（推荐）

本次优化后的程序为项目目录内重新构建的 `LandslideAligner.exe`。旧版 `v1.0.0` 发布包不包含本次算法修正。

- 静态链接 OpenCV 与 MinGW 运行时，**零外部 DLL 依赖**，无需安装 Python 环境。

命令行示例（`--ref` 从 0 开始，图片按自然顺序排序）：

```powershell
.\LandslideAligner.exe --cli --input "D:\images" --out "D:\aligned" --mode 3d --ref 0
```

- 不传 `--geometry` 即为纯图像模式；传 `--geometry "D:\reference.json"` 使用独立几何。
- `--mode 2d` 手动选择静态背景单应性。
- `--clear-scene-masks` 仅清除默认场景屏蔽，保留传感器水印屏蔽；`--clear-masks` 会清除两者，只有确认不存在水印/固定遮挡时才使用。
- `--poly-file path` 可导入区域标注，与独立标定几何 JSON 用途不同；也可在 GUI 中标注。默认区域来自实验场景，不能直接泛用于任意图片。

### 方式二：Python PySide6 桌面端

```bash
pip install -r requirements.txt
python align_ui.py
```

在 Windows 上也可直接双击 `启动图像对齐工具.bat` 启动（优先使用 `.venv` 虚拟环境）。

## 项目结构

```text
LandslideAligner/
├── c_app/                      # 原生 Win32 C/C++ 独立程序源码
│   ├── main_win32.c            # Win32 GUI 主界面与交互逻辑
│   ├── align_core.h / .cpp     # 对齐核心流程与 OpenCV 静态链接封装
│   ├── independent_reference.h # 独立几何校验、静态点跟踪与位姿求解
│   ├── ba_solver.h / .c        # Schur 补 BA、KG-IDR 参考面求解与 PDF 导出辅助
│   ├── CMakeLists.txt          # CMake 构建配置
│   ├── build.py                # 一键构建脚本（含无外部 DLL 依赖检查）
│   ├── app.manifest            # DPI 感知与 Common Controls 清单
│   └── app.rc                  # Windows 资源脚本
├── alignment_engine.py         # Python 对齐引擎（线程安全，供 GUI 调用）
├── independent_reference.py    # 独立参考几何与静态控制点算法
├── self_calibration.py         # 纯图像静态自标定、退化判别与 KG-IDR
├── align_ui.py                 # PySide6 桌面端 GUI
├── tests/                      # 纯图像/独立几何/项目保存测试及原生测试入口
├── calibrate_and_sfm.py        # 早期实验标定与 SfM 原型脚本
├── warp_and_verify.py          # 早期重投影对齐与验证脚本
├── requirements.txt            # Python 依赖列表
├── 启动图像对齐工具.bat         # Windows 快捷启动脚本
└── .gitignore                  # 忽略虚拟环境、实验影像、构建产物与第三方库
```

## 从源码构建 `LandslideAligner.exe`

前置依赖：
- MSYS2 UCRT64 工具链（`C:\msys64\ucrt64\bin`，包含 `gcc`、`g++`、`cmake`、`ninja`、`windres`、`objdump`）
- OpenCV 静态库（放置于 `c_app/third_party/opencv_static`，需包含 `OpenCVConfig.cmake`）

构建命令：

```bash
python c_app/build.py
```

构建脚本会自动将源码与静态库暂存至纯 ASCII 临时目录以规避 MinGW 对中文路径的兼容性问题，并在输出 `LandslideAligner.exe` 前校验无外部非系统 DLL 依赖。

`calibrate_and_sfm.py` 与 `warp_and_verify.py` 为历史实验原型，不是当前 GUI/CLI 的正式自标定引擎；其输出也不能替代独立测量几何。

> 注：实验原始图像、输出目录、`c_app/third_party/` 与编译生成的二进制文件均已在 `.gitignore` 中忽略，不会被提交至代码仓库。
