# LandslideAligner

滑坡 DIC（数字图像相关）多期图像机位统一与对齐工具，提供 **原生 Win32 C/C++ 独立可执行版** 与 **Python PySide6 桌面端** 两种运行形态。

## 核心对齐模式

1. **3D 静态平差（Static-BA）+ 6 参数平滑二次参考面（推荐）**
   - 联合消除相机旋转、三维平移视差与径向畸变（`k1`、`k2`），同时 100% 保留滑坡体真实变形与蠕滑位移。
2. **2D 静态背景单应性（Homography）**
   - 适用于相机基线平移极小、可近似为纯旋转场景下的快速对齐。

## 主要功能

- **多边形 / 矩形掩膜绘制**：支持主体滑坡区（Subject）、传感器遮挡区（Sensor mask）、背景干扰区（Scene mask）及 ROI 裁剪框交互式标注，支持撤销与自动 ROI。
- **参考帧管理**：支持批量导入文件或文件夹、自由调整帧顺序与指定参考帧。
- **项目保存与恢复**：保存图像序列、参考帧、区域掩膜、ROI 与配准导出参数，并支持相对路径项目迁移。
- **原生 Win32 项目与诊断**：原生版本使用 `.laproj` 文件恢复帧顺序、参考帧、掩膜、ROI 和导出设置，并提供 2D 内点统计及 3D 观测数、重投影误差与 RMSE 逐帧诊断。
- **逐帧配准质量诊断**：查看静态匹配数量、内点比例、重投影误差、RMSE 与粗位移，并提示需复核的帧。
- **可视化质检**：内置原图（Raw）、对齐后（Aligned）、红青立体叠加（Anaglyph）三视图切换及闪烁（Blink）对比模式，支持缩放与适应窗口。
- **中文 / Unicode 路径安全**：原生支持 Windows 中文目录与文件名读写。
- **批量导出**：支持 `PNG` / `TIF` / `JPG` 格式导出完整对齐帧、ROI 裁剪帧、红青叠加对比图（PNG + 矢量 PDF）以及对齐元数据 JSON。
- **位移测量报告**：默认以 `px` 输出主体相对于参考帧的二维位移；支持物体长度标定后选择 `mm`、`cm`、`m`，导出 HTML 报告及 CSV / JSON 数据。

## 位移报告与标定

1. 导入图像、指定参考帧，准确框选需要测量的主体区并排除水印与干扰区。Python 端默认勾选“导出位移测量报告”；原生端在“位移报告与标定...”中设置，默认启用。可以关闭其他图像导出项，仅导出报告。
2. 首次使用默认 `px` 执行对齐。报告会写入输出目录的 `displacement_report.html`、`displacement_report.csv` 和 `displacement_report.json`，完成后可点击“位移测量报告”打开。HTML 可在浏览器中查看或打印。
3. 需要物理单位时，在对齐参考图中选择已知实际长度的物体。Python 端点击“物体像素长度”右侧按钮，在图中点击物体两端；原生端在标定窗口点击“拾取标定物体端点...”，在参考图中拖拽物体两端。也可直接输入物体在**原分辨率对齐参考图**中的像素长度。
4. 输入物体实际长度并选择 `mm` / `cm` / `m`，重新执行导出。换算比例为“实际长度 / 像素长度”，报告同时保留原始 px 数据。标定信息随项目保存；更换图像序列或参考帧会重置为 px。

报告中的 `dx` 向右为正、`dy` 向下为正，均为相对于指定参考帧的累计位移，不是相邻帧增量。测量使用原始分辨率的对齐图像，在主体区提取 SIFT 特征，经双向比例匹配和离群点过滤后，以分量中位数给出代表位移；合位移为中位数向量长度，P95 表示有效点位移长度的第 95 百分位。少于 6 个有效匹配点时留空并标记无法测量，6–9 点时提示复核。

这项测量是**稀疏特征的二维图像平面位移估计**，不是稠密 DIC、应变分析或三维位移。单一物理比例仅适用于与标定物体同平面、相近深度的区域；透视、深度变化和配准误差都会影响换算精度。不要使用原始畸变图、缩放截图或不相关物体的长度进行标定。

## 使用方式

### 方式一：独立 Windows 可执行文件（推荐）

前往 GitHub [Releases (`v1.0.0`)](https://github.com/GuoHao09/LandslideAligner/releases/tag/v1.0.0) 下载 `LandslideAligner.exe` 直接双击运行。

- 静态链接 OpenCV 与 MinGW 运行时，**零外部 DLL 依赖**，无需安装 Python 环境。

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
│   ├── displacement_report.*   # 原生位移测量与 HTML / CSV / JSON 报告
│   ├── ba_solver.h / .c        # 3D 光束法平差（BA）与二次参考面求解器
│   ├── CMakeLists.txt          # CMake 构建配置
│   ├── build.py                # 一键构建脚本（含无外部 DLL 依赖检查）
│   ├── app.manifest            # DPI 感知与 Common Controls 清单
│   └── app.rc                  # Windows 资源脚本
├── alignment_engine.py         # Python 对齐引擎（线程安全，供 GUI 调用）
├── displacement_report.py      # Python 位移测量、单位换算与报告
├── align_ui.py                 # PySide6 桌面端 GUI
├── calibrate_and_sfm.py        # 早期实验标定与 SfM 原型脚本
├── warp_and_verify.py          # 早期重投影对齐与验证脚本
├── requirements.txt            # Python 依赖列表
├── 启动图像对齐工具.bat         # Windows 快捷启动脚本
└── .gitignore                  # 忽略虚拟环境、实验影像、构建产物与第三方库
```

运行回归测试：

```bash
python -m unittest discover -s tests -v
```

## 从源码构建 `LandslideAligner.exe`

前置依赖：
- MSYS2 UCRT64 工具链（`C:\msys64\ucrt64\bin`，包含 `gcc`、`g++`、`cmake`、`ninja`、`windres`、`objdump`）
- OpenCV 静态库（放置于 `c_app/third_party/opencv_static`，需包含 `OpenCVConfig.cmake`）

构建命令：

```bash
python c_app/build.py
```

构建脚本会自动将静态库暂存至纯 ASCII 临时目录以规避 MinGW 链接器对中文路径的兼容性问题，并在输出 `LandslideAligner.exe` 前校验无外部非系统 DLL 依赖。

> 注：实验原始图像、输出目录、`c_app/third_party/` 与编译生成的二进制文件均已在 `.gitignore` 中忽略，不会被提交至代码仓库。
