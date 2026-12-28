# 构建与复现

以下命令在仓库根目录的 PowerShell 中运行。仅核对 [实验统计](../README.md) 时执行 `python verify_results.py` 即可，无需编译。

## 1. 准备工具

开发环境为 Windows x64、CPython 3.12 x64（含开发头文件和 libs/python312.lib）、Git、CMake、Ninja、[w64devkit 2.12.1](https://github.com/skeeto/w64devkit/releases/tag/v2.12.1)。下列 BLASFEO 构建配置要求 CPU 支持 AVX2/FMA。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
$env:MINGW_BIN = 'C:\tools\w64devkit\bin'
$env:ACADOS_SOURCE_DIR = 'C:\tools\acados'
$env:PATH = "$env:MINGW_BIN;$env:PATH"
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
```

按本机目录调整上面的两个路径。新开终端需要再次激活环境、设置变量。仅运行演示时无需安装 PyTorch。

## 2. 构建一次 acados

已有对应版本的安装目录可以跳过。确保 CMake 和 Ninja 可通过 PATH 调用。

```powershell
git clone --branch v0.6.2 --recurse-submodules https://github.com/acados/acados.git $env:ACADOS_SOURCE_DIR
$ac = $env:ACADOS_SOURCE_DIR
cmake -S $ac -B "$ac\build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DBLASFEO_TARGET=X64_INTEL_HASWELL -DHPIPM_TARGET=GENERIC -DACADOS_WITH_OPENMP=OFF "-DCMAKE_INSTALL_PREFIX=$ac" "-DCMAKE_C_COMPILER=$env:MINGW_BIN\gcc.exe"
cmake --build "$ac\build" --target install
```

将 [tera_renderer v0.2.1](https://github.com/acados/tera_renderer/releases/tag/v0.2.1) 中 Windows amd64 的程序命名为 `t_renderer.exe`，放入 acados 的 bin 目录。生成脚本直接导入该源码树的 interfaces/acados_template。

## 3. 编译项目并验证

```powershell
.\build.ps1
python -B -m unittest discover -s src -p "test_*.py"
python -B src/run_gate.py --headless --fly --ppo --mode random --seed 8030
```

build.ps1 依次执行 `python src/generate.py` 与 `python src/build_native.py`，可分开运行。第一步用 CasADi 生成模型和代价函数，编译 C 接口为 src/quad.dll。第二步通过 pybind11 编译 C++17 滤波扩展。默认使用 CasADi wheel 自带的 Eigen 头文件。若缺少它们，将 EIGEN3_INCLUDE_DIR 设成包含 Eigen/Core 的目录。

回归基准（Windows x64，已安装 acados，含 PyTorch）共 31 项测试。种子 8030 的第二门目标时刻为 3.860 s，实际约 3.8624 s，最小余量约 23.62 cm。种子 20081 在三次质心过门且无接触的情况下，第二门包络余量仍为负。尚未在全新机器上独立验证依赖安装。

### 滤波对照和单次闭环记录

```powershell
python src/sensor_experiment.py
python src/flight_trace.py
```

滤波实验用独立的 20 个正弦场景调参，随后对 8 组工况分别重放种子 100–149 的相同观测。输出位于 `src/sensor_results/summary.csv`。对应[随附汇总](data/filter.csv)中 `scenario=random`、`segment=main` 的四行构成首页表格。

第二条命令重新运行种子 8030，输出位于 `src/.cache/trace/`，可用 `--out` 指定目录。控制台打印名义穿门时刻、加加速度代价、跟踪误差、求解耗时分位数和推力范围。计时受本机负载影响。

[逐周期记录](data/flight_8030.csv)中 `ms` 为仿真时间，`gate_y` 为评测用门心真值，`kf_y` 和 `kf_v` 是估计位置、速度，首帧到达前留空。`gate_target` 是第二门的横向目标，`ref_x/y/z` 表示当前参考位置，`error_m` 是质心与该参考的欧氏距离。`u1` 至 `u4` 记录当次求解返回的推力指令，单位 N，`solver_ms` 为求解器内部计时。

## 4. 重跑配对实验

```powershell
python src/compare_ppo.py --workers 1
python src/compare_ppo.py --random-check --workers 1
```

两个命令调用 MuJoCo 和 NMPC，分别运行 240 和 400 次飞行，输出写入 src/ppo_results/rerun/。使用已提交的 actor.npz，不覆盖随附的原始结果。verify_results.py 读取随附 CSV，检查每组有且只有两种方法，并对照权重文件摘要。它不会启动仿真。

- 主实验包括随机种子 8000–8059，正弦运动使用 0.30、0.60、0.77 Hz，每档 20 个相位。追加实验使用随机种子 20000–20199。
- g2_margin_cm 在飞机包络与第二门厚度区间重叠时计算。水平和竖直方向分别以门半宽、半高减去质心偏差的绝对值，取较小者再减 0.37 m 包络半径，记录经过期间的最小值。因此即使没有几何接触也可能未通过。
- `python src/render_demo.py` 需要 OpenGL，重新渲染 docs/flight.gif。命令 `python src/plot_clearance.py` 分别用两套规划器复跑种子 8030 和 20081，更新 docs/clearance.png。

## 5. 可选，重新训练

```powershell
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python src/rl_env.py --count 12000
python src/train_ppo.py --seed 817 --updates 300
```

缓存的 12000 个外部运动和观测场景中，前 10500 个用于训练，末尾 1500 个用于验证选模。每轮采样 512 个场景索引，动作由当轮策略抽样。使用 GAE（γ=1、λ=0.95），裁剪幅度 0.2，每批 4 轮，Adam 初始学习率 0.0015。随附策略来自第 230 次更新。重训写入 src/ppo_results/rerun/，演示仍使用原权重。评测脚本读取 src/ppo_results/actor.npz，重训产物不会自动替换该文件。
