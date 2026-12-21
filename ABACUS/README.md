# ABACUS on MetaX GPU

这是一个面向沐曦 GPU 的 ABACUS 适配使用文档。目标是在已安装沐曦 SDK 的
环境中，让用户可以直接从源码编译并运行 ABACUS 的 GPU 版本。  
ABACUS（Atomic-orbital Based Ab-initio Computation at UStc，中国科学技术大学基于原子轨道的从头计算）是一个基于密度泛函理论（DFT）的开源软件包。该软件包同时采用平面波和数值原子基组，并使用赝势来描述核离子与价电子之间的相互作用。ABACUS支持LDA、GGA、meta-GGA和杂化泛函。除单点计算外，该软件包还支持几何优化以及多种系综下的从头算分子动力学。该软件包还提供多种用于模拟材料的高级功能，包括DFT+U、范德华修正和隐式溶剂模型等。此外，ABACUS致力于提供一套通用基础设施，以促进新型机器学习辅助DFT方法（DeePKS、DP-GEN、DeepH、DeePTB等）在分子和材料模拟中的开发与应用。

- **上游项目**：<https://github.com/deepmodeling/abacus-develop>
- **上游文档**：<https://abacus.deepmodeling.com/>
- **许可证**：LGPL-3.0，见 [LICENSE](abacus-develop-3.9.0.27/LICENSE)

## 1. 前置条件

开始前请确认：

1. 已安装与芯片匹配的沐曦 SDK 和驱动。
2. 以下命令可以正常执行：

   ```bash
   mx-smi
   mpic++
   cmake_maca
   make_maca
   pre_makefile
   ```

3. `mx-smi` 能正常列出沐曦 GPU。
4. 你有权限安装系统依赖，或者使用独立构建目录。

如果 `cmake_maca`、`make_maca` 或 `pre_makefile` 不在 `PATH` 中，请先加载沐曦
SDK 环境。

如果你的 SDK 安装路径不同，请以沐曦官方文档为准。通常需要设置：

```bash
export MACA_PATH=/opt/maca
export CUCC_PATH="${MACA_PATH}/tools/cu-bridge"
export PATH="${CUCC_PATH}/tools:${PATH}"
export LD_LIBRARY_PATH="${MACA_PATH}/lib:${LIBRARY_PATH}"
```

建议把以上环境变量写入 `~/.bashrc` 或模块加载脚本，避免每次编译前重复设置。

## 2. 安装系统依赖

以 Ubuntu 22.04 为例，安装 BLAS、ScaLAPACK、FFTW、OpenMPI 和 RapidJSON：

```bash
sudo apt update
sudo apt install -y --no-install-recommends \
  libopenblas-openmp-dev \
  libscalapack-mpi-dev \
  libfftw3-dev \
  libopenmpi-dev \
  openmpi-bin \
  rapidjson-dev
```

## 3. 安装 CUDA SDK 兼容层

沐曦 SDK 的 `cu-bridge` 需要 CUDA 兼容层的头文件、库和工具链。本仓库以
CUDA 11.6 为例，用户可自行从 NVIDIA CUDA 官网下载对应版本。

CUDA 11.6 官方下载页：

- [CUDA Toolkit 11.6](https://developer.nvidia.com/cuda-11-6-0-download-archive)

  ```text
  https://developer.nvidia.com/cuda-11-6-0-download-archive
  ```

如果你的系统已经安装了其他版本的 CUDA，请以实际安装路径为准，并同步修改后续
命令中的 `/usr/local/cuda`。

配置 CUDA 环境变量：

```bash
export CUDA_PATH=/usr/local/cuda
export CUDA_HOME="${CUDA_PATH}"
export PATH="${CUDA_PATH}/bin:${PATH}"
export LD_LIBRARY_PATH="${CUDA_PATH}/lib:${CUDA_PATH}/lib64:${LD_LIBRARY_PATH}"
export LIBRARY_PATH="${CUDA_PATH}/lib64/stubs:${LIBRARY_PATH}"
```

完整环境变量示例：

```bash
export MACA_PATH=/opt/maca
export CUCC_PATH="${MACA_PATH}/tools/cu-bridge"
export CUDA_PATH=/usr/local/cuda
export CUDA_HOME="${CUDA_PATH}"
export PATH="${CUDA_PATH}/bin:${CUCC_PATH}/tools:${PATH}"
export LD_LIBRARY_PATH="${CUDA_PATH}/lib:${CUDA_PATH}/lib64:${LD_LIBRARY_PATH}"
export LIBRARY_PATH="${CUDA_PATH}/lib64/stubs:${LIBRARY_PATH}"
export LD_LIBRARY_PATH="${MACA_PATH}/lib:${LD_LIBRARY_PATH}"
```

## 4. 安装 libnpy

ABACUS 需要单个头文件 `npy.hpp`。

源码下载：

- [libnpy 1.0.1](https://github.com/llohse/libnpy/archive/refs/tags/v1.0.1.zip)

  ```text
  https://github.com/llohse/libnpy/archive/refs/tags/v1.0.1.zip
  ```

安装：

```bash
unzip libnpy-1.0.1.zip
sudo cp libnpy-1.0.1/include/npy.hpp /usr/local/include/
```

## 5. 编译并安装 ELPA

本仓库使用的 ELPA 版本为 2024.05.001。需要先做两处与沐曦 GPU 编译相关的
适配，再编译安装。

源码下载：

- [ELPA 2024.05.001](https://elpa.mpcdf.mpg.de/software/tarball-archive/Releases/2024.05.001/elpa-2024.05.001.tar.gz)

  ```text
  https://elpa.mpcdf.mpg.de/software/tarball-archive/Releases/2024.05.001/elpa-2024.05.001.tar.gz
  ```

```bash
tar xzf elpa-2024.05.001.tar.gz
cd elpa-2024.05.001

# 1. 关闭本路径不使用的内联 PTX 汇编
sed -i '26i\#undef USE_MMA' \
  src/elpa2/GPU/CUDA/ev_tridi_band_nvidia_gpu_real_sm80.cu

# 2. 让该内核函数同时支持 host/device 编译
sed -i '37s/__device__/__host__ __device__/g' \
  src/elpa2/GPU/CUDA/ev_tridi_band_nvidia_gpu_real_sm80.cu

pre_makefile ./configure \
  CXX=mpic++ \
  CFLAGS="-O3 -march=native" \
  FCFLAGS="-O3" \
  LDFLAGS="-L/usr/local/cuda/lib64 -lstdc++" \
  NVCCFLAGS="-arch sm_80" \
  --disable-avx512 \
  --enable-openmp \
  --enable-nvidia-gpu \
  --with-NVIDIA-GPU-compute-capability="sm_80" \
  --with-cuda-path=/usr/local/cuda/

make_maca -j"$(nproc)"
sudo make PREFIX=/usr/local install
sudo ln -sfn /usr/local/include/elpa_openmp-2024.05.001/elpa \
  /usr/local/include/elpa
```

说明：

- `sm_80` 是 ELPA 当前 GPU 分支使用的计算能力参数。
- `pre_makefile` 和 `make_maca` 由沐曦 SDK 提供。
- 如果你的系统已有其他 ELPA，建议先备份或使用独立前缀，避免覆盖。

## 6. 编译并安装 ABACUS

说明：`USE_CUDA=ON` 在本适配中使用沐曦 SDK 的 cu-bridge 编译路径，并不要求
机器有 NVIDIA GPU。

源码下载：

- [ABACUS 3.9.0.27](https://github.com/deepmodeling/abacus-develop/archive/refs/tags/v3.9.0.27.tar.gz)

  ```text
  https://github.com/deepmodeling/abacus-develop/archive/refs/tags/v3.9.0.27.tar.gz
  ```

回到仓库根目录后执行：

```bash
cd abacus-develop-3.9.0.27

cmake_maca -B build \
  -DUSE_CUDA=ON \
  -DENABLE_RAPIDJSON=ON \
  -DUSE_ELPA=ON

cmake_maca --build build -j"$(nproc)"
cmake --install build
```

安装完成后，`abacus` 会出现在系统 `PATH` 中，默认安装前缀为 `/usr/local`。

常用 CMake 选项：

| 选项 | 含义 |
|---|---|
| `USE_CUDA=ON` | 启用 GPU 后端 |
| `USE_ELPA=ON` | 启用 ELPA 求解器 |
| `ENABLE_RAPIDJSON=ON` | 启用 RapidJSON 支持 |

## 7. 验证 GPU 是否可用

先确认沐曦 GPU 可见：

```bash
mx-smi
```

然后运行一个最小 GPU 示例：

```bash
mkdir -p /tmp/abacus-gpu-test
cp -r examples/36_gpu/si16_pw/* /tmp/abacus-gpu-test/
cd /tmp/abacus-gpu-test

grep -q '^device' INPUT || printf '\ndevice gpu\n' >> INPUT

mpirun -np 1 abacus
```

成功时：

1. 命令退出码为 `0`。
2. 当前目录生成 ABACUS 输出文件和 `time.json`。
3. 计算过程中 `mx-smi` 能看到 GPU 利用率和显存占用。

## 8. 常见问题

### 找不到 `cmake_maca`、`make_maca` 或 `pre_makefile`

说明沐曦 SDK 环境没有加载，或 `CUCC_PATH` 未加入 `PATH`。请先执行：

```bash
echo "${MACA_PATH}"
command -v cmake_maca
command -v make_maca
command -v pre_makefile
```

### 编译时提示 CUDA 头文件或库不存在

请确认 `/usr/local/cuda` 存在，并设置：

```bash
export CUDA_PATH=/usr/local/cuda
export CUDA_HOME="${CUDA_PATH}"
export PATH="${CUDA_PATH}/bin:${PATH}"
export LD_LIBRARY_PATH=/usr/local/cuda/lib:/usr/local/cuda/lib64:${LD_LIBRARY_PATH}
export LIBRARY_PATH=/usr/local/cuda/lib64/stubs:${LIBRARY_PATH}
```

确认基础 GPU 路径正常后，再调整并行规模和线程数。

## 9. 相关链接

- ABACUS 上游仓库：<https://github.com/deepmodeling/abacus-develop>
- ABACUS 官方文档：<https://abacus.deepmodeling.com/>
- ELPA 上游项目：<https://elpa.mpcdf.mpg.de/>
- libnpy 上游项目：<https://github.com/llohse/libnpy>

## 10. 许可证

- **ABACUS 3.9.0.27**：LGPL-3.0
- **ELPA 2024.05.001**：LGPL-3.0
- **libnpy 1.0.1**：MIT

CUDA 11.6 采用 NVIDIA CUDA Toolkit 最终用户许可协议（EULA）。在下载、安装、
使用或分发 CUDA Toolkit 及其相关组件之前，请务必阅读并理解 NVIDIA CUDA
Toolkit 许可证的条款与条件，包括但不限于以下要求：下载、安装、使用和分发
CUDA Toolkit 及其组件须遵守 NVIDIA 的授权条款；不得违反协议中关于再分发、
反向工程和出口管制等方面的限制。更多信息详见
[CUDA EULA](https://docs.nvidia.com/cuda/eula/index.html)。

---
本文档仅提供相关软件的配置与使用说明，不包含亦不分发前述软件的源代码或目标代码，且不涉及对其源代码的任何修改。您按照本文档配置、部署或使用相关软件时，应遵守适用许可证规定的条款及条件。相关软件的源代码、许可证全文、版权与归属声明及其他项目文档，请以其官方网站或原始发布页面为准。

Copyright (c) 2026 MetaX Integrated Circuits (Shanghai) Co., Ltd. All rights reserved.
