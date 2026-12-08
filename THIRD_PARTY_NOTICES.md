# Third-Party Notices

本文件记录当前源码、随附二进制与依赖的可核实信息。各文件已有的版权及许可证声明保持有效；未核实的来源和版本明确列出，不能视为已经完成来源审核。

## 海光原创贡献

Copyright (c) 2026 Hygon Information Technology Co., Ltd.

海光独立开发的新增代码与原创修改采用 MIT License，许可证全文见 [LICENSE](LICENSE)。本次补充文件头的公司原创源码使用 `SPDX-License-Identifier: MIT` 标识；已有独立许可证与上游、第三方版权声明继续适用，不统一改写为 MIT。

`lightop`、`aiter-das` 为海光维护的仓库；引用公司其他仓库时，仍以具体文件和所用版本的许可证声明为准。[aiter-das](https://github.com/HYGON-AI/aiter-das) 的海光原创贡献同样采用 MIT，既有上游及第三方代码保留各自授权。

## 上游 DeepGEMM

- 仓库：<https://github.com/deepseek-ai/DeepGEMM.git>
- 分支：`main`
- 初始公开版登记的基线：`559d79fb6994a58b8a15b4b93bf13ccc16edf247`
- 许可证：MIT，完整文本见 [LICENSE](LICENSE)。
- Copyright (c) 2025 DeepSeek
- Modified by Hygon Information Technology Co., Ltd.

新功能另有以下来源线索，尚不能据此认定所有文件均来自同一个上游 Commit：

| 本地路径 | 源码中记录的参考来源 | 固定版本状态 |
| --- | --- | --- |
| `deepgemm/mega_mhc.py` | DeepGEMM `csrc/apis/mega_mhc.hpp`，接口参考 Commit `5081f8513af57e61696de4f4f04b0e707ffb503e` | 源文件已注明；该引用仅用于接口参考 |
| `op_test/mega_mhc_reference.py` | DeepGEMM `tests/test_mega_mhc.py`、`deep_gemm/utils/math.py`、`deep_gemm/testing/numeric.py` | 文件声明 MIT、Copyright (c) 2024 DeepSeek；精确来源 Commit 待确认 |
| `op_test/test_mqa_logits.py` | DeepGEMM `tests/test_attention.py`，文件注明参考 2026-11-30 的测试 | 当前来源链接使用 `main`，精确 Commit 待确认；保留本地 Apache-2.0 声明 |

## 随附第三方源码与许可证

| 本地路径 | 文件内版权 / 许可证声明 | 来源与版本状态 |
| --- | --- | --- |
| `csrc/include/opus/opus.hpp` | MIT；Copyright (C) 2025-2026 carlus.huang@amd.com | OPUS；精确上游仓库、版本和本地修改情况待确认 |
| `csrc/include/hip_common.h` | MIT；Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved. | 原始仓库和版本待确认，保留原声明 |
| `csrc/common/deepgemm_ops.cpp` | MIT；HYGON 与 Advanced Micro Devices 的原声明 | 原始第三方来源和本地修改范围待确认，保留原声明 |
| `csrc/include/moe_marlin/` 中标注 Apache-2.0 的文件、相应 GEMM 实现 | Apache-2.0 | 原始来源、固定版本及应随附的上游 NOTICE 待核对，保留各文件声明 |
| 非分页 MQA 源码、Python 封装及测试中标注 Apache-2.0 的文件 | Apache-2.0；HYGON 版权声明 | 保留原声明；许可证全文见 [Apache-2.0](LICENSES/Apache-2.0.txt) |

OPUS 当前文件 SHA-256：`99a29fa54a64610fa9d22cab9e842aa429934f8075c658b3fefc8811e0f8d9d9`。内容摘要用于辨认当前副本，不能代替上游 Commit。

## 随附 hipBLASLt 包与运行时文件

| 路径 | 版本标识 | 许可证与来源状态 |
| --- | --- | --- |
| `3rdparty/hipblaslt-install-dtk2504.tar.gz` | DTK 25.04 包 | 包内 `hipblaslt-install/share/doc/hipblaslt/LICENSE.md` 为 MIT，Copyright (C) 2024 Advanced Micro Devices, Inc.；精确构建来源待确认 |
| `3rdparty/hipblaslt-install-dtk2604.tar.gz` | DTK 26.04 包 | 包内具有同路径 MIT LICENSE；精确构建来源待确认 |
| `deepgemm/hsa/**/*.co` | 文件名标识目标架构和算子 | 按既有公开版保留，构建来源和再分发授权的正式登记待确认 |

包文件保持原样，包含的许可证不移除。SHA-256：

- DTK 25.04：`6a4cb978b21b1fddfc0f1fca085ce5b87f02805c2bbce7b57c6b12625a7cad8a`
- DTK 26.04：`8ee233fa82b2c885bec29e00a48be6de94beda0be28cd11acc67acf8513a05b8`

## 外部运行、构建与测试依赖

| 组件 | 使用位置 | 当前版本 / 审核状态 |
| --- | --- | --- |
| PyTorch / `torch` | `setup.py`、Python 接口与测试 | 最新 `setup.py` 声明 `torch`；保留该配置。发布环境的批准版本与对应许可证清单待登记 |
| DTK / HIP、rocBLAS、hipBLAS、hipBLASLt | `setup.py`、HCU 内核和构建工具 | 按实际构建环境登记版本；包内 hipBLASLt 见上表 |
| Triton | 部分 Python 路径、参考实现和测试 | 固定版本与对应发行物许可证待登记 |
| DeepEP / `deep_ep`、`lightop` | MegaMoE 多卡测试和参考路径 | 保留实际使用的依赖；所用发行物来源、固定版本和许可证待确认 |
| 外部 `mega-moe` 参考实现 | `op_test/reference_w4a8_megamoe.py` | 脚本需要单独提供参考实现；其仓库、固定版本和许可证待确认 |
| NumPy、pandas、openpyxl、SciPy、pytest、pybind11、packaging、setuptools、wheel、CMake、Ninja、auditwheel、patchelf | 构建辅助脚本及测试 | 以实际安装清单补齐版本和许可证；未声明为统一固定环境 |

这里列出的“待确认”信息应在正式合规复审时补齐，不通过修改原有版权或凭文件名推断来源来替代。
