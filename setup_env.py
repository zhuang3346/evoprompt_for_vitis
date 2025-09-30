"""环境初始化模块：用于准备数据目录、初始策略种子与开发集样例。

可独立运行：
  python setup_env.py  # 仅执行环境准备

也可被 main.py 导入以在优化前确保环境就绪。
"""

from pathlib import Path
import os
import json


def _builtin_kernel_templates() -> dict:
    """返回内置 kernel 模板，键为 kernel_name，值为源码字符串。用于首次生成与自修复。"""
    mmult_code = (
        """
void mmult(float A[128][128], float B[128][128], float C[128][128]) {
    for (int i = 0; i < 128; ++i) {
        for (int j = 0; j < 128; ++j) {
            float sum = 0;
            for (int k = 0; k < 128; ++k) {
                sum += A[i][k] * B[k][j];
            }
            C[i][j] = sum;
        }
    }
}
"""
    ).strip()
    vec_add_code = (
        """
void vec_add(const int A[1024], const int B[1024], int C[1024]) {
    for (int i = 0; i < 1024; ++i) {
        C[i] = A[i] + B[i];
    }
}
"""
    ).strip()
    dot_product_code = (
        """
int dot_product(const int A[1024], const int B[1024]) {
    int acc = 0;
    for (int i = 0; i < 1024; ++i) {
        acc += A[i] * B[i];
    }
    return acc;
}
"""
    ).strip()
    prefix_sum_code = (
        """
void prefix_sum(const int in[1024], int out[1024]) {
    int acc = 0;
    for (int i = 0; i < 1024; ++i) {
        acc += in[i];
        out[i] = acc;
    }
}
"""
    ).strip()
    conv1d_code = (
        """
void conv1d(const int x[1024], const int k[3], int y[1024]) {
    // 边界保持
    y[0] = x[0];
    for (int i = 1; i < 1023; ++i) {
        y[i] = k[0] * x[i-1] + k[1] * x[i] + k[2] * x[i+1];
    }
    y[1023] = x[1023];
}
"""
    ).strip()
    transpose_code = (
        """
void transpose(const int in[64][64], int out[64][64]) {
    for (int i = 0; i < 64; ++i) {
        for (int j = 0; j < 64; ++j) {
            out[j][i] = in[i][j];
        }
    }
}
"""
    ).strip()
    return {
        "mmult": mmult_code,
        "vec_add": vec_add_code,
        "dot_product": dot_product_code,
        "prefix_sum": prefix_sum_code,
        "conv1d": conv1d_code,
        "transpose": transpose_code,
    }


def setup_environment() -> None:
    """创建必要目录，并在缺失时写入初始提示词和示例开发集。"""
    # 目录
    os.makedirs("./data", exist_ok=True)
    os.makedirs("./results", exist_ok=True)
    os.makedirs("./data/kernels", exist_ok=True)

    # 初始提示词（Vitis HLS 策略种子）
    initial_prompts_file = "./data/initial_prompts.txt"
    if not os.path.exists(initial_prompts_file):
        seeds = [
            "约束驱动的 Vitis HLS 策略：若提供 target_ii 则以其为目标，否则争取可达的最小 II。仅在关键路径循环使用 PIPELINE；当无环依赖且带宽/资源允许时对内层循环使用有限因子 UNROLL（因子与带宽并行度匹配）；对频繁并行访问的数组按访问维度进行 ARRAY_PARTITION/RESHAPE（因子与 UNROLL 协同）；可分解为生产-消费链时启用 DATAFLOW 并使用合适 FIFO depth；仅在确认是假依赖时使用 DEPENDENCE 解除。优先最小必要的 pragmas，避免互相冲突与冗余。",
            "访存优先策略：当内存带宽不足时，先通过 ARRAY_PARTITION/RESHAPE 或 STREAM 扩带宽，再考虑提高 UNROLL 因子；PIPELINE 仅用于关键循环且与依赖条件相容；complete 分区仅用于小数组，常用 block/cyclic；DATAFLOW 用于任务级并行并设置 FIFO depth≥2；避免对带宽未扩展的循环进行大因子 UNROLL。",
            "低资源/高时钟约束策略：限制 UNROLL 因子（如≤4），必要时不指定 II 让综合器逼近最小 II；仅对热点数组分区；若 DSP 紧缺，降低并行度或用 RESOURCE 指令做复用；嵌套循环避免多层同时 PIPELINE，按瓶颈选择一层。",
            "归约/依赖敏感策略：遇到归约或跨迭代依赖，优先通过改写访存/中间缓冲/分块处理降低依赖强度；若仍不可达目标 II，则接受更大的 II；仅对确认假依赖的场景显式添加 DEPENDENCE(variable, inter/intra, direction)。",
        ]
        with open(initial_prompts_file, 'w', encoding='utf-8') as f:
            for s in seeds:
                f.write(s + "\n")
        print(f"已创建 Vitis HLS 策略初始提示词文件: {initial_prompts_file}")

    # 开发集（Vitis HLS 示例数据）
    dev_set_file = "./data/dev_set.json"
    if not os.path.exists(dev_set_file):
        # 写入示例源码文件到 ./data/kernels，并在开发集里用 code_path 引用
        templates = _builtin_kernel_templates()

        mmult_path = "./data/kernels/mmult.cpp"
        vec_add_path = "./data/kernels/vec_add.cpp"
        dot_product_path = "./data/kernels/dot_product.cpp"
        prefix_sum_path = "./data/kernels/prefix_sum.cpp"
        conv1d_path = "./data/kernels/conv1d.cpp"
        transpose_path = "./data/kernels/transpose.cpp"
        if not os.path.exists(mmult_path):
            with open(mmult_path, 'w', encoding='utf-8') as f:
                f.write(templates["mmult"] + "\n")
        if not os.path.exists(vec_add_path):
            with open(vec_add_path, 'w', encoding='utf-8') as f:
                f.write(templates["vec_add"] + "\n")
        if not os.path.exists(dot_product_path):
            with open(dot_product_path, 'w', encoding='utf-8') as f:
                f.write(templates["dot_product"] + "\n")
        if not os.path.exists(prefix_sum_path):
            with open(prefix_sum_path, 'w', encoding='utf-8') as f:
                f.write(templates["prefix_sum"] + "\n")
        if not os.path.exists(conv1d_path):
            with open(conv1d_path, 'w', encoding='utf-8') as f:
                f.write(templates["conv1d"] + "\n")
        if not os.path.exists(transpose_path):
            with open(transpose_path, 'w', encoding='utf-8') as f:
                f.write(templates["transpose"] + "\n")

        examples = [
            {
                "kernel_name": "mmult",
                "code_path": mmult_path,
                "constraints": {
                    "target_clock_mhz": 200,
                    "target_ii": 1,
                    "latency_budget": 200000,
                    "resource_limits": {"DSP": 512, "BRAM": 256, "LUT": 400000, "FF": 400000},
                },
            },
            {
                "kernel_name": "vec_add",
                "code_path": vec_add_path,
                "constraints": {
                    "target_clock_mhz": 250,
                    "target_ii": 1,
                    "latency_budget": 100000,
                    "resource_limits": {"DSP": 64, "BRAM": 64, "LUT": 200000, "FF": 200000},
                },
            },
            {
                "kernel_name": "dot_product",
                "code_path": dot_product_path,
                "constraints": {
                    "target_clock_mhz": 250,
                    "target_ii": 1,
                    "latency_budget": 100000,
                    "resource_limits": {"DSP": 64, "BRAM": 64, "LUT": 150000, "FF": 150000},
                },
            },
            {
                "kernel_name": "prefix_sum",
                "code_path": prefix_sum_path,
                "constraints": {
                    "target_clock_mhz": 250,
                    "target_ii": 2,
                    "latency_budget": 120000,
                    "resource_limits": {"DSP": 16, "BRAM": 32, "LUT": 100000, "FF": 100000},
                },
            },
            {
                "kernel_name": "conv1d",
                "code_path": conv1d_path,
                "constraints": {
                    "target_clock_mhz": 200,
                    "target_ii": 1,
                    "latency_budget": 150000,
                    "resource_limits": {"DSP": 32, "BRAM": 64, "LUT": 120000, "FF": 120000},
                },
            },
            {
                "kernel_name": "transpose",
                "code_path": transpose_path,
                "constraints": {
                    "target_clock_mhz": 200,
                    "latency_budget": 200000,
                    "resource_limits": {"DSP": 8, "BRAM": 128, "LUT": 180000, "FF": 180000},
                },
            },
        ]
        with open(dev_set_file, 'w', encoding='utf-8') as f:
            json.dump(examples, f, ensure_ascii=False, indent=2)
        print(f"已创建 Vitis HLS 示例开发集(JSON): {dev_set_file}")
        print("源码已保存到 ./data/kernels/ 下并以 code_path 形式引用。")
    else:
        # dev_set.json 已存在：执行自修复——补齐缺失的源码文件
        try:
            with open(dev_set_file, 'r', encoding='utf-8') as f:
                items = json.load(f)
            if not isinstance(items, list):
                print("警告: dev_set.json 格式非数组，跳过自修复。")
                return
        except Exception as e:
            print(f"警告: 读取 dev_set.json 失败，跳过自修复。错误: {e}")
            return

        templates = _builtin_kernel_templates()
        repaired = 0
        created_placeholders = 0
        for item in items:
            if not isinstance(item, dict):
                continue
            code_path = item.get('code_path')
            kname = item.get('kernel_name')
            if not code_path or not isinstance(code_path, str):
                continue
            if os.path.exists(code_path):
                continue
            # 确保目录存在
            os.makedirs(os.path.dirname(code_path) or '.', exist_ok=True)
            # 内置模板优先重建；否则写入占位模板
            if isinstance(kname, str) and kname in templates:
                content = templates[kname]
                with open(code_path, 'w', encoding='utf-8') as f:
                    f.write(content + "\n")
                repaired += 1
                print(f"已根据内置模板重建缺失源码: {code_path} (kernel={kname})")
            else:
                base = os.path.splitext(os.path.basename(code_path))[0] or "kernel"
                placeholder = (
                    f"// 占位源码：未找到内置模板，已自动生成。请根据 {kname or base} 的语义补全实现。\n"
                    f"// 对齐 dev_set.json 的 code_path: {code_path}\n\n"
                    f"void {base}_placeholder(int *in, int *out, int N) {{\n"
                    f"    // TODO: 填写正确的功能实现；当前仅做直拷贝示例\n"
                    f"    for (int i = 0; i < N; ++i) out[i] = in[i];\n"
                    f"}}\n"
                )
                with open(code_path, 'w', encoding='utf-8') as f:
                    f.write(placeholder)
                created_placeholders += 1
                print(f"已创建占位源码: {code_path} (kernel={kname})")

        if repaired or created_placeholders:
            print(f"自修复完成：重建 {repaired} 个内置样本，创建 {created_placeholders} 个占位文件。")
        else:
            print("自修复检查完成：未发现缺失源码文件。")


def main() -> None:
    print("开始执行环境初始化…")
    setup_environment()
    print("环境初始化完成。您可以运行 main.py 开始优化，或继续扩充 ./data/ 下的数据。")


if __name__ == "__main__":
    main()
