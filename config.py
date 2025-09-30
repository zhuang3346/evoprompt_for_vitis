"""全局配置：将任务切换为 Vitis HLS 指令（pragma）优化的提示词进化工程。"""

# 进化算法超参数
POPULATION_SIZE = 10                # 种群规模（当前以初始文件行数为准，可作为目标规模）
MAX_ITERATIONS = 15                 # 最大迭代次数
TOURNAMENT_SIZE = 3                 # 锦标赛选择的个体数量
CROSSOVER_PROBABILITY = 0.9         # 交叉操作的概率
MUTATION_PROBABILITY = 0.1          # 变异操作的概率
ELITISM_COUNT = 1                   # 保留的最佳个体数量

# 任务相关配置
TASK_TYPE = "vitis_hls_directive_optimization"  # 任务类型：Vitis HLS pragma 优化

# 评估相关配置
# 评估模式："static" 使用启发式静态评分；未来可扩展 "synthesis" 调用 Vitis HLS 综合
EVAL_MODE = "static"

# 各指令权重（总和建议为 1.0）
METRIC_WEIGHTS = {
	"pipeline": 0.35,     # 是否合理使用 PIPELINE（以及 II）
	"ii": 0.10,           # II 与目标的匹配度（若提供目标 II）
	"unroll": 0.20,       # 是否合理使用 UNROLL
	"partition": 0.15,    # 是否合理使用 ARRAY_PARTITION
	"dataflow": 0.10,     # 是否在任务级使用 DATAFLOW
	"dependence": 0.10,   # 是否考虑/使用 DEPENDENCE 解除冲突
	# 以下为可选扩展指标（默认 0，不影响当前打分；如需纳入评分，请自行调整权重）
	"reshape": 0.0,       # ARRAY_RESHAPE（需 variable/factor/type）
	"inline": 0.0,        # INLINE（启用 inline 的存在性）
	"resource": 0.0,      # RESOURCE/BIND_STORAGE（需 variable 与 core/type/impl）
	"stream": 0.0,        # STREAM（需 variable 与 depth）
	"latency": 0.0,       # LATENCY（min/max，若提供预算则鼓励匹配）
	"loop_flatten": 0.0,  # LOOP_FLATTEN（靠近 for）
	"tripcount": 0.0      # LOOP_TRIPCOUNT（需 min/max，靠近 for）
}

# 初始提示词种群文件路径
INITIAL_PROMPTS_FILE = "./data/initial_prompts.txt"

# 开发集数据路径（优先使用 JSON 数组形式；评估器也兼容 .jsonl）
DEV_SET_PATH = "./data/dev_set.json"

# LLM 指令模板（针对 Vitis HLS 领域的交叉/变异）
INSTRUCTION_CROSSOVER = """
你是 Vitis HLS 优化专家。请融合以下两条“pragma 使用策略”为一条更完整、无矛盾的策略，
面向 C/C++ HLS 代码的循环并行、访存与依赖处理，确保包含如下原则并给出清晰可执行的建议：
- PIPELINE（II 的选择与依赖处理）
- UNROLL（因子选择与适用场景）
- ARRAY_PARTITION（维度与方式：complete/block/cyclic）
- DATAFLOW（任务划分与互联缓冲）
- DEPENDENCE（消除假依赖、防止冲突）
只输出最终策略文本，不要输出其他内容。
策略1: {prompt1}
策略2: {prompt2}
"""

INSTRUCTION_MUTATION = """
你是 Vitis HLS 优化专家。请对以下“pragma 使用策略”进行小幅改进，使其在 II=1 目标、资源受限、访存瓶颈下更具可操作性，
并补充更明确的选择准则（如 UNROLL 因子范围、PARTITION 方式与维度、DATAFLOW 适用条件、DEPENDENCE 的使用场景）。
只输出改进后的策略文本，不要包含任何其他内容。
原始策略: {prompt}
"""
