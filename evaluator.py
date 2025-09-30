from typing import List, Dict, Any
import os
import json
import re
from llm_client import get_llm_client
from config import TASK_TYPE, EVAL_MODE, METRIC_WEIGHTS


class PromptEvaluator:
    """评估提示词（策略）在 Vitis HLS 指令优化任务上的表现。

    评估流程（static 模式）：
      1. 构造输入：将候选策略 + 样本 kernel 代码 + 约束拼接，要求 LLM 仅输出更新后的完整 C/C++ 代码。
      2. 解析输出：提取代码文本。
      3. 启发式评分：根据是否合理使用 PIPELINE/UNROLL/ARRAY_PARTITION/DATAFLOW/DEPENDENCE 等进行打分。
    """

    def __init__(self, dev_set_path: str):
        self.dev_set = self._load_dev_set(dev_set_path)

    def _load_dev_set(self, file_path: str) -> List[Dict[str, Any]]:
        """加载开发集数据。支持 .jsonl（每行一条）与 .json（数组）。
        若指定路径不存在，会尝试同名的另一种扩展名作为后备。
        """
        path = file_path
        if not os.path.exists(path):
            # fallback: 切换扩展名再尝试
            if path.endswith('.jsonl'):
                alt = path[:-1]  # .jsonl -> .json
            elif path.endswith('.json'):
                alt = path + 'l'  # .json -> .jsonl
            else:
                alt = None
            if alt and os.path.exists(alt):
                path = alt
            else:
                raise ValueError(f"开发集文件未找到: {file_path}")

        # 依据扩展名解析
        if path.endswith('.jsonl'):
            with open(path, 'r', encoding='utf-8') as f:
                items = [json.loads(line) for line in f]
        else:  # .json
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            if isinstance(data, list):
                items = data
            else:
                raise ValueError(f"开发集 .json 文件格式应为数组: {path}")

        # 解析 code_path：若提供 code_path 则从文件读取代码
        resolved: List[Dict[str, Any]] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            code_path = item.get('code_path')
            if code_path and isinstance(code_path, str):
                try:
                    with open(code_path, 'r', encoding='utf-8') as cf:
                        item['code'] = cf.read()
                except FileNotFoundError:
                    raise ValueError(f"code_path 文件未找到: {code_path}")
            resolved.append(item)
        return resolved

    # ---------- Vitis HLS 专用逻辑：构造输入、解析代码、静态评分 ----------

    @staticmethod
    def _build_llm_input(strategy: str, code: str, constraints: Dict[str, Any]) -> str:
        """构造给 LLM 的输入：策略 + 约束 + 原始代码，要求只输出更新后的完整代码。"""
        cons_lines = []
        if constraints:
            if 'target_clock_mhz' in constraints:
                cons_lines.append(f"- 目标时钟 >= {constraints['target_clock_mhz']} MHz")
            if 'target_ii' in constraints:
                cons_lines.append(f"- 目标 II = {constraints['target_ii']}")
            if 'latency_budget' in constraints:
                cons_lines.append(f"- 延迟预算 <= {constraints['latency_budget']}")
            if 'resource_limits' in constraints and isinstance(constraints['resource_limits'], dict):
                limits = ", ".join([f"{k}<={v}" for k, v in constraints['resource_limits'].items()])
                cons_lines.append(f"- 资源上限: {limits}")
        cons_text = "\n".join(cons_lines)

        return (
            "你是 Vitis HLS 优化专家。根据以下策略与约束，在给定的 C/C++ HLS 代码中插入/调整合适的 pragmas。\n"
            "请只输出更新后的完整 C/C++ 代码，不要任何解释或多余文字。\n\n"
            f"策略:\n{strategy}\n\n"
            f"约束:\n{cons_text}\n\n"
            "代码:\n```") + code + "\n```"

    @staticmethod
    def _extract_code(output: str) -> str:
        """从 LLM 输出里提取 C/C++ 代码。优先提取 markdown 代码块，否则返回纯文本。"""
        if not output:
            return ""
        # 提取 ``` 开头的代码块
        fence = re.findall(r"```[a-zA-Z]*\n([\s\S]*?)```", output)
        if fence:
            return fence[0].strip()
        return output.strip()

    @staticmethod
    def _heuristic_score(code: str, constraints: Dict[str, Any]) -> float:
        """对生成的代码进行启发式静态打分。范围约束在 [0,1]。"""
        if not code:
            return 0.0

        code_lower = code.lower()
        score = 0.0
        penalty = 0.0  # 轻量惩罚项，避免“乱堆 pragma”骗分

        # 按行处理，做位置性检查（pragma 是否紧邻 for 循环等）
        lines = code_lower.splitlines()
        def next_code_line(idx: int) -> str:
            for j in range(idx + 1, len(lines)):
                t = lines[j].strip()
                if not t:
                    continue
                if t.startswith('//'):
                    continue
                return t
            return ""

        # 1) PIPELINE 与 II
        target_ii = constraints.get('target_ii') if constraints else None
        has_pipeline = False
        floating_pipeline = 0
        matched_pipeline_ii = False
        for i, ln in enumerate(lines):
            m_pipe = re.search(r"#\s*pragma\s+hls\s+pipeline\b(.*)", ln)
            if m_pipe:
                has_pipeline = True
                nxt = next_code_line(i)
                if not nxt.startswith('for'):
                    floating_pipeline += 1
                # 仅在 pipeline 指令行上检查 II=
                if target_ii is not None:
                    mii = re.search(r"ii\s*=\s*(\d+)", m_pipe.group(1))
                    if mii:
                        try:
                            if int(mii.group(1)) == int(target_ii):
                                matched_pipeline_ii = True
                        except Exception:
                            pass
        if has_pipeline:
            score += METRIC_WEIGHTS.get("pipeline", 0.0)
        if target_ii is not None and matched_pipeline_ii:
            score += METRIC_WEIGHTS.get("ii", 0.0)
        if floating_pipeline > 0:
            penalty += 0.05  # 未贴合循环的 PIPELINE 视为可疑

        # 2) UNROLL
        has_unroll = False
        floating_unroll = 0
        unreasonable_unroll = 0
        for i, ln in enumerate(lines):
            m = re.search(r"#\s*pragma\s+hls\s+unroll(.*)", ln)
            if m:
                has_unroll = True
                nxt = next_code_line(i)
                if not nxt.startswith('for'):
                    floating_unroll += 1
                # 检查因子（若存在）
                mfac = re.search(r"factor\s*=\s*(\d+)", m.group(1))
                if mfac:
                    try:
                        fac = int(mfac.group(1))
                        # 经验范围：2~16 较常见；>64 视为可疑
                        if fac == 1:
                            unreasonable_unroll += 1
                        elif fac < 2 or fac > 64:
                            unreasonable_unroll += 1
                    except Exception:
                        unreasonable_unroll += 1
                else:
                    # 未指定 factor，给轻微惩罚（可视为不够明确）
                    unreasonable_unroll += 1
        if has_unroll:
            score += METRIC_WEIGHTS.get("unroll", 0.0)
        if floating_unroll > 0:
            penalty += 0.05
        if unreasonable_unroll > 0:
            penalty += 0.05

        # 3) ARRAY_PARTITION
        has_partition = False
        malformed_partition = 0
        for ln in lines:
            if re.search(r"#\s*pragma\s+hls\s+array_partition\b", ln):
                has_partition = True
                # 需要包含 variable= 与 合法 type 之一（complete|block|cyclic）
                if not re.search(r"variable\s*=\s*\w+", ln):
                    malformed_partition += 1
                if not re.search(r"\b(complete|block|cyclic)\b", ln):
                    malformed_partition += 1
        if has_partition:
            score += METRIC_WEIGHTS.get("partition", 0.0)
        if malformed_partition > 0:
            penalty += 0.05

        # 4) DATAFLOW
        has_dataflow = len(re.findall(r"#\s*pragma\s+hls\s+dataflow\b", code_lower)) > 0
        if has_dataflow:
            score += METRIC_WEIGHTS.get("dataflow", 0.0)

        # 5) DEPENDENCE（表明考虑依赖）
        has_dependence = False
        weak_dependence = 0
        for ln in lines:
            if re.search(r"#\s*pragma\s+hls\s+dependence\b", ln):
                has_dependence = True
                # 建议包含 variable= 或 array；过于空泛的 dependence 给轻微惩罚
                if not re.search(r"variable\s*=\s*\w+", ln) and not re.search(r"array\b", ln):
                    weak_dependence += 1
        if has_dependence:
            score += METRIC_WEIGHTS.get("dependence", 0.0)
        if weak_dependence > 0:
            penalty += 0.02

        # 6) ARRAY_RESHAPE（与 PARTITION 相似，但要求 factor 与类型）
        has_reshape = False
        malformed_reshape = 0
        for ln in lines:
            if re.search(r"#\s*pragma\s+hls\s+array_reshape\b", ln):
                has_reshape = True
                if not re.search(r"variable\s*=\s*\w+", ln):
                    malformed_reshape += 1
                if not re.search(r"factor\s*=\s*\d+", ln):
                    malformed_reshape += 1
                if not re.search(r"\b(complete|block|cyclic)\b", ln):
                    malformed_reshape += 1
        if has_reshape:
            score += METRIC_WEIGHTS.get("reshape", 0.0)
        if malformed_reshape > 0:
            penalty += 0.05

        # 7) INLINE（对小函数或热点调用内联），简单存在性检测
        has_inline = False
        has_inline_off = False
        for ln in lines:
            if re.search(r"#\s*pragma\s+hls\s+inline\b", ln):
                if re.search(r"\boff\b", ln):
                    has_inline_off = True
                else:
                    has_inline = True
        # 默认仅对启用 inline 计分（off 常用于限制资源，不好静态判断优劣）
        if has_inline:
            score += METRIC_WEIGHTS.get("inline", 0.0)

        # 8) RESOURCE/BIND_STORAGE（资源/存储绑定）
        has_resource = False
        malformed_resource = 0
        for ln in lines:
            if re.search(r"#\s*pragma\s+hls\s+(resource|bind_storage)\b", ln):
                has_resource = True
                if not re.search(r"variable\s*=\s*\w+", ln):
                    malformed_resource += 1
                # resource 要么指定 core=，bind_storage 要么指定 type=/impl=
                if not (re.search(r"core\s*=\s*\w+", ln) or re.search(r"type\s*=\s*\w+", ln) or re.search(r"impl\s*=\s*\w+", ln)):
                    malformed_resource += 1
        if has_resource:
            score += METRIC_WEIGHTS.get("resource", 0.0)
        if malformed_resource > 0:
            penalty += 0.04

        # 9) STREAM（流化 FIFO），要求 variable 与 depth
        has_stream = False
        malformed_stream = 0
        for ln in lines:
            if re.search(r"#\s*pragma\s+hls\s+stream\b", ln):
                has_stream = True
                if not re.search(r"variable\s*=\s*\w+", ln):
                    malformed_stream += 1
                if not re.search(r"depth\s*=\s*\d+", ln):
                    malformed_stream += 1
        if has_stream:
            score += METRIC_WEIGHTS.get("stream", 0.0)
        if malformed_stream > 0:
            penalty += 0.04

        # 10) LATENCY（延迟约束）
        has_latency = False
        weak_latency = 0
        matched_budget = False
        budget = None
        if constraints and isinstance(constraints, dict):
            budget = constraints.get('latency_budget')
        for ln in lines:
            if re.search(r"#\s*pragma\s+hls\s+latency\b", ln):
                has_latency = True
                # 至少包含 min 或 max
                if not (re.search(r"min\s*=\s*\d+", ln) or re.search(r"max\s*=\s*\d+", ln)):
                    weak_latency += 1
                if budget is not None:
                    mmax = re.search(r"max\s*=\s*(\d+)", ln)
                    if mmax:
                        try:
                            if int(mmax.group(1)) <= int(budget):
                                matched_budget = True
                        except Exception:
                            pass
        if has_latency:
            # 若匹配预算，正常计分；否则仍给基本分，但轻微惩罚
            score += METRIC_WEIGHTS.get("latency", 0.0)
            if budget is not None and not matched_budget:
                penalty += 0.02
        if weak_latency > 0:
            penalty += 0.02

        # 11) LOOP_FLATTEN / LOOP_TRIPCOUNT（循环相关）
        has_flatten = False
        has_tripcount = False
        weak_loop_pragma = 0
        for i, ln in enumerate(lines):
            if re.search(r"#\s*pragma\s+hls\s+loop_flatten\b", ln):
                has_flatten = True
                nxt = next_code_line(i)
                if not nxt.startswith('for'):
                    weak_loop_pragma += 1
            m = re.search(r"#\s*pragma\s+hls\s+loop_tripcount(.*)", ln)
            if m:
                has_tripcount = True
                nxt = next_code_line(i)
                if not nxt.startswith('for'):
                    weak_loop_pragma += 1
                # 需要 min/max 至少一个
                if not (re.search(r"min\s*=\s*\d+", m.group(1)) or re.search(r"max\s*=\s*\d+", m.group(1))):
                    weak_loop_pragma += 1
        if has_flatten:
            score += METRIC_WEIGHTS.get("loop_flatten", 0.0)
        if has_tripcount:
            score += METRIC_WEIGHTS.get("tripcount", 0.0)
        if weak_loop_pragma > 0:
            penalty += 0.03

        # 应用轻量惩罚，保持 [0,1]
        score = max(0.0, score - min(score, penalty))
        return max(0.0, min(1.0, score))

    def evaluate_prompt(self, prompt: str) -> float:
        """评估单个策略在开发集上的表现（返回 0~1 分）。"""
        if TASK_TYPE != "vitis_hls_directive_optimization":
            # 兼容旧逻辑：若未切换任务，给出 0 分并提示
            print("当前 TASK_TYPE 非 vitis_hls_directive_optimization，评估返回 0。")
            return 0.0

        llm_client = get_llm_client()
        total = len(self.dev_set)
        if total == 0:
            return 0.0

        scores: List[float] = []
        for example in self.dev_set:
            code = example.get('code', '')
            constraints = example.get('constraints', {})

            full_input = self._build_llm_input(prompt, code, constraints)
            model_output = llm_client.generate(full_input, temperature=0.0)
            gen_code = self._extract_code(model_output or "")

            if EVAL_MODE == "static":
                s = self._heuristic_score(gen_code, constraints)
            else:
                # 预留：未来可接入 Vitis HLS 综合
                s = self._heuristic_score(gen_code, constraints)
            scores.append(s)

        avg = sum(scores) / len(scores)
        print(f"评估策略: '{prompt[:50]}...' 平均得分: {avg:.3f}")
        return avg

    def evaluate_population(self, prompts: List[str]) -> List[float]:
        """评估整个种群中所有提示词（策略）的表现。"""
        return [self.evaluate_prompt(prompt) for prompt in prompts]
