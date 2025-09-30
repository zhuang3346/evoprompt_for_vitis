import os
import sys
from pathlib import Path

# 添加当前目录到Python路径
sys.path.append(str(Path(__file__).parent))

from evolutionary_algorithm import EvolutionaryOptimizer
from llm_client import DeepSeekClient, init_llm_client, health_check

def main():
    """主函数"""
    print("初始化LLM提示词进化优化系统...")
    
    # 仅检查环境是否就绪；不再自动初始化，避免覆盖用户修改
    # 就绪检查：要求有 initial_prompts.txt，且 dev_set.json 或 dev_set.jsonl 至少一个存在
    initial_ok = os.path.exists("./data/initial_prompts.txt")
    devset_ok = os.path.exists("./data/dev_set.json") or os.path.exists("./data/dev_set.jsonl")
    if not (initial_ok and devset_ok):
        print("环境未准备好，缺少以下文件：")
        if not initial_ok:
            print(" - ./data/initial_prompts.txt")
        if not devset_ok:
            print(" - ./data/dev_set.json 或 ./data/dev_set.jsonl")
        print("请先运行: python setup_env.py")
        sys.exit(1)
    
    # 初始化DeepSeek客户端（替换为您的实际API密钥）
    deepseek_api_key = "sk-7b4e2837e6f6475ca066fd7f12252bb3"  # 请替换为您的实际API密钥
    deepseek_base_url = "https://api.deepseek.com"
    deepseek_model = "deepseek-chat"

    deepseek_client = DeepSeekClient(deepseek_api_key, deepseek_base_url, deepseek_model)
    init_llm_client(deepseek_client)

    # 启动前健康检查（避免长流程中途失败）
    ok, detail = health_check(deepseek_client)
    if not ok:
        print("API 健康检查未通过：", detail)
        print("请检查：1) API Key 是否有效；2) base_url 是否为 https://api.deepseek.com/v1；3) 模型名是否可用；4) 网络/代理设置。")
        sys.exit(2)
    
    # 创建并运行优化器
    optimizer = EvolutionaryOptimizer()
    
    print("开始进化优化过程...")
    best_prompt, best_score = optimizer.run_optimization()
    
    print("\n优化完成！")
    print(f"最终最佳提示词: {best_prompt}")
    print(f"最终最佳分数: {best_score:.3f}")
    
    # 保存结果
    results_dir = "./results"
    with open(f"{results_dir}/best_prompt.txt", 'w', encoding='utf-8') as f:
        f.write(f"最佳提示词: {best_prompt}\n")
        f.write(f"最佳分数: {best_score:.3f}\n")
    
    print(f"结果已保存到 {results_dir}/ 目录")

if __name__ == "__main__":
    main()
