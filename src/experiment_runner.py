from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from .debate_agent import PersonaDebateAgent
from .debate_analyzer import analyze_debate
from .debate_manager import DebateManager
from .evaluator import evaluate_debate
from .io_utils import read_json, write_json
from .text_preprocess import tokenize
from .transformer_emotion_classifier import TransformerEmotionClassifier


def ablate_agent_config(config: dict, setting: str) -> dict:
    value = {**config}
    if setting == "w_o_persona":
        value["persona"] = {}
    return value


def generation_metrics(debate: dict, analysis: dict) -> dict:
    speeches = [speech["content"] for speech in debate.get("speeches", [])]
    speech_rows = debate.get("speeches", [])
    token_sets = [set(tokenize(text)) for text in speeches]
    similarities = []
    for index, current in enumerate(token_sets):
        for previous in token_sets[:index]:
            similarities.append(len(current & previous) / max(1, len(current | previous)))
    all_tokens = [token for text in speeches for token in tokenize(text)]
    return {
        "speech_count": len(speeches),
        "unique_speech_ratio": round(len(set(speeches)) / max(1, len(speeches)), 3),
        "distinct_token_ratio": round(len(set(all_tokens)) / max(1, len(all_tokens)), 3),
        "mean_pair_jaccard": round(sum(similarities) / max(1, len(similarities)), 3),
        "mean_new_information_ratio": round(
            sum(argument.get("new_information_ratio", 0) for argument in analysis.get("arguments", []))
            / max(1, len(analysis.get("arguments", []))),
            3,
        ),
        "high_similarity_ratio": round(
            sum(float(speech.get("max_previous_similarity", 0)) >= 0.48 for speech in speech_rows)
            / max(1, len(speech_rows)),
            3,
        ),
        "generation_sources": dict(
            Counter(speech.get("generation_source", "unknown") for speech in speech_rows)
        ),
    }


def _make_agents(configs: list[dict], setting: str, use_llm: bool = False) -> list[PersonaDebateAgent]:
    return [
        PersonaDebateAgent.from_config(
            ablate_agent_config(config, setting),
            use_llm=use_llm,
            enable_emotion=setting != "without_emotion_classifier",
            enable_latent_states=setting != "w_o_latent_states",
            enable_related_history=setting != "w_o_related_history",
        )
        for config in configs
    ]


def _summarize_run(debate: dict, analysis: dict, scores: dict) -> dict:
    return {
        "avg_overall": round(sum(item["overall"] for item in scores.values()) / max(len(scores), 1), 3),
        "clash_count": len(analysis["clashes"]),
        "consensus_count": len(analysis["consensus"]),
        "conflict_count": len(analysis["conflicts"]),
        "emotion_distribution": analysis.get("emotion_distribution", {}),
        "emotion_diversity": len(analysis.get("emotion_distribution", {})),
        "avg_emotion_consistency": round(sum(item.get("emotion_consistency", 0) for item in scores.values()) / max(len(scores), 1), 3),
        "avg_emotion_stability": round(sum(item.get("emotion_stability", 0) for item in scores.values()) / max(len(scores), 1), 3),
        "generation_metrics": generation_metrics(debate, analysis),
        "sample_speeches": [speech["content"] for speech in debate.get("speeches", [])[:4]],
        "scores": scores,
    }


def run_experiment(
    agent_configs: list[dict],
    topic: str,
    source_text: str,
    rounds: int = 3,
    use_llm: bool = False,
    emotion_classifier=None,
) -> dict:
    settings = ["full", "w_o_persona", "w_o_related_history", "w_o_latent_states"]
    results = {}
    for setting in settings:
        debate = DebateManager(
            _make_agents(agent_configs, setting, use_llm=use_llm),
            rounds=rounds,
            emotion_classifier=emotion_classifier,
        ).run(topic, source_text)
        analysis = analyze_debate(debate)
        scores = evaluate_debate(debate, analysis)
        results[setting] = _summarize_run(debate, analysis, scores)
    return results


def run_emotion_ablation(
    agent_configs: list[dict],
    topic: str,
    source_text: str,
    rounds: int = 3,
    use_llm: bool = False,
    emotion_classifier=None,
) -> dict:
    results = {}
    for setting in ["with_smp2020_emotion", "without_emotion_classifier"]:
        debate = DebateManager(
            _make_agents(agent_configs, setting, use_llm=use_llm),
            rounds=rounds,
            emotion_classifier=emotion_classifier,
        ).run(topic, source_text)
        analysis = analyze_debate(debate)
        scores = evaluate_debate(debate, analysis)
        results[setting] = _summarize_run(debate, analysis, scores)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="运行会重新生成讨论文本的多Agent系统消融实验")
    parser.add_argument("--agents", default="data/demo_agents/manual_agents.json")
    parser.add_argument("--topic", default="大学生是否应该广泛使用AI辅助学习？")
    parser.add_argument("--source", default="AI可以提高学习效率，但也可能带来依赖、学术诚信和教育公平问题。")
    parser.add_argument("--mode", choices=["emotion", "system"], default="emotion")
    parser.add_argument("--output", default="outputs/experiments/emotion_ablation.json")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--use-llm", action="store_true")
    parser.add_argument("--emotion-backend", choices=["lightweight", "transformer"], default="lightweight")
    parser.add_argument("--emotion-model-dir", default="models/emotion_transformer")
    args = parser.parse_args()
    configs = read_json(args.agents)[:4]
    emotion_classifier = None
    if args.emotion_backend == "transformer":
        emotion_classifier = TransformerEmotionClassifier(args.emotion_model_dir)
        if not emotion_classifier.available:
            raise RuntimeError(f"Transformer情绪模型不可用：{emotion_classifier.load_error}")
    result = (
        run_emotion_ablation(configs, args.topic, args.source, args.rounds, args.use_llm, emotion_classifier)
        if args.mode == "emotion"
        else run_experiment(configs, args.topic, args.source, args.rounds, args.use_llm, emotion_classifier)
    )
    write_json(args.output, result)
    print(f"实验结果已保存：{args.output}")


if __name__ == "__main__":
    main()
