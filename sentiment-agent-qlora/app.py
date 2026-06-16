"""Gradio demo for local Chinese sentiment analysis."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import gradio as gr

sys.path.append(str(Path(__file__).resolve().parent / "src"))

from sentiment_lab.agent import SentimentAgent
from sentiment_lab.model_infer import HFGenerateClient, HFSentimentModel
from sentiment_lab.ollama_client import OllamaClient


def build_ollama_predictor(model_name: str, base_url: str, prompt_name: str, reflection: bool):
    agent = SentimentAgent(OllamaClient(base_url=base_url, model=model_name), prompt_name=prompt_name)

    def predict(text: str):
        pred = agent.classify(text, use_reflection=reflection)
        return pred.get("label"), pred.get("confidence", 0.0), pred.get("raw", "")

    return predict


def build_hf_predictor(base_model: str, adapter_path: str, prompt_name: str, reflection: bool, hf_mode: str):
    if hf_mode == "prompt":
        agent = SentimentAgent(
            HFGenerateClient(base_model=base_model, adapter_path=adapter_path, load_in_4bit=True),
            prompt_name=prompt_name,
        )

        def prompt_predict(text: str):
            pred = agent.classify(text, use_reflection=reflection)
            return pred.get("label"), pred.get("confidence", 0.0), pred.get("raw", "")

        return prompt_predict

    model = HFSentimentModel(base_model=base_model, adapter_path=adapter_path, load_in_4bit=True)

    def predict(text: str):
        pred = model.predict(text)
        return pred.get("label"), pred.get("confidence", 0.0), pred.get("raw", "")

    return predict


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["ollama", "hf"], default="ollama")
    parser.add_argument("--ollama-model", default="qwen2.5:3b")
    parser.add_argument("--ollama-url", default="http://localhost:11434")
    parser.add_argument("--prompt", default="p3_few_shot")
    parser.add_argument("--reflection", action="store_true")
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--adapter-path", default="models/qwen25-3b-sentiment-qlora")
    parser.add_argument("--hf-mode", choices=["sft", "prompt"], default="sft")
    args = parser.parse_args()

    if args.backend == "hf":
        predictor = build_hf_predictor(args.base_model, args.adapter_path, args.prompt, args.reflection, args.hf_mode)
    else:
        predictor = build_ollama_predictor(args.ollama_model, args.ollama_url, args.prompt, args.reflection)

    demo = gr.Interface(
        fn=predictor,
        inputs=gr.Textbox(lines=5, label="中文评论"),
        outputs=[
            gr.Textbox(label="情感标签"),
            gr.Number(label="置信度"),
            gr.Textbox(label="模型原始输出"),
        ],
        title="中文评论情感分析系统",
        examples=[
            ["房间很干净，前台服务也很热情，下次还会再来。"],
            ["虽然价格便宜，但是隔音太差，晚上根本睡不好。"],
            ["外卖等了一个多小时才到，菜都凉了，体验很差。"],
        ],
    )
    demo.launch(server_name="127.0.0.1", server_port=7860)


if __name__ == "__main__":
    main()

