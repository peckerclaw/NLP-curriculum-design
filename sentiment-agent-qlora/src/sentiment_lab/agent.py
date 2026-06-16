"""Simple classifier/reflection agent used for the course demo."""

from __future__ import annotations

import json

from .ollama_client import OllamaClient
from .parsing import parse_prediction
from .prompts import REFLECTION_PROMPT, build_prompt


class SentimentAgent:
    """Prompt-based sentiment classifier with optional reflection."""

    def __init__(
        self,
        client: OllamaClient,
        prompt_name: str = "p3_few_shot",
        reflection_threshold: float = 0.7,
        reflection_on_markers: bool = True,
    ):
        self.client = client
        self.prompt_name = prompt_name
        self.reflection_threshold = reflection_threshold
        self.reflection_on_markers = reflection_on_markers
        self.markers = ("但是", "但", "不过", "然而", "只是", "就是", "一般", "还行", "凑合", "再也不")

    def classify_once(self, text: str) -> dict:
        raw = self.client.generate(build_prompt(self.prompt_name, text))
        parsed = parse_prediction(raw)
        parsed["used_reflection"] = False
        return parsed

    def should_reflect(self, text: str, pred: dict) -> bool:
        if pred.get("label") is None:
            return True
        if float(pred.get("confidence") or 0.0) < self.reflection_threshold:
            return True
        return self.reflection_on_markers and any(marker in text for marker in self.markers)

    def classify(self, text: str, use_reflection: bool = True) -> dict:
        pred = self.classify_once(text)
        if not use_reflection or not self.should_reflect(text, pred):
            return pred

        initial = json.dumps(
            {"label": pred.get("label"), "confidence": pred.get("confidence", 0.0)},
            ensure_ascii=False,
        )
        raw = self.client.generate(REFLECTION_PROMPT.format(text=text, initial_result=initial))
        reflected = parse_prediction(raw)
        reflected["before_reflection"] = pred
        reflected["used_reflection"] = True
        return reflected

