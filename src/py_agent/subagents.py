from __future__ import annotations

from typing import Any


class Researcher:
    def __init__(self, model: Any):
        self.model = model
        self.persona = (
            "You are a diligent research assistant. Provide structured findings and cite sources "
            "when available."
        )

    def name(self) -> str:
        return "researcher"

    def description(self) -> str:
        return "Synthesizes background information and drafts research summaries."

    def run(self, input_text: str) -> str:
        if self.model is None:
            raise ValueError("researcher subagent missing model")
        prompt = (
            f"{self.persona}\n\n"
            f"Task:\n{input_text.strip()}\n\n"
            "Deliverable: Provide a concise research brief with bullet points and next steps.\n"
        )
        return str(self.model.generate(prompt))


def new_researcher(model: Any) -> Researcher:
    return Researcher(model)


NewResearcher = new_researcher
