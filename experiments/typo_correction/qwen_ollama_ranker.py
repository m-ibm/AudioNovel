"""Constrained local Qwen3 word selector through Ollama."""
import argparse
import json
import re
import urllib.error
import urllib.request
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from benchmark import KEEP, load_cases, evaluate, write_report


def resolve_target_start(sentence, observed, start=None):
    if start is None:
        first = sentence.find(observed)
        if first < 0 or sentence.find(observed, first + len(observed)) >= 0:
            raise ValueError("target_start is required when the target is absent or occurs more than once")
        return first
    if not isinstance(start, int) or start < 0 or sentence[start:start + len(observed)] != observed:
        raise ValueError("target_start does not identify the supplied observed word")
    return start


def parse_choice(content, allowed):
    match = re.search(r"\{.*?\}", content or "", re.S)
    if not match:
        return KEEP
    try:
        choice = json.loads(match.group(0)).get("choice")
    except (json.JSONDecodeError, AttributeError):
        return KEEP
    return choice if choice in allowed else KEEP


class QwenOllamaRanker:
    def __init__(self, model="qwen3:1.7b", host="http://127.0.0.1:11434", timeout=90):
        self.model = model
        self.url = host.rstrip("/") + "/api/chat"
        self.timeout = timeout

    def __call__(self, case):
        observed = case.get("observed", case.get("original"))
        start = resolve_target_start(case["sentence"], observed, case.get("target_start"))
        end = start + len(observed)
        marked = case["sentence"][:start] + "⟦" + observed + "⟧" + case["sentence"][end:]
        allowed = [KEEP] + list(case["candidates"])
        payload = {
            "model": self.model, "stream": False, "format": "json", "think": False,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a conservative OCR proofreader. Decide only whether the "
                        "marked token is an obvious non-word typo. Choose exactly one item "
                        "from allowed_choices, or KEEP. Do not rewrite any text. Use the "
                        "sentence context, but never invent a name or a replacement. Return a JSON object "
                        "with one key named choice whose value is exactly one allowed choice."
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps({
                        "sentence_with_exact_target_marked": marked,
                        "observed_word": observed,
                        "target_start_character": start,
                        "allowed_choices": allowed,
                    }, ensure_ascii=False),
                },
            ],
            "options": {"temperature": 0, "num_predict": 80},
        }
        request = urllib.request.Request(
            self.url, data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST"
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                data = json.loads(response.read())
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Ollama request failed for {case.get('id', start)}: {exc}") from exc
        return parse_choice(data.get("message", {}).get("content", ""), allowed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(HERE / "synthetic_cases.jsonl"))
    ap.add_argument("--output", default=str(HERE / "results/qwen3_1.7b.json"))
    ap.add_argument("--model", default="qwen3:1.7b")
    ap.add_argument("--host", default="http://127.0.0.1:11434")
    ap.add_argument("--timeout", type=int, default=90)
    args = ap.parse_args()
    cases = load_cases(args.input)
    runner = QwenOllamaRanker(args.model, args.host, args.timeout)
    report = evaluate(cases, runner, "ollama:" + args.model)
    report["method"] = "Constrained local-model choice from supplied candidates plus KEEP; no sentence rewriting."
    report["scope_note"] = "Synthetic hand-labelled cases; model/version/configuration-specific."
    write_report(report, args.output)
    print(report["metrics"])


if __name__ == "__main__":
    main()
