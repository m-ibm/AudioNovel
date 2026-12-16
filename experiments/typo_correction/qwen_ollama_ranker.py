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



def build_allowed_choices(candidates, candidate_order="alphabetical", keep_first=False):
    """Build an explicit prompt option order; KEEP is last unless testing otherwise."""
    if candidate_order not in {"alphabetical", "reverse"}:
        raise ValueError("candidate_order must be alphabetical or reverse")
    words = sorted(set(candidates), reverse=(candidate_order == "reverse"))
    return ([KEEP] + words) if keep_first else (words + [KEEP])


class QwenOllamaRanker:
    def __init__(self, model="qwen3:1.7b", host="http://127.0.0.1:11434", timeout=90,
                 candidate_order="alphabetical", keep_first=False):
        if candidate_order not in {"alphabetical", "reverse"}:
            raise ValueError("candidate_order must be alphabetical or reverse")
        self.model = model
        self.url = host.rstrip("/") + "/api/chat"
        self.timeout = timeout
        self.candidate_order = candidate_order
        self.keep_first = keep_first

    def __call__(self, case):
        observed = case.get("observed", case.get("original"))
        start = resolve_target_start(case["sentence"], observed, case.get("target_start"))
        end = start + len(observed)
        marked = case["sentence"][:start] + "⟦" + observed + "⟧" + case["sentence"][end:]
        requested_order = case.get("allowed_choices")
        if requested_order is None:
            allowed = build_allowed_choices(
                case["candidates"], self.candidate_order, self.keep_first
            )
        else:
            # Explicit order is reserved for controlled position-sensitivity tests.
            allowed = list(requested_order)
            expected = set(case["candidates"]) | {KEEP}
            if len(allowed) != len(set(allowed)) or set(allowed) != expected:
                raise ValueError(
                    "case.allowed_choices must contain every candidate and KEEP exactly once"
                )
        payload = {
            "model": self.model, "stream": False, "format": "json", "think": False,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a careful, context-sensitive OCR proofreader. A word being "
                        "absent from a dictionary is not proof that it is a typo: books can contain "
                        "deliberate coinages, local vocabulary, names, dialect, and unusual but valid "
                        "constructions. Examine the marked token in its sentence and compare it with "
                        "the complete candidate list. The additional examples show other uses of the "
                        "same source spelling; use them to judge consistency and intended meaning. "
                        "Choose a replacement only when it clearly makes the sentence more correct "
                        "in spelling, grammar, and meaning. Choose KEEP only when none of the "
                        "candidates is a better contextual fit. The order of allowed_choices conveys "
                        "no preference or confidence. Do not rewrite any text or invent a replacement. "
                        "Return one JSON object with a single key named choice whose value is exactly "
                        "one allowed choice."
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps({
                        "sentence_with_exact_target_marked": marked,
                        "observed_word": observed,
                        "target_start_character": start,
                        "other_occurrences_of_same_source_word": case.get("other_occurrences", []),
                        "source_occurrence_count": case.get("source_occurrence_count"),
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
    ap.add_argument("--candidate-order", choices=("alphabetical", "reverse"), default="alphabetical")
    ap.add_argument("--keep-first", action="store_true", help="Put KEEP before candidate words (for order-sensitivity experiments).")
    args = ap.parse_args()
    cases = load_cases(args.input)
    runner = QwenOllamaRanker(args.model, args.host, args.timeout, args.candidate_order, args.keep_first)
    report = evaluate(cases, runner, "ollama:" + args.model)
    report["method"] = "Constrained local-model choice from supplied candidates plus KEEP; no sentence rewriting."
    report["scope_note"] = "Synthetic hand-labelled cases; model/version/configuration-specific."
    write_report(report, args.output)
    print(report["metrics"])


if __name__ == "__main__":
    main()
