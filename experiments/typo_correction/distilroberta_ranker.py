"""DistilRoBERTa masked-LM candidate ranker.

The target is identified by character offset, so repeated occurrences of the same
word in a sentence are unambiguous. This is a token selector, not an instruction-
following sentence generator.
"""
import argparse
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


class DistilRobertaRanker:
    def __init__(self, model="distilroberta-base", device="cpu", margin=.35):
        try:
            import torch
            from transformers import AutoModelForMaskedLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("Install torch and transformers in an existing environment.") from exc
        self.torch = torch
        self.device = device
        self.margin = margin
        self.tokenizer = AutoTokenizer.from_pretrained(model, use_fast=True)
        if not self.tokenizer.is_fast or self.tokenizer.mask_token_id is None:
            raise RuntimeError("A fast tokenizer and mask token are required.")
        self.model = AutoModelForMaskedLM.from_pretrained(model).to(device).eval()

    def score(self, sentence, observed, replacement, start=None):
        torch = self.torch
        start = resolve_target_start(sentence, observed, start)
        variant = sentence[:start] + replacement + sentence[start + len(observed):]
        end = start + len(replacement)
        # Center the model window on the target. Plain right truncation would
        # silently lose words late in long sentences.
        window_left = max(0, start - 600)
        window_right = min(len(variant), end + 600)
        if window_left:
            boundary = variant.rfind(" ", 0, window_left)
            if boundary >= 0:
                window_left = boundary + 1
        if window_right < len(variant):
            boundary = variant.find(" ", window_right)
            if boundary >= 0:
                window_right = boundary
        variant = variant[window_left:window_right]
        start -= window_left
        end -= window_left
        enc = self.tokenizer(
            variant, return_tensors="pt", return_offsets_mapping=True,
            truncation=True, max_length=256
        )
        offsets = enc.pop("offset_mapping")[0].tolist()
        ids = enc["input_ids"].to(self.device)
        mask = enc.get("attention_mask")
        if mask is not None:
            mask = mask.to(self.device)
        positions = [
            i for i, (a, b) in enumerate(offsets)
            if b > a and a >= start and b <= end
        ]
        if not positions:
            return float("-inf")
        scores = []
        with torch.inference_mode():
            for pos in positions:
                masked = ids.clone()
                token_id = int(ids[0, pos].item())
                masked[0, pos] = self.tokenizer.mask_token_id
                out = self.model(input_ids=masked, attention_mask=mask)
                scores.append(float(torch.log_softmax(out.logits[0, pos], dim=-1)[token_id].item()))
        return sum(scores) / len(scores)

    def __call__(self, case):
        observed = case.get("observed", case.get("original"))
        start = resolve_target_start(case["sentence"], observed, case.get("target_start"))
        keep = self.score(case["sentence"], observed, observed, start)
        ranked = [
            (self.score(case["sentence"], observed, candidate, start), candidate)
            for candidate in case["candidates"]
        ]
        if not ranked:
            return KEEP
        candidate_score, candidate = sorted(ranked, key=lambda x: (-x[0], x[1]))[0]
        return candidate if candidate_score - keep >= self.margin else KEEP


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(HERE / "synthetic_cases.jsonl"))
    ap.add_argument("--output", default=str(HERE / "results/distilroberta.json"))
    ap.add_argument("--model", default="distilroberta-base")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--min-margin", type=float, default=.35)
    args = ap.parse_args()
    cases = load_cases(args.input)
    runner = DistilRobertaRanker(args.model, args.device, args.min_margin)
    report = evaluate(cases, runner, "masked-lm:" + args.model)
    report["method"] = "Mean subword pseudo-log-likelihood; candidate must beat KEEP by min-margin."
    report["scope_note"] = "Synthetic hand-labelled cases; model/version/configuration-specific."
    write_report(report, args.output)
    print(report["metrics"])


if __name__ == "__main__":
    main()
