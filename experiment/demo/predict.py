"""Run a board-replacement classifier using only the Python standard library."""

import argparse
import csv
import json
import math
import re
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
SYNTHETIC_MODEL = HERE / "synthetic_model.json"
ALGORITHM = "TF-IDF char (2,4), lower, sublinear, L2 + logistic"


def examples(split):
    with (HERE / "synthetic.csv").open(encoding="utf-8", newline="") as file:
        return [r for r in csv.DictReader(file) if r["split"] == split]


def load_model(path):
    model = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(model, dict) or model.get("algorithm") != ALGORITHM:
        raise ValueError("Expected a character TF-IDF board classifier.")
    features = model.get("features")
    if not isinstance(features, dict) or not features:
        raise ValueError("Missing or empty feature dictionary.")
    if not math.isfinite(model["intercept"]) or not 0 < model["threshold"] < 1:
        raise ValueError("Invalid intercept or threshold.")
    for token, (idf, weight) in features.items():
        if not (2 <= len(token) <= 4 and 0 < idf < math.inf and math.isfinite(weight)):
            raise ValueError("Invalid feature entry.")
    return model


def score(model, text):
    """Match the training vectorizer's log term frequency and L2 normalization."""
    if not text.strip():
        raise ValueError("An observation is required.")
    text = re.sub(r"\s\s+", " ", text.lower())
    counts = Counter(
        text[i : i + n] for n in (2, 3, 4) for i in range(len(text) - n + 1)
    )
    dot = squared_norm = 0.0
    for token, count in counts.items():
        item = model["features"].get(token)
        if item is None:
            continue
        idf, weight = item
        value = (1 + math.log(count)) * idf
        dot += value * weight
        squared_norm += value * value
    if not squared_norm:
        raise ValueError("No known character sequences. Check the input format.")
    logit = model["intercept"] + dot / math.sqrt(squared_norm)
    if logit >= 0:
        return 1 / (1 + math.exp(-logit))
    exp_logit = math.exp(logit)
    return exp_logit / (1 + exp_logit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, help="Local model JSON (requires --input)")
    parser.add_argument("--input", type=Path, help="One pre-decision observation, UTF-8")
    args = parser.parse_args()
    if args.model and not args.input:
        parser.error("Provide --input in the format used to train the local model.")
    try:
        model = load_model(args.model or SYNTHETIC_MODEL)
        if args.input:
            cases = [("input", args.input.read_text(encoding="utf-8-sig").rstrip("\r\n"))]
        else:
            cases = [(r["case"], r["observation"]) for r in examples("demo")]
        print("Local model" if args.model else "Synthetic demo model")
        print("1 = board replaced after initial testing. Scores are uncalibrated.")
        for name, text in cases:
            value = score(model, text)
            prediction = int(value >= model["threshold"])
            print(f"{name}: score={value:.4f}  predicted_label={prediction}")
    except (OSError, KeyError, TypeError, ValueError, OverflowError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
