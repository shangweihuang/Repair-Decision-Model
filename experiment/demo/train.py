"""Fit and export a small classifier from the fictional examples in synthetic.csv."""

import json
import math

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from predict import ALGORITHM, SYNTHETIC_MODEL, examples, score


def fit(observations, labels):
    """The vocabulary and document frequencies are fitted on training cases only."""
    vectorizer = TfidfVectorizer(
        analyzer="char", ngram_range=(2, 4), min_df=2, sublinear_tf=True
    )
    matrix = vectorizer.fit_transform(observations)
    classifier = LogisticRegression(
        solver="liblinear", C=1.0, class_weight="balanced", max_iter=1000, random_state=42
    )
    classifier.fit(matrix, labels)
    if classifier.classes_.tolist() != [0, 1]:
        raise ValueError("Expected the two labels 0 and 1.")
    if max(classifier.n_iter_) >= classifier.max_iter:
        raise RuntimeError("Training did not converge.")
    return vectorizer, classifier


def export_model(vectorizer, classifier):
    features = {
        token: [float(idf), float(weight)]
        for token, idf, weight in zip(
            vectorizer.get_feature_names_out(),
            vectorizer.idf_,
            classifier.coef_[0],
            strict=True,
        )
    }
    return {
        "algorithm": ALGORITHM,
        "threshold": 0.5,
        "intercept": float(classifier.intercept_[0]),
        "features": features,
    }


def main():
    rows = examples("train")
    demo = examples("demo")
    x = [r["observation"] for r in rows]
    if not demo or set(x).intersection(r["observation"] for r in demo):
        raise ValueError("Expected separate training and demo observations.")
    vec, clf = fit(x, [int(r["label"]) for r in rows])
    model = export_model(vec, clf)
    model["provenance"] = "Fictional examples in synthetic.csv only"
    checks = x + [r["observation"] for r in demo]
    reference = clf.predict_proba(vec.transform(checks))[:, 1]
    for text, value in zip(checks, reference, strict=True):
        if not math.isclose(score(model, text), value, abs_tol=1e-10, rel_tol=0):
            raise RuntimeError("Standalone scoring differs from scikit-learn.")
    SYNTHETIC_MODEL.write_text(
        json.dumps(model, ensure_ascii=True, separators=(",", ":")) + "\n",
        encoding="utf-8", newline="\n",
    )
    print(f"Trained on {len(x)} synthetic examples. Verified {len(checks)} scores.")
    print(f"Saved {len(model['features'])} features to {SYNTHETIC_MODEL.name}.")


if __name__ == "__main__":
    main()
