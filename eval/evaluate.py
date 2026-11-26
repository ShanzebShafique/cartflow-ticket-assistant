import os
import sys
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.baselines import KeywordBaselineClassifier, TfidfSimilarityClassifier
from app.schemas import ALLOWED_CATEGORIES, TicketRequest
from app.service import TicketAssistantService


def run_evaluation():
    df = pd.read_csv("data/tickets.csv")
    dev_df = df[df["split"] == "development"].reset_index(drop=True)
    eval_df = df[df["split"] == "eval"].reset_index(drop=True)

    print(f"Loaded dataset: {len(df)} total | {len(dev_df)} development | {len(eval_df)} eval\n")

    # 1. Keyword Baseline
    kw_model = KeywordBaselineClassifier()
    kw_preds = [kw_model.predict(t) for t in eval_df["ticket"]]

    # 2. TF-IDF Cosine Similarity (fitted strictly on 80 dev rows)
    tfidf_model = TfidfSimilarityClassifier()
    tfidf_model.fit(dev_df)
    tfidf_preds = [tfidf_model.predict(t) for t in eval_df["ticket"]]

    # 3. Assistant Service (Prompt v1 vs Prompt v2)
    service = TicketAssistantService()
    v1_preds = [
        service.analyze(TicketRequest(ticket=t, prompt_version="v1")).category
        for t in eval_df["ticket"]
    ]
    v2_results = [
        service.analyze(TicketRequest(ticket=t, prompt_version="v2"))
        for t in eval_df["ticket"]
    ]
    v2_preds = [r.category for r in v2_results]

    y_true = eval_df["expected_category"].tolist()
    mode_label = f"MODE={service.mode.upper()} (fixture)" if service.mode == "mock" else "MODE=LIVE LLM"

    print(f"=== EVALUATION SUMMARY ON 20 HELD-OUT TICKETS [{mode_label}] ===")
    results_summary = pd.DataFrame(
        {
            "Method": [
                "1. Keyword Rule Baseline",
                "2. TF-IDF Cosine Similarity",
                f"3. Prompt v1 ({service.mode})",
                f"4. Prompt v2 ({service.mode})",
            ],
            "Correct / 20": [
                sum(p == y for p, y in zip(kw_preds, y_true)),
                sum(p == y for p, y in zip(tfidf_preds, y_true)),
                sum(p == y for p, y in zip(v1_preds, y_true)),
                sum(p == y for p, y in zip(v2_preds, y_true)),
            ],
            "Accuracy": [
                f"{accuracy_score(y_true, kw_preds):.0%}",
                f"{accuracy_score(y_true, tfidf_preds):.0%}",
                f"{accuracy_score(y_true, v1_preds):.0%}",
                f"{accuracy_score(y_true, v2_preds):.0%}",
            ],
        }
    )
    print(results_summary.to_string(index=False))

    print("\n=== 10-CATEGORY CONFUSION MATRIX (Prompt v2) ===")
    cm = confusion_matrix(y_true, v2_preds, labels=list(ALLOWED_CATEGORIES))
    cm_df = pd.DataFrame(cm, index=ALLOWED_CATEGORIES, columns=ALLOWED_CATEGORIES)
    print(cm_df.to_string())

    print("\n=== PER-TICKET COMPARISON & GROUNDING CHECK (EVAL SET) ===")
    eval_report = pd.DataFrame(
        {
            "id": eval_df["id"],
            "expected": y_true,
            "keyword": kw_preds,
            "tfidf": tfidf_preds,
            "v1": v1_preds,
            "v2": v2_preds,
            "v2_summary": [r.summary for r in v2_results],
        }
    )
    print(eval_report.to_string(index=False))


if __name__ == "__main__":
    run_evaluation()