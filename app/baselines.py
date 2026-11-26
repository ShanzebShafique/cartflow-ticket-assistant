import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

KEYWORD_RULES: dict[str, list[str]] = {
    "order_cancellation": ["cancel", "abort", "stop shipment", "before it leaves", "void order", "pull order"],
    "shipping_delay": ["stuck", "transit", "tracking", "delayed", "courier", "hasn't moved", "eta", "late"],
    "missing_item": ["missing", "wasn't inside", "left out", "omitted", "without the", "only two", "only 3"],
    "damaged_item": ["cracked", "leaked", "snapped", "frayed", "soaked", "shattered", "broken", "dented", "smashed", "tear"],
    "return_exchange": ["exchange", "swap", "return", "send it back", "trade", "size 10", "wrong fit"],
    "refund_status": ["refund", "money back", "reimbursement", "statement", "credited", "funds", "arn"],
    "payment_billing": ["billed twice", "card", "checkout", "invoice", "charged", "apple pay", "payment", "receipt"],
    "account_login": ["password", "locked", "two-factor", "login", "sign in", "profile", "account", "credentials"],
    "product_inquiry": ["in stock", "dishwasher", "dimensions", "compatible", "wool", "size up", "220v", "leather", "wide-fit"],
    "promo_loyalty": ["discount code", "loyalty", "points", "referral", "gift card", "coupon", "promo", "tier"],
}


class KeywordBaselineClassifier:
    """Simple lexical rule matcher counting keyword hits per category."""

    def predict(self, text: str) -> str:
        lowered = text.lower()
        scores = {cat: 0 for cat in KEYWORD_RULES}
        for category, keywords in KEYWORD_RULES.items():
            for kw in keywords:
                if kw in lowered:
                    scores[category] += 1
        best_cat = max(scores, key=scores.get)
        return best_cat if scores[best_cat] > 0 else "product_inquiry"


class TfidfSimilarityClassifier:
    """Nearest-neighbor classifier using TF-IDF vectors and cosine similarity over dev tickets."""

    def __init__(self):
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        self.dev_matrix = None
        self.dev_labels: list[str] = []
        self.dev_texts: list[str] = []

    def fit(self, dev_df: pd.DataFrame) -> None:
        self.dev_texts = dev_df["ticket"].tolist()
        self.dev_labels = dev_df["expected_category"].tolist()
        self.dev_matrix = self.vectorizer.fit_transform(self.dev_texts)

    def predict_with_neighbor(self, text: str) -> tuple[str, float, str]:
        if self.dev_matrix is None:
            raise RuntimeError("TfidfSimilarityClassifier must be fitted on development split first.")
        query_vec = self.vectorizer.transform([text])
        sims = cosine_similarity(query_vec, self.dev_matrix).flatten()
        best_idx = int(sims.argmax())
        return self.dev_labels[best_idx], float(sims[best_idx]), self.dev_texts[best_idx]

    def predict(self, text: str) -> str:
        label, _, _ = self.predict_with_neighbor(text)
        return label