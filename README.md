# CartFlow Support Ticket Classification Assistant (Module 5 Project)

An end-to-end AI support triage assistant built with **FastAPI**, **Pydantic v2**, **scikit-learn (TF-IDF)**, and **React (Vite)**. It classifies customer support tickets into **10 e-commerce categories** and generates a grounded one-sentence summary for human review without executing real-world actions.

## 1. Scenario & 10-Category Taxonomy
**Scenario:** CartFlow Commerce Support (Direct-to-Consumer E-Commerce Help Desk)

| Category | Definition | Example |
| :--- | :--- | :--- |
| `order_cancellation` | Cancel an order before shipment | *"Please cancel order #CF-8821 immediately."* |
| `shipping_delay` | Parcel delayed in transit or stalled tracking | *"My package hasn't moved from the Lahore hub in 5 days."* |
| `missing_item` | Delivered package missing items or parts | *"I ordered a 3-piece bundle but only two items arrived."* |
| `damaged_item` | Product arrived broken, torn, or defective | *"The ceramic mug arrived shattered into pieces."* |
| `return_exchange` | Return an unwanted item or exchange size/color | *"The medium jacket is too tight; how do I exchange it?"* |
| `refund_status` | Inquiry about approved/pending refund timeline | *"I returned my shoes 10 days ago; where is my refund?"* |
| `payment_billing` | Checkout failure, double charge, or invoice request | *"My card was charged twice for order #CF-9012."* |
| `account_login` | Password reset, locked account, 2FA, or profile settings | *"I'm not receiving the password reset email."* |
| `product_inquiry` | Pre-purchase sizing, material, or restock question | *"When will the olive green backpack be restocked?"* |
| `promo_loyalty` | Loyalty points, gift cards, promo codes, or referrals | *"My 500 reward points disappeared."* |

## 2. Dataset & Splits (`data/tickets.csv`)
- **Total Records:** 100 fictional, anonymized tickets (10 per category, zero class imbalance).
- **Development Split (`80` rows):** 8 tickets per category used to fit the TF-IDF vectorizer and design prompts.
- **Evaluation Split (`20` rows):** 2 held-out tickets per category containing cross-category distractors; labels were frozen prior to evaluation.

## 3. Inference Mode (Mock vs. Live)
- **Default (`MOCK` mode):** Runs deterministic fixture rules (`ASSISTANT_MODE=mock`) when no `OPENAI_API_KEY` is configured, allowing reproducible offline testing and failure simulation (`__SIMULATE_BAD_OUTPUT__`, `__SIMULATE_BACKEND_DOWN__`). All mock metrics are explicitly labeled as fixture results.
- **Live LLM mode:** Set `OPENAI_API_KEY` (and optional `LLM_MODEL`, default `gpt-4o-mini`) to run live structured JSON inference.

## 4. Prompt Engineering (`v1` vs `v2`)
- **Prompt `v1`:** Minimal zero-shot classification listing only category names; susceptible to boundary confusion (e.g., classifying pre-shipment cancellation mentioning "refund" as `refund_status`).
- **Prompt `v2`:** Adds explicit category boundary rules, negative disambiguation rules, `<ticket_content>` XML isolation against prompt injection, and strict factual summary rules forbidding claims of completed actions.

## 5. Baselines, Evaluation & Failure Analysis
Run `python eval/evaluate.py` to reproduce the evaluation table and 10x10 confusion matrix on the 20 held-out `eval` tickets:
- **Keyword Rule Baseline:** Counts substring matches; fails on unseen phrasing (*"hasn't budged"*) and splits ties poorly on distractor keywords.
- **TF-IDF Cosine Similarity:** Fits unigram/bigram TF-IDF on the 80 `development` tickets; fails when domain-specific terms (*"ARN reference"*, *"MagSafe"*) lack overlap in the small reference set.
- **Limitations:** Assistant suggests triage metadata only (`needs_human_review: true`) and never executes refunds, cancellations, or account updates.

## 6. Setup & Run Instructions
```powershell
# Backend setup
python -m venv .venv
.venv\Scripts\activate
pip install fastapi uvicorn pydantic pandas scikit-learn pytest httpx openai python-dotenv

# Run evaluation & tests
python eval/evaluate.py
pytest -v

# Start FastAPI backend (Terminal 1)
uvicorn app.api:app --reload --port 8000

# Start React frontend (Terminal 2)
cd frontend
npm install
npm run dev