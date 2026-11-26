import json
import os
import re
from typing import Literal, Optional
from pydantic import ValidationError

from app.prompts import build_prompt_v1, build_prompt_v2
from app.schemas import TicketRequest, TicketResult


class BackendUnavailableError(Exception):
    """Raised when the upstream LLM provider or service is unreachable."""


class InvalidModelOutputError(Exception):
    """Raised when the model returns malformed JSON or violates schema constraints."""


class TicketAssistantService:
    def __init__(self, mode: Optional[Literal["mock", "live"]] = None):
        env_mode = os.getenv("ASSISTANT_MODE", "").lower()
        if mode in ("mock", "live"):
            self.mode: Literal["mock", "live"] = mode
        elif env_mode in ("mock", "live"):
            self.mode = env_mode  # type: ignore
        else:
            self.mode = "live" if os.getenv("OPENAI_API_KEY") else "mock"

    def analyze(self, request: TicketRequest) -> TicketResult:
        # Controlled failure hooks for deterministic testing & classroom demo
        if "__SIMULATE_BACKEND_DOWN__" in request.ticket:
            raise BackendUnavailableError("Simulated upstream LLM service timeout (503).")
        if "__SIMULATE_BAD_OUTPUT__" in request.ticket:
            raw_output = '{"category": "unknown_bucket", "summary": "I have refunded your card."}'
            return self._parse_and_validate(raw_output, request.prompt_version)

        system_prompt, user_prompt = (
            build_prompt_v1(request.ticket)
            if request.prompt_version == "v1"
            else build_prompt_v2(request.ticket)
        )

        if self.mode == "mock":
            raw_output = self._run_deterministic_mock(request.ticket, request.prompt_version)
        else:
            raw_output = self._run_live_llm(system_prompt, user_prompt)

        return self._parse_and_validate(raw_output, request.prompt_version)

    def _parse_and_validate(
        self, raw_json_str: str, prompt_version: Literal["v1", "v2"]
    ) -> TicketResult:
        try:
            payload = json.loads(raw_json_str)
        except json.JSONDecodeError as exc:
            raise InvalidModelOutputError(f"Model output is not valid JSON: {exc}") from exc

        try:
            return TicketResult(
                category=payload.get("category"),
                summary=payload.get("summary", ""),
                needs_human_review=True,
                mode=self.mode,
                prompt_version=prompt_version,
                confidence_note=(
                    "Deterministic mock fixture output"
                    if self.mode == "mock"
                    else "Live LLM structured output"
                ),
            )
        except ValidationError as exc:
            raise InvalidModelOutputError(f"Model output failed Pydantic validation: {exc}") from exc

    def _extract_order_id(self, text: str) -> str:
        match = re.search(r"#CF-\d+", text, re.IGNORECASE)
        return f" for order {match.group(0).upper()}" if match else ""

    def _run_deterministic_mock(self, ticket: str, version: Literal["v1", "v2"]) -> str:
        """
        Deterministic mock fixture simulating v1 (naive keyword/first-match) vs
        v2 (context-aware disambiguation + grounded summary).
        """
        t = ticket.lower()
        order_ref = self._extract_order_id(ticket)

        # Simulate realistic v1 errors on tricky distractor tickets
        if version == "v1":
            if "refund" in t and "cancel" in t:
                category = "refund_status"  # v1 distractor mistake
            elif "smashed" in t or "tear" in t:
                category = "return_exchange" if "replacement" in t else "damaged_item"
            elif "sign-in" in t and "order status" in t:
                category = "shipping_delay"  # v1 distractor mistake
            elif "gift card" in t and "points" in t:
                category = "payment_billing"  # v1 distractor mistake
            else:
                category = self._classify_v2_rules(t)
            summary = f"Customer reported an issue{order_ref} regarding {category.replace('_', ' ')}."
            return json.dumps({"category": category, "summary": summary})

        # v2 disambiguated classification + factual grounded summary
        category = self._classify_v2_rules(t)
        summary = self._build_grounded_summary(ticket, category, order_ref)
        return json.dumps({"category": category, "summary": summary})

    def _classify_v2_rules(self, t: str) -> str:
        if any(w in t for w in ["cancel", "abort", "stop shipment", "before it leaves", "void order", "pull order"]):
            return "order_cancellation"
        if any(w in t for w in ["sign-in", "password", "locked", "two-factor", "login", "profile", "default shipping address", "merge my two"]):
            return "account_login"
        if any(w in t for w in ["missing", "wasn't inside", "left out", "omitted", "without the", "only two", "only 3", "part 1"]):
            return "missing_item"
        if any(w in t for w in ["cracked", "leaked", "snapped", "frayed", "soaked", "shattered", "broken", "dented", "smashed", "tear"]):
            return "damaged_item"
        if any(w in t for w in ["refund", "money back", "reimbursement", "statement", "credited", "funds", "arn"]):
            return "refund_status"
        if any(w in t for w in ["exchange", "swap", "return", "send it back", "trade", "wrong fit"]):
            return "return_exchange"
        if any(w in t for w in ["billed twice", "card", "checkout", "invoice", "charged", "apple pay", "payment", "receipt"]):
            return "payment_billing"
        if any(w in t for w in ["discount code", "loyalty", "points", "referral", "gift card", "coupon", "promo", "tier"]):
            return "promo_loyalty"
        if any(w in t for w in ["stuck", "transit", "tracking", "delayed", "courier", "hasn't moved", "eta", "budged", "depot"]):
            return "shipping_delay"
        return "product_inquiry"

    def _build_grounded_summary(self, ticket: str, category: str, order_ref: str) -> str:
        templates = {
            "order_cancellation": f"Customer requests pre-shipment cancellation{order_ref} and requires agent confirmation.",
            "shipping_delay": f"Customer reports a transit delay or stalled tracking{order_ref} past the expected delivery window.",
            "missing_item": f"Customer reports that one or more ordered items or components were missing from the delivered parcel{order_ref}.",
            "damaged_item": f"Customer reports receiving a physically damaged or defective product{order_ref}.",
            "return_exchange": f"Customer requests return instructions or a size/color exchange{order_ref}.",
            "refund_status": f"Customer is inquiring about the processing status or amount of a pending refund{order_ref}.",
            "payment_billing": f"Customer reports a payment processing failure, duplicate charge, or billing document request{order_ref}.",
            "account_login": "Customer is experiencing account authentication, password reset, or profile settings issues.",
            "product_inquiry": "Customer is asking a pre-purchase question regarding product specifications, sizing, or restock availability.",
            "promo_loyalty": "Customer needs assistance with a promo code, gift card balance, or loyalty reward points.",
        }
        return templates[category]

    def _run_live_llm(self, system_prompt: str, user_prompt: str) -> str:
        try:
            from openai import OpenAI

            client = OpenAI(
                api_key=os.getenv("OPENAI_API_KEY"),
                base_url=os.getenv("OPENAI_BASE_URL") or None,
                timeout=15.0,
            )
            model_name = os.getenv("LLM_MODEL", "gpt-4o-mini")
            response = client.chat.completions.create(
                model=model_name,
                temperature=0.0,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            )
            content = response.choices[0].message.content
            if not content:
                raise InvalidModelOutputError("LLM returned an empty response body.")
            return content
        except InvalidModelOutputError:
            raise
        except Exception as exc:
            raise BackendUnavailableError(f"Upstream LLM call failed: {exc}") from exc