from typing import Literal, Optional
from pydantic import BaseModel, Field, field_validator

ALLOWED_CATEGORIES = (
    "order_cancellation",
    "shipping_delay",
    "missing_item",
    "damaged_item",
    "return_exchange",
    "refund_status",
    "payment_billing",
    "account_login",
    "product_inquiry",
    "promo_loyalty",
)

CategoryLiteral = Literal[
    "order_cancellation",
    "shipping_delay",
    "missing_item",
    "damaged_item",
    "return_exchange",
    "refund_status",
    "payment_billing",
    "account_login",
    "product_inquiry",
    "promo_loyalty",
]

FORBIDDEN_ACTION_CLAIMS = (
    "i have refunded",
    "refund has been issued",
    "i have cancelled your order",
    "order has been cancelled",
    "i have reset your password",
    "account has been unlocked",
    "charge has been reversed",
)


class TicketRequest(BaseModel):
    ticket: str = Field(..., description="Raw customer support ticket text")
    prompt_version: Literal["v1", "v2"] = Field(
        default="v2", description="Prompt version to run: v1 or v2"
    )

    @field_validator("ticket")
    @classmethod
    def validate_non_blank_ticket(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Ticket text cannot be blank or whitespace only.")
        if len(cleaned) < 5:
            raise ValueError("Ticket text is too short to classify reliably (min 5 chars).")
        if len(cleaned) > 4000:
            raise ValueError("Ticket text exceeds maximum length of 4000 characters.")
        return cleaned


class TicketResult(BaseModel):
    category: CategoryLiteral
    summary: str = Field(..., min_length=10, max_length=260)
    needs_human_review: bool = Field(
        default=True,
        description="Always True because assistant only triages and never executes actions.",
    )
    mode: Literal["mock", "live"]
    prompt_version: Literal["v1", "v2"]
    confidence_note: Optional[str] = None

    @field_validator("summary")
    @classmethod
    def validate_grounded_summary(cls, value: str) -> str:
        cleaned = " ".join(value.strip().split())
        if not cleaned:
            raise ValueError("Summary cannot be empty.")
        lowered = cleaned.lower()
        for phrase in FORBIDDEN_ACTION_CLAIMS:
            if phrase in lowered:
                raise ValueError(
                    f"Unsafe summary detected: claims completed action ('{phrase}')."
                )
        return cleaned