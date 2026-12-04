"""Single source of truth for Fravi plans, credit rules, and pricing."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class PricingPlan:
    """Single pricing tier shown in the pricing panel."""

    id: str
    name: str
    tagline: str
    price_display: str
    price_cents: int
    currency: str
    billing_period: str  # "free" | "one_time" | "monthly"
    credits: int
    max_video_seconds: int
    priority_processing: bool
    badge: str | None = None
    features: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        data = asdict(self)
        data["features"] = list(self.features)
        return data


SIGNUP_FREE_CREDITS = 3
GUEST_FREE_VIDEOS = 1
STANDARD_VIDEO_MAX_SECONDS = 60.0
PRO_VIDEO_MAX_SECONDS = 180.0

PRICING_PLANS: tuple[PricingPlan, ...] = (
    PricingPlan(
        id="free",
        name="Free",
        tagline="Try it out on ur clips",
        price_display="$0",
        price_cents=0,
        currency="usd",
        billing_period="free",
        credits=SIGNUP_FREE_CREDITS,
        max_video_seconds=60,
        priority_processing=False,
        badge=None,
        features=(
            "3 credits when you join",
            "Videos up to 60s",
            "Free filter & vibe re-picks",
        ),
    ),
    PricingPlan(
        id="pack_20",
        name="Credit pack",
        tagline="One-time top-up, never expires",
        price_display="$9",
        price_cents=900,
        currency="usd",
        billing_period="one_time",
        credits=20,
        max_video_seconds=180,
        priority_processing=False,
        badge=None,
        features=(
            "20 video credits",
            "Full-res original downloads",
            "Free re-filtering & downloads",
        ),
    ),
    PricingPlan(
        id="pro_monthly",
        name="Pro",
        tagline="For creators & daily dumps",
        price_display="$19/mo",
        price_cents=1900,
        currency="usd",
        billing_period="monthly",
        credits=100,
        max_video_seconds=180,
        priority_processing=True,
        badge="most popular",
        features=(
            "100 credits every month",
            "Longer videos up to 3 min",
            "Priority processing queue",
        ),
    ),
)

PLANS_BY_ID: dict[str, PricingPlan] = {p.id: p for p in PRICING_PLANS}


def compute_video_credit_cost(duration_seconds: float | None) -> int:
    """1 credit for <=60s, 2 credits for >60s (up to 3 min)."""
    if duration_seconds is not None and float(duration_seconds) > STANDARD_VIDEO_MAX_SECONDS:
        return 2
    return 1
