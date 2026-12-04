"""Pricing plans, credit ledger, checkout, customer portal, and verified idempotent webhooks."""

from __future__ import annotations

import os
import uuid
from pydantic import BaseModel, Field
from fastapi import APIRouter, HTTPException, Request, status

from services.billing import (
    PLANS_BY_ID,
    PRICING_PLANS,
    get_payment_provider,
    get_user_with_balance,
    grant_dev_credits,
    list_credit_transactions,
    list_purchases,
    record_purchase_and_add_credits_idempotent,
    resolve_actor,
    update_subscription_state,
)

router = APIRouter(prefix="/api/billing", tags=["billing"])


class CheckoutRequest(BaseModel):
    plan_id: str = Field(..., min_length=1, max_length=64)
    success_url: str = Field(default="http://localhost:5173/?checkout=success")
    cancel_url: str = Field(default="http://localhost:5173/?checkout=cancelled")


class TestCheckoutConfirmRequest(BaseModel):
    session_id: str = Field(..., min_length=4, max_length=120)
    plan_id: str = Field(..., min_length=1, max_length=64)


@router.get("/plans")
async def get_pricing_plans() -> dict:
    """Return the single source-of-truth pricing tiers."""
    return {
        "provider": get_payment_provider().name,
        "test_mode": not os.environ.get("STRIPE_SECRET_KEY", "").startswith("sk_live_"),
        "plans": [p.to_dict() for p in PRICING_PLANS],
    }


@router.get("/summary")
async def get_billing_summary(request: Request) -> dict:
    """Return user's current credits, transaction ledger, and purchase history."""
    actor = resolve_actor(request, require_actor=True)
    if actor.user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Sign in to view your credits and purchases.",
        )
    uid = actor.user["id"]
    fresh_user = get_user_with_balance(uid) or actor.user
    return {
        "credits": fresh_user["credits"],
        "plan_tier": fresh_user.get("plan_tier", "free"),
        "subscription_status": fresh_user.get("subscription_status", "inactive"),
        "transactions": list_credit_transactions(uid),
        "purchases": list_purchases(uid),
    }


@router.post("/checkout")
async def create_checkout(request: Request, payload: CheckoutRequest) -> dict:
    """Create a hosted Stripe (or Razorpay) checkout session for the selected plan."""
    actor = resolve_actor(request, require_actor=True)
    if actor.user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Sign in first to buy credits or upgrade.",
        )
    plan = PLANS_BY_ID.get(payload.plan_id)
    if plan is None or plan.price_cents <= 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Please pick a valid paid plan.",
        )

    provider = get_payment_provider()
    try:
        res = provider.create_checkout_session(
            user=actor.user,
            plan=plan,
            success_url=payload.success_url,
            cancel_url=payload.cancel_url,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Payment checkout is temporarily unavailable — please try again in a moment.",
        ) from exc

    return {
        "provider": res.provider,
        "session_id": res.session_id,
        "checkout_url": res.checkout_url,
        "test_mode": res.test_mode,
    }


@router.post("/test-checkout/confirm")
async def confirm_test_mode_checkout(request: Request, payload: TestCheckoutConfirmRequest) -> dict:
    """Test-mode helper that simulates the provider webhook ONLY when not in live Stripe mode."""
    if os.environ.get("STRIPE_SECRET_KEY", "").startswith("sk_live_"):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Disabled in live mode.")
    actor = resolve_actor(request, require_actor=True)
    if actor.user is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Sign in required.")
    plan = PLANS_BY_ID.get(payload.plan_id)
    if plan is None or plan.price_cents <= 0:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid plan.")

    applied, new_bal = record_purchase_and_add_credits_idempotent(
        user_id=actor.user["id"],
        provider="stripe_test",
        provider_event_id=f"test_evt_{payload.session_id}",
        plan_id=plan.id,
        credits_added=plan.credits,
        amount_cents=plan.price_cents,
        currency=plan.currency,
        new_plan_tier="pro" if plan.billing_period == "monthly" else None,
        subscription_status="active" if plan.billing_period == "monthly" else None,
    )
    return {
        "applied": applied,
        "credits": new_bal,
        "credits_added": plan.credits,
        "message": f"u got {plan.credits} credits ⚡",
    }


@router.post("/portal")
async def create_customer_portal(request: Request) -> dict:
    """Create a Stripe Customer Portal link for managing/cancelling Pro subscriptions."""
    actor = resolve_actor(request, require_actor=True)
    if actor.user is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Sign in required.")
    provider = get_payment_provider()
    portal_url = provider.create_portal_session(
        customer_id=str(actor.user.get("stripe_customer_id") or ""),
        return_url=str(request.headers.get("origin") or "http://localhost:5173/"),
    )
    return {"portal_url": portal_url}


@router.post("/webhook")
async def handle_payment_webhook(request: Request) -> dict:
    """Verify provider webhook signature and idempotently apply credits/subscription updates."""
    raw_body = await request.body()
    provider = get_payment_provider()
    sig = (
        request.headers.get("stripe-signature")
        or request.headers.get("x-razorpay-signature")
    )

    try:
        event = provider.verify_and_parse_webhook(
            payload_bytes=raw_body,
            signature_header=sig,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    if event.event_type in {"checkout.session.completed", "invoice.paid", "payment.captured"}:
        if not event.user_id:
            return {"received": True, "ignored": "missing_user_id"}
        plan_tier = "pro" if event.plan_id == "pro_monthly" else None
        sub_status = "active" if (event.subscription_id or event.plan_id == "pro_monthly") else None
        applied, new_bal = record_purchase_and_add_credits_idempotent(
            user_id=event.user_id,
            provider=event.provider,
            provider_event_id=event.event_id,
            plan_id=event.plan_id or "pack_20",
            credits_added=event.credits_to_add,
            amount_cents=event.amount_cents,
            currency=event.currency,
            stripe_customer_id=event.stripe_customer_id,
            subscription_id=event.subscription_id,
            subscription_status=sub_status,
            new_plan_tier=plan_tier,
        )
        return {"received": True, "applied": applied, "credits": new_bal}

    if event.event_type in {"customer.subscription.deleted", "invoice.payment_failed"}:
        downgrade = event.event_type == "customer.subscription.deleted"
        update_subscription_state(
            stripe_customer_id=event.stripe_customer_id,
            subscription_id=event.subscription_id,
            status_val="cancelled" if downgrade else "past_due",
            downgrade_to_free=downgrade,
        )
        return {"received": True, "subscription_updated": True}

    return {"received": True, "event_type": event.event_type}


@router.post("/dev-grant")
async def dev_grant_credits(request: Request) -> dict:
    """Hidden ?dev=1 + FRAVI_DEV_MODE=1 endpoint to grant 50 test credits for live demos."""
    if os.environ.get("FRAVI_DEV_MODE", "0") != "1":
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Dev grant disabled.")
    actor = resolve_actor(request, require_actor=True)
    if actor.user is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Sign in first.")
    new_bal = grant_dev_credits(actor.user["id"], amount=50)
    return {"credits": new_bal, "message": "granted 50 dev credits ⚡"}
