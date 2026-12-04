"""Swappable payment provider interface (Stripe default in TEST MODE + Razorpay adapter)."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import time
import urllib.parse
import urllib.request
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from .pricing import PLANS_BY_ID, PricingPlan


@dataclass(frozen=True)
class CheckoutSessionResult:
    provider: str
    session_id: str
    checkout_url: str
    test_mode: bool


@dataclass(frozen=True)
class WebhookEventResult:
    provider: str
    event_id: str
    event_type: str
    user_id: str | None
    plan_id: str | None
    credits_to_add: int
    amount_cents: int
    currency: str
    stripe_customer_id: str | None = None
    subscription_id: str | None = None


class PaymentProvider(ABC):
    """Abstract payment provider so Stripe and Razorpay are swappable behind one interface."""

    name: str

    @abstractmethod
    def create_checkout_session(
        self,
        *,
        user: dict[str, Any],
        plan: PricingPlan,
        success_url: str,
        cancel_url: str,
    ) -> CheckoutSessionResult:
        ...

    @abstractmethod
    def create_portal_session(self, *, customer_id: str, return_url: str) -> str:
        ...

    @abstractmethod
    def verify_and_parse_webhook(
        self,
        *,
        payload_bytes: bytes,
        signature_header: str | None,
    ) -> WebhookEventResult:
        ...


def sign_stripe_webhook_payload(payload_bytes: bytes, secret: str, timestamp: int | None = None) -> str:
    """Create a Stripe-compatible `t=...,v1=...` signature header."""
    ts = int(timestamp or time.time())
    signed = f"{ts}.".encode("utf-8") + payload_bytes
    sig = hmac.new(secret.encode("utf-8"), signed, hashlib.sha256).hexdigest()
    return f"t={ts},v1={sig}"


def verify_stripe_signature(payload_bytes: bytes, sig_header: str | None, secret: str) -> bool:
    if not sig_header or not secret:
        return False
    parts = {}
    for item in sig_header.split(","):
        if "=" in item:
            k, v = item.split("=", 1)
            parts[k.strip()] = v.strip()
    ts = parts.get("t")
    v1 = parts.get("v1")
    if not ts or not v1:
        return False
    signed = f"{ts}.".encode("utf-8") + payload_bytes
    expected = hmac.new(secret.encode("utf-8"), signed, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, v1)


class StripePaymentProvider(PaymentProvider):
    """Stripe Checkout & Webhook provider running in TEST MODE by default."""

    name = "stripe"

    def _secret_key(self) -> str:
        return os.environ.get("STRIPE_SECRET_KEY", "sk_test_fravi_placeholder")

    def _webhook_secret(self) -> str:
        return os.environ.get("STRIPE_WEBHOOK_SECRET", "whsec_fravi_test_secret")

    def is_live_stripe_configured(self) -> bool:
        key = self._secret_key()
        return (
            key.startswith("sk_test_") or key.startswith("sk_live_")
        ) and "placeholder" not in key and "mock" not in key

    def create_checkout_session(
        self,
        *,
        user: dict[str, Any],
        plan: PricingPlan,
        success_url: str,
        cancel_url: str,
    ) -> CheckoutSessionResult:
        session_id = f"cs_test_{uuid.uuid4().hex[:18]}"
        if not self.is_live_stripe_configured():
            # Local test-mode checkout redirect (simulates hosted Stripe Checkout cleanly)
            sep = "&" if "?" in success_url else "?"
            url = (
                f"{success_url}{sep}checkout=test_confirm&session_id={session_id}"
                f"&plan_id={plan.id}&credits={plan.credits}"
            )
            return CheckoutSessionResult(
                provider=self.name,
                session_id=session_id,
                checkout_url=url,
                test_mode=True,
            )

        mode = "subscription" if plan.billing_period == "monthly" else "payment"
        form_data: dict[str, str] = {
            "mode": mode,
            "success_url": success_url,
            "cancel_url": cancel_url,
            "customer_email": user["email"],
            "client_reference_id": user["id"],
            "metadata[user_id]": user["id"],
            "metadata[plan_id]": plan.id,
            "metadata[credits]": str(plan.credits),
            "line_items[0][price_data][currency]": plan.currency,
            "line_items[0][price_data][unit_amount]": str(plan.price_cents),
            "line_items[0][price_data][product_data][name]": f"Fravi {plan.name} ({plan.credits} credits)",
            "line_items[0][quantity]": "1",
        }
        if mode == "subscription":
            form_data["line_items[0][price_data][recurring][interval]"] = "month"

        req = urllib.request.Request(
            "https://api.stripe.com/v1/checkout/sessions",
            data=urllib.parse.urlencode(form_data).encode("utf-8"),
            headers={"Authorization": f"Bearer {self._secret_key()}"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return CheckoutSessionResult(
            provider=self.name,
            session_id=data["id"],
            checkout_url=data["url"],
            test_mode=self._secret_key().startswith("sk_test_"),
        )

    def create_portal_session(self, *, customer_id: str, return_url: str) -> str:
        if not self.is_live_stripe_configured() or not customer_id:
            sep = "&" if "?" in return_url else "?"
            return f"{return_url}{sep}portal=test_mode"

        req = urllib.request.Request(
            "https://api.stripe.com/v1/billing_portal/sessions",
            data=urllib.parse.urlencode({"customer": customer_id, "return_url": return_url}).encode("utf-8"),
            headers={"Authorization": f"Bearer {self._secret_key()}"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return str(data["url"])

    def verify_and_parse_webhook(
        self,
        *,
        payload_bytes: bytes,
        signature_header: str | None,
    ) -> WebhookEventResult:
        if not verify_stripe_signature(payload_bytes, signature_header, self._webhook_secret()):
            raise ValueError("Invalid Stripe webhook signature.")

        event = json.loads(payload_bytes.decode("utf-8"))
        event_id = str(event.get("id") or f"evt_{uuid.uuid4().hex[:12]}")
        event_type = str(event.get("type") or "")
        obj = (event.get("data") or {}).get("object") or {}
        meta = obj.get("metadata") or {}

        plan_id = meta.get("plan_id")
        plan = PLANS_BY_ID.get(plan_id) if plan_id else None
        credits_to_add = int(meta.get("credits") or (plan.credits if plan else 0))

        return WebhookEventResult(
            provider=self.name,
            event_id=event_id,
            event_type=event_type,
            user_id=meta.get("user_id") or obj.get("client_reference_id"),
            plan_id=plan_id,
            credits_to_add=credits_to_add,
            amount_cents=int(obj.get("amount_total") or obj.get("amount_paid") or (plan.price_cents if plan else 0)),
            currency=str(obj.get("currency") or "usd"),
            stripe_customer_id=obj.get("customer"),
            subscription_id=obj.get("subscription") or (obj.get("id") if "subscription" in event_type else None),
        )


class RazorpayPaymentProvider(PaymentProvider):
    """Swappable Razorpay adapter stub using the same PaymentProvider interface."""

    name = "razorpay"

    def create_checkout_session(
        self,
        *,
        user: dict[str, Any],
        plan: PricingPlan,
        success_url: str,
        cancel_url: str,
    ) -> CheckoutSessionResult:
        session_id = f"rzp_test_{uuid.uuid4().hex[:16]}"
        sep = "&" if "?" in success_url else "?"
        return CheckoutSessionResult(
            provider=self.name,
            session_id=session_id,
            checkout_url=f"{success_url}{sep}checkout=test_confirm&session_id={session_id}&plan_id={plan.id}&credits={plan.credits}",
            test_mode=True,
        )

    def create_portal_session(self, *, customer_id: str, return_url: str) -> str:
        return return_url

    def verify_and_parse_webhook(
        self,
        *,
        payload_bytes: bytes,
        signature_header: str | None,
    ) -> WebhookEventResult:
        secret = os.environ.get("RAZORPAY_WEBHOOK_SECRET", "rzp_test_webhook_secret")
        if not signature_header:
            raise ValueError("Missing Razorpay signature header.")
        expected = hmac.new(secret.encode("utf-8"), payload_bytes, hashlib.sha256).hexdigest()
        if not hmac.compare_digest(expected, signature_header.strip()):
            raise ValueError("Invalid Razorpay webhook signature.")
        data = json.loads(payload_bytes.decode("utf-8"))
        notes = data.get("notes") or {}
        plan_id = notes.get("plan_id")
        plan = PLANS_BY_ID.get(plan_id) if plan_id else None
        return WebhookEventResult(
            provider=self.name,
            event_id=str(data.get("event_id") or uuid.uuid4().hex),
            event_type=str(data.get("event") or "payment.captured"),
            user_id=notes.get("user_id"),
            plan_id=plan_id,
            credits_to_add=plan.credits if plan else 0,
            amount_cents=plan.price_cents if plan else 0,
            currency="inr",
        )


def get_payment_provider() -> PaymentProvider:
    provider_name = os.environ.get("FRAVI_PAYMENT_PROVIDER", "stripe").strip().lower()
    if provider_name == "razorpay":
        return RazorpayPaymentProvider()
    return StripePaymentProvider()
