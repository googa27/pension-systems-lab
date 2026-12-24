from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

from chile_demographic_pde.core.finance import Account, annuity_factor, calculate_contribution
from chile_demographic_pde.core.policy import DatedPolicyParams, PolicyError, get_policy


def test_policy_is_explicit_versioned_and_date_checked() -> None:
    policy = get_policy("research.cl", date(2026, 1, 1), version="research-2026-10")
    assert policy.jurisdiction == "research.cl"
    assert policy.official is False
    assert "not official" in policy.disclaimer.lower()
    assert policy.contribution_rate == Decimal("0.10")


@pytest.mark.parametrize(
    ("jurisdiction", "as_of"),
    [
        ("", date(2026, 1, 1)),
        ("CL", date(2026, 1, 1)),
        ("research.cl", date(1999, 1, 1)),
        ("research.cl", date(2035, 1, 1)),
    ],
)
def test_policy_lookup_fails_closed(jurisdiction: str, as_of: date) -> None:
    with pytest.raises(PolicyError):
        get_policy(jurisdiction, as_of)


def test_policy_rejects_inconsistent_parameters() -> None:
    with pytest.raises(ValueError, match="valid_to"):
        DatedPolicyParams(
            jurisdiction="research.cl",
            version="bad",
            valid_from=date(2030, 1, 1),
            valid_to=date(2020, 1, 1),
            contribution_rate=Decimal("0.10"),
            admin_fee_rate=Decimal("0.01"),
            insurance_fee_rate=Decimal("0.01"),
            asset_fee_rate=Decimal("0.01"),
            retirement_age=65,
            official=False,
            disclaimer="bad fixture",
        )


def test_fees_are_charged_on_top_of_the_account_contribution() -> None:
    # The full 10% reaches the account; the commission and the insurance are extra charges:
    # https://www.spensiones.cl/portal/institucional/594/w3-propertyvalue-9908.html
    result = calculate_contribution(Decimal("1000.00"), get_policy("research.cl", date(2026, 1, 1)))
    assert result.account_contribution == Decimal("100.00")
    assert result.admin_fee == Decimal("12.00")
    assert result.insurance_fee == Decimal("2.00")
    assert result.worker_charge == Decimal("112.00")


def test_account_applies_returns_contributions_and_asset_fees() -> None:
    account = Account(balance=Decimal("100.00"))
    account.apply_return(Decimal("0.05"))
    account.post_contribution(Decimal("100.00"))
    account.apply_asset_fee(Decimal("0.0025"))
    assert account.balance == Decimal("204.49")


def test_annuity_factor_discounts_survival() -> None:
    survival = [Decimal("1"), Decimal("0.9"), Decimal("0.8")]
    assert annuity_factor(survival, Decimal("0.02")) == Decimal("2.651288")


@pytest.mark.parametrize("wage", ["NaN", "Infinity", "-1"])
def test_contribution_rejects_invalid_wages(wage: str) -> None:
    with pytest.raises(ValueError):
        calculate_contribution(Decimal(wage), get_policy("research.cl", date(2026, 1, 1)))


@pytest.mark.parametrize("survival", [[], ["1", "NaN"], ["1", "1.1"], ["0.9", "0.95"], ["-0.1"]])
def test_annuity_rejects_invalid_survival(survival: list[str]) -> None:
    with pytest.raises(ValueError):
        annuity_factor([Decimal(value) for value in survival], Decimal("0.02"))


def test_account_fails_closed() -> None:
    with pytest.raises(ValueError):
        Account(Decimal("-0.01"))
    account = Account()
    with pytest.raises(ValueError):
        account.post_contribution(Decimal("-1"))
    with pytest.raises(ValueError):
        account.apply_return(Decimal("-1"))
    with pytest.raises(ValueError):
        account.apply_asset_fee(Decimal("1"))
