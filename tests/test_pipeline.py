"""Checks on the data timing and the evaluation statistics."""

import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import fx_forecasting as F


@pytest.fixture(scope="module")
def panel():
    return F.build_panel()


def test_target_is_next_months_return(panel):
    fx = F.load_fx_monthly()
    d = panel.data
    row = d[(d.currency == "GBP") & (d.date == "2015-06-01")].iloc[0]
    expected = 100 * np.log(fx.loc["2015-07-01", "GBP"] / fx.loc["2015-06-01", "GBP"])
    assert row["target"] == pytest.approx(expected)
    assert row["ret_1m"] == pytest.approx(
        100 * np.log(fx.loc["2015-06-01", "GBP"] / fx.loc["2015-05-01", "GBP"])
    )


def test_all_rates_quoted_as_usd_per_foreign_unit():
    fx = F.load_fx_monthly()
    assert fx.loc["2020-01-01", "JPY"] < 0.02  # about 0.009 USD per yen, not 109 yen per USD
    assert 0.5 < fx.loc["2020-01-01", "EUR"] < 2


def test_fundamentals_carry_a_publication_lag(panel):
    raw = F.load_fundamentals()
    raw = raw[(raw.currency == "CAD")].set_index("date")["rate_diff"]
    row = panel.data[(panel.data.currency == "CAD") & (panel.data.date == "2018-05-01")].iloc[0]
    assert row["rate_diff"] == pytest.approx(raw.loc["2018-04-01"])


def test_no_missing_values_and_no_zero_fill(panel):
    assert not panel.data[panel.features].isna().any().any()
    assert (panel.data["infl_diff"].abs() < 15).all()  # recomputed inflation is in a sane range


def test_r2_os_and_clark_west():
    rng = np.random.default_rng(0)
    signal = rng.normal(size=5000)
    y = 0.3 * signal + rng.normal(size=5000)
    assert F.r2_os(y, np.zeros_like(y)) == 0
    assert F.r2_os(y, 0.3 * signal) > 0
    assert F.clark_west(y, 0.3 * signal)["p"] < 0.01
    assert F.clark_west(y, rng.normal(scale=0.3, size=5000))["p"] > 0.05


def test_direction_test_detects_skill():
    rng = np.random.default_rng(1)
    s = rng.normal(size=2000)
    y = s + rng.normal(size=2000)
    assert F.direction_test(y, s)["p"] < 0.01


def test_quarterly_series_wait_for_the_quarter_to_end():
    f = F.load_fundamentals()
    aud = f[f.currency == "AUD"].set_index("date")["infl_diff"]
    chf = f[f.currency == "CHF"].set_index("date")["unemp_diff"]
    cpi = F.yoy_inflation(F.read_series(F.CPI_SERIES["AUD"]))
    us_cpi = F.yoy_inflation(F.read_series(F.CPI_SERIES["US"]))
    # the first quarter of 2015 (stamped January) first appears in April, before the one-month lag is added
    assert aud.loc["2015-04-01"] == pytest.approx(cpi.loc["2015-01-01"] - us_cpi.loc["2015-04-01"])
    un, us = F.read_series(F.UNEMP_SERIES["CHF"]), F.read_series(F.UNEMP_SERIES["US"])
    assert chf.loc["2015-04-01"] == pytest.approx(un.loc["2015-01-01"] - us.loc["2015-04-01"])


def test_panel_clark_west_counts_months_not_currency_months():
    rng = np.random.default_rng(3)
    months, k = 300, 6
    dates = np.repeat(np.arange(months), k)
    pred = np.repeat(rng.normal(scale=0.3, size=months), k)
    y = np.repeat(rng.normal(size=months), k)  # every currency moves alike: 300 observations, not 1,800
    one = F.clark_west(y[::k], pred[::k])["stat"]
    assert F.clark_west_panel(y, pred, dates)["stat"] == pytest.approx(one, rel=0.02)
    assert abs(F.clark_west(y, pred)["stat"]) > 2 * abs(one)
