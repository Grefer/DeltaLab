# _*_ coding: utf-8 _*_
"""
核心不变量测试。

覆盖 Review 修复的 P0/P1 关键点：
1. 各期权到期 payoff 与解析公式一致（boundary / 极限）。
2. HedgeBacktest 盈亏分解恒等式。
3. _rescale_option_to_real_s0 字段白名单完整性。
4. run_multi 多路径间 MC 采样独立（P0-1 回归测试）。
5. get_greeks 使用 CRN：bump 之间共享 mc_seed（P1-1 回归测试）。
6. step_forward 记进 sr 的是当天收盘价，不是前一天的。
7. 日内行情的敲出只看观察日收盘那根 bar。

所有测试都只用合成数据 / 解析解，不依赖 Wind 终端。
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import pytest

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from pricing.constants import ANNUAL_DAYS
from pricing.hedge_backtest import (
    HedgeBacktest,
    _rescale_option_to_real_s0,
    _format_rescale_info,
    _PRICE_FIELDS_BY_CLS,
    histogram_bin_edges,
    padded_histogram_range,
)
from pricing.mc_engine import McGbmQ
from pricing.Option_AB import Option_AB
from pricing.Option_AS import Option_AS
from pricing.Option_DE import Option_DE
from pricing.Option_SNB import Option_SNB
from pricing.Option_Vanilla import Option_Vanilla, blsprice


# ---------------------------------------------------------------------------
# 1) Vanilla 到期 payoff / Δ 边界
# ---------------------------------------------------------------------------

def test_vanilla_expiry_payoff_call_put():
    """T=0 时价格 = intrinsic value，call/put 对称。"""
    # 深 ITM call
    opt = Option_Vanilla("Vanilla", s0=150.0, sr=[], K=100.0,
                         T=0, sigma=0.20, cp=1, r=0.03, q=0.0)
    assert abs(opt.get_price() - 50.0) < 1e-10

    # 深 OTM call
    opt2 = Option_Vanilla("Vanilla", s0=80.0, sr=[], K=100.0,
                          T=0, sigma=0.20, cp=1, r=0.03, q=0.0)
    assert abs(opt2.get_price() - 0.0) < 1e-10

    # Put 对称
    opt3 = Option_Vanilla("Vanilla", s0=80.0, sr=[], K=100.0,
                          T=0, sigma=0.20, cp=-1, r=0.03, q=0.0)
    assert abs(opt3.get_price() - 20.0) < 1e-10


def test_vanilla_deep_itm_otm_delta():
    """深 ITM call Δ→1，深 OTM call Δ→0。"""
    deep_itm = Option_Vanilla("Vanilla", s0=300.0, sr=[], K=100.0,
                              T=5, sigma=0.20, cp=1, r=0.0, q=0.0)
    d_itm = deep_itm.get_greeks()[0]
    assert d_itm > 0.99, f"深 ITM call Δ 应接近 1，实际 {d_itm:.4f}"

    deep_otm = Option_Vanilla("Vanilla", s0=30.0, sr=[], K=100.0,
                              T=5, sigma=0.20, cp=1, r=0.0, q=0.0)
    d_otm = deep_otm.get_greeks()[0]
    assert abs(d_otm) < 1e-3, f"深 OTM call Δ 应接近 0，实际 {d_otm:.6f}"


def test_vanilla_blsprice_matches_closed_form():
    """blsprice 直接与 BS 解析解比对（ATM, 1 年）。"""
    from scipy.stats import norm
    from math import log, sqrt, exp
    s, K, r, q, t, sigma = 100.0, 100.0, 0.03, 0.0, 1.0, 0.20
    d1 = (log(s / K) + (r - q + sigma ** 2 / 2) * t) / (sigma * sqrt(t))
    d2 = d1 - sigma * sqrt(t)
    expected = s * exp(-q * t) * norm.cdf(d1) - K * exp(-r * t) * norm.cdf(d2)

    actual = blsprice(s, K, r, q, t, sigma, cp=1)
    assert abs(actual - expected) < 1e-12


def test_vanilla_greeks_match_bs_closed_form():
    """Vanilla Greeks 应与 BS 解析解一致，特别覆盖 rho 的 dr 分母。"""
    from scipy.stats import norm
    from math import log, sqrt, exp

    s, K, r, q, sigma, cp = 100.0, 103.0, 0.025, 0.01, 0.22, 1
    T_days = 180
    t = T_days / ANNUAL_DAYS
    d1 = (log(s / K) + (r - q + sigma ** 2 / 2) * t) / (sigma * sqrt(t))
    d2 = d1 - sigma * sqrt(t)

    expected = {
        "delta": exp(-q * t) * norm.cdf(d1),
        "gamma": exp(-q * t) * norm.pdf(d1) / (s * sigma * sqrt(t)),
        "vega": s * exp(-q * t) * norm.pdf(d1) * sqrt(t),
        "theta": (
            -s * exp(-q * t) * norm.pdf(d1) * sigma / (2 * sqrt(t))
            - r * K * exp(-r * t) * norm.cdf(d2)
            + q * s * exp(-q * t) * norm.cdf(d1)
        ),
        "rho": K * t * exp(-r * t) * norm.cdf(d2),
    }

    opt = Option_Vanilla("Vanilla", s0=s, sr=[], K=K,
                         T=T_days, sigma=sigma, cp=cp, r=r, q=q)
    actual = dict(zip(("delta", "gamma", "vega", "theta", "rho"), opt.get_greeks()))

    assert abs(actual["delta"] - expected["delta"]) < 2e-4
    assert abs(actual["gamma"] - expected["gamma"]) < 2e-4
    assert abs(actual["vega"] - expected["vega"]) < 1e-3
    assert abs(actual["theta"] - expected["theta"]) < 5e-2
    assert abs(actual["rho"] - expected["rho"]) < 2e-2


def test_vanilla_unsupported_exe_mode_raises():
    """非欧式 Vanilla 暂未实现时应明确报错，而不是返回 None。"""
    opt = Option_Vanilla("Vanilla", s0=100.0, sr=[], K=100.0,
                         T=10, sigma=0.20, cp=1, r=0.03, q=0.0,
                         exe_mode="Am")
    with pytest.raises(NotImplementedError):
        opt.get_price()


# ---------------------------------------------------------------------------
# 2) Option_AB 到期 payoff
# ---------------------------------------------------------------------------

def test_option_ab_expiry_payoff_knockin():
    """Airbag T=0：历史 sr 中有价格触及 KI 时按 pr_ki 赔付；未触及按 pr 的 call intrinsic 赔付。"""
    observ = [1, 2, 3, 4, 5]
    # 历史路径：sr[2]=85 <= KI=90，应触发敲入
    sr_ki = [100.0, 95.0, 85.0, 95.0, 105.0]
    opt_ki = Option_AB("Opt_Airbag", s0=105.0, sr=sr_ki,
                       K=100.0, KI=90.0, T_days=0, observ=observ,
                       sigma=0.20, pr=0.8, pr_ki=1.0, cp=1)
    # sr[-1]=105, sr[-1]-K=5, pr_ki=1.0 -> 5.0
    assert abs(opt_ki.get_price() - 5.0) < 1e-10

    # 未敲入：所有 sr 都 > 90
    sr_no = [100.0, 101.0, 102.0, 103.0, 110.0]
    opt_no = Option_AB("Opt_Airbag", s0=110.0, sr=sr_no,
                      K=100.0, KI=90.0, T_days=0, observ=observ,
                      sigma=0.20, pr=0.8, pr_ki=1.0, cp=1)
    # pr * max(110-100, 0) = 0.8 * 10 = 8.0
    assert abs(opt_no.get_price() - 8.0) < 1e-10


# ---------------------------------------------------------------------------
# 3) Option_AS：均价单调性（合成路径）
# ---------------------------------------------------------------------------

def test_option_as_monotone_in_strike():
    """亚式 call 价格对 strike 单调递减。"""
    # 用同一种子以保证对比是同一批路径
    kwargs = dict(optiontype="Asian", s0=100.0, sr=[], E=100.0, T=22, N=22,
                  sigma=0.15, cp=1, minPay=0.0, maxPay=float("inf"),
                  r=0.03, q=0.03, nPath=10000)
    p_low_K = Option_AS(K=95.0, **kwargs).get_price()
    p_atm = Option_AS(K=100.0, **kwargs).get_price()
    p_high_K = Option_AS(K=105.0, **kwargs).get_price()
    assert p_low_K > p_atm > p_high_K, (
        f"亚式 call 价格应对 K 单调递减: {p_low_K} -> {p_atm} -> {p_high_K}"
    )


def test_option_as_invalid_optiontype_raises():
    """非法 optiontype 应抛 ValueError，而不是 UnboundLocalError（P2-1 回归）。"""
    opt = Option_AS(optiontype="NotARealType", s0=100.0, sr=[], K=100.0, E=100.0,
                    T=22, N=22, sigma=0.15, cp=1, minPay=0.0, maxPay=float("inf"),
                    r=0.03, q=0.03, nPath=1000)
    with pytest.raises(ValueError):
        opt.get_price()


def test_option_as_expiry_payoff_uses_realized_observations_and_spot():
    """Asian / EnhanceAsian 在 T=0 时应返回到期 payoff，而不是 None。"""
    opt = Option_AS(optiontype="Asian", s0=115.0,
                    sr=[100.0, 105.0, 110.0, 115.0],
                    K=106.0, E=108.0, T=0, N=3, sigma=0.15, cp=1,
                    minPay=0.0, maxPay=999999.0, r=0.03, q=0.03, nPath=1000)
    # 到期日收盘价已在 sr 里，不能再拼一次 s0；last 3 = [105, 110, 115]，均值 110。
    assert abs(opt.get_price() - 4.0) < 1e-12

    enhanced_put = Option_AS(optiontype="EnhanceAsian", s0=115.0,
                             sr=[100.0, 105.0, 110.0, 115.0], K=110.0, E=108.0,
                             T=0, N=3, sigma=0.15, cp=-1,
                             minPay=0.0, maxPay=999999.0,
                             r=0.03, q=0.03, nPath=1000)
    # put 增强腿先对观察价做 min(S, E)：[105, 108, 108]，均值 107。
    assert abs(enhanced_put.get_price() - 3.0) < 1e-12

    stepped = Option_AS(optiontype="Asian", s0=100.0, sr=[], K=100.0,
                        E=100.0, T=2, N=2, sigma=0.15, cp=1,
                        minPay=0.0, maxPay=999999.0,
                        r=0.0, q=0.0, nPath=1000)
    stepped.step_forward(110.0)
    stepped.step_forward(120.0)
    assert abs(stepped.get_price() - 15.0) < 1e-12


# ---------------------------------------------------------------------------
# 4) Option_DE 低波动极限：σ→0 下价格应逼近解析 payoff
# ---------------------------------------------------------------------------

def test_option_de_low_sigma_limit():
    """σ→0 + r=q=0 + s0 介于 K 和 H 之间：Opt_Decumulator_Back 应接近 (s0-K)*le。

    Decumulator_Back 赔付函数：
      cp=1, sr/ss 全程落在区间 (K, H) 之间 -> flag_N=1
      每期 cashflow = (S-K), le=observ 长度。σ=0 时 S≈s0*exp(0)=s0，
      贴现因子约为 1，预期价 ≈ (s0-K)*le。
    """
    observ = list(range(1, 6))   # 5 期
    opt = Option_DE(
        optiontype="Opt_Decumulator_Back",
        s0=95.0, sr=[], K=90.0, T_over=0, T_days=5,
        observ=observ, sigma=1e-6, H=110.0, N=2, cp=1,
        r=0.0, q=0.0, nPath=2000,
    )
    price = opt.get_price()
    expected = (95.0 - 90.0) * len(observ)  # = 25
    # σ≈0 + 贴现≈1，允许容差来自贴现非 1 和残余 σ
    assert abs(price - expected) < 1.0, (
        f"σ→0 极限下价格应逼近 (s0-K)*le={expected}, 实际 {price:.4f}"
    )


# ---------------------------------------------------------------------------
# 5) HedgeBacktest 盈亏分解恒等式
# ---------------------------------------------------------------------------

def test_hedge_backtest_pnl_identity():
    """核验 pos * V[0]*qty + Σhedge - ΣTC - pos * V[-1]*qty = hedging_error。"""
    opt = Option_Vanilla("Vanilla", s0=100.0, sr=[], K=100.0,
                         T=10, sigma=0.20, cp=1, r=0.03, q=0.0)
    prices = HedgeBacktest.simulate_prices(
        100.0, 0.20, T_days=10, r=0.03, q=0.0, seed=42, steps_per_day=1
    )
    bt = HedgeBacktest(opt, prices, hedge_freq=1, tc_rate=0.001,
                       position=1, quantity=1.0, multiplier=0)
    r = bt.run()

    lhs = (1 * r['opt_value'][0] * 1.0
           + np.sum(r['hedge_daily'])
           - np.sum(r['tc_paid'])
           - 1 * r['opt_value'][-1] * 1.0)
    assert abs(lhs - r['hedging_error']) < 1e-9, (
        f"盈亏分解恒等式不满足: lhs={lhs:.8f}, hedging_error={r['hedging_error']:.8f}"
    )


def test_hedge_backtest_partial_horizon_uses_terminal_mtm():
    """H<T 时只需 H 日行情，末端应按 T-H 日公允价值而非 intrinsic 结算。"""
    option = Option_Vanilla(
        "Vanilla", s0=100.0, sr=[], K=100.0,
        T=5, sigma=0.20, cp=1, r=0.0, q=0.0,
    )
    external_path = np.array([100.0, 100.0, 100.0])
    result = HedgeBacktest(
        option,
        path_source="historical",
        external_path=external_path,
        evaluation_days=2,
        position=1,
        quantity=1.0,
        multiplier=0,
    ).run()

    expected_mtm = blsprice(
        100.0, 100.0, 0.0, 0.0,
        3 / ANNUAL_DAYS, 0.20, cp=1,
    )
    assert len(result["prices"]) == 3
    assert result["evaluation_days"] == 2
    assert result["initial_maturity_days"] == 5
    assert result["remaining_days_at_end"] == 3
    assert result["terminal_mode"] == "mark_to_market"
    assert result["opt_value"][-1] == pytest.approx(expected_mtm)
    assert result["opt_value"][-1] > 0.0  # ATM intrinsic 为 0
    assert result["delta"][-1] > 0.0
    assert result["gamma"][-1] > 0.0
    assert result["shares"][-1] == 0.0
    assert option.T == 5  # 回测不得修改调用方传入的期权


def test_hedge_backtest_default_horizon_remains_full_expiry():
    """默认 None 与显式 H=T 完全一致，并在末端使用到期 payoff/零 Greeks。"""
    option = Option_Vanilla(
        "Vanilla", s0=100.0, sr=[], K=100.0,
        T=2, sigma=0.20, cp=1, r=0.0, q=0.0,
    )
    prices = np.array([100.0, 102.0, 104.0])
    default_result = HedgeBacktest(
        option, prices, multiplier=0,
    ).run()
    explicit_result = HedgeBacktest(
        option, prices, multiplier=0, evaluation_days=2,
    ).run()

    for key in (
            "prices", "opt_value", "delta", "gamma", "shares",
            "hedge_daily", "option_daily", "tc_paid", "net_daily"):
        np.testing.assert_allclose(default_result[key], explicit_result[key])
    assert default_result["evaluation_days"] == 2
    assert default_result["initial_maturity_days"] == 2
    assert default_result["remaining_days_at_end"] == 0
    assert default_result["terminal_mode"] == "expiry"
    assert default_result["opt_value"][-1] == pytest.approx(4.0)
    np.testing.assert_allclose(
        [default_result[key][-1]
         for key in ("delta", "gamma", "vega", "theta", "rho")],
        0.0,
    )


@pytest.mark.parametrize(
    "evaluation_days", [0, -1, 1.5, True, np.nan, np.inf, "bad"],
)
def test_hedge_backtest_rejects_invalid_evaluation_days(evaluation_days):
    option = Option_Vanilla(
        "Vanilla", 100.0, [], 100.0, 5, 0.20, 1, r=0.0, q=0.0)
    with pytest.raises(ValueError, match="evaluation_days.*正整数"):
        HedgeBacktest(
            option, np.array([100.0, 101.0]),
            evaluation_days=evaluation_days,
        )


def test_hedge_backtest_rejects_evaluation_horizon_beyond_maturity():
    option = Option_Vanilla(
        "Vanilla", 100.0, [], 100.0, 5, 0.20, 1, r=0.0, q=0.0)
    with pytest.raises(ValueError, match="evaluation_days.*超过.*剩余期限"):
        HedgeBacktest(
            option, np.array([100.0, 101.0]),
            evaluation_days=6,
        )


def _vanilla_direction_pair(*, tc_rate=0.0):
    """返回同一期权/路径的卖出与买入回测结果。

    刻意不叫 short/long：那两个词在期权语境里指 gamma 敞口，而这里区分的
    是买卖方向，两者在不同产品上并不同向。
    """
    option = Option_Vanilla(
        "Vanilla", s0=100.0, sr=[], K=100.0,
        T=4, sigma=0.20, cp=1, r=0.03, q=0.01,
    )
    prices = np.array([100.0, 102.0, 98.0, 105.0, 101.0])
    kwargs = {
        "hedge_freq": 1,
        "tc_rate": tc_rate,
        "quantity": 3.0,
        "multiplier": 0,
        "slippage_bps": 0.0,
    }
    sell = HedgeBacktest(
        option, prices, position=1, **kwargs).run()
    buy = HedgeBacktest(
        option, prices, position=-1, **kwargs).run()
    return sell, buy


def test_position_label_says_buy_sell_not_long_short():
    """``position_label`` 只能是 buy/sell，不得出现 long/short。

    long/short 在期权语境里通常指 **gamma 敞口**，而 ``position`` 表示的
    是**买卖方向**。两者不是一回事，见下一条测试。
    """
    sell, buy = _vanilla_direction_pair(tc_rate=0.0)

    assert {sell["position_label"], buy["position_label"]} == {"sell", "buy"}
    for result in (sell, buy):
        assert result["position_label"] not in ("long", "short")


def test_same_trade_direction_gives_opposite_gamma_across_products():
    """同一买卖方向下，香草与累计期权的 gamma 敞口方向相反。

    这是「买卖方向 ≠ gamma 敞口」的根据，也是 position_label 不能叫
    long/short 的原因：同一个 ``position`` 值在两个产品上对应相反的敞口，
    一个名字不可能同时对。

    敞口还会在同一条路径内翻转（雪球实测 41% 的 bar 为正、37% 为负），所
    以也不能改用一张「产品 → gamma 方向」的静态映射表——那只是换个方式再
    错一次。要判断敞口只能读实际算出的 ``portfolio_gamma``。
    """
    path = np.linspace(100.0, 104.0, 21)

    def mean_gamma(option):
        result = HedgeBacktest(
            option, path_source="historical", external_path=path,
            position=1, quantity=1, multiplier=0,
            hedge_freq=1, steps_per_day=1).run()
        gamma = np.asarray(result["portfolio_gamma"], dtype=float)
        return float(np.mean(gamma[np.isfinite(gamma)]))

    vanilla = mean_gamma(Option_Vanilla(
        "Vanilla", s0=100.0, sr=[], K=100.0, T=20, sigma=0.18, cp=1,
        r=0.03, q=0.03))
    decumulator = mean_gamma(Option_DE(
        "Opt_Decumulator", 100.0, [], 90.0, 0, 20, list(range(1, 21)),
        0.18, 110.0, 2, 1, r=0.03, q=0.03, nPath=20000))

    # 同为 position=1（卖出），两个产品的 gamma 敞口一负一正。
    assert vanilla < 0, vanilla
    assert decumulator > 0, decumulator


def test_hedge_backtest_buy_sell_zero_cost_are_exact_mirrors():
    """零成本下，买卖两个方向的经济持仓与 PnL 必须严格互为相反数。"""
    sell, buy = _vanilla_direction_pair(tc_rate=0.0)

    assert sell["position"] == 1
    assert sell["position_label"] == "sell"
    assert buy["position"] == -1
    assert buy["position_label"] == "buy"
    for raw_key in ("opt_value", "delta", "gamma", "vega", "theta", "rho"):
        np.testing.assert_allclose(sell[raw_key], buy[raw_key])
    for signed_key in (
            "shares", "hedge_daily", "option_daily", "net_daily",
            "cumulative_pnl", "portfolio_delta", "portfolio_gamma",
            "portfolio_vega", "portfolio_theta", "portfolio_rho"):
        np.testing.assert_allclose(sell[signed_key], -buy[signed_key])
    assert sell["hedging_error"] == pytest.approx(-buy["hedging_error"])
    np.testing.assert_allclose(sell["tc_paid"], 0.0)
    np.testing.assert_allclose(buy["tc_paid"], 0.0)

    scale = sell["quantity"]
    np.testing.assert_allclose(
        sell["portfolio_gamma"], -scale * sell["gamma"])
    np.testing.assert_allclose(
        buy["portfolio_gamma"], scale * buy["gamma"])


def test_hedge_backtest_buy_sell_nonzero_cost_keep_gross_mirror():
    """成本不改变毛 PnL 镜像；同一绝对交易应让两边成本同为扣减项。"""
    sell, buy = _vanilla_direction_pair(tc_rate=0.001)
    sell_gross = sell["hedge_daily"] + sell["option_daily"]
    buy_gross = buy["hedge_daily"] + buy["option_daily"]

    np.testing.assert_allclose(sell_gross, -buy_gross)
    np.testing.assert_allclose(sell["tc_paid"], buy["tc_paid"])
    assert np.sum(sell["tc_paid"]) > 0
    assert np.all(sell["tc_paid"] >= 0)
    assert np.all(buy["tc_paid"] >= 0)
    np.testing.assert_allclose(
        sell["net_daily"] + buy["net_daily"],
        -2.0 * sell["tc_paid"],
    )


def test_hedge_backtest_summary_uses_signed_portfolio_greeks(capsys):
    option = Option_Vanilla(
        "Vanilla", 100.0, [], 100.0, 2, 0.20, 1, r=0.0, q=0.0)
    bt = HedgeBacktest(
        option, np.array([100.0, 101.0, 102.0]),
        position=1, quantity=3.0, multiplier=0,
    )
    result = bt.run()

    assert result["gamma"][0] > 0
    assert result["portfolio_gamma"][0] < 0
    bt.summary()
    gamma_line = next(
        line for line in capsys.readouterr().out.splitlines()
        if line.strip().startswith("Gamma"))
    assert f"{result['portfolio_gamma'][0]:>10.4f}" in gamma_line


@pytest.mark.parametrize("position", [0, 2, -2, np.nan, np.inf, True, "bad"])
def test_hedge_backtest_rejects_invalid_position(position):
    option = Option_Vanilla(
        "Vanilla", 100.0, [], 100.0, 2, 0.20, 1, r=0.0, q=0.0)
    with pytest.raises(ValueError, match="position.*1.*-1"):
        HedgeBacktest(
            option, np.array([100.0, 101.0, 102.0]),
            position=position, quantity=1.0, multiplier=0,
        )


@pytest.mark.parametrize("quantity", [0, -1, np.nan, np.inf, -np.inf, "bad"])
def test_hedge_backtest_rejects_nonpositive_or_nonfinite_quantity(quantity):
    option = Option_Vanilla(
        "Vanilla", 100.0, [], 100.0, 2, 0.20, 1, r=0.0, q=0.0)
    with pytest.raises(ValueError, match="quantity.*有限正数"):
        HedgeBacktest(
            option, np.array([100.0, 101.0, 102.0]),
            position=1, quantity=quantity, multiplier=0,
        )


@pytest.mark.parametrize(
    ("parameter", "value"),
    [
        ("tc_rate", -0.001),
        ("tc_rate", np.nan),
        ("tc_rate", np.inf),
        ("tc_rate", "bad"),
        ("slippage_bps", -1.0),
        ("slippage_bps", np.nan),
        ("slippage_bps", np.inf),
        ("slippage_bps", "bad"),
    ],
)
def test_hedge_backtest_rejects_invalid_cost_inputs(parameter, value):
    option = Option_Vanilla(
        "Vanilla", 100.0, [], 100.0, 2, 0.20, 1, r=0.0, q=0.0)
    kwargs = {parameter: value}
    with pytest.raises(ValueError, match=rf"{parameter}.*有限非负数"):
        HedgeBacktest(
            option, np.array([100.0, 101.0, 102.0]),
            position=1, quantity=1.0, multiplier=0, **kwargs,
        )


# ---------------------------------------------------------------------------
# 6) _rescale_option_to_real_s0 字段白名单完整性
# ---------------------------------------------------------------------------

def test_rescale_option_ab_whitelist():
    """Option_AB rescale 后应缩放 s0/K/KI，但其它字段（σ/cp/observ…）不变。"""
    opt = Option_AB("Opt_Airbag", s0=100.0, sr=[], K=100.0, KI=90.0,
                    T_days=20, observ=list(range(1, 21)),
                    sigma=0.18, pr=0.8, pr_ki=1.0, cp=1, r=0.03, q=0.03)

    original_attrs = set(vars(opt).keys())

    scaled, info = _rescale_option_to_real_s0(opt, real_s0=120.0)
    ratio = 120.0 / 100.0

    # 关键字段被正确缩放
    assert abs(scaled.s0 - 120.0) < 1e-12
    assert abs(scaled.K - 100.0 * ratio) < 1e-12
    assert abs(scaled.KI - 90.0 * ratio) < 1e-12

    # 非价格字段不变
    assert scaled.sigma == 0.18
    assert scaled.cp == 1
    assert scaled.observ == list(range(1, 21))
    assert scaled.pr == 0.8
    assert scaled.pr_ki == 1.0
    assert scaled.T_days == 20

    # 原对象未被改动
    assert abs(opt.s0 - 100.0) < 1e-12
    assert abs(opt.K - 100.0) < 1e-12

    # 字段集合没有增减
    scaled_attrs = set(vars(scaled).keys())
    assert scaled_attrs == original_attrs, (
        f"rescale 后属性集合有变动: 新增={scaled_attrs - original_attrs}, "
        f"丢失={original_attrs - scaled_attrs}"
    )

    # 白名单里声明的字段都在 info 里（s0 额外注入）
    for f in _PRICE_FIELDS_BY_CLS["Option_AB"]:
        assert f in info["fields"], f"白名单字段 {f} 未出现在 info"


def test_rescale_option_snb_whitelist_scales_ko_vector():
    """Snowball 实盘 rebase 应缩放 s00/K/KI/KO；KO 支持降敲序列。"""
    opt = Option_SNB(
        "Opt_Snowball", s00=100.0, s0=100.0, K=100.0, KI=80.0,
        KO=[103.0, 102.0, 101.0], T=60, sigma=0.20,
        coupon=0.15, coupon_ko=0.15, margin=1.0, act=1, cp=-1,
        r=0.03, q=0.03, sr=[], ko_observ=[20, 40, 60], nPath=1000,
    )

    scaled, info = _rescale_option_to_real_s0(opt, real_s0=50.0)

    assert abs(scaled.s0 - 50.0) < 1e-12
    assert abs(scaled.s00 - 50.0) < 1e-12
    assert abs(scaled.K - 50.0) < 1e-12
    assert abs(scaled.KI - 40.0) < 1e-12
    assert scaled.KO == [51.5, 51.0, 50.5]
    assert opt.KO == [103.0, 102.0, 101.0]

    for f in _PRICE_FIELDS_BY_CLS["Option_SNB"]:
        assert f in info["fields"], f"白名单字段 {f} 未出现在 info"

    text = _format_rescale_info(info)
    assert "KO" in text and "[103.000000" in text and "[51.500000" in text


def test_option_snb_first_observation_knockout_coupon_counts_one_day():
    """第 1 个交易日敲出时应结算 1 天票息，而不是 0。"""
    opt = Option_SNB(
        "Opt_Snowball", s00=100.0, s0=100.0, K=100.0, KI=80.0,
        KO=99.0, T=1, sigma=0.0, coupon=0.243, coupon_ko=0.243,
        margin=1.0, act=1, cp=-1, r=0.0, q=0.0, sr=[],
        ko_observ=[1], nPath=1000,
    )

    expected = 100.0 * 0.243 / ANNUAL_DAYS

    assert abs(opt.get_price() - expected) < 1e-12
    assert opt.knockout_event([100.0, 100.0], steps_per_day=1) == (1, expected)


def test_option_snb_margin_call_mode_controls_knockin_loss_cap():
    """追保不按保证金封顶；不追保才按 margin*s00 封顶，普通雪球/反雪球均一致。"""

    def _price(cp, s0, ki, ko, margin, margin_call):
        opt = Option_SNB(
            "Opt_Snowball", s00=100.0, s0=s0, K=100.0, KI=ki, KO=ko,
            T=1, sigma=0.0, coupon=0.0, coupon_ko=0.0,
            margin=margin, act=1, cp=cp, r=0.0, q=0.0, sr=[],
            ko_observ=[1], nPath=1000, margin_call=margin_call,
        )
        return opt.get_price()

    # 雪球：终价 50，敲入且未敲出，原始亏损 = 50 - 100 = -50。
    assert abs(_price(cp=-1, s0=50.0, ki=80.0, ko=999.0, margin=0.2, margin_call=True) + 50.0) < 1e-12
    assert abs(_price(cp=-1, s0=50.0, ki=80.0, ko=999.0, margin=0.2, margin_call=False) + 20.0) < 1e-12

    # 反雪球：终价 150，敲入且未敲出，原始亏损 = 100 - 150 = -50。
    assert abs(_price(cp=1, s0=150.0, ki=120.0, ko=-999.0, margin=0.2, margin_call=True) + 50.0) < 1e-12
    assert abs(_price(cp=1, s0=150.0, ki=120.0, ko=-999.0, margin=0.2, margin_call=False) + 20.0) < 1e-12


def test_option_snb_negative_margin_raises():
    """负保证金会把亏损错误封成收益，必须拒绝。"""
    with pytest.raises(ValueError):
        Option_SNB(
            "Opt_Snowball", s00=100.0, s0=100.0, K=100.0, KI=80.0,
            KO=103.0, T=1, sigma=0.0, coupon=0.0, coupon_ko=0.0,
            margin=-0.2, act=1, cp=-1, r=0.0, q=0.0, sr=[],
            ko_observ=[1], nPath=1000,
        )


def test_option_snb_no_margin_call_requires_positive_margin():
    """不追保是有限损失结构，必须有正保证金比例定义封顶金额。"""
    with pytest.raises(ValueError):
        Option_SNB(
            "Opt_Snowball", s00=100.0, s0=100.0, K=100.0, KI=80.0,
            KO=103.0, T=1, sigma=0.0, coupon=0.0, coupon_ko=0.0,
            margin=0.0, act=1, cp=-1, r=0.0, q=0.0, sr=[],
            ko_observ=[1], nPath=1000, margin_call=False,
        )


def test_option_snb_validates_mc_path_count_and_observation_range():
    """Snowball 参数错误应给出业务错误，而不是 NumPy 维度/下标异常。"""
    odd_npath = Option_SNB(
        "Opt_Snowball", s00=100.0, s0=100.0, K=100.0, KI=80.0,
        KO=103.0, T=3, sigma=0.0, coupon=0.0, coupon_ko=0.0,
        margin=0.2, act=1, cp=-1, r=0.0, q=0.0, sr=[],
        ko_observ=[1, 2, 3], nPath=999, margin_call=False,
    )
    with pytest.raises(ValueError):
        odd_npath.get_price()

    bad_observ = Option_SNB(
        "Opt_Snowball", s00=100.0, s0=100.0, K=100.0, KI=80.0,
        KO=103.0, T=3, sigma=0.0, coupon=0.0, coupon_ko=0.0,
        margin=0.2, act=1, cp=-1, r=0.0, q=0.0, sr=[],
        ko_observ=[1, 4], nPath=1000, margin_call=False,
    )
    with pytest.raises(ValueError):
        bad_observ.get_price()


def test_run_multi_snowball_final_price_uses_knockout_endpoint():
    """多路径统计中，雪球提前敲出路径的 final_price 应是敲出日价格。"""
    opt = Option_SNB(
        "Opt_Snowball", s00=100.0, s0=100.0, K=100.0, KI=80.0,
        KO=101.0, T=3, sigma=0.0, coupon=0.0, coupon_ko=0.0,
        margin=0.2, act=1, cp=-1, r=0.0, q=0.0, sr=[],
        ko_observ=[1, 2, 3], nPath=1000, margin_call=False,
    )
    opt.greeks_nPath = 100
    paths = np.array([[100.0, 100.0, 105.0, 80.0]])

    single = HedgeBacktest(
        opt, paths[0], hedge_freq=1, tc_rate=0.0,
        position=1, quantity=1.0, multiplier=0,
        evaluation_days=2,
    ).run()
    assert single["knocked_out"]
    assert single["evaluation_days"] == 2
    assert single["initial_maturity_days"] == 3
    assert single["remaining_days_at_end"] == 0
    assert single["terminal_mode"] == "knockout"

    bt = HedgeBacktest(opt, paths[0], hedge_freq=1, tc_rate=0.0,
                       position=1, quantity=1.0, multiplier=0)
    res = bt.run_multi(paths, max_workers=1)

    assert res["position"] == 1
    assert res["position_label"] == "sell"
    assert res["quantity"] == pytest.approx(1.0)
    assert res["knocked_out"][0]
    assert res["ko_days"][0] == 2
    assert abs(res["final_prices"][0] - 105.0) < 1e-12


# ---------------------------------------------------------------------------
# 7) run_multi 多路径 MC 采样独立性（P0-1 回归）
# ---------------------------------------------------------------------------

def test_run_multi_per_path_mc_seeds_differ():
    """run_multi 的每条路径应注入不同 mc_seed，避免 MC 采样被人为压窄。"""
    # 用 Option_AB 这种 MC 期权保证 seed 会真正影响定价；但为跑快一点用小 nPath
    opt = Option_AB("Opt_Airbag", s0=100.0, sr=[], K=100.0, KI=90.0,
                    T_days=5, observ=list(range(1, 6)),
                    sigma=0.20, pr=0.8, pr_ki=1.0, cp=1, nPath=2000)

    # 模拟 3 条不同的价格路径
    paths = HedgeBacktest.simulate_multi_paths(
        s0=100.0, sigma=0.20, T_days=5, n_paths=3, seed=7, steps_per_day=1
    )

    bt = HedgeBacktest(opt, paths[0], hedge_freq=1, tc_rate=0.0,
                       position=1, quantity=1.0, multiplier=0, base_seed=100)
    res = bt.run_multi(paths)

    assert res["n_paths"] == 3
    # 三条路径 final_prices 取自外部 paths，天然不同
    assert len(set(paths[:, -1].tolist())) == 3

    # 回归检查：如果 per-path seed 注入失败，所有路径的 MC 定价部分会完全相同，
    # 对冲误差的分布只来自外部路径差异；这里验证至少 errors 有非零方差。
    assert np.std(res["errors"]) > 0, "run_multi 的对冲误差在多路径上完全相同，疑似 MC 采样未按路径独立"


def test_mc_engine_seed_none_produces_different_samples():
    """McGbmQ(seed=None) 连续两次调用结果应不同（OS 熵采样）。"""
    s1 = McGbmQ(100.0, 0.03, 0.2, T=1.0, nPath=1000, nStep=20, seed=None)
    s2 = McGbmQ(100.0, 0.03, 0.2, T=1.0, nPath=1000, nStep=20, seed=None)
    # 几乎不可能完全相同（浮点精度下完全相等的概率 ≈ 0）
    assert not np.array_equal(s1, s2), "seed=None 两次调用结果相同，OS 熵采样失效"

    # 而 seed=42 两次调用结果必须完全一致
    s3 = McGbmQ(100.0, 0.03, 0.2, T=1.0, nPath=1000, nStep=20, seed=42)
    s4 = McGbmQ(100.0, 0.03, 0.2, T=1.0, nPath=1000, nStep=20, seed=42)
    assert np.array_equal(s3, s4), "seed=42 两次调用结果不一致，确定性采样失效"


def test_mc_engine_rejects_odd_npath():
    """对偶变量 MC 引擎必须拒绝奇数路径数，避免静默少生成一条路径。"""
    with pytest.raises(ValueError):
        McGbmQ(100.0, 0.03, 0.2, T=1.0, nPath=999, nStep=20, seed=42)


# ---------------------------------------------------------------------------
# 8) get_greeks 使用 CRN：bump 之间共享 mc_seed（P1-1 回归）
# ---------------------------------------------------------------------------

def test_mc_greeks_uses_crn_with_shared_seed():
    """
    固定 mc_seed 时，两次连续 get_greeks() 应得到完全相同的结果（CRN 可复现）；
    且 greeks_nPath 生效时，bump 阶段走小路径数。
    """
    opt = Option_AB("Opt_Airbag", s0=100.0, sr=[], K=100.0, KI=90.0,
                    T_days=10, observ=list(range(1, 11)),
                    sigma=0.20, pr=0.8, pr_ki=1.0, cp=1, nPath=5000)
    opt.mc_seed = 20  # 默认值，显式写出

    g1 = opt.get_greeks()
    g2 = opt.get_greeks()
    for a, b in zip(g1, g2):
        assert abs(a - b) < 1e-12, f"固定 seed 下两次 Greeks 不一致: {g1} vs {g2}"

    # mc_seed 改变会影响 Greeks（证明 CRN 确实依赖 mc_seed）
    opt.mc_seed = 12345
    g3 = opt.get_greeks()
    # 至少有一个分量变化，否则说明 seed 没传进 MC
    diffs = [abs(a - b) for a, b in zip(g1, g3)]
    assert max(diffs) > 0.0, "切换 mc_seed 后 Greeks 完全不变，seed 未生效"

    # greeks_nPath 生效不影响逻辑，只验证 bump 前后 self.nPath 被恢复
    opt.mc_seed = 20
    opt.greeks_nPath = 1000
    before = opt.nPath
    _ = opt.get_greeks()
    assert opt.nPath == before, "get_greeks 退出后 nPath 未被恢复"


def test_run_multi_keeps_successful_paths_when_one_path_fails():
    """单条路径异常不应导致已完成路径结果全部丢失。"""
    opt = Option_Vanilla("Vanilla", s0=100.0, sr=[], K=100.0,
                         T=2, sigma=0.20, cp=1, r=0.03, q=0.0)
    paths = np.array([
        [100.0, 101.0, 102.0],
        [100.0, 0.0, 102.0],
        [100.0, 99.0, 98.0],
    ])

    bt = HedgeBacktest(opt, paths[0], hedge_freq=1, tc_rate=0.0,
                       position=1, quantity=1.0, multiplier=0)
    res = bt.run_multi(paths, max_workers=1)

    assert res["failed_paths"] == [1]
    assert 1 in res["path_errors"]
    assert np.isnan(res["errors"][1])
    assert np.isfinite(res["errors"][0])
    assert np.isfinite(res["errors"][2])


# ---------------------------------------------------------------------------
#  直方图分箱：退化样本不得让 numpy 拒绝分箱
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("label", "values"),
    [
        ("全等大数", np.full(10, 1e15)),
        ("全等 DBL_MAX", np.full(4, np.finfo(float).max)),
        ("全等 -DBL_MAX", np.full(4, -np.finfo(float).max)),
        ("量级内微小跨度", np.array([1e6, 1e6 + 1e-9, 1e6 + 2e-9])),
        ("跨度溢出", np.array([-np.finfo(float).max, np.finfo(float).max])),
        ("含非有限值", np.array([1.0, np.nan, np.inf, 2.0])),
        ("空样本", np.array([])),
        ("正常分布", np.linspace(-5.0, 5.0, 40)),
    ],
)
def test_histogram_bin_edges_are_finite_and_strictly_increasing(label, values):
    """边界必须有限且严格递增，否则 numpy 会拒绝分箱、matplotlib 画空白图。

    ``padded_histogram_range`` 的相对展开在 ``DBL_MAX`` 附近会溢出成 inf，
    而 nan 参与的比较恒为假，塌缩检测与兜底会一起失效——那一档必须覆盖。
    """
    edges = histogram_bin_edges(values, 30)

    assert np.all(np.isfinite(edges)), (label, edges)
    assert np.all(np.diff(edges) > 0), (label, edges)


@pytest.mark.parametrize(
    "value", [0.0, 3.5, 1e15, 1e300, np.finfo(float).max,
              -np.finfo(float).max])
def test_padded_histogram_range_stays_representable(value):
    lo, hi = padded_histogram_range(value)

    assert np.isfinite(lo) and np.isfinite(hi)
    assert lo < hi


def test_plot_error_dist_handles_degenerate_errors(monkeypatch):
    """后端绘图入口与 GUI 共用同一份分箱兜底，退化样本不得抛错。"""
    import matplotlib
    matplotlib.use("Agg")
    monkeypatch.setattr(matplotlib.pyplot, "show", lambda *a, **k: None)

    opt = Option_Vanilla("Vanilla", s0=100.0, sr=[], K=100.0, T=2,
                         sigma=0.20, cp=1, r=0.03, q=0.0)
    bt = HedgeBacktest(opt, np.array([100.0, 101.0, 102.0]), hedge_freq=1,
                       tc_rate=0.0, position=1, quantity=1.0, multiplier=0)

    for errors in (np.full(10, 1e15), np.array([1e6, 1e6 + 1e-9]),
                   np.array([-1e308, 1e308]), np.array([np.nan, 1.0])):
        figure = bt.plot_error_dist(errors)
        assert figure is not None
        matplotlib.pyplot.close(figure)


# ---------------------------------------------------------------------------
# 9) step_forward：记进 sr 的是当天收盘价
# ---------------------------------------------------------------------------
#
# sr = 第 1 个观察日到最近一个已收盘日的收盘价，收盘后估值时含今天。
# 此前记的是前一天的：推进 k 天后 sr 是 [S0 … S(k-1)]，入场价被当成第 1 个
# 观察日的价格，今天的敲入敲出、到期日的赔付都不在里面。

_STEP_DAYS = 10

_STEP_STRUCTURES = (
    "Opt_Decumulator", "Opt_Decumulator_Back", "Opt_Decumulator_Fix",
    "Opt_Decumulator_Fix_E", "Opt_EnDecumulator", "Opt_EnDecumulator_Fix",
    "Opt_ASGQ_call_put", "Opt_ASGQ_EP", "Opt_ASGQ_EF", "Opt_ASGQ_EFF",
    "Opt_ASGQ_DP", "Opt_ASGQ_DF", "Opt_ASGQ_DFF",
    "Asian", "EnhanceAsian", "Opt_Airbag", "Opt_Snowball",
)


def _step_contract(structure, cp, s0, sr):
    """总期限 _STEP_DAYS 天的合约：已实现收盘价为 sr，最新价为 s0。

    行权价和障碍按 cp 摆在 100 两侧，离得够近，随机路径走得到敲入和敲出。
    """
    left = _STEP_DAYS - len(sr)
    observ = list(range(1, _STEP_DAYS + 1))
    mc = dict(r=0.03, q=0.01, nPath=200)
    if structure in ("Asian", "EnhanceAsian"):
        return Option_AS(structure, s0, sr, K=100.0, E=100.0, T=left, N=6,
                         sigma=0.3, cp=cp, minPay=0.0, maxPay=float("inf"),
                         **mc)
    if structure == "Opt_Airbag":
        return Option_AB(structure, s0, sr, K=100.0, KI=100.0 - 6 * cp,
                         T_days=left, observ=observ, sigma=0.3,
                         pr=0.8, pr_ki=1.0, cp=cp, **mc)
    if structure == "Opt_Snowball":
        return Option_SNB(structure, s00=100.0, s0=s0, K=100.0,
                          KI=100.0 + 6 * cp, KO=100.0 - 4 * cp, T=left,
                          sigma=0.3, coupon=0.12, coupon_ko=0.12, margin=0.0,
                          act=1, cp=cp, sr=sr, ko_observ=[5, 10],
                          margin_call=True, **mc)
    return Option_DE(structure, s0, sr, K=100.0 - 4 * cp, T_over=len(sr),
                     T_days=left, observ=observ, sigma=0.3,
                     H=100.0 + 8 * cp, N=2, cp=cp,
                     fix=2.0, P=100.0, amount=1.5, **mc)


@pytest.mark.parametrize("cp", [1, -1])
@pytest.mark.parametrize("structure", _STEP_STRUCTURES)
def test_step_forward_equals_contract_built_from_realized_closes(structure, cp):
    """推进到第 k 天的合约，价格等于用 [S1 … Sk] 直接新建的合约。"""
    # 要 4 条路径：单独一条总有几个结构碰不到障碍，新旧口径恰好同价，拦不住。
    for seed in range(4):
        rng = np.random.default_rng(seed)
        closes = (100.0 * np.exp(np.cumsum(
            rng.normal(0.0, 0.03, _STEP_DAYS)))).tolist()
        stepped = _step_contract(structure, cp, 100.0, [])
        for day, close in enumerate(closes, start=1):
            stepped.step_forward(close)
            fresh = _step_contract(structure, cp, close, closes[:day])
            assert stepped.get_price() == pytest.approx(
                fresh.get_price(), abs=1e-9), f"seed={seed} 第 {day} 天"


_HAND_MC = dict(r=0.0, q=0.0, nPath=2000)


def _hand_decumulator():
    return Option_DE("Opt_Decumulator", 105.0, [], K=100.0, T_over=0,
                     T_days=3, observ=[1, 2, 3], sigma=0.2, H=110.0, N=2,
                     cp=1, **_HAND_MC)


def _hand_asian():
    return Option_AS("Asian", 100.0, [], K=100.0, E=100.0, T=3, N=3,
                     sigma=1e-6, cp=1, minPay=0.0, maxPay=float("inf"),
                     **_HAND_MC)


def _hand_airbag():
    return Option_AB("Opt_Airbag", 100.0, [], K=100.0, KI=90.0, T_days=3,
                     observ=[1, 2, 3], sigma=0.2, pr=0.8, pr_ki=1.0, cp=1,
                     **_HAND_MC)


def _hand_snowball():
    return Option_SNB("Opt_Snowball", s00=100.0, s0=100.0, K=100.0, KI=75.0,
                      KO=103.0, T=5, sigma=0.2, coupon=0.12, coupon_ko=0.12,
                      margin=0.0, act=1, cp=-1, sr=[], ko_observ=[3, 5],
                      margin_call=True, **_HAND_MC)


@pytest.mark.parametrize(("make", "closes", "want"), [
    # 4；98 低于行权价，双倍 -4；6
    pytest.param(_hand_decumulator, [104, 98, 106], 6.0,
                 id="decumulator-expiry"),
    # 4；111 >= 110 敲出，当天及之后不再累计
    pytest.param(_hand_decumulator, [104, 111, 106], 4.0,
                 id="decumulator-knocked-out-day-2"),
    # 两天都是 110，波动率约为 0，第 3 天也是 110
    pytest.param(_hand_asian, [110, 110], 10.0, id="asian-day-2"),
    # 85 <= 90 敲入，按 100% 参与：85 - 100
    pytest.param(_hand_airbag, [102, 104, 85], -15.0,
                 id="airbag-knocked-in-at-expiry"),
    # 未敲入，80% 参与：0.8 * (110 - 100)
    pytest.param(_hand_airbag, [102, 104, 110], 8.0, id="airbag-expiry"),
    # 70 <= 75 敲入且未敲出：70 - 100
    pytest.param(_hand_snowball, [90, 90, 90, 90, 70], -30.0,
                 id="snowball-knocked-in-at-expiry"),
    # 第 3 天 102 < 103 未敲出；剩下 2 天敲不敲出都是 5 天票息
    pytest.param(_hand_snowball, [100, 104, 102], 100 * 0.12 * 5 / ANNUAL_DAYS,
                 id="snowball-not-knocked-out-on-observation"),
])
def test_hand_calculated_values_after_stepping(make, closes, want):
    """手算例子：直接推进、走一遍回测，两条路都要得到手算值。"""
    option = make()
    entry = option.s0
    for close in closes:
        option.step_forward(float(close))
    assert option.get_price() == pytest.approx(want, abs=1e-6)

    result = HedgeBacktest(
        make(), np.array([entry, *closes], dtype=float), multiplier=0,
        evaluation_days=len(closes)).run()
    assert result["opt_value"][-1] == pytest.approx(want, abs=1e-6)


# ---------------------------------------------------------------------------
# 10) 日内行情的敲出：只看观察日收盘那根 bar
# ---------------------------------------------------------------------------
#
# 真实日内行情每日根数不固定，第 0 根还可能是建仓日的第一根。此前按
# 「观察日 × 每日根数」数下标，取到的是次日第一根：该敲出的漏掉，不该敲出的
# 误判。下面一律拿同一段行情的逐日收盘价当对照。

_KO_DAYS = 8
_DAY_SESSION = ("10:30", "11:30", "14:00", "15:00")
# 夜盘算下一个交易日，日期写前一天
_NIGHT_SESSION = ("21:00", "23:00", "10:30", "15:00")


class _KnockoutOnlySnowball(Option_SNB):
    """只测敲出落在哪根 bar，定价换成常数，省掉蒙特卡洛。"""

    def get_price(self):
        return 1.0

    def get_greeks(self):
        return (0.0,) * 5


def _knockout_snowball(cp):
    return _KnockoutOnlySnowball(
        "Opt_Snowball", s00=100.0, s0=100.0, K=100.0, KI=100.0 + 20 * cp,
        KO=100.0 - 2 * cp, T=_KO_DAYS, sigma=0.2, coupon=0.12, coupon_ko=0.12,
        margin=0.0, act=1, cp=cp, r=0.0, q=0.0, sr=[], ko_observ=[2, 4, 6, 8],
        nPath=100, margin_call=True)


def _intraday_series(rng, session, from_open):
    """随机日内行情，个别日子缺 bar；返回 (行情, 逐日收盘价, 逐日收盘下标)。"""
    days = pd.bdate_range("2024-01-02", periods=_KO_DAYS + 1)
    stamps, prices, closes, close_bars = [], [], [], []
    if not from_open:
        # 策略优选的分段从前一日收盘那一根起算
        stamps.append(pd.Timestamp(f"{days[0].date()} 15:00"))
        prices.append(100.0)
    for i in range(1, _KO_DAYS + 1):
        # 第 2～5 天随机缺 bar，收盘那根也可能缺，但日盘至少留一根；其余日子
        # 完整，留够判断正常收盘时刻的样本
        kept = [clock for clock in session
                if not 2 <= i <= 5 or rng.random() > 0.3]
        if not any(clock < "18:00" for clock in kept):
            kept.append(session[-1])
        for clock in kept:
            day = days[i - 1] if clock > "18:00" else days[i]
            stamps.append(pd.Timestamp(f"{day.date()} {clock}"))
            prices.append(100.0 if not prices
                          else 100.0 + float(rng.normal(0.0, 3.0)))
        closes.append(prices[-1])
        close_bars.append(len(prices) - 1)
    return (pd.Series(prices, index=pd.DatetimeIndex(stamps)),
            closes, close_bars)


@pytest.mark.parametrize("cp", [-1, 1])
@pytest.mark.parametrize("session", [_DAY_SESSION, _NIGHT_SESSION],
                         ids=["day-session", "night-session"])
@pytest.mark.parametrize("from_open", [True, False],
                         ids=["from-first-bar", "from-previous-close"])
def test_intraday_knockout_uses_the_close_of_the_observation_day(
        from_open, session, cp):
    """日内行情在哪天敲出、按几天票息结算，要和只看逐日收盘价时一样。"""
    knocked_out = 0
    for seed in range(30):
        series, closes, close_bars = _intraday_series(
            np.random.default_rng(seed), session, from_open)
        intraday = HedgeBacktest(
            _knockout_snowball(cp), series, steps_per_day=4,
            multiplier=0).run()
        daily = HedgeBacktest(
            _knockout_snowball(cp), np.array([100.0, *closes]),
            multiplier=0).run()

        for key in ("knocked_out", "ko_day", "ko_settle", "n_days"):
            assert intraday[key] == daily[key], f"seed={seed} {key}"
        last_bar = close_bars[daily["n_days"] - 1]
        assert len(intraday["prices"]) == last_bar + 1, f"seed={seed}"
        knocked_out += daily["knocked_out"]
    # 敲出和没敲出的路径都要有，否则这条测试拦不住东西
    assert 5 <= knocked_out <= 25


def test_simulated_intraday_knockout_still_counts_fixed_steps():
    """模拟路径没有时间戳，第 0 点是建仓价，之后每日恰好 4 根，取第 4k 点。"""
    for seed in range(30):
        prices = 100.0 + np.random.default_rng(seed).normal(
            0.0, 3.0, 4 * _KO_DAYS + 1)
        prices[0] = 100.0
        intraday = HedgeBacktest(
            _knockout_snowball(-1), prices, steps_per_day=4,
            multiplier=0).run()
        daily = HedgeBacktest(
            _knockout_snowball(-1), prices[::4], multiplier=0).run()
        for key in ("knocked_out", "ko_day", "ko_settle", "n_days"):
            assert intraday[key] == daily[key], f"seed={seed} {key}"
        assert len(intraday["prices"]) == 4 * daily["n_days"] + 1


@pytest.mark.parametrize(("close_3", "open_4", "ko_day"), [
    pytest.param(105.0, 102.0, 3, id="close-above-knocks-out"),
    pytest.param(102.0, 105.0, None, id="next-open-above-does-not"),
])
def test_csv_intraday_knockout_ignores_the_next_open(
        tmp_path, close_3, open_4, ko_day):
    """手算例子：敲出价 103，第 3 日收盘说了算，第 4 日第一根不参与。"""
    rows = [
        (f"{day.date()} {clock}",
         close_3 if (i, clock) == (3, "15:00")
         else open_4 if (i, clock) == (4, "10:30") else 100.0)
        for i, day in enumerate(pd.bdate_range("2024-01-02", periods=7), 1)
        for clock in _DAY_SESSION
    ]
    path = tmp_path / "intraday.csv"
    pd.DataFrame(rows, columns=["date", "close"]).to_csv(path, index=False)
    option = Option_SNB(
        "Opt_Snowball", s00=100.0, s0=100.0, K=100.0, KI=75.0, KO=103.0,
        T=6, sigma=0.2, coupon=0.12, coupon_ko=0.12, margin=0.0, act=1,
        cp=-1, sr=[], ko_observ=[3, 6], margin_call=True, r=0.0, q=0.0,
        nPath=200)

    result = HedgeBacktest.from_csv(option, str(path), multiplier=0).run()

    assert result["steps_per_day"] == 4
    assert result["ko_day"] == ko_day
    if ko_day is None:
        assert result["terminal_mode"] == "expiry"
    else:
        assert result["timestamps"][-1] == pd.Timestamp("2024-01-04 15:00")
        assert result["opt_value"][-1] == pytest.approx(
            100.0 * 0.12 * 3 / ANNUAL_DAYS)
