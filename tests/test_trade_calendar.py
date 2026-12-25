# _*_ coding: utf-8 _*_
"""交易日历的降级行为（回归）。

这几条守的是同一件事：**日历不够用时不能悄悄返回一段短的**。仓库预置的
``data/tradingday.csv`` 覆盖到 2027 年底，超期之后每一次单次回测都会走到这
里，而免安装版是 ``console=False``、``sys.stderr is None``，``warnings.warn``
在那儿是个静默 no-op——靠告警传递"日历该更新了"等于没有传递。
"""
from __future__ import annotations

import datetime
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pricing import trade_calendar, wind_data


@pytest.fixture
def offline_calendar(monkeypatch):
    """把两个联网源都掐掉，并保证不碰进程内缓存与真实文件。"""
    monkeypatch.setattr(trade_calendar, "_CACHE", None, raising=False)
    monkeypatch.setattr(
        trade_calendar, "_fetch_akshare",
        lambda: (_ for _ in ()).throw(RuntimeError("offline")))
    monkeypatch.setattr(
        trade_calendar, "_fetch_wind",
        lambda start, end: (_ for _ in ()).throw(RuntimeError("offline")))
    return trade_calendar


def test_insufficient_coverage_raises_instead_of_truncating(
        offline_calendar, monkeypatch):
    """覆盖不足 + 联网失败 = 报错，不能沿用旧日历返回短区间。"""
    local = np.arange(
        np.datetime64("2026-12-01"), np.datetime64("2027-01-01"),
        dtype="datetime64[D]")
    monkeypatch.setattr(trade_calendar, "_read_local", lambda: local)

    with pytest.raises(RuntimeError) as excinfo:
        trade_calendar.trade_days("2026-12-28", "2027-01-08")

    message = str(excinfo.value)
    # 报错必须说清"覆盖到哪天"和"改哪个文件"，否则用户只知道跑不了。
    assert "2026-12-31" in message
    assert "2027-01-08" in message
    assert trade_calendar._write_path() in message


def test_sufficient_coverage_still_works_offline(
        offline_calendar, monkeypatch):
    """区间落在本地文件之内时不受影响，也不该触发任何联网。"""
    local = np.arange(
        np.datetime64("2026-12-01"), np.datetime64("2027-01-01"),
        dtype="datetime64[D]")
    monkeypatch.setattr(trade_calendar, "_read_local", lambda: local)

    days = trade_calendar.trade_days("2026-12-28", "2026-12-31")
    np.testing.assert_array_equal(
        days, np.array(["2026-12-28", "2026-12-29", "2026-12-30",
                        "2026-12-31"], dtype="datetime64[D]"))


def test_fetch_survives_unwritable_cache(monkeypatch):
    """抓取成功、回写失败时必须继续使用抓取结果。

    ``_write_local`` 的异常此前一路冒到 ``load_calendar``，把"已经拿到正确
    日历"变成一次彻底失败——而只读的 ``.app`` 目录正是最常撞上这条的场景。
    """
    fetched = np.arange(
        np.datetime64("2026-12-01"), np.datetime64("2027-02-01"),
        dtype="datetime64[D]")
    monkeypatch.setattr(trade_calendar, "_CACHE", None, raising=False)
    monkeypatch.setattr(trade_calendar, "_read_local", lambda: None)
    monkeypatch.setattr(trade_calendar, "_fetch_akshare", lambda: fetched)

    def _boom(arr):
        raise PermissionError("read-only file system")

    monkeypatch.setattr(trade_calendar, "_write_local", _boom)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        days = trade_calendar.trade_days("2026-12-28", "2027-01-08")

    assert days[-1] == np.datetime64("2027-01-08")
    assert any("未能写入本地缓存" in str(w.message) for w in caught)


def test_frozen_build_writes_to_user_directory(monkeypatch):
    """冻结态回写到 ``~/.deltalab``，读取时可写副本优先于随包那份。

    ``.app`` 包与安装目录可能只读；结果池、逐 bar 缓存、运行日志三处早就是
    这个约定，交易日历此前是仓库里唯一还写在模块旁边的例外。
    """
    monkeypatch.setattr("sys.frozen", True, raising=False)
    write_path = trade_calendar._write_path()
    assert ".deltalab" in write_path
    assert trade_calendar._cache_paths()[0] == write_path
    # 随包那份仍然读得到，只是排在可写副本之后。
    assert len(trade_calendar._cache_paths()) > 1


def test_bundled_calendar_matches_the_announced_2027_closures():
    """随包日历的 2027 年要与上交所 2026-12-23 公布的休市安排逐日一致。"""
    closures = [
        ("2027-01-01", "2027-01-03"),   # 元旦
        ("2027-02-05", "2027-02-13"),   # 春节
        ("2027-04-03", "2027-04-05"),   # 清明节
        ("2027-05-01", "2027-05-05"),   # 劳动节
        ("2027-06-09", "2027-06-09"),   # 端午节
        ("2027-09-15", "2027-09-15"),   # 中秋节
        ("2027-10-01", "2027-10-07"),   # 国庆节
    ]
    # 调休上班的周末也休市，所以只需从工作日里去掉休市区间。
    expected = pd.bdate_range("2027-01-01", "2027-12-31")
    for first, last in closures:
        expected = expected[(expected < first) | (expected > last)]

    path = Path(trade_calendar.__file__).parents[1] / "data" / "tradingday.csv"
    days = pd.to_datetime(
        pd.read_csv(path, dtype=str)["trade_date"], format="%Y%m%d")

    assert len(expected) == 243
    assert list(days[days >= "2027-01-01"]) == list(expected)
    assert days.is_monotonic_increasing and days.is_unique


def _weekdays(first, last):
    return pd.bdate_range(first, last).to_numpy().astype("datetime64[D]")


@pytest.fixture
def wind_only(tmp_path, monkeypatch):
    """只有 Wind 能联网（免安装包没有 akshare），本地日历停在去年年底。

    返回 ``(今年, 本地日历, 读取已落盘日历的函数)``。
    """
    year = datetime.date.today().year
    saved = str(tmp_path / "tradingday.csv")
    monkeypatch.setattr(trade_calendar, "_CACHE", None)
    monkeypatch.setattr(trade_calendar, "_write_path", lambda: saved)
    monkeypatch.setattr(trade_calendar, "_cache_paths", lambda: [saved])

    def _no_akshare():
        raise ImportError("No module named 'akshare'")

    monkeypatch.setattr(trade_calendar, "_fetch_akshare", _no_akshare)
    monkeypatch.setattr(
        wind_data, "get_trade_dates",
        lambda first, last: list(pd.bdate_range(first, last)))
    local = _weekdays(f"{year - 2}-01-01", f"{year - 1}-12-31")
    trade_calendar._write_local(local)
    return year, local, trade_calendar._read_local


def test_wind_refresh_extends_the_calendar_and_keeps_its_history(wind_only):
    """Wind 只返回所问的那几天，不能拿它把整份日历覆盖掉。"""
    year, _local, read_saved = wind_only

    days = trade_calendar.trade_days(f"{year - 1}-12-28", f"{year}-01-08")

    np.testing.assert_array_equal(
        days, _weekdays(f"{year - 1}-12-28", f"{year}-01-08"))
    # 一次补到年底，不必每天再取一回。
    np.testing.assert_array_equal(
        read_saved(), _weekdays(f"{year - 2}-01-01", f"{year}-12-31"))


def test_days_beyond_this_year_from_wind_are_not_saved(wind_only):
    """往后年份的休市安排可能还没公布，写进文件会被以后的倒推当真。"""
    year, local, read_saved = wind_only

    days = trade_calendar.trade_days(f"{year - 1}-12-28", f"{year + 1}-01-08")

    assert days[-1] == np.datetime64(f"{year + 1}-01-08")
    np.testing.assert_array_equal(read_saved(), local)


def test_refresh_that_still_falls_short_is_an_error(wind_only, monkeypatch):
    """抓回来仍然不够时要报错，也不能拿它覆盖本地日历。"""
    year, local, read_saved = wind_only
    monkeypatch.setattr(trade_calendar, "_fetch_akshare", lambda: local)
    monkeypatch.setattr(
        wind_data, "get_trade_dates",
        lambda first, last: list(pd.bdate_range(first, f"{year}-01-05")))

    with pytest.raises(RuntimeError, match="交易日历只覆盖到"):
        trade_calendar.trade_days(f"{year - 1}-12-28", f"{year}-01-08")
    np.testing.assert_array_equal(read_saved(), local)


def test_newer_bundled_calendar_wins_over_an_older_refreshed_copy(
        tmp_path, monkeypatch):
    """装了新版之后，以前更新过的旧副本不能压住随包的新日历。"""
    refreshed, bundled = tmp_path / "refreshed.csv", tmp_path / "bundled.csv"
    monkeypatch.setattr(
        trade_calendar, "_cache_paths",
        lambda: [str(refreshed), str(bundled)])

    def _save(path, last):
        monkeypatch.setattr(trade_calendar, "_write_path", lambda: str(path))
        trade_calendar._write_local(_weekdays("2026-01-01", last))

    _save(refreshed, "2026-12-31")
    _save(bundled, "2027-12-31")
    assert trade_calendar._read_local()[-1] == np.datetime64("2027-12-31")

    # 反过来，更新过的那份更晚时仍然用它。
    _save(refreshed, "2028-12-29")
    assert trade_calendar._read_local()[-1] == np.datetime64("2028-12-29")

    # 空文件不算日历。
    refreshed.write_text("trade_date\n")
    assert trade_calendar._read_local()[-1] == np.datetime64("2027-12-31")
