# _*_ coding: utf-8 _*_
"""后台执行：跑一次回测，或跑一轮策略优选。

两条链路形状相同——主线程收参数 → 起工作线程 → 结果经 ``after`` 回投主线程
渲染 → 统一收尾。放在一起是因为它们共用同一套任务状态（``_begin_job`` /
``_finish_job`` 仍在 ``BacktestApp``，全局只允许一个任务在跑），也共用取行情
那几步。

**测试补丁点在本模块，不在 gui_app。** ``recommend_by_rolling_history`` /
``recommend_by_contract_history_pool`` 这两个名字是从**这里**的全局取的，
测试要替身就得打在 ``deltalab_ui.runner`` 上；补在 ``gui_app`` 上不报错，只
会静默走真实计算，然后超时或出怪错。
"""

import copy
import datetime
import os
import sys
import threading
import time
from types import SimpleNamespace
from tkinter import messagebox

import numpy as np

import history_selection
from history_selection import HISTORY_PERIOD_DEFS
from pricing import ContractHistoryPool, HedgeBacktest, StrategyCase
from pricing.hedge_analysis import (
    DEFAULT_SELECTION_OBJECTIVE,
    SELECTION_OBJECTIVES,
    SelectionCancelled,
    recommend_by_contract_history_pool,
    recommend_by_rolling_history,
)
from pricing.hedge_backtest import (
    _infer_intraday_steps,
    _rescale_strategy_to_real_s0,
)

from deltalab_ui import snapshot_detail, wind_resolve
from deltalab_ui.view_history import HistoryViewMixin

import deltalab_log

_log = deltalab_log.get_logger(__name__.rsplit('.', 1)[-1])


class RunnerMixin:
    """回测与策略优选的执行链路；混入 ``BacktestApp``，不单独实例化。"""

    def _run_backtest(self):
        # 在主线程中收集所有 GUI 参数（tkinter 非线程安全）
        try:
            self._prepare_active_strategy_inputs()
            gui_state = self._collect_gui_state()
            self._validate_fixed_time_source_state(gui_state)
        except wind_resolve.CalendarNeedsRefresh as exc:
            return self._refresh_calendar_then(self._run_backtest, exc)
        except Exception as e:
            messagebox.showerror("参数错误", str(e))
            return False

        if not self._begin_job("backtest", "正在运行回测…"):
            return False
        self._progress.pack(fill="x", pady=(6, 0))
        self._progress.start(15)
        threading.Thread(target=self._backtest_worker, args=(gui_state,),
                         daemon=True).start()
        return True

    def _refresh_calendar_then(self, retry, reason):
        """日历没覆盖到数据截止日：后台联网更新一次，成功就接着做 ``retry``。"""
        if not self._begin_job("calendar", "交易日历不够新，正在联网更新…"):
            return False
        self._progress.pack(fill="x", pady=(6, 0))
        self._progress.start(15)

        def _finish(success):
            self._finish_job(
                "calendar", success=success,
                success_text="交易日历已更新",
                failure_text="交易日历更新失败  |  请查看错误信息")
            if not success:
                messagebox.showerror(
                    "参数错误", f"联网更新交易日历没有成功。\n\n{reason}")
                return
            self._sync_wind_entry_date()
            retry()

        def _work():
            try:
                wind_resolve.refresh_trading_calendar()
                success = True
            except Exception as exc:                       # noqa: BLE001
                _log.warning("交易日历更新失败：%s", exc)
                success = False
            self.after(0, lambda: _finish(success))

        threading.Thread(target=_work, daemon=True).start()
        return True

    def _run_history_recommendation(self):
        """用 CSV/Wind 真实历史执行独立的候选策略优选。"""
        if getattr(self, "_active_job", None) is not None:
            messagebox.showinfo("任务运行中", "已有任务正在运行，请等待其完成。")
            return False
        try:
            # 在同步带宽和读取其它表单前先拦截模拟来源；禁用按钮之外仍保留
            # 这道入口校验，防止快捷键、旧页面控件或直接调用绕过。
            source_var = getattr(self, "_source_var", None)
            if source_var is not None:
                history_selection.validate_source(
                    {"source": source_var.get()})
            history_state = self._collect_history_state()
            selected_lookbacks = history_selection.normalize_lookbacks(
                history_state.get("history_lookbacks"))
            history_state["history_lookbacks"] = selected_lookbacks
            self._refresh_history_base_summary()
            history_selection.validate_source(history_state)
        except Exception as exc:
            messagebox.showerror("策略优选不可用", str(exc))
            return False

        period_labels = {
            key: label for key, label in HISTORY_PERIOD_DEFS}
        selected_text = "、".join(
            period_labels[key] for key in selected_lookbacks)
        # 中止标志必须在 _begin_job **之前**换新：_begin_job 内部会调
        # _sync_history_button_state，那一刻若 self._history_cancel_event 还挂着
        # 上一轮已 set() 的 Event，按钮会被判成"正在中止"而写成禁用态——本轮
        # 之后不再有 sync，于是整轮都停不掉。上面的 _active_job 检查保证此刻
        # 没有任务在跑，换掉它不会误伤。
        self._history_cancel_event = threading.Event()
        if not self._begin_job(
                "history",
                f"正在使用真实历史行情执行批量优选（{selected_text}）…"):
            return False
        # 与单次回测、结构扫描、分段重放共用同一条进度条：全应用只有一个
        # 长任务指示器，任务名由底部状态栏给出。
        self._progress.configure(mode="indeterminate")
        self._progress.pack(fill="x", pady=(6, 0))
        self._progress.start(15)
        _log.info(
            "策略优选开始 | 来源=%s 标的=%s 区间=%s~%s 粒度=%s | "
            "结构=%s/%s | 周期=%s | 数量=%s 乘数=%s 成本率=%s 收盘兜底=%s",
            history_state.get("source"), history_state.get("wind_code"),
            history_state.get("wind_start"), history_state.get("wind_end"),
            history_state.get("wind_bar_size"),
            history_state.get("cls_name"), history_state.get("subtype"),
            "、".join(selected_lookbacks),
            history_state.get("quantity"), history_state.get("multiplier"),
            history_state.get("tc_rate"),
            history_state.get("force_day_close_hedge"))
        self._history_started_at = time.monotonic()
        threading.Thread(
            target=self._history_recommendation_worker,
            args=(history_state,), daemon=True,
        ).start()
        return True

    def _cancel_history_recommendation(self):
        """请求中止正在跑的策略优选。只置标志，收尾仍由 worker 走完。"""
        event = getattr(self, "_history_cancel_event", None)
        if event is None or event.is_set():
            return False
        event.set()
        self._set_status("正在中止策略优选…  |  会在当前候选跑完后停下")
        button = getattr(self, "_history_btn", None)
        if button is not None:
            try:
                button.configure(state="disabled")
            except Exception:                          # noqa: BLE001
                pass
        return True

    @staticmethod
    def _rescale_strategy_cases(cases, ratio):
        """为已重定基的当前路径复制策略，保留原 cases 供历史代理段使用。"""
        return [
            StrategyCase(
                case.name,
                _rescale_strategy_to_real_s0(case.strategy, ratio),
                copy.deepcopy(case.metadata),
            )
            for case in cases
        ]

    @staticmethod
    def _comparison_backtest_kwargs(bt):
        return {
            "tc_rate": bt.tc_rate,
            "position": wind_resolve.normalize_position(bt.position),
            "quantity": bt.quantity,
            "multiplier": bt.multiplier,
            "steps_per_day": bt.steps_per_day,
            "slippage_bps": bt.slippage_bps,
            "force_day_close_hedge": bool(
                getattr(bt, "force_day_close_hedge", False)),
        }

    @staticmethod
    def _series_with_backtest_timestamps(bt):
        if getattr(bt, "timestamps", None) is None:
            return np.asarray(bt.prices, dtype=float)
        import pandas as pd
        return pd.Series(
            np.asarray(bt.prices, dtype=float),
            index=pd.DatetimeIndex(bt.timestamps), name="close",
        )

    @staticmethod
    def _load_wind_contract_history_pool(gs, cancel_event=None,
                                         on_progress=None):
        """按分析截止日的历史主力映射加载同品种具体合约行情。

        逐合约请求 Wind 是整轮里唯一一段**只等不算**的时间，短则几秒、长则
        几分钟（合约多、粒度细时）。此前这段既不报进度也不看中止标志——而
        按钮在 _begin_job 时就已经变成「■ 停止优选」，用户点下去毫无反应。
        现在每个合约之间检查一次：Wind 的单次请求本身不可打断，所以中止的
        粒度就是一个合约。
        """
        import pandas as pd
        from pricing.wind_data import (
            get_close_prices,
            get_intraday_close,
            get_main_contract_history,
        )

        product_code = str(gs["wind_code"]).strip().upper()
        start_date = wind_resolve.parse_wind_date(
            gs["wind_start"], "历史行情起始日")
        end_date = wind_resolve.parse_wind_date(
            gs["wind_end"], "历史分析截至日")
        mapping = get_main_contract_history(
            product_code, start_date.isoformat(), end_date.isoformat())
        # 严格区间只加载本次所选最长证据区间内真实出现的主力合约。
        # 区间之前只为 Day 0 锚点留出必要历史，不能再因代理期限 T 把行情扩
        # 到证据区间之外。下面仍加上 warmup_days 是留给引擎的 realized 通
        # 路——本页 σ 恒取输入值，它恒为 0。
        history_lookbacks = history_selection.normalize_lookbacks(
            gs.get("history_lookbacks"))
        evidence_days = max(history_lookbacks.values())
        evidence_mapping = mapping.iloc[-min(evidence_days, len(mapping)):]
        contract_codes = list(dict.fromkeys(evidence_mapping.astype(str)))
        warmup_days = wind_resolve.history_realized_warmup_days(gs)
        prehistory_span = wind_resolve.calendar_span_for_trading_days(
            warmup_days + 1)
        bar_label = gs.get("wind_bar_size", "日频")
        contract_prices = {}
        contract_load_errors = {}
        for loaded, contract_code in enumerate(contract_codes):
            if cancel_event is not None and cancel_event.is_set():
                raise SelectionCancelled("取数阶段被用户中止")
            if on_progress is not None:
                on_progress(loaded, len(contract_codes), contract_code)
            main_dates = evidence_mapping.index[
                evidence_mapping.astype(str).eq(contract_code)]
            if not len(main_dates):
                continue
            contract_start = max(
                start_date,
                pd.Timestamp(main_dates[0]).date()
                - datetime.timedelta(days=prehistory_span),
            )
            contract_end = min(
                end_date, pd.Timestamp(main_dates[-1]).date())
            if contract_start >= contract_end:
                contract_load_errors[contract_code] = (
                    f"可用请求区间不足：{contract_start} 至 {contract_end}")
                continue
            try:
                if bar_label == "日频":
                    prices = get_close_prices(
                        contract_code,
                        contract_start.isoformat(), contract_end.isoformat(),
                        "",
                    )
                else:
                    prices = get_intraday_close(
                        contract_code,
                        contract_start.isoformat(), contract_end.isoformat(),
                        bar_size=bar_label.removesuffix("min"), adjust="",
                    )
            except Exception as exc:
                contract_load_errors[contract_code] = str(exc)
                continue
            if len(prices) < 2:
                contract_load_errors[contract_code] = (
                    f"仅返回 {len(prices)} 个价格点")
                continue
            contract_prices[contract_code] = prices

        if not contract_prices:
            detail = next(iter(contract_load_errors.values()), "未返回行情")
            raise ValueError(
                f"{product_code} 在分析截止日前没有可用的具体主力合约行情："
                f"{detail}")
        return ContractHistoryPool(
            product_code=product_code,
            main_contract_by_date=mapping,
            contract_prices=contract_prices,
            main_contract_asof=str(mapping.iloc[-1]),
            contract_load_errors=contract_load_errors,
        )

    @staticmethod
    def _contract_pool_backtest_context(gs, pool):
        """用最近可用具体合约构造候选配置上下文，不请求连续合约行情。"""
        selected = None
        for contract_code in reversed(
                pool.main_contract_by_date.astype(str).tolist()):
            selected = pool.contract_prices.get(contract_code.upper())
            if selected is not None:
                break
        if selected is None:
            selected = next(iter(pool.contract_prices.values()))
        timestamps = getattr(selected, "index", None)
        spd = (
            _infer_intraday_steps(timestamps)
            if timestamps is not None else 1)
        return SimpleNamespace(
            timestamps=timestamps,
            steps_per_day=max(1, int(spd)),
            tc_rate=float(gs.get("tc_rate", 0.0)),
            position=wind_resolve.normalize_position(
                gs.get("position", 1)),
            quantity=float(gs.get("quantity", 1.0)),
            multiplier=float(gs.get("multiplier", 0.0)),
            slippage_bps=float(gs.get("slippage_bps", 0.0)),
            force_day_close_hedge=bool(
                gs.get("force_day_close_hedge", False)),
        )

    @staticmethod
    def _load_full_history_for_recommendation(gs, base_bt, cancel_event=None,
                                              on_progress=None):
        """返回未被单个期权期限裁剪的完整历史价格。

        ``cancel_event`` / ``on_progress`` 只透传给品种池那条——它是唯一会
        发多次请求的路径。单序列只有一次 Wind 调用，请求本身不可打断，能做
        的只是在发出之前再看一眼中止标志。
        """
        history_selection.validate_source(gs)
        if cancel_event is not None and cancel_event.is_set():
            raise SelectionCancelled("取数阶段被用户中止")
        if gs.get("source") == "wind":
            from pricing.wind_data import classify_wind_history_code
            classification = classify_wind_history_code(gs.get("wind_code"))
            if classification["mode"] == "product_pool":
                return RunnerMixin._load_wind_contract_history_pool(
                    gs, cancel_event=cancel_event, on_progress=on_progress)
        retained_meta = getattr(base_bt, "_gui_meta", {}) or {}
        retained_source = retained_meta.get("source")
        if retained_source is not None and retained_source != gs.get("source"):
            raise ValueError(
                "历史行情缓存来源与本次任务来源不一致，已拒绝继续择优。")
        retained = getattr(base_bt, "_full_price_history", None)
        if retained is not None:
            return retained.copy()

        src = gs.get("source")
        if src == "csv":
            import pandas as pd
            path = gs.get("csv_path")
            frame = pd.read_csv(path, parse_dates=[0], index_col=0)
            price_col = gs.get("csv_col", "close")
            if price_col not in frame.columns:
                raise ValueError(
                    f"列 {price_col!r} 不在 CSV 中，可用列: {list(frame.columns)}")
            return frame[price_col].dropna().astype(float)
        if src == "wind":
            from pricing.wind_data import classify_wind_history_code
            classification = classify_wind_history_code(gs["wind_code"])
            adjust = "" if classification.get("is_futures_contract") else "F"
            bar_label = gs.get("wind_bar_size", "日频")
            if bar_label == "日频":
                from pricing.wind_data import get_close_prices
                return get_close_prices(
                    gs["wind_code"], gs["wind_start"], gs["wind_end"], adjust)
            from pricing.wind_data import get_intraday_close
            bar_size = bar_label.removesuffix("min")
            return get_intraday_close(
                gs["wind_code"], gs["wind_start"], gs["wind_end"],
                bar_size=bar_size, adjust=adjust,
            )
        # 来源白名单已在函数入口验证；保留防御性分支以免未来新增来源时
        # 未同步实现完整历史读取。
        raise ValueError(f"尚未实现数据来源 {src!r} 的完整历史读取。")

    @staticmethod
    def _history_recommendation_source_label(gs, history=None):
        """生成随任务快照传递的真实行情来源标签，避免渲染时读取 GUI。"""
        history_selection.validate_source(gs)
        if gs["source"] == "csv":
            filename = os.path.basename(gs.get("csv_path", "")) or "未命名文件"
            return f"CSV · {filename} · {gs.get('csv_col', 'close')}"
        if isinstance(history, ContractHistoryPool):
            failed_count = len(history.contract_load_errors)
            failed_text = f"（另 {failed_count} 个加载失败）" if failed_count else ""
            mapping_asof = str(history.main_contract_by_date.index[-1])[:10]
            return (
                f"Wind 品种样本池 · {history.product_code} · 请求截至 "
                f"{gs.get('wind_end', '—')} · 主力映射截至 {mapping_asof} = "
                f"{history.main_contract_asof} · "
                f"{len(history.contract_prices)} 个历史合约{failed_text} · "
                f"{gs.get('wind_bar_size', '日频')}")
        if gs["source"] == "wind":
            from pricing.wind_data import classify_wind_history_code
            classification = classify_wind_history_code(gs.get("wind_code"))
            if classification.get("is_futures_contract"):
                return (
                    f"Wind 单合约（不自动汇集） · {classification['code']} · "
                    f"{gs.get('wind_start', '—')} 至 {gs.get('wind_end', '—')} · "
                    f"{gs.get('wind_bar_size', '日频')}")
        return (
            f"Wind · {gs.get('wind_code', '—')} · "
            f"{gs.get('wind_start', '—')} 至 {gs.get('wind_end', '—')} · "
            f"{gs.get('wind_bar_size', '日频')}"
        )

    def _make_history_progress_callback(self, period_labels):
        """造一个进度回调：worker 线程调用，内部回投主线程更新进度条。

        计费单元是一次 ``HedgeBacktest.run()``（一段 × 一个候选）。各段长度
        基本都等于合约期限 T（只有最老那一段可能是残段），因此单元之间工作
        量近似相等，剩余时间按"已完成单元的平均耗时 × 剩余单元数"线性外推
        是站得住的。

        节流：一次典型优选约 200 个单元、跑十几分钟，本来就稀疏；这里再按
        120 ms 去抖，防止候选表或分段数将来变大时把 tk 事件队列灌满。末尾
        单元不去抖，保证进度条能走到满格。
        """
        state = {"started": None, "last_emit": 0.0, "switched": False}

        def _callback(progress):
            now = time.monotonic()
            if state["started"] is None:
                state["started"] = now
            if not state["switched"]:
                state["switched"] = True

                def _to_determinate():
                    self._progress.stop()
                    # 进度条按**成本份额**走，所以刻度取 1000 份而不是单元数。
                    self._progress.configure(
                        mode="determinate", maximum=1000, value=0)
                    self._progress_label.pack(fill="x")
                self.after(0, _to_determinate)
            last = progress.done >= progress.total
            if not last and now - state["last_emit"] < 0.12:
                return
            state["last_emit"] = now

            # 进度与剩余时间都按成本权重算，不按单元数：单元之间的工作量能
            # 差二十倍（段长越长、每次定价的剩余期限也越长）。按单元数算的
            # 话，T=243 的五档各占进度条 1/5，而真实成本比接近 1:3.4:9:16:21
            # ——进度条走到 80% 时其实只跑了一半墙钟，ETA 也随之低估四倍。
            done_share = progress.fraction
            elapsed = now - state["started"]
            finished_weight = max(0.0, progress.done_weight)
            if progress.done > 2 and elapsed > 0 and finished_weight > 0:
                remain = (elapsed / finished_weight) * max(
                    0.0, progress.total_weight - finished_weight)
                eta = (f"  ·  预计剩余 "
                       f"{RunnerMixin._format_duration(remain)}")
            else:
                eta = ""
            text = (f"策略优选  {period_labels.get(progress.label, progress.label)}  "
                    f"{progress.done}/{progress.total}{eta}")
            self.after(0, lambda v=int(done_share * 1000), s=text: (
                self._progress.configure(value=v),
                self._progress_label.configure(text=s),
            ))

        return _callback

    def _make_history_period_callback(self, period_labels):
        """每跑完一档周期就把它的领先候选报到状态栏。

        这一档的名次此后**不会再变**——名次按周期分组算，周期之间零耦合。
        而五档是从便宜到贵跑的：近周只占 1.1% 的工作量、近月 5.5%、近季
        19.1%、近半年 46.1%。也就是说跑完 5.5% 就已经有两档最终结论，
        跑完 46% 有四档。一轮要十几分钟，把已成定局的部分早点交出去，
        用户可以据此决定是不是还要等下去（不等就按「停止优选」）。
        """
        done = []

        def _callback(label, ranking):
            leader = RunnerMixin._leading_candidate(ranking)
            if leader is None:
                return
            done.append(f"{period_labels.get(label, label)}：{leader}")
            _log.info("周期完成 | %s 领先候选=%s | 已用 %.1f s",
                      label, leader, RunnerMixin._elapsed_since_start(self))
            text = "已出结果 —— " + "；".join(done)
            self.after(0, lambda t=text: self._set_status(t))

        return _callback

    @staticmethod
    def _leading_candidate(ranking):
        """取一档排名里的头名；表为空或缺列时返回 None（只用于显示）。"""
        if ranking is None or getattr(ranking, "empty", True):
            return None
        try:
            table = (ranking.sort_values("rank")
                     if "rank" in ranking.columns else ranking)
            return str(table["strategy"].iloc[0])
        except Exception:                              # noqa: BLE001
            return None

    def _make_history_fetch_callback(self):
        """取数阶段的进度：只更新状态栏文案，不动进度条。

        这一段是「只等不算」——Wind 请求的耗时既不可预估也不可分割，做成
        determinate 进度条只会给出一个假的百分比。报「第几个 / 共几个合约」
        足以说明它在动、以及还剩多少，用户据此决定要不要按停止。
        """
        state = {"last_emit": 0.0}

        def _callback(loaded, total, contract_code):
            now = time.monotonic()
            if loaded and now - state["last_emit"] < 0.2:
                return
            state["last_emit"] = now
            text = (f"正在加载历史行情  {loaded + 1}/{total}  "
                    f"（{contract_code}）…")
            self.after(0, lambda t=text: self._set_status(t))

        return _callback

    @staticmethod
    def _format_duration(seconds):
        """把秒数说成人话；进度条旁边不该出现 '183.4s'。"""
        seconds = int(max(0, seconds))
        if seconds < 60:
            return f"{seconds} 秒"
        minutes, secs = divmod(seconds, 60)
        if minutes < 60:
            return f"{minutes} 分 {secs:02d} 秒"
        hours, minutes = divmod(minutes, 60)
        return f"{hours} 小时 {minutes:02d} 分"

    def _history_recommendation_worker(self, gs):
        try:
            history_selection.validate_source(gs)
            history_lookbacks = history_selection.normalize_lookbacks(
                gs.get("history_lookbacks"))
            # 排名依据在任务启动时随其它参数一起冻结，结果页据此展示。
            objective = gs.get(
                "history_objective", DEFAULT_SELECTION_OBJECTIVE)
            if objective not in SELECTION_OBJECTIVES:
                raise ValueError(f"未知排名依据: {objective!r}")
            # 类级派发：本模块的 worker 在测试里是拿 SimpleNamespace 当
            # self 调的（见 tests/test_gui_strategy_state.py 的
            # _history_worker_fixture），假 self 上没有这个方法。回调体只在
            # 真 App 里被触发，因此把 self 传进闭包即可。
            period_labels = {key: label for key, label in HISTORY_PERIOD_DEFS}
            progress_cb = RunnerMixin._make_history_progress_callback(
                self, period_labels)
            period_cb = RunnerMixin._make_history_period_callback(
                self, period_labels)
            fetch_cb = RunnerMixin._make_history_fetch_callback(self)
            original_option = gs["cfg"]["build"](gs["subtype"], gs["params"])
            is_product_pool = False
            if gs.get("source") == "wind":
                from pricing.wind_data import classify_wind_history_code
                is_product_pool = (
                    classify_wind_history_code(gs.get("wind_code"))["mode"]
                    == "product_pool")

            if is_product_pool:
                # 品种代码直接读取逐日主力映射和具体合约，不把连续合约行情
                # 作为隐式前置依赖，也不重复下载整段连续分钟数据。
                history = self._load_full_history_for_recommendation(
                    gs, None,
                    cancel_event=getattr(self, "_history_cancel_event", None),
                    on_progress=fetch_cb)
                if not isinstance(history, ContractHistoryPool):
                    raise TypeError("期货品种代码未返回历史具体合约样本池")
                base_bt = RunnerMixin._contract_pool_backtest_context(gs, history)
                cases, notes = self._strategy_cases_for_history(gs, base_bt)
                kwargs = self._comparison_backtest_kwargs(base_bt)
                # 各历史合约可能有不同的完整日 Bar 数；由样本池逐合约推导。
                kwargs.pop("steps_per_day", None)
                recommendations, ranking, window_results = (
                    recommend_by_contract_history_pool(
                        original_option, history, cases, kwargs,
                        lookbacks=history_lookbacks,
                        objective=objective,
                        progress_callback=progress_cb,
                        cancel_event=getattr(
                            self, "_history_cancel_event", None),
                    )
                )
            else:
                # CSV、股票/ETF 与明确具体合约仍是单一标的历史；建立一条与
                # 当前策略无关的基准行情/期权对象以复用其真实采样信息。
                base_state = copy.deepcopy(gs)
                base_state["strategy_name"] = "close_to_close"
                base_bt = self._build_backtest(base_state)
                cases, notes = self._strategy_cases_for_history(gs, base_bt)
                kwargs = self._comparison_backtest_kwargs(base_bt)
                history = self._load_full_history_for_recommendation(
                    gs, base_bt,
                    cancel_event=getattr(self, "_history_cancel_event", None),
                    on_progress=fetch_cb)
                recommendations, ranking, window_results = (
                    recommend_by_rolling_history(
                        original_option, history, cases, kwargs,
                        lookbacks=history_lookbacks,
                        steps_per_day=base_bt.steps_per_day,
                        objective=objective,
                        progress_callback=progress_cb,
                        cancel_event=getattr(
                            self, "_history_cancel_event", None),
                        period_callback=period_cb,
                    )
                )
            history_selection.validate_payload(
                recommendations, ranking, window_results)
            # 趁 bar 级结果还在手里落盘：渲染之后它们就被释放了，之后想看
            # 某段明细只能重跑（620 ms/段）。现在写一次约 10 ms/段，读回
            # 只要 3 ms。仍在 worker 线程里，不挡界面。
            HistoryViewMixin._cache_history_bars(window_results)
            source_label = RunnerMixin._history_recommendation_source_label(
                gs, history)

            # 投递前先把结果扣在 self 上。此前它只活在下面这个 lambda 的
            # 闭包里：渲染一抛异常，十几分钟的计算连同 gzip 后仅 137 KB 的
            # 结果包一起没了，只能重跑。留一份的成本可以忽略。
            self._history_pending_result = {
                "recommendations": recommendations,
                "ranking": ranking,
                "notes": notes,
                "window_results": window_results,
                "source_label": source_label,
                "history_state": gs,
                "objective": objective,
            }
            self.after(
                0,
                lambda: self._deliver_history_recommendation(
                    recommendations, ranking, notes, window_results,
                    source_label, gs),
            )
        except SelectionCancelled:
            # 用户按了停止：不是错误，不弹框，也不写成失败。
            self.after(0, RunnerMixin._cancelled_history_recommendation.__get__(
                self, type(self)))
        except Exception:
            import traceback
            err_msg = traceback.format_exc()
            _log.error(err_msg)
            self.after(0, lambda message=err_msg: self._fail_history_recommendation(
                message))

    def _deliver_history_recommendation(
            self, recommendations, ranking, notes=None, window_results=None,
            source_label=None, history_state=None):
        """在主线程完成渲染；只有视图真正构建成功后才报告完成。"""
        success = False
        try:
            history_selection.validate_payload(
                recommendations, ranking, window_results)
            self._show_history_recommendation(
                recommendations, ranking, notes, source_label,
                window_results, history_state)
            self._latest_history_state = (
                snapshot_detail.copy_snapshot_gui_state(history_state)
                if history_state is not None else None)
            self._latest_history_source_label = source_label
            self._history_pending_result = None
            success = True
        except Exception:
            import traceback
            err_msg = traceback.format_exc()
            _log.error(err_msg)
            RunnerMixin._offer_to_rescue_history_result(self, err_msg)
        finally:
            self._finish_history_recommendation(success)

    def _offer_to_rescue_history_result(self, err_msg):
        """渲染失败时，把还在内存里的结果提议存盘，而不是直接丢掉。

        这轮优选可能跑了十几分钟，而结果包 gzip 后只有一百多 KB。渲染出错
        多半是展示层的问题，数字本身是好的——至少要给用户一条不重跑的路。
        """
        pending = getattr(self, "_history_pending_result", None)
        if not pending:
            messagebox.showerror("历史择优展示失败", err_msg)
            return
        rescued = messagebox.askyesno(
            "展示失败，是否保存原始结果？",
            "渲染这轮优选结果时出错，但计算已经完成、数字还在内存里。\n\n"
            "要把它存成结果包吗？存下来之后可以在「载入」里打开，"
            "不必重跑。\n\n"
            f"错误详情：\n{str(err_msg).strip().splitlines()[-1][:200]}",
            parent=self)
        if not rescued:
            self._history_pending_result = None
            return
        try:
            path = RunnerMixin._save_rescued_history_result(self, pending)
        except Exception as exc:                       # noqa: BLE001
            messagebox.showerror(
                "抢救保存失败", f"{exc}\n\n原始错误：\n{err_msg}")
            return
        finally:
            self._history_pending_result = None
        messagebox.showinfo(
            "已保存", f"原始结果已存为 {os.path.basename(path)}，"
            "可在「载入」里打开。")

    @staticmethod
    def _save_rescued_history_result(app, pending):
        """把 worker 留下的结果直接组包落盘，不经过展示层。

        ``window_summary`` 与 ``replay_index`` 是渲染过程中派生的，这里没有，
        传 None——包本身仍可载入，只是少了那两项派生信息。
        """
        import history_store

        payload = history_store.build_payload(
            ranking=pending["ranking"],
            window_summary=None,
            history_state=pending["history_state"],
            source_label=pending["source_label"],
            objective=pending["objective"],
            notes=pending["notes"],
            label="渲染失败抢救",
            replay_index=None,
        )
        path = history_store.save_result(payload, enforce=False)
        history_store.enforce_limit()
        return path

    @staticmethod
    def _elapsed_since_start(app):
        started = getattr(app, "_history_started_at", None)
        return (time.monotonic() - started) if started else float("nan")

    def _cancelled_history_recommendation(self):
        """用户中止后的收尾：走同一条 _finish_job，只是文案不同。"""
        _log.info("策略优选已中止 | 已用 %.1f s",
                  RunnerMixin._elapsed_since_start(self))
        self._finish_job(
            "history", success=False,
            success_text="",
            failure_text="策略优选已中止  |  未产生结果，可改参数后重跑",
        )

    def _fail_history_recommendation(self, message):
        messagebox.showerror("历史择优失败", message)
        self._finish_history_recommendation(False)

    def _finish_history_recommendation(self, success=True):
        _log.info("策略优选%s | 总耗时 %.1f s",
                  "完成" if success else "失败",
                  RunnerMixin._elapsed_since_start(self))
        self._finish_job(
            "history", success=success,
            success_text="策略优选完成  |  可在排名表选中策略后应用到左侧参数",
            failure_text="历史择优失败  |  请查看错误信息",
        )

    def _backtest_worker(self, gui_state):
        try:
            bt = self._build_backtest(gui_state)
            bt.run()

            # 模拟模式下进行蒙特卡洛多路径分析
            multi_stats = None
            src = gui_state["source"]
            if src == "simulate":
                n_paths = int(gui_state.get("n_paths") or 500)
                if n_paths > 1:
                    params = gui_state["params"]
                    s0 = float(gui_state["s0"])
                    seed = int(gui_state["seed"])
                    T_days = params.get("T_days") or params.get("T") or 20
                    sigma_impl = params.get("sigma", 0.18)
                    r = params.get("r", 0.03)
                    q = params.get("q", 0.03)
                    real_vol_str = gui_state["real_vol"]
                    sigma_real = float(real_vol_str) if real_vol_str else sigma_impl
                    spd_mc = int(gui_state.get("steps_per_day", 1))
                    paths = HedgeBacktest.simulate_multi_paths(
                        s0, sigma_real, T_days, n_paths=n_paths,
                        r=r, q=q, seed=seed, steps_per_day=spd_mc)

                    # 切换为确定进度条
                    def _switch_to_determinate():
                        self._progress.stop()
                        self._progress.configure(mode="determinate", maximum=n_paths, value=0)
                        self._progress_label.configure(text=f"蒙特卡洛模拟: 0/{n_paths}")
                        self._progress_label.pack(fill="x")
                    self.after(0, _switch_to_determinate)

                    def _on_progress(done, total):
                        self.after(0, lambda d=done, t=total: (
                            self._progress.configure(value=d),
                            self._progress_label.configure(text=f"蒙特卡洛模拟: {d}/{t}"),
                        ))

                    multi_stats = bt.run_multi(paths, progress_callback=_on_progress)

            self.after(
                0,
                lambda: self._deliver_backtest_result(
                    bt, multi_stats, gui_state),
            )
        except Exception:
            import traceback
            err_msg = traceback.format_exc()
            _log.error(err_msg)
            self.after(
                0, lambda message=err_msg: self._fail_backtest(message))

    def _deliver_backtest_result(self, bt, multi_stats, gui_state):
        """在主线程原子地渲染并登记最新结果，避免假成功状态。"""
        success = False
        try:
            state_copy = snapshot_detail.copy_snapshot_gui_state(gui_state)
            self._show_results(bt, multi_stats)
            self._latest_backtest = bt
            self._latest_backtest_state = state_copy
            self._latest_retained_result_id = None
            success = True
        except Exception:
            import traceback
            err_msg = traceback.format_exc()
            _log.error(err_msg)
            messagebox.showerror("回测结果展示失败", err_msg)
        finally:
            self._finish_run(success)

    def _fail_backtest(self, message):
        messagebox.showerror("回测失败", message)
        self._finish_run(False)

    def _finish_run(self, success=True):
        self._finish_job(
            "backtest", success=success,
            success_text="回测完成  |  可保留当前结果，随后修改策略或参数继续回测",
            failure_text="回测失败  |  请查看错误信息",
        )
