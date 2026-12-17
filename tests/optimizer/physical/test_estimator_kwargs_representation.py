"""Frame library of estimator method kwargs.

Execution converts a Polars X for estimators that cannot read Polars, but values
passed through ``fit_kwargs``/``fit_transform_kwargs``/... reach the estimator
method unchanged. The planner must therefore deliver them as pandas.
"""
from unittest.mock import patch

import numpy as np
import pandas as pd
import polars as pl
import pytest
import skrub
from lightgbm import LGBMRegressor
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from skrub._apply_to_sub_frame import ApplyToSubFrame

import stratum as st
import stratum.optimizer._op_utils as op_utils
from stratum.frontend._api import evaluate, grid_search
from stratum.frontend._skrub_graph import get_data
from stratum.optimizer._optimize import optimize
from stratum.optimizer.logical._ops import BaseEstimatorOp
from stratum.optimizer.physical._conversion import ConversionOp, to_pandas
from stratum.optimizer.physical._representation import FrameLib, frame_lib
from stratum.optimizer.physical._transform_execs import (
    NumpyStandardScalerExec,
    StratumFusedTableVectorizer,
)

FRAME = pd.DataFrame({
    "ticket": ["A", "B", "C", "A", "D", "B"],
    "x": [1.0, -2.0, 3.0, -4.0, 5.0, 6.0],
    "w": [1.0, 2.0, 0.5, 3.0, 1.5, 2.5],
})
EXTRA = pd.DataFrame({"ticket": ["A", "E"]})


class TicketFrequency(TransformerMixin, BaseEstimator):
    """A user-defined transformer that combines X with a pandas-only kwarg."""

    def fit(self, X, y=None, *, extra_tickets):
        self.counts_ = pd.concat([X["ticket"], extra_tickets]).value_counts()
        return self

    def fit_transform(self, X, y=None, *, extra_tickets):
        return self.fit(X, y, extra_tickets=extra_tickets).transform(X)

    def transform(self, X):
        return X["ticket"].map(self.counts_).fillna(0).to_frame("frequency")


class AddByLabel(TransformerMixin, BaseEstimator):
    """A user-defined transformer that aligns its kwarg with X by index label."""

    def fit(self, X, y=None, *, offset):
        return self

    def fit_transform(self, X, y=None, *, offset):
        return (X["x"] + offset).to_frame("out")

    def transform(self, X):
        return X[["x"]]


class AddCoerced(TransformerMixin, BaseEstimator):
    """A user-defined transformer that builds a Series on X's index from offset."""

    def fit(self, X, y=None, *, offset):
        return self

    def fit_transform(self, X, y=None, *, offset):
        return (X["x"] + pd.Series(offset, index=X.index)).to_frame("out")

    def transform(self, X):
        return X[["x"]]


class AddWeight(TransformerMixin, BaseEstimator):
    """A user-defined transformer that pairs X with a kwarg aligned on X.index."""

    def fit(self, X, y=None, *, w):
        return self

    def fit_transform(self, X, y=None, *, w):
        return pd.DataFrame({"x": X["x"], "w": pd.Series(w, index=X.index)})

    def transform(self, X):
        return pd.DataFrame({"x": X["x"], "w": 0.0}, index=X.index)


class DuckConcatTransformer:
    """A non-BaseEstimator transformer whose fit requires pandas inputs."""

    def get_params(self, deep=True):
        return {}

    def set_params(self, **params):
        return self

    def fit(self, X, y=None, *, extra_tickets):
        self.counts_ = pd.concat([X["ticket"], extra_tickets]).value_counts()
        return self

    def fit_transform(self, X, y=None, *, extra_tickets):
        return self.fit(X, y, extra_tickets=extra_tickets).transform(X)

    def transform(self, X):
        return X["ticket"].map(self.counts_).fillna(0).to_frame("frequency")


@pytest.fixture
def sources(tmp_path):
    frame_path, extra_path = tmp_path / "frame.parquet", tmp_path / "extra.parquet"
    FRAME.to_parquet(frame_path)
    EXTRA.to_parquet(extra_path)
    with skrub.config_context(eager_data_ops=False):
        yield (st.as_data_op(str(frame_path)).skb.apply_func(pd.read_parquet),
               st.as_data_op(str(extra_path)).skb.apply_func(pd.read_parquet))


def _greedy(plan):
    with st.config(scheduler=True, implementation_selector="greedy"):
        ops = optimize(plan, env=get_data(plan))[0]
        return ops, evaluate(plan)


def _default(plan):
    with st.config(scheduler=True):
        return evaluate(plan)


def _as_pandas(value):
    return to_pandas(value) if isinstance(value, (pl.DataFrame, pl.Series)) else value


def _kwarg_inputs(ops):
    estimator = next(op for op in ops if isinstance(op, BaseEstimatorOp))
    return [estimator.inputs[k] for k in sorted(estimator.kwargs_input_indices())]


def test_kwargs_of_a_pandas_only_estimator_are_converted_to_pandas(sources):
    frame, extra = sources
    plan = frame.skb.apply(TicketFrequency(), no_wrap=True,
                           fit_transform_kwargs={"extra_tickets": extra["ticket"]})
    ops, result = _greedy(plan)
    [kwarg] = _kwarg_inputs(ops)
    assert isinstance(kwarg, ConversionOp) and kwarg.target is FrameLib.PANDAS
    pd.testing.assert_frame_equal(_as_pandas(result), _default(plan), check_dtype=False)


def test_kwargs_whose_index_labels_matter_keep_their_producer_on_pandas(sources):
    # The filtered Series keeps pandas labels 1 and 3, which the transformer
    # aligns with X. A Polars filter followed by a conversion would renumber them.
    frame, _ = sources
    offset = frame["x"][frame["x"] < 0]
    plan = frame.skb.apply(AddByLabel(), no_wrap=True,
                           fit_transform_kwargs={"offset": offset})
    ops, result = _greedy(plan)
    [kwarg] = _kwarg_inputs(ops)
    assert not isinstance(kwarg, ConversionOp)
    assert frame_lib(kwarg) is FrameLib.PANDAS
    expected = _default(plan)
    assert expected["out"].isna().tolist() == [True, False, True, False, True, True]
    pd.testing.assert_frame_equal(_as_pandas(result), expected, check_dtype=False)


@pytest.mark.parametrize("estimator_cls", [AddByLabel, AddCoerced])
def test_filtered_x_and_kwarg_preserve_index_labels(sources, estimator_cls):
    frame, _ = sources
    neg = frame[frame["x"] < 0]
    plan = neg[["x"]].skb.apply(estimator_cls(), no_wrap=True,
                                fit_transform_kwargs={"offset": neg["w"]})
    ops, result = _greedy(plan)
    expected = _default(plan)
    estimator = next(op for op in ops if isinstance(op, BaseEstimatorOp))
    assert not isinstance(estimator.inputs[0], ConversionOp)
    assert frame_lib(estimator.inputs[0]) is FrameLib.PANDAS
    [kwarg] = _kwarg_inputs(ops)
    assert not isinstance(kwarg, ConversionOp)
    assert frame_lib(kwarg) is FrameLib.PANDAS
    assert expected.index.tolist() == [1, 3]
    pd.testing.assert_frame_equal(_as_pandas(result), expected, check_dtype=False)


def test_grid_search_with_index_aligned_kwarg_matches_default_and_skrub(tmp_path):
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": rng.normal(size=60), "w": rng.normal(size=60)})
    df["t"] = 3 * df["x"] + 2 * df["w"] + rng.normal(scale=0.5, size=60)
    path = tmp_path / "cv.parquet"
    df.to_parquet(path)
    with skrub.config_context(eager_data_ops=False):
        data = st.as_data_op(str(path)).skb.apply_func(pd.read_parquet)
        y = data["t"].skb.mark_as_y()
        X = data[["x", "w"]].skb.mark_as_X(
            cv=KFold(3, shuffle=True, random_state=0), split_kwargs={})
        feats = X[["x"]].skb.apply(
            AddWeight(), no_wrap=True, fit_transform_kwargs={"w": X["w"]})
        plan = feats.skb.apply(Ridge(), y=y)

        skrub_scores = plan.skb.make_grid_search(
            fitted=True, refit=False, scoring="r2").results_["mean_test_score"]
        with st.config(implementation_selector="default"):
            default_scores = grid_search(plan, scoring="r2").results_["scores"]
        with st.config(implementation_selector="greedy"):
            greedy_scores = grid_search(plan, scoring="r2").results_["scores"]
    np.testing.assert_allclose(default_scores, skrub_scores)
    np.testing.assert_allclose(greedy_scores, default_scores)


def test_lgbm_with_polars_y_and_sample_weight_succeeds_under_greedy(tmp_path):
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        "x": rng.normal(size=100),
        "w": np.abs(rng.normal(size=100)) + 0.1,
    })
    df["y"] = 2 * df["x"] + rng.normal(scale=0.5, size=100)
    path = tmp_path / "lgbm.parquet"
    df.to_parquet(path)
    with skrub.config_context(eager_data_ops=False):
        data = st.as_data_op(str(path)).skb.apply_func(pd.read_parquet)
        filt = data[data["x"] > -0.5]
        eval_plan = filt.skb.apply(
            LGBMRegressor(n_estimators=5, random_state=0, verbose=-1),
            y=filt["y"],
            fit_kwargs={"sample_weight": filt["w"]},
        )
        _, greedy_preds = _greedy(eval_plan)
        np.testing.assert_allclose(greedy_preds, _default(eval_plan))

        y = data["y"].skb.mark_as_y()
        X = data[["x", "w"]].skb.mark_as_X(
            cv=KFold(3, shuffle=True, random_state=0), split_kwargs={})
        cv_plan = X.skb.apply(
            LGBMRegressor(n_estimators=5, random_state=0, verbose=-1),
            y=y,
            fit_kwargs={"sample_weight": X["w"]},
        )
        with st.config(implementation_selector="default"):
            default_scores = grid_search(
                cv_plan, scoring="neg_mean_squared_error").results_["scores"]
        with st.config(implementation_selector="greedy"):
            greedy_scores = grid_search(
                cv_plan, scoring="neg_mean_squared_error").results_["scores"]
    np.testing.assert_allclose(greedy_scores, default_scores)


def test_swapped_stratum_adapters_keep_kwargs_on_polars(sources):
    frame, _ = sources
    scaler_plan = frame[["x"]].skb.apply(
        StandardScaler(with_mean=False),
        fit_transform_kwargs={"sample_weight": frame["w"]},
    )
    scaler_ops, scaler_res = _greedy(scaler_plan)
    assert any(isinstance(op, NumpyStandardScalerExec) for op in scaler_ops)
    [scaler_kwarg] = _kwarg_inputs(scaler_ops)
    assert not isinstance(scaler_kwarg, ConversionOp)
    assert frame_lib(scaler_kwarg) is FrameLib.POLARS
    np.testing.assert_allclose(_as_pandas(scaler_res).to_numpy(),
                               _default(scaler_plan).to_numpy())

    tv_plan = frame[["ticket", "x"]].skb.apply(
        skrub.TableVectorizer(),
        fit_kwargs={"extra": frame["w"]},
    )
    tv_ops, tv_res = _greedy(tv_plan)
    assert any(isinstance(op, StratumFusedTableVectorizer) for op in tv_ops)
    assert frame_lib(
        next(op for op in tv_ops if isinstance(op, StratumFusedTableVectorizer)).inputs[0]
    ) is FrameLib.POLARS
    # Compare values only: output column names of the greedy TableVectorizer
    # differ from skrub's independently of kwargs.
    np.testing.assert_allclose(_as_pandas(tv_res).to_numpy(),
                               _default(tv_plan).to_numpy())

    tv_unsupervised = frame[["ticket", "x"]].skb.apply(
        skrub.TableVectorizer(),
        unsupervised=True,
        fit_transform_kwargs={"y": frame["w"]},
    )
    tv_u_ops, tv_u_res = _greedy(tv_unsupervised)
    assert any(isinstance(op, StratumFusedTableVectorizer) for op in tv_u_ops)
    [tv_kwarg] = _kwarg_inputs(tv_u_ops)
    assert not isinstance(tv_kwarg, ConversionOp)
    assert frame_lib(tv_kwarg) is FrameLib.POLARS
    np.testing.assert_allclose(_as_pandas(tv_u_res).to_numpy(),
                               _default(tv_unsupervised).to_numpy())


def test_nested_apply_to_duck_transformer_gets_pandas_kwargs(sources):
    frame, extra = sources
    nested = ApplyToSubFrame(ApplyToSubFrame(DuckConcatTransformer()))
    plan = frame.skb.apply(
        nested, no_wrap=True,
        fit_transform_kwargs={"extra_tickets": extra["ticket"]},
    )
    ops, result = _greedy(plan)
    [kwarg] = _kwarg_inputs(ops)
    assert isinstance(kwarg, ConversionOp) and kwarg.target is FrameLib.PANDAS
    pd.testing.assert_frame_equal(_as_pandas(result), _default(plan), check_dtype=False)


def test_kwargs_input_indices_scales_linearly_during_selection(sources):
    frame, _ = sources
    orig_indices = BaseEstimatorOp.kwargs_input_indices
    orig_iter = op_utils._iter_operand_refs
    visits = 0

    def counted(value):
        nonlocal visits
        if isinstance(value, op_utils.OperandRef):
            visits += 1
        yield from orig_iter(value)

    def measured(self):
        with patch.object(op_utils, "_iter_operand_refs", counted):
            return orig_indices(self)

    with patch.object(BaseEstimatorOp, "kwargs_input_indices", measured):
        for n in (16, 64):
            plan = frame.skb.apply(
                AddByLabel(), no_wrap=True,
                fit_transform_kwargs={"offset": [frame["w"] + i for i in range(n)]},
            )
            with st.config(scheduler=True, implementation_selector="greedy"):
                visits = 0
                optimize(plan, env=get_data(plan))[0]
                assert visits == n


def test_kwargs_of_a_polars_capable_estimator_stay_on_polars(sources):
    frame, _ = sources
    plan = frame[["x"]].skb.apply(StandardScaler(),
                                  fit_transform_kwargs={"sample_weight": frame["w"]})
    ops, result = _greedy(plan)
    [kwarg] = _kwarg_inputs(ops)
    assert not isinstance(kwarg, ConversionOp)
    assert frame_lib(kwarg) is FrameLib.POLARS
    # Compare values only: output column names of the greedy StandardScaler
    # differ from skrub's independently of kwargs.
    np.testing.assert_allclose(_as_pandas(result).to_numpy(), _default(plan).to_numpy())
