"""Frame library of estimator method kwargs.

Execution converts a Polars X for estimators that cannot read Polars, but values
passed through ``fit_kwargs``/``fit_transform_kwargs``/... reach the estimator
method unchanged. The planner must therefore deliver them as pandas.
"""
import numpy as np
import pandas as pd
import polars as pl
import pytest
import skrub
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler

import stratum as st
from stratum.frontend._api import evaluate
from stratum.frontend._skrub_graph import get_data
from stratum.optimizer._optimize import optimize
from stratum.optimizer.logical._ops import BaseEstimatorOp
from stratum.optimizer.physical._conversion import ConversionOp, to_pandas
from stratum.optimizer.physical._representation import FrameLib, frame_lib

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
    np.testing.assert_array_equal(_as_pandas(result)["out"].to_numpy(),
                                  expected["out"].to_numpy())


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
