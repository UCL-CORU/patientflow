"""Visualisation utilities for evaluating patient flow predictions.

This module provides functions for creating visualizations to evaluate the accuracy
and performance of patient flow predictions, particularly focusing on comparing
observed versus expected values.

Functions
---------
plot_deltas : function
    Plot histograms of observed minus expected values
plot_arrival_delta_single_instance : function
    Plot comparison between observed arrivals and expected arrival rates
plot_arrival_delta_timelines : function
    Plot per-day delta timelines with an embedded final-delta histogram
plot_arrival_deltas : function
    Plot histograms of final arrival deltas, one panel per prediction clock
"""

from collections import OrderedDict
from datetime import date as _date, timedelta, datetime, time
from typing import List, Mapping, Optional, Sequence, Tuple, Union
from patientflow.calculate.arrival_rates import time_varying_arrival_rates
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import math
from patientflow.viz.utils import format_prediction_time, pyplot_show_if


PredictionTime = Tuple[int, int]
PredictionWindowSpec = Union[timedelta, Mapping[PredictionTime, timedelta]]


def plot_deltas(
    results1,
    results2=None,
    title1=None,
    title2=None,
    suptitle="Histograms of Observed - Expected Values",
    xlabel="Observed minus expected",
    media_file_path=None,
    file_name=None,
    return_figure=False,
    *,
    show: bool = False,
):
    """Plot histograms of observed minus expected values.

    Creates a grid of histograms showing the distribution of differences between
    observed and expected values for different prediction times. Optionally compares
    two sets of results side by side.

    Parameters
    ----------
    results1 : dict
        First set of results containing observed and expected values for different
        prediction times. Keys are prediction times, values are dicts with 'observed'
        and 'expected' arrays.
    results2 : dict, optional
        Second set of results for comparison, following the same format as results1.
    title1 : str, optional
        Title for the first set of results.
    title2 : str, optional
        Title for the second set of results.
    suptitle : str, default="Histograms of Observed - Expected Values"
        Super title for the entire plot.
    xlabel : str, default="Observed minus expected"
        Label for the x-axis of each histogram.
    media_file_path : Path, optional
        Path where the plot should be saved. If provided, saves the plot as a PNG file.
    file_name : str, optional
        Custom filename to use when saving the plot. If not provided, defaults to "observed_vs_expected.png".
    return_figure : bool, default=False
        If True, returns the matplotlib figure object instead of displaying it.
    show : bool, default=False
        If True, call ``matplotlib.pyplot.show()`` when not returning the figure.

    Returns
    -------
    matplotlib.figure.Figure or None
        The figure object if return_figure is True, otherwise None.

    Notes
    -----
    The function creates a grid of histograms with a maximum of 5 columns.
    Each histogram shows the distribution of differences between observed and
    expected values for a specific prediction time. A red dashed line at x=0
    indicates where observed equals expected.
    """
    # Calculate the number of subplots needed
    num_plots = len(results1)

    # Calculate the number of rows and columns for the subplots
    num_cols = min(5, num_plots)  # Maximum of 5 columns
    num_rows = math.ceil(num_plots / num_cols)

    if results2:
        num_rows *= 2  # Double the number of rows if we have two result sets

    # Set a minimum width for the figure
    min_width = 8  # minimum width in inches
    width = max(min_width, 4 * num_cols)
    height = 4 * num_rows

    # Create the plot
    fig, axes = plt.subplots(num_rows, num_cols, figsize=(width, height), squeeze=False)
    fig.suptitle(suptitle, fontsize=14)

    # Flatten the axes array
    axes = axes.flatten()

    def plot_results(results, start_index, result_title, global_min, global_max):
        # Convert prediction times to minutes for sorting
        prediction_times_sorted = sorted(
            results.items(),
            key=lambda x: int(x[0].split("_")[-1][:2]) * 60
            + int(x[0].split("_")[-1][2:]),
        )

        # Create symmetric bins around zero
        bins = np.arange(global_min, global_max + 2) - 0.5

        for i, (_prediction_time, values) in enumerate(prediction_times_sorted):
            observed = np.array(values["observed"])
            expected = np.array(values["expected"])
            difference = observed - expected

            ax = axes[start_index + i]

            ax.hist(difference, bins=bins, edgecolor="black", alpha=0.7)
            ax.axvline(x=0, color="r", linestyle="--", linewidth=1)

            # Format the prediction time
            formatted_time = format_prediction_time(_prediction_time)

            # Combine the result_title and formatted_time
            if result_title:
                ax.set_title(f"{result_title} {formatted_time}")
            else:
                ax.set_title(formatted_time)

            ax.set_xlabel(xlabel)
            ax.set_ylabel("Frequency")
            ax.set_xlim(global_min - 0.5, global_max + 0.5)

    # Calculate global min and max differences for consistent x-axis across both result sets
    all_differences = []

    # Gather all differences for consistent x-axis scaling
    for results in [results1] + ([results2] if results2 else []):
        for _, values in results.items():
            observed = np.array(values["observed"])
            expected = np.array(values["expected"])
            differences = observed - expected
            all_differences.extend(differences)

    # Find the symmetric range around zero
    abs_max = max(abs(min(all_differences)), abs(max(all_differences)))
    global_min = -math.ceil(abs_max)
    global_max = math.ceil(abs_max)

    # Plot the first results set
    plot_results(results1, 0, title1, global_min, global_max)

    # Plot the second results set if provided
    if results2:
        plot_results(results2, num_plots, title2, global_min, global_max)

    # Hide any unused subplots
    for j in range(num_plots * (2 if results2 else 1), len(axes)):
        fig.delaxes(axes[j])

    plt.tight_layout()

    if media_file_path:
        if file_name:
            plt.savefig(media_file_path / file_name, dpi=300)
        else:
            plt.savefig(media_file_path / "observed_vs_expected.png", dpi=300)

    if return_figure:
        return fig
    else:
        pyplot_show_if(show)
        plt.close()


def _prepare_arrival_data(
    df,
    prediction_time,
    snapshot_date,
    prediction_window,
    yta_time_interval,
    arrival_datetime_col: str = "arrival_datetime",
):
    """Helper function to prepare arrival data for plotting."""
    prediction_time_obj = time(hour=prediction_time[0], minute=prediction_time[1])
    snapshot_datetime = pd.Timestamp(
        datetime.combine(snapshot_date, prediction_time_obj), tz="UTC"
    )

    default_date = datetime(2024, 1, 1)
    default_datetime = pd.Timestamp(
        datetime.combine(default_date, prediction_time_obj), tz="UTC"
    )

    df_copy = df.copy()
    if arrival_datetime_col in df_copy.columns:
        df_copy = df_copy.set_index(arrival_datetime_col)
    elif isinstance(df_copy.index, pd.DatetimeIndex):
        if (
            df_copy.index.name is not None
            and df_copy.index.name != arrival_datetime_col
        ):
            raise ValueError(
                f"Arrival data index is named {df_copy.index.name!r}; "
                f"expected {arrival_datetime_col!r}."
            )
    else:
        raise ValueError(
            f"Arrival data must include column {arrival_datetime_col!r} "
            "or a DatetimeIndex."
        )

    # Ensure the index is timezone-aware to match snapshot_datetime
    if df_copy.index.tz is None:
        df_copy.index = df_copy.index.tz_localize("UTC")

    return df_copy, snapshot_datetime, default_datetime, prediction_time_obj


def _calculate_arrival_rates(
    df_copy, prediction_time_obj, prediction_window, yta_time_interval
):
    """Helper function to calculate arrival rates and prepare time points."""
    arrival_rates = time_varying_arrival_rates(
        df_copy, yta_time_interval=yta_time_interval
    )
    end_time = (
        datetime.combine(datetime.min, prediction_time_obj) + prediction_window
    ).time()

    mean_arrival_rates = {
        k: v
        for k, v in arrival_rates.items()
        if (k >= prediction_time_obj and k < end_time)
        or (
            end_time < prediction_time_obj
            and (k >= prediction_time_obj or k < end_time)
        )
    }

    return mean_arrival_rates


def _prepare_arrival_times(mean_arrival_rates, prediction_time_obj, default_date):
    """Helper function to prepare arrival times for plotting."""
    arrival_times_piecewise = []
    for t in mean_arrival_rates.keys():
        if t < prediction_time_obj:
            dt = datetime.combine(default_date + timedelta(days=1), t)
        else:
            dt = datetime.combine(default_date, t)
        if dt.tzinfo is None:
            dt = pd.Timestamp(dt, tz="UTC")
        arrival_times_piecewise.append(dt)

    arrival_times_piecewise.sort()
    return arrival_times_piecewise


def _calculate_cumulative_rates(arrival_times_piecewise, mean_arrival_rates):
    """Helper function to calculate cumulative arrival rates."""
    cumulative_rates = []
    current_sum = 0
    for t in arrival_times_piecewise:
        rate = mean_arrival_rates[t.time()]
        current_sum += rate
        cumulative_rates.append(current_sum)
    return cumulative_rates


def _create_combined_timeline(
    default_datetime, arrival_times_plot, prediction_window, arrival_times_piecewise
):
    """Helper function to create combined timeline for plotting."""
    all_times = sorted(
        set(
            [default_datetime]
            + arrival_times_plot
            + [default_datetime + prediction_window]
            + arrival_times_piecewise
        )
    )
    if all_times[0] != default_datetime:
        all_times = [default_datetime] + all_times
    return all_times


def _plot_arrival_delta_chart(
    ax,
    all_times,
    delta,
    prediction_time,
    prediction_window,
    snapshot_date,
    show_only_delta=False,
):
    """Helper function to plot arrival delta chart."""
    ax.step(all_times, delta, where="post", label="Actual - Expected", color="red")
    ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
    ax.set_xlabel("Time")
    ax.set_ylabel("Difference (Actual - Expected)")
    ax.set_title(
        f"Difference Between Actual and Expected Arrivals in the "
        f"{int(prediction_window.total_seconds() / 3600)} hours after "
        f"{format_prediction_time(prediction_time)} on {snapshot_date}"
    )
    ax.legend()


def _format_time_axis(ax, all_times):
    """Helper function to format time axis."""
    ax.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%H:%M"))
    min_time = min(all_times)
    max_time = max(all_times)
    hourly_ticks = pd.date_range(start=min_time, end=max_time, freq="h")
    ax.set_xticks(hourly_ticks)
    ax.set_xlim(left=min_time)


def plot_arrival_delta_single_instance(
    df,
    prediction_time,
    snapshot_date,
    prediction_window: timedelta,
    yta_time_interval: timedelta = timedelta(minutes=15),
    show_delta=True,
    show_only_delta=False,
    media_file_path=None,
    file_name=None,
    return_figure=False,
    fig_size=(10, 4),
    *,
    arrival_datetime_col: str = "arrival_datetime",
    show: bool = False,
):
    """Plot comparison between observed arrivals and expected arrival rates.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing arrival data
    prediction_time : tuple
        (hour, minute) of prediction time
    snapshot_date : datetime.date
        Date to analyze
    prediction_window : int
        Prediction window in minutes
    show_delta : bool, default=True
        If True, plot the difference between actual and expected arrivals
    show_only_delta : bool, default=False
        If True, only plot the delta between actual and expected arrivals
    yta_time_interval : int, default=15
        Time interval in minutes for calculating arrival rates
    media_file_path : Path, optional
        Path to save the plot
    file_name : str, optional
        Custom filename to use when saving the plot. If not provided, defaults to "arrival_comparison.png"
    return_figure : bool, default=False
        If True, returns the figure instead of displaying it
    fig_size : tuple, default=(10, 4)
        Figure size as (width, height) in inches
    arrival_datetime_col : str, default="arrival_datetime"
        Column name for arrival timestamps, or the name of a ``DatetimeIndex``.
    show : bool, default=False
        If True, call ``matplotlib.pyplot.show()`` when not returning the figure.

    Returns
    -------
    matplotlib.figure.Figure or None
        The figure object if return_figure is True, otherwise None
    """
    # Prepare data
    df_copy, snapshot_datetime, default_datetime, prediction_time_obj = (
        _prepare_arrival_data(
            df,
            prediction_time,
            snapshot_date,
            prediction_window,
            yta_time_interval,
            arrival_datetime_col=arrival_datetime_col,
        )
    )

    # Get arrivals within the prediction window
    arrivals = df_copy[
        (df_copy.index > snapshot_datetime)
        & (df_copy.index <= snapshot_datetime + prediction_window)
    ]

    # Sort arrivals by time and create cumulative count
    arrivals = arrivals.sort_index()
    arrivals["cumulative_count"] = range(1, len(arrivals) + 1)

    # Calculate arrival rates and prepare time points
    mean_arrival_rates = _calculate_arrival_rates(
        df_copy, prediction_time_obj, prediction_window, yta_time_interval
    )

    # Prepare arrival times
    arrival_times_piecewise = _prepare_arrival_times(
        mean_arrival_rates, prediction_time_obj, default_date=datetime(2024, 1, 1)
    )

    # Calculate cumulative rates
    cumulative_rates = _calculate_cumulative_rates(
        arrival_times_piecewise, mean_arrival_rates
    )

    # Create figure with subplots if showing delta
    if show_delta and not show_only_delta:
        fig, (ax1, ax2) = plt.subplots(
            2, 1, figsize=(fig_size[0], fig_size[1] * 2), sharex=True
        )
        ax = ax1
    else:
        plt.figure(figsize=fig_size)
        ax = plt.gca()

    # Ensure arrivals index is timezone-aware
    if arrivals.index.tz is None:
        arrivals.index = arrivals.index.tz_localize("UTC")

    # Convert arrival times to use default date for plotting
    arrival_times_plot = [
        default_datetime + (t - snapshot_datetime) for t in arrivals.index
    ]

    # Create combined timeline
    all_times = _create_combined_timeline(
        default_datetime, arrival_times_plot, prediction_window, arrival_times_piecewise
    )

    # Interpolate both actual and expected to the combined timeline
    actual_counts = np.interp(
        [t.timestamp() for t in all_times],
        [
            t.timestamp()
            for t in [default_datetime]
            + arrival_times_plot
            + [default_datetime + prediction_window]
        ],
        [0]
        + list(arrivals["cumulative_count"])
        + [arrivals["cumulative_count"].iloc[-1] if len(arrivals) > 0 else 0],
    )

    expected_counts = np.interp(
        [t.timestamp() for t in all_times],
        [t.timestamp() for t in arrival_times_piecewise],
        cumulative_rates,
    )

    # Calculate delta
    delta = actual_counts - expected_counts
    delta[0] = 0  # Ensure delta starts at 0

    if not show_only_delta:
        # Plot actual and expected arrivals
        ax.step(
            [default_datetime]
            + arrival_times_plot
            + [default_datetime + prediction_window],
            [0]
            + list(arrivals["cumulative_count"])
            + [arrivals["cumulative_count"].iloc[-1] if len(arrivals) > 0 else 0],
            where="post",
            label="Actual Arrivals",
        )
        ax.scatter(
            arrival_times_piecewise,
            cumulative_rates,
            label="Expected Arrivals",
            color="orange",
        )

        ax.set_xlabel("Time")
        ax.set_title(
            f"Cumulative Arrivals in the {int(prediction_window.total_seconds() / 3600)} hours after {format_prediction_time(prediction_time)} on {snapshot_date}"
        )
        ax.legend()

    if show_delta or show_only_delta:
        if show_only_delta:
            _plot_arrival_delta_chart(
                ax, all_times, delta, prediction_time, prediction_window, snapshot_date
            )
        else:
            _plot_arrival_delta_chart(
                ax2, all_times, delta, prediction_time, prediction_window, snapshot_date
            )
        plt.tight_layout()

    # Format time axis for all subplots
    for ax in plt.gcf().get_axes():
        _format_time_axis(ax, all_times)

    if media_file_path:
        filename = file_name if file_name else "arrival_comparison.png"
        plt.savefig(media_file_path / filename, dpi=300)

    if return_figure:
        return fig
    else:
        pyplot_show_if(show)
        plt.close()


def _prepare_common_values(prediction_time):
    """Helper function to prepare common values used across all dates."""
    prediction_time_obj = time(hour=prediction_time[0], minute=prediction_time[1])
    default_date = datetime(2024, 1, 1)
    default_datetime = pd.Timestamp(
        datetime.combine(default_date, prediction_time_obj), tz="UTC"
    )
    return prediction_time_obj, default_datetime


def _resolve_predictor_filter_key(arrival_rate_model, filter_key):
    weights = getattr(arrival_rate_model, "weights", None)
    if not isinstance(weights, dict) or len(weights) == 0:
        raise ValueError("arrival_rate_model.weights is empty; has the model been fit?")
    if filter_key is None:
        if len(weights) == 1:
            return next(iter(weights.keys()))
        raise ValueError(
            "filter_key is required when arrival_rate_model.weights has more than one "
            f"key (e.g. multiple fitted services). Available keys: {sorted(weights.keys())}."
        )
    if filter_key not in weights:
        raise ValueError(
            f"filter_key '{filter_key}' is not recognized in arrival_rate_model.weights. "
            f"Available keys: {sorted(weights.keys())}."
        )
    return filter_key


def _predictor_rates_for_window(
    arrival_rate_model,
    filter_key: str,
    prediction_time: tuple,
    prediction_window: timedelta,
    snapshot_date: _date,
    strict_prediction_date: bool = False,
) -> "OrderedDict[time, float]":
    import warnings

    weights = arrival_rate_model.weights[filter_key]
    arrival_rates_dict = weights.get("arrival_rates_dict")
    if arrival_rates_dict is None:
        raise ValueError(
            f"No arrival_rates_dict found under filter '{filter_key}' on the "
            "supplied arrival_rate_model. Has the model been fit?"
        )
    by_weekday = weights.get("arrival_rates_by_weekday")

    if by_weekday is None:
        message = (
            "arrival_rate_model was fit without weekday stratification "
            f"(filter '{filter_key}'). Pooled arrival rates will be used as "
            "the expected baseline for every snapshot date."
        )
        if strict_prediction_date:
            raise ValueError(message)
        warnings.warn(message, UserWarning, stacklevel=3)

    yta_time_interval = arrival_rate_model.yta_time_interval
    Ntimes = int(prediction_window / yta_time_interval)
    anchor = datetime.combine(
        snapshot_date, time(hour=prediction_time[0], minute=prediction_time[1])
    )

    rates: "OrderedDict[time, float]" = OrderedDict()
    for i in range(Ntimes):
        dt_i = anchor + i * yta_time_interval
        t_i = dt_i.time()
        if by_weekday is not None:
            d_i = dt_i.weekday()
            rates[t_i] = by_weekday[d_i][t_i]
        else:
            rates[t_i] = arrival_rates_dict[t_i]
    return rates


def _normalize_prediction_times(
    prediction_times: Union[PredictionTime, Sequence[PredictionTime]],
) -> List[PredictionTime]:
    """Return prediction clocks as a list of ``(hour, minute)`` tuples."""
    if (
        isinstance(prediction_times, tuple)
        and len(prediction_times) == 2
        and isinstance(prediction_times[0], (int, np.integer))
        and isinstance(prediction_times[1], (int, np.integer))
    ):
        return [(int(prediction_times[0]), int(prediction_times[1]))]
    return [(int(h), int(m)) for h, m in prediction_times]


def _window_for_prediction_time(
    prediction_window: PredictionWindowSpec, prediction_time: PredictionTime
) -> timedelta:
    """Resolve the prediction window for a single clock."""
    if isinstance(prediction_window, timedelta):
        return prediction_window
    if prediction_time in prediction_window:
        return prediction_window[prediction_time]
    raise KeyError(
        f"No prediction window for prediction_time={prediction_time!r}. "
        f"Available keys: {sorted(prediction_window.keys())}."
    )


def _final_arrival_deltas_for_clock(
    df,
    prediction_time: PredictionTime,
    snapshot_dates,
    prediction_window: timedelta,
    yta_time_interval: timedelta,
    *,
    arrival_rate_model=None,
    filter_key: Optional[str] = None,
    strict_prediction_date: bool = False,
    arrival_datetime_col: str = "arrival_datetime",
) -> List[float]:
    """Return final (observed − expected) arrival deltas for every snapshot date.

    Quiet days with no arrivals still contribute ``0 − expected_total``. See
    ``_arrival_counts_for_clock`` for the counts behind each delta.
    """
    counts = _arrival_counts_for_clock(
        df,
        prediction_time,
        snapshot_dates,
        prediction_window,
        yta_time_interval,
        arrival_rate_model=arrival_rate_model,
        filter_key=filter_key,
        strict_prediction_date=strict_prediction_date,
        arrival_datetime_col=arrival_datetime_col,
    )
    return [observed - expected for observed, expected in counts]


def _arrival_counts_for_clock(
    df,
    prediction_time: PredictionTime,
    snapshot_dates,
    prediction_window: timedelta,
    yta_time_interval: timedelta,
    *,
    arrival_rate_model=None,
    filter_key: Optional[str] = None,
    strict_prediction_date: bool = False,
    arrival_datetime_col: str = "arrival_datetime",
) -> List[Tuple[float, float]]:
    """Return ``(observed, expected)`` arrivals in the window for each snapshot date.

    Observed counts arrivals after the prediction moment and up to the end of
    the window. Expected is the sum of the arrival rates over the window: the
    model's weekday rates when ``arrival_rate_model`` has them, its pooled
    rates otherwise, or rates pooled from ``df`` when no model is given. Pairs
    follow the order of ``snapshot_dates``; quiet days give ``(0.0, expected)``.

    Parameters
    ----------
    df : pandas.DataFrame
        Arrivals, with ``arrival_datetime_col`` as a column or as the index.
    prediction_time : tuple of int
        ``(hour, minute)`` of the prediction moment.
    snapshot_dates : sequence of datetime.date
        Dates to count.
    prediction_window : timedelta
        Length of the window after the prediction moment.
    yta_time_interval : timedelta
        Rate grid. Used only when rates are pooled from ``df``.
    arrival_rate_model : IncomingAdmissionPredictor, optional
        Fitted model whose stored rates give the expected counts.
    filter_key : str, optional
        ``weights`` key of ``arrival_rate_model`` to read. Required when the
        model has more than one key.
    strict_prediction_date : bool, default=False
        Raise instead of falling back to pooled model rates when the model
        has no weekday rates.
    arrival_datetime_col : str, default="arrival_datetime"
        Arrival timestamp column or index name.

    Returns
    -------
    list of tuple of float
        One ``(observed, expected)`` pair per snapshot date.
    """
    if arrival_rate_model is not None:
        resolved_filter_key = _resolve_predictor_filter_key(
            arrival_rate_model, filter_key
        )
    else:
        resolved_filter_key = None

    prediction_time_obj, _ = _prepare_common_values(prediction_time)
    counts: List[Tuple[float, float]] = []

    for snapshot_date in snapshot_dates:
        df_copy, snapshot_datetime, _, _ = _prepare_arrival_data(
            df,
            prediction_time,
            snapshot_date,
            prediction_window,
            yta_time_interval,
            arrival_datetime_col=arrival_datetime_col,
        )

        arrivals = df_copy[
            (df_copy.index > snapshot_datetime)
            & (df_copy.index <= snapshot_datetime + pd.Timedelta(prediction_window))
        ]
        actual_total = float(len(arrivals))

        if arrival_rate_model is not None:
            mean_arrival_rates = _predictor_rates_for_window(
                arrival_rate_model,
                resolved_filter_key,
                prediction_time,
                prediction_window,
                snapshot_date,
                strict_prediction_date=strict_prediction_date,
            )
        else:
            mean_arrival_rates = _calculate_arrival_rates(
                df_copy, prediction_time_obj, prediction_window, yta_time_interval
            )

        expected_total = float(sum(mean_arrival_rates.values()))
        counts.append((actual_total, expected_total))

    return counts


def _symmetric_integer_delta_limits(
    all_deltas: Sequence[float],
) -> Tuple[int, int]:
    """Return ``(global_min, global_max)`` as a symmetric integer range about zero."""
    if not all_deltas:
        return 0, 0
    abs_max = max(abs(min(all_deltas)), abs(max(all_deltas)))
    limit = int(math.ceil(abs_max))
    return -limit, limit


def _plot_final_delta_histogram(
    ax,
    final_deltas: Sequence[float],
    *,
    title: str,
    global_min: int,
    global_max: int,
    show_ylabel: bool = True,
) -> None:
    """Draw an integer-centred histogram of final arrival deltas on ``ax``.

    Uses the same styling as ``plot_deltas``: shared integer bins centred on
    whole numbers, black edges, and a red dashed line at zero.
    """
    ax.set_title(title)
    if not final_deltas:
        ax.set_xlim(global_min - 0.5, global_max + 0.5)
        return

    bins = np.arange(global_min, global_max + 2) - 0.5
    ax.hist(final_deltas, bins=bins, edgecolor="black", alpha=0.7)
    ax.axvline(x=0, color="r", linestyle="--", linewidth=1)
    ax.set_xlabel("Final Difference (Actual - Expected)")
    if show_ylabel:
        ax.set_ylabel("Frequency")
    ax.set_xlim(global_min - 0.5, global_max + 0.5)


def _resolve_arrival_rate_baseline(
    arrival_rate_model,
    predictor,
    yta_time_interval: timedelta,
    filter_key: Optional[str],
    *,
    caller_name: str,
):
    """Validate model args and return ``(model, filter_key, baseline_source)``."""
    if predictor is not None and arrival_rate_model is not None:
        raise ValueError(
            "Pass only one of arrival_rate_model= or predictor=, not both."
        )
    if predictor is not None:
        arrival_rate_model = predictor

    if arrival_rate_model is None:
        return None, None, "pooled rates (from dataframe)"

    model_interval = getattr(arrival_rate_model, "yta_time_interval", None)
    if model_interval is None:
        raise ValueError(
            "arrival_rate_model.yta_time_interval is not set; has the model been fit?"
        )
    if model_interval != yta_time_interval:
        raise ValueError(
            f"yta_time_interval mismatch: {caller_name} was called with "
            f"{yta_time_interval!r} but arrival_rate_model.yta_time_interval is "
            f"{model_interval!r}. Pass yta_time_interval=arrival_rate_model."
            "yta_time_interval to silence this error."
        )
    resolved_filter_key = _resolve_predictor_filter_key(arrival_rate_model, filter_key)
    baseline_source = (
        "weekday-specific rates (from fitted model)"
        if arrival_rate_model.weights[resolved_filter_key].get(
            "arrival_rates_by_weekday"
        )
        is not None
        else "pooled rates (from fitted model)"
    )
    return arrival_rate_model, resolved_filter_key, baseline_source


def plot_arrival_delta_timelines(
    df,
    prediction_time: PredictionTime,
    snapshot_dates,
    prediction_window: timedelta,
    yta_time_interval: timedelta = timedelta(minutes=15),
    media_file_path=None,
    file_name=None,
    return_figure=False,
    fig_size=(15, 6),
    *,
    arrival_rate_model=None,
    predictor=None,
    filter_key: Optional[str] = None,
    strict_prediction_date: bool = False,
    suptitle: Optional[str] = None,
    arrival_datetime_col: str = "arrival_datetime",
    show_baseline_label: bool = False,
    show: bool = False,
):
    """Plot per-day arrival-delta timelines with an embedded final-delta histogram.

    Left panel: step series of cumulative (actual − expected) over the prediction
    window for each snapshot date (average in red). Right panel: histogram of
    final differences. Quiet days with zero arrivals are included.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing arrival data.
    prediction_time : tuple
        ``(hour, minute)`` of prediction time.
    snapshot_dates : list
        List of ``datetime.date`` objects to analyse.
    prediction_window : timedelta
        Prediction window length.
    yta_time_interval : timedelta, default=timedelta(minutes=15)
        Time-interval grid for arrival rates. When ``arrival_rate_model`` is
        supplied, this must equal ``arrival_rate_model.yta_time_interval``.
    media_file_path : Path, optional
        Path to save the plot.
    file_name : str, optional
        Custom filename when saving. Defaults to ``"arrival_delta_timelines.png"``.
    return_figure : bool, default=False
        If True, returns the figure instead of displaying it.
    fig_size : tuple, default=(15, 6)
        Figure size as ``(width, height)`` in inches.
    arrival_rate_model : IncomingAdmissionPredictor, optional
        Fitted model whose stored arrival rates are the expected baseline.
    predictor : IncomingAdmissionPredictor, optional
        Deprecated alias for ``arrival_rate_model``.
    filter_key : str, optional
        ``weights`` key when the model has more than one fitted key.
    strict_prediction_date : bool, default=False
        Raise if the model lacks per-weekday rates instead of pooling.
    suptitle : str, optional
        Figure-level title.
    arrival_datetime_col : str, default="arrival_datetime"
        Column name for arrival timestamps, or a ``DatetimeIndex`` name.
    show_baseline_label : bool, default=False
        If True, append the expected-rate provenance line to the left-panel
        title. Off by default.
    show : bool, default=False
        If True, call ``matplotlib.pyplot.show()`` when not returning the figure.

    Returns
    -------
    matplotlib.figure.Figure or None
        The figure object if return_figure is True, otherwise None.
    """
    arrival_rate_model, resolved_filter_key, baseline_source = (
        _resolve_arrival_rate_baseline(
            arrival_rate_model,
            predictor,
            yta_time_interval,
            filter_key,
            caller_name="plot_arrival_delta_timelines",
        )
    )

    fig = plt.figure(figsize=fig_size)
    gs = plt.GridSpec(1, 2, width_ratios=[2, 1])
    ax1 = plt.subplot(gs[0])
    ax2 = plt.subplot(gs[1])

    all_deltas = []
    all_times_list = []
    final_deltas: List[float] = []

    prediction_time_obj, default_datetime = _prepare_common_values(prediction_time)

    for snapshot_date in snapshot_dates:
        df_copy, snapshot_datetime, _, _ = _prepare_arrival_data(
            df,
            prediction_time,
            snapshot_date,
            prediction_window,
            yta_time_interval,
            arrival_datetime_col=arrival_datetime_col,
        )

        arrivals = df_copy[
            (df_copy.index > snapshot_datetime)
            & (df_copy.index <= snapshot_datetime + pd.Timedelta(prediction_window))
        ]
        arrivals = arrivals.sort_index()
        if len(arrivals) > 0:
            arrivals = arrivals.copy()
            arrivals["cumulative_count"] = range(1, len(arrivals) + 1)

        if arrival_rate_model is not None:
            mean_arrival_rates = _predictor_rates_for_window(
                arrival_rate_model,
                resolved_filter_key,
                prediction_time,
                prediction_window,
                snapshot_date,
                strict_prediction_date=strict_prediction_date,
            )
        else:
            mean_arrival_rates = _calculate_arrival_rates(
                df_copy, prediction_time_obj, prediction_window, yta_time_interval
            )

        arrival_times_piecewise = _prepare_arrival_times(
            mean_arrival_rates, prediction_time_obj, default_date=datetime(2024, 1, 1)
        )
        cumulative_rates = _calculate_cumulative_rates(
            arrival_times_piecewise, mean_arrival_rates
        )

        arrival_times_plot = [
            default_datetime + (t - snapshot_datetime) for t in arrivals.index
        ]
        all_times = _create_combined_timeline(
            default_datetime,
            arrival_times_plot,
            prediction_window,
            arrival_times_piecewise,
        )

        actual_end = (
            float(arrivals["cumulative_count"].iloc[-1]) if len(arrivals) > 0 else 0.0
        )
        actual_counts = np.interp(
            [t.timestamp() for t in all_times],
            [
                t.timestamp()
                for t in [default_datetime]
                + arrival_times_plot
                + [default_datetime + pd.Timedelta(prediction_window)]
            ],
            [0]
            + list(arrivals["cumulative_count"] if len(arrivals) > 0 else [])
            + [actual_end],
        )

        expected_counts = np.interp(
            [t.timestamp() for t in all_times],
            [t.timestamp() for t in arrival_times_piecewise],
            cumulative_rates,
        )

        delta = actual_counts - expected_counts
        delta[0] = 0

        all_deltas.append(delta)
        all_times_list.append(all_times)
        final_deltas.append(float(delta[-1]))
        ax1.step(all_times, delta, where="post", color="grey", alpha=0.5)

    common_times = []
    if all_deltas:
        common_times = sorted(set().union(*[set(times) for times in all_times_list]))

        interpolated_deltas = []
        for times, delta in zip(all_times_list, all_deltas):
            min_time = min(times)
            max_time = max(times)
            valid_times = [t for t in common_times if min_time <= t <= max_time]

            if valid_times:
                interpolated = np.interp(
                    [t.timestamp() for t in valid_times],
                    [t.timestamp() for t in times],
                    delta,
                )
                padded = np.full(len(common_times), np.nan)
                valid_indices = [
                    i for i, t in enumerate(common_times) if t in valid_times
                ]
                padded[valid_indices] = interpolated
                interpolated_deltas.append(padded)

        avg_delta = np.nanmean(interpolated_deltas, axis=0)
        valid_mask = ~np.isnan(avg_delta)
        if np.any(valid_mask):
            ax1.step(
                [t for t, m in zip(common_times, valid_mask) if m],
                avg_delta[valid_mask],
                where="post",
                color="red",
                linewidth=2,
            )

    ax1.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
    ax1.set_xlabel("Time")
    ax1.set_ylabel("Difference (Actual - Expected)")
    title = (
        f"Difference Between Actual and Expected Arrivals in the "
        f"{(int(prediction_window.total_seconds() / 3600))} hours after "
        f"{format_prediction_time(prediction_time)} on all dates"
    )
    if show_baseline_label:
        title = f"{title}\nExpected baseline: {baseline_source}"
    ax1.set_title(title)

    if suptitle:
        fig.suptitle(suptitle, fontsize=14)

    if common_times:
        _format_time_axis(ax1, common_times)

    global_min, global_max = _symmetric_integer_delta_limits(final_deltas)
    _plot_final_delta_histogram(
        ax2,
        final_deltas,
        title="Distribution of Final Differences",
        global_min=global_min,
        global_max=global_max,
    )

    plt.tight_layout()

    if media_file_path:
        filename = file_name if file_name else "arrival_delta_timelines.png"
        plt.savefig(media_file_path / filename, dpi=300)

    if return_figure:
        return fig
    else:
        pyplot_show_if(show)
        plt.close()


def plot_arrival_deltas(
    df,
    prediction_times: Union[PredictionTime, Sequence[PredictionTime]],
    snapshot_dates,
    prediction_window: PredictionWindowSpec,
    yta_time_interval: timedelta = timedelta(minutes=15),
    media_file_path=None,
    file_name=None,
    return_figure=False,
    fig_size=None,
    *,
    arrival_rate_model=None,
    predictor=None,
    filter_key: Optional[str] = None,
    strict_prediction_date: bool = False,
    suptitle: Optional[str] = None,
    arrival_datetime_col: str = "arrival_datetime",
    show_baseline_label: bool = False,
    show: bool = False,
):
    """Plot histograms of final (observed − expected) arrival deltas by clock.

    One panel per prediction clock. Every snapshot date contributes a final
    delta, including quiet days with zero arrivals (``0 − expected_total``).
    Panel titles match the EPUDD pattern (``Arrival delta plot for H:MM``).

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing arrival data.
    prediction_times : tuple or sequence of tuple
        One ``(hour, minute)`` clock, or several clocks to panel side by side.
    snapshot_dates : list
        List of ``datetime.date`` objects to analyse.
    prediction_window : timedelta or mapping
        Prediction window length shared by all clocks, or a mapping from
        ``(hour, minute)`` to window length.
    yta_time_interval : timedelta, default=timedelta(minutes=15)
        Time-interval grid for arrival rates. When ``arrival_rate_model`` is
        supplied, this must equal ``arrival_rate_model.yta_time_interval``;
        otherwise a ``ValueError`` is raised.
    media_file_path : Path, optional
        Path to save the plot.
    file_name : str, optional
        Custom filename to use when saving the plot. If not provided, defaults
        to ``"multiple_deltas.png"``.
    return_figure : bool, default=False
        If True, returns the figure instead of displaying it.
    fig_size : tuple, optional
        Figure size as ``(width, height)`` in inches. Defaults to
        ``(5 * n_clocks, 4)``.
    arrival_rate_model : IncomingAdmissionPredictor, optional
        Fitted incoming-admission model whose stored arrival rates will be used
        as the expected baseline. When the model's ``weights`` contain an
        ``arrival_rates_by_weekday`` profile (the library-default fit), each
        snapshot date uses the rates for its own weekday so the diagnostic
        agrees with the deployed model. When ``arrival_rate_model`` is ``None``
        (default), the function falls back to pooled rates derived from
        ``df`` (legacy behaviour).
    predictor : IncomingAdmissionPredictor, optional
        Deprecated alias for ``arrival_rate_model`` (1.6.2 parameter name).
        Do not pass both ``predictor`` and ``arrival_rate_model``.
    filter_key : str, optional
        Which ``weights`` key of ``arrival_rate_model`` to read rates from.
        Required only when the model has more than one fitted key (e.g.
        multiple services). Ignored when ``arrival_rate_model`` is ``None``.
    strict_prediction_date : bool, default=False
        When ``True`` and ``arrival_rate_model`` lacks per-weekday rates for
        the supplied filter key, a ``ValueError`` is raised instead of
        falling back to pooled rates.
    suptitle : str, optional
        Figure-level title. Typically
        ``Arrival delta plots for {service} service``. Rendered above the
        per-axis titles.
    arrival_datetime_col : str, default="arrival_datetime"
        Column name for arrival timestamps, or the name of a ``DatetimeIndex``.
    show_baseline_label : bool, default=False
        If True, annotate the figure with which expected-rate source was used
        (weekday model rates, pooled model rates, or dataframe-derived rates).
        Off by default; the label is provenance only and is not needed when
        a fitted weekday model is the usual baseline.
    show : bool, default=False
        If True, call ``matplotlib.pyplot.show()`` when not returning the figure.

    Returns
    -------
    matplotlib.figure.Figure or None
        The figure object if return_figure is True, otherwise None.

    Raises
    ------
    ValueError
        If both ``predictor`` and ``arrival_rate_model`` are supplied, if
        ``arrival_rate_model`` is supplied and ``yta_time_interval`` does not
        match ``arrival_rate_model.yta_time_interval``, or if the model is
        unfitted / the requested ``filter_key`` is unknown.
    """
    clocks = _normalize_prediction_times(prediction_times)
    if not clocks:
        raise ValueError("prediction_times must contain at least one clock.")

    arrival_rate_model, _, baseline_source = _resolve_arrival_rate_baseline(
        arrival_rate_model,
        predictor,
        yta_time_interval,
        filter_key,
        caller_name="plot_arrival_deltas",
    )

    clocks_sorted = sorted(clocks, key=lambda x: x[0] * 60 + x[1])
    num_plots = len(clocks_sorted)
    fig_size = fig_size or (max(5 * num_plots, 5), 4)

    deltas_by_clock: List[List[float]] = []
    titles: List[str] = []
    for prediction_time in clocks_sorted:
        window = _window_for_prediction_time(prediction_window, prediction_time)
        final_deltas = _final_arrival_deltas_for_clock(
            df,
            prediction_time,
            snapshot_dates,
            window,
            yta_time_interval,
            arrival_rate_model=arrival_rate_model,
            filter_key=filter_key,
            strict_prediction_date=strict_prediction_date,
            arrival_datetime_col=arrival_datetime_col,
        )
        hour, minutes = prediction_time
        # Match EPUDD panel titles: "EPUDD plot for H:MM"
        titles.append(f"Arrival delta plot for {hour}:{minutes:02}")
        deltas_by_clock.append(final_deltas)

    all_deltas = [delta for deltas in deltas_by_clock for delta in deltas]
    global_min, global_max = _symmetric_integer_delta_limits(all_deltas)

    fig, axs = plt.subplots(1, num_plots, figsize=fig_size)
    if num_plots == 1:
        axs = [axs]

    for i, (final_deltas, title) in enumerate(zip(deltas_by_clock, titles)):
        _plot_final_delta_histogram(
            axs[i],
            final_deltas,
            title=title,
            global_min=global_min,
            global_max=global_max,
            show_ylabel=(i == 0),
        )

    if suptitle:
        fig.suptitle(suptitle, fontsize=14)
    if show_baseline_label:
        fig.text(
            0.5,
            0.01,
            f"Expected baseline: {baseline_source}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
        plt.tight_layout(rect=(0, 0.04, 1, 1))
    else:
        plt.tight_layout()

    if media_file_path:
        filename = file_name if file_name else "multiple_deltas.png"
        plt.savefig(media_file_path / filename, dpi=300)

    if return_figure:
        return fig
    else:
        pyplot_show_if(show)
        plt.close()
