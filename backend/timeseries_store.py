"""timeseries_store.py — Columnar 2D matrix storage for grid time series.

Replaces `dict[timestamp_str, pd.DataFrame]` (up to 2,976 mini-DataFrames) with
compact 2D float64 NumPy matrices `(T, N_sub)` indexed by `pd.DatetimeIndex`
(with optional timezone support), while presenting a full backward-compatible
`MutableMapping[str, pd.DataFrame]` view so every existing caller works
transparently.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, MutableMapping
from typing import Any

import numpy as np
import pandas as pd


class TimeSeriesStore(MutableMapping[str, pd.DataFrame]):
    """2D matrix-backed time series store with a `dict[str, pd.DataFrame]` view."""

    def __init__(
        self,
        timestamps: list[str],
        substations: list[str],
        consumption: np.ndarray,
        production: np.ndarray,
        consumption_q: np.ndarray | None = None,
        production_q: np.ndarray | None = None,
        tz: str | None = None,
    ) -> None:
        self._timestamps: list[str] = list(timestamps)
        self._substations: list[str] = list(substations)
        self._ts_to_pos: dict[str, int] = {ts: i for i, ts in enumerate(self._timestamps)}
        self._consumption = np.asarray(consumption, dtype=np.float64)
        self._production = np.asarray(production, dtype=np.float64)
        self._consumption_q = None if consumption_q is None else np.asarray(consumption_q, dtype=np.float64)
        self._production_q = None if production_q is None else np.asarray(production_q, dtype=np.float64)
        self._tz = tz
        self._index: pd.DatetimeIndex | None = None
        # Overrides for callers mutating individual timestamps via `store[ts] = df`,
        # plus cached row views so in-place mutations (`df = store[ts]; df.loc[...] *= 4`)
        # preserve exact Python `dict[str, pd.DataFrame]` reference semantics.
        self._overrides: dict[str, pd.DataFrame] = {}
        self._view_cache: dict[int, pd.DataFrame] = {}
        self._deleted: set[str] = set()
        self._extra_order: list[str] = []

    # -- constructors --------------------------------------------------------

    @classmethod
    def from_matrices(
        cls,
        timestamps: list[str],
        substations: list[str],
        consumption: np.ndarray,
        production: np.ndarray,
        consumption_q: np.ndarray | None = None,
        production_q: np.ndarray | None = None,
        tz: str | None = None,
    ) -> "TimeSeriesStore":
        return cls(
            timestamps=timestamps,
            substations=substations,
            consumption=consumption,
            production=production,
            consumption_q=consumption_q,
            production_q=production_q,
            tz=tz,
        )

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, pd.DataFrame], tz: str | None = None) -> "TimeSeriesStore":
        """Build a matrix store from a legacy `dict[str, pd.DataFrame]`."""
        if isinstance(mapping, cls) and not mapping._overrides and not mapping._deleted:
            return mapping.copy()
        timestamps = list(mapping.keys())
        if not timestamps:
            empty = np.empty((0, 0), dtype=np.float64)
            return cls([], [], empty, empty, tz=tz)
        first = mapping[timestamps[0]]
        subs = first["substation_name"].astype(str).tolist()
        sub_to_col = {s: j for j, s in enumerate(subs)}
        has_cq = any("consumption_q" in mapping[t].columns for t in timestamps)
        has_pq = any("production_q" in mapping[t].columns for t in timestamps)

        # Ensure any extra substation appearing in later ticks is included.
        for ts in timestamps[1:]:
            for s in mapping[ts]["substation_name"].astype(str):
                if s not in sub_to_col:
                    sub_to_col[s] = len(subs)
                    subs.append(s)

        n_t, n_s = len(timestamps), len(subs)
        cons = np.zeros((n_t, n_s), dtype=np.float64)
        prod = np.zeros((n_t, n_s), dtype=np.float64)
        cons_q = np.full((n_t, n_s), np.nan, dtype=np.float64) if has_cq else None
        prod_q = np.full((n_t, n_s), np.nan, dtype=np.float64) if has_pq else None

        fast_same_order = True
        for i, ts in enumerate(timestamps):
            df = mapping[ts]
            names = df["substation_name"].astype(str).tolist()
            if fast_same_order and names == subs:
                cons[i] = df["consumption"].to_numpy(dtype=np.float64, copy=False)
                prod[i] = df["production"].to_numpy(dtype=np.float64, copy=False)
                if cons_q is not None and "consumption_q" in df.columns:
                    cons_q[i] = df["consumption_q"].to_numpy(dtype=np.float64, copy=False)
                if prod_q is not None and "production_q" in df.columns:
                    prod_q[i] = df["production_q"].to_numpy(dtype=np.float64, copy=False)
            else:
                fast_same_order = False
                cols = [sub_to_col[s] for s in names]
                cons[i, cols] = df["consumption"].to_numpy(dtype=np.float64, copy=False)
                prod[i, cols] = df["production"].to_numpy(dtype=np.float64, copy=False)
                if cons_q is not None and "consumption_q" in df.columns:
                    cons_q[i, cols] = df["consumption_q"].to_numpy(dtype=np.float64, copy=False)
                if prod_q is not None and "production_q" in df.columns:
                    prod_q[i, cols] = df["production_q"].to_numpy(dtype=np.float64, copy=False)

        return cls(timestamps, subs, cons, prod, cons_q, prod_q, tz=tz)

    # -- fast matrix API -----------------------------------------------------

    @property
    def index(self) -> pd.DatetimeIndex:
        """Lazy `DatetimeIndex` over the base timestamps (timezone-aware if `tz` set)."""
        if self._index is None:
            idx = pd.to_datetime(self._timestamps)
            if self._tz:
                idx = idx.tz_localize(self._tz, ambiguous="infer", nonexistent="shift_forward")
            self._index = idx
        return self._index

    @property
    def timestamps(self) -> list[str]:
        return [ts for ts in self._timestamps if ts not in self._deleted] + [
            ts for ts in self._extra_order if ts not in self._deleted
        ]

    @property
    def substations(self) -> list[str]:
        return list(self._substations)

    @property
    def is_clean_matrix(self) -> bool:
        """True when all rows sit in the contiguous 2D matrices with no overrides/views/deletions."""
        return not self._overrides and not self._view_cache and not self._deleted and not self._extra_order

    def matrix(self, column: str) -> np.ndarray | None:
        if column == "consumption":
            return self._consumption
        if column == "production":
            return self._production
        if column == "consumption_q":
            return self._consumption_q
        if column == "production_q":
            return self._production_q
        raise KeyError(f"Unknown matrix column: {column!r}")

    def has_reactive(self) -> dict[str, bool]:
        if self.is_clean_matrix:
            return {
                "consumption": self._consumption_q is not None,
                "production": self._production_q is not None,
            }
        first = next(iter(self.values()), None)
        cols = set(first.columns) if first is not None else set()
        return {"consumption": "consumption_q" in cols, "production": "production_q" in cols}

    def to_panel_df(self, column: str = "consumption") -> pd.DataFrame:
        mat = self.matrix(column)
        if mat is None:
            return pd.DataFrame(index=self.index, columns=self._substations, dtype=np.float64)
        return pd.DataFrame(mat, index=self.index, columns=self._substations)

    def to_long_frame(self) -> pd.DataFrame:
        """Flatten all ticks into a single long DataFrame (fast vectorised path for
        `data_quality.quality`, avoiding `pd.concat` over thousands of mini-frames)."""
        if not self.is_clean_matrix:
            if not self:
                return pd.DataFrame(columns=["substation_name", "production", "consumption", "_t"])
            return pd.concat([df.assign(_t=t) for t, df in self.items()], ignore_index=True)
        n_t, n_s = self._consumption.shape
        data: dict[str, Any] = {
            "substation_name": np.tile(np.asarray(self._substations, dtype=object), n_t),
            "production": self._production.ravel(),
            "consumption": self._consumption.ravel(),
            "_t": np.repeat(np.asarray(self._timestamps, dtype=object), n_s),
        }
        if self._consumption_q is not None:
            data["consumption_q"] = self._consumption_q.ravel()
        if self._production_q is not None:
            data["production_q"] = self._production_q.ravel()
        return pd.DataFrame(data)

    def copy(self) -> "TimeSeriesStore":
        clone = TimeSeriesStore(
            timestamps=self._timestamps,
            substations=self._substations,
            consumption=self._consumption.copy(),
            production=self._production.copy(),
            consumption_q=None if self._consumption_q is None else self._consumption_q.copy(),
            production_q=None if self._production_q is None else self._production_q.copy(),
            tz=self._tz,
        )
        clone._overrides = {k: v.copy() for k, v in self._overrides.items()}
        clone._view_cache = {pos: df.copy() for pos, df in self._view_cache.items()}
        clone._deleted = set(self._deleted)
        clone._extra_order = list(self._extra_order)
        return clone

    # -- MutableMapping interface --------------------------------------------

    def _row_df(self, pos: int) -> pd.DataFrame:
        data: dict[str, Any] = {
            "substation_name": self._substations,
            "production": self._production[pos],
            "consumption": self._consumption[pos],
        }
        if self._consumption_q is not None:
            data["consumption_q"] = self._consumption_q[pos]
        if self._production_q is not None:
            data["production_q"] = self._production_q[pos]
        return pd.DataFrame(data)

    def __getitem__(self, key: str) -> pd.DataFrame:
        if key in self._deleted:
            raise KeyError(key)
        if key in self._overrides:
            return self._overrides[key]
        pos = self._ts_to_pos.get(key)
        if pos is None:
            raise KeyError(key)
        cached = self._view_cache.get(pos)
        if cached is None:
            cached = self._row_df(pos)
            self._view_cache[pos] = cached
        return cached

    def __setitem__(self, key: str, value: pd.DataFrame) -> None:
        self._deleted.discard(key)
        pos = self._ts_to_pos.get(key)
        if pos is not None:
            self._view_cache.pop(pos, None)
        self._overrides[key] = value
        if key not in self._ts_to_pos and key not in self._extra_order:
            self._extra_order.append(key)

    def __delitem__(self, key: str) -> None:
        if key not in self:
            raise KeyError(key)
        self._overrides.pop(key, None)
        pos = self._ts_to_pos.get(key)
        if pos is not None:
            self._view_cache.pop(pos, None)
        if key in self._ts_to_pos:
            self._deleted.add(key)
        elif key in self._extra_order:
            self._extra_order.remove(key)

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str) or key in self._deleted:
            return False
        return key in self._overrides or key in self._ts_to_pos

    def __iter__(self) -> Iterator[str]:
        for ts in self._timestamps:
            if ts not in self._deleted:
                yield ts
        for ts in self._extra_order:
            if ts not in self._deleted:
                yield ts

    def __len__(self) -> int:
        return (len(self._timestamps) - len(self._deleted)) + len(self._extra_order)
