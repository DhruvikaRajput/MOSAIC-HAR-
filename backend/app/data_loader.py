"""Dataset discovery, parsing, inspection, caching, and session loading for OPPORTUNITY++."""

from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.config import settings

ANNOTATION_COLUMNS = [
    "Locomotion",
    "HL_Activity",
    "LL_Left_Arm",
    "LL_Left_Arm_Object",
    "LL_Right_Arm",
    "LL_Right_Arm_Object",
    "ML_Both_Arms",
]

PRIMARY_TARGET = "Locomotion"
SAMPLING_RATE_HZ = 30

# Curated reliable body-worn channels (matched dynamically against parsed column names)
BODY_WEARABLE_PATTERNS = [
    "Accelerometer HIP acc",
    "InertialMeasurementUnit BACK acc",
    "InertialMeasurementUnit RUA acc",
    "InertialMeasurementUnit RLA acc",
    "InertialMeasurementUnit LUA acc",
    "InertialMeasurementUnit LLA acc",
]

EXTENDED_WEARABLE_PATTERNS = BODY_WEARABLE_PATTERNS + [
    "Accelerometer RWR acc",
    "Accelerometer LWR acc",
    "InertialMeasurementUnit BACK gyro",
    "InertialMeasurementUnit RUA gyro",
    "InertialMeasurementUnit RLA gyro",
    "InertialMeasurementUnit LUA gyro",
    "InertialMeasurementUnit LLA gyro",
]


def _categorize_column(name: str, is_annotation: bool) -> str:
    if is_annotation:
        return "Annotation"
    if name == "MILLISEC":
        return "Timestamp"
    if name.startswith("InertialMeasurementUnit L-SHOE") or name.startswith(
        "InertialMeasurementUnit R-SHOE"
    ):
        return "Shoe IMU"
    if name.startswith("InertialMeasurementUnit"):
        return "Body IMU"
    if name.startswith("REED SWITCH"):
        return "Ambient Reed Switch"
    if name.startswith("LOCATION TAG"):
        return "UWB Location"
    if any(
        obj in name
        for obj in (
            "CUP",
            "SALAMI",
            "WATER",
            "CHEESE",
            "BREAD",
            "KNIFE",
            "MILK",
            "SPOON",
            "SUGAR",
            "PLATE",
            "GLASS",
        )
    ):
        return "Object Sensor"
    if any(
        amb in name
        for amb in ("DOOR", "LAZYCHAIR", "DISHWASHER", "DRAWER", "FRIDGE")
    ):
        return "Ambient Object Accel"
    return "Body Accelerometer"


def parse_column_names(dataset_dir: Path) -> list[dict[str, Any]]:
    """Parse column_names.txt into 250 structured, deduplicated column metadata entries."""
    col_file = dataset_dir / "column_names.txt"
    if not col_file.is_file():
        raise FileNotFoundError(f"Missing column_names.txt in {dataset_dir}")

    pattern = re.compile(r"^Column:\s*(\d+)\s+(.+)$")
    raw_entries: list[tuple[int, str]] = []
    for line in col_file.read_text(encoding="utf-8", errors="replace").splitlines():
        m = pattern.match(line.strip())
        if m:
            raw_entries.append((int(m.group(1)), m.group(2).strip()))

    # Disambiguate known duplicate names in object accelerometers (cols 135..194 have accX x3)
    seen_counts: dict[str, int] = {}
    axis_cycle = ("accX", "accY", "accZ")
    columns: list[dict[str, Any]] = []

    for col_num, raw_desc in raw_entries:
        base_part, _, rest = raw_desc.partition(";")
        base_name = base_part.strip()
        unit = "integer label" if base_name in ANNOTATION_COLUMNS else "ms"
        if "unit =" in rest:
            unit = rest.split("unit =")[-1].strip()

        is_annotation = base_name in ANNOTATION_COLUMNS
        is_leakage_risk = is_annotation or base_name == "MILLISEC"

        seen_counts[base_name] = seen_counts.get(base_name, 0) + 1
        occurrence = seen_counts[base_name]
        unique_name = base_name
        if occurrence > 1:
            if base_name.endswith("accX") and occurrence <= 3:
                unique_name = base_name[:-4] + axis_cycle[occurrence - 1]
            else:
                unique_name = f"{base_name} (c{col_num})"

        columns.append(
            {
                "col_index": col_num - 1,
                "name": unique_name,
                "raw_description": raw_desc,
                "category": _categorize_column(base_name, is_annotation),
                "unit": unit,
                "dtype": "int32" if is_annotation else "float32",
                "is_annotation": is_annotation,
                "is_leakage_risk": is_leakage_risk,
            }
        )

    return columns


def parse_label_legend(dataset_dir: Path) -> dict[str, dict[int, str]]:
    """Parse label_legend.txt into track -> {label_id: label_name}, adding 0: Null / Unlabeled."""
    legend_file = dataset_dir / "label_legend.txt"
    if not legend_file.is_file():
        raise FileNotFoundError(f"Missing label_legend.txt in {dataset_dir}")

    tracks: dict[str, dict[int, str]] = {col: {0: "Null / Unlabeled"} for col in ANNOTATION_COLUMNS}
    for line in legend_file.read_text(encoding="utf-8", errors="replace").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("Unique index"):
            continue
        parts = [p.strip() for p in stripped.split("   -   ")]
        if len(parts) != 3:
            continue
        idx_str, track_name, label_name = parts
        try:
            label_id = int(idx_str)
        except ValueError:
            continue
        tracks.setdefault(track_name, {0: "Null / Unlabeled"})[label_id] = label_name

    return tracks


def discover_sessions(dataset_dir: Path) -> list[dict[str, Any]]:
    """Discover all valid session sensor files inside <dataset_dir>/data/."""
    data_root = dataset_dir / "data"
    if not data_root.is_dir():
        raise FileNotFoundError(f"Missing data/ subdirectory inside {dataset_dir}")

    sessions: list[dict[str, Any]] = []
    for session_dir in sorted(data_root.iterdir()):
        if not session_dir.is_dir():
            continue
        session_id = session_dir.name
        sensor_file = session_dir / f"{session_id}_sensors_data.txt"
        if not sensor_file.is_file():
            continue
        participant = session_id.split("-")[0] if "-" in session_id else "Unknown"
        session_type = "Drill" if "Drill" in session_id else "ADL"
        sessions.append(
            {
                "session_id": session_id,
                "participant": participant,
                "session_type": session_type,
                "sensor_file": sensor_file,
                "file_size_mb": round(sensor_file.stat().st_size / (1024 * 1024), 2),
            }
        )

    if not sessions:
        raise FileNotFoundError(
            f"No *_sensors_data.txt files found under {data_root}."
        )
    return sessions


def get_sensor_channel_names(
    columns_meta: list[dict[str, Any]],
    sensor_group: str = "body_wearable",
) -> list[str]:
    """Select curated non-leakage wearable sensor channel names for ML."""
    patterns = (
        EXTENDED_WEARABLE_PATTERNS
        if sensor_group == "extended_wearable"
        else BODY_WEARABLE_PATTERNS
    )
    selected = [
        col["name"]
        for col in columns_meta
        if not col["is_leakage_risk"]
        and any(col["name"].startswith(pat) for pat in patterns)
    ]
    return selected


def _read_sensor_txt(
    sensor_file: Path,
    usecols: list[int] | None = None,
    names: list[str] | None = None,
) -> pd.DataFrame:
    """Fast C-engine reader for space-separated Opportunity++ sensor files, with regex fallback."""
    try:
        df = pd.read_csv(
            sensor_file,
            sep=" ",
            engine="c",
            header=None,
            usecols=usecols,
            names=names,
            dtype=np.float32,
        )
        if names is not None and df.shape[1] == len(names):
            return df
    except Exception:
        pass
    return pd.read_csv(
        sensor_file,
        sep=r"\s+",
        header=None,
        usecols=usecols,
        names=names,
        dtype=np.float32,
    )


class DatasetRepository:
    """Cached accessor for OPPORTUNITY++ dataset metadata, summaries, and session data."""

    def __init__(self, dataset_dir: Path | None = None) -> None:
        self._explicit_dir = dataset_dir
        self._summary_cache: dict[str, Any] | None = None

    @property
    def dataset_dir(self) -> Path:
        return self._explicit_dir if self._explicit_dir is not None else settings.dataset_dir

    @lru_cache(maxsize=4)
    def _metadata_tuple(self, root_str: str) -> tuple[list[dict[str, Any]], dict[str, dict[int, str]], list[dict[str, Any]]]:
        root = Path(root_str)
        cols = parse_column_names(root)
        legend = parse_label_legend(root)
        sessions = discover_sessions(root)
        return cols, legend, sessions

    def get_metadata(self) -> tuple[list[dict[str, Any]], dict[str, dict[int, str]], list[dict[str, Any]]]:
        return self._metadata_tuple(str(self.dataset_dir))

    def get_session_map(self) -> dict[str, dict[str, Any]]:
        _, _, sessions = self.get_metadata()
        return {s["session_id"]: s for s in sessions}

    def load_session_df(
        self,
        session_id: str,
        columns_to_load: list[str] | None = None,
    ) -> pd.DataFrame:
        """Load a single session's sensor data file safely with float32/int32 dtypes."""
        session_map = self.get_session_map()
        if session_id not in session_map:
            raise KeyError(f"Unknown session_id '{session_id}'. Valid sessions: {list(session_map.keys())}")

        cols_meta, _, _ = self.get_metadata()
        all_names = [c["name"] for c in cols_meta]
        sensor_file = session_map[session_id]["sensor_file"]

        if columns_to_load is not None:
            name_to_idx = {c["name"]: c["col_index"] for c in cols_meta}
            missing = [c for c in columns_to_load if c not in name_to_idx]
            if missing:
                raise ValueError(f"Unknown columns requested: {missing}")
            use_indices = [name_to_idx[c] for c in columns_to_load]
            ordered_pairs = sorted(zip(use_indices, columns_to_load), key=lambda x: x[0])
            idx_list = [p[0] for p in ordered_pairs]
            col_names = [p[1] for p in ordered_pairs]
            df = _read_sensor_txt(
                sensor_file,
                usecols=idx_list,
                names=col_names,
            )
            df = df[columns_to_load]
        else:
            df = _read_sensor_txt(
                sensor_file,
                names=all_names,
            )

        for ann in ANNOTATION_COLUMNS:
            if ann in df.columns:
                df[ann] = df[ann].fillna(0).astype(np.int32)
        return df

    def _cache_file_path(self) -> Path:
        return settings.saved_models_dir / "dataset_summary_cache.json"

    def get_summary(self, force_recompute: bool = False) -> dict[str, Any]:
        """Compute (and cache to disk) real dataset-wide summary statistics across all 24 sessions."""
        if self._summary_cache is not None and not force_recompute:
            return self._summary_cache

        root = self.dataset_dir
        cache_path = self._cache_file_path()
        if not force_recompute and cache_path.is_file():
            try:
                cached = json.loads(cache_path.read_text(encoding="utf-8"))
                if cached.get("_dataset_dir") == str(root):
                    self._summary_cache = cached
                    return cached
            except Exception:
                pass

        cols_meta, legend, sessions = self.get_metadata()
        all_names = [c["name"] for c in cols_meta]
        sensor_col_count = sum(1 for c in cols_meta if not c["is_annotation"])
        ann_col_count = sum(1 for c in cols_meta if c["is_annotation"])

        # Count total workspace dataset files and size across root
        total_files = 0
        total_bytes = 0
        for dirpath, _, filenames in os.walk(root):
            for fname in filenames:
                total_files += 1
                total_bytes += (Path(dirpath) / fname).stat().st_size

        total_rows = 0
        total_missing_sensor_cells = 0
        missing_per_col = np.zeros(sensor_col_count, dtype=np.int64)
        track_counts: dict[str, dict[int, int]] = {
            "Locomotion": {},
            "HL_Activity": {},
            "ML_Both_Arms": {},
        }
        session_summaries: list[dict[str, Any]] = []

        for s in sessions:
            df = _read_sensor_txt(
                s["sensor_file"],
                names=all_names,
            )
            nrows = len(df)
            total_rows += nrows
            sensor_block = df.iloc[:, :sensor_col_count]
            col_nans = sensor_block.isna().sum(axis=0).to_numpy(dtype=np.int64)
            missing_per_col += col_nans
            sess_missing = int(col_nans.sum())
            total_missing_sensor_cells += sess_missing
            sess_pct = round(100.0 * sess_missing / max(1, nrows * sensor_col_count), 2)

            for track in track_counts:
                vc = df[track].fillna(0).astype(int).value_counts()
                for k, v in vc.items():
                    track_counts[track][int(k)] = track_counts[track].get(int(k), 0) + int(v)

            loco_labels = [
                legend["Locomotion"].get(int(k), str(int(k)))
                for k in sorted(df["Locomotion"].fillna(0).astype(int).unique())
                if int(k) != 0
            ]
            hl_labels = [
                legend["HL_Activity"].get(int(k), str(int(k)))
                for k in sorted(df["HL_Activity"].fillna(0).astype(int).unique())
                if int(k) != 0
            ]
            session_summaries.append(
                {
                    "session_id": s["session_id"],
                    "participant": s["participant"],
                    "session_type": s["session_type"],
                    "rows": nrows,
                    "sensor_columns": sensor_col_count,
                    "annotation_columns": ann_col_count,
                    "missing_sensor_cells": sess_missing,
                    "missing_sensor_pct": sess_pct,
                    "locomotion_labels": loco_labels,
                    "hl_activity_labels": hl_labels,
                    "file_size_mb": s["file_size_mb"],
                }
            )

        # Build channel missingness list
        channels_with_missing: list[dict[str, Any]] = []
        for idx in range(sensor_col_count):
            meta = dict(cols_meta[idx])
            mc = int(missing_per_col[idx])
            meta["missing_count"] = mc
            meta["missing_pct"] = round(100.0 * mc / max(1, total_rows), 2)
            channels_with_missing.append(meta)

        top_missing = sorted(
            channels_with_missing,
            key=lambda x: (x["missing_pct"] or 0.0),
            reverse=True,
        )[:25]

        activity_dist: dict[str, list[dict[str, Any]]] = {}
        for track, counts in track_counts.items():
            items = []
            for label_id, cnt in sorted(counts.items(), key=lambda kv: kv[1], reverse=True):
                items.append(
                    {
                        "label_id": label_id,
                        "label_name": legend.get(track, {}).get(label_id, f"Label {label_id}"),
                        "count": cnt,
                        "percentage": round(100.0 * cnt / max(1, total_rows), 2),
                    }
                )
            activity_dist[track] = items

        participants = sorted({s["participant"] for s in sessions})
        overall_missing_pct = round(
            100.0 * total_missing_sensor_cells / max(1, total_rows * sensor_col_count),
            2,
        )
        default_channels = get_sensor_channel_names(cols_meta, "body_wearable")

        summary = {
            "_dataset_dir": str(root),
            "dataset_name": "OPPORTUNITY++ Multimodal Human Activity Recognition Dataset",
            "format_description": (
                "Whitespace-separated headerless ASCII sensor logs (*_sensors_data.txt) at 30 Hz "
                "paired with column_names.txt (250 columns), label_legend.txt (7 annotation tracks), "
                "OpenPose CSV skeletons (*_pose.csv), side-view AVI video, and SRT subtitle annotations."
            ),
            "sampling_rate_hz": SAMPLING_RATE_HZ,
            "total_files": total_files,
            "sensor_files_count": len(sessions),
            "total_size_mb": round(total_bytes / (1024 * 1024), 2),
            "total_rows": total_rows,
            "total_columns": len(cols_meta),
            "sensor_channels_count": sensor_col_count - 1,  # excluding MILLISEC
            "annotation_columns_count": ann_col_count,
            "participants": participants,
            "sessions": session_summaries,
            "total_missing_sensor_cells": total_missing_sensor_cells,
            "overall_missing_pct": overall_missing_pct,
            "primary_target": PRIMARY_TARGET,
            "target_selection_rationale": (
                "Locomotion (Stand, Walk, Sit, Lie) is selected as the primary supervised target "
                "because all 4 classes occur consistently across all 4 participants and 20 ADL sessions "
                "(with Stand/Walk/Sit also in Drill runs), offering dense ground-truth coverage (81.3% non-null) "
                "compared to sparse mid-level gestures (ML_Both_Arms: 72.3% null). HL_Activity (5 classes) "
                "is also selectable as a secondary target across ADL sessions."
            ),
            "available_targets": ["Locomotion", "HL_Activity"],
            "activity_classes_count": 4,
            "leakage_columns": ["MILLISEC", "participant", "session_id", *ANNOTATION_COLUMNS],
            "default_sensor_group": "body_wearable",
            "default_sensor_channels": default_channels,
            "missing_by_channel_top": top_missing,
            "activity_distribution": activity_dist,
            "all_channels_missing": channels_with_missing,
        }

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(summary), encoding="utf-8")
        self._summary_cache = summary
        return summary

    def get_preview(
        self,
        session_id: str = "S1-ADL1",
        page: int = 1,
        page_size: int = 25,
        search: str = "",
        activity_filter: str = "",
        target_track: str = "Locomotion",
        category_filter: str = "All",
    ) -> dict[str, Any]:
        """Return paginated real records, column metadata, missing stats, and descriptive statistics."""
        cols_meta, legend, _ = self.get_metadata()
        df = self.load_session_df(session_id)
        total_rows = len(df)

        # Filter by activity label if requested
        if activity_filter and activity_filter != "All":
            track_map = legend.get(target_track, {})
            matching_ids = [
                lid for lid, lname in track_map.items() if lname.lower() == activity_filter.lower()
            ]
            if matching_ids:
                df = df[df[target_track].isin(matching_ids)]

        # Determine columns to include in preview table (keep UI crisp and searchable)
        selected_meta = []
        for c in cols_meta:
            if c["name"] == "MILLISEC" or c["is_annotation"]:
                selected_meta.append(c)
            elif category_filter == "All" or c["category"] == category_filter:
                if not search or search.lower() in c["name"].lower() or search.lower() in c["category"].lower():
                    selected_meta.append(c)

        # If search matched an activity name instead of column name, filter rows by label text
        if search and len([m for m in selected_meta if not m["is_annotation"] and m["name"] != "MILLISEC"]) == 0:
            selected_meta = [c for c in cols_meta if c["name"] == "MILLISEC" or c["is_annotation"] or any(c["name"].startswith(p) for p in BODY_WEARABLE_PATTERNS)]
            track_map = legend.get(target_track, {})
            matched_ids = [lid for lid, lname in track_map.items() if search.lower() in lname.lower()]
            if matched_ids:
                df = df[df[target_track].isin(matched_ids)]

        # Cap preview columns to 24 columns (MILLISEC + first 17 matching sensors + key annotations)
        non_ann = [m for m in selected_meta if not m["is_annotation"] and m["name"] != "MILLISEC"][:17]
        ann_keep = [m for m in cols_meta if m["name"] in ("Locomotion", "HL_Activity", "ML_Both_Arms")]
        ms_meta = [cols_meta[0]]
        display_meta = ms_meta + non_ann + ann_keep
        display_cols = [m["name"] for m in display_meta]

        filtered_count = len(df)
        start = max(0, (page - 1) * page_size)
        end = start + page_size
        page_df = df.iloc[start:end][display_cols].copy()

        # Replace label IDs with readable "id (Name)" or keep raw + named field
        rows: list[dict[str, Any]] = []
        for idx, row in page_df.iterrows():
            record: dict[str, Any] = {"_row_idx": int(idx)}
            for col in display_cols:
                val = row[col]
                if pd.isna(val):
                    record[col] = None
                elif col in ANNOTATION_COLUMNS:
                    lid = int(val)
                    lname = legend.get(col, {}).get(lid, str(lid))
                    record[col] = f"{lname} ({lid})"
                elif col == "MILLISEC":
                    record[col] = int(val)
                else:
                    record[col] = round(float(val), 3)
            rows.append(record)

        # Compute descriptive stats & missingness on the displayed sensor columns for this session
        descriptive_stats: list[dict[str, Any]] = []
        for meta in display_meta:
            cname = meta["name"]
            series = df[cname]
            mc = int(series.isna().sum())
            mpct = round(100.0 * mc / max(1, len(series)), 2)
            valid = series.dropna()
            entry = dict(meta)
            entry["missing_count"] = mc
            entry["missing_pct"] = mpct
            if len(valid) > 0:
                entry["mean"] = round(float(valid.mean()), 3)
                entry["std"] = round(float(valid.std()), 3)
                entry["min"] = round(float(valid.min()), 3)
                entry["max"] = round(float(valid.max()), 3)
                entry["median"] = round(float(valid.median()), 3)
            descriptive_stats.append(entry)

        return {
            "session_id": session_id,
            "total_rows_in_session": total_rows,
            "filtered_rows_count": filtered_count,
            "page": page,
            "page_size": page_size,
            "columns": display_cols,
            "column_metadata": descriptive_stats,
            "rows": rows,
            "descriptive_stats": descriptive_stats,
        }

    def get_sensor_plot(
        self,
        session_id: str,
        channel: str,
        target_track: str = "Locomotion",
        activity_filter: str | None = None,
        start_idx: int = 0,
        end_idx: int | None = None,
        max_points: int = 600,
    ) -> dict[str, Any]:
        """Extract real time-series signal points and summary statistics for visualization."""
        cols_meta, legend, _ = self.get_metadata()
        meta_map = {c["name"]: c for c in cols_meta}
        if channel not in meta_map:
            raise ValueError(f"Unknown sensor channel '{channel}'")

        df = self.load_session_df(session_id, columns_to_load=["MILLISEC", channel, target_track])
        track_map = legend.get(target_track, {})

        if activity_filter and activity_filter != "All":
            matched_ids = [
                lid for lid, lname in track_map.items() if lname.lower() == activity_filter.lower()
            ]
            if matched_ids:
                df = df[df[target_track].isin(matched_ids)]

        total_matching = len(df)
        if end_idx is not None and end_idx > start_idx:
            df_slice = df.iloc[max(0, start_idx):min(total_matching, end_idx)]
        else:
            df_slice = df.iloc[max(0, start_idx):]

        series = df_slice[channel]
        valid = series.dropna()
        sample_count = len(df_slice)
        valid_count = int(len(valid))
        missing_count = int(sample_count - valid_count)

        stats = {
            "channel": channel,
            "unit": meta_map[channel]["unit"],
            "sample_count": sample_count,
            "valid_count": valid_count,
            "missing_count": missing_count,
            "missing_pct": round(100.0 * missing_count / max(1, sample_count), 2),
            "mean": round(float(valid.mean()), 3) if valid_count > 0 else None,
            "std": round(float(valid.std()), 3) if valid_count > 0 else None,
            "min": round(float(valid.min()), 3) if valid_count > 0 else None,
            "max": round(float(valid.max()), 3) if valid_count > 0 else None,
            "median": round(float(valid.median()), 3) if valid_count > 0 else None,
            "variance": round(float(valid.var()), 3) if valid_count > 0 else None,
            "value_range": round(float(valid.max() - valid.min()), 3) if valid_count > 0 else None,
        }

        downsampled = False
        if len(df_slice) > max_points:
            step = max(1, len(df_slice) // max_points)
            df_plot = df_slice.iloc[::step].head(max_points)
            downsampled = True
        else:
            df_plot = df_slice

        points: list[dict[str, Any]] = []
        for idx, row in df_plot.iterrows():
            val = row[channel]
            aid = int(row[target_track])
            ms = float(row["MILLISEC"])
            points.append(
                {
                    "index": int(idx),
                    "millisec": ms,
                    "time_sec": round(ms / 1000.0, 2),
                    "value": None if pd.isna(val) else round(float(val), 3),
                    "activity_id": aid,
                    "activity_name": track_map.get(aid, str(aid)),
                }
            )

        participant = session_id.split("-")[0] if "-" in session_id else "Unknown"
        return {
            "session_id": session_id,
            "participant": participant,
            "channel": channel,
            "target_track": target_track,
            "activity_filter": activity_filter,
            "total_matching_samples": total_matching,
            "downsampled": downsampled,
            "points": points,
            "stats": stats,
        }


dataset_repo = DatasetRepository()
