import polars as pl
import math
from pathlib import Path

# CONVERSION
def convert_logs(log_root, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(exist_ok=True)

    for log in Path(log_root).rglob("*.log"):
        out = out_dir / (log.stem + ".parquet")

        (
            pl.scan_csv(log, has_header=False, separator=" ",
                        new_columns=["ts","interface","id_payload","flag"])
            .with_columns(
                pl.col("ts").str.strip_chars("()").cast(pl.Float64).alias("timestamp"),
                pl.col("flag").cast(pl.Int8),
                pl.col("id_payload").str.split_exact("#", 1).alias("s"),
            )
            .select(
                "timestamp",
                "interface",
                pl.col("s").struct.field("field_0").str.to_integer(base=16).cast(pl.UInt32).alias("can_id"),
                pl.col("s").struct.field("field_1").alias("payload"),
                "flag",
            )
            .sink_parquet(out, compression="zstd")
        )

# TRANSFORMATION
def add_windows(df, window_size=1.0):
    t0 = df.select(pl.col("timestamp").min()).item()
    return df.with_columns(
        ((pl.col("timestamp") - t0) / window_size)
        .floor()
        .cast(pl.Int64)
        .alias("window_id")
    )

# FEATURES
def extract_window_features(df: pl.DataFrame) -> pl.DataFrame:
    rows = []
    for _, events in df.group_by("window_id", maintain_order=True):
        fv = build_feature_vector(events)
        t_start = float(events["timestamp"].min())
        t_end = float(events["timestamp"].max())

        fv["window_id"] = int(events["window_id"][0])
        fv["t_start"] = t_start
        fv["t_end"] = t_end
        fv["duration"] = t_end - t_start

        rows.append(fv)
    return pl.DataFrame(rows)

def build_feature_vector(events: pl.DataFrame) -> dict:
    features = {}
    features.update(build_freq_features(events))
    features.update(build_time_features(events))
    features.update(build_structure_features(events))
    return features   

def build_freq_features(events: pl.DataFrame) -> dict:
    counts = events.group_by("can_id").len()["len"]
    if counts.len() == 0:
        return {"freq_mean": 0.0, "freq_std": 0.0}

    return {
        "freq_mean": float(counts.mean()),  
        "freq_std": float(counts.std()),   
    }
    
def build_time_features(events: pl.DataFrame) -> dict:
    ts = events["timestamp"].sort()
    dt = ts.diff().drop_nulls()
    dt = dt.filter(dt > 0)

    if dt.len() == 0:
        return {"dt_std": 0.0, "dt_min": 0.0, "dt_max": 0.0}
    
    return {

        "dt_std": float(dt.std()),
        "dt_min": float(dt.min()),
        "dt_max": float(dt.max()),
        "events": events.height,
    }
    
def build_structure_features(events: pl.DataFrame) -> dict:
    counts = events.group_by("can_id").len()["len"]
    p = counts / counts.sum()
    entropy = -sum(float(pi) * math.log2(float(pi)) for pi in p if float(pi) > 0.0)

    return {
        "unique_ids": int(counts.len()),
        "id_entropy": float(entropy),
        "dominance": float(counts.max() / counts.sum()),
    }
    
# LABELING     
def label_windows_from_metadata(df: pl.DataFrame, file_stem: str, attack_metadata: dict, label_col="label") -> pl.DataFrame:
    # default benign
    df = df.with_columns(pl.lit(0).cast(pl.Int8).alias(label_col))

    meta = attack_metadata.get(file_stem)
    if not meta:
        return df

    # collect any interval-like fields
    intervals = []
    for k, v in meta.items():
        if "interval" in k and isinstance(v, (list, tuple)) and len(v) == 2:
            intervals.append(v)

    if not intervals:
        return df

    expr = None
    for start, end in intervals:
        overlap = (pl.col("t_end") > float(start)) & (pl.col("t_start") < float(end))
        expr = overlap if expr is None else (expr | overlap)

    return df.with_columns(expr.cast(pl.Int8).alias(label_col))