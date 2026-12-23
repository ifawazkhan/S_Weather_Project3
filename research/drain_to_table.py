"""Turn the raw text log into tables with the Drain algorithm (Drain3), the Loghub way.

    python research/drain_to_table.py

The method, step by step
  1. LOG FORMAT  - cut every line into header | content | tail with ONE short format pattern
                   (number, date, time, level ... content ... station, lat, lon). Loghub does this for every dataset.
  2. MASK        - replace numbers in the content by <NUM> so Drain looks at the words, not the values.
  3. DRAIN       - Drain groups the content into event templates and finds the changing parts (<*>).
                   Nobody tells it how many kinds of message there are.
  4. EXTRACT     - pull the values out of every line with its template.
  5. NAME        - give each value a column name from the words around it ("Temp: <*> C" -> Temp_C).
  6. TABLES      - events.csv (one row per line), event_templates.csv (one row per kind of message),
                   readings_wide.csv (the sensor readings, one column per measurement - ready for analysis).
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
from drain3 import TemplateMiner
from drain3.masking import MaskingInstruction
from drain3.template_miner_config import TemplateMinerConfig

ROOT = Path(__file__).resolve().parents[1]
LOG_FILE = ROOT / "data" / "raw" / "sg_sensor_logs.txt"
OUT = ROOT / "research" / "outputs"

# Step 1: the log format - only the frame of the line, not the messages inside it.
LOG_FORMAT = re.compile(
    r"^(?P<seq>\d+) (?P<date>\S+) (?P<time>\S+)\s+(?P<level>[A-Z]+) : "
    r"(?P<content>.*)\. Loc : (?P<station>[^,]+), Lat: (?P<lat>[\d.]+) deg N Log : (?P<lon>[\d.]+) deg E$"
)
NUMBER = r"-?\d+(?:\.\d+)?"
SIMILARITY = 0.7     # Drain's sim_th: how alike two messages must be to share a template (tested: 0.4 mixes kinds)


def make_miner() -> TemplateMiner:
    config = TemplateMinerConfig()
    config.profiling_enabled = False
    config.drain_sim_th = SIMILARITY
    config.masking_instructions = [MaskingInstruction(NUMBER, "NUM")]       # step 2
    return TemplateMiner(config=config)


def column_names(template: str) -> list[str]:
    """Step 5: name every <*> or <NUM> after the word before it and the unit after it: 'Temp: <NUM> C,' -> 'Temp_C'."""
    tokens = template.split()
    names = []
    for i, token in enumerate(tokens):
        if token in ("<NUM>", "<*>"):
            before = tokens[i - 1].strip(":,") if i > 0 else "value"
            after = tokens[i + 1].strip(":,.") if i + 1 < len(tokens) else ""
            unit = after if after in {"C", "%", "hPa", "km/h", "mm", "min", "strikes", "km"} else ""
            name = f"{before}_{unit}" if unit else before
            while name in names:                      # "... <NUM> C, now <NUM> C" -> threshold_C, now_C
                name += "_2"
            names.append(name.replace("/", "_per_"))
    return names


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    lines = [line.strip() for line in LOG_FILE.read_text(encoding="utf-8").splitlines() if line.strip()]

    # Step 1: frame of every line
    frames = []
    for line in lines:
        match = LOG_FORMAT.match(line)
        if match is None:
            print("skipped (does not fit the log format):", line[:80])
            continue
        frames.append(match.groupdict())

    # Step 3: Drain learns the templates (one pass, line by line, like a live stream)
    miner = make_miner()
    cluster_ids = [miner.add_log_message(f["content"])["cluster_id"] for f in frames]
    templates = {c.cluster_id: c.get_template() for c in miner.drain.clusters}

    # Step 4 + 5: pull the values out and name them
    rows = []
    for f, cid in zip(frames, cluster_ids):
        template = templates[cid]
        params = miner.extract_parameters(template, f["content"], exact_matching=False) or []
        values = dict(zip(column_names(template), (p.value for p in params)))
        rows.append({
            "timestamp": pd.to_datetime(f"{f['date']} {f['time']}", format="%d/%m/%Y %H:%M:%S"),
            "seq": int(f["seq"]), "level": f["level"], "station": f["station"],
            "lat": float(f["lat"]), "lon": float(f["lon"]),
            "event_id": f"E{cid}", "values": values,
        })
    events = pd.DataFrame(rows)

    # Table A: event templates (the 'dictionary' of message kinds Drain found)
    counts = events["event_id"].value_counts()
    template_table = pd.DataFrame(
        [{"event_id": f"E{cid}", "lines": int(counts.get(f"E{cid}", 0)), "template": t, "columns": ", ".join(column_names(t))}
         for cid, t in sorted(templates.items())]
    )
    template_table.to_csv(OUT / "event_templates.csv", index=False)

    # Table B: one row per log line (long / generic format)
    flat = pd.concat([events.drop(columns="values"), pd.json_normalize(events["values"].tolist())], axis=1)
    flat.to_csv(OUT / "events.csv", index=False)

    # Table C: the sensor readings, one row per station and time, one column per measurement
    readings = flat[flat["event_id"].isin(template_table.loc[template_table["template"].str.contains("recorded"), "event_id"])]
    measure_cols = [c for c in ["Temp_C", "Humidity_%", "Pressure_hPa", "Wind_km_per_h", "Rain_mm", "top_C", "Lightning_strikes"] if c in readings]
    wide = (readings[["timestamp", "station", *measure_cols]]
            .assign(**{c: lambda d, c=c: pd.to_numeric(d[c], errors="coerce") for c in measure_cols})
            .groupby(["timestamp", "station"], as_index=False).first()
            .rename(columns={"top_C": "CloudTop_C"}))
    wide.to_csv(OUT / "readings_wide.csv", index=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.max_colwidth", 95)
    print(f"{len(lines):,} lines -> {len(templates)} event templates found by Drain\n")
    print("TABLE A - event_templates.csv\n", template_table.to_string(index=False), "\n")
    print("TABLE B - events.csv (first warnings)\n", flat[flat["level"] != "INFO"].head(4).dropna(axis=1, how="all").to_string(index=False), "\n")
    print("TABLE C - readings_wide.csv\n", wide.head(6).to_string(index=False))
    print(f"\n{wide.shape[0]:,} rows x {wide.shape[1]} columns")


if __name__ == "__main__":
    main()
