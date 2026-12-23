"""Compare ways of turning the raw text log into a table: Drain3, K-means, Louvain (and a regex as the answer key).

    python research/compare_parsers.py

What it does
  1. Builds the ANSWER KEY with the project's regex: every line gets its true "event type" (template).
  2. Runs each method on the raw lines, twice:
       raw     - the line exactly as it is in the file
       masked  - numbers replaced by <NUM> first (a common, cheap clean-up step)
  3. Grades how well each method grouped the lines, and saves the tables in research/outputs/.
"""
from __future__ import annotations

import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from drain3 import TemplateMiner
from drain3.template_miner_config import TemplateMinerConfig
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import completeness_score, homogeneity_score, silhouette_score
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from sentinel.log_parser import LINE_PATTERN  # noqa: E402

LOG_FILE = ROOT / "data" / "raw" / "sg_sensor_logs.txt"
OUT = ROOT / "research" / "outputs"
NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
ZONE = re.compile(r"in the [a-z-]+ zone")
SEED = 42


# ---------------------------------------------------------------- 1. answer key
def load_lines() -> list[str]:
    return [line.strip() for line in LOG_FILE.read_text(encoding="utf-8").splitlines() if line.strip()]


def true_template(line: str) -> str:
    """The real event type of a line: level + source + message with the changing values blanked out."""
    p = LINE_PATTERN.match(line).groupdict()
    message = ZONE.sub("in the <*> zone", NUMBER.sub("<*>", p["message"]))
    return f'{p["level"]} : {p["source"]} {message}'


def mask_numbers(line: str) -> str:
    return NUMBER.sub("<NUM>", line)


HEADER = re.compile(r"^\d+ \S+ \S+\s+")   # "000001 01/11/2026 00:00:00  " - line number, date, time


TAIL = re.compile(r"\. Loc : .*$")      # ". Loc : Tuas, Lat: 1.32 deg N Log : 103.64 deg E"


def message_only(line: str) -> str:
    """Loghub's 'Content' field: header AND station tail cut off - only possible when you already know the layout."""
    return TAIL.sub("", strip_header(line))


def strip_header(line: str) -> str:
    """Standard Loghub step: cut off the header (number, date, time) so the parser sees the message first."""
    return HEADER.sub("", line)


# ---------------------------------------------------------------- 2. the methods
def run_drain(lines: list[str]) -> tuple[list[int], dict[int, str]]:
    config = TemplateMinerConfig()
    config.profiling_enabled = False
    miner = TemplateMiner(config=config)
    ids = [miner.add_log_message(line)["cluster_id"] for line in lines]
    templates = {c.cluster_id: c.get_template() for c in miner.drain.clusters}
    return ids, templates


def tfidf(lines: list[str]):
    return TfidfVectorizer(token_pattern=r"[^\s,]+", lowercase=False).fit_transform(lines)


def run_kmeans(lines: list[str], k: int) -> list[int]:
    return KMeans(n_clusters=k, random_state=SEED, n_init=10).fit_predict(tfidf(lines)).tolist()


def pick_k_by_silhouette(lines: list[str], candidates=range(5, 61, 5)) -> int:
    """What you would do in real life, when nobody tells you how many templates there are."""
    X = tfidf(lines)
    rng = np.random.default_rng(SEED)
    sample = rng.choice(X.shape[0], size=min(4000, X.shape[0]), replace=False)
    scores = {}
    for k in candidates:
        labels = KMeans(n_clusters=k, random_state=SEED, n_init=10).fit_predict(X)
        scores[k] = silhouette_score(X[sample], labels[sample], metric="cosine")
    return max(scores, key=scores.get)


def run_louvain(lines: list[str], neighbours: int = 10) -> list[int]:
    """Connect every line to its 10 most similar lines, then let Louvain find the 'friend groups'."""
    X = tfidf(lines)
    nn = NearestNeighbors(n_neighbors=neighbours + 1, metric="cosine").fit(X)
    distances, indices = nn.kneighbors(X)
    graph = nx.Graph()
    graph.add_nodes_from(range(len(lines)))
    for i in range(len(lines)):
        for d, j in zip(distances[i, 1:], indices[i, 1:]):
            graph.add_edge(i, int(j), weight=max(1e-6, 1.0 - float(d)))
    communities = nx.community.louvain_communities(graph, weight="weight", seed=SEED)
    labels = [0] * len(lines)
    for cid, members in enumerate(communities):
        for m in members:
            labels[m] = cid
    return labels


# ---------------------------------------------------------------- 3. grading
def grade(truth: list[str], predicted: list[int]) -> dict:
    """Grouping Accuracy (GA) and F1 of Grouping Accuracy (FGA) as in the Loghub-2.0 benchmark, plus two plain-English counts."""
    true_groups: dict[str, set[int]] = defaultdict(set)
    pred_groups: dict[int, set[int]] = defaultdict(set)
    for i, (t, p) in enumerate(zip(truth, predicted)):
        true_groups[t].add(i)
        pred_groups[p].add(i)
    true_sets = {frozenset(s) for s in true_groups.values()}
    exact = [s for s in pred_groups.values() if frozenset(s) in true_sets]
    ga = sum(len(s) for s in exact) / len(truth)
    precision = len(exact) / len(pred_groups)
    recall = len(exact) / len(true_groups)
    fga = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    mixed = [s for s in pred_groups.values() if len({truth[i] for i in s}) > 1]
    split = [t for t, s in true_groups.items() if len({predicted[i] for i in s}) > 1]
    return {
        "groups_found": len(pred_groups),
        "clean": round(homogeneity_score(truth, predicted), 3),        # 1.0 = no group mixes different kinds of message
        "together": round(completeness_score(truth, predicted), 3),    # 1.0 = each kind of message stays in one group
        "GA": round(ga, 3),
        "FGA": round(fga, 3),
        "mixed_groups": len(mixed),                       # one group holds DIFFERENT kinds of message (bad: wrong meaning)
        "lines_in_mixed_groups": sum(len(s) for s in mixed),
        "true_types_split": len(split),                   # one kind of message spread over several groups (annoying, fixable)
    }


# ---------------------------------------------------------------- 4. turn Drain's output into a table
def drain_table(lines: list[str]) -> pd.DataFrame:
    """Use Drain's templates to pull the changing values (<*>) out of every line into columns."""
    config = TemplateMinerConfig()
    config.profiling_enabled = False
    miner = TemplateMiner(config=config)
    ids = [miner.add_log_message(line)["cluster_id"] for line in lines]
    rows = []
    for line, cid in zip(lines, ids):
        template = miner.drain.id_to_cluster[cid].get_template()
        params = miner.extract_parameters(template, line, exact_matching=False) or []
        rows.append({"template_id": cid, "template": template, **{f"p{i + 1}": p.value for i, p in enumerate(params)}})
    return pd.DataFrame(rows)


def regex_table(lines: list[str]) -> pd.DataFrame:
    """The 'expert' way: the known layout + named fields. One tidy, typed table."""
    rows = []
    for line in lines:
        p = LINE_PATTERN.match(line).groupdict()
        values = dict(re.findall(r"([A-Z][a-z]+(?: top)?): (-?\d+(?:\.\d+)?)", p["message"]))
        rows.append({
            "timestamp": pd.to_datetime(p["date"] + " " + p["time"], format="%d/%m/%Y %H:%M:%S"),
            "level": p["level"], "source": p["source"], "station": p["location"],
            "event": true_template(line),
            **{k: float(v) for k, v in values.items()},
            "lat": float(p["lat"]), "lon": float(p["lon"]),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- main
def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    lines = load_lines()
    truth = [true_template(line) for line in lines]
    n_true = len(set(truth))
    print(f"{len(lines):,} lines, {n_true} true event types\n")

    variants = {
        "raw": lines,
        "masked": [mask_numbers(line) for line in lines],
        "header_cut+masked": [mask_numbers(strip_header(line)) for line in lines],
        "message_only+masked": [mask_numbers(message_only(line)) for line in lines],
    }
    k_auto = pick_k_by_silhouette(variants["header_cut+masked"])
    results, drain_templates = [], {}
    for variant, data in variants.items():
        runs = {
            "Drain3": lambda d=data: run_drain(d)[0],
            f"K-means (K={n_true}, told the answer)": lambda d=data: run_kmeans(d, n_true),
            f"K-means (K={k_auto}, picked by silhouette)": lambda d=data: run_kmeans(d, k_auto),
            "Louvain (10-neighbour graph)": lambda d=data: run_louvain(d),
        }
        for name, fn in runs.items():
            start = time.perf_counter()
            labels = fn()
            seconds = time.perf_counter() - start
            row = {"method": name, "input": variant, **grade(truth, labels), "seconds": round(seconds, 2)}
            results.append(row)
            print(row)
        drain_templates[variant] = run_drain(data)[1]

    table = pd.DataFrame(results)
    table.to_csv(OUT / "comparison.csv", index=False)
    print("\n" + table.to_string(index=False))

    for variant, templates in drain_templates.items():
        with open(OUT / f"drain_templates_{variant}.txt", "w", encoding="utf-8") as f:
            for cid, t in sorted(templates.items()):
                f.write(f"{cid:4d}  {t}\n")

    start = time.perf_counter()
    regex_table(lines).to_csv(OUT / "table_regex.csv", index=False)
    print(f"\nregex table: {time.perf_counter() - start:.2f}s")
    drain_table([strip_header(line) for line in lines]).to_csv(OUT / "table_drain.csv", index=False)
    print("saved tables and templates in", OUT)


if __name__ == "__main__":
    main()
