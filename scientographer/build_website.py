# SPDX-FileCopyrightText: 2026 Alfredo Hernández Inostroza and the Scientographer contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build the interactive citation-network website from a GraphML plus optional
analysis outputs -- the last stage of the pipeline.

Produces a self-contained sigma.js site (frontend vendored under
``website_assets/``) that renders the citation network as a pannable map: each
dot is a paper, positioned by the graph's own layout (``x``/``y``), colourable
by semantic **topic** (the ``topic`` attribute, or else the topics of a
text-embedding map, ``website.network_topics``) or by Leiden/CPM citation
**community** at any resolution the graph carries
(``cpm_communities_at_res=<r>`` attributes), with citation edges, search,
filters, per-group detail panels, a Metrics tab (partition quality vs.
resolution, well-connectedness, per-community health, per-community keywords)
and a Figures tab (word clouds and other pipeline figures).

Inputs are a **manifest of paths**, not imports from sibling DAG modules:
only the GraphML is required; every other input is optional and, when its
file is absent, its panel is simply not emitted (the frontend hides panels
whose JSON is missing). This is what lets the same builder serve a corpus that
ran only the graph stages, and what makes it a clean ``dvc.yaml`` stage.

What comes from where:

- **resolutions** -- read from the GraphML (``cpm_communities_at_res=*``), never
  from a constant, so the dropdown offers exactly what the graph carries.
- **whole-graph metrics vs. resolution** -- the per-partition parquet from
  ``community_quality_metrics.py`` when given; otherwise the graph-level
  ``<metric>_at_res=<r>`` GraphML attributes that DAG also writes.
- **community names** -- the ``top_keywords_at_res=<r>`` vertex attribute
  written by ``community_keywords.py`` when present (the pipeline's
  synonym-aware corrected-IDF labels); otherwise a quick TF-IDF over the
  nodes' own keyword fields, computed here.
- **per-community keyword bars** -- ``community_keyword_scores.parquet`` from
  ``community_keywords.py`` when given; otherwise the same quick TF-IDF.
- **provenance** -- the step records every input carries (the GraphML's
  ``provenance`` attribute, the tables' parquet metadata, the ``provenance.json`` of
  the word-cloud and layout folders), merged, plus this stage's own, written to
  ``provenance.json`` with the environment that built the site (Python, platform,
  every installed package and how they compare with the project's lock); the page
  shows the version and build date next to its "Made with" badge and every step in
  "About this map", opened from the badge.
- **figures** -- any list of files (word-cloud SVGs, PNGs) tagged with the graph
  and resolution they belong to; copied into the site with a ``figures.json``.

Output (default ``reports/website/``)::

    index.html  main.js  styles.css  tour.js        (vendored frontend, copied)
    network_data/
      nodes.json                     per-paper records (+ community id at every resolution, PageRank)
      clusters.json                  topic legend
      communities_by_resolution.json citation-community legend per resolution (+ quality)
      resolution_metrics.json        whole-graph metrics vs. resolution
      resolution_metrics_after_cm.json, connectivity_metrics.json,
      community_distributions.json   (optional panels)
      community_keywords.json        per-resolution, per-community ranked keywords
      figures.json                   the figure gallery index
      provenance.json                how the map was made: every step's record (see _provenance.py)
      abstracts.json, edges_out.bin, edges_in.bin
    figures/                         copied figure files

Serve with ``python -m http.server 8123 --directory reports/website``.
"""

import base64
from collections import Counter, defaultdict
import html
import json
import logging
import math
from pathlib import Path
import re
import shutil
import struct
import sys
from typing import Final, Optional
import xml.etree.ElementTree as ET

from hamilton import driver
from hamilton.function_modifiers import datasaver, unpack_fields
import hamilton.log_setup
import igraph as ig
import numpy as np
import pandas as pd

from scientographer._environment import KEY_PACKAGES, full_environment, require_locked_environment
from scientographer._provenance import (
    PROVENANCE_ATTRIBUTE,
    exact_version,
    history_from_text,
    input_history,
    merge_steps,
    stage_settings,
    step_record,
    utc_now,
)
from scientographer.config import FIGURES_PATH, draw_dag, ensure_dirs, params, tracker_adapters

###################
##   Constants   ##
###################
CURRENT_FILE_NAME = Path(__file__).stem
hamilton.log_setup.setup_logging(logging.INFO)
logger = logging.getLogger(__name__)

EXECUTE = True

GRAPHML_NS: Final[str] = "http://graphml.graphdrawing.org/xmlns"
NS = {"g": GRAPHML_NS}

TOPIC_ATTR: Final[str] = "topic"
COMMUNITY_ATTRIBUTE_PREFIX: Final[str] = "cpm_communities_at_res="
LABEL_ATTRIBUTE_PREFIX: Final[str] = "top_keywords_at_res="
OUTLIER: Final[int] = -1

# params.yaml `website`: the input manifest and the display knobs.
_cfg = params("website")
DEFAULT_COMMUNITY_RESOLUTION: Final[float] = float(_cfg["default_resolution"])  # see docs/RESOLUTION_SELECTION.md

# Communities below this size are left uncoloured/unnamed ("No community").
MIN_NAMED_GROUP_SIZE: Final[int] = int(_cfg["min_named_group_size"])

# The Connectivity Modifier's size floor (params.yaml `communities`), and the size
# above which a community counts as large, for the Metrics tab's before/after summary.
CONNECTIVITY_MODIFIER_MIN_SIZE: Final[int] = int(
    params("communities").get("connectivity_modifier_min_cluster_size") or 11)
LARGE_COMMUNITY_SIZE: Final[int] = 100

# PageRank of every paper on the directed citation graph (the "PageRank" ranking
# of a group's top papers), with the usual damping factor, kept to a few
# significant digits in nodes.json.
PAGERANK_DAMPING: Final[float] = 0.85
PAGERANK_SIGNIFICANT_DIGITS: Final[int] = 4

# How many entries to keep per group for the detail panels.
TOP_PAPERS: Final[int] = 5
TOP_AUTHORS: Final[int] = 5
TOP_KEYWORDS: Final[int] = 10
TOP_KEYWORD_BARS: Final[int] = 12   # keywords per community in community_keywords.json

PALETTE: Final[list[str]] = [
    "#e6194B", "#3cb44b", "#4363d8", "#f58231", "#911eb4",
    "#42d4f4", "#f032e6", "#bfef45", "#fabed4", "#469990",
    "#dcbeff", "#9A6324", "#808000", "#6f6fff", "#a9a9a9",
    "#ff7f50", "#aaffc3", "#ffd8b1", "#ffe119", "#e6beff",
]
OUTLIER_COLOR: Final[str] = "#cccccc"

ASSETS_DIR: Final[Path] = Path(__file__).resolve().parent / "website_assets"
FRONTEND_FILES: Final[tuple[str, ...]] = ("index.html", "main.js", "styles.css", "tour.js", "textmatch.js",
                                         "wordmap.js", "renderer3d.js", "rankings.js", "kde.js", "density.js",
                                         "scientographer-logo-dark.svg", "scientographer-icon.svg", "colorpicker.js")
DATA_SUBDIR: Final[str] = "network_data"
# Extra views of the same papers on other 2-D layouts (e.g. text-embedding maps);
# each becomes `<key>_data/` next to network_data/ and an entry in views.json.
EXTRA_LAYOUTS: Final[list[dict]] = list(_cfg.get("extra_layouts") or [])
BASE_VIEW_LABEL: Final[str] = str(_cfg.get("view_label") or "Citation network")
# The view the site opens on: "network" (the main 2D map) or an extra layout's key.
DEFAULT_VIEW: Final[str] = str(_cfg.get("default_view") or "network")
# Topics for the citation layout when the graph has none of its own: the key of
# an extra layout whose `topic` column to show there ("auto": the first extra
# layout that has topics; "none": none, the Topic colouring is then left out).
NETWORK_TOPICS: Final[str] = str(_cfg.get("network_topics") or "auto")
VIEW_KEY_PATTERN: Final[re.Pattern] = re.compile(r"^[a-z][a-z0-9_]*$")
FIGURES_SUBDIR: Final[str] = "figures"
WORDCLOUDS_DIR: Final[Path] = Path(_cfg["wordclouds_dir"])


def _optional_path(key: str) -> Optional[Path]:
    value = _cfg.get(key)
    return Path(value) if value else None


# The input manifest from params.yaml `website`. Everything but the graphml is
# optional: point `graphml` at any graphml with a layout to build a site for it.
DEFAULT_INPUTS: Final[dict] = dict(
    graphml_path=Path(_cfg["graphml"]),
    topic_metrics_path=_optional_path("topic_metrics"),
    per_community_metrics_path=_optional_path("per_community_metrics"),
    per_partition_metrics_path=_optional_path("per_partition_metrics"),
    after_cm_partition_metrics_path=_optional_path("after_cm_partition_metrics"),
    connectivity_diagnostic_partition_path=_optional_path("connectivity_diagnostic_partition"),
    connectivity_modifier_partition_path=_optional_path("connectivity_modifier_partition"),
    connectivity_modifier_membership_path=_optional_path("connectivity_modifier_membership"),
    community_keyword_scores_path=_optional_path("community_keyword_scores"),
    wordclouds_dir=WORDCLOUDS_DIR,
    default_resolution=DEFAULT_COMMUNITY_RESOLUTION,
    website_dir=Path(_cfg["output_dir"]),
    site_title=str(_cfg.get("title") or "Citation map"),
    extra_layouts=EXTRA_LAYOUTS,
    base_view_label=BASE_VIEW_LABEL,
    default_view=DEFAULT_VIEW,
    network_topics=NETWORK_TOPICS,
)


#####################
##  Aux Functions  ##
#####################
def _to_int(value, default=None):
    if value is None:
        return default
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _to_float(value, default=0.0):
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _centroid(totals: dict, three_d: bool) -> list[float]:
    """A group's mean position: [x, y], or [x, y, z] in a 3-D view."""
    keys = ("sx", "sy", "sz") if three_d else ("sx", "sy")
    return [round(totals[k] / totals["size"], 3) for k in keys]


def _cluster_color(cid: int) -> str:
    return OUTLIER_COLOR if cid < 0 else PALETTE[cid % len(PALETTE)]


def _parse_graphml(graphml_file: Path):
    """Return (nodes, edges, graph_attributes, node_attribute_names):
    nodes = [(graphml_id, attrs_dict)], edges = [(src_idx, tgt_idx)] over the
    dense node index, graph_attributes = the ``<data>`` children of ``<graph>``
    (igraph writes graph-level attributes there), node_attribute_names = every
    declared ``<key for="node">`` name (so absent-on-some-nodes attributes are
    still known)."""
    tree = ET.parse(graphml_file)
    root = tree.getroot()
    keys = {k.attrib["id"]: k.attrib["attr.name"] for k in root.findall("g:key", NS)}
    node_attribute_names = [
        k.attrib["attr.name"] for k in root.findall("g:key", NS) if k.attrib.get("for") == "node"]

    graph_el = root.find("g:graph", NS)
    graph_attributes = {
        keys.get(d.attrib["key"], d.attrib["key"]): d.text
        for d in graph_el.findall("g:data", NS)
    } if graph_el is not None else {}

    nodes, id_to_idx = [], {}
    for node_el in root.findall("g:graph/g:node", NS):
        nid = node_el.attrib["id"]
        attrs = {keys.get(d.attrib["key"], d.attrib["key"]): d.text
                 for d in node_el.findall("g:data", NS)}
        id_to_idx[nid] = len(nodes)
        nodes.append((nid, attrs))

    edges = []
    for edge_el in root.findall("g:graph/g:edge", NS):
        s = id_to_idx.get(edge_el.attrib["source"])
        t = id_to_idx.get(edge_el.attrib["target"])
        if s is not None and t is not None:
            edges.append((s, t))
    return nodes, edges, graph_attributes, node_attribute_names


def _fill_citation_counts_and_sizes(raw_nodes: list, edges: list) -> None:
    """Citation counts and dot sizes for a graph that lacks Gephi's columns.

    A graph laid out in Gephi carries in-degree, degree and node size
    (``Eingangsgrad``, ``Grad`` and ``size`` in its German locale); one laid out
    by the pipeline does not, which left every paper at 0 citations and the
    same tiny dot. Fill them from the graph's own edges (in place, only where
    missing): in-degree = citations received within the corpus, degree = all
    citation links, and size growing linearly with in-degree from 2 to 20, as
    Gephi's default ranking."""
    indegree = [0] * len(raw_nodes)
    degree = [0] * len(raw_nodes)
    for s, t in edges:
        indegree[t] += 1
        degree[s] += 1
        degree[t] += 1
    most = max(indegree, default=0) or 1
    for i, (_, attrs) in enumerate(raw_nodes):
        if attrs.get("Eingangsgrad") is None:
            attrs["Eingangsgrad"] = str(indegree[i])
        if attrs.get("Grad") is None:
            attrs["Grad"] = str(degree[i])
        if attrs.get("size") is None:
            attrs["size"] = str(round(2.0 + 18.0 * _to_int(attrs["Eingangsgrad"], 0) / most, 3))


def _resolutions_from_attribute_names(names) -> list[float]:
    found = set()
    for name in names:
        if name.startswith(COMMUNITY_ATTRIBUTE_PREFIX):
            try:
                found.add(float(name[len(COMMUNITY_ATTRIBUTE_PREFIX):]))
            except ValueError:
                continue
    return sorted(found)


_AT_RES = re.compile(r"^(?P<metric>.+)_at_res=(?P<resolution>[0-9.eE+-]+)$")


def _coerce_scalar(text):
    if text is None:
        return None
    t = text.strip()
    if t.lower() in ("true", "false"):
        return t.lower() == "true"
    try:
        v = float(t)
    except ValueError:
        return t
    if not math.isfinite(v):
        return None
    return int(v) if v.is_integer() and "." not in t and "e" not in t.lower() else v


def _partition_records_from_graph_attributes(graph_attributes: dict) -> list[dict]:
    """Graph-level ``<metric>_at_res=<r>`` attributes -> one record per
    resolution (same shape as the per-partition parquet's rows)."""
    by_resolution: dict[float, dict] = defaultdict(dict)
    for key, text in graph_attributes.items():
        m = _AT_RES.match(key)
        if not m:
            continue
        try:
            resolution = float(m.group("resolution"))
        except ValueError:
            continue
        by_resolution[resolution][m.group("metric")] = _coerce_scalar(text)
    return [{"resolution": r, **by_resolution[r]} for r in sorted(by_resolution)]


def _build_csr(num_nodes: int, edges: list, direction: str):
    """CSR adjacency for the given direction. Returns (offsets, targets)."""
    buckets = [[] for _ in range(num_nodes)]
    if direction == "out":
        for s, t in edges:
            buckets[s].append(t)
    elif direction == "in":
        for s, t in edges:
            buckets[t].append(s)
    else:
        raise ValueError(direction)
    offsets, targets = [0], []
    for b in buckets:
        targets.extend(b)
        offsets.append(len(targets))
    return offsets, targets


def _write_csr(path: Path, offsets: list, targets: list) -> None:
    """Binary CSR (little-endian uint32): [N][offsets N+1][targets]."""
    n = len(offsets) - 1
    with open(path, "wb") as f:
        f.write(struct.pack("<I", n))
        f.write(struct.pack(f"<{len(offsets)}I", *offsets))
        f.write(struct.pack(f"<{len(targets)}I", *targets))


def _top_lists_by_group(records: list[dict], group_field: str) -> dict[int, dict]:
    """Per-group top papers (by in-degree), top authors (by paper count), and top
    *distinctive* keywords (TF-IDF over groups, so generic terms are down-weighted).
    Used for both the topic and community legends (and as the keyword fallback
    when community_keywords.py has not run)."""
    papers: dict[int, list] = defaultdict(list)
    authors: dict[int, Counter] = defaultdict(Counter)
    kw_in_group: dict[int, Counter] = defaultdict(Counter)
    kw_n_groups: Counter = Counter()
    group_size: Counter = Counter()

    for r in records:
        gid = r.get(group_field)
        if gid is None:
            continue
        group_size[gid] += 1
        papers[gid].append((r.get("indegree", 0) or 0, r.get("title", ""), r.get("year")))
        for a in (r.get("authors") or "").split("|"):
            a = a.strip()
            if a:
                authors[gid][a] += 1
        seen = set()
        for k in (r.get("keywords") or "").split("|"):
            kl = k.strip().lower()
            if kl and kl not in seen:
                seen.add(kl)
                kw_in_group[gid][kl] += 1
    for gid, kws in kw_in_group.items():
        for kl in kws:
            kw_n_groups[kl] += 1
    n_groups = len(group_size) or 1

    out: dict[int, dict] = {}
    for gid, size in group_size.items():
        top_papers = [
            {"title": t, "year": y, "in_degree": int(d)}
            for d, t, y in sorted(papers[gid], key=lambda x: x[0], reverse=True)[:TOP_PAPERS] if t
        ]
        top_authors = [{"name": a, "papers": c} for a, c in authors[gid].most_common(TOP_AUTHORS)]
        scored = []
        for kl, df in kw_in_group[gid].items():
            score = (df / size) * math.log(n_groups / (1 + kw_n_groups[kl]))
            if score > 0:
                scored.append((score, kl))
        scored.sort(reverse=True)
        top_keywords = [{"keyword": kl, "tfidf": round(s, 4)} for s, kl in scored[:TOP_KEYWORDS]]
        out[gid] = {"top_papers": top_papers, "top_authors": top_authors, "top_keywords": top_keywords}
    return out


def _label_from_keywords(top_keywords: list[dict], fallback: str) -> str:
    return ", ".join(k["keyword"] for k in top_keywords[:3]) if top_keywords else fallback


def _resolution_communities(a: dict, resolutions: list[float]) -> dict[str, int]:
    """This paper's community id at every resolution the graph carries."""
    return {str(r): _to_int(a.get(f"{COMMUNITY_ATTRIBUTE_PREFIX}{r}"), OUTLIER) for r in resolutions}


def _read_table(path: Path) -> pd.DataFrame:
    """A Parquet, CSV or TSV table, by file extension."""
    path = Path(path)
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path, sep="\t" if path.suffix in (".tsv", ".tab") else ",")


def _view_groupings(topic_label: str, has_topics: bool = True) -> list[dict]:
    """The frontend's grouping config for a view: the resolution-indexed citation
    communities, then the layout's topics/clusters when it has any (otherwise
    colouring by topic would only paint every paper grey)."""
    groupings = [
        {"key": "community", "label": "Community", "legendLabel": "Communities", "nodeField": "community",
         "colorField": "community_color", "noneLabel": "No community", "citation": True},
    ]
    if has_topics:
        groupings.append(
            {"key": "cluster", "label": topic_label, "legendLabel": f"{topic_label}s", "file": "clusters.json",
             "nodeField": "cluster", "colorField": "color", "noneLabel": f"No {topic_label.lower()}",
             "semantic": True})
    return groupings


def _extra_view(
    spec: dict,
    node_records: list[dict],
    edges: list,
    community_quality_lookup: dict,
    community_labels_from_graph: dict,
    resolutions: list[float],
    community_resolution: Optional[float],
    connectivity_modifier_membership_df: Optional[pd.DataFrame] = None,
) -> dict:
    """One extra view: the papers of `spec["positions"]` (a table with `doi`, `x`,
    `y`, optionally `z` (a 3D view), `topic` (integer, -1 = none) and `topic_name`) placed on that
    layout, with the citation communities of every resolution recomputed for
    those papers, the citations among them, and optional time snapshots
    (`spec["snapshots"]`: {"cutoffs": [...], "snapshots": {"<year>": {"<doi>": [x, y]}}}).
    Papers of the layout that are not in the citation graph are left out."""
    key = str(spec["key"])
    if not VIEW_KEY_PATTERN.match(key) or key == DATA_SUBDIR.removesuffix("_data"):
        raise ValueError(f"extra layout key {key!r}: use lower-case letters, digits and _ (not 'network')")
    table = _read_table(Path(spec["positions"]))
    missing = {"doi", "x", "y"} - set(table.columns)
    if missing:
        raise ValueError(f"extra layout {key!r}: {spec['positions']} lacks column(s) {sorted(missing)}")
    table = table.assign(doi=table["doi"].astype(str).str.strip().str.lower()).drop_duplicates("doi")
    by_doi = table.set_index("doi")
    has_topics = "topic" in table.columns
    three_d = "z" in table.columns
    if three_d and spec.get("snapshots"):
        raise ValueError(f"extra layout {key!r}: time snapshots are 2-D; a 3-D view (a `z` column) cannot have them")

    keep = [i for i, r in enumerate(node_records) if r["doi"].lower() in by_doi.index]
    new_index = {old: new for new, old in enumerate(keep)}
    records = []
    for i in keep:
        row = by_doi.loc[node_records[i]["doi"].lower()]
        topic = _to_int(row["topic"], OUTLIER) if has_topics and pd.notna(row["topic"]) else OUTLIER
        records.append({
            **node_records[i],
            "x": round(float(row["x"]), 3),
            "y": round(float(row["y"]), 3),
            **({"z": round(float(row["z"]), 3)} if three_d else {}),
            "cluster": topic,
            "color": _cluster_color(topic),
        })
    logger.info("extra layout %s: %d of %d papers of %s are in the citation graph", key, len(records),
                len(table), spec["positions"])

    clusters = clusters_legend(records, {})
    if has_topics and "topic_name" in table.columns:
        names = table.dropna(subset=["topic_name"]).groupby("topic")["topic_name"].agg(lambda v: v.mode().iat[0])
        for cid, name in names.items():
            entry = clusters.get(str(_to_int(cid, OUTLIER)))
            if entry is not None and str(name).strip():
                entry["name"] = str(name).strip()

    communities = communities_legend_by_resolution(
        records, community_quality_lookup, community_labels_from_graph, resolutions)
    # The baked community colours follow this view's legend (a community can be
    # named on the full graph but fall below MIN_NAMED_GROUP_SIZE here).
    named_here = communities.get(str(community_resolution), {})
    for r in records:
        r["community_color"] = (named_here[str(r["community"])]["color"]
                                if str(r["community"]) in named_here else OUTLIER_COLOR)

    view_edges = [(new_index[s], new_index[t]) for s, t in edges if s in new_index and t in new_index]
    masks = _well_connected_masks(records, connectivity_modifier_membership_df, resolutions)
    _add_well_connected_sizes(communities, records, masks)

    snapshots = None
    if spec.get("snapshots"):
        with open(spec["snapshots"], "r", encoding="utf-8") as f:
            raw = json.load(f)
        id_by_doi = {r["doi"].lower(): r["id"] for r in records}
        snapshots = {"cutoffs": list(raw["cutoffs"]), "snapshots": {}}
        for cutoff, coords in raw["snapshots"].items():
            snapshots["snapshots"][str(cutoff)] = {"coords": {
                id_by_doi[doi.strip().lower()]: [round(float(x), 3), round(float(y), 3)]
                for doi, (x, y) in coords.items() if doi.strip().lower() in id_by_doi}}
    return {
        "key": key,
        "label": str(spec.get("label") or key),
        "subtitle": str(spec.get("subtitle") or ""),
        "topic_label": str(spec.get("topic_label") or "Topic"),
        # What the view opens coloured by: its own topics when it brings some (an
        # embedding map), its communities otherwise (a citation layout); a spec's
        # `color_by` (community or cluster) chooses.
        "color_by": str(spec.get("color_by") or ("cluster" if clusters else "community")),
        "dims": 3 if three_d else 2,
        "records": records,
        "edges": view_edges,
        "clusters": clusters,
        "communities": communities,
        "snapshots": snapshots,
        "well_connected": _well_connected_payload(masks, len(records)) if masks else None,
    }


def _well_connected_masks(records: list[dict], cm_membership: Optional[pd.DataFrame],
                          resolutions: list[float]) -> dict[str, np.ndarray]:
    """resolution (str) -> per-record bool: the paper is in a community the
    Connectivity Modifier kept at that resolution. Only resolutions with a
    Modifier result appear (it can skip resolutions, see
    `communities.connectivity_modifier_max_community_size`)."""
    if cm_membership is None:
        return {}
    by_doi = cm_membership.assign(_doi=cm_membership["node_name"].astype(str).str.strip().str.lower()) \
        .drop_duplicates("_doi").set_index("_doi")
    position = by_doi.index.get_indexer([r["doi"].strip().lower() for r in records])
    masks = {}
    for resolution in resolutions:
        column = f"connectivity_modified_community_at_res={resolution}"
        if column not in by_doi.columns:
            continue
        kept_ids = by_doi[column].to_numpy()
        masks[str(resolution)] = np.where(position >= 0, kept_ids[np.maximum(position, 0)] >= 0, False)
    return masks


def _add_well_connected_sizes(communities: dict, records: list[dict], masks: dict[str, np.ndarray]) -> None:
    """Each community's number of well-connected papers (`well_connected_size`)
    at every resolution with a Connectivity Modifier result."""
    for res_key, mask in masks.items():
        legend = communities.get(res_key)
        if not legend:
            continue
        counts: Counter = Counter(r["communities"].get(res_key, OUTLIER) for r, kept in zip(records, mask) if kept)
        for cid, entry in legend.items():
            entry["well_connected_size"] = int(counts.get(int(cid), 0))


def _well_connected_payload(masks: dict[str, np.ndarray], n_records: int) -> dict:
    """The masks as little-endian bitsets over the view's node order, base64."""
    return {"n": n_records, "resolutions": {
        res_key: base64.b64encode(np.packbits(mask.astype(np.uint8), bitorder="little").tobytes()).decode("ascii")
        for res_key, mask in masks.items()}}


def _connectivity_summary(records: list[dict], cm_membership: Optional[pd.DataFrame], resolutions: list[float],
                          min_size: int = CONNECTIVITY_MODIFIER_MIN_SIZE,
                          named_size: int = MIN_NAMED_GROUP_SIZE,
                          large_size: int = LARGE_COMMUNITY_SIZE) -> dict:
    """Per resolution, what the Connectivity Modifier did, for the Metrics tab:
    communities and papers before (the Leiden partition) and after (the Modifier's
    well-connected communities) in explicit size populations; every removed paper
    by why it left (its community was under the size floor, or it failed the
    minimum-cut test and dissolved or was trimmed off); and each original
    community's outcome (unchanged, trimmed, split, dissolved) by its original
    size. Empty when the project has no Modifier result."""
    if cm_membership is None:
        return {}
    by_doi = cm_membership.assign(_doi=cm_membership["node_name"].astype(str).str.strip().str.lower()) \
        .drop_duplicates("_doi").set_index("_doi")
    position = by_doi.index.get_indexer([r["doi"].strip().lower() for r in records])

    populations = {"all": ("All communities", 1, None), "singleton": ("Singletons (1 paper)", 1, 1),
                   "at_least_2": ("2 or more papers", 2, None)}
    populations[f"at_least_{min_size}"] = (f"{min_size} or more papers (the size floor)", min_size, None)
    populations[f"at_least_{named_size}"] = (f"{named_size} or more papers (in the legend)", named_size, None)
    populations[f"over_{large_size}"] = (f"More than {large_size} papers", large_size + 1, None)
    starts = sorted({1, 2, min_size, named_size, large_size + 1})
    bands = []
    for low, next_low in zip(starts, starts[1:] + [None]):
        high = None if next_low is None else next_low - 1
        key = "over_%d" % large_size if high is None else ("singleton" if low == high == 1 else f"{low}_to_{high}")
        label = (f"More than {large_size} papers" if high is None else
                 "1 paper" if low == high == 1 else f"{low}–{high} papers")
        bands.append((key, label, low, high))

    def in_range(sizes: pd.Series, low: int, high: Optional[int]) -> pd.Series:
        return (sizes >= low) & (sizes <= high) if high is not None else sizes >= low

    def counts(sizes: pd.Series) -> dict:
        return {key: {"communities": int(in_range(sizes, low, high).sum()),
                      "papers": int(sizes[in_range(sizes, low, high)].sum())}
                for key, (_, low, high) in populations.items()}

    by_resolution = {}
    for resolution in resolutions:
        column = f"connectivity_modified_community_at_res={resolution}"
        if column not in by_doi.columns:
            continue
        res_key = str(resolution)
        after_ids = by_doi[column].to_numpy()
        papers = pd.DataFrame({
            "origin": [r["communities"].get(res_key, OUTLIER) for r in records],
            "after": np.where(position >= 0, after_ids[np.maximum(position, 0)], -1),
        })
        papers = papers[papers["origin"] != OUTLIER]
        kept = papers["after"] >= 0
        origin_size = papers.groupby("origin").size()
        origin_kept = papers[kept].groupby("origin").size().reindex(origin_size.index, fill_value=0)
        pieces = papers[kept].groupby("origin")["after"].nunique().reindex(origin_size.index, fill_value=0)

        removed = papers[~kept]
        removed_size = removed["origin"].map(origin_size)
        removed_survived = removed["origin"].map(pieces) > 0
        removed_papers = {
            "in_singletons": int((removed_size == 1).sum()),
            "in_communities_below_floor": int(((removed_size > 1) & (removed_size < min_size)).sum()),
            "in_communities_dissolved_by_cuts": int(((removed_size >= min_size) & ~removed_survived).sum()),
            "trimmed_from_surviving_communities": int(((removed_size >= min_size) & removed_survived).sum()),
        }
        outcome = pd.Series(np.select(
            [pieces == 0, pieces > 1, origin_kept == origin_size], ["dissolved", "split", "unchanged"], "trimmed"),
            index=origin_size.index)
        outcome_by_origin_size = []
        for key, _, low, high in bands:
            in_band = outcome[in_range(origin_size, low, high)]
            outcome_by_origin_size.append(
                {"band": key, **{o: int((in_band == o).sum()) for o in ("unchanged", "trimmed", "split", "dissolved")}})
        by_resolution[res_key] = {
            "papers_total": int(len(papers)),
            "papers_kept": int(kept.sum()),
            "before": counts(origin_size),
            "after": counts(papers[kept].groupby("after").size()),
            "removed_papers": removed_papers,
            "outcome_by_origin_size": outcome_by_origin_size,
        }
    if not by_resolution:
        return {}
    return {
        "minimum_size": min_size,
        "legend_population": f"at_least_{named_size}",
        "populations": [{"key": key, "label": label} for key, (label, _, _) in populations.items()],
        "origin_bands": [{"key": key, "label": label} for key, label, _, _ in bands],
        "by_resolution": by_resolution,
    }


def _optional_parquet(path) -> Optional[pd.DataFrame]:
    if path is None:
        return None
    path = Path(path)
    if not path.exists():
        logger.info("optional input absent, its panel is skipped: %s", path)
        return None
    return pd.read_parquet(path)


def _partition_records(df: pd.DataFrame) -> list[dict]:
    """A per-partition parquet as a resolution-sorted list of records, NaN/inf →
    null so it survives json.dump/JSON.parse."""
    records = []
    for row in df.sort_values("resolution").itertuples(index=False):
        records.append({
            k: (None if isinstance(v, float) and not math.isfinite(v) else v)
            for k, v in row._asdict().items()
        })
    return records


_WORDCLOUD_RESOLUTION = re.compile(r"_at_(?P<resolution>[0-9.]+)_")
_WORDCLOUD_GRAPH = re.compile(r"^(?:tdidf|frequency)_(?P<graph>.+?)_wordcloud_at_")


def discover_wordcloud_figures(keywords_level_data_path: Path = WORDCLOUDS_DIR) -> list[dict]:
    """The word-cloud SVGs written by wordclouds.py, as
    figure-manifest entries. The graph and resolution are parsed from the path
    (``<run>/wordclouds/<kind>_[<graph_label>_]wordcloud_at_<resolution>_...svg``)."""
    root = Path(keywords_level_data_path)
    # Either a tree of per-run dirs (<run>/wordclouds/*.svg) or one run dir on its own.
    found = sorted(set(root.glob("*/wordclouds/*.svg")) | set(root.glob("wordclouds/*.svg")))
    entries = []
    for svg in found:
        stem = svg.stem
        res_match = _WORDCLOUD_RESOLUTION.search(stem)
        graph_match = _WORDCLOUD_GRAPH.search(stem)
        kind = "frequency-wordcloud" if stem.startswith("frequency") else "tfidf-wordcloud"
        graph = graph_match.group("graph") if graph_match else None
        resolution = float(res_match.group("resolution")) if res_match else None
        title = ("Keyword frequency" if kind == "frequency-wordcloud" else "Distinguishing keywords (TF-IDF)")
        if graph:
            title += f" · {graph.replace('_', ' ')}"
        if resolution is not None:
            title += f" · resolution {resolution}"
        entries.append({"path": str(svg), "kind": kind, "graph": graph, "resolution": resolution, "title": title})
    return entries


##################
##     Main     ##
##################
def _main() -> int:
    ensure_dirs(FIGURES_PATH)
    inputs = dict(DEFAULT_INPUTS)
    inputs["figure_manifest"] = discover_wordcloud_figures()
    outputs = ["assembled_website"]
    import __main__
    dr = (
        driver.Builder()
        .with_modules(__main__)
        .with_adapters(*tracker_adapters(CURRENT_FILE_NAME))  # params.yaml `tracker.enabled`
        .build()
    )
    dr.validate_execution(outputs, inputs=inputs)
    draw_dag(dr, CURRENT_FILE_NAME, outputs, inputs)
    if EXECUTE:
        dr.execute(outputs, inputs=inputs)
    return 0


#########################
##    DAG Definition   ##
#########################
@unpack_fields("raw_nodes", "edges", "graph_attributes", "node_attribute_names")
def parsed_graphml(graphml_path: Path) -> tuple[list, list, dict, list]:
    raw_nodes, edges, graph_attributes, node_attribute_names = _parse_graphml(graphml_path)
    _fill_citation_counts_and_sizes(raw_nodes, edges)
    logger.info("parsed graphml: %d nodes, %d edges, %d graph-level attributes",
                len(raw_nodes), len(edges), len(graph_attributes))
    return raw_nodes, edges, graph_attributes, node_attribute_names


def resolutions(node_attribute_names: list) -> list[float]:
    """Every Leiden/CPM resolution the graph carries a community assignment for."""
    found = _resolutions_from_attribute_names(node_attribute_names)
    logger.info("graph carries %d community resolutions: %s", len(found), found)
    return found


def community_resolution(resolutions: list[float], default_resolution: float) -> Optional[float]:
    """The resolution the map is coloured by on load: the requested default when
    the graph has it, else the lowest one (with a warning), else None."""
    if not resolutions:
        logger.warning("graph has no community assignments; the community grouping will be empty")
        return None
    if default_resolution in resolutions:
        return default_resolution
    logger.warning("default resolution %s not on the graph; using %s", default_resolution, resolutions[0])
    return resolutions[0]


def topic_metrics(topic_metrics_path: Optional[Path]) -> dict:
    """Optional per-topic citation-community metrics from topic_community_analysis.py."""
    if topic_metrics_path is not None and Path(topic_metrics_path).exists():
        with open(topic_metrics_path, "r", encoding="utf-8") as f:
            m = json.load(f)
        logger.info("loaded topic-community metrics for %d topics", len(m))
        return m
    logger.info("no topic-community metrics (topic panels omit them)")
    return {}


def network_topic_source(raw_nodes: list, extra_layouts: list, network_topics: str) -> Optional[dict]:
    """Topics for the citation layout borrowed from a text-embedding map, when the
    graph carries no `topic` of its own: {"label", "topic": {doi: id}, "names":
    {id: name}}, or None (the graph has topics, or no map with topics is chosen)."""
    if any(_to_int(a.get(TOPIC_ATTR), OUTLIER) >= 0 for _, a in raw_nodes) or network_topics == "none":
        return None
    for spec in extra_layouts:
        if network_topics not in ("auto", str(spec.get("key"))):
            continue
        table = _read_table(Path(spec["positions"]))
        if "topic" not in table.columns:
            if network_topics != "auto":
                raise ValueError(f"website.network_topics: extra layout {network_topics!r} has no topic column")
            continue
        table = table.dropna(subset=["topic"]).assign(doi=lambda t: t["doi"].astype(str).str.strip().str.lower())
        names = {}
        if "topic_name" in table.columns:
            named = table.dropna(subset=["topic_name"])
            names = {_to_int(t): str(n).strip() for t, n in
                     named.groupby("topic")["topic_name"].agg(lambda v: v.mode().iat[0]).items() if str(n).strip()}
        label = str(spec.get("label") or spec["key"]).removesuffix(" embedding")
        logger.info("citation layout coloured by the topics of extra layout %s", spec["key"])
        return {"label": f"{label} {str(spec.get('topic_label') or 'Topic').lower()}",
                "topic": dict(zip(table["doi"], table["topic"].map(lambda t: _to_int(t, OUTLIER)))),
                "names": names}
    if network_topics != "auto":
        raise ValueError(f"website.network_topics: no extra layout with key {network_topics!r}")
    return None


def paper_pagerank(raw_nodes: list, edges: list) -> list[float]:
    """Every paper's PageRank on the directed citation graph (a citation passes
    rank from the citing paper to the cited one), in node order, rounded to
    PAGERANK_SIGNIFICANT_DIGITS significant digits. Sums to 1 over the papers."""
    graph = ig.Graph(n=len(raw_nodes), edges=edges, directed=True)
    scores = graph.pagerank(damping=PAGERANK_DAMPING, directed=True) if len(raw_nodes) else []
    return [float(f"{score:.{PAGERANK_SIGNIFICANT_DIGITS}g}") for score in scores]


def node_records(raw_nodes: list, resolutions: list[float], community_resolution: Optional[float],
                 network_topic_source: Optional[dict] = None,
                 paper_pagerank: Optional[list[float]] = None) -> list[dict]:
    """Per-paper web records: position (graph x/y), semantic topic (`cluster`
    + `color`; the graph's `topic`, else `network_topic_source`'s), citation
    community at the default resolution (`community` +
    `community_color`, greyed below MIN_NAMED_GROUP_SIZE), the community id at
    every resolution (`communities`), PageRank on the whole citation graph
    (`pagerank`, when given; every view keeps the full graph's value), and
    display metadata."""
    community_attr = f"{COMMUNITY_ATTRIBUTE_PREFIX}{community_resolution}" if community_resolution is not None else None
    community_sizes: Counter = Counter(
        _to_int(a.get(community_attr), OUTLIER) for _, a in raw_nodes) if community_attr else Counter()

    borrowed = network_topic_source["topic"] if network_topic_source else None
    records = []
    for index, (nid, a) in enumerate(raw_nodes):
        topic = (borrowed.get((a.get("name") or "").strip().lower(), OUTLIER) if borrowed is not None
                 else _to_int(a.get(TOPIC_ATTR), OUTLIER))
        community = _to_int(a.get(community_attr), OUTLIER) if community_attr else OUTLIER
        named = community >= 0 and community_sizes[community] >= MIN_NAMED_GROUP_SIZE
        mesh = (a.get("mesh") or "").strip()  # PubMed corpora only; omitted elsewhere to keep nodes.json small
        records.append({
            "id": nid,
            "title": (a.get("title") or "").strip(),
            "authors": (a.get("authors") or "").strip(),
            "keywords": (a.get("keywords") or "").strip(),
            **({"mesh": mesh} if mesh else {}),
            "year": _to_int(a.get("year")),
            "journal": (a.get("journal") or "").strip(),
            "doi": (a.get("name") or "").strip(),
            "cluster": topic,
            "color": _cluster_color(topic),
            "community": community,
            "community_color": _cluster_color(community) if named else OUTLIER_COLOR,
            "communities": _resolution_communities(a, resolutions),
            "x": round(_to_float(a.get("x"), 0.0), 3),
            "y": round(_to_float(a.get("y"), 0.0), 3),
            "size": round(_to_float(a.get("size"), 1.0), 3),
            "indegree": _to_int(a.get("Eingangsgrad"), 0),
            "degree": _to_int(a.get("Grad"), 0),
            **({"pagerank": paper_pagerank[index]} if paper_pagerank is not None else {}),
        })
    return records


def abstracts(raw_nodes: list) -> dict:
    return {nid: (a.get("abstract") or "").strip()
            for nid, a in raw_nodes if (a.get("abstract") or "").strip()}


def community_labels_from_graph(raw_nodes: list, resolutions: list[float]) -> dict[str, dict[str, str]]:
    """resolution (str) -> community_id (str) -> label, from the
    ``top_keywords_at_res=<r>`` vertex attributes written by
    community_keywords.py. Empty where the graph has no such attribute."""
    labels: dict[str, dict[str, str]] = {}
    for r in resolutions:
        label_attr = f"{LABEL_ATTRIBUTE_PREFIX}{r}"
        community_attr = f"{COMMUNITY_ATTRIBUTE_PREFIX}{r}"
        per_community: dict[str, str] = {}
        for _, a in raw_nodes:
            label = (a.get(label_attr) or "").strip()
            if not label:
                continue
            cid = _to_int(a.get(community_attr), OUTLIER)
            if cid >= 0 and str(cid) not in per_community:
                per_community[str(cid)] = label
        if per_community:
            labels[str(r)] = per_community
    if labels:
        logger.info("community labels from the graph at %d resolutions", len(labels))
    return labels


def clusters_legend(node_records: list[dict], topic_metrics: dict,
                    network_topic_source: Optional[dict] = None) -> dict:
    """Legend for the semantic `cluster` (topic) grouping (named by the topic
    source's names when the topics are borrowed from a text-embedding map)."""
    top_lists = _top_lists_by_group(node_records, "cluster")
    agg: dict[int, dict] = defaultdict(lambda: {"size": 0, "sx": 0.0, "sy": 0.0})
    for r in node_records:
        g = agg[r["cluster"]]
        g["size"] += 1
        g["sx"] += r["x"]
        g["sy"] += r["y"]
        g["sz"] = g.get("sz", 0.0) + r.get("z", 0.0)

    three_d = any("z" in r for r in node_records)
    clusters = {}
    for cid in sorted(agg):
        if cid < 0:
            continue
        lists = top_lists.get(cid, {})
        kws = lists.get("top_keywords", [])
        a = agg[cid]
        entry = {
            "id": cid,
            "name": _label_from_keywords(kws, f"Topic {cid}"),
            "color": _cluster_color(cid),
            "centroid": _centroid(a, three_d),
            "size": a["size"],
            "top_papers": lists.get("top_papers", []),
            "top_authors": lists.get("top_authors", []),
            "top_keywords": kws,
        }
        m = topic_metrics.get(str(cid))
        if m is not None:
            entry["community_metrics"] = m
        if network_topic_source and network_topic_source["names"].get(cid):
            entry["name"] = network_topic_source["names"][cid]
        clusters[str(cid)] = entry
    return clusters


def per_community_quality_df(per_community_metrics_path: Optional[Path]) -> Optional[pd.DataFrame]:
    """Per-(resolution, community) quality metrics from community_quality_metrics.py."""
    return _optional_parquet(per_community_metrics_path)


def per_partition_quality_df(per_partition_metrics_path: Optional[Path]) -> Optional[pd.DataFrame]:
    """Per-resolution partition-level quality metrics from community_quality_metrics.py."""
    return _optional_parquet(per_partition_metrics_path)


def per_partition_quality_after_cm_df(after_cm_partition_metrics_path: Optional[Path]) -> Optional[pd.DataFrame]:
    return _optional_parquet(after_cm_partition_metrics_path)


def connectivity_diagnostic_partition_df(connectivity_diagnostic_partition_path: Optional[Path]) -> Optional[pd.DataFrame]:
    return _optional_parquet(connectivity_diagnostic_partition_path)


def connectivity_modifier_partition_df(connectivity_modifier_partition_path: Optional[Path]) -> Optional[pd.DataFrame]:
    return _optional_parquet(connectivity_modifier_partition_path)


def community_keyword_scores_df(community_keyword_scores_path: Optional[Path]) -> Optional[pd.DataFrame]:
    """Long-form ranked keywords per (resolution, community) from community_keywords.py."""
    return _optional_parquet(community_keyword_scores_path)


def community_quality_lookup(per_community_quality_df: Optional[pd.DataFrame]) -> dict:
    """resolution (str) -> community_id (str) -> quality metrics."""
    if per_community_quality_df is None:
        return {}
    quality_fields = [
        "community_size", "conductance", "conductance_out", "conductance_in",
        "internal_edge_density", "internal_edge_surprise",
        "internal_directed_edge_count", "boundary_edge_count",
    ]
    present = [f for f in quality_fields if f in per_community_quality_df.columns]
    lookup: dict[str, dict[str, dict]] = defaultdict(dict)
    for row in per_community_quality_df.itertuples(index=False):
        lookup[str(row.resolution)][str(int(row.community_id))] = {f: getattr(row, f) for f in present}
    return dict(lookup)


def resolution_metrics_records(
    per_partition_quality_df: Optional[pd.DataFrame], graph_attributes: dict
) -> list[dict]:
    """Whole-graph metrics vs. resolution: the per-partition parquet when given,
    else the graph-level ``<metric>_at_res=<r>`` attributes on the GraphML.
    Empty when neither exists (the Metrics tab stays hidden)."""
    if per_partition_quality_df is not None:
        return _partition_records(per_partition_quality_df)
    records = _partition_records_from_graph_attributes(graph_attributes)
    if records:
        logger.info("resolution metrics taken from %d graph-level attribute sets", len(records))
    return records


def resolution_metrics_after_cm_records(per_partition_quality_after_cm_df: Optional[pd.DataFrame]) -> list[dict]:
    return _partition_records(per_partition_quality_after_cm_df) if per_partition_quality_after_cm_df is not None else []


def connectivity_metrics_records(
    connectivity_diagnostic_partition_df: Optional[pd.DataFrame],
    connectivity_modifier_partition_df: Optional[pd.DataFrame],
) -> list[dict]:
    """The well-connectedness diagnostic merged with the Connectivity Modifier
    before/after summary, one record per resolution."""
    if connectivity_diagnostic_partition_df is None:
        return []
    modifier_by_resolution = (
        {r["resolution"]: r for r in _partition_records(connectivity_modifier_partition_df)}
        if connectivity_modifier_partition_df is not None else {})
    merged = []
    for diagnostic in _partition_records(connectivity_diagnostic_partition_df):
        merged.append({**diagnostic, **modifier_by_resolution.get(diagnostic["resolution"], {})})
    return merged


def community_distribution_records(
    per_community_quality_df: Optional[pd.DataFrame], community_resolution: Optional[float]
) -> dict:
    """Every community's health metrics at every resolution, as parallel numeric
    arrays per resolution (the singleton mass never reaches the legend, so the
    health views need this)."""
    if per_community_quality_df is None:
        return {}

    def _rounded(values, digits: int) -> list:
        return [round(float(v), digits) if math.isfinite(v) else None for v in values]

    by_resolution: dict[str, dict] = {}
    for resolution, group in per_community_quality_df.groupby("resolution"):
        group = group.sort_values("community_size", ascending=False)
        by_resolution[str(resolution)] = {
            "community_id": [int(v) for v in group["community_id"]],
            "community_size": [int(v) for v in group["community_size"]],
            "conductance": _rounded(group["conductance"], 4),
            "internal_edge_density": _rounded(group["internal_edge_density"], 5),
            "internal_edge_surprise": _rounded(group["internal_edge_surprise"], 2),
        }
    return {"default_resolution": str(community_resolution), "by_resolution": by_resolution}


def communities_legend_by_resolution(
    node_records: list[dict],
    community_quality_lookup: dict,
    community_labels_from_graph: dict,
    resolutions: list[float],
) -> dict:
    """Per-resolution citation-community legend: for every resolution the graph
    carries, top papers/authors/keywords + centroid for communities of at least
    MIN_NAMED_GROUP_SIZE, merged with the true full-network quality metrics
    where available. Names prefer the pipeline's labels on the graph."""
    result = {}
    for resolution in resolutions:
        res_key = str(resolution)
        quality_for_res = community_quality_lookup.get(res_key, {})
        labels_for_res = community_labels_from_graph.get(res_key, {})
        recs_at_res = [{**r, "community": r["communities"].get(res_key, OUTLIER)} for r in node_records]
        top_lists = _top_lists_by_group(recs_at_res, "community")

        agg: dict[int, dict] = defaultdict(lambda: {"size": 0, "sx": 0.0, "sy": 0.0})
        for r in recs_at_res:
            g = agg[r["community"]]
            g["size"] += 1
            g["sx"] += r["x"]
            g["sy"] += r["y"]
            g["sz"] = g.get("sz", 0.0) + r.get("z", 0.0)

        three_d = any("z" in r for r in recs_at_res)
        communities = {}
        for cid in sorted(agg):
            if cid < 0 or agg[cid]["size"] < MIN_NAMED_GROUP_SIZE:
                continue
            lists = top_lists.get(cid, {})
            kws = lists.get("top_keywords", [])
            a = agg[cid]
            graph_label = labels_for_res.get(str(cid))
            entry = {
                "id": cid,
                "name": graph_label or _label_from_keywords(kws, f"Community {cid}"),
                "name_source": "pipeline" if graph_label else "site",
                "color": _cluster_color(cid),
                "centroid": _centroid(a, three_d),
                "size": a["size"],
                "top_papers": lists.get("top_papers", []),
                "top_authors": lists.get("top_authors", []),
                "top_keywords": kws,
            }
            quality = quality_for_res.get(str(cid))
            if quality is not None:
                entry["quality"] = quality
                if int(quality["community_size"]) != a["size"]:
                    entry["true_size"] = int(quality["community_size"])
            communities[str(cid)] = entry
        result[res_key] = communities
    return result


def community_keywords_records(
    communities_legend_by_resolution: dict,
    community_keyword_scores_df: Optional[pd.DataFrame],
) -> dict:
    """resolution -> community_id -> ranked [{keyword, score}] for every named
    community. From community_keywords.py's scores when given (one method
    across parquet, graph and site); else the site's own quick TF-IDF."""
    by_resolution: dict[str, dict] = {}
    source = "site"
    scores_by_key: dict[tuple[str, str], list] = {}
    if community_keyword_scores_df is not None and len(community_keyword_scores_df):
        source = "pipeline"
        df = community_keyword_scores_df.sort_values(["resolution", "community_id", "rank"])
        for row in df.itertuples(index=False):
            key = (str(float(row.resolution)), str(int(row.community_id)))
            bucket = scores_by_key.setdefault(key, [])
            if len(bucket) < TOP_KEYWORD_BARS:
                bucket.append({"keyword": row.keyword, "score": round(float(row.corrected_tfidf_score), 4)})
    for res_key, communities in communities_legend_by_resolution.items():
        per_community = {}
        for cid, entry in communities.items():
            ranked = scores_by_key.get((res_key, cid))
            if not ranked:
                ranked = [{"keyword": k["keyword"], "score": k["tfidf"]}
                          for k in entry.get("top_keywords", [])[:TOP_KEYWORD_BARS]]
            if ranked:
                per_community[cid] = ranked
        by_resolution[res_key] = per_community
    return {"source": source, "score_label": "corrected TF-IDF" if source == "pipeline" else "TF-IDF",
            "by_resolution": by_resolution}


def figure_entries(figure_manifest: list, graphml_path: Path) -> list[dict]:
    """Validated figure-manifest entries: existing files only, each with a
    site-relative `file` name (kept unique by prefixing the parent dir when
    stems collide) and the graph/resolution tags the gallery filters on."""
    entries, seen = [], set()
    for item in figure_manifest or []:
        src = Path(item["path"])
        if not src.exists():
            logger.warning("figure missing, skipped: %s", src)
            continue
        name = src.name
        if name in seen:
            name = f"{src.parent.name}__{src.name}"
        seen.add(name)
        entries.append({
            "file": name,
            "source": str(src),
            "kind": item.get("kind", "figure"),
            "graph": item.get("graph"),
            "resolution": item.get("resolution"),
            "title": item.get("title") or src.stem,
        })
    logger.info("%d figures for the gallery", len(entries))
    return entries


def extra_views(
    extra_layouts: list,
    node_records: list[dict],
    edges: list,
    community_quality_lookup: dict,
    community_labels_from_graph: dict,
    resolutions: list[float],
    community_resolution: Optional[float],
    connectivity_modifier_membership_df: Optional[pd.DataFrame],
) -> list[dict]:
    """Every extra layout of params.yaml `website.extra_layouts`, as a view."""
    return [
        _extra_view(spec, node_records, edges, community_quality_lookup, community_labels_from_graph,
                    resolutions, community_resolution, connectivity_modifier_membership_df)
        for spec in extra_layouts
    ]


def connectivity_modifier_membership_df(connectivity_modifier_membership_path: Optional[Path]) -> Optional[pd.DataFrame]:
    """The Connectivity Modifier's per-paper membership (node_name + one column per
    resolution, -1 = removed), if the project has it."""
    return _optional_parquet(connectivity_modifier_membership_path)


def well_connected_masks(
    node_records: list[dict], connectivity_modifier_membership_df: Optional[pd.DataFrame], resolutions: list[float]
) -> dict:
    masks = _well_connected_masks(node_records, connectivity_modifier_membership_df, resolutions)
    if masks:
        logger.info("well-connected papers (Connectivity Modifier) at %d resolutions", len(masks))
    return masks


def connectivity_summary(
    node_records: list[dict], connectivity_modifier_membership_df: Optional[pd.DataFrame], resolutions: list[float]
) -> dict:
    """Before/after the Connectivity Modifier per resolution (see _connectivity_summary)."""
    return _connectivity_summary(node_records, connectivity_modifier_membership_df, resolutions)


def _data_dir(website_dir: Path) -> Path:
    d = Path(website_dir) / DATA_SUBDIR
    d.mkdir(parents=True, exist_ok=True)
    return d


def _write_json(path: Path, payload) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))


def _write_optional_json(path: Path, payload, present: bool) -> Optional[str]:
    """Write the file when its panel has data; otherwise remove any stale copy
    so the frontend sees a clean 404 and hides the panel."""
    if present:
        _write_json(path, payload)
        return str(path)
    if path.exists():
        path.unlink()
    return None


@datasaver()
def save_nodes_json(node_records: list[dict], website_dir: Path) -> dict:
    years = [r["year"] for r in node_records if r["year"] is not None]
    path = _data_dir(website_dir) / "nodes.json"
    _write_json(path, {"year_min": min(years) if years else None,
                       "year_max": max(years) if years else None,
                       "nodes": node_records})
    return {"path": str(path), "n_nodes": len(node_records)}


@datasaver()
def save_clusters_json(clusters_legend: dict, website_dir: Path) -> dict:
    path = _data_dir(website_dir) / "clusters.json"
    _write_json(path, clusters_legend)
    return {"path": str(path), "n_clusters": len(clusters_legend)}


@datasaver()
def save_communities_by_resolution_json(
    communities_legend_by_resolution: dict, community_resolution: Optional[float], website_dir: Path,
    node_records: list[dict], well_connected_masks: dict,
) -> dict:
    _add_well_connected_sizes(communities_legend_by_resolution, node_records, well_connected_masks)
    path = _data_dir(website_dir) / "communities_by_resolution.json"
    present = bool(communities_legend_by_resolution)
    _write_optional_json(path, {"default_resolution": str(community_resolution),
                                "by_resolution": communities_legend_by_resolution}, present)
    return {"path": str(path) if present else None,
            "n_resolutions": len(communities_legend_by_resolution),
            "n_communities_total": sum(len(v) for v in communities_legend_by_resolution.values())}


@datasaver()
def save_resolution_metrics_json(
    resolution_metrics_records: list[dict], community_resolution: Optional[float], website_dir: Path
) -> dict:
    path = _data_dir(website_dir) / "resolution_metrics.json"
    written = _write_optional_json(
        path, {"default_resolution": str(community_resolution), "resolutions": resolution_metrics_records},
        bool(resolution_metrics_records))
    return {"path": written, "n_resolutions": len(resolution_metrics_records)}


@datasaver()
def save_resolution_metrics_after_cm_json(
    resolution_metrics_after_cm_records: list[dict], community_resolution: Optional[float], website_dir: Path
) -> dict:
    path = _data_dir(website_dir) / "resolution_metrics_after_cm.json"
    written = _write_optional_json(
        path, {"default_resolution": str(community_resolution), "resolutions": resolution_metrics_after_cm_records},
        bool(resolution_metrics_after_cm_records))
    return {"path": written, "n_resolutions": len(resolution_metrics_after_cm_records)}


@datasaver()
def save_connectivity_metrics_json(
    connectivity_metrics_records: list[dict], community_resolution: Optional[float], website_dir: Path
) -> dict:
    path = _data_dir(website_dir) / "connectivity_metrics.json"
    written = _write_optional_json(
        path, {"default_resolution": str(community_resolution), "resolutions": connectivity_metrics_records},
        bool(connectivity_metrics_records))
    return {"path": written, "n_resolutions": len(connectivity_metrics_records)}


@datasaver()
def save_connectivity_summary_json(connectivity_summary: dict, website_dir: Path) -> dict:
    path = _data_dir(website_dir) / "connectivity_summary.json"
    written = _write_optional_json(path, connectivity_summary, bool(connectivity_summary))
    return {"path": written, "n_resolutions": len(connectivity_summary.get("by_resolution", {}))}


@datasaver()
def save_community_distributions_json(community_distribution_records: dict, website_dir: Path) -> dict:
    path = _data_dir(website_dir) / "community_distributions.json"
    present = bool(community_distribution_records.get("by_resolution"))
    written = _write_optional_json(path, community_distribution_records, present)
    n_total = sum(len(v["community_id"]) for v in community_distribution_records.get("by_resolution", {}).values())
    return {"path": written, "n_resolutions": len(community_distribution_records.get("by_resolution", {})),
            "n_communities_total": n_total}


@datasaver()
def save_community_keywords_json(community_keywords_records: dict, website_dir: Path) -> dict:
    path = _data_dir(website_dir) / "community_keywords.json"
    n_communities = sum(len(v) for v in community_keywords_records["by_resolution"].values())
    written = _write_optional_json(path, community_keywords_records, n_communities > 0)
    return {"path": written, "n_communities": n_communities, "source": community_keywords_records["source"]}


@datasaver()
def save_figures(figure_entries: list[dict], graphml_path: Path, website_dir: Path) -> dict:
    """Copy every figure into <website>/figures/ and write figures.json (the
    gallery index). The site graph's name lets the gallery tell figures made on
    this graph from figures made on another one."""
    figures_dir = Path(website_dir) / FIGURES_SUBDIR
    figures_dir.mkdir(parents=True, exist_ok=True)
    index = []
    for entry in figure_entries:
        shutil.copy2(entry["source"], figures_dir / entry["file"])
        index.append({k: v for k, v in entry.items() if k != "source"})
    payload = {"site_graph": Path(graphml_path).stem, "figures_dir": FIGURES_SUBDIR, "figures": index}
    written = _write_optional_json(_data_dir(website_dir) / "figures.json", payload, bool(index))
    return {"path": written, "n_figures": len(index)}


def website_inputs(
    graphml_path: Path,
    extra_layouts: list,
    topic_metrics_path: Optional[Path],
    per_community_metrics_path: Optional[Path],
    per_partition_metrics_path: Optional[Path],
    after_cm_partition_metrics_path: Optional[Path],
    connectivity_diagnostic_partition_path: Optional[Path],
    connectivity_modifier_partition_path: Optional[Path],
    connectivity_modifier_membership_path: Optional[Path],
    community_keyword_scores_path: Optional[Path],
    wordclouds_dir: Optional[Path],
) -> list[Path]:
    """Every file or folder the site is built from: the graph, the optional metric
    tables given, the word-cloud folder and the extra layouts' positions."""
    paths = [graphml_path, topic_metrics_path, per_community_metrics_path, per_partition_metrics_path,
             after_cm_partition_metrics_path, connectivity_diagnostic_partition_path,
             connectivity_modifier_partition_path, connectivity_modifier_membership_path,
             community_keyword_scores_path, wordclouds_dir]
    paths += [spec.get("positions") for spec in extra_layouts or []]
    unique: list[Path] = []
    for p in paths:
        if p and Path(p).exists() and Path(p) not in unique:
            unique.append(Path(p))
    return unique


def website_step(website_inputs: list[Path], website_dir: Path) -> dict:
    """This stage's step record: the website settings, every input with its md5, the site."""
    return step_record(CURRENT_FILE_NAME, stage_settings("website"), website_inputs, [website_dir])


def _normalized(path: str) -> str:
    text = str(path).replace("\\", "/")
    while text.startswith("./"):
        text = text[2:]
    return text.rstrip("/")


def _reads_output(input_path: str, output_path: str) -> bool:
    """True when an input is an earlier step's output, or a file inside its output folder."""
    a, b = _normalized(input_path), _normalized(output_path)
    return bool(a) and bool(b) and (a == b or a.startswith(b + "/"))


def _names(items: list[str]) -> str:
    """``a``, ``a and b``, ``a, b and c``."""
    items = list(dict.fromkeys(items))
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _difference_text(difference: dict, lock_path: str) -> str:
    installed = difference.get("installed")
    if difference.get("package") == "platform":
        return f"{difference.get('locked')} (ran on {installed})"
    have = f"{installed} installed" if installed else "not installed"
    package = "Python" if difference.get("package") == "python" else difference.get("package")
    return f"{package} {have}, {lock_path} says {difference.get('locked')}"


def _version_warnings(recorded: list[dict]) -> list[dict]:
    """Steps that ran on different versions of Python or of a key package. Packages
    that split the steps the same way are one warning: when they split them in two,
    it names the fewer steps (``community_keywords ran on different versions from
    the other steps: numpy 2.2.6 instead of 2.5.4, ...``); otherwise it lists each
    version with its steps."""
    splits: dict = {}
    for package in ("python", *KEY_PACKAGES):
        by_version: dict = {}
        for step in recorded:
            environment = step["environment"]
            version = (environment.get("python") if package == "python"
                       else (environment.get("packages") or {}).get(package))
            if version:
                stage = str(step.get("stage") or "a step")
                by_version.setdefault(str(version), [])
                if stage not in by_version[str(version)]:
                    by_version[str(version)].append(stage)
        if len(by_version) > 1:
            split = tuple(sorted(tuple(sorted(stages)) for stages in by_version.values()))
            splits.setdefault(split, []).append(("Python" if package == "python" else package, by_version))
    warnings = []
    for packages in splits.values():
        groups = list(packages[0][1].values())
        if len(groups) == 2:
            # The fewer steps (on a tie, the later ones) are the odd ones out.
            odd = groups[0] if len(groups[0]) < len(groups[1]) else groups[1]
            changes = []
            for label, by_version in packages:
                odd_version = next(v for v, stages in by_version.items() if sorted(stages) == sorted(odd))
                usual = next(v for v in by_version if v != odd_version)
                changes.append(f"{label} {odd_version} instead of {usual}")
            text = f"{_names(odd)} ran on different versions from the other steps: {', '.join(changes)}."
            warnings.append({"kind": "versions", "text": text})
            continue
        for label, by_version in packages:
            versions = "; ".join(f"{version} in {_names(stages)}" for version, stages in by_version.items())
            text = f"Steps ran on different {label} versions: {versions}."
            warnings.append({"kind": "versions", "text": text})
    return warnings


def environment_warnings(steps: list[dict]) -> list[dict]:
    """What the steps' environments say about the map, as ``{"kind", "text"}``:
    ``versions`` when steps ran on different versions of Python or of a key package;
    ``lock`` when a step ran on an environment that did not match the project's lock
    (with the override); ``no_lock`` (a quiet note) when steps ran without a lock.
    Steps recorded before environments were kept are skipped."""
    recorded = [s for s in steps if isinstance(s.get("environment"), dict)]
    warnings = _version_warnings(recorded)
    unlocked = []
    for step in recorded:
        lock = step["environment"].get("lock") or {}
        stage = str(step.get("stage") or "a step")
        if lock.get("kind") is None:
            unlocked.append(stage)
        elif lock.get("matches") is False:
            differences = lock.get("differences") or []
            listed = "; ".join(_difference_text(d, lock.get("path", "the lock")) for d in differences[:5])
            more = f" (and {len(differences) - 5} more)" if len(differences) > 5 else ""
            how = " (override)" if lock.get("override") else ""
            text = f"{stage} ran outside the project's {lock.get('path', 'lock file')}{how}: {listed}{more}."
            warnings.append({"kind": "lock", "text": text})
    if unlocked and len(unlocked) == len(recorded):
        text = "No lock file: the environment is recorded but was not pinned."
        warnings.append({"kind": "no_lock", "text": text})
    elif unlocked:
        warnings.append({"kind": "no_lock", "text": f"No lock file when {_names(unlocked)} ran: "
                                                    "their environment is recorded but was not pinned."})
    return warnings


def _provenance_payload(histories: list[list[dict]], website_step: dict, unrecorded: list[str]) -> dict:
    """The site's provenance.json: every input's steps merged (each step once, in
    order of date) and the site's own step last; each input of a step names the
    earlier step that wrote it (``from_step``, an index into ``steps``); the
    versions the steps ran on; the inputs that came without any record; and the
    environment that built the site, with every installed package (``environment``);
    and what the steps' environments warn about (``environment_warnings``)."""
    steps = []
    for step in merge_steps(*histories) + [website_step]:
        step = dict(step)
        inputs = []
        for entry in step.get("inputs") or []:
            entry = dict(entry) if isinstance(entry, dict) else {"path": str(entry)}
            for j in range(len(steps) - 1, -1, -1):
                if any(_reads_output(entry.get("path", ""), out) for out in steps[j].get("outputs") or []):
                    entry["from_step"] = j
                    break
            inputs.append(entry)
        step["inputs"] = inputs
        steps.append(step)
    versions = []
    for step in steps:
        version = step.get("scientographer")
        if version and version not in versions:
            versions.append(version)
    return {"scientographer": exact_version(), "built": utc_now(), "versions": versions,
            "steps": steps, "unrecorded_inputs": unrecorded, "environment": full_environment(),
            "environment_warnings": environment_warnings(steps)}


def provenance_records(graph_attributes: dict, graphml_path: Path, website_inputs: list[Path],
                       website_step: dict) -> dict:
    """How the map was made: the steps every input carries -- the graph's history
    (read from the graph already parsed), the metric tables' parquet metadata, the
    provenance.json of the word-cloud and layout folders -- merged, then the site's
    own step. Inputs made before Scientographer kept records have none and are
    listed as such; they never stop the build."""
    histories, unrecorded = [], []
    for path in website_inputs:
        if Path(path) == Path(graphml_path):
            steps = history_from_text(graph_attributes.get(PROVENANCE_ATTRIBUTE))
        else:
            steps = input_history(path)
        histories.append(steps)
        if not steps:
            unrecorded.append(Path(path).as_posix())
    return _provenance_payload(histories, website_step, unrecorded)


@datasaver()
def save_provenance_json(provenance_records: dict, website_dir: Path) -> dict:
    path = _data_dir(website_dir) / "provenance.json"
    _write_json(path, provenance_records)
    return {"path": str(path), "n_steps": len(provenance_records["steps"]),
            "scientographer": provenance_records["scientographer"]}


@datasaver()
def save_well_connected_json(well_connected_masks: dict, node_records: list[dict], website_dir: Path) -> dict:
    """Which papers the Connectivity Modifier keeps at each resolution (the map's
    "well-connected papers only" filter)."""
    path = _data_dir(website_dir) / "well_connected.json"
    written = _write_optional_json(path, _well_connected_payload(well_connected_masks, len(node_records)),
                                   bool(well_connected_masks))
    return {"path": written, "n_resolutions": len(well_connected_masks)}


@datasaver()
def save_abstracts_json(abstracts: dict, website_dir: Path) -> dict:
    path = _data_dir(website_dir) / "abstracts.json"
    _write_json(path, abstracts)
    return {"path": str(path), "n_abstracts": len(abstracts)}


@datasaver()
def save_edges_bins(node_records: list[dict], edges: list, website_dir: Path) -> dict:
    n = len(node_records)
    out_off, out_tgt = _build_csr(n, edges, "out")
    in_off, in_tgt = _build_csr(n, edges, "in")
    d = _data_dir(website_dir)
    _write_csr(d / "edges_out.bin", out_off, out_tgt)
    _write_csr(d / "edges_in.bin", in_off, in_tgt)
    return {"path": str(d), "n_edges": len(edges)}


@datasaver()
def save_extra_views(extra_views: list[dict], community_resolution: Optional[float], website_dir: Path) -> dict:
    """Each extra view's own bundle in `<key>_data/`: nodes, citations among them,
    its topics, the communities of every resolution, and time snapshots."""
    written = {}
    for view in extra_views:
        d = Path(website_dir) / f"{view['key']}_data"
        d.mkdir(parents=True, exist_ok=True)
        years = [r["year"] for r in view["records"] if r["year"] is not None]
        _write_json(d / "nodes.json", {"year_min": min(years) if years else None,
                                       "year_max": max(years) if years else None,
                                       "nodes": view["records"]})
        n = len(view["records"])
        _write_csr(d / "edges_out.bin", *_build_csr(n, view["edges"], "out"))
        _write_csr(d / "edges_in.bin", *_build_csr(n, view["edges"], "in"))
        _write_json(d / "clusters.json", view["clusters"])
        _write_optional_json(d / "communities_by_resolution.json",
                             {"default_resolution": str(community_resolution), "by_resolution": view["communities"]},
                             bool(view["communities"]))
        _write_optional_json(d / "snapshots.json", view["snapshots"], view["snapshots"] is not None)
        _write_optional_json(d / "well_connected.json", view["well_connected"], view["well_connected"] is not None)
        written[view["key"]] = {"dir": d.name, "dims": view["dims"], "nodes": n, "edges": len(view["edges"]),
                                "topics": len(view["clusters"]),
                                "snapshots": len(view["snapshots"]["cutoffs"]) if view["snapshots"] else 0}
    return written


@datasaver()
def save_views_manifest(
    save_extra_views: dict, extra_views: list[dict], base_view_label: str, website_dir: Path,
    clusters_legend: dict, network_topic_source: Optional[dict] = None, default_view: str = "network",
) -> dict:
    """views.json, the list of views the site offers and how each can be
    coloured. Without it the page assumes one citation view with topics, so it
    is left out (any stale copy removed) only when that is what the site has."""
    topic_label = network_topic_source["label"] if network_topic_source else "Topic"
    views = [{"key": "network", "label": base_view_label, "dir": DATA_SUBDIR,
              "subtitle": "Citation-network layout", "snapshots": False, "dims": 2,
              "groupings": _view_groupings(topic_label, bool(clusters_legend)), "color_by": "community"}]
    for view in extra_views:
        groupings = _view_groupings(view["topic_label"], bool(view["clusters"]))
        color_by = view.get("color_by", "community")
        if color_by not in {g["key"] for g in groupings}:
            logger.warning("view %s: color_by %r is not one of its groupings; colouring by community",
                           view["key"], color_by)
            color_by = "community"
        views.append({"key": view["key"], "label": view["label"], "dir": save_extra_views[view["key"]]["dir"],
                      "subtitle": view["subtitle"], "snapshots": view["snapshots"] is not None,
                      "dims": view["dims"], "groupings": groupings, "color_by": color_by})
    keys = [v["key"] for v in views]
    if default_view not in keys:
        logger.warning("website.default_view %r is not one of the views %s; opening on the main map",
                       default_view, keys)
        default_view = "network"
    path = Path(website_dir) / "views.json"
    _write_optional_json(path, {"default": default_view, "shared_dir": DATA_SUBDIR, "views": views},
                         len(views) > 1 or not clusters_legend)
    return {"views": [v["key"] for v in views], "extra": save_extra_views}


def assembled_website(
    save_nodes_json: dict,
    save_clusters_json: dict,
    save_communities_by_resolution_json: dict,
    save_resolution_metrics_json: dict,
    save_resolution_metrics_after_cm_json: dict,
    save_connectivity_metrics_json: dict,
    save_connectivity_summary_json: dict,
    save_community_distributions_json: dict,
    save_community_keywords_json: dict,
    save_figures: dict,
    save_abstracts_json: dict,
    save_edges_bins: dict,
    save_views_manifest: dict,
    save_well_connected_json: dict,
    save_provenance_json: dict,
    website_dir: Path,
    site_title: str,
) -> dict:
    """Copy the vendored frontend next to the freshly written data bundle,
    producing a directory ready to serve."""
    website_dir = Path(website_dir)
    website_dir.mkdir(parents=True, exist_ok=True)
    for asset in FRONTEND_FILES:
        if asset == "index.html":
            page = (ASSETS_DIR / asset).read_text(encoding="utf-8")
            (website_dir / asset).write_text(page.replace("{{SITE_TITLE}}", html.escape(site_title)), encoding="utf-8")
        else:
            shutil.copy2(ASSETS_DIR / asset, website_dir / asset)
    manifest = {
        "website_dir": str(website_dir),
        "data_dir": str(website_dir / DATA_SUBDIR),
        "nodes": save_nodes_json["n_nodes"],
        "clusters": save_clusters_json["n_clusters"],
        "resolutions": save_communities_by_resolution_json["n_resolutions"],
        "communities_total": save_communities_by_resolution_json["n_communities_total"],
        "resolution_metrics": save_resolution_metrics_json["n_resolutions"],
        "resolution_metrics_after_cm": save_resolution_metrics_after_cm_json["n_resolutions"],
        "connectivity_resolutions": save_connectivity_metrics_json["n_resolutions"],
        "connectivity_summary_resolutions": save_connectivity_summary_json["n_resolutions"],
        "communities_profiled": save_community_distributions_json["n_communities_total"],
        "communities_with_keywords": save_community_keywords_json["n_communities"],
        "keyword_source": save_community_keywords_json["source"],
        "figures": save_figures["n_figures"],
        "abstracts": save_abstracts_json["n_abstracts"],
        "edges": save_edges_bins["n_edges"],
        "views": save_views_manifest["views"],
        "well_connected_resolutions": save_well_connected_json["n_resolutions"],
        "extra_views": save_views_manifest["extra"],
        "provenance_steps": save_provenance_json["n_steps"],
        "scientographer": save_provenance_json["scientographer"],
    }
    logger.info("assembled website: %s", manifest)
    logger.info("serve with: python -m http.server 8123 --directory %s", website_dir)
    return manifest


if __name__ == "__main__":
    require_locked_environment(CURRENT_FILE_NAME)
    sys.exit(_main())
