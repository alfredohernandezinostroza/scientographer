# SPDX-FileCopyrightText: 2026 Alfredo Hernández Inostroza and the Scientographer contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
import struct

import pandas as pd

from scientographer.build_website import (
    MIN_NAMED_GROUP_SIZE,
    OUTLIER_COLOR,
    PALETTE,
    _build_csr,
    _cluster_color,
    _coerce_scalar,
    _parse_graphml,
    _partition_records_from_graph_attributes,
    _resolutions_from_attribute_names,
    _to_float,
    _to_int,
    _top_lists_by_group,
    _write_csr,
    clusters_legend,
    communities_legend_by_resolution,
    community_keywords_records,
    community_labels_from_graph,
    community_resolution,
    discover_wordcloud_figures,
    figure_entries,
    node_records,
    paper_pagerank,
    resolution_metrics_records,
)

RES = 0.005
COMMUNITY_ATTR = f"cpm_communities_at_res={RES}"


# ── coercion + colour helpers ─────────────────────────────────────────────────
def test_to_int_and_float():
    assert _to_int("5.0") == 5
    assert _to_int(None, default=-1) == -1
    assert _to_int("nope", default=0) == 0
    assert _to_float("2.5") == 2.5
    assert _to_float(None) == 0.0


def test_cluster_color_outlier_and_cycle():
    assert _cluster_color(-1) == OUTLIER_COLOR
    assert _cluster_color(0) == PALETTE[0]
    assert _cluster_color(len(PALETTE)) == PALETTE[0]  # wraps


def test_coerce_scalar_handles_bools_ints_floats_and_text():
    assert _coerce_scalar("True") is True
    assert _coerce_scalar("12") == 12
    assert _coerce_scalar("0.53") == 0.53
    assert _coerce_scalar("nan") is None
    assert _coerce_scalar("directed") == "directed"


# ── CSR build + binary roundtrip ──────────────────────────────────────────────
def test_build_csr_out_and_in():
    edges = [(0, 1), (0, 2), (1, 2)]
    off, tgt = _build_csr(3, edges, "out")
    assert off == [0, 2, 3, 3]
    assert tgt == [1, 2, 2]
    off_in, tgt_in = _build_csr(3, edges, "in")
    assert off_in == [0, 0, 1, 3]
    assert sorted(tgt_in) == [0, 0, 1]


def test_write_csr_binary_roundtrip(tmp_path):
    off, tgt = _build_csr(3, [(0, 1), (0, 2), (1, 2)], "out")
    p = tmp_path / "e.bin"
    _write_csr(p, off, tgt)
    buf = p.read_bytes()
    n = struct.unpack("<I", buf[:4])[0]
    assert n == 3
    read_off = list(struct.unpack(f"<{n + 1}I", buf[4:4 + 4 * (n + 1)]))
    read_tgt = list(struct.unpack(f"<{len(tgt)}I", buf[4 + 4 * (n + 1):]))
    assert read_off == off and read_tgt == tgt


# ── GraphML parsing: nodes, edges, graph-level attributes, resolutions ────────
GRAPHML = """<?xml version="1.0" encoding="UTF-8"?>
<graphml xmlns="http://graphml.graphdrawing.org/xmlns">
  <key id="g0" for="graph" attr.name="modularity_at_res=0.005" attr.type="double"/>
  <key id="g1" for="graph" attr.name="modularity_at_res=0.01" attr.type="double"/>
  <key id="g2" for="graph" attr.name="is_on_resolution_plateau_at_res=0.005" attr.type="string"/>
  <key id="g3" for="graph" attr.name="self_loop_count" attr.type="double"/>
  <key id="v0" for="node" attr.name="title" attr.type="string"/>
  <key id="v1" for="node" attr.name="cpm_communities_at_res=0.005" attr.type="double"/>
  <key id="v2" for="node" attr.name="cpm_communities_at_res=0.01" attr.type="double"/>
  <key id="v3" for="node" attr.name="top_keywords_at_res=0.005" attr.type="string"/>
  <graph id="G" edgedefault="directed">
    <data key="g0">0.53</data>
    <data key="g1">0.41</data>
    <data key="g2">True</data>
    <data key="g3">118</data>
    <node id="a"><data key="v0">A</data><data key="v1">0</data><data key="v2">3</data><data key="v3">Cerebellum; Reaching</data></node>
    <node id="b"><data key="v0">B</data><data key="v1">0</data><data key="v2">4</data><data key="v3">Cerebellum; Reaching</data></node>
    <node id="c"><data key="v0">C</data><data key="v1">1</data><data key="v2">4</data><data key="v3"></data></node>
    <edge source="a" target="b"/>
    <edge source="b" target="c"/>
  </graph>
</graphml>
"""


def test_parse_graphml_returns_graph_attributes_and_declared_node_attributes(tmp_path):
    p = tmp_path / "g.graphml"
    p.write_text(GRAPHML, encoding="utf-8")
    nodes, edges, graph_attrs, node_attr_names = _parse_graphml(p)
    assert [nid for nid, _ in nodes] == ["a", "b", "c"]
    assert edges == [(0, 1), (1, 2)]
    assert graph_attrs["modularity_at_res=0.005"] == "0.53"
    assert graph_attrs["self_loop_count"] == "118"
    assert "cpm_communities_at_res=0.01" in node_attr_names
    assert _resolutions_from_attribute_names(node_attr_names) == [0.005, 0.01]


def test_partition_records_from_graph_attributes_groups_by_resolution():
    records = _partition_records_from_graph_attributes({
        "modularity_at_res=0.005": "0.53", "modularity_at_res=0.01": "0.41",
        "is_on_resolution_plateau_at_res=0.005": "True", "self_loop_count": "118"})
    assert [r["resolution"] for r in records] == [0.005, 0.01]
    assert records[0]["modularity"] == 0.53 and records[0]["is_on_resolution_plateau"] is True
    assert "self_loop_count" not in records[0]


def test_resolution_metrics_prefer_parquet_then_graph_attributes():
    df = pd.DataFrame({"resolution": [0.01, 0.005], "modularity": [0.41, 0.53]})
    from_parquet = resolution_metrics_records(df, {"modularity_at_res=0.005": "0.99"})
    assert [r["resolution"] for r in from_parquet] == [0.005, 0.01]
    from_graph = resolution_metrics_records(None, {"modularity_at_res=0.005": "0.99"})
    assert from_graph == [{"resolution": 0.005, "modularity": 0.99}]
    assert resolution_metrics_records(None, {}) == []


def test_community_resolution_falls_back_to_lowest_available():
    assert community_resolution([0.001, 0.005], 0.005) == 0.005
    assert community_resolution([0.001, 0.002], 0.005) == 0.001
    assert community_resolution([], 0.005) is None


# ── TF-IDF group top-lists ────────────────────────────────────────────────────
def test_top_lists_distinctive_keywords_and_authors():
    records = [
        {"cluster": 0, "keywords": "shared|alpha", "authors": "A", "title": "t1", "indegree": 9, "year": 2000},
        {"cluster": 0, "keywords": "shared|alpha", "authors": "A", "title": "t2", "indegree": 3, "year": 2001},
        {"cluster": 1, "keywords": "shared|beta", "authors": "B", "title": "t3", "indegree": 5, "year": 2002},
        {"cluster": 2, "keywords": "shared|gamma", "authors": "C", "title": "t4", "indegree": 1, "year": 2003},
    ]
    out = _top_lists_by_group(records, "cluster")
    kw0 = [k["keyword"] for k in out[0]["top_keywords"]]
    assert kw0[0] == "alpha"
    assert "shared" not in kw0
    assert out[0]["top_papers"][0]["title"] == "t1"
    assert out[0]["top_authors"][0] == {"name": "A", "papers": 2}


# ── node_records / legends ────────────────────────────────────────────────────
def _mk_node(nid, topic, community, **over):
    a = {"topic": str(topic), COMMUNITY_ATTR: str(community), "cpm_communities_at_res=0.01": str(community + 10),
         "x": "1.0", "y": "2.0", "title": f"T{nid}", "keywords": "kw",
         "authors": "Au", "year": "2000", "journal": "J", "name": f"doi{nid}",
         "size": "1", "Eingangsgrad": "0", "Grad": "0"}
    a.update(over)
    return (nid, a)


def test_node_records_small_community_greyed_and_all_resolutions_carried():
    big = [_mk_node(f"b{i}", topic=3, community=5) for i in range(MIN_NAMED_GROUP_SIZE)]
    small = [_mk_node("s0", topic=3, community=9)]
    recs = node_records(big + small, resolutions=[RES, 0.01], community_resolution=RES)
    by_id = {r["id"]: r for r in recs}
    assert by_id["b0"]["community_color"] == _cluster_color(5)
    assert by_id["s0"]["community_color"] == OUTLIER_COLOR
    assert by_id["b0"]["color"] == _cluster_color(3)
    assert by_id["b0"]["cluster"] == 3 and by_id["b0"]["community"] == 5
    assert by_id["b0"]["communities"] == {"0.005": 5, "0.01": 15}
    assert by_id["b0"]["x"] == 1.0 and by_id["b0"]["y"] == 2.0


def test_node_records_without_any_community_resolution():
    recs = node_records([_mk_node("a", topic=1, community=2)], resolutions=[], community_resolution=None)
    assert recs[0]["community"] == -1 and recs[0]["communities"] == {}


def test_legends_filtering_labels_and_metrics_merge():
    big = [_mk_node(f"b{i}", topic=3, community=5, **{"top_keywords_at_res=0.005": "Cerebellum; Reaching"})
           for i in range(MIN_NAMED_GROUP_SIZE)]
    small = [_mk_node("s0", topic=3, community=9)]
    outlier = [_mk_node("o0", topic=-1, community=9)]
    raw = big + small + outlier
    recs = node_records(raw, resolutions=[RES, 0.01], community_resolution=RES)

    clusters = clusters_legend(recs, topic_metrics={"3": {"n_papers": 31}})
    assert "3" in clusters and "-1" not in clusters
    assert clusters["3"]["community_metrics"] == {"n_papers": 31}
    assert clusters["3"]["size"] == MIN_NAMED_GROUP_SIZE + 1

    labels = community_labels_from_graph(raw, [RES, 0.01])
    assert labels == {"0.005": {"5": "Cerebellum; Reaching"}}

    quality = {"0.005": {"5": {"community_size": 40, "conductance": 0.2}}}
    comms = communities_legend_by_resolution(recs, quality, labels, [RES, 0.01])
    assert set(comms) == {"0.005", "0.01"}
    assert "5" in comms["0.005"] and "9" not in comms["0.005"]
    assert comms["0.005"]["5"]["name"] == "Cerebellum; Reaching"
    assert comms["0.005"]["5"]["name_source"] == "pipeline"
    assert comms["0.005"]["5"]["quality"]["conductance"] == 0.2
    assert comms["0.005"]["5"]["true_size"] == 40
    # At 0.01 there is no graph label -> the site's own TF-IDF label, still named.
    assert comms["0.01"]["15"]["name_source"] == "site"


# ── community keyword bars ────────────────────────────────────────────────────
def test_community_keywords_records_prefer_pipeline_scores_else_site_tfidf():
    legend = {"0.005": {"5": {"top_keywords": [{"keyword": "kw", "tfidf": 0.3}]},
                        "6": {"top_keywords": [{"keyword": "other", "tfidf": 0.1}]}}}
    scores = pd.DataFrame({"resolution": [0.005, 0.005], "community_id": [5, 5], "rank": [2, 1],
                           "keyword": ["reaching", "cerebellum"], "corrected_tfidf_score": [0.4, 0.9]})
    out = community_keywords_records(legend, scores)
    assert out["source"] == "pipeline"
    assert [k["keyword"] for k in out["by_resolution"]["0.005"]["5"]] == ["cerebellum", "reaching"]
    assert out["by_resolution"]["0.005"]["6"] == [{"keyword": "other", "score": 0.1}]  # fallback per community
    fallback = community_keywords_records(legend, None)
    assert fallback["source"] == "site"
    assert fallback["by_resolution"]["0.005"]["5"] == [{"keyword": "kw", "score": 0.3}]


# ── figures ───────────────────────────────────────────────────────────────────
def test_discover_wordcloud_figures_parses_graph_and_resolution(tmp_path):
    d = tmp_path / "until_2026_wordcloud_noverlap" / "wordclouds"
    d.mkdir(parents=True)
    (d / "tdidf_until_2026_wordcloud_at_0.001_15_clusters.svg").write_text("<svg/>")
    (d / "frequency_until_2026_wordcloud_at_0.0004_15_clusters.svg").write_text("<svg/>")
    entries = discover_wordcloud_figures(tmp_path)
    by_kind = {e["kind"]: e for e in entries}
    assert by_kind["tfidf-wordcloud"]["resolution"] == 0.001
    assert by_kind["frequency-wordcloud"]["resolution"] == 0.0004
    assert by_kind["tfidf-wordcloud"]["graph"] == "until_2026"


def test_figure_entries_skip_missing_and_deduplicate_names(tmp_path):
    a = tmp_path / "a" / "cloud.svg"
    b = tmp_path / "b" / "cloud.svg"
    a.parent.mkdir(); b.parent.mkdir()
    a.write_text("<svg/>"); b.write_text("<svg/>")
    manifest = [{"path": str(a), "kind": "wordcloud", "resolution": 0.001},
                {"path": str(b), "kind": "wordcloud", "resolution": 0.002},
                {"path": str(tmp_path / "missing.svg")}]
    entries = figure_entries(manifest, tmp_path / "graph.graphml")
    assert [e["file"] for e in entries] == ["cloud.svg", "b__cloud.svg"]
    assert entries[0]["title"] == "cloud"


# ── extra layouts (views) ─────────────────────────────────────────────────────
def test_extra_view_places_shared_papers_recomputes_communities_and_converts_snapshots(tmp_path):
    import json

    from scientographer.build_website import _extra_view, save_extra_views, save_views_manifest

    big = [_mk_node(f"b{i}", topic=3, community=5, **{"top_keywords_at_res=0.005": "Cerebellum"})
           for i in range(MIN_NAMED_GROUP_SIZE)]
    other = [_mk_node(f"o{i}", topic=3, community=7) for i in range(MIN_NAMED_GROUP_SIZE)]
    recs = node_records(big + other, resolutions=[RES, 0.01], community_resolution=RES)
    last_o = 2 * MIN_NAMED_GROUP_SIZE - 1  # an `o` paper missing from the layout below
    edges = [(0, 1), (1, MIN_NAMED_GROUP_SIZE), (MIN_NAMED_GROUP_SIZE, MIN_NAMED_GROUP_SIZE + 1),
             (MIN_NAMED_GROUP_SIZE, last_o)]
    labels = community_labels_from_graph(big + other, [RES, 0.01])

    # The layout has every `b` paper and only half of the `o` papers (plus one
    # paper outside the graph), with topics and their names.
    half = MIN_NAMED_GROUP_SIZE // 2
    rows = [{"doi": f"DOI{'b'}{i}", "x": i, "y": -i, "topic": 0, "topic_name": "Motor control"}
            for i in range(MIN_NAMED_GROUP_SIZE)]
    rows += [{"doi": f"doio{i}", "x": 100 + i, "y": 0, "topic": 1, "topic_name": "Rehab"} for i in range(half)]
    rows += [{"doi": "not-in-graph", "x": 0, "y": 0, "topic": 1, "topic_name": "Rehab"}]
    positions = tmp_path / "layout.csv"
    pd.DataFrame(rows).to_csv(positions, index=False)
    snapshots = tmp_path / "snapshots.json"
    snapshots.write_text(json.dumps({"cutoffs": [1990], "snapshots": {"1990": {"doib0": [1, 2], "gone": [0, 0]}}}))

    spec = {"key": "gemini", "label": "Gemini", "positions": str(positions), "topic_label": "Cluster",
            "snapshots": str(snapshots)}
    view = _extra_view(spec, recs, edges, {}, labels, [RES, 0.01], RES)

    assert len(view["records"]) == MIN_NAMED_GROUP_SIZE + half  # DOIs matched case-insensitively
    by_id = {r["id"]: r for r in view["records"]}
    assert by_id["b3"]["x"] == 3.0 and by_id["b3"]["y"] == -3.0
    assert by_id["b3"]["cluster"] == 0 and by_id["o0"]["cluster"] == 1
    assert by_id["b3"]["communities"] == recs[3]["communities"]  # communities come from the graph
    assert {c["name"] for c in view["clusters"].values()} == {"Motor control", "Rehab"}
    # Community 5 stays named; community 7 has only `half` papers here, below the
    # naming threshold, so it is unnamed and greyed in this view.
    assert set(view["communities"][str(RES)]) == {"5"}
    assert view["communities"][str(RES)]["5"]["name"] == "Cerebellum"
    assert by_id["o0"]["community_color"] == OUTLIER_COLOR
    # Citations among the view's papers only, re-indexed (o0 -> o1 stays: both are
    # in the layout).
    assert view["edges"] == [(0, 1), (1, MIN_NAMED_GROUP_SIZE), (MIN_NAMED_GROUP_SIZE, MIN_NAMED_GROUP_SIZE + 1)]
    assert view["snapshots"] == {"cutoffs": [1990], "snapshots": {"1990": {"coords": {"b0": [1.0, 2.0]}}}}

    written = save_extra_views([view], RES, tmp_path / "site")
    assert written["gemini"]["dir"] == "gemini_data" and written["gemini"]["snapshots"] == 1
    for name in ["nodes.json", "edges_out.bin", "edges_in.bin", "clusters.json",
                 "communities_by_resolution.json", "snapshots.json"]:
        assert (tmp_path / "site" / "gemini_data" / name).exists(), name
    manifest = save_views_manifest(written, [view], "Citation network", tmp_path / "site",
                                   clusters_legend(recs, {}))
    views = json.loads((tmp_path / "site" / "views.json").read_text())
    assert manifest["views"] == ["network", "gemini"]
    assert views["shared_dir"] == "network_data" and views["views"][1]["snapshots"] is True
    assert views["views"][1]["groupings"][1]["label"] == "Cluster"
    # Each view opens on its own colouring: the main map on its communities, an
    # embedding map (it brings topics) on its topics.
    assert [v["color_by"] for v in views["views"]] == ["community", "cluster"]
    # A layout without topics (a citation layout) opens on communities; a spec chooses.
    no_topics = tmp_path / "plain.csv"
    pd.DataFrame([{"doi": r["doi"], "x": r["x"], "y": r["y"]} for r in rows[:-1]]).to_csv(no_topics, index=False)
    plain = _extra_view({"key": "linlog", "positions": str(no_topics)}, recs, edges, {}, labels, [RES], RES)
    assert plain["color_by"] == "community"
    assert _extra_view({**spec, "color_by": "community"}, recs, edges, {}, labels, [RES], RES)["color_by"] == "community"


def test_no_extra_layouts_means_no_views_manifest(tmp_path):
    from scientographer.build_website import save_views_manifest

    (tmp_path / "views.json").write_text("stale")
    assert save_views_manifest({}, [], "Citation network", tmp_path, {"0": {}})["views"] == ["network"]
    assert not (tmp_path / "views.json").exists()


def test_view_without_topics_offers_no_topic_colouring(tmp_path):
    import json

    from scientographer.build_website import save_views_manifest

    # A lone citation view without topics still writes views.json: the page's
    # built-in default would offer a Topic colouring that paints every paper grey.
    save_views_manifest({}, [], "Citation network", tmp_path, {})
    views = json.loads((tmp_path / "views.json").read_text())["views"]
    assert [g["key"] for g in views[0]["groupings"]] == ["community"]


def test_citation_layout_borrows_embedding_topics_when_the_graph_has_none(tmp_path):
    from scientographer.build_website import network_topic_source

    raw = [_mk_node(f"n{i}", topic=-1, community=5) for i in range(4)]
    positions = tmp_path / "gemini.csv"
    pd.DataFrame({"doi": ["DOIn0", "doin1", "doin2", "elsewhere"], "x": 0, "y": 0, "topic": [0, 0, -1, 1],
                  "topic_name": ["speech, tongue", "speech, tongue", "", "gait"]}).to_csv(positions, index=False)
    layouts = [{"key": "gemini", "label": "Gemini embedding", "positions": str(positions)}]

    source = network_topic_source(raw, layouts, "auto")
    assert source["label"] == "Gemini topic"
    recs = node_records(raw, resolutions=[RES], community_resolution=RES, network_topic_source=source)
    assert [r["cluster"] for r in recs] == [0, 0, -1, -1]  # DOIs matched case-insensitively; n3 is absent
    assert {c["name"] for c in clusters_legend(recs, {}, source).values()} == {"speech, tongue"}

    assert network_topic_source(raw, layouts, "none") is None
    # A graph with its own topics keeps them.
    assert network_topic_source([_mk_node("t", topic=2, community=5)], layouts, "auto") is None


def test_extra_layout_with_z_is_a_3d_view(tmp_path):
    import json

    import pytest

    from scientographer.build_website import _extra_view, save_extra_views, save_views_manifest

    raw = [_mk_node(f"b{i}", topic=-1, community=5) for i in range(MIN_NAMED_GROUP_SIZE)]
    recs = node_records(raw, resolutions=[RES], community_resolution=RES)
    positions = tmp_path / "linlog_3d.csv"
    pd.DataFrame({"doi": [f"doib{i}" for i in range(MIN_NAMED_GROUP_SIZE)], "x": 1.0, "y": 2.0,
                  "z": [float(i) for i in range(MIN_NAMED_GROUP_SIZE)]}).to_csv(positions, index=False)
    view = _extra_view({"key": "linlog_3d", "positions": str(positions)}, recs, [], {}, {}, [RES], RES)

    assert view["dims"] == 3
    assert [r["z"] for r in view["records"]][:3] == [0.0, 1.0, 2.0]
    centroid = view["communities"][str(RES)]["5"]["centroid"]
    assert centroid == [1.0, 2.0, round(sum(range(MIN_NAMED_GROUP_SIZE)) / MIN_NAMED_GROUP_SIZE, 3)]

    written = save_extra_views([view], RES, tmp_path / "site")
    save_views_manifest(written, [view], "Citation network", tmp_path / "site", {})
    views = json.loads((tmp_path / "site" / "views.json").read_text())["views"]
    assert [(v["key"], v["dims"]) for v in views] == [("network", 2), ("linlog_3d", 3)]
    # website.default_view picks the view the site opens on; an unknown key falls back.
    save_views_manifest(written, [view], "Citation network", tmp_path / "site", {}, default_view="linlog_3d")
    assert json.loads((tmp_path / "site" / "views.json").read_text())["default"] == "linlog_3d"
    save_views_manifest(written, [view], "Citation network", tmp_path / "site", {}, default_view="nope")
    assert json.loads((tmp_path / "site" / "views.json").read_text())["default"] == "network"

    # Time snapshots are 2-D only.
    snapshots = tmp_path / "s.json"
    snapshots.write_text(json.dumps({"cutoffs": [], "snapshots": {}}))
    with pytest.raises(ValueError, match="3-D"):
        _extra_view({"key": "linlog_3d", "positions": str(positions), "snapshots": str(snapshots)},
                    recs, [], {}, {}, [RES], RES)


def test_extra_layout_key_and_columns_are_checked(tmp_path):
    import pytest

    from scientographer.build_website import _extra_view

    table = tmp_path / "t.csv"
    pd.DataFrame({"doi": ["a"], "x": [1]}).to_csv(table, index=False)
    with pytest.raises(ValueError, match="lacks column"):
        _extra_view({"key": "ok", "positions": str(table)}, [], [], {}, {}, [], None)
    with pytest.raises(ValueError, match="key"):
        _extra_view({"key": "network", "positions": str(table)}, [], [], {}, {}, [], None)


# ── well-connected papers (Connectivity Modifier) ─────────────────────────────
def test_well_connected_masks_sizes_and_bitset():
    import base64

    import numpy as np

    from scientographer.build_website import (
        _add_well_connected_sizes,
        _well_connected_masks,
        _well_connected_payload,
    )

    recs = node_records([_mk_node(f"n{i}", topic=0, community=5) for i in range(10)],
                        resolutions=[RES, 0.01], community_resolution=RES)
    cm = pd.DataFrame({
        "node_name": [f"DOIn{i}" for i in range(10)],  # matched case-insensitively
        f"connectivity_modified_community_at_res={RES}": [0, 0, 0, -1, -1, 0, 0, 0, 0, -1],
    })  # no column at 0.01: the Modifier skipped that resolution
    masks = _well_connected_masks(recs, cm, [RES, 0.01])
    assert list(masks) == [str(RES)]
    assert masks[str(RES)].tolist() == [True, True, True, False, False, True, True, True, True, False]
    assert _well_connected_masks(recs, None, [RES]) == {}

    legend = {str(RES): {"5": {"size": 10}}, "0.01": {"15": {"size": 10}}}
    _add_well_connected_sizes(legend, recs, masks)
    assert legend[str(RES)]["5"]["well_connected_size"] == 7
    assert "well_connected_size" not in legend["0.01"]["15"]

    payload = _well_connected_payload(masks, len(recs))
    bits = np.unpackbits(np.frombuffer(base64.b64decode(payload["resolutions"][str(RES)]), dtype=np.uint8),
                         bitorder="little")[: payload["n"]]
    assert bits.astype(bool).tolist() == masks[str(RES)].tolist()


def test_connectivity_summary_counts_populations_paper_fates_and_outcomes():
    from scientographer.build_website import _connectivity_summary

    # (original community, Connectivity Modifier community or -1) per paper; floor 3.
    layout = ([(1, 10)] * 7                         # unchanged
              + [(2, 20)] * 4 + [(2, -1)] * 2       # trimmed: 2 papers shed
              + [(3, 30)] * 3 + [(3, 31)] * 3       # split into two pieces
              + [(4, -1)] * 4                       # at the floor, but every piece fell below it
              + [(5, -1)] * 2                       # below the floor
              + [(6, -1)])                          # a singleton
    nodes = [_mk_node(f"n{i}", topic=0, community=c) for i, (c, _) in enumerate(layout)]
    recs = node_records(nodes, resolutions=[RES, 0.01], community_resolution=RES)
    cm = pd.DataFrame({"node_name": [f"DOIn{i}" for i in range(len(layout))],
                       f"connectivity_modified_community_at_res={RES}": [a for _, a in layout]})
    summary = _connectivity_summary(recs, cm, [RES, 0.01], min_size=3, named_size=5, large_size=6)

    assert summary["minimum_size"] == 3 and summary["legend_population"] == "at_least_5"
    assert list(summary["by_resolution"]) == [str(RES)]  # no Modifier column at 0.01
    s = summary["by_resolution"][str(RES)]
    assert (s["papers_total"], s["papers_kept"]) == (26, 17)
    assert s["before"]["all"] == {"communities": 6, "papers": 26}
    assert s["before"]["singleton"] == {"communities": 1, "papers": 1}
    assert s["before"]["at_least_3"] == {"communities": 4, "papers": 23}
    assert s["before"]["over_6"] == {"communities": 1, "papers": 7}
    assert s["after"]["all"] == {"communities": 4, "papers": 17}
    assert s["after"]["at_least_5"] == {"communities": 1, "papers": 7}
    assert s["removed_papers"] == {"in_singletons": 1, "in_communities_below_floor": 2,
                                   "in_communities_dissolved_by_cuts": 4, "trimmed_from_surviving_communities": 2}
    assert sum(s["removed_papers"].values()) == s["papers_total"] - s["papers_kept"]
    outcomes = {o["band"]: o for o in s["outcome_by_origin_size"]}
    assert [b["key"] for b in summary["origin_bands"]] == ["singleton", "2_to_2", "3_to_4", "5_to_6", "over_6"]
    assert outcomes["5_to_6"] == {"band": "5_to_6", "unchanged": 0, "trimmed": 1, "split": 1, "dissolved": 0}
    assert outcomes["over_6"]["unchanged"] == 1 and outcomes["3_to_4"]["dissolved"] == 1
    assert _connectivity_summary(recs, None, [RES]) == {}


def test_pagerank_reaches_every_node_record():
    # A star: n1, n2 and n3 all cite n0, which cites nothing.
    raw = [_mk_node(f"n{i}", topic=1, community=2) for i in range(4)]
    scores = paper_pagerank(raw, [(1, 0), (2, 0), (3, 0)])
    assert len(scores) == 4 and abs(sum(scores) - 1) < 1e-3
    # The cited paper ranks first; the three citing papers tie.
    assert scores[0] > scores[1] == scores[2] == scores[3]
    # Kept to four significant digits.
    assert all(float(f"{s:.4g}") == s for s in scores)
    recs = node_records(raw, resolutions=[RES], community_resolution=RES, paper_pagerank=scores)
    assert [r["pagerank"] for r in recs] == scores
    # Without scores (a caller outside the pipeline) the field is left out.
    assert "pagerank" not in node_records(raw, resolutions=[RES], community_resolution=RES)[0]
    assert paper_pagerank([], []) == []


def test_mesh_terms_reach_the_site_only_when_papers_have_them():
    # A PubMed corpus carries MeSH terms; the site's MeSH filter shows only then.
    recs = node_records([_mk_node("p", topic=1, community=2, mesh="Cerebellum|Motor Skills"),
                         _mk_node("q", topic=1, community=2)], resolutions=[], community_resolution=None)
    assert recs[0]["mesh"] == "Cerebellum|Motor Skills"
    assert "mesh" not in recs[1]


def test_citation_counts_and_sizes_come_from_the_edges_when_gephi_columns_are_missing():
    from scientographer.build_website import _fill_citation_counts_and_sizes

    raw = [("n0", {}), ("n1", {}), ("n2", {}), ("g", {"Eingangsgrad": "7", "Grad": "9", "size": "4.5"})]
    edges = [(1, 0), (2, 0), (2, 1)]  # n0 cited twice, n1 once, n2 never
    _fill_citation_counts_and_sizes(raw, edges)
    attrs = [a for _, a in raw]
    assert [a["Eingangsgrad"] for a in attrs[:3]] == ["2", "1", "0"]
    assert [a["Grad"] for a in attrs[:3]] == ["2", "2", "2"]
    # Size grows linearly with citations received, 2 to 20, as Gephi's default ranking.
    # (scaled by the most-cited paper counted from the edges: n0, with 2)
    assert [float(a["size"]) for a in attrs[:3]] == [20.0, 11.0, 2.0]
    # A graph laid out in Gephi keeps its own columns.
    assert attrs[3] == {"Eingangsgrad": "7", "Grad": "9", "size": "4.5"}


def test_every_site_asset_is_shipped():
    # A file added to website_assets/ but not to FRONTEND_FILES would be missing
    # from every built site, and the page would fail to load it.
    from scientographer.build_website import ASSETS_DIR, FRONTEND_FILES

    assets = {p.name for p in ASSETS_DIR.iterdir() if p.suffix in {".html", ".js", ".css", ".svg"}}
    assert assets == set(FRONTEND_FILES)


def test_every_site_ships_the_logo_and_the_badge():
    from pathlib import Path

    from scientographer.build_website import ASSETS_DIR, FRONTEND_FILES

    for name in ("scientographer-logo-dark.svg", "scientographer-icon.svg"):
        assert name in FRONTEND_FILES
        # The package's copies are the files in docs/logo, unchanged (CC BY-ND).
        source = Path(__file__).resolve().parents[2] / "docs" / "logo" / name
        if source.exists():  # docs/ is in the repository, not in the installed package
            assert (ASSETS_DIR / name).read_bytes() == source.read_bytes()
    page = (ASSETS_DIR / "index.html").read_text(encoding="utf-8")
    assert "Made with" in page and 'id="scientographer-badge"' in page
    assert 'href="https://github.com/alfredohernandezinostroza/scientographer"' in page
