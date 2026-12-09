// SPDX-FileCopyrightText: 2026 Alfredo Hernández Inostroza and the Scientographer contributors
// SPDX-License-Identifier: MIT
// Interactive citation-map viewer.
// Same architecture as the citation-graph viewer, but node x/y come from a 2D
// UMAP of text embeddings. There are two selectable DATASETS (see DATASETS
// below), each built from a different embedding model:
//   - specter (data/)        SPECTER2 embeddings: two groupings, BERTopic
//                            topics + Leiden communities.
//   - gemini  (gemini_data/) Gemini embeddings: a semantic-cluster grouping
//                            plus the (embedding-independent) Leiden citation
//                            communities, shared with the specter dataset.
// A dataset declares one or more GROUPINGS; each grouping has its own legend +
// mute set, and all mutes stack. The "Color by" options and legend blocks are
// generated from the active dataset's groupings. A global toggle overlays the
// citation edges on the semantic layout.

import Graph from "https://cdn.jsdelivr.net/npm/graphology@0.25.4/+esm";
import { Sigma } from "https://cdn.jsdelivr.net/npm/sigma@2.4.0/+esm";
// Sigma's one-pixel edge lines; the CommonJS module's class is on its `default`.
import edgeFastModule from "https://cdn.jsdelivr.net/npm/sigma@2.4.0/rendering/webgl/programs/edge.fast/+esm";
const EdgeFastProgram = edgeFastModule.default;
import { MATCH_MODES, makeFilter, makeQuery } from "./textmatch.js?v=4";
import { createDensityLayer } from "./density.js?v=1";
import {
  BRIDGE_MIN_LINKS,
  BRIDGE_COUNT,
  DEFAULT_RANKING,
  RANKINGS,
  bridgePapers,
  participationCoefficients,
  rankingScores,
  topPapersByGroup,
} from "./rankings.js?v=2";
import { openColourPicker } from "./colorpicker.js?v=1";

// ── Dataset definitions ─────────────────────────────────────────────────────
// Each grouping: key (also the "Color by" value), label (detail panel + color
// menu), legendLabel (legend heading), file (json under the dataset dir),
// nodeField (per-node id into that json), colorField (per-node color), and
// noneLabel (the "ungrouped" bucket). `semantic: true` marks the text-embedding
// (topic / semantic-cluster) grouping — the one the "Intra-topic citation
// islands" view operates on. Exactly one grouping per dataset carries it.
// Single dataset built by scientographer/build_website.py from one
// GraphML: positions come from the graphml's layout (x/y), the semantic "topic"
// grouping from the graphml `topic` attribute, and the citation "community"
// grouping from the graphml `cpm_communities_at_res=*` attribute. The bundle
// (nodes.json / clusters.json / communities_by_resolution.json /
// resolution_metrics.json / abstracts.json / edges_*.bin) lives in the
// `network_data/` sibling directory.
// Note: the "community" grouping has no static `file` -- unlike every other
// grouping, it's resolution-indexed (communities_by_resolution.json, one
// legend per swept Leiden/CPM resolution), so its `state.groupData.community`
// is populated by setupResolutionMetrics()/applyCommunityResolution() instead
// of the generic per-grouping fetch loop in loadDataset().
let DATASETS = {
  network: {
    label: "Citation network",
    dir: "network_data",
    subtitle: "Citation-network layout",
    groupings: [
      { key: "community", label: "Community", legendLabel: "Communities", nodeField: "community", colorField: "community_color", noneLabel: "No community", citation: true },
      { key: "cluster", label: "Topic", legendLabel: "Topics", file: "clusters.json", nodeField: "cluster", colorField: "color", noneLabel: "No topic", semantic: true },
    ],
  },
};
let DEFAULT_DATASET = "network";

// build_website.py writes views.json when the site has more than one layout
// (params.yaml `website.extra_layouts`: e.g. text-embedding maps next to the
// citation layout). Each view is a dataset as above; `shared_dir` holds the
// files every view shares (metrics, keywords, figures, abstracts).
async function loadViewsManifest() {
  let manifest = null;
  try {
    const response = await fetch("views.json");
    manifest = response.ok ? await response.json() : null;
  } catch {
    manifest = null;
  }
  if (!manifest || !Array.isArray(manifest.views) || !manifest.views.length) return;
  const views = {};
  for (const v of manifest.views) {
    views[v.key] = {
      label: v.label,
      dir: v.dir,
      subtitle: v.subtitle || "",
      snapshots: !!v.snapshots,
      dims: v.dims === 3 ? 3 : 2,
      sharedDir: manifest.shared_dir || v.dir,
      groupings: v.groupings,
      colorBy: v.color_by || null, // the view's own colouring, when views.json names it
    };
  }
  DATASETS = views;
  DEFAULT_DATASET = views[manifest.default] ? manifest.default : manifest.views[0].key;
  state.dataset = DEFAULT_DATASET;
}

// Files shared by every view live in the default view's directory.
function sharedDir(cfg) {
  return cfg.sharedDir || cfg.dir;
}

// ── State ─────────────────────────────────────────────────────────────────
const state = {
  dataset: DEFAULT_DATASET,
  nodesData: null, // { year_min, year_max, nodes: [...] }
  groupData: {}, // grouping key -> { "0": {...}, ... }
  outCSR: null,
  inCSR: null,
  abstracts: null,
  abstractsPromise: null,

  graph: null,
  renderer: null, // the active one: sigma (2D views) or the three.js renderer (3D views)
  sigma: null,
  renderer3d: null, // created the first time a 3D view opens (renderer3d.js)

  selectedNode: null,
  neighborSet: new Set(),
  hoveredNode: null,

  yearMin: 0,
  yearMax: 9999,

  muted: {}, // grouping key -> Set of muted ids (+ NONE_ID)
  legendEls: {}, // grouping key -> <ul> element
  colorBy: "topic", // a grouping key | year | indegree
  highlightBridges: false,
  // Bridge papers (rankings.js): every paper's participation coefficient at the
  // current community resolution, computed when first needed and dropped when
  // the resolution or the view changes. See bridgeData().
  bridges: null, // { resolution, coefficient, links, communitiesReached, bridge } | null
  // Top papers per group: one ranking (a rankings.js RANKINGS key) shared by the
  // "Highlight top papers" menu and the group panel's "Rank top papers by" menu.
  highlightTopPapers: false,
  topPaperRanking: DEFAULT_RANKING,
  topPapers: null, // Map(grouping|ranking|resolution -> { byGroup, scores, set }), see topPapersFor()
  detailGroup: null, // { key, gid } of the open group panel, else null
  showEdges: false,
  _citeLayerBuilt: false,
  shiftDown: false,

  // Intra-topic citation islands: for the dataset's semantic grouping, the
  // connected components of the citation subgraph induced on each topic's
  // papers. Reveals papers that share a topic but form disconnected citation
  // bodies. Computed at runtime; reset when the dataset changes.
  showIntraTopic: false,
  _intraLayerBuilt: false,
  topicComponents: null, // { compRank, compSizeOf } — see computeTopicComponents

  // Resolution-indexed citation-community data (community_quality_metrics.py
  // via build_website.py): communities_by_resolution.json (per-resolution
  // legend + true full-network quality metrics) and resolution_metrics.json
  // (whole-graph metrics vs. resolution, for the Metrics tab). Both null if
  // the dataset doesn't provide them. See setupResolutionMetrics.
  communitiesByResolution: null, // { default_resolution, by_resolution: {res: {cid: {...}}} }
  resolutionMetrics: null, // { default_resolution, resolutions: [{resolution, modularity, ...}] }
  // The same whole-graph metrics recomputed on the Connectivity-Modifier-remediated
  // partition (community_quality_metrics_after_connectivity_modifier.py), overlaid as
  // an "after CM" second series; and the well-connectedness diagnostic + CM before/after
  // summary (connectivity_metrics.json) driving the connectivity panels. Both null if absent.
  resolutionMetricsAfterCm: null, // { default_resolution, resolutions: [{resolution, modularity, ...}] }
  connectivityMetrics: null, // { default_resolution, resolutions: [{resolution, fraction_well_connected_*, node_coverage_*, ...}] }
  communityResolution: null, // the currently active resolution (string key into by_resolution)

  // community_distributions.json: EVERY community's health metrics per
  // resolution as parallel arrays -- including the singletons and 2-3 paper
  // fragments that are too small to be named in the legend, which is exactly
  // the population the health views exist to expose. null if not provided.
  communityDistributions: null, // { default_resolution, by_resolution: {res: {community_size:[], ...}} }
  healthHistogramMetric: "internal_edge_surprise", // metric shown in the histogram
  healthScatterMetric: "internal_edge_surprise", // y-axis metric of the size-vs-health scatter
  healthExcludeSingletons: true, // singletons are ~half the rows and pile up at one value

  // community_keywords.json: resolution -> community id -> ranked [{keyword, score}]
  // (community_keywords.py's corrected TF-IDF, or the site's own TF-IDF fallback --
  // `source` says which). Drives the keyword bars in the Metrics tab and the
  // community detail panel. null if absent.
  communityKeywords: null,
  // figures.json: pipeline figures (word clouds, ...) copied next to the data by
  // build_website.py, each tagged with the graph + resolution it was made on.
  figures: null,
  figuresFollowResolution: true, // gallery filter: only the selected resolution's figures

  // "Until-year" time snapshots: the active dataset's snapshots.json (per-cutoff
  // re-layouts using only papers up to that year; colour/grouping is unchanged).
  // state.snapshot === null means the full "now" layout (base node x/y). Reset on
  // dataset switch. See setupSnapshots / applySnapshot.
  snapshotData: null, // { cutoffs:[...], snapshots:{ "2010": {coords, centroids} } } | null
  snapshot: null, // null (All) | { cutoff, visible:Set(indexStr), centroids:{cluster,community} }

  // Map orientation (the rotate / flip buttons): applied to every coordinate put
  // into the graph and every centroid read from the data, see orient().
  orientation: { angle: 0, flipX: false, flipY: false }, // angle in degrees
  dotScale: 1, // the Dot size slider
  // The Edge opacity and Edge thickness (pixels) sliders. Each citation is drawn
  // on its own, so in the dense middle of the map many overlap; a low opacity
  // keeps their colours apart. (The PNG export strokes all edges of one colour as
  // one path, whose overlaps do not add up.)
  edgeOpacity: 0.2,
  edgeWidth: 0.5,

  // The Connectivity Modifier's verdict per resolution (well_connected.json):
  // { n, resolutions: { "<r>": base64 bitset } }, decoded lazily into masks.
  wellConnected: null,
  wellConnectedMasks: {},
  wellConnectedOnly: true, // the "Papers" control
  matchMode: "word", // search + filters: word | prefix | substring | regex (textmatch.js)
  filterAny: false, // filled text filters: false = a paper must match all, true = any
  filtersOff: false, // the Filters switch (or F): text filters and years not applied
  filtersPeek: false, // Space held: the same, until it is let go

  // floating-label bookkeeping for the currently-active grouping
  labelMode: "dynamic", // dynamic | always
  activeLabelEls: {},
  activeLabelData: null,
  activeLabelOrder: [], // gids sorted by size desc (for progressive reveal)

  // v1-like filtering additions:
  filteredSet: null,
  filters: { title: "", author: "", abstract: "", journal: "", keywords: "", mesh: "" },
  index: null,

  table: null,
  _refilterTimer: null,
};

// Sentinel id for the "ungrouped" bucket (no topic / no community): papers
// whose group isn't a named entry in the active grouping's data.
const NONE_ID = "__none__";

// Groupings declared by the active dataset.
function activeGroupings() {
  return DATASETS[state.dataset].groupings;
}
function groupingConfig(key) {
  return activeGroupings().find((g) => g.key === key) || null;
}
// Descriptor for a grouping (config + live data/mute set) so legend/label/
// detail code is written once. Returns null for non-grouping color modes.
function grouping(key) {
  const cfg = groupingConfig(key);
  if (!cfg) return null;
  return { ...cfg, data: state.groupData[key], muted: state.muted[key] };
}
// The active dataset's text-embedding (topic / semantic-cluster) grouping —
// the basis for the intra-topic citation islands view. Null if none is marked.
function semanticGrouping() {
  const cfg = activeGroupings().find((g) => g.semantic);
  return cfg ? grouping(cfg.key) : null;
}
// The active dataset's Leiden citation-community grouping — the basis for the
// community-integration color mode. Null if the dataset has none.
function citationGrouping() {
  const cfg = activeGroupings().find((g) => g.citation);
  return cfg ? grouping(cfg.key) : null;
}

// ── Boot ──────────────────────────────────────────────────────────────────
// The shortest time the "Made with" loading screen shows when the page opens.
const MIN_LOADING_MS = 1000;

main().catch((err) => {
  console.error(err);
  const el = document.getElementById("loading-status");
  if (el) el.textContent = "Failed to load: " + err.message;
});

// For the Word map tab (wordmap.js): it follows, and can set, the map's
// community resolution and its "Well-connected papers only" filter.
window.scientographer = {
  communityResolution: () => state.communityResolution,
  setCommunityResolution(resolution) {
    if (resolution !== state.communityResolution) applyCommunityResolution(resolution);
  },
  wellConnectedOnly: () => state.wellConnectedOnly,
  setWellConnectedOnly(on) {
    state.wellConnectedOnly = !!on;
    const box = document.getElementById("well-connected-only");
    if (box) box.checked = state.wellConnectedOnly;
    if (state.communityResolution != null) applyCommunityResolution(state.communityResolution);
  },
};

// How the map was made (build_website.py writes network_data/provenance.json):
// the Scientographer version and the build date, shown under the logo while the
// map loads and next to the badge after. Older sites have no such file; then
// nothing is shown.
async function loadProvenance() {
  try {
    const response = await fetch(`${sharedDir(DATASETS[DEFAULT_DATASET])}/provenance.json`);
    const provenance = response.ok ? await response.json() : null;
    return provenance && typeof provenance.scientographer === "string" ? provenance : null;
  } catch {
    return null;
  }
}

function showLoadingVersion(provenance) {
  const el = document.getElementById("loading-version");
  if (!el || !provenance) return;
  el.textContent = provenance.scientographer;
  el.hidden = false;
}

function showProvenanceStamp(provenance) {
  if (!provenance) return;
  const built = typeof provenance.built === "string" ? provenance.built.slice(0, 10) : "";
  const text = `Scientographer ${provenance.scientographer}` + (built ? ` \u00b7 built ${built}` : "");
  const stamp = document.getElementById("provenance-stamp");
  if (stamp) {
    stamp.textContent = text;
    stamp.hidden = false;
  }
  const badge = document.getElementById("scientographer-badge");
  if (badge) {
    badge.title = `About this map: how it was made (${text})`;
    badge.setAttribute("aria-label", `About this map: how it was made (${text})`);
  }
}

// ── About this map: how it was made ──────────────────────────────────────
// provenance.json lists every step that made the map, oldest first: the
// stage, the Scientographer version, its settings, its input files (with md5
// and `from_step`, the earlier step that wrote the file) and its outputs.
// Older sites have no such file; the panel then says so.
function shortDate(text) {
  if (typeof text !== "string" || !text) return "";
  return text.replace("T", " ").replace(/:\d\dZ$/, " UTC").replace(/Z$/, " UTC");
}

function aboutParagraph(text) {
  const p = document.createElement("p");
  p.textContent = text;
  return p;
}

function aboutFileList(label, entries, steps) {
  const wrap = document.createDocumentFragment();
  if (!entries.length) return wrap;
  const head = document.createElement("div");
  head.className = "about-label";
  head.textContent = label;
  wrap.appendChild(head);
  const list = document.createElement("ul");
  list.className = "about-files";
  for (const entry of entries) {
    const item = document.createElement("li");
    const path = document.createElement("code");
    path.className = "about-path";
    path.textContent = entry.path;
    path.title = entry.path;
    item.appendChild(path);
    if (entry.md5 !== undefined) {
      const md5 = document.createElement("code");
      md5.className = "about-md5";
      md5.textContent = entry.md5 ? entry.md5.slice(0, 8) : "no checksum";
      md5.title = entry.md5
        ? `md5 ${entry.md5}`
        : (entry.files != null ? `${entry.files} files, ${entry.bytes} bytes: too large to checksum` : "missing when the step ran");
      item.appendChild(md5);
    }
    const from = Number.isInteger(entry.from_step) ? steps[entry.from_step] : null;
    if (from) {
      const note = document.createElement("span");
      note.className = "about-from";
      note.append("reads the output of ");
      const link = document.createElement("a");
      link.href = `#about-step-${entry.from_step}`;
      link.textContent = from.stage || `step ${entry.from_step + 1}`;
      note.appendChild(link);
      item.appendChild(note);
    }
    list.appendChild(item);
  }
  wrap.appendChild(list);
  return wrap;
}

// The environment: provenance.environment is the one that built the site (Python,
// platform, every installed package, the lock); each step's `environment` has its
// key packages. Records made before environments were kept have neither.
function lockLine(lock) {
  if (!lock || typeof lock !== "object") return "";
  if (!lock.kind) return "No lock file: the environment is recorded but was not pinned.";
  const md5 = lock.md5 ? `, md5 ${String(lock.md5).slice(0, 8)}` : "";
  const where = lock.environment ? ` (environment ${lock.environment}, ${lock.platform})` : "";
  if (lock.matches) return `Matches ${lock.path}${where}${md5}.`;
  const n = Array.isArray(lock.differences) ? lock.differences.length : 0;
  return `Does not match ${lock.path}${where}${md5}${lock.override ? " (run with the override)" : ""}: ` +
    `${n} difference${n === 1 ? "" : "s"}.`;
}

function requirementsText(environment, provenance) {
  const lines = [
    `# The environment that built this map: Python ${environment.python || "?"} on ${environment.platform || "?"}`,
    `# Scientographer ${provenance.scientographer}, built ${shortDate(provenance.built)}`,
  ];
  for (const [name, version] of Object.entries(environment.packages || {})) lines.push(`${name}==${version}`);
  return lines.join("\n") + "\n";
}

function renderEnvironment(provenance) {
  const box = document.getElementById("about-environment");
  if (!box) return;
  box.replaceChildren();
  const environment = provenance && provenance.environment;
  if (!environment || typeof environment !== "object") {
    box.hidden = true;
    return;
  }
  box.hidden = false;
  const details = document.createElement("details");
  details.id = "about-environment-details";
  const label = document.createElement("summary");
  const packages = Object.entries(environment.packages || {});
  label.textContent = `Environment: Python ${environment.python || "?"}, ${packages.length} packages`;
  details.appendChild(label);
  details.appendChild(aboutParagraph(
    `The environment that built the site: Python ${environment.python || "?"} on ${environment.platform || "?"}.`));
  const lock = lockLine(environment.lock);
  if (lock) details.appendChild(aboutParagraph(lock));
  const list = document.createElement("ul");
  list.className = "about-package-list";
  for (const [name, version] of packages) {
    const item = document.createElement("li");
    const code = document.createElement("code");
    code.textContent = `${name} ${version}`;
    item.appendChild(code);
    list.appendChild(item);
  }
  details.appendChild(list);
  const download = document.createElement("a");
  download.className = "about-download";
  download.textContent = "Download the package list (requirements.txt)";
  download.download = "requirements.txt";
  // A few KB of text, made once when the panel is filled.
  download.href = URL.createObjectURL(new Blob([requirementsText(environment, provenance)], { type: "text/plain" }));
  details.appendChild(download);
  box.appendChild(details);
}

// One step's key packages, compactly: "Python 3.12.4 · igraph 0.11.8 · leidenalg 0.10.2".
function stepEnvironmentLine(step) {
  const environment = step && step.environment;
  if (!environment || typeof environment !== "object") return null;
  const parts = environment.python ? [`Python ${environment.python}`] : [];
  for (const [name, version] of Object.entries(environment.packages || {})) parts.push(`${name} ${version}`);
  const line = document.createElement("div");
  line.className = "about-step-packages";
  line.textContent = parts.join(" \u00b7 ");
  const lock = environment.lock;
  if (lock && lock.kind && lock.matches === false) {
    const flag = document.createElement("span");
    flag.className = "about-override";
    flag.textContent = lock.override ? ` outside ${lock.path} (override)` : ` does not match ${lock.path}`;
    line.appendChild(flag);
  }
  return line;
}

function renderAbout(provenance) {
  const summary = document.getElementById("about-summary");
  const warnings = document.getElementById("about-warnings");
  const list = document.getElementById("about-steps");
  if (!summary || !warnings || !list) return;
  warnings.replaceChildren();
  list.replaceChildren();
  renderEnvironment(provenance);
  const steps = provenance && Array.isArray(provenance.steps) ? provenance.steps : [];
  if (!provenance) {
    summary.textContent = "This map has no record of how it was made: it was built before Scientographer " +
      "kept one (its network_data/provenance.json is missing).";
    return;
  }
  summary.textContent = `Made with Scientographer ${provenance.scientographer}, built ${shortDate(provenance.built)}. ` +
    `${steps.length} step${steps.length === 1 ? "" : "s"}, oldest first: the stage, the version that ran it, ` +
    "its settings and the files it read, with their md5 checksums (the ones dvc.lock keeps).";

  const versions = Array.isArray(provenance.versions) && provenance.versions.length
    ? provenance.versions
    : [...new Set(steps.map((s) => s.scientographer).filter(Boolean))];
  if (versions.length > 1) {
    warnings.appendChild(aboutParagraph(`Steps of this map ran on ${versions.length} versions: ${versions.join(", ")}.`));
  }
  const dirty = versions.filter((v) => String(v).endsWith(".dirty"));
  if (dirty.length) {
    warnings.appendChild(aboutParagraph(
      `Some steps ran on a Scientographer checkout with uncommitted changes (${dirty.join(", ")}): ` +
      "that code cannot be checked out again exactly."));
  }
  const unrecorded = Array.isArray(provenance.unrecorded_inputs) ? provenance.unrecorded_inputs : [];
  if (unrecorded.length) {
    warnings.appendChild(aboutParagraph(
      `No record for ${unrecorded.join(", ")}: made before Scientographer kept records, so the steps ` +
      "that made it are not listed."));
  }
  // build_website.py words these: different versions of Python or a key package
  // across steps, a step run outside the project's lock, and (quietly) no lock.
  const environmentWarnings = Array.isArray(provenance.environment_warnings) ? provenance.environment_warnings : [];
  for (const warning of environmentWarnings) {
    if (!warning || typeof warning.text !== "string") continue;
    const p = aboutParagraph(warning.text);
    if (warning.kind === "no_lock") p.className = "about-quiet";
    warnings.appendChild(p);
  }

  steps.forEach((step, i) => {
    const item = document.createElement("li");
    item.className = "about-step";
    item.id = `about-step-${i}`;
    const head = document.createElement("div");
    head.className = "about-step-head";
    const number = document.createElement("span");
    number.className = "about-number";
    number.textContent = `${i + 1}.`;
    const stage = document.createElement("span");
    stage.className = "about-stage";
    stage.textContent = step.stage || "(unnamed step)";
    const version = document.createElement("span");
    version.className = "about-version" + (String(step.scientographer || "").endsWith(".dirty") ? " dirty" : "");
    version.textContent = step.scientographer ? `Scientographer ${step.scientographer}` : "version not recorded";
    const date = document.createElement("span");
    date.className = "about-date";
    date.textContent = shortDate(step.date);
    head.append(number, stage, version, date);
    item.appendChild(head);
    const packages = stepEnvironmentLine(step);
    if (packages) item.appendChild(packages);
    const inputs = (Array.isArray(step.inputs) ? step.inputs : []).filter((e) => e && e.path);
    item.appendChild(aboutFileList("Read", inputs, steps));
    const outputs = (Array.isArray(step.outputs) ? step.outputs : []).map((path) => ({ path }));
    item.appendChild(aboutFileList("Wrote", outputs, steps));
    if (step.settings && Object.keys(step.settings).length) {
      const details = document.createElement("details");
      const label = document.createElement("summary");
      label.textContent = "Settings";
      const pre = document.createElement("pre");
      pre.textContent = JSON.stringify(step.settings, null, 2);
      details.append(label, pre);
      item.appendChild(details);
    }
    list.appendChild(item);
  });
}

// ── About panel: opens out of the badge ──────────────────────────────────
// The panel is as wide as its content, anchored at the bottom right, and never
// reaches under the controls: --about-left (its furthest left edge) follows the
// controls' right edge as they open and collapse. Opening animates its clip
// from the badge's 44px circle to the full panel, while the logo, cropped to its
// compass and shrunk onto the badge's compass, slides into the header and its
// letters are revealed around the compass (the logo's O). Closing reverses it.
const ABOUT_GAP = 12;
const PHONE_WIDTH = 600;
// The compass's square in the logo, as fractions of the logo (see styles.css).
const LOGO_COMPASS = { left: 912.75 / 2398.83, top: 12.93 / 217.53, width: 177.32 / 2398.83 };
const aboutState = { open: false, timer: null };

function isPhone() {
  return window.innerWidth <= PHONE_WIDTH;
}

function controlsExpanded() {
  const controls = document.getElementById("controls");
  return !!controls && !controls.classList.contains("collapsed");
}

function updateAboutLeft() {
  const controls = document.getElementById("controls");
  const left = isPhone() || !controls ? 16 : Math.round(controls.getBoundingClientRect().right + ABOUT_GAP);
  document.documentElement.style.setProperty("--about-left", `${left}px`);
}

function reducedMotion() {
  return window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
}

// Where the logo starts (and ends, when closing): its compass square exactly over
// the badge's icon, the 30px square centred in the 44px circle that shares the
// panel's bottom-right corner. Measured on the untransformed logo.
function placeLogoOnBadge(panel) {
  const logo = document.getElementById("about-logo-image");
  if (!logo) return;
  panel.classList.remove("closed");
  const end = logo.getBoundingClientRect();
  const corner = panel.getBoundingClientRect();
  const target = { left: corner.right - 37, top: corner.bottom - 37, width: 30 };
  const square = LOGO_COMPASS.width * end.width;
  const scale = square > 0 ? target.width / square : 1;
  const x = target.left - end.left - scale * LOGO_COMPASS.left * end.width;
  const y = target.top - end.top - scale * LOGO_COMPASS.top * end.height;
  panel.style.setProperty("--logo-x", `${x}px`);
  panel.style.setProperty("--logo-y", `${y}px`);
  panel.style.setProperty("--logo-scale", String(scale));
}

function setAboutExpanded(open) {
  document.getElementById("scientographer-badge")?.setAttribute("aria-expanded", String(open));
  document.body.classList.toggle("about-open", open);
}

function openAbout() {
  const panel = document.getElementById("about-panel");
  if (!panel || aboutState.open) return;
  aboutState.open = true;
  clearTimeout(aboutState.timer);
  // On a phone the two panels would overlap: collapse the controls first.
  if (isPhone() && controlsExpanded()) document.getElementById("controls-toggle")?.click();
  updateAboutLeft();
  panel.hidden = false;
  // Set up the badge-sized start without animating to it, then let the
  // transitions run to the open state.
  panel.classList.add("instant");
  placeLogoOnBadge(panel);
  panel.classList.add("closed");
  void panel.offsetWidth;
  panel.classList.remove("instant");
  void panel.offsetWidth;
  setAboutExpanded(true);
  requestAnimationFrame(() => requestAnimationFrame(() => panel.classList.remove("closed")));
  document.getElementById("about-close")?.focus({ preventScroll: true });
}

function closeAbout() {
  const panel = document.getElementById("about-panel");
  if (!panel || !aboutState.open) return;
  aboutState.open = false;
  placeLogoOnBadge(panel);
  panel.classList.add("closed");
  const finish = () => {
    clearTimeout(aboutState.timer);
    panel.removeEventListener("transitionend", onEnd);
    if (aboutState.open) return;
    panel.hidden = true;
    setAboutExpanded(false);
  };
  const onEnd = (event) => { if (event.target === panel && event.propertyName === "clip-path") finish(); };
  if (reducedMotion()) {
    finish();
    return;
  }
  panel.addEventListener("transitionend", onEnd);
  aboutState.timer = setTimeout(finish, 700);
}

function toggleAbout() {
  if (aboutState.open) closeAbout();
  else openAbout();
}

function initAboutPanel() {
  document.getElementById("scientographer-badge")?.addEventListener("click", openAbout);
  document.getElementById("provenance-stamp")?.addEventListener("click", toggleAbout);
  document.getElementById("about-close")?.addEventListener("click", closeAbout);
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && aboutState.open) closeAbout();
  });
  // Follow the controls as they open and collapse, and the window as it resizes.
  const controls = document.getElementById("controls");
  if (controls && "ResizeObserver" in window) new ResizeObserver(updateAboutLeft).observe(controls);
  window.addEventListener("resize", updateAboutLeft);
  // On a phone, expanding the controls closes About (they would overlap).
  document.getElementById("controls-toggle")?.addEventListener("click", () => {
    if (isPhone() && aboutState.open && controlsExpanded()) closeAbout();
  });
  updateAboutLeft();
}


async function main() {
  // One-time wiring (event listeners on static DOM); the renderer + per-frame
  // hooks are created lazily on the first loadDataset call.
  await loadViewsManifest();
  const provenance = loadProvenance();
  provenance.then(showLoadingVersion);
  initShiftTracking();
  initControls();
  initOrientationControls();
  initExportControls();
  initWellConnectedControl();
  initTabs();
  initGlobalFilters();
  initFiltersSwitch();
  initEditableSliderValues();
  initDensityLayer();
  initYearControls();
  initDatasetSelector();
  initSnapshotControl();
  initCommunityResolutionControl();

  await loadDataset(DEFAULT_DATASET);

  // Must come after an await: initHealthControls() reads HEALTH_METRICS, a
  // module-level const declared further down the file, so calling it in this
  // function's synchronous prologue (which runs during module evaluation) would
  // hit it in the temporal dead zone and throw ReferenceError.
  initHealthControls();

  // The "Made with" screen stays at least MIN_LOADING_MS after the page opened
  // (performance.now() counts from then), even when the map is ready sooner.
  const wait = MIN_LOADING_MS - performance.now();
  if (wait > 0) await new Promise((resolve) => setTimeout(resolve, wait));
  document.getElementById("loading")?.classList.add("hidden");
  const badge = document.getElementById("scientographer-badge");
  if (badge) badge.hidden = false;
  const record = await provenance;
  showProvenanceStamp(record);
  renderAbout(record);
  initAboutPanel();
  if (location.hash === "#about") openAbout();
  if (location.hash === "#about-environment") {
    const details = document.getElementById("about-environment-details");
    if (details) details.open = true;
    openAbout();
  }
}

// Load (or switch to) a dataset: fetch its files, (re)build the graph, and
// regenerate the dataset-dependent UI (color-by menu, legends, labels, years).
async function loadDataset(name) {
  const cfg = DATASETS[name];
  state.dataset = name;
  citationEdgeStyles.clear(); // 2D and 3D edges are styled differently

  // "community" has no static file (see DATASETS) -- its data is resolution-
  // indexed and populated below by setupResolutionMetrics().
  const fileGroupings = cfg.groupings.filter((g) => g.file);
  const groupingFetches = fileGroupings.map((g) =>
    fetch(`${cfg.dir}/${g.file}`).then((r) => r.json())
  );
  const [nodesPayload, outBuf, inBuf, ...groupingPayloads] = await Promise.all([
    fetch(`${cfg.dir}/nodes.json`).then((r) => r.json()),
    fetch(`${cfg.dir}/edges_out.bin`).then((r) => r.arrayBuffer()),
    fetch(`${cfg.dir}/edges_in.bin`).then((r) => r.arrayBuffer()),
    ...groupingFetches,
  ]);

  state.nodesData = nodesPayload;
  state.outCSR = parseCSR(outBuf);
  state.inCSR = parseCSR(inBuf);
  state.yearMin = nodesPayload.year_min;
  state.yearMax = nodesPayload.year_max;

  // Per-grouping data + a fresh (empty) mute set.
  state.groupData = {};
  state.muted = {};
  cfg.groupings.forEach((g) => { state.muted[g.key] = new Set(); });
  fileGroupings.forEach((g, i) => { state.groupData[g.key] = groupingPayloads[i]; });
  state.colorBy = colorByFor(name);

  state.wellConnected = null;
  state.wellConnectedMasks = {};
  fileGroupings.forEach((g) => recolourGroups(g.key)); // palettes and the viewer's colours
  try {
    const response = await fetch(`${cfg.dir}/well_connected.json`);
    state.wellConnected = response.ok ? await response.json() : null;
  } catch {
    state.wellConnected = null;
  }

  // Reset transient view state and the abstracts cache (per-dataset).
  state.selectedNode = null;
  state.neighborSet = new Set();
  state.filteredSet = null;
  state.abstracts = null;
  state.abstractsPromise = null;
  state._citeLayerBuilt = false;
  // The components belong to the previous dataset's semantic grouping; the graph
  // clear in buildGraph() already dropped the intra edge layer.
  state.topicComponents = null;
  state._intraLayerBuilt = false;
  state.snapshotData = null; // belongs to the previous dataset
  state.snapshot = null; // back to the full "now" layout
  state.bridges = null; // computed on the previous dataset's citations
  state.topPapers = null;
  state.detailGroup = null;

  document.getElementById("subtitle").innerHTML = cfg.subtitle;

  buildIndex();
  // Populates state.groupData.community (resolution-indexed; must run before
  // buildLegends()/renderGroupLabels() below) plus the Metrics tab + resolution
  // selector. A no-op (leaves "community" grouping empty) if the dataset
  // doesn't provide communities_by_resolution.json.
  await setupResolutionMetrics(cfg);
  // Independent of the metrics: a dataset can ship figures without any
  // community analysis, and vice versa.
  await setupFigures(cfg);

  buildGraph(); // clears + repopulates the graph (and any edge layers)
  await useRenderer(cfg.dims === 3);

  buildColorByOptions();
  buildLegends();
  renderGroupLabels();
  resetYearControls();
  await setupSnapshots(cfg);

  // The islands toggle persists across dataset switches; recompute + rebuild it
  // against the new dataset's semantic grouping if it's on.
  if (state.showIntraTopic) {
    computeTopicComponents();
    buildIntraTopicLayer();
  }

  hideDetail();
  // Keep the applied filters across a view switch (the boxes still show them).
  if (Object.values(state.filters).some((q) => (q || "").trim())) await applyGlobalFilters();
  updateSelectedCount();
  state.renderer.refresh();
  state.density?.update();
}

function initDatasetSelector() {
  const sel = document.getElementById("dataset-select");
  if (!sel) return;
  const keys = Object.keys(DATASETS);
  sel.innerHTML = keys
    .map((k) => `<option value="${escapeHtml(k)}">${escapeHtml(DATASETS[k].label || k)}</option>`)
    .join("");
  const row = sel.closest(".control-row");
  if (row) row.hidden = keys.length < 2;
  sel.value = state.dataset;
  sel.addEventListener("change", async (e) => {
    sel.disabled = true;
    document.getElementById("loading")?.classList.remove("hidden");
    try {
      await loadDataset(e.target.value);
    } finally {
      sel.disabled = false;
      document.getElementById("loading")?.classList.add("hidden");
    }
  });
}

// ── Time snapshots ("until-year" layouts) ───────────────────────────────────
// One-time: wire the snapshot dropdown (options are (re)built per dataset).
function initSnapshotControl() {
  const sel = document.getElementById("snapshot-select");
  if (!sel) return;
  sel.addEventListener("change", (e) => applySnapshot(e.target.value));
}

// Per-dataset: fetch snapshots.json (if the dataset declares snapshots) and
// (re)populate the dropdown. Defaults to "All" (the full present-day layout).
async function setupSnapshots(cfg) {
  const row = document.getElementById("snapshot-row");
  const sel = document.getElementById("snapshot-select");
  state.snapshotData = null;
  state.snapshot = null;
  if (!row || !sel || !cfg.snapshots) {
    if (row) row.hidden = true;
    return;
  }
  try {
    state.snapshotData = await fetch(`${cfg.dir}/snapshots.json`).then((r) => (r.ok ? r.json() : null));
  } catch {
    state.snapshotData = null;
  }
  if (!state.snapshotData || !Array.isArray(state.snapshotData.cutoffs)) {
    row.hidden = true;
    return;
  }
  const cutoffs = state.snapshotData.cutoffs.slice().sort((a, b) => b - a); // newest first
  sel.innerHTML =
    `<option value="all">All (now)</option>` +
    cutoffs.map((c) => `<option value="${c}">&le; ${c}</option>`).join("");
  sel.value = "all";
  row.hidden = false;
}

// Switch to a snapshot ("all" = full layout, or a cutoff-year string). Swaps node
// positions, hides papers absent from the snapshot, and reframes the camera. The
// floating labels reposition via per-snapshot centroids (see positionLabels).
function applySnapshot(value) {
  const snap = value !== "all" && state.snapshotData
    ? state.snapshotData.snapshots[value]
    : null;

  // Always reset to the base node sizes first; a forceatlas snapshot then
  // overrides them with its Gephi sizes below.
  restoreBaseSizes();

  if (!snap) {
    state.snapshot = null;
    restoreBasePositions();
  } else {
    const nodes = state.nodesData.nodes;
    const coords = snap.coords;
    const visible = new Set();
    let sx = 0, sy = 0;
    for (let i = 0; i < nodes.length; i++) {
      const c = coords[nodes[i].id];
      if (!c) continue; // published after the cutoff (or unembedded) → hidden
      const [x, y] = orient(c[0], c[1]);
      state.graph.setNodeAttribute(String(i), "x", x);
      state.graph.setNodeAttribute(String(i), "y", y);
      visible.add(String(i));
      sx += x;
      sy += y;
    }
    // Park hidden papers on the visible centroid: they don't render, but sigma's
    // layout extent (and thus the camera reset) is computed over *all* nodes, so
    // leaving them at stale coordinates would keep the view zoomed out to nothing.
    const n = visible.size || 1;
    const cx = sx / n, cy = sy / n;
    for (let i = 0; i < nodes.length; i++) {
      if (visible.has(String(i))) continue;
      state.graph.setNodeAttribute(String(i), "x", cx);
      state.graph.setNodeAttribute(String(i), "y", cy);
    }

    // Apply the snapshot's own per-node sizes (forceatlas / Gephi exports).
    if (snap.sizes) {
      for (const idxStr of visible) {
        const s = snap.sizes[nodes[parseInt(idxStr, 10)].id];
        if (s == null) continue;
        const rs = snapshotRenderSize(s);
        state.graph.setNodeAttribute(idxStr, "size", rs);
        state.graph.setNodeAttribute(idxStr, "_baseSize", rs);
      }
    }
    state.snapshot = { cutoff: value, visible, coords, centroids: {}, counts: {} };
    computeSnapshotGroupStats();
  }

  state.renderer.refresh(); // recomputes the layout extent for the new positions
  resetCamera();
  scheduleRefilter();
}

// Per-grouping member counts and centroids within the active snapshot, from the
// snapshot's own coordinates: labels sit at the centre of each group's papers
// that year and are limited to groups substantial enough then (MIN_SNAPSHOT_LABEL
// in positionLabels). Recomputed when the community resolution changes, since
// the communities themselves change with it.
function computeSnapshotGroupStats() {
  const snapshot = state.snapshot;
  if (!snapshot) return;
  const nodes = state.nodesData.nodes;
  const counts = {}, sums = {};
  for (const g of activeGroupings()) {
    counts[g.key] = {};
    sums[g.key] = {};
  }
  for (const idxStr of snapshot.visible) {
    if (removedByModifier(parseInt(idxStr, 10))) continue;
    const r = nodes[parseInt(idxStr, 10)];
    const c = snapshot.coords[r.id];
    for (const g of activeGroupings()) {
      const gid = String(r[g.nodeField]);
      counts[g.key][gid] = (counts[g.key][gid] || 0) + 1;
      const a = sums[g.key][gid] || (sums[g.key][gid] = [0, 0]);
      a[0] += c[0];
      a[1] += c[1];
    }
  }
  const centroids = {};
  for (const key of Object.keys(sums)) {
    centroids[key] = {};
    for (const [gid, [sx, sy]] of Object.entries(sums[key])) {
      centroids[key][gid] = [sx / counts[key][gid], sy / counts[key][gid]];
    }
  }
  snapshot.counts = counts;
  snapshot.centroids = centroids;
}

function restoreBasePositions() {
  const nodes = state.nodesData.nodes;
  for (let i = 0; i < nodes.length; i++) {
    const [x, y] = orient(nodes[i].x, nodes[i].y);
    state.graph.setNodeAttribute(String(i), "x", x);
    state.graph.setNodeAttribute(String(i), "y", y);
  }
}

// Reset every node's render size back to its base (the dataset's own size). Used
// before applying a snapshot's Gephi sizes and when returning to the "All" view.
function restoreBaseSizes() {
  const nodes = state.nodesData.nodes;
  for (let i = 0; i < nodes.length; i++) {
    const rs = nodeRenderSize(nodes[i]);
    state.graph.setNodeAttribute(String(i), "size", rs);
    state.graph.setNodeAttribute(String(i), "_baseSize", rs);
  }
}

function resetCamera() {
  if (state.renderer.resetView) return state.renderer.resetView();
  const cam = state.renderer.getCamera();
  if (typeof cam.animatedReset === "function") cam.animatedReset({ duration: 500 });
  else cam.animate({ x: 0.5, y: 0.5, ratio: 1 }, { duration: 500 });
}

// Snapshot-aware centroid for a group (falls back to the base centroid). Returns
// null when a snapshot is active but this group has no papers in it.
function groupCentroid(key, gid) {
  const g = grouping(key);
  const c = g && g.data[gid];
  if (!c) return null;
  let cen = c.centroid;
  if (state.snapshot) {
    const ov = state.snapshot.centroids[key];
    cen = ov ? ov[gid] || null : c.centroid;
  }
  return cen ? orient(cen[0], cen[1]) : null;
}

// ── Map orientation (rotate / flip) ─────────────────────────────────────────
// The layout's orientation is arbitrary, so the viewer can turn and mirror it.
// Rather than rotating the camera (which a camera reset would undo), the
// transform is applied to the coordinates themselves: flip first, then rotate
// about the origin. Sigma re-fits the view to the new extent on refresh.
function orient(x, y) {
  const o = state.orientation;
  if (o.flipX) x = -x;
  if (o.flipY) y = -y;
  if (!o.angle) return [x, y];
  const t = (o.angle * Math.PI) / 180;
  const cos = Math.cos(t), sin = Math.sin(t);
  return [x * cos - y * sin, x * sin + y * cos];
}

// Re-place every node under the current orientation (the active time snapshot's
// positions, or the base layout).
function applyOrientation() {
  applySnapshot(state.snapshot ? state.snapshot.cutoff : "all");
}

// ── Export the map as a high-resolution PNG ─────────────────────────────────
// Redraws what the map shows (nodes that pass the current filters, year range,
// hidden communities and time snapshot, in their current colours) onto an
// offscreen canvas at the chosen size, with optional citation edges (straight,
// or curved like Gephi's) and the labels of the communities that have visible
// papers, either on each community or around the map's outline beside it (the
// image then grows to fit them). "Current view" exports the visible window;
// "Whole map" every visible node, framed to fit.
const EXPORT_FONT = '-apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif';
const EXPORT_EDGE_ALPHA = 0.16;
// On white paper the map's light community colours wash out, so the light style
// darkens them (HSL lightness capped, saturation floored) and strengthens edges.
const EXPORT_LIGHT = { edgeAlpha: 0.22, maxLightness: 0.45, textMaxLightness: 0.36, minSaturation: 0.45 };

function parseColor(color) {
  const hex = /^#([0-9a-f]{3}|[0-9a-f]{6})$/i.exec(color || "");
  if (hex) {
    const h = hex[1].length === 3 ? hex[1].split("").map((c) => c + c).join("") : hex[1];
    return [0, 2, 4].map((i) => parseInt(h.slice(i, i + 2), 16));
  }
  const rgb = /rgba?\(([^)]+)\)/i.exec(color || "");
  return rgb ? rgb[1].split(",").slice(0, 3).map((v) => parseFloat(v)) : [136, 136, 136];
}

// A colour faded two thirds of the way into the page background (opaque, so it
// draws the same in 2D and 3D), for papers shown only as context.
const FADED_COLORS = new Map();
function fadedColor(color) {
  let faded = FADED_COLORS.get(color);
  if (!faded) {
    const bg = parseColor(getComputedStyle(document.body).backgroundColor || "#0e1116");
    const rgb = parseColor(color).map((v, i) => Math.round(v * 0.33 + bg[i] * 0.67));
    faded = `rgb(${rgb.join(",")})`;
    FADED_COLORS.set(color, faded);
  }
  return faded;
}

// The colour, darkened until it reads on white (greys stay grey).
function colorForWhite(color, maxLightness) {
  const [r, g, b] = parseColor(color).map((v) => v / 255);
  const max = Math.max(r, g, b), min = Math.min(r, g, b);
  let h = 0, sat = 0;
  const light = (max + min) / 2;
  if (max !== min) {
    const d = max - min;
    sat = light > 0.5 ? d / (2 - max - min) : d / (max + min);
    h = max === r ? (g - b) / d + (g < b ? 6 : 0) : max === g ? (b - r) / d + 2 : (r - g) / d + 4;
    h /= 6;
  }
  const grey = sat < 0.12;
  const l = Math.min(light, grey ? maxLightness + 0.15 : maxLightness);
  const s = grey ? sat : Math.max(sat, EXPORT_LIGHT.minSaturation);
  const q = l < 0.5 ? l * (1 + s) : l + s - l * s, p2 = 2 * l - q;
  const channel = (t) => {
    t = (t + 1) % 1;
    if (t < 1 / 6) return p2 + (q - p2) * 6 * t;
    if (t < 1 / 2) return q;
    if (t < 2 / 3) return p2 + (q - p2) * (2 / 3 - t) * 6;
    return p2;
  };
  const out = s === 0 ? [l, l, l] : [channel(h + 1 / 3), channel(h), channel(h - 1 / 3)];
  return `rgb(${out.map((v) => Math.round(v * 255)).join(",")})`;
}
const EXPORT_CURVATURE = 0.25; // control-point offset as a fraction of edge length
// Labels around the map: the outline is the radius, in each of EXPORT_RIM_BINS
// directions from the map's centre, within which EXPORT_RIM_QUANTILE of that
// direction's papers lie. Only the main body counts (papers within
// EXPORT_RIM_BODY times the radius holding 90% of them), so small groups flung
// far out do not push the labels away. Only communities holding at least
// EXPORT_RIM_MIN_SHARE of the visible papers are labelled there, as on a
// printed map (about 18 at resolution 0.0015).
const EXPORT_RIM_BINS = 90;
const EXPORT_RIM_QUANTILE = 0.98;
const EXPORT_RIM_BODY = 1.5;
const EXPORT_RIM_MIN_SHARE = 0.01;

// Where each community's label goes, in image pixels: one box per label,
// largest community first, never overlapping (a label with no free place is
// left out). `points` are the visible papers ([x, y, group id]); "centre" puts a
// label on its community's centre, "border" just outside the map's outline in
// the direction of the community's centre (seen from the map's median point),
// sliding along the outline or further out when that place is taken.
function exportLabelBoxes(mode, points, names, sizes, fontSize, measure) {
  const sums = new Map();
  for (const [x, y, gid] of points) {
    const a = sums.get(gid) || { x: 0, y: 0, n: 0 };
    a.x += x; a.y += y; a.n += 1;
    sums.set(gid, a);
  }
  const median = (values) => values.sort((a, b) => a - b)[Math.floor(values.length / 2)];
  const cx = median(points.map((p) => p[0])), cy = median(points.map((p) => p[1]));
  const gap = 3 * fontSize / 13;
  const height = fontSize;
  const ids = [...sums.keys()].sort((a, b) => sizes[b] - sizes[a]);
  const placed = [];
  const overlaps = (box) => placed.some((o) => box.l < o.r + gap && box.r > o.l - gap && box.t < o.b + gap && box.b > o.t - gap);
  const boxAt = (x, y, w, text, gid) => ({ l: x - w / 2, r: x + w / 2, t: y - height / 2, b: y + height / 2, x, y, text, gid });

  if (mode !== "border") {
    for (const gid of ids) {
      const { x, y, n } = sums.get(gid);
      const text = names[gid];
      const box = boxAt(x / n, y / n, measure(text), text, gid);
      if (!overlaps(box)) placed.push(box);
    }
    return placed;
  }

  // The outline: per direction, the radius holding most of that direction's
  // papers, widened to its neighbours' so a label clears a nearby bulge too.
  const bins = Array.from({ length: EXPORT_RIM_BINS }, () => []);
  const binOf = (angle) => ((Math.floor((angle + Math.PI) / (2 * Math.PI) * EXPORT_RIM_BINS) % EXPORT_RIM_BINS) + EXPORT_RIM_BINS) % EXPORT_RIM_BINS;
  const radii = points.map(([x, y]) => Math.hypot(x - cx, y - cy));
  const sortedRadii = [...radii].sort((a, b) => a - b);
  const body = EXPORT_RIM_BODY * sortedRadii[Math.floor(0.9 * (sortedRadii.length - 1))];
  points.forEach(([x, y], i) => {
    if (radii[i] <= body) bins[binOf(Math.atan2(y - cy, x - cx))].push(radii[i]);
  });
  const quantile = bins.map((r) => {
    if (!r.length) return 0;
    r.sort((a, b) => a - b);
    return r[Math.min(r.length - 1, Math.floor(EXPORT_RIM_QUANTILE * r.length))];
  });
  const rim = quantile.map((_, b) => Math.max(...[-1, 0, 1].map((d) => quantile[(b + d + EXPORT_RIM_BINS) % EXPORT_RIM_BINS])));
  const radiusAt = (angle) => rim[binOf(angle)];

  // Candidate places, nearest first: slide along the outline (up to ±40°), then
  // step outwards.
  const candidates = [];
  for (let step = 0; step <= 8; step++) {
    for (let k = 0; k <= 16; k++) {
      for (const sign of k ? [1, -1] : [1]) candidates.push({ turn: sign * k * 2.5 * Math.PI / 180, step, cost: step * 2 + k });
    }
  }
  candidates.sort((a, b) => a.cost - b.cost);

  for (const gid of ids) {
    const { x, y, n } = sums.get(gid);
    if (n < EXPORT_RIM_MIN_SHARE * points.length) continue;
    const text = names[gid];
    const w = measure(text);
    const home = Math.atan2(y / n - cy, x / n - cx);
    for (const { turn, step } of candidates) {
      const angle = home + turn;
      const ux = Math.cos(angle), uy = Math.sin(angle);
      const r = radiusAt(angle) + 2 * gap + step * 1.2 * height;
      // The box sits outside the point on the outline, on the side facing away
      // from the map (left of it on the left, below it at the bottom, ...).
      const box = boxAt(cx + ux * r + ux * w / 2, cy + uy * r + uy * height / 2, w, text, gid);
      if (!overlaps(box)) { placed.push(box); break; }
    }
  }
  return placed;
}

function initExportControls() {
  const button = document.getElementById("export-png");
  if (!button) return;
  button.addEventListener("click", async () => {
    const label = button.textContent;
    button.disabled = true;
    button.textContent = "Exporting…";
    // Let the button repaint before the (synchronous) drawing starts.
    await new Promise((resolve) => setTimeout(resolve, 30));
    try {
      await exportMapPng({
        area: document.getElementById("export-area").value,
        longSide: parseInt(document.getElementById("export-size").value, 10),
        edges: document.getElementById("export-edges").value,
        nodeScale: parseFloat(document.getElementById("export-nodes").value),
        background: document.getElementById("export-background")?.value || "transparent-light",
        labels: document.getElementById("export-labels").value,
      });
    } catch (err) {
      console.error(err);
      alert(`Export failed: ${err.message}`);
    } finally {
      button.disabled = false;
      button.textContent = label;
    }
  });
}

// Every node as the map currently draws it: viewport position, on-screen radius
// and colour, or null when it is hidden.
function visibleNodeDrawData() {
  const renderer = state.renderer;
  const out = new Array(state.graph.order).fill(null);
  state.graph.forEachNode((node, attrs) => {
    const shown = nodeReducer(node, attrs);
    if (shown.hidden) return;
    const pt = renderer.graphToViewport({ x: attrs.x, y: attrs.y });
    out[parseInt(node, 10)] = {
      x: pt.x,
      y: pt.y,
      r: renderer.scaleSize(shown.size),
      color: shown.color,
      z: shown.zIndex || 0,
    };
  });
  return out;
}

async function exportMapPng({ area, longSide, edges, nodeScale, labels, background }) {
  const nodes = visibleNodeDrawData();
  const { width: viewWidth, height: viewHeight } = state.renderer.getDimensions();

  // The exported region, in viewport pixels.
  let x0 = 0, y0 = 0, x1 = viewWidth, y1 = viewHeight;
  if (area === "all") {
    x0 = Infinity; y0 = Infinity; x1 = -Infinity; y1 = -Infinity;
    for (const n of nodes) {
      if (!n) continue;
      x0 = Math.min(x0, n.x - n.r); y0 = Math.min(y0, n.y - n.r);
      x1 = Math.max(x1, n.x + n.r); y1 = Math.max(y1, n.y + n.r);
    }
    if (!isFinite(x0)) throw new Error("no visible papers to export");
    const pad = 0.03 * Math.max(x1 - x0, y1 - y0);
    x0 -= pad; y0 -= pad; x1 += pad; y1 += pad;
  }
  const inRegion = (n) => n && n.x + n.r >= x0 && n.x - n.r <= x1 && n.y + n.r >= y0 && n.y - n.r <= y1;
  const scale = longSide / Math.max(x1 - x0, y1 - y0);
  // Sizes (radius, line width, font) are kept in proportion to the screen when
  // exporting the current view; for the whole map they follow the same scale but
  // never shrink below what reads at the exported size.
  const sizeScale = area === "all" ? Math.max(scale, longSide / Math.max(viewWidth, viewHeight)) : scale;

  const px = (n) => [(n.x - x0) * scale, (n.y - y0) * scale];
  let width = Math.round((x1 - x0) * scale);
  let height = Math.round((y1 - y0) * scale);

  // Nodes in the region, raised ones (selected / highlighted) last.
  const order = [];
  for (let i = 0; i < nodes.length; i++) if (inRegion(nodes[i])) order.push(i);
  order.sort((a, b) => nodes[a].z - nodes[b].z);

  // Labels of the active grouping's communities with visible papers in the
  // region. They are placed first because labels around the map can reach past
  // the frame, which then grows to hold them.
  const g = labels !== "none" ? grouping(state.colorBy) : null;
  const fontSize = 13 * sizeScale;
  const font = `600 ${fontSize}px ${EXPORT_FONT}`;
  let labelBoxes = [];
  if (g) {
    const points = [];
    for (const i of order) {
      const gid = String(state.nodesData.nodes[i][g.nodeField]);
      if (g.data[gid]) points.push([...px(nodes[i]), gid]);
    }
    const names = {}, sizes = {};
    for (const [gid, d] of Object.entries(g.data)) { names[gid] = d.name; sizes[gid] = d.size; }
    const measurer = document.createElement("canvas").getContext("2d");
    measurer.font = font;
    if (points.length) labelBoxes = exportLabelBoxes(labels, points, names, sizes, fontSize, (t) => measurer.measureText(t).width);
  }
  // Keep every label inside the image: on-map labels are nudged in, labels
  // around the map widen the frame.
  const margin = 6 * sizeScale;
  let padLeft = 0, padTop = 0, padRight = 0, padBottom = 0;
  if (labels === "border") {
    for (const b of labelBoxes) {
      padLeft = Math.max(padLeft, margin - b.l); padTop = Math.max(padTop, margin - b.t);
      padRight = Math.max(padRight, b.r + margin - width); padBottom = Math.max(padBottom, b.b + margin - height);
    }
    [padLeft, padTop, padRight, padBottom] = [padLeft, padTop, padRight, padBottom].map(Math.ceil);
  } else {
    for (const b of labelBoxes) {
      const w = b.r - b.l;
      b.x = Math.min(Math.max(b.x, w / 2 + margin), width - w / 2 - margin);
      b.y = Math.min(Math.max(b.y, fontSize / 2 + margin), height - fontSize / 2 - margin);
    }
  }

  const canvas = document.createElement("canvas");
  canvas.width = width + padLeft + padRight;
  canvas.height = height + padTop + padBottom;
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error(`the browser could not allocate a ${canvas.width}×${canvas.height} canvas`);

  // Background: transparent or filled, styled for a white page (darker colours,
  // white label outlines) or for a dark one (the map's own colours).
  const forWhite = background === "white" || background === "transparent-light";
  if (background === "dark") {
    ctx.fillStyle = getComputedStyle(document.body).backgroundColor || "#0e1116";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
  } else if (background === "white") {
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
  }
  ctx.translate(padLeft, padTop);
  const paint = forWhite ? (c) => colorForWhite(c, EXPORT_LIGHT.maxLightness) : (c) => c;

  // Edges: citations between two visible papers with at least one end in the
  // region, coloured by the citing paper, one path per colour.
  if (edges !== "none" && state.outCSR) {
    const byColor = new Map();
    for (let i = 0; i < state.outCSR.n; i++) {
      const source = nodes[i];
      if (!source) continue;
      for (const t of csrNeighbors(state.outCSR, i)) {
        const target = nodes[t];
        if (!target || (!inRegion(source) && !inRegion(target))) continue;
        if (!byColor.has(source.color)) byColor.set(source.color, []);
        byColor.get(source.color).push(i, t);
      }
    }
    ctx.globalAlpha = forWhite ? EXPORT_LIGHT.edgeAlpha : EXPORT_EDGE_ALPHA;
    ctx.lineWidth = Math.max(0.5, 0.35 * sizeScale);
    for (const [color, pairs] of byColor) {
      ctx.strokeStyle = paint(color);
      ctx.beginPath();
      for (let k = 0; k < pairs.length; k += 2) {
        const [sx, sy] = px(nodes[pairs[k]]);
        const [tx, ty] = px(nodes[pairs[k + 1]]);
        ctx.moveTo(sx, sy);
        if (edges === "curved") {
          // Gephi-style arc: bend to the same side of every source→target line.
          const mx = (sx + tx) / 2, my = (sy + ty) / 2;
          ctx.quadraticCurveTo(mx + (ty - sy) * EXPORT_CURVATURE, my - (tx - sx) * EXPORT_CURVATURE, tx, ty);
        } else {
          ctx.lineTo(tx, ty);
        }
      }
      ctx.stroke();
    }
    ctx.globalAlpha = 1;
  }

  // Nodes (nodeScale 0 = edges only).
  if (nodeScale > 0) {
    for (const i of order) {
      const n = nodes[i];
      const [x, y] = px(n);
      ctx.fillStyle = paint(n.color);
      ctx.beginPath();
      ctx.arc(x, y, Math.max(0.6, n.r * sizeScale * nodeScale), 0, 2 * Math.PI);
      ctx.fill();
    }
  }

  if (labelBoxes.length) {
    ctx.font = font;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.lineJoin = "round"; // a mitred halo spikes on letters such as M
    ctx.miterLimit = 2;
    for (const { x, y, text, gid } of labelBoxes) {
      // An outline in the background's colour keeps text readable over edges.
      ctx.lineWidth = (forWhite ? 4 : 3) * sizeScale;
      ctx.strokeStyle = forWhite ? "rgba(255,255,255,0.9)" : "rgba(0,0,0,0.75)";
      ctx.strokeText(text, x, y);
      const labelColor = g.data[gid].color || "#e6e9ef";
      ctx.fillStyle = forWhite ? colorForWhite(labelColor, EXPORT_LIGHT.textMaxLightness) : labelColor;
      ctx.fillText(text, x, y);
    }
  }

  const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/png"));
  if (!blob) throw new Error("the browser could not encode the PNG (try a smaller size)");
  const resolution = state.colorBy === "community" && state.communityResolution != null
    ? `-resolution-${state.communityResolution}` : "";
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = `citation-map${resolution}-${canvas.width}x${canvas.height}.png`;
  document.body.appendChild(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(link.href), 10000);
}

function initOrientationControls() {
  const act = {
    "rotate-left": (o) => { o.angle = (o.angle + 15) % 360; },
    "rotate-right": (o) => { o.angle = (o.angle + 345) % 360; },
    "flip-horizontal": (o) => { o.flipX = !o.flipX; o.angle = (360 - o.angle) % 360; },
    "flip-vertical": (o) => { o.flipY = !o.flipY; o.angle = (360 - o.angle) % 360; },
    "orientation-reset": (o) => { o.angle = 0; o.flipX = false; o.flipY = false; },
  };
  for (const [id, change] of Object.entries(act)) {
    document.getElementById(id)?.addEventListener("click", () => {
      if (is3D()) return state.renderer.orient(id);
      change(state.orientation);
      applyOrientation();
    });
  }
  // Dot size: scales every paper's dot, in every view.
  const dotSize = document.getElementById("dot-size");
  dotSize?.addEventListener("input", () => {
    document.getElementById("dot-size-value").textContent = `${dotSize.value}×`;
    state.dotScale = parseFloat(dotSize.value);
    state.renderer?.refresh();
  });
  // Edge opacity and thickness: the citation edges, in every view (3D lines are
  // always one pixel wide, so thickness only changes the 2D views).
  const edgeOpacity = document.getElementById("edge-opacity");
  edgeOpacity?.addEventListener("input", () => {
    document.getElementById("edge-opacity-value").textContent = edgeOpacity.value;
    state.edgeOpacity = parseFloat(edgeOpacity.value);
    citationEdgeStyles.clear();
    state.renderer?.refresh();
  });
  const edgeWidth = document.getElementById("edge-width");
  edgeWidth?.addEventListener("input", () => {
    document.getElementById("edge-width-value").textContent = edgeWidth.value;
    state.edgeWidth = parseFloat(edgeWidth.value);
    citationEdgeStyles.clear();
    state.renderer?.refresh();
  });
  // Auto-rotate (3D views): on by default, this button stops and restarts it.
  const autoRotate = document.getElementById("auto-rotate");
  autoRotate?.addEventListener("click", () => {
    if (!is3D()) return;
    state.renderer.setAutoRotate(!state.renderer.autoRotate);
    autoRotate.setAttribute("aria-pressed", String(state.renderer.autoRotate));
  });
  // Turn and tilt exist only in 3D views.
  for (const id of ["turn-left", "turn-right", "tilt-up", "tilt-down"]) {
    document.getElementById(id)?.addEventListener("click", () => { if (is3D()) state.renderer.orient(id); });
  }
}

// ── Resolution-indexed citation communities ─────────────────────────────────
// One-time: wire the "Community resolution" dropdown (options are rebuilt per
// dataset in setupResolutionMetrics).
function initCommunityResolutionControl() {
  const sel = document.getElementById("community-resolution");
  if (!sel) return;
  sel.addEventListener("change", (e) => applyCommunityResolution(e.target.value));
}

// Per-dataset: fetch communities_by_resolution.json + resolution_metrics.json
// (both optional -- a dataset without community_quality_metrics.py output
// simply keeps the "community" grouping empty and hides the Metrics tab /
// resolution selector). On success, seeds state.groupData.community with the
// default resolution's legend (this must happen before buildLegends() /
// renderGroupLabels() in loadDataset) and renders the Metrics tab's charts.
async function setupResolutionMetrics(cfg) {
  state.communitiesByResolution = null;
  state.resolutionMetrics = null;
  state.communityResolution = null;
  state.groupData.community = {}; // safe default: no named communities

  const tab = document.getElementById("tab-metrics");
  const row = document.getElementById("community-resolution-row");
  const sel = document.getElementById("community-resolution");
  if (tab) tab.hidden = true;
  if (row) row.hidden = true;

  state.resolutionMetricsAfterCm = null;
  state.connectivityMetrics = null;
  state.communityKeywords = null;

  let commByRes = null, resMetrics = null, distributions = null;
  let resMetricsAfterCm = null, connectivityMetrics = null, communityKeywords = null;
  try {
    [commByRes, resMetrics, distributions, resMetricsAfterCm, connectivityMetrics, communityKeywords] = await Promise.all([
      fetch(`${cfg.dir}/communities_by_resolution.json`).then((r) => (r.ok ? r.json() : null)),
      fetch(`${sharedDir(cfg)}/resolution_metrics.json`).then((r) => (r.ok ? r.json() : null)),
      // Optional: every community's health metrics, including the ones too small
      // to appear in the legend. Absent => the per-community health views are
      // skipped but the whole-graph charts still render.
      fetch(`${sharedDir(cfg)}/community_distributions.json`).then((r) => (r.ok ? r.json() : null)),
      // Optional: the same whole-graph metrics after Connectivity-Modifier
      // remediation (a second "after CM" line), and the well-connectedness
      // diagnostic + CM before/after summary. Absent => those overlays/panels
      // are skipped, everything else renders unchanged.
      fetch(`${sharedDir(cfg)}/resolution_metrics_after_cm.json`).then((r) => (r.ok ? r.json() : null)),
      fetch(`${sharedDir(cfg)}/connectivity_metrics.json`).then((r) => (r.ok ? r.json() : null)),
      // Optional: per-community distinguishing keywords (bars in the Metrics
      // tab + detail panel). Absent => the legend's plain keyword list is used.
      fetch(`${sharedDir(cfg)}/community_keywords.json`).then((r) => (r.ok ? r.json() : null)),
    ]);
  } catch {
    commByRes = null;
    resMetrics = null;
    distributions = null;
    resMetricsAfterCm = null;
    connectivityMetrics = null;
    communityKeywords = null;
  }
  // The legend is the one required file: it carries every resolution the graph
  // has. The whole-graph metrics are optional (a graph without
  // community_quality_metrics.py output still gets the resolution dropdown).
  if (!commByRes || !Object.keys(commByRes.by_resolution || {}).length) return;

  state.communitiesByResolution = commByRes;
  state.resolutionMetrics = resMetrics;
  state.communityDistributions = distributions;
  state.resolutionMetricsAfterCm = resMetricsAfterCm;
  state.connectivityMetrics = connectivityMetrics;
  state.communityKeywords = communityKeywords;
  // Optional: communities and papers before/after the Connectivity Modifier per
  // resolution, in explicit size populations. Absent => no summary section.
  state.connectivitySummary = await fetch(`${sharedDir(cfg)}/connectivity_summary.json`)
    .then((r) => (r.ok ? r.json() : null)).catch(() => null);

  const resolutions = Object.keys(commByRes.by_resolution).sort((a, b) => parseFloat(a) - parseFloat(b));
  const defaultRes = commByRes.default_resolution && commByRes.by_resolution[commByRes.default_resolution]
    ? commByRes.default_resolution
    : resolutions[0];
  state.defaultCommunityResolution = defaultRes;

  if (sel) {
    sel.innerHTML = resolutions
      .map((r) => `<option value="${r}">${r} (${Object.keys(commByRes.by_resolution[r]).length.toLocaleString()} communities)</option>`)
      .join("");
    sel.value = defaultRes;
  }

  // Seed groupData directly (no need to rewrite per-node community/
  // community_color: build_website.py already baked those at this same
  // default resolution). applyCommunityResolution() handles later switches.
  state.communityResolution = defaultRes;
  state.groupData.community = communityLegend(defaultRes);
  recolourGroups("community"); // the papers come with the site's colours at this resolution
  updateWellConnectedRow();
  refreshResolutionOptions();
  // Switching views keeps the resolution the user picked, when this view has it.
  if (state.chosenResolution && state.chosenResolution !== defaultRes && commByRes.by_resolution[state.chosenResolution]) {
    applyCommunityResolution(state.chosenResolution);
  }

  if (row) row.hidden = false;
  if (tab) tab.hidden = !(resMetrics || communityKeywords);
  renderConnectivitySummary();
  renderResolutionMetricsPanel();
  renderCommunityHealthPanel();
  renderKeywordsSection();
}

// ── Well-connected papers (Connectivity Modifier) ──────────────────────────
// At each resolution the Connectivity Modifier keeps the papers that sit in a
// well-connected community; the "Well-connected papers only" control hides the
// rest. Resolutions the Modifier skipped have no mask, and every paper shows.
function wellConnectedMask(resolution) {
  const wc = state.wellConnected;
  if (!wc || resolution == null || !wc.resolutions[resolution]) return null;
  if (!state.wellConnectedMasks[resolution]) {
    const bytes = Uint8Array.from(atob(wc.resolutions[resolution]), (c) => c.charCodeAt(0));
    const mask = new Uint8Array(wc.n);
    for (let i = 0; i < wc.n; i++) mask[i] = (bytes[i >> 3] >> (i & 7)) & 1;
    state.wellConnectedMasks[resolution] = mask;
  }
  return state.wellConnectedMasks[resolution];
}

function activeWellConnectedMask() {
  return state.wellConnectedOnly ? wellConnectedMask(state.communityResolution) : null;
}

// True when the filter hides this paper (index i) at the current resolution.
function removedByModifier(i) {
  const mask = activeWellConnectedMask();
  return mask !== null && !mask[i];
}

// The community legend at a resolution: with the filter on, only communities
// that keep well-connected papers, sized by them.
function communityLegend(resolution) {
  const legend = state.communitiesByResolution?.by_resolution[resolution];
  if (!legend || !state.wellConnectedOnly || !wellConnectedMask(resolution)) return legend;
  const kept = {};
  for (const [cid, entry] of Object.entries(legend)) {
    const size = entry.well_connected_size;
    if (size == null || size > 0) kept[cid] = size == null ? entry : { ...entry, size, all_papers: entry.size };
  }
  return kept;
}

function updateWellConnectedRow() {
  const row = document.getElementById("well-connected-row");
  if (!row) return;
  row.hidden = !state.wellConnected;
  const note = document.getElementById("well-connected-note");
  if (!state.wellConnected || !note) return;
  const mask = wellConnectedMask(state.communityResolution);
  if (!mask) {
    note.textContent = "No Connectivity Modifier result at this resolution: all papers shown.";
    return;
  }
  let kept = 0;
  for (let i = 0; i < mask.length; i++) kept += mask[i];
  note.textContent = state.wellConnectedOnly
    ? `${kept.toLocaleString()} of ${mask.length.toLocaleString()} papers are in well-connected communities.`
    : `Showing all papers; ${(mask.length - kept).toLocaleString()} are outside well-connected communities.`;
}

function refreshResolutionOptions() {
  const sel = document.getElementById("community-resolution");
  if (!sel || !state.communitiesByResolution) return;
  for (const option of sel.options) {
    const legend = communityLegend(option.value) || {};
    option.textContent = `${option.value} (${Object.keys(legend).length.toLocaleString()} communities)`;
  }
}

function initWellConnectedControl() {
  const box = document.getElementById("well-connected-only");
  if (!box) return;
  box.checked = state.wellConnectedOnly;
  box.addEventListener("change", (e) => {
    state.wellConnectedOnly = e.target.checked;
    if (state.communityResolution != null) applyCommunityResolution(state.communityResolution);
  });
}

// Switch which resolution's Leiden/CPM communities colour the map: recomputes
// every node's `community`/`community_color`, swaps the legend data, and
// (unless called during initial setup) refreshes the map + open panels.
function applyCommunityResolution(resolution) {
  const commByRes = state.communitiesByResolution;
  if (!(commByRes && commByRes.by_resolution[resolution])) return;
  state.communityResolution = resolution;
  const legend = communityLegend(resolution);

  state.communityResolution = resolution;
  state.chosenResolution = resolution;
  for (const r of state.nodesData.nodes) {
    const cid = r.communities && r.communities[resolution] != null ? r.communities[resolution] : -1;
    r.community = cid;
    const entry = legend[String(cid)];
    r.community_color = entry ? entry.color : OUTLIER_COLOR_JS;
  }
  state.groupData.community = legend;
  recolourGroups("community");
  state.muted.community = new Set();
  // Bridges and top papers depend on the communities (bridgeData() also checks
  // the resolution; the well-connected filter changes which ones are named).
  state.bridges = null;
  state.topPapers = null;
  computeSnapshotGroupStats();
  updateWellConnectedRow();
  refreshResolutionOptions();

  const sel = document.getElementById("community-resolution");
  if (sel && sel.value !== resolution) sel.value = resolution;

  // Keep the Metrics tab's per-resolution views and the figure gallery in step
  // with the map.
  if (state.resolutionMetrics) {
    renderSelectedResolutionHealth();
    renderHealthSummaryStrip();
    renderResolutionMetricsPanel(); // moves the selected-resolution marker
  }
  renderConnectivitySummary();
  renderKeywordsSection();
  renderFiguresGallery();

  if (!state.renderer) return; // called before the graph exists (initial load)

  buildLegend("community");
  if (state.colorBy === "community" || state.colorBy === "integration") renderGroupLabels();
  // A community/integration detail panel showing the previous resolution's
  // data would now be stale -- safest to close it rather than show a mismatch.
  const detail = document.getElementById("detail");
  if (detail && !detail.hidden) {
    hideDetail();
    clearSelection();
  }
  state.renderer.refresh();
  scheduleRefilter();
}

// Mirrors OUTLIER_COLOR in build_website.py, for papers with no community at
// the newly-selected resolution.
const OUTLIER_COLOR_JS = "#cccccc";

// ── CSR helpers ───────────────────────────────────────────────────────────
function parseCSR(buf) {
  const headerView = new DataView(buf, 0, 4);
  const n = headerView.getUint32(0, true);
  const offsets = new Uint32Array(buf, 4, n + 1);
  const totalEdges = offsets[n];
  const targets = new Uint32Array(buf, 4 + (n + 1) * 4, totalEdges);
  return { n, offsets, targets };
}
function csrNeighbors(csr, idx) {
  return csr.targets.subarray(csr.offsets[idx], csr.offsets[idx + 1]);
}

// ── Bridge papers + top papers (rankings.js) ─────────────────────────────
// Highlight colours on the dark map: bridges gold, top papers white, so both can
// be on at once and still be told apart (and neither is a community colour).
const BRIDGE_COLOR = "#ffd76e";
const TOP_PAPER_COLOR = "#ffffff";
// Papers per group, as the build's TOP_PAPERS.
const TOP_PAPER_COUNT = 5;

// Every paper's id in grouping `key` (its community at the current resolution,
// or its topic), -1 for none.
function groupIds(key) {
  const field = groupingConfig(key).nodeField;
  const nodes = state.nodesData.nodes;
  const ids = new Int32Array(nodes.length);
  for (let i = 0; i < nodes.length; i++) {
    const gid = nodes[i][field];
    ids[i] = gid != null && gid >= 0 ? gid : -1;
  }
  return ids;
}

// Participation coefficients and bridge papers at the current community
// resolution, computed on first use. Null when the view has no communities:
// with every paper in a community of its own, every well-linked paper would
// look like a bridge.
function bridgeData() {
  const communities = citationGrouping();
  if (!communities || state.communityResolution == null || !state.outCSR) return null;
  if (state.bridges?.resolution !== state.communityResolution) {
    const participation = participationCoefficients(state.outCSR, state.inCSR, groupIds(communities.key));
    state.bridges = { resolution: state.communityResolution, ...participation, bridge: bridgePapers(participation) };
  }
  return state.bridges;
}

// The grouping whose top papers "Highlight top papers" marks: the one the map is
// coloured by, else (year, citations or integration colouring) the communities.
function topPaperGroupingKey() {
  if (groupingConfig(state.colorBy)) return state.colorBy;
  return (citationGrouping() || activeGroupings()[0]).key;
}

// The top papers of every named group of grouping `key` by the current ranking:
// { byGroup: Map(group id -> paper indices, best first), scores, set (of node
// keys) }. Cached per grouping, ranking and resolution; the cache is dropped
// whenever the groups change (view, resolution, well-connected filter).
function topPapersFor(key) {
  const cacheKey = `${key}|${state.topPaperRanking}|${state.communityResolution}`;
  state.topPapers ||= new Map();
  if (!state.topPapers.has(cacheKey)) {
    const nodes = state.nodesData.nodes;
    const groupOf = groupIds(key);
    const scores = rankingScores(state.topPaperRanking, nodes, state.inCSR, groupOf, state.nodesData.year_max);
    const named = new Set(Object.keys(state.groupData[key] || {}).map(Number));
    const byGroup = topPapersByGroup(scores, groupOf, named, TOP_PAPER_COUNT);
    // As in the build's lists, a paper without a title is dropped after ranking.
    const set = new Set();
    for (const [gid, list] of byGroup) {
      const titled = list.filter((i) => nodes[i].title);
      byGroup.set(gid, titled);
      for (const i of titled) set.add(String(i));
    }
    state.topPapers.set(cacheKey, { byGroup, scores, set });
  }
  return state.topPapers.get(cacheKey);
}

// The two "Rank top papers by" menus (control panel + group panel) show one
// shared ranking: set it, keep both menus on it, and redraw what depends on it.
function setTopPaperRanking(ranking) {
  if (!RANKINGS[ranking]) return;
  state.topPaperRanking = ranking;
  for (const id of ["top-papers-ranking", "detail-rank-by"]) {
    const menu = document.getElementById(id);
    if (menu) menu.value = ranking;
  }
  renderTopPapersList();
  if (state.highlightTopPapers) state.renderer.refresh();
}

function rankingOptionsHtml() {
  return Object.entries(RANKINGS)
    .map(([value, ranking]) => `<option value="${value}"${value === state.topPaperRanking ? " selected" : ""}>${escapeHtml(ranking.label)}</option>`)
    .join("");
}

// ── Index build (fast filtering) ──────────────────────────────────────────
function buildIndex() {
  const nodes = state.nodesData.nodes;
  const title = new Array(nodes.length);
  const authors = new Array(nodes.length);
  const journal = new Array(nodes.length);
  const doi = new Array(nodes.length);
  const keywords = new Array(nodes.length);
  const mesh = new Array(nodes.length);

  for (let i = 0; i < nodes.length; i++) {
    const r = nodes[i];
    title[i] = (r.title || "").toLowerCase();
    authors[i] = (r.authors || "").toLowerCase();
    journal[i] = (r.journal || "").toLowerCase();
    doi[i] = (r.doi || "").toLowerCase();
    keywords[i] = (r.keywords || "").toLowerCase();
    mesh[i] = (r.mesh || "").toLowerCase();
  }
  state.index = { title, authors, journal, doi, keywords, mesh };
  // The MeSH filter only makes sense when papers carry MeSH terms (a PubMed corpus).
  const meshInput = document.getElementById("filter-mesh");
  if (meshInput) meshInput.hidden = !mesh.some(Boolean);
}

// ── Graph build ───────────────────────────────────────────────────────────
function nodeRenderSize(rec) {
  const s = (rec.size || 1) * 0.55;
  return Math.max(0.6, Math.min(8, s));
}

function buildGraph() {
  // Reuse the same Graph instance (and its bound renderer) across dataset
  // switches; clearing drops all nodes and any edge layers.
  // multi:true so the overlay layers can coexist between the same pair of nodes:
  // a citation i→t may appear in the faint citation layer (__cite:) and/or the
  // intra-topic layer (__intra:) and still get a colored selection edge (__sel:)
  // on click. With multi:false the second add between an existing pair throws,
  // which aborted selectNode() before the paper panel opened.
  if (state.graph) state.graph.clear();
  else state.graph = new Graph({ type: "directed", multi: true });

  const nodes = state.nodesData.nodes;
  for (let i = 0; i < nodes.length; i++) {
    const r = nodes[i];
    const size = nodeRenderSize(r);
    const [x, y] = is3D() ? [r.x, r.y] : orient(r.x, r.y);
    state.graph.addNode(String(i), {
      x,
      y,
      ...(is3D() ? { z: r.z || 0 } : {}),
      size,
      color: nodeColor(r), // default color = first grouping
      label: "",
      _data: r,
      _baseSize: size,
    });
  }
}

// ── Renderers ─────────────────────────────────────────────────────────────
// 2D views draw with sigma; 3D views (views.json `dims: 3`) with renderer3d.js,
// which three.js comes with and which is only loaded when a 3D view opens. Both
// read the same graph through the same reducers, so the controls work on either.
function is3D() {
  return DATASETS[state.dataset]?.dims === 3;
}

function attachRenderer(renderer, container) {
  initGroupLabels(renderer);
  initHover(renderer, container);
  initSelection(renderer);
}

async function useRenderer(threeD) {
  const sigmaContainer = document.getElementById("sigma-container");
  const threeContainer = document.getElementById("three-container");
  if (threeD) {
    if (!state.renderer3d) {
      const { Renderer3D } = await import("./renderer3d.js?v=5");
      state.renderer3d = new Renderer3D(state.graph, threeContainer, { nodeReducer, edgeReducer });
      attachRenderer(state.renderer3d, threeContainer);
    }
    state.renderer3d.invalidateLayout(); // the graph was rebuilt for this view
    document.getElementById("auto-rotate")?.setAttribute("aria-pressed", String(state.renderer3d.autoRotate));
    state.renderer3d.setVisible(true);
    sigmaContainer.hidden = true;
    state.renderer = state.renderer3d;
  } else {
    if (!state.sigma) {
      initSigma();
      attachRenderer(state.sigma, sigmaContainer);
      state.density?.attach(state.sigma);
    }
    if (state.renderer3d) state.renderer3d.setVisible(false);
    sigmaContainer.hidden = false;
    state.renderer = state.sigma;
    state.sigma.resize();
  }
  // Controls only one kind of view has.
  for (const el of document.querySelectorAll("[data-view-3d]")) el.hidden = !threeD;
  for (const el of document.querySelectorAll("[data-view-2d]")) el.hidden = threeD;
  state.density?.update();
}

// ── Sigma setup ───────────────────────────────────────────────────────────
function initSigma() {
  const container = document.getElementById("sigma-container");
  state.sigma = state.renderer = new Sigma(state.graph, container, {
    allowInvalidContainer: true,
    renderEdgeLabels: false,
    enableEdgeEvents: false,
    defaultEdgeColor: "#5a667a",
    labelDensity: 0.02,
    labelGridCellSize: 120,
    labelRenderedSizeThreshold: 14,
    labelColor: { color: "#e6e9ef" },
    labelFont: '-apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif',
    minCameraRatio: 0.03,
    maxCameraRatio: 30,
    edgeProgramClasses: { fast: EdgeFastProgram },
    nodeReducer,
    edgeReducer,
  });
}

function nodeColor(r) {
  if (state.colorBy === "year") return r.year != null ? yearColor(r.year) : "#888";
  if (state.colorBy === "indegree") return degreeColor(r.indegree || 0);
  if (state.colorBy === "integration") return integrationColor(r);
  const g = groupingConfig(state.colorBy);
  return g ? r[g.colorField] || "#888" : "#888";
}

// True if r is muted by either grouping. A named group is muted by its id; an
// ungrouped paper (no entry in the grouping's data) is muted by NONE_ID.
function groupMutes(key, r) {
  const g = grouping(key);
  const id = r[g.nodeField];
  return g.data[String(id)] ? g.muted.has(id) : g.muted.has(NONE_ID);
}
function nodeHiddenByMute(r) {
  for (const g of activeGroupings()) {
    if (groupMutes(g.key, r)) return true;
  }
  return false;
}

function nodeReducer(node, attrs) {
  const a = Object.assign({}, attrs);
  const r = a._data;

  // Active time snapshot: hide papers not in it (published after the cutoff).
  if (state.snapshot && !state.snapshot.visible.has(node)) {
    a.hidden = true;
    return a;
  }
  // The text filters and the year range, unless the Filters switch (F, Space)
  // has them off. The papers they leave out are hidden, or drawn faded under the
  // density layer's "Show all papers under the heat".
  const filtering = filtersActive();
  let leftOut = false;
  if (filtering && state.filteredSet && !state.filteredSet.has(node)) leftOut = true;
  if (filtering && r.year != null && (r.year < state.yearMin || r.year > state.yearMax)) leftOut = true;
  if (leftOut && !state.density?.showsAll()) {
    a.hidden = true;
    return a;
  }
  // Two independent, stacking mutes (named groups + the ungrouped bucket).
  if (nodeHiddenByMute(r)) {
    a.hidden = true;
    return a;
  }
  if (removedByModifier(parseInt(node, 10))) {
    a.hidden = true;
    return a;
  }

  a.color = nodeColor(r);
  if (leftOut) {
    a.color = fadedColor(a.color);
    a.size = a._baseSize * 0.7;
    a.zIndex = 0;
    a.label = "";
    return a;
  }

  if (state.highlightBridges && bridgeData()?.bridge[parseInt(node, 10)]) {
    a.color = BRIDGE_COLOR;
    a.size = a._baseSize * 1.6;
    a.zIndex = 3;
  }
  // Drawn over the bridge highlight: the few papers that are both show as top papers.
  if (state.highlightTopPapers && topPapersFor(topPaperGroupingKey()).set.has(node)) {
    a.color = TOP_PAPER_COLOR;
    a.size = a._baseSize * 1.6;
    a.zIndex = 3;
  }

  // Intra-topic islands overlay. Genuine islands (non-main components with >1
  // paper) often overlap the main body in semantic space, so they're always
  // enlarged + raised to pop. Coloring depends on the active mode: when coloring
  // by the semantic grouping all of a topic's papers share one base color, so we
  // apply the island palette to tell components apart (main body = topic color,
  // islands = palette, isolated / non-topic de-emphasized). In any other mode
  // (community / year / citations) the chosen coloring is left intact — islands
  // still stand out by size — so you can e.g. see which community each belongs to.
  if (state.showIntraTopic && state.topicComponents) {
    const i = parseInt(node, 10);
    const tc = state.topicComponents;
    const sem = semanticGrouping();
    if (sem && state.colorBy === sem.key) {
      a.color = intraTopicColor(i, r);
    }
    if (tc.compRank[i] >= 1 && tc.compSizeOf[i] >= 2) {
      a.size = a._baseSize * 1.9;
      a.zIndex = 3;
    }
  }

  if (state.selectedNode !== null) {
    if (node === state.selectedNode) {
      a.size = a._baseSize * 1.6;
      a.zIndex = 4;
      a.label = r.title;
    } else if (state.neighborSet.has(node)) {
      a.zIndex = 3;
    } else {
      a.color = "#2a3140";
      a.size = a._baseSize * 0.5;
      a.zIndex = 0;
      a.label = "";
    }
  }

  if (state.hoveredNode === node) {
    a.size = a._baseSize * 1.4;
    a.zIndex = 5;
  }
  a.size *= state.dotScale; // the Dot size slider
  return a;
}

function edgeReducer(edge, attrs) {
  // Static citation layer is hidden unless the global toggle is on.
  if (edge.startsWith("__cite:")) {
    if (!state.showEdges) return { ...attrs, hidden: true };
    // Coloured by the citing paper, like the PNG export's edges.
    const source = state.nodesData.nodes[parseInt(edge.slice(7), 10)];
    return { ...attrs, ...citationEdgeStyle(nodeColor(source)) };
  } else if (edge.startsWith("__intra:")) {
    if (!state.showIntraTopic) return { ...attrs, hidden: true };
  }
  return attrs;
}

// A citation's colour and line, from the citing paper's colour and the Edge
// opacity and Edge thickness sliders. Cached per colour (cleared when a slider or
// the view changes) as the reducer runs for every citation on each redraw.
//
// The 2D map (sigma 2.4) blends edges as premultiplied colours (gl.ONE,
// gl.ONE_MINUS_SRC_ALPHA), so the colour is multiplied by its opacity here;
// otherwise every edge adds its full colour and the overlaps turn white. Sigma
// draws its edges at least 1.7 pixels wide, so thinner edges are its one-pixel
// lines ("fast") made fainter in proportion. The 3D viewer blends ordinary
// colours and draws one-pixel lines.
const citationEdgeStyles = new Map();
const SIGMA_MIN_EDGE_WIDTH = 1.7;
function citationEdgeStyle(color) {
  let style = citationEdgeStyles.get(color);
  if (!style) {
    const rgb = parseColor(color);
    if (is3D()) {
      style = { color: `rgba(${rgb.join(",")},${state.edgeOpacity})` };
    } else {
      const thin = state.edgeWidth < SIGMA_MIN_EDGE_WIDTH;
      const alpha = state.edgeOpacity * (thin ? Math.min(1, state.edgeWidth) : 1);
      const premultiplied = rgb.map((v) => Math.round(v * alpha));
      style = thin
        ? { type: "fast", color: `rgba(${premultiplied.join(",")},${alpha})` }
        : { size: state.edgeWidth, color: `rgba(${premultiplied.join(",")},${alpha})` };
    }
    citationEdgeStyles.set(color, style);
  }
  return style;
}

// ── Color modes ───────────────────────────────────────────────────────────
const YEAR_RAMP = [
  [68, 1, 84],
  [59, 82, 139],
  [33, 145, 140],
  [94, 201, 98],
  [253, 231, 37],
];

function yearColor(year) {
  const t =
    (year - state.nodesData.year_min) /
    Math.max(1, state.nodesData.year_max - state.nodesData.year_min);
  return rampColor(YEAR_RAMP, clamp01(t));
}
function degreeColor(d) {
  const t = Math.log10(d + 1) / Math.log10(1000);
  return rampColor(YEAR_RAMP, clamp01(t));
}
function rampColor(ramp, t) {
  const x = t * (ramp.length - 1);
  const i = Math.floor(x);
  const frac = x - i;
  const a = ramp[i];
  const b = ramp[Math.min(i + 1, ramp.length - 1)];
  const r = Math.round(a[0] + (b[0] - a[0]) * frac);
  const g = Math.round(a[1] + (b[1] - a[1]) * frac);
  const bl = Math.round(a[2] + (b[2] - a[2]) * frac);
  return `rgb(${r},${g},${bl})`;
}
function clamp01(x) {
  return Math.max(0, Math.min(1, x));
}

// ── Floating group labels (switch with the active grouping) ────────────────
// Dynamic mode: with so many topics, showing every label clutters the map.
// We show the largest groups when zoomed out and progressively reveal smaller
// ones as you zoom in, plus always reveal the label of the hovered/selected
// node's group. "Always" mode shows them all.
const LABEL_RATIO_ALL = 0.12; // camera ratio at/below which all labels show
const LABEL_RATIO_FEW = 1.2; // ratio at/above which only the base set shows
const LABEL_BASE_COUNT = 5; // labels always shown when fully zoomed out
const LABEL_GAP = 4; // px kept clear around each label in dynamic mode
// In a time snapshot, only label a topic/community that has at least this many
// papers in that year — keeps early-year maps from being labelled for groups
// that barely exist yet.
const MIN_SNAPSHOT_LABEL = 10;
// ForceAtlas snapshots carry their own per-node sizes from the Gephi export
// (the `size` node attribute, ~8–30, proportional to citation degree that year).
// This factor maps those raw Gephi sizes into the renderer's size units; tune for
// dot density.
const SNAPSHOT_SIZE_SCALE = 0.22;
function snapshotRenderSize(gephiSize) {
  return Math.max(0.6, Math.min(9, (gephiSize || 1) * SNAPSHOT_SIZE_SCALE));
}

function initGroupLabels(renderer) {
  // Reposition + decide visibility for the active labels, every frame.
  renderer.on("afterRender", () => { if (renderer === state.renderer) positionLabels(); });
}

function positionLabels() {
  if (!state.activeLabelData) return;

  const visible = visibleLabelIds();
  const { width, height } = state.renderer.getDimensions();
  const margin = 40;

  // When a time snapshot is active, labels follow that snapshot's centroids; a
  // group with no papers in the snapshot has no centroid and is hidden. We also
  // only label groups with a meaningful presence in the snapshot year, so early
  // years aren't cluttered with labels for groups of a handful of papers.
  const snapCentroids = state.snapshot ? state.snapshot.centroids[state.colorBy] : null;
  const snapCounts = state.snapshot ? state.snapshot.counts[state.colorBy] : null;
  const labelGrouping = grouping(state.colorBy);

  // Dynamic mode never lets labels overlap: they are placed largest group first
  // (the hovered / selected node's group ahead of all), and a label that would
  // cover one already placed is skipped. Zooming in spreads the groups apart, so
  // more labels fit. "Always visible" shows every label regardless.
  const avoidOverlap = state.labelMode !== "always";
  const placed = [];
  const priority = [activeGroupOf(state.hoveredNode), activeGroupOf(state.selectedNode)]
    .filter((gid) => gid != null && state.activeLabelEls[gid]);
  const order = [...new Set([...priority, ...state.activeLabelOrder])];

  for (const gid of order) {
    const el = state.activeLabelEls[gid];
    if (!visible.has(gid)) {
      el.style.display = "none";
      continue;
    }
    if (snapCounts && (snapCounts[gid] || 0) < MIN_SNAPSHOT_LABEL) {
      el.style.display = "none";
      continue;
    }
    // A community hidden in the legend takes its label with it.
    if (labelGrouping && labelGrouping.muted.has(parseInt(gid, 10))) {
      el.style.display = "none";
      continue;
    }
    const c = state.activeLabelData[gid];
    const raw = snapCentroids ? snapCentroids[gid] : c.centroid;
    if (!raw) {
      el.style.display = "none";
      continue;
    }
    let pt;
    if (is3D()) {
      pt = state.renderer.graphToViewport({ x: raw[0], y: raw[1], z: raw[2] || 0 });
    } else {
      const [cx, cy] = orient(raw[0], raw[1]);
      pt = state.renderer.graphToViewport({ x: cx, y: cy });
    }
    // Cull labels whose centroid is well outside the viewport.
    if (pt.x < -margin || pt.y < -margin || pt.x > width + margin || pt.y > height + margin) {
      el.style.display = "none";
      continue;
    }
    el.style.display = "";
    if (avoidOverlap) {
      // A label's size never changes, so measure it once.
      if (el._width == null) {
        el._width = el.offsetWidth;
        el._height = el.offsetHeight;
      }
      const box = {
        left: pt.x - el._width / 2 - LABEL_GAP,
        right: pt.x + el._width / 2 + LABEL_GAP,
        top: pt.y - el._height / 2 - LABEL_GAP,
        bottom: pt.y + el._height / 2 + LABEL_GAP,
      };
      if (placed.some((b) => box.left < b.right && box.right > b.left && box.top < b.bottom && box.bottom > b.top)) {
        el.style.display = "none";
        continue;
      }
      placed.push(box);
    }
    el.style.transform = `translate(-50%, -50%) translate(${pt.x}px, ${pt.y}px)`;
  }
}

function visibleLabelIds() {
  const order = state.activeLabelOrder;
  if (state.labelMode === "always") return new Set(order);

  const ratio = state.renderer.getCamera().getState().ratio;
  const f = clamp01((LABEL_RATIO_FEW - ratio) / (LABEL_RATIO_FEW - LABEL_RATIO_ALL));
  const count = Math.round(LABEL_BASE_COUNT + f * (order.length - LABEL_BASE_COUNT));
  const visible = new Set(order.slice(0, Math.max(LABEL_BASE_COUNT, count)));

  // Always reveal the group of the hovered/selected node (placed first, so it is
  // never the one skipped for overlapping).
  for (const gid of [activeGroupOf(state.hoveredNode), activeGroupOf(state.selectedNode)]) {
    if (gid != null && state.activeLabelData[gid]) visible.add(gid);
  }
  return visible;
}

function activeGroupOf(nodeId) {
  if (nodeId == null) return null;
  const g = groupingConfig(state.colorBy);
  if (!g) return null;
  const r = state.nodesData.nodes[parseInt(nodeId, 10)];
  if (!r) return null;
  return String(r[g.nodeField]);
}

function renderGroupLabels() {
  // The diverging integration scale needs an on-map key; other modes don't.
  const scale = document.getElementById("integration-scale");
  if (scale) scale.hidden = state.colorBy !== "integration";

  const container = document.getElementById("cluster-labels");
  container.innerHTML = "";
  state.activeLabelEls = {};
  state.activeLabelData = null;
  state.activeLabelOrder = [];

  // Continuous color modes (year / citations) have no group labels.
  const g = grouping(state.colorBy);
  if (!g) {
    state.renderer.refresh();
    return;
  }

  state.activeLabelData = g.data;
  state.activeLabelOrder = Object.keys(g.data).sort((a, b) => g.data[b].size - g.data[a].size);
  for (const gid of state.activeLabelOrder) {
    const c = g.data[gid];
    const el = document.createElement("div");
    el.className = "cluster-label";
    el.innerHTML = `<span class="swatch" style="background:${c.color}"></span>${escapeHtml(c.name)}`;
    el.addEventListener("click", (e) => {
      showGroupDetail(g.key, gid);
      e.stopPropagation();
    });
    container.appendChild(el);
    state.activeLabelEls[gid] = el;
  }
  state.renderer.refresh();
}

// ── Hover tooltip ─────────────────────────────────────────────────────────
// Shared by node hover (below) and the Metrics-tab chart crosshairs.
function showTooltip(html) {
  const tt = document.getElementById("tooltip");
  tt.innerHTML = html;
  tt.hidden = false;
}
function hideTooltipEl() {
  document.getElementById("tooltip").hidden = true;
}
function positionTooltipAt(e) {
  const tt = document.getElementById("tooltip");
  if (tt.hidden) return;
  const pad = 14;
  let x = e.clientX + pad;
  let y = e.clientY + pad;
  const r = tt.getBoundingClientRect();
  if (x + r.width > window.innerWidth) x = e.clientX - r.width - pad;
  if (y + r.height > window.innerHeight) y = e.clientY - r.height - pad;
  tt.style.left = x + "px";
  tt.style.top = y + "px";
}

function initHover(renderer, container) {
  renderer.on("enterNode", ({ node }) => {
    state.colourSampler?.hover(displayedColour(node));
    state.hoveredNode = node;
    const r = state.graph.getNodeAttribute(node, "_data");
    const auths = (r.authors || "").split("|");
    const shown = auths.slice(0, 3).join(", ");
    const more = auths.length > 3 ? " et al." : "";
    showTooltip(
      `<strong>${escapeHtml(r.title)}</strong>` +
      `<div class="tt-meta">${r.year ?? ""}${r.year ? " &middot; " : ""}${escapeHtml(shown)}${more}</div>`
    );
    state.renderer.refresh();
  });

  renderer.on("leaveNode", () => {
    state.colourSampler?.leave();
    state.hoveredNode = null;
    hideTooltipEl();
    state.renderer.refresh();
  });

  container.addEventListener("mousemove", positionTooltipAt);
}

// ── Selection (click → draw incident edges + open detail) ────────────────
function initSelection(renderer) {
  renderer.on("clickNode", ({ node }) => {
    if (state.colourSampler) return state.colourSampler.take(displayedColour(node)); // the colour picker's eyedropper
    selectNode(parseInt(node, 10));
  });
  renderer.on("clickStage", () => {
    if (state.colourSampler) return;
    clearSelection();
    hideDetail();
  });
}

function selectNode(idx) {
  clearSelectionEdges();
  state.selectedNode = String(idx);
  const nset = new Set();
  nset.add(state.selectedNode);

  for (const t of csrNeighbors(state.outCSR, idx)) {
    const tid = String(t);
    nset.add(tid);
    const k = `__sel:${idx}->${t}`;
    if (!state.graph.hasEdge(k))
      state.graph.addDirectedEdgeWithKey(k, String(idx), tid, { color: "rgba(78,161,255,0.55)", size: 0.7 });
  }
  for (const s of csrNeighbors(state.inCSR, idx)) {
    const sid = String(s);
    nset.add(sid);
    const k = `__sel:${s}->${idx}`;
    if (!state.graph.hasEdge(k))
      state.graph.addDirectedEdgeWithKey(k, sid, String(idx), { color: "rgba(255,158,78,0.45)", size: 0.6 });
  }
  state.neighborSet = nset;
  state.renderer.refresh();
  showPaperDetail(idx);
}

function clearSelectionEdges() {
  const toRemove = [];
  state.graph.forEachEdge((edge) => {
    if (edge.startsWith("__sel:")) toRemove.push(edge);
  });
  for (const e of toRemove) state.graph.dropEdge(e);
}

function clearSelection() {
  clearSelectionEdges();
  state.selectedNode = null;
  state.neighborSet = new Set();
  state.renderer.refresh();
}

// ── Citation edge layer (global toggle) ────────────────────────────────────
function buildCitationLayer() {
  if (state._citeLayerBuilt) return;
  const n = state.outCSR.n;
  for (let i = 0; i < n; i++) {
    const outs = csrNeighbors(state.outCSR, i);
    for (const t of outs) {
      const k = `__cite:${i}->${t}`;
      if (!state.graph.hasEdge(k))
        state.graph.addDirectedEdgeWithKey(k, String(i), String(t), {
          color: "rgba(120,130,150,0.16)",
          size: 0.25,
        });
    }
  }
  state._citeLayerBuilt = true;
}

// ── Intra-topic citation islands ────────────────────────────────────────────
// For each *named* topic (the dataset's semantic grouping), find the connected
// components of the citation subgraph induced on that topic's papers (citations
// treated as undirected, only edges with both endpoints in the topic). >1
// multi-paper component means papers that share a topic but never cite one
// another — disconnected citation communities. Cheap to do at runtime
// (O(nodes + edges)); recomputed when the dataset changes.
const ISLAND_PALETTE = ["#ff5d5d", "#ffb14e", "#fa3e7a", "#9d4edd", "#3ad1ff", "#7cff6b"];

function computeTopicComponents() {
  state.topicComponents = null;
  const sg = semanticGrouping();
  if (!sg) return; // dataset has no semantic grouping → nothing to do
  const field = sg.nodeField;
  const data = sg.data;
  const nodes = state.nodesData.nodes;
  const n = nodes.length;

  // Members of each named topic (skip the unnamed / -1 bucket).
  const members = new Map();
  for (let i = 0; i < n; i++) {
    const t = nodes[i][field];
    if (!data[String(t)]) continue;
    if (!members.has(t)) members.set(t, []);
    members.get(t).push(i);
  }

  const compRank = new Int16Array(n).fill(-1); // rank of node's component (0 = largest)
  const compSizeOf = new Int32Array(n); // size of the node's own component
  const visited = new Uint8Array(n);

  for (const [, idxs] of members) {
    const inTopic = new Set(idxs);
    const comps = [];
    for (const start of idxs) {
      if (visited[start]) continue;
      visited[start] = 1;
      const stack = [start];
      const comp = [];
      while (stack.length) {
        const u = stack.pop();
        comp.push(u);
        for (const v of csrNeighbors(state.outCSR, u)) {
          if (inTopic.has(v) && !visited[v]) { visited[v] = 1; stack.push(v); }
        }
        for (const v of csrNeighbors(state.inCSR, u)) {
          if (inTopic.has(v) && !visited[v]) { visited[v] = 1; stack.push(v); }
        }
      }
      comps.push(comp);
    }
    comps.sort((a, b) => b.length - a.length);
    comps.forEach((comp, rank) => {
      for (const i of comp) { compRank[i] = rank; compSizeOf[i] = comp.length; }
    });
  }

  state.topicComponents = { compRank, compSizeOf };
}

// Color for the intra-topic view: the main citation body keeps the topic color,
// genuine multi-paper islands get vivid palette colors, and isolated singletons
// (papers with no intra-topic citation at all) are de-emphasized.
function intraTopicColor(i, r) {
  const tc = state.topicComponents;
  const rank = tc.compRank[i];
  if (rank < 0) return "#3a4150"; // not in a named topic
  const sg = semanticGrouping();
  if (rank === 0) return (sg && r[sg.colorField]) || "#888"; // largest component = the topic's main body
  if (tc.compSizeOf[i] < 2) return "#5a6170"; // lone disconnected paper
  return ISLAND_PALETTE[(rank - 1) % ISLAND_PALETTE.length];
}

function buildIntraTopicLayer() {
  if (state._intraLayerBuilt) return;
  const sg = semanticGrouping();
  if (!sg) return;
  const field = sg.nodeField;
  const data = sg.data;
  const nodes = state.nodesData.nodes;
  const n = state.outCSR.n;
  for (let i = 0; i < n; i++) {
    const ti = nodes[i][field];
    if (!data[String(ti)]) continue;
    for (const t of csrNeighbors(state.outCSR, i)) {
      if (nodes[t][field] !== ti) continue; // same named topic only
      const k = `__intra:${i}->${t}`;
      if (!state.graph.hasEdge(k))
        state.graph.addDirectedEdgeWithKey(k, String(i), String(t), {
          color: "rgba(150,160,180,0.30)",
          size: 0.4,
        });
    }
  }
  state._intraLayerBuilt = true;
}

// ── Community integration (color mode + detail readout) ─────────────────────
// For the dataset's Leiden citation-community grouping, how much each
// community cites outside itself, at the currently selected resolution.
// Sourced directly from community_quality_metrics.py's backend-computed,
// DIRECTED, per-resolution metrics (conductance + its outward/inward
// decomposition) via state.groupData.community[cid].quality and
// state.resolutionMetrics -- no runtime graph traversal needed.
// Coral (self-contained) → slate → teal (integrated), diverging around the
// resolution's median conductance.
const INTEG_RAMP = [[216, 90, 48], [90, 102, 122], [29, 158, 117]];

// The whole-graph metrics row for the currently selected resolution (from
// resolution_metrics.json), or null if unavailable.
function currentResolutionMetrics() {
  const rm = state.resolutionMetrics;
  if (!rm || state.communityResolution == null) return null;
  return rm.resolutions.find((r) => String(r.resolution) === String(state.communityResolution)) || null;
}

// Conductance the diverging Integration scale is centered on. Deliberately the
// median over SUBSTANTIVE communities: a median over all communities is 1.0 at
// almost every resolution (a singleton's every incident edge is a boundary edge,
// and singletons are the majority), which pinned the whole ramp to its coral
// half and made every community report as "more self-contained than most".
// The communities coloured on the map are the substantive ones anyway.
function centerConductance(rm) {
  return rm.conductance_median_over_substantive_communities
    ?? rm.conductance_median_over_communities_with_at_least_2_nodes;
}

// Diverging color for a paper by its community's conductance, centered on the
// current resolution's median so the map reads as relatively self-contained
// (coral) vs integrated (teal).
function integrationColor(r) {
  const cg = citationGrouping();
  const rm = currentResolutionMetrics();
  if (!cg || !rm) return "#888";
  const entry = state.groupData.community[String(r[cg.nodeField])];
  const q = entry && entry.quality;
  if (!q) return "#3a4150"; // ungrouped, or too small/unnamed to have quality data
  const mid = centerConductance(rm);
  const t = q.conductance <= mid
    ? (mid > 0 ? 0.5 * (q.conductance / mid) : 0)
    : (mid < 1 ? 0.5 + 0.5 * (q.conductance - mid) / (1 - mid) : 1);
  return rampColor(INTEG_RAMP, clamp01(t));
}

// Detail-panel block for a citation community: its true (full-network),
// directed conductance at the current resolution, vs the field as a whole.
function integrationBlock(c) {
  const rm = currentResolutionMetrics();
  const q = c.quality;
  if (!q || !rm) return "";
  const conductances = Object.values(state.groupData.community)
    .map((x) => x.quality && x.quality.conductance)
    .filter((x) => x != null)
    .sort((a, b) => a - b);
  const rank = conductances.indexOf(q.conductance) + 1;
  const verdict = q.conductance <= centerConductance(rm) ? "more self-contained than most" : "more integrated than most";
  const pct = (x) => `${Math.round((x || 0) * 100)}%`;
  const trueSizeNote = c.true_size
    ? ` (${c.true_size.toLocaleString()} papers in the full network; this map plots a subset)`
    : "";
  return `
    <h3 title="How much this community cites beyond itself, from the directed citation graph, at the selected resolution.">Integration</h3>
    <p class="meta">This community is <strong>${verdict}</strong> at resolution
       ${escapeHtml(String(state.communityResolution))} (ranked #${rank} of ${conductances.length}
       by conductance)${trueSizeNote}.</p>
    <div class="cmx-stats">
      <span title="Conductance: share of this community's directed citation links crossing its boundary (min(volume, 2M-volume) normalization). Lower = more insular.">Conductance: <strong>${q.conductance.toFixed(2)}</strong></span>
      <span title="Of this community's own outgoing citations, the share leaving the community (citing outside literature).">Cites out: <strong>${pct(q.conductance_out)}</strong></span>
      <span title="Of citations landing on this community, the share arriving from outside it.">Cited from outside: <strong>${pct(q.conductance_in)}</strong></span>
      <span title="Internal citation density: share of this community's own possible directed links that are realized.">Internal density: <strong>${(q.internal_edge_density * 100).toFixed(1)}%</strong></span>
    </div>
    <p class="meta">Field-wide at this resolution: modularity <strong>${rm.modularity.toFixed(2)}</strong>;
       ${pct(rm.intra_community_edge_fraction)} of all citations stay within a community across
       <strong>${rm.number_of_communities.toLocaleString()}</strong> communities.</p>
  `;
}

// ── Detail panel ──────────────────────────────────────────────────────────
// A paper's "|"-separated terms as one line, or nothing when it has none.
function termList(label, value) {
  const terms = (value || "").split("|").map((t) => t.trim()).filter(Boolean);
  return terms.length
    ? `<div class="meta"><strong>${escapeHtml(label)}:</strong> ${escapeHtml(terms.join("; "))}</div>`
    : "";
}

function showPaperDetail(idx) {
  const r = state.nodesData.nodes[idx];
  state.detailGroup = null;
  const auths = (r.authors || "").split("|").join(", ");
  const doiHtml = r.doi
    ? `<a href="https://doi.org/${encodeURIComponent(r.doi)}" target="_blank" rel="noopener">Open DOI</a>`
    : "";
  // One tag per grouping the paper belongs to. Each tag is clickable and opens
  // that group's (cluster/topic/community) detail panel.
  const groupTags = activeGroupings()
    .map((g) => {
      const gid = String(r[g.nodeField]);
      const c = state.groupData[g.key][gid];
      return c
        ? `<button type="button" class="cluster-tag cluster-tag-btn" data-group-key="${escapeHtml(g.key)}" data-group-id="${escapeHtml(gid)}" title="Show ${escapeHtml(g.label.toLowerCase())}: ${escapeHtml(c.name)}" style="background:${c.color};color:#0e1116">${escapeHtml(c.name)}</button>`
        : "";
    })
    .join(" ");
  // Its participation coefficient at the current resolution (rankings.js).
  const bridges = bridgeData();
  const bridgeBadge = bridges?.bridge[idx]
    ? `<span class="cluster-tag" style="background:${BRIDGE_COLOR};color:#0e1116" title="One of the ${BRIDGE_COUNT} papers whose links reach across communities the most (participation coefficient × ln(links), at least ${BRIDGE_MIN_LINKS} links)">Bridge paper</span>`
    : "";
  const participationHtml = bridges && bridges.links[idx]
    ? `<div class="meta">Participation coefficient ${bridges.coefficient[idx].toFixed(2)} &middot; links reach ${bridges.communitiesReached[idx]} ${bridges.communitiesReached[idx] === 1 ? "community" : "communities"}</div>`
    : "";

  const numOut = state.outCSR.offsets[idx + 1] - state.outCSR.offsets[idx];
  const numIn = state.inCSR.offsets[idx + 1] - state.inCSR.offsets[idx];

  document.getElementById("detail-body").innerHTML = `
    ${groupTags} ${bridgeBadge}
    <h2>${escapeHtml(r.title)}</h2>
    <div class="meta">${escapeHtml(auths)}</div>
    <div class="meta">${r.year ?? ""}${r.journal ? " &middot; " + escapeHtml(r.journal) : ""}</div>
    <div class="meta">${r.indegree || 0} citations &middot; cites ${numOut} &middot; cited by ${numIn}</div>
    ${participationHtml}
    ${termList("Keywords", r.keywords)}
    ${termList("MeSH terms", r.mesh)}
    <div class="actions">
      ${doiHtml}
      <button id="frame-node">Center on paper</button>
    </div>
    <h3>Abstract</h3>
    <div class="abstract" id="abstract-slot">Loading...</div>
  `;
  document.getElementById("detail").hidden = false;
  document.getElementById("frame-node").addEventListener("click", () => frameNode(idx));
  for (const btn of document.querySelectorAll("#detail-body .cluster-tag-btn")) {
    btn.addEventListener("click", () =>
      showGroupDetail(btn.dataset.groupKey, btn.dataset.groupId));
  }

  loadAbstract(r.id).then((abs) => {
    const slot = document.getElementById("abstract-slot");
    if (slot) slot.textContent = abs || "(no abstract on file)";
  });
}

// Per-topic citation-community composition & connectivity (gemini clusters only;
// produced by topic_community_analysis.py, merged into clusters.json). Shows how
// many citation communities a topic spans and how internally well-connected it is.
function communityMetricsBlock(m) {
  if (!m) return "";
  const pct = (x) => `${Math.round((x || 0) * 100)}%`;
  // Resolve each community's colour from the active "community" grouping, so the
  // breakdown bar matches the colours used when colouring the map by community.
  const commData = state.groupData.community || {};
  const colorOf = (cid) => (commData[String(cid)] && commData[String(cid)].color) || "#888";

  const segments = (m.community_breakdown || [])
    .map((b) => `<span class="cmx-seg" style="width:${(b.share * 100).toFixed(1)}%;background:${colorOf(b.community)}" title="${escapeHtml(b.name)} — ${pct(b.share)} (${b.count})"></span>`)
    .join("");
  const remainder = 1 - (m.community_breakdown || []).reduce((s, b) => s + b.share, 0);
  const tail = remainder > 0.001
    ? `<span class="cmx-seg" style="width:${(remainder * 100).toFixed(1)}%;background:#3a4150" title="Other communities — ${pct(remainder)}"></span>`
    : "";

  const legend = (m.community_breakdown || [])
    .map((b) => `<li><span class="swatch" style="background:${colorOf(b.community)}"></span>${escapeHtml(b.name)}<span class="cmx-share">${pct(b.share)}</span></li>`)
    .join("");

  // One-line plain-language summary of the two axes (spread × connectedness).
  const single = m.dominant_share >= 0.85;
  const spread = single
    ? "is essentially one citation community"
    : `spans ${m.n_communities} citation communities (~${m.effective_n_communities} effective)`;
  const cohesion = m.internal_edge_ratio >= 0.45 ? "well connected"
    : m.internal_edge_ratio >= 0.25 ? "moderately connected" : "loosely connected";

  // Do the topic's communities cite each other? Only meaningful when the topic
  // actually spans more than one community (integration is null otherwise).
  const integ = m.community_integration;
  const hasInteg = !single && integ != null;
  const integWord = integ >= 0.5 ? "well integrated"
    : integ >= 0.25 ? "partly integrated" : "largely separate";
  const integSentence = hasInteg
    ? ` Its communities are <strong>${integWord}</strong> — ${pct(m.cross_community_edge_ratio)} of within-topic citations bridge communities.`
    : "";
  const integStat = hasInteg
    ? `<span title="Among citations that stay inside the topic, the share linking two different communities — i.e. how much the topic's communities cite each other. The ×chance figure normalizes by random mixing: 1.0 = as mixed as chance, near 0 = siloed.">Cross-community links: <strong>${pct(m.cross_community_edge_ratio)}</strong> (${integ.toFixed(2)}× chance)</span>`
    : "";

  // Recommender: pairs of communities that share this topic but barely cite each
  // other — i.e. likely-relevant literatures that aren't aware of one another.
  const pairs = m.disconnected_pairs || [];
  const gapItems = pairs
    .map((p) => {
      const fold = p.expected_edges > 0 ? (p.expected_edges / Math.max(p.observed_edges, 1)) : 0;
      const foldTxt = p.observed_edges === 0 ? "no citations" : `${fold.toFixed(1)}× fewer than expected`;
      // Optional LLM note: topic-specific summary of each community's papers,
      // then their commonalities and contrasts on this topic.
      const br = p.bridge;
      const bridgeHtml = br
        ? `<details class="cmx-bridge">
             <summary>Compare these communities on this topic <span class="ai-badge" title="LLM-written from the abstracts of representative papers from each community within this topic. Verify against the papers.">AI</span></summary>
             ${br.summary_a ? `<p><strong>${escapeHtml(p.name_a)}:</strong> ${escapeHtml(br.summary_a)}</p>` : ""}
             ${br.summary_b ? `<p><strong>${escapeHtml(p.name_b)}:</strong> ${escapeHtml(br.summary_b)}</p>` : ""}
             ${br.commonalities ? `<p><strong>In common.</strong> ${escapeHtml(br.commonalities)}</p>` : ""}
             ${br.contrasts ? `<p><strong>Contrasts.</strong> ${escapeHtml(br.contrasts)}</p>` : ""}
           </details>`
        : "";
      return `<li>
        <div class="cmx-gap-pair">
          <span class="swatch" style="background:${colorOf(p.community_a)}"></span>${escapeHtml(p.name_a)}
          <span class="cmx-gap-x">⇎</span>
          <span class="swatch" style="background:${colorOf(p.community_b)}"></span>${escapeHtml(p.name_b)}
        </div>
        <div class="sub">${p.observed_edges} citations vs ~${p.expected_edges} expected · ${foldTxt}</div>
        ${bridgeHtml}
      </li>`;
    })
    .join("");
  const more = m.n_disconnected_pairs > pairs.length
    ? `<div class="sub" style="padding-top:4px">+${m.n_disconnected_pairs - pairs.length} more in the data export</div>`
    : "";
  const gapsBlock = gapItems
    ? `<h3 title="Pairs of communities that both work on this topic but cite each other far less than expected — candidate connections between separate literatures.">Citation gaps <span class="cmx-gap-hint">communities not citing each other</span></h3>
       <ul class="top-list cmx-gaps">${gapItems}</ul>${more}`
    : "";

  return `
    <h3>Citation structure</h3>
    <p class="meta">This topic <strong>${spread}</strong>, and is
       <strong>${cohesion}</strong> internally.${integSentence}</p>
    <div class="cmx-bar" title="Citation-community mix within this topic">${segments}${tail}</div>
    <div class="cmx-stats">
      <span title="Distinct citation communities among this topic's papers (effective count weights by size)">Communities: <strong>${m.n_communities}</strong> (~${m.effective_n_communities} eff.)</span>
      <span title="Share of this topic's papers in its single largest citation community">Dominant: <strong>${pct(m.dominant_share)}</strong> ${escapeHtml(m.dominant_community_name || "")}</span>
      <span title="Share of citation edges touching this topic that stay inside it — higher = more self-contained / better connected">Cohesion: <strong>${pct(m.internal_edge_ratio)}</strong></span>
      <span title="Share of the topic's papers in its largest connected citation sub-graph">Connected core: <strong>${pct(m.lcc_fraction)}</strong></span>
      ${integStat}
    </div>
    ${legend ? `<ul class="top-list cmx-legend">${legend}</ul>` : ""}
    ${gapsBlock}
  `;
}

function showGroupDetail(key, gid) {
  const g = grouping(key);
  const c = g.data[gid];
  if (!c) return;
  const label = g.label;
  const isolated = groupIsolated(key, gid);
  // For the semantic (topic) grouping, offer a one-click jump into the
  // intra-topic islands view focused on this topic.
  const islandsBtn = g.semantic
    ? `<button id="show-islands">Highlight citation islands</button>`
    : "";

  // Top papers: ranked here, by the ranking the "Rank top papers by" menu picks
  // (the build's `top_papers` are the "Citations" lists).
  const papersBlock = `<h3 class="top-papers-head">Top papers
      <select id="detail-rank-by" aria-label="Rank top papers by" title="Rank top papers by">${rankingOptionsHtml()}</select>
    </h3>
    <ul class="top-list" id="detail-top-papers"></ul>`;
  const authors = (c.top_authors || [])
    .map((a) => `<li>${escapeHtml(a.name)}<div class="sub">${a.papers ?? ""} papers</div></li>`)
    .join("");
  // Distinguishing keywords: bars from community_keywords.json when the dataset
  // has them for this citation community (community_keywords.py's corrected
  // TF-IDF, or the site's own -- see keywordItemsFor); else the legend's list.
  const barItems = g.citation ? keywordItemsFor(state.communityResolution, gid) : null;
  const keywords = barItems ? "" : (c.top_keywords || [])
    .map((k) => `<li>${escapeHtml(k.keyword)}<div class="sub">tf-idf ${k.tfidf?.toFixed(3) ?? ""}</div></li>`)
    .join("");
  const keywordBarsBlock = barItems
    ? `<h3>Distinguishing keywords</h3><div class="keyword-bars-wrap" id="detail-keyword-bars"></div>`
    : "";
  const wordsBlock = c.top_words
    ? `<h3>Top words</h3><p class="meta">${escapeHtml(c.top_words)}</p>`
    : "";
  const metricsBlock = communityMetricsBlock(c.community_metrics);
  // For a citation community, how integrated vs isolated it is (runtime metric).
  const integBlock = g.citation ? integrationBlock(c) : "";
  // LLM-generated, abstract-grounded summary of the community (optional).
  const themeTags = (c.themes || [])
    .map((t) => `<span class="theme-tag">${escapeHtml(t)}</span>`)
    .join("");
  const summaryBlock = c.summary
    ? `<div class="ai-summary">
         <div class="ai-summary-head">Summary <span class="ai-badge" title="Written by an LLM from the abstracts of representative papers in this group. Verify against the papers below.">AI-generated</span></div>
         <p>${escapeHtml(c.summary)}</p>
         ${themeTags ? `<div class="theme-tags">${themeTags}</div>` : ""}
       </div>`
    : "";

  document.getElementById("detail-body").innerHTML = `
    <span class="cluster-tag" style="background:${c.color};color:#0e1116">${escapeHtml(c.name)}</span>
    <h2>${escapeHtml(c.name)}</h2>
    <div class="meta">${c.size.toLocaleString()} papers in this ${label.toLowerCase()}</div>
    <div class="actions">
      <button id="isolate-group">${isolated ? `Show all ${g.legendLabel.toLowerCase()}` : `Isolate this ${label.toLowerCase()}`}</button>
      <button id="frame-group">Center view</button>
      ${islandsBtn}
    </div>
    ${summaryBlock}
    ${integBlock}
    ${metricsBlock}
    ${wordsBlock}
    ${keywordBarsBlock}
    ${keywords ? `<h3>Top keywords</h3><ul class="top-list">${keywords}</ul>` : ""}
    ${authors ? `<h3>Top authors</h3><ul class="top-list">${authors}</ul>` : ""}
    ${papersBlock}
  `;
  document.getElementById("detail").hidden = false;
  state.detailGroup = { key, gid };
  renderTopPapersList();
  document.getElementById("detail-rank-by").addEventListener("change", (e) => setTopPaperRanking(e.target.value));
  const barsEl = document.getElementById("detail-keyword-bars");
  if (barsEl && barItems) renderKeywordBars(barsEl, { items: barItems, color: c.color, maxBars: 12 });
  document.getElementById("frame-group").addEventListener("click", () => frameGroup(key, gid));
  document.getElementById("isolate-group").addEventListener("click", () => toggleIsolateGroup(key, gid));
  document.getElementById("show-islands")?.addEventListener("click", () => highlightTopicIslands(key, gid));
}

// The open group panel's top papers by the current ranking, with the value each
// was ranked by. A no-op when no group panel is open.
function renderTopPapersList() {
  const list = document.getElementById("detail-top-papers");
  if (!list || !state.detailGroup) return;
  const { key, gid } = state.detailGroup;
  const { byGroup, scores } = topPapersFor(key);
  const ranking = RANKINGS[state.topPaperRanking];
  const groupLabel = groupingConfig(key).label.toLowerCase();
  const nodes = state.nodesData.nodes;
  const papers = byGroup.get(Number(gid)) || [];
  list.innerHTML = papers.length
    ? papers
        .map((i) => `<li>${escapeHtml(nodes[i].title)}<div class="sub">${nodes[i].year ?? ""} &middot; ${ranking.describe(scores[i], groupLabel)}</div></li>`)
        .join("")
    : `<li class="sub">No paper of this ${escapeHtml(groupLabel)} has a ${escapeHtml(ranking.label.toLowerCase())} value.</li>`;
}

// One-click: isolate this topic and turn on the intra-topic islands view, so its
// disconnected citation communities (if any) stand out immediately.
function highlightTopicIslands(key, gid) {
  if (!state.topicComponents) computeTopicComponents();
  buildIntraTopicLayer();
  state.showIntraTopic = true;
  const cb = document.getElementById("intra-toggle");
  if (cb) cb.checked = true;
  // Color by the semantic grouping (key is the semantic grouping — this button
  // only shows there) so the full island palette is applied, not just the size
  // highlight. The user can switch "Color by" afterwards to inspect communities.
  state.colorBy = key;
  const sel = document.getElementById("color-by");
  if (sel) sel.value = key;
  renderGroupLabels();
  isolateGroup(key, gid); // refreshes legend + renderer + refilter
  frameGroup(key, gid);
}

function hideDetail() {
  document.getElementById("detail").hidden = true;
  state.detailGroup = null;
}

// ── Camera helpers ────────────────────────────────────────────────────────
function frameNode(idx) {
  if (state.renderer.frameNode) return state.renderer.frameNode(idx);
  const display = state.renderer.getNodeDisplayData(String(idx));
  if (!display) return;
  state.renderer.getCamera().animate({ x: display.x, y: display.y, ratio: 0.15 }, { duration: 600 });
}

function frameGroup(key, gid) {
  const g = grouping(key);
  const c = g.data[gid];
  const cen = is3D() ? c.centroid : groupCentroid(key, gid) || orient(c.centroid[0], c.centroid[1]);
  const cx = cen[0],
    cy = cen[1],
    cz = cen[2] || 0;
  let bestIdx = -1;
  let bestDist = Infinity;
  const nodes = state.nodesData.nodes;
  for (let i = 0; i < nodes.length; i++) {
    if (nodes[i][g.nodeField] !== c.id) continue;
    // In a snapshot, only members actually present in it can be framed.
    if (state.snapshot && !state.snapshot.visible.has(String(i))) continue;
    // Use live graph coordinates so this works under any active layout/snapshot.
    const dx = state.graph.getNodeAttribute(String(i), "x") - cx,
      dy = state.graph.getNodeAttribute(String(i), "y") - cy,
      dz = (state.graph.getNodeAttribute(String(i), "z") || 0) - cz;
    const d = dx * dx + dy * dy + dz * dz;
    if (d < bestDist) {
      bestDist = d;
      bestIdx = i;
    }
  }
  if (bestIdx >= 0) frameNode(bestIdx);
}

// ── Isolate / legends ──────────────────────────────────────────────────────
// True when `gid` is the only visible group in its grouping (i.e. the exact
// state isolateGroup() produces): the target isn't muted and every other named
// group + the ungrouped bucket is.
function groupIsolated(key, gid) {
  const g = grouping(key);
  const targetMuted = gid === NONE_ID ? g.muted.has(NONE_ID) : g.muted.has(parseInt(gid, 10));
  if (targetMuted) return false;
  for (const k of Object.keys(g.data)) {
    if (k === String(gid)) continue;
    if (!g.muted.has(parseInt(k, 10))) return false;
  }
  if (String(gid) !== NONE_ID && !g.muted.has(NONE_ID)) return false;
  return true;
}

// Clear every grouping's mutes so all papers show again.
function showAllGroups() {
  for (const g of activeGroupings()) {
    state.muted[g.key].clear();
    refreshLegend(g.key);
  }
  state.renderer.refresh();
  scheduleRefilter();
}

// Detail-panel button: isolate the group if it isn't already, otherwise restore
// the full view. Keeps the button label in sync with the new state.
function toggleIsolateGroup(key, gid) {
  if (groupIsolated(key, gid)) showAllGroups();
  else isolateGroup(key, gid);
  const btn = document.getElementById("isolate-group");
  if (btn) {
    const g = grouping(key);
    btn.textContent = groupIsolated(key, gid)
      ? `Show all ${g.legendLabel.toLowerCase()}`
      : `Isolate this ${g.label.toLowerCase()}`;
  }
}

function isolateGroup(key, gid) {
  const g = grouping(key);
  g.muted.clear();
  // Mute every named group except the target...
  for (const k of Object.keys(g.data)) {
    if (k !== String(gid)) g.muted.add(parseInt(k, 10));
  }
  // ...and the ungrouped bucket too (unless it's the target).
  if (String(gid) !== NONE_ID) g.muted.add(NONE_ID);
  // Mutes stack across groupings, so any other grouping's mutes would subtract
  // from the isolated set and hide part of the target. Clear them: isolating a
  // group selects ALL of its papers and deselects everything else, regardless of
  // what was (de)selected in the other groupings.
  for (const other of activeGroupings()) {
    if (other.key === key) continue;
    state.muted[other.key].clear();
    refreshLegend(other.key);
  }
  refreshLegend(key);
  state.renderer.refresh();
  scheduleRefilter();
}

// ── Controls ──────────────────────────────────────────────────────────────
function initControls() {
  document.getElementById("color-by").addEventListener("change", (e) => {
    state.colorBy = e.target.value;
    state.colorByChoice = e.target.value; // the viewer's own pick: kept across views
    renderGroupLabels();
    state.renderer.refresh();
  });

  document.getElementById("label-mode").addEventListener("change", (e) => {
    state.labelMode = e.target.value;
    state.renderer.refresh();
  });

  document.getElementById("bridge-toggle").addEventListener("change", (e) => {
    state.highlightBridges = e.target.checked;
    state.renderer.refresh();
  });

  document.getElementById("top-papers-toggle").addEventListener("change", (e) => {
    state.highlightTopPapers = e.target.checked;
    state.renderer.refresh();
  });
  const rankingMenu = document.getElementById("top-papers-ranking");
  rankingMenu.innerHTML = rankingOptionsHtml();
  rankingMenu.addEventListener("change", (e) => setTopPaperRanking(e.target.value));

  document.getElementById("edges-toggle").addEventListener("change", (e) => {
    state.showEdges = e.target.checked;
    if (state.showEdges) buildCitationLayer();
    state.renderer.refresh();
  });

  document.getElementById("intra-toggle").addEventListener("change", (e) => {
    state.showIntraTopic = e.target.checked;
    if (state.showIntraTopic) {
      if (!state.topicComponents) computeTopicComponents();
      buildIntraTopicLayer();
    }
    state.renderer.refresh();
  });

  document.getElementById("detail-close").addEventListener("click", () => {
    hideDetail();
    clearSelection();
  });

  initSearch();
  initControlsToggle();
}

// Build the "Color by" menu from the active dataset's groupings (+ year /
// citations), then point colorBy at the current value.
// What a view is coloured by when it opens: what the viewer picked in "Color
// by" (state.colorByChoice), if this view offers it; otherwise the view's own
// grouping: views.json's color_by, else the topics of an embedding map (a view
// other than the main citation map that has its own semantic grouping), else
// its first grouping (communities on the citation layouts).
function colorByFor(name) {
  const cfg = DATASETS[name];
  const keys = cfg.groupings.map((g) => g.key);
  const offered = new Set([...keys, "year", "indegree"]);
  if (cfg.groupings.some((g) => g.citation)) offered.add("integration");
  if (state.colorByChoice && offered.has(state.colorByChoice)) return state.colorByChoice;
  if (cfg.colorBy && offered.has(cfg.colorBy)) return cfg.colorBy;
  const semantic = cfg.groupings.find((g) => g.semantic);
  if (semantic && cfg.dir !== cfg.sharedDir) return semantic.key;
  return keys[0];
}

function buildColorByOptions() {
  const sel = document.getElementById("color-by");
  const opts = activeGroupings().map((g) => ({ value: g.key, label: g.label }));
  opts.push({ value: "year", label: "Year" }, { value: "indegree", label: "Citations" });
  if (citationGrouping() && state.resolutionMetrics) opts.push({ value: "integration", label: "Integration" });
  sel.innerHTML = opts
    .map((o) => `<option value="${o.value}">${escapeHtml(o.label)}</option>`)
    .join("");
  sel.value = state.colorBy;
}

// Generate one <details> legend block per grouping into #legends.
// ── Group colours: palettes and the user's own colours ─────────────────────
// Every grouping (communities, topics) can take another palette, and any group
// a colour of the viewer's choosing. Both are kept in this browser
// (localStorage, per site) and applied by rewriting the colours the rest of
// the page reads: each group's entry (legend, labels, panels, export labels)
// and each paper's copy (dots, citation edges, exports). The site's own
// colours are kept aside (_siteColor) to go back to.
//
// A chosen colour is stored with the group's name and only applies while the
// group of that id still has that name: a rebuilt map whose communities came
// out differently never paints a saved colour onto the wrong group.
const GROUP_PALETTES = [
  { key: "original", label: "Original" },
  // Kenneth Kelly (1965): 22 colours of maximum contrast (white and black left out).
  { key: "kelly", label: "Kelly (maximum contrast)", colors: ["#F3C300", "#875692", "#F38400", "#A1CAF1", "#BE0032", "#C2B280", "#848482", "#008856", "#E68FAC", "#0067A5", "#F99379", "#604E97", "#F6A600", "#B3446C", "#DCD300", "#882D17", "#8DB600", "#654522", "#E25822", "#2B3D26"] },
  // Tableau 20 (Tableau Software).
  { key: "tableau20", label: "Tableau 20", colors: ["#4E79A7", "#A0CBE8", "#F28E2B", "#FFBE7D", "#59A14F", "#8CD17D", "#B6992D", "#F1CE63", "#499894", "#86BCB6", "#E15759", "#FF9D9A", "#79706E", "#BAB0AC", "#D37295", "#FABFD2", "#B07AA1", "#D4A6C8", "#9D7660", "#D7B5A6"] },
  // CARTOColors (CARTO), qualitative; their closing grey left out.
  { key: "bold", label: "Bold (CARTO)", colors: ["#7F3C8D", "#11A579", "#3969AC", "#F2B701", "#E73F74", "#80BA5A", "#E68310", "#008695", "#CF1C90", "#F97B72", "#4B4B8F"] },
  { key: "vivid", label: "Vivid (CARTO)", colors: ["#E58606", "#5D69B1", "#52BCA3", "#99C945", "#CC61B0", "#24796C", "#DAA51B", "#2F8AC4", "#764E9F", "#ED645A", "#CC3A8E"] },
  { key: "prism", label: "Prism (CARTO)", colors: ["#5F4690", "#1D6996", "#38A6A5", "#0F8554", "#73AF48", "#EDAD08", "#E17C05", "#CC503E", "#94346E", "#6F4070", "#994E95"] },
  { key: "safe", label: "Safe for colour blindness (CARTO)", colors: ["#88CCEE", "#CC6677", "#DDCC77", "#117733", "#332288", "#AA4499", "#44AA99", "#999933", "#882255", "#661100", "#6699CC"] },
  { key: "pastel", label: "Pastel (CARTO)", colors: ["#66C5CC", "#F6CF71", "#F89C74", "#DCB0F2", "#87C55F", "#9EB9F3", "#FE88B1", "#C9DB74", "#8BE0A4", "#B497E7", "#D3B484"] },
  { key: "antique", label: "Antique (CARTO)", colors: ["#855C75", "#D9AF6B", "#AF6458", "#736F4C", "#526A83", "#625377", "#68855C", "#9C9C5E", "#A06177", "#8C785D", "#467378"] },
  // ColorBrewer (Cynthia Brewer), qualitative.
  { key: "set3", label: "Set3 (ColorBrewer)", colors: ["#8DD3C7", "#FFFFB3", "#BEBADA", "#FB8072", "#80B1D3", "#FDB462", "#B3DE69", "#FCCDE5", "#D9D9D9", "#BC80BD", "#CCEBC5", "#FFED6F"] },
  { key: "paired", label: "Paired (ColorBrewer)", colors: ["#A6CEE3", "#1F78B4", "#B2DF8A", "#33A02C", "#FB9A99", "#E31A1C", "#FDBF6F", "#FF7F00", "#CAB2D6", "#6A3D9A", "#FFFF99", "#B15928"] },
  // Okabe & Ito (2008), safe for colour blindness; black and grey left out.
  { key: "okabeito", label: "Okabe–Ito (colour-blind safe)", colors: ["#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7"] },
];
const COLOURS_KEY = `scientographer-colours:${location.pathname}`;

function loadColourSettings() {
  try {
    const saved = JSON.parse(localStorage.getItem(COLOURS_KEY) || "null");
    if (saved && saved.version === 1) return saved;
  } catch {
    // storage blocked or unreadable: start from the site's colours
  }
  return { version: 1, palettes: {}, colors: {} };
}
const colourSettings = loadColourSettings();
function saveColourSettings() {
  try {
    localStorage.setItem(COLOURS_KEY, JSON.stringify(colourSettings));
  } catch {
    // not saved (private window, storage full): the colours still apply now
  }
}

// The key of a group's chosen colour: communities differ per resolution.
function groupColourKey(key, gid) {
  return `${key}|${key === "community" ? state.communityResolution : ""}|${gid}`;
}

// The colour a group is drawn in: the viewer's own, else the grouping's
// palette, else the site's.
function groupColour(key, gid, entry) {
  const own = colourSettings.colors[groupColourKey(key, gid)];
  if (own && own.name === entry.name) return own.color;
  const palette = GROUP_PALETTES.find((p) => p.key === colourSettings.palettes[key]);
  const n = parseInt(gid, 10);
  if (palette?.colors && n >= 0) return palette.colors[n % palette.colors.length];
  return entry._siteColor;
}

// Rewrite one grouping's colours (its entries and its papers' copies).
function recolourGroups(key) {
  const g = grouping(key);
  if (!g?.data) return;
  for (const [gid, entry] of Object.entries(g.data)) {
    if (entry._siteColor == null) entry._siteColor = entry.color;
    entry.color = groupColour(key, gid, entry);
  }
  for (const r of state.nodesData.nodes) {
    const entry = g.data[String(r[g.nodeField])];
    if (entry) r[g.colorField] = entry.color;
  }
}

// After a colour change: everything that shows a group's colour.
function groupColoursChanged(key) {
  recolourGroups(key);
  citationEdgeStyles.clear();
  buildLegend(key);
  renderGroupLabels();
  state.renderer?.refresh();
}

// While the picker is open: the colour on the map, nothing saved yet.
function previewGroupColour(key, gid, color, swatch) {
  const g = grouping(key);
  const entry = g.data[gid];
  if (!entry || entry.color === color) return;
  entry.color = color;
  for (const r of state.nodesData.nodes) if (String(r[g.nodeField]) === String(gid)) r[g.colorField] = color;
  if (swatch) swatch.style.background = color;
  citationEdgeStyles.clear();
  renderGroupLabels();
  state.renderer?.refresh();
}

// The picker's quick colours: the grouping's palette, or the site's colours.
function quickColours(key) {
  const palette = GROUP_PALETTES.find((p) => p.key === colourSettings.palettes[key]);
  if (palette?.colors) return palette.colors;
  const g = grouping(key);
  const ids = Object.keys(g.data).map(Number).filter((n) => n >= 0).sort((a, b) => a - b);
  return [...new Set(ids.map((n) => g.data[n]._siteColor || g.data[n].color))].slice(0, 20);
}

// The picker's eyedropper on the map: hovering a dot previews its colour and a
// click takes it, instead of the usual tooltip refresh and selection.
const mapColourSampler = {
  start(handlers) { state.colourSampler = handlers; },
  stop() { state.colourSampler = null; },
};
function displayedColour(node) {
  return nodeReducer(node, state.graph.getNodeAttributes(node)).color;
}

function setGroupColour(key, gid, color) {
  const entry = grouping(key).data[gid];
  colourSettings.colors[groupColourKey(key, gid)] = { color, name: entry.name };
  saveColourSettings();
  groupColoursChanged(key);
}

function setGroupPalette(key, palette) {
  if (palette === "original") delete colourSettings.palettes[key];
  else colourSettings.palettes[key] = palette;
  saveColourSettings();
  groupColoursChanged(key);
}

// Back to the site's colours for a grouping: its palette and every chosen
// colour (at every resolution).
function resetGroupColours(key) {
  delete colourSettings.palettes[key];
  for (const k of Object.keys(colourSettings.colors)) if (k.startsWith(`${key}|`)) delete colourSettings.colors[k];
  saveColourSettings();
  groupColoursChanged(key);
}

// Colour controls above a legend: the palette and a reset.
function legendColourRow(key) {
  const row = document.createElement("div");
  row.className = "legend-colour-row";
  const own = Object.keys(colourSettings.colors).some((k) => k.startsWith(`${key}|`));
  row.innerHTML = `
    <label>Palette
      <select>${GROUP_PALETTES.map((p) => `<option value="${p.key}">${escapeHtml(p.label)}</option>`).join("")}</select>
    </label>
    <button type="button" title="Back to the site's colours: the original palette and no colours of your own"${own || colourSettings.palettes[key] ? "" : " disabled"}>Reset colours</button>
    <span class="legend-colour-hint">Click a colour to change it; kept in this browser.</span>`;
  const select = row.querySelector("select");
  select.value = colourSettings.palettes[key] || "original";
  select.addEventListener("change", () => setGroupPalette(key, select.value));
  row.querySelector("button").addEventListener("click", () => resetGroupColours(key));
  return row;
}

function buildLegends() {
  const container = document.getElementById("legends");
  container.innerHTML = "";
  state.legendEls = {};
  for (const g of activeGroupings()) {
    const details = document.createElement("details");
    details.className = "legend-wrap";
    const summary = document.createElement("summary");
    summary.textContent = `${g.legendLabel} (click to toggle)`;
    const ul = document.createElement("ul");
    ul.className = "legend-list";
    details.appendChild(summary);
    details.appendChild(ul);
    container.appendChild(details);
    state.legendEls[g.key] = ul;
    buildLegend(g.key);
  }
}

function initSearch() {
  const input = document.getElementById("search");
  const list = document.getElementById("search-results");
  if (!input || !list) return;
  let timer = null;

  input.addEventListener("input", () => {
    clearTimeout(timer);
    timer = setTimeout(() => runSearch(input.value), 120);
  });

  function runSearch(q) {
    q = q.trim();
    if (q.length < 3) {
      list.hidden = true;
      list.innerHTML = "";
      return;
    }
    // Titles and authors together in the chosen matching mode (so a query can
    // name an author and a title word); DOIs anywhere.
    let test;
    try {
      test = makeFilter(q, state.matchMode);
    } catch {
      list.hidden = true;
      return;
    }
    const doi = q.toLowerCase();
    const hits = [];
    const nodes = state.nodesData.nodes;
    const idx = state.index;
    for (let i = 0; i < nodes.length && hits.length < 25; i++) {
      if (test(`${idx.title[i]}\n|\n${idx.authors[i]}`) || idx.doi[i].includes(doi)) hits.push(i);
    }
    list.innerHTML = hits
      .map((i) => {
        const r = nodes[i];
        const firstAuthor = (r.authors || "").split("|")[0] || "";
        return `<li data-idx="${i}">${escapeHtml(r.title)}<div class="meta">${r.year ?? ""} &middot; ${escapeHtml(firstAuthor)}</div></li>`;
      })
      .join("");
    list.hidden = hits.length === 0;
    for (const li of list.children) {
      li.addEventListener("click", () => {
        const i = parseInt(li.dataset.idx, 10);
        selectNode(i);
        frameNode(i);
        list.hidden = true;
        list.innerHTML = "";
        input.value = "";
      });
    }
  }

  input.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      list.hidden = true;
      list.innerHTML = "";
      input.value = "";
    }
  });
  input.addEventListener("blur", () => setTimeout(() => (list.hidden = true), 150));
}

function updateYear() {
  const ymin = document.getElementById("year-min");
  const ymax = document.getElementById("year-max");
  let lo = parseInt(ymin.value, 10);
  let hi = parseInt(ymax.value, 10);
  if (lo > hi) [lo, hi] = [hi, lo];
  state.yearMin = lo;
  state.yearMax = hi;
  document.getElementById("year-readout").textContent = `${lo}–${hi}`;
  if (state.renderer) state.renderer.refresh();
  scheduleRefilter();
}

// One-time: attach the slider listeners.
function initYearControls() {
  document.getElementById("year-min").addEventListener("input", updateYear);
  document.getElementById("year-max").addEventListener("input", updateYear);
}

// Per-dataset: reset the slider range + values to the dataset's year span.
function resetYearControls() {
  const ymin = document.getElementById("year-min");
  const ymax = document.getElementById("year-max");
  ymin.min = ymax.min = state.nodesData.year_min;
  ymin.max = ymax.max = state.nodesData.year_max;
  ymin.value = state.nodesData.year_min;
  ymax.value = state.nodesData.year_max;
  updateYear();
}

function buildLegend(key) {
  const g = grouping(key);
  const ul = state.legendEls[key];
  ul.innerHTML = "";

  // Idempotent: buildLegend can now be re-invoked on the same grouping (e.g.
  // applyCommunityResolution() rebuilding "community" on every resolution
  // switch), so drop any button row from a previous call before adding a new one.
  const prevBtnRow = ul.previousElementSibling;
  if (prevBtnRow && prevBtnRow.classList.contains("legend-btn-row")) prevBtnRow.remove();
  const prevColourRow = ul.previousElementSibling;
  if (prevColourRow && prevColourRow.classList.contains("legend-colour-row")) prevColourRow.remove();
  ul.parentNode.insertBefore(legendColourRow(key), ul);

  const btnRow = document.createElement("div");
  btnRow.className = "legend-btn-row";
  btnRow.innerHTML = `
    <button data-act="all" type="button">Select All</button>
    <button data-act="none" type="button">Deselect All</button>
  `;
  ul.parentNode.insertBefore(btnRow, ul);

  btnRow.querySelector('[data-act="all"]').addEventListener("click", () => {
    g.muted.clear();
    refreshLegend(key);
    state.renderer.refresh();
    scheduleRefilter();
  });
  btnRow.querySelector('[data-act="none"]').addEventListener("click", () => {
    g.muted.clear();
    for (const cid of Object.keys(g.data)) g.muted.add(parseInt(cid, 10));
    g.muted.add(NONE_ID); // also mute the ungrouped bucket
    refreshLegend(key);
    state.renderer.refresh();
    scheduleRefilter();
  });

  function toggleRow(idValue) {
    if (g.muted.has(idValue)) g.muted.delete(idValue);
    else g.muted.add(idValue);
    refreshLegend(key);
    state.renderer.refresh();
    scheduleRefilter();
  }

  const ids = Object.keys(g.data).sort((a, b) => g.data[b].size - g.data[a].size);
  for (const cid of ids) {
    const c = g.data[cid];
    const li = document.createElement("li");
    li.dataset.cid = cid;
    li.innerHTML = `<button type="button" class="swatch swatch-pick" style="background:${c.color}" title="Change the colour of ${escapeHtml(c.name)}" aria-label="Change the colour of ${escapeHtml(c.name)}"></button>${escapeHtml(c.name)} <span style="margin-left:auto;color:var(--text-dim)">${c.size}</span>`;
    li.style.display = "flex";
    const swatch = li.querySelector(".swatch-pick");
    swatch.addEventListener("click", (e) => {
      e.stopPropagation(); // pick a colour, don't toggle the group
      openColourPicker({
        anchor: swatch,
        color: c.color,
        title: c.name,
        quick: quickColours(key),
        onInput: (color) => previewGroupColour(key, cid, color, swatch),
        onDone: (color) => setGroupColour(key, cid, color),
        onCancel: () => groupColoursChanged(key),
        sampler: mapColourSampler,
      });
    });
    li.addEventListener("click", () => toggleRow(parseInt(cid, 10)));
    li.addEventListener("dblclick", () => {
      g.muted.clear();
      refreshLegend(key);
      state.renderer.refresh();
      scheduleRefilter();
    });
    ul.appendChild(li);
  }

  // Ungrouped bucket: papers whose group isn't a named entry (e.g. topic -1).
  let noneCount = 0;
  for (const node of state.nodesData.nodes) {
    if (!g.data[String(node[g.nodeField])]) noneCount++;
  }
  if (noneCount > 0) {
    const label = g.noneLabel;
    const li = document.createElement("li");
    li.dataset.cid = NONE_ID;
    li.innerHTML = `<span class="swatch swatch-none"></span><em>${label}</em> <span style="margin-left:auto;color:var(--text-dim)">${noneCount}</span>`;
    li.style.display = "flex";
    li.addEventListener("click", () => toggleRow(NONE_ID));
    ul.appendChild(li);
  }

  refreshLegend(key);
}

function refreshLegend(key) {
  const g = grouping(key);
  const ul = state.legendEls[key];
  for (const li of ul.children) {
    const cid = li.dataset.cid;
    const idValue = cid === NONE_ID ? NONE_ID : parseInt(cid, 10);
    li.classList.toggle("muted", g.muted.has(idValue));
  }
}

// ── Tabs (Graph/Metrics/Table) ───────────────────────────────────────────
function initTabs() {
  // Local (not module-level): main() calls initTabs() synchronously at boot,
  // before the module has finished its top-to-bottom evaluation, so a
  // module-level `const` positioned later in the file would still be in its
  // temporal dead zone at that point.
  const TABS = [
    { tabId: "tab-graph", viewId: "view-graph" },
    { tabId: "tab-metrics", viewId: "view-metrics" },
    { tabId: "tab-figures", viewId: "view-figures" },
    { tabId: "tab-wordmap", viewId: "view-wordmap" },
  ];
  for (const { tabId, viewId } of TABS) {
    const tabEl = document.getElementById(tabId);
    if (!tabEl) continue;
    tabEl.addEventListener("click", () => {
      for (const other of TABS) {
        document.getElementById(other.tabId)?.classList.toggle("active", other.tabId === tabId);
        document.getElementById(other.viewId)?.classList.toggle("active", other.viewId === viewId);
      }
      if (tabId === "tab-graph" && state.renderer) state.renderer.refresh();
    });
  }
}

function initControlsToggle() {
  const panel = document.getElementById("controls");
  const btn = document.getElementById("controls-toggle");
  if (!panel || !btn) return;
  btn.addEventListener("click", () => {
    const collapsed = panel.classList.toggle("collapsed");
    btn.textContent = collapsed ? "⟩" : "⟨";
    btn.setAttribute("aria-label", collapsed ? "Show controls" : "Hide controls");
    if (state.renderer) state.renderer.refresh();
  });
}

// ── Global filters (v1-like) ─────────────────────────────────────────────
function initGlobalFilters() {
  const elTitle = document.getElementById("filter-title");
  const elAuthor = document.getElementById("filter-author");
  const elAbstract = document.getElementById("filter-abstract");
  const elJournal = document.getElementById("filter-journal");
  const elKeywords = document.getElementById("filter-keywords");
  const elMesh = document.getElementById("filter-mesh");
  const btn = document.getElementById("apply-filters");

  function readFiltersFromUI() {
    state.filters.title = elTitle?.value || "";
    state.filters.author = elAuthor?.value || "";
    state.filters.abstract = elAbstract?.value || "";
    state.filters.journal = elJournal?.value || "";
    state.filters.keywords = elKeywords?.value || "";
    state.filters.mesh = elMesh && !elMesh.hidden ? elMesh.value : "";
  }

  async function run() {
    btn.disabled = true;
    const oldTxt = btn.textContent;
    btn.textContent = "Filtering...";
    try {
      readFiltersFromUI();
      await applyGlobalFilters();
    } finally {
      btn.disabled = false;
      btn.textContent = oldTxt;
    }
  }

  btn.addEventListener("click", run);

  const any = document.getElementById("filter-any");
  if (any) {
    any.checked = state.filterAny;
    any.addEventListener("change", () => {
      state.filterAny = any.checked;
      if (state.filteredSet) run();
    });
  }

  const mode = document.getElementById("match-mode");
  if (mode) {
    mode.innerHTML = MATCH_MODES.map((m) => `<option value="${m.value}">${escapeHtml(m.label)}</option>`).join("");
    mode.value = state.matchMode;
    mode.addEventListener("change", () => {
      state.matchMode = mode.value;
      inputs.forEach(showQuery);
      if (state.filteredSet) run();
    });
  }

  const inputs = [elTitle, elAuthor, elAbstract, elJournal, elKeywords, elMesh].filter(Boolean);

  // Under each filter, the query as it will be searched in the current matching
  // mode (plurals, operators, brackets), or what is wrong with it.
  const showQuery = (input) => {
    const line = input._queryLine;
    let query = null, error = null;
    try {
      query = makeQuery(input.value, state.matchMode);
    } catch (err) {
      error = err.message;
    }
    line.hidden = input.hidden || (!query && !error);
    line.classList.toggle("query-error", !!error);
    line.innerHTML = error
      ? `Invalid query: ${escapeHtml(error)}`
      : query ? `searching <code>${escapeHtml(query.text)}</code>` : "";
  };
  for (const input of inputs) {
    const line = document.createElement("div");
    line.className = "query-line";
    line.hidden = true;
    input.after(line);
    input._queryLine = line;
    let timer = null;
    input.addEventListener("input", () => {
      clearTimeout(timer);
      timer = setTimeout(() => showQuery(input), 150);
    });
  }

  for (const input of inputs) {
    input.addEventListener("keydown", (e) => {
      if (e.key !== "Enter") return;
      e.preventDefault();
      run();
    });
  }
}


async function ensureAbstractsLoadedIfNeeded() {
  if (state.filters.abstract.trim() && !state.abstracts) await loadAbstract("n2");
}

// The fields the filters search, and the text of one for paper i.
const FILTER_FIELDS = ["title", "author", "abstract", "keywords", "mesh", "journal"];
function fieldText(field, i) {
  const idx = state.index;
  switch (field) {
    case "title": return idx.title[i];
    case "author": return idx.authors[i];
    case "abstract": return state.abstracts?.[state.nodesData.nodes[i].id] || "";
    case "keywords": return idx.keywords[i];
    case "mesh": return idx.mesh[i];
    default: return idx.journal[i];
  }
}

async function applyGlobalFilters() {
  await ensureAbstractsLoadedIfNeeded();

  const f = state.filters;
  // Every field: a query (AND / OR / NOT, brackets, "quoted phrases"; see
  // textmatch.js) in the chosen matching mode (whole words by default, so
  // "dance" skips "guidance").
  let tests;
  try {
    tests = Object.fromEntries(FILTER_FIELDS.map((k) => [k, makeFilter(f[k] || "", state.matchMode)]));
  } catch (err) {
    const el = document.getElementById("selected-count");
    if (el) el.textContent = `Invalid query: ${err.message}`;
    return;
  }

  const lo = state.yearMin;
  const hi = state.yearMax;
  const nodes = state.nodesData.nodes;
  const out = new Set();
  // A paper must match all the filled text filters, or any of them with the
  // "Any filter" switch; years, well-connected papers, muted groups and the time
  // snapshot always apply.
  const filled = Object.entries(tests).filter(([, test]) => test);

  for (let i = 0; i < nodes.length; i++) {
    const r = nodes[i];
    if (state.snapshot && !state.snapshot.visible.has(String(i))) continue;
    if (r.year != null && (r.year < lo || r.year > hi)) continue;
    if (nodeHiddenByMute(r) || removedByModifier(i)) continue;
    if (filled.length) {
      const matches = ([field, test]) => test(fieldText(field, i));
      if (state.filterAny ? !filled.some(matches) : !filled.every(matches)) continue;
    }
    out.add(String(i));
  }

  state.filteredSet = out;
  updateSelectedCount();
  state.renderer.refresh();
  state.density?.update();
}

function scheduleRefilter() {
  clearTimeout(state._refilterTimer);
  state._refilterTimer = setTimeout(() => {
    if (state.filteredSet) applyGlobalFilters();
    else {
      updateSelectedCount();
      state.density?.update();
    }
  }, 90);
}

// ── Density layer (density.js) ─────────────────────────────────────────────
// The papers the filters select, in layout coordinates (the time snapshot's
// when one is active), or null while no filter narrows the selection: no text
// filter applied and the full year range.
function densityPoints(weight = "presence") {
  const nodes = state.nodesData?.nodes;
  if (!nodes) return null;
  const textFilter = state.filteredSet && Object.values(state.filters).some((q) => (q || "").trim());
  const yearsNarrowed = state.yearMin > state.nodesData.year_min || state.yearMax < state.nodesData.year_max;
  if (!textFilter && !yearsNarrowed) return null;
  // Weights other than presence count the searched words in the fields that
  // have a text filter.
  let queries = null;
  if (textFilter && weight !== "presence") {
    try {
      queries = FILTER_FIELDS
        .map((k) => [k, makeQuery(state.filters[k] || "", state.matchMode)])
        .filter(([, q]) => q);
    } catch {
      queries = null;
    }
  }
  const xs = [], ys = [], indices = [], weights = queries ? [] : null;
  for (let i = 0; i < nodes.length; i++) {
    const r = nodes[i];
    if (state.filteredSet) {
      if (!state.filteredSet.has(String(i))) continue;
    } else {
      if (state.snapshot && !state.snapshot.visible.has(String(i))) continue;
      if (r.year != null && (r.year < state.yearMin || r.year > state.yearMax)) continue;
      if (nodeHiddenByMute(r) || removedByModifier(i)) continue;
    }
    const c = state.snapshot ? state.snapshot.coords[r.id] : [r.x, r.y];
    if (!c) continue;
    xs.push(+c[0]);
    ys.push(+c[1]);
    indices.push(i);
    if (queries) {
      let mentions = 0, words = 0;
      for (const [k, q] of queries) {
        const text = fieldText(k, i) || "";
        mentions += q.count(text);
        if (weight === "per1000") words += text.split(/\s+/).filter(Boolean).length;
      }
      weights.push(weight === "count" ? mentions
        : weight === "log" ? Math.log1p(mentions)
        : (1000 * mentions) / Math.max(1, words));
    }
  }
  return { xs, ys, indices, weights, weighted: !!queries };
}

function initDensityLayer() {
  if (!document.getElementById("density-on")) return;
  state.density = createDensityLayer({
    container: document.getElementById("sigma-container"),
    renderer: () => (is3D() ? null : state.sigma),
    is3D,
    points: densityPoints,
    basePositions: () => ({
      xs: state.nodesData.nodes.map((r) => +r.x),
      ys: state.nodesData.nodes.map((r) => +r.y),
    }),
    toGraph: orient,
    viewKey: () => state.dataset,
    filtersActive,
    refresh: () => state.renderer?.refresh(),
  });
}

function updateSelectedCount() {
  const el = document.getElementById("selected-count");
  if (!el) return;
  const filtering = filtersActive();
  if (!state.filteredSet || !filtering) {
    let c = 0;
    const nodes = state.nodesData.nodes;
    for (let i = 0; i < nodes.length; i++) {
      const r = nodes[i];
      if (state.snapshot && !state.snapshot.visible.has(String(i))) continue;
      if (filtering && r.year != null && (r.year < state.yearMin || r.year > state.yearMax)) continue;
      if (nodeHiddenByMute(r) || removedByModifier(i)) continue;
      c++;
    }
    el.textContent = `Nodes selected: ${c.toLocaleString()}${filtering ? "" : " (filters off)"}`;
    return;
  }
  el.textContent = `Nodes selected: ${state.filteredSet.size.toLocaleString()}`;
}

// ── Typed slider values ───────────────────────────────────────────────────
// Every slider's readout (the <span> in its <label for=…>) can be clicked and
// typed into. The typed number times the slider's data-scale is its value (a
// readout in % of a 0-1 slider has data-scale 0.01). Out-of-range values are
// clamped; values between the slider's steps are kept exactly (the slider takes
// any value from then on), except on the year sliders, which take whole years.
// The year readout ("1990–2010") takes both ends.
function initEditableSliderValues() {
  for (const label of document.querySelectorAll("label[for]")) {
    const slider = document.getElementById(label.htmlFor);
    const readout = label.querySelector("span[id]");
    if (!slider || slider.type !== "range" || !readout) continue;
    const pair = slider.id === "year-min" ? [slider, document.getElementById("year-max")] : [slider];
    readout.classList.add("editable-value");
    readout.title = "Click to type a value";
    readout.tabIndex = 0;
    const edit = (e) => {
      e.preventDefault(); // a click on a label would otherwise focus the slider
      e.stopPropagation();
      if (readout.querySelector("input")) return;
      const before = readout.textContent;
      const box = document.createElement("input");
      box.type = "text";
      box.className = "editable-value-input";
      box.value = before.replace(/[×%]/g, "").trim();
      box.size = Math.max(4, box.value.length + 1);
      readout.textContent = "";
      readout.appendChild(box);
      box.focus();
      box.select();
      let done = false;
      const finish = (apply) => {
        if (done) return;
        done = true;
        const text = box.value;
        readout.textContent = before; // the slider's own handler rewrites it
        if (apply) setSliders(pair, text);
      };
      box.addEventListener("keydown", (k) => {
        if (k.key === "Enter") finish(true);
        if (k.key === "Escape") finish(false);
        k.stopPropagation();
      });
      box.addEventListener("blur", () => finish(true));
      box.addEventListener("click", (c) => { c.preventDefault(); c.stopPropagation(); });
    };
    readout.addEventListener("click", edit);
    readout.addEventListener("keydown", (k) => { if (k.key === "Enter") edit(k); });
  }
}

function setSliders(sliders, text) {
  // No slider goes below zero, so "1990-2010" is two years, not a minus sign.
  const numbers = (text.match(/\d+(?:[.,]\d+)?|[.,]\d+/g) || []).map((n) => parseFloat(n.replace(",", ".")));
  if (numbers.length < sliders.length) return;
  sliders.forEach((slider, i) => {
    const min = parseFloat(slider.min), max = parseFloat(slider.max);
    let value = numbers[i] * parseFloat(slider.dataset.scale || "1");
    value = Math.min(max, Math.max(min, value));
    if (slider.id === "year-min" || slider.id === "year-max") value = Math.round(value);
    else {
      const step = parseFloat(slider.step) || 1;
      const steps = (value - (Number.isFinite(min) ? min : 0)) / step;
      if (Math.abs(steps - Math.round(steps)) > 1e-9) slider.step = "any";
    }
    slider.value = String(value);
    slider.dispatchEvent(new Event("input", { bubbles: true }));
    slider.dispatchEvent(new Event("change", { bubbles: true }));
  });
}

// ── Filters on / off ───────────────────────────────────────────────────────
// The Filters switch turns the text filters and the year range off (every
// paper back, the boxes keeping their text) and on again; F does the same, and
// holding Space shows the map unfiltered until it is let go. Well-connected
// papers, muted groups and the time snapshot are the view, not filters: they
// stay. Keys typed into a text box, a menu or the like are left alone.
function filtersActive() {
  return !state.filtersOff && !state.filtersPeek;
}

function filtersChanged() {
  const box = document.getElementById("filters-on");
  if (box) box.checked = !state.filtersOff;
  const badge = document.getElementById("filters-off-badge");
  if (badge) {
    badge.hidden = filtersActive();
    badge.innerHTML = state.filtersPeek
      ? "Unfiltered map while <kbd>Space</kbd> is held"
      : "Filters off: every paper shown · <kbd>F</kbd> turns them back on";
  }
  updateSelectedCount();
  state.renderer?.refresh();
}

function typingInto(target) {
  if (!(target instanceof HTMLElement)) return false;
  if (target.isContentEditable || target.tagName === "TEXTAREA" || target.tagName === "SELECT") return true;
  return target.tagName === "INPUT" && !["checkbox", "radio", "range", "button", "submit", "reset"].includes(target.type);
}

function initFiltersSwitch() {
  const box = document.getElementById("filters-on");
  box?.addEventListener("change", () => {
    state.filtersOff = !box.checked;
    filtersChanged();
  });
  window.addEventListener("keydown", (e) => {
    if (e.ctrlKey || e.metaKey || e.altKey || typingInto(e.target)) return;
    if (e.code === "Space") {
      e.preventDefault(); // no page scroll, no click on a focused button
      if (!e.repeat && !state.filtersPeek) {
        state.filtersPeek = true;
        filtersChanged();
      }
    } else if ((e.key === "f" || e.key === "F") && !e.repeat) {
      state.filtersOff = !state.filtersOff;
      filtersChanged();
    }
  });
  const release = () => {
    if (!state.filtersPeek) return;
    state.filtersPeek = false;
    filtersChanged();
  };
  window.addEventListener("keyup", (e) => { if (e.code === "Space") release(); });
  window.addEventListener("blur", release); // the key may be let go in another window
}

// ── Shift key tracking ─────────────────────────────────────────────────────
function initShiftTracking() {
  window.addEventListener("keydown", (e) => {
    if (e.key === "Shift") state.shiftDown = true;
  });
  window.addEventListener("keyup", (e) => {
    if (e.key === "Shift") state.shiftDown = false;
  });
}

// ── Lazy-loaded abstracts ────────────────────────────────────────────────
function loadAbstract(nodeId) {
  if (state.abstracts) return Promise.resolve(state.abstracts[nodeId] || "");
  if (!state.abstractsPromise) {
    state.abstractsPromise = fetch(`${sharedDir(DATASETS[state.dataset])}/abstracts.json`)
      .then((r) => r.json())
      .then((obj) => {
        state.abstracts = obj;
        return obj;
      });
  }
  return state.abstractsPromise.then((obj) => obj[nodeId] || "");
}

// ── Resolution-metrics charts (Metrics tab, small multiples) ────────────────
// Hand-rolled inline-SVG line charts (no charting library): one small chart
// per whole-graph metric, all sharing the resolution x-axis, each with its own
// auto-scaled y-axis (never a shared/dual axis -- these metrics have wildly
// different scales and units). A crosshair + the app's existing tooltip give
// exact per-resolution values on hover; clicking a point recolors the map by
// that resolution's communities (applyCommunityResolution).
const CHART_W = 300, CHART_H = 172;
const CHART_PAD = { l: 46, r: 12, t: 12, b: 42 };

function svgEl(tag, attrs) {
  const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const k in attrs) el.setAttribute(k, attrs[k]);
  return el;
}

// Compact axis-tick numbers so wide values (counts, the Potts score, surprise)
// fit the y-axis gutter: 1,949 -> "1.9k", 345,327 -> "345k". Small values fall
// back to the chart's own formatter (which carries units like % / decimals).
function compactNumber(y) {
  const a = Math.abs(y);
  if (a >= 1e6) return (y / 1e6).toFixed(a >= 1e7 ? 0 : 1).replace(/\.0$/, "") + "M";
  if (a >= 1e4) return Math.round(y / 1e3) + "k";
  if (a >= 1e3) return (y / 1e3).toFixed(1).replace(/\.0$/, "") + "k";
  return null;
}

// points: [{x: "<resolution>", y: number|null}, ...] in resolution order.
// `unit` labels the y-axis (rotated); the x-axis is always the CPM resolution.
function renderLineChart(container, opts) {
  const { title, hint, unit, points, pointsAfter, legend, format, thresholdY, bands, band, onPointClick } = opts;
  const xs = points.map((p) => p.x);
  const ys = points.map((p) => p.y).filter((y) => y != null);
  if (!ys.length) return;
  // A percentile ribbon has to be inside the y range or it clips.
  const bandValues = (band || [])
    .flatMap((b) => [b.lo, b.hi])
    .filter((v) => v != null);
  // An optional "after CM" second series shares the x axis and must be inside the
  // y range too, so both lines are visible at the same scale.
  const ysAfter = (pointsAfter || []).map((p) => p.y).filter((y) => y != null);
  const yMin0 = Math.min(...ys, ...ysAfter, ...bandValues), yMax0 = Math.max(...ys, ...ysAfter, ...bandValues);
  const span = yMax0 - yMin0 || Math.abs(yMax0) || 1;
  const yMin = yMin0 - span * 0.12, yMax = yMax0 + span * 0.12;
  const tickFormat = (y) => compactNumber(y) ?? format(y);

  const plotW = CHART_W - CHART_PAD.l - CHART_PAD.r;
  const plotH = CHART_H - CHART_PAD.t - CHART_PAD.b;
  const xAt = (i) => CHART_PAD.l + (xs.length > 1 ? (i / (xs.length - 1)) * plotW : plotW / 2);
  const yAt = (y) => CHART_PAD.t + plotH - ((y - yMin) / (yMax - yMin)) * plotH;
  const axisBottom = CHART_PAD.t + plotH;

  const wrap = document.createElement("div");
  wrap.className = "metric-tile";
  const head = document.createElement("div");
  head.className = "metric-tile-title";
  head.textContent = title;
  wrap.appendChild(head);
  if (hint) {
    const p = document.createElement("div");
    p.className = "metric-tile-hint";
    p.textContent = hint;
    wrap.appendChild(p);
  }

  const svg = svgEl("svg", { viewBox: `0 0 ${CHART_W} ${CHART_H}`, class: "metric-chart" });

  for (const b of bands || []) {
    svg.appendChild(svgEl("rect", {
      x: xAt(b.i0) - 5, y: CHART_PAD.t, width: xAt(b.i1) - xAt(b.i0) + 10, height: plotH,
      class: "metric-band",
    }));
  }

  // ── Y axis: min/mid/max ticks (gridline + value label) + a rotated unit title.
  const yTicks = [...new Set([yMax0, (yMin0 + yMax0) / 2, yMin0])];
  for (const ty of yTicks) {
    const y = yAt(ty);
    svg.appendChild(svgEl("line", { x1: CHART_PAD.l, y1: y, x2: CHART_PAD.l + plotW, y2: y, class: "metric-gridline" }));
    const lab = svgEl("text", { x: CHART_PAD.l - 5, y: y + 3, class: "metric-tick", "text-anchor": "end" });
    lab.textContent = tickFormat(ty);
    svg.appendChild(lab);
  }
  svg.appendChild(svgEl("line", { x1: CHART_PAD.l, y1: CHART_PAD.t, x2: CHART_PAD.l, y2: axisBottom, class: "metric-axis" }));
  if (unit) {
    const yTitle = svgEl("text", {
      x: 11, y: CHART_PAD.t + plotH / 2, class: "metric-axis-title",
      "text-anchor": "middle", transform: `rotate(-90 11 ${CHART_PAD.t + plotH / 2})`,
    });
    yTitle.textContent = unit;
    svg.appendChild(yTitle);
  }

  // ── X axis: baseline, a tick per resolution, ~5 value labels, and a title.
  svg.appendChild(svgEl("line", { x1: CHART_PAD.l, y1: axisBottom, x2: CHART_PAD.l + plotW, y2: axisBottom, class: "metric-axis" }));
  const labelStep = Math.max(1, Math.ceil(xs.length / 5));
  xs.forEach((xv, i) => {
    svg.appendChild(svgEl("line", { x1: xAt(i), y1: axisBottom, x2: xAt(i), y2: axisBottom + 3, class: "metric-axis" }));
    if (i % labelStep === 0 || i === xs.length - 1) {
      const lab = svgEl("text", { x: xAt(i), y: axisBottom + 13, class: "metric-tick", "text-anchor": "middle" });
      lab.textContent = xv;
      svg.appendChild(lab);
    }
  });
  const xTitle = svgEl("text", { x: CHART_PAD.l + plotW / 2, y: CHART_H - 3, class: "metric-axis-title", "text-anchor": "middle" });
  xTitle.textContent = "Resolution";
  svg.appendChild(xTitle);

  if (thresholdY != null) {
    const ty = yAt(thresholdY);
    svg.appendChild(svgEl("line", { x1: CHART_PAD.l, y1: ty, x2: CHART_PAD.l + plotW, y2: ty, class: "metric-threshold" }));
  }

  // The resolution the map currently shows, so every chart reads "you are here".
  const markIndex = state.communityResolution != null ? xs.indexOf(String(state.communityResolution)) : -1;
  if (markIndex >= 0) {
    const mx = xAt(markIndex);
    svg.appendChild(svgEl("line", { x1: mx, y1: CHART_PAD.t, x2: mx, y2: axisBottom, class: "metric-selected" }));
    const lab = svgEl("text", {
      x: mx + (markIndex > xs.length / 2 ? -3 : 3), y: CHART_PAD.t + 7, class: "metric-selected-label",
      "text-anchor": markIndex > xs.length / 2 ? "end" : "start",
    });
    lab.textContent = xs[markIndex];
    svg.appendChild(lab);
  }

  // Percentile ribbon behind the median line (drawn first so the line wins).
  if (band && bandValues.length) {
    const upper = [], lower = [];
    band.forEach((b, i) => {
      if (b.lo == null || b.hi == null) return;
      upper.push(`${xAt(i).toFixed(1)},${yAt(b.hi).toFixed(1)}`);
      lower.unshift(`${xAt(i).toFixed(1)},${yAt(b.lo).toFixed(1)}`);
    });
    if (upper.length) {
      svg.appendChild(svgEl("path", {
        d: `M${upper.join("L")}L${lower.join("L")}Z`, class: "metric-ribbon",
      }));
    }
  }

  let d = "";
  points.forEach((p, i) => {
    if (p.y == null) return;
    d += (d ? "L" : "M") + xAt(i).toFixed(1) + "," + yAt(p.y).toFixed(1) + " ";
  });
  svg.appendChild(svgEl("path", { d, class: "metric-line" }));

  points.forEach((p, i) => {
    if (p.y == null) return;
    svg.appendChild(svgEl("circle", { cx: xAt(i), cy: yAt(p.y), r: 2.4, class: "metric-dot" }));
  });

  // Optional "after CM" second series: a dashed line in a contrasting hue (identity
  // by dash AND colour, never colour alone) sharing this chart's x/y mapping.
  if (pointsAfter) {
    let dAfter = "";
    pointsAfter.forEach((p, i) => {
      if (p.y == null) return;
      dAfter += (dAfter ? "L" : "M") + xAt(i).toFixed(1) + "," + yAt(p.y).toFixed(1) + " ";
    });
    svg.appendChild(svgEl("path", { d: dAfter, class: "metric-line metric-line-after" }));
    pointsAfter.forEach((p, i) => {
      if (p.y == null) return;
      svg.appendChild(svgEl("circle", { cx: xAt(i), cy: yAt(p.y), r: 2.4, class: "metric-dot metric-dot-after" }));
    });
  }

  // Crosshair + hover/click capture.
  const crosshair = svgEl("line", {
    x1: 0, y1: CHART_PAD.t, x2: 0, y2: CHART_PAD.t + plotH, class: "metric-crosshair",
  });
  crosshair.style.visibility = "hidden";
  svg.appendChild(crosshair);

  const capture = svgEl("rect", { x: 0, y: 0, width: CHART_W, height: CHART_H, class: "metric-capture" });
  svg.appendChild(capture);

  function nearestIndex(evt) {
    const rect = svg.getBoundingClientRect();
    const relX = ((evt.clientX - rect.left) / rect.width) * CHART_W;
    const idx = Math.round(((relX - CHART_PAD.l) / plotW) * (xs.length - 1));
    return Math.max(0, Math.min(xs.length - 1, idx));
  }

  capture.addEventListener("mousemove", (evt) => {
    const idx = nearestIndex(evt);
    crosshair.setAttribute("x1", xAt(idx));
    crosshair.setAttribute("x2", xAt(idx));
    crosshair.style.visibility = "visible";
    const p = points[idx];
    const pa = pointsAfter && pointsAfter[idx];
    const b = band && band[idx];
    const valueLines = pointsAfter
      ? `<div class="tt-meta">Before CM: ${p.y != null ? format(p.y) : "n/a"}</div>` +
        `<div class="tt-meta">After CM: ${pa && pa.y != null ? format(pa.y) : "n/a"}</div>`
      : `<div class="tt-meta">${escapeHtml(title)}: ${p.y != null ? format(p.y) : "n/a"}</div>`;
    showTooltip(
      `<strong>Resolution ${escapeHtml(xs[idx])}</strong>` +
      valueLines +
      (b && b.lo != null && b.hi != null
        ? `<div class="tt-meta">25th–75th percentile: ${format(b.lo)} – ${format(b.hi)}</div>` : "")
    );
    positionTooltipAt(evt);
  });
  capture.addEventListener("mouseleave", () => {
    crosshair.style.visibility = "hidden";
    hideTooltipEl();
  });
  if (onPointClick) {
    capture.style.cursor = "pointer";
    capture.addEventListener("click", (evt) => onPointClick(xs[nearestIndex(evt)]));
  }

  wrap.appendChild(svg);
  if (legend && legend.length) {
    const leg = document.createElement("div");
    leg.className = "metric-band-legend";
    leg.innerHTML = legend.map((item) =>
      `<span class="mbl-item"><i style="background:${item.color}"></i>${escapeHtml(item.label)}</span>`).join("");
    wrap.appendChild(leg);
  }
  container.appendChild(wrap);
}

// Clicking any chart point recolors the map by that resolution's communities
// (switching "Color by" to Community/Integration if it isn't already one of
// those, so the effect is immediately visible).
function onResolutionPointClick(resolution) {
  applyCommunityResolution(resolution);
  if (state.colorBy !== "community" && state.colorBy !== "integration") {
    state.colorBy = "community";
    const sel = document.getElementById("color-by");
    if (sel) sel.value = "community";
    renderGroupLabels();
    state.renderer.refresh();
  }
}

function renderResolutionMetricsPanel() {
  const grid = document.getElementById("metrics-grid");
  if (!grid || !state.resolutionMetrics) return;
  grid.innerHTML = "";

  const rows = state.resolutionMetrics.resolutions; // already sorted by resolution
  const xs = rows.map((r) => String(r.resolution));
  const series = (field) => rows.map((r, i) => ({ x: xs[i], y: r[field] }));

  // Optional "after CM" overlay: the same whole-graph metrics scored on the
  // Connectivity-Modifier-remediated partition, matched to each resolution key so
  // it stays aligned with the before series' x axis.
  const afterRows = state.resolutionMetricsAfterCm && state.resolutionMetricsAfterCm.resolutions;
  const afterByRes = afterRows ? new Map(afterRows.map((r) => [String(r.resolution), r])) : null;
  const seriesAfter = (field) =>
    afterByRes ? xs.map((x) => ({ x, y: afterByRes.get(x) ? (afterByRes.get(x)[field] ?? null) : null })) : undefined;
  const beforeAfterLegend = afterByRes
    ? [{ label: "Before CM", color: "var(--accent)" }, { label: "After CM", color: "var(--accent-after)" }]
    : undefined;

  const pct = (y) => `${Math.round(y * 100)}%`;
  const num = (y) => y.toLocaleString(undefined, { maximumFractionDigits: 2 });
  const count = (y) => Math.round(y).toLocaleString();

  // Contiguous runs of is_on_resolution_plateau, as [firstIdx, lastIdx] bands.
  const plateauBands = [];
  let start = null;
  rows.forEach((r, i) => {
    if (r.is_on_resolution_plateau && start === null) start = i;
    if (!r.is_on_resolution_plateau && start !== null) { plateauBands.push({ i0: start, i1: i - 1 }); start = null; }
  });
  if (start !== null) plateauBands.push({ i0: start, i1: rows.length - 1 });

  // After CM, count real communities only. The after-CM quality rows count every
  // removed paper as its own singleton (so before/after share denominators),
  // which would make "communities after" read in the thousands.
  const summary = state.connectivitySummary && state.connectivitySummary.by_resolution;
  const communitiesAfter = summary
    ? xs.map((x) => ({ x, y: summary[x] ? summary[x].after.all.communities : null }))
    : undefined;
  renderLineChart(grid, {
    title: "Communities found",
    hint: summary
      ? "Leiden/CPM communities, all sizes (before), and the well-connected communities the Connectivity Modifier keeps (after)"
      : "Number of Leiden/CPM communities detected",
    unit: "communities", points: series("number_of_communities"), pointsAfter: communitiesAfter,
    legend: communitiesAfter ? beforeAfterLegend : undefined, format: count, onPointClick: onResolutionPointClick,
  });
  const legendKey = state.connectivitySummary && state.connectivitySummary.legend_population;
  if (summary && legendKey) {
    const legendPopulation = state.connectivitySummary.populations.find((p) => p.key === legendKey);
    renderLineChart(grid, {
      title: legendPopulation ? `Communities of ${legendPopulation.label}` : "Communities in the legend",
      hint: "The communities named in the legend, before and after the Connectivity Modifier",
      unit: "communities",
      points: xs.map((x) => ({ x, y: summary[x] ? summary[x].before[legendKey].communities : null })),
      pointsAfter: xs.map((x) => ({ x, y: summary[x] ? summary[x].after[legendKey].communities : null })),
      legend: beforeAfterLegend, format: count, onPointClick: onResolutionPointClick,
    });
  }
  renderLineChart(grid, {
    title: "Modularity", hint: "Newman–Girvan modularity of the partition",
    unit: "modularity (unitless)", points: series("modularity"), pointsAfter: seriesAfter("modularity"),
    legend: beforeAfterLegend, format: num, onPointClick: onResolutionPointClick,
  });
  renderLineChart(grid, {
    title: "Constant Potts model score", hint: "The objective Leiden actually optimizes here",
    unit: "score (unitless)", points: series("constant_potts_model_score"),
    pointsAfter: seriesAfter("constant_potts_model_score"), legend: beforeAfterLegend,
    format: num, onPointClick: onResolutionPointClick,
  });
  renderLineChart(grid, {
    title: "Coverage", hint: "Share of all citations that stay within a community",
    unit: "% of all citations", points: series("intra_community_edge_fraction"),
    pointsAfter: seriesAfter("intra_community_edge_fraction"), legend: beforeAfterLegend,
    format: pct, onPointClick: onResolutionPointClick,
  });
  renderLineChart(grid, {
    title: "Surprise", hint: "How unlikely this partition's density is under a random null (higher = less likely by chance)",
    unit: "surprise (nats)", points: series("surprise"), pointsAfter: seriesAfter("surprise"),
    legend: beforeAfterLegend, format: num, onPointClick: onResolutionPointClick,
  });
  renderLineChart(grid, {
    title: "Significance", hint: "Density excess vs. a random graph, summed over communities (undirected only)",
    unit: "significance (nats)", points: series("significance"), pointsAfter: seriesAfter("significance"),
    legend: beforeAfterLegend, format: num, onPointClick: onResolutionPointClick,
  });
  renderLineChart(grid, {
    title: "Adjacent-resolution stability", hint: "NMI between each resolution and the next — shaded = a stable plateau",
    unit: "NMI (0–1)", points: rows.map((r, i) => ({ x: xs[i], y: r.resolution_plateau_nmi_with_next })),
    format: num, thresholdY: 0.9, bands: plateauBands, onPointClick: onResolutionPointClick,
  });
  renderLineChart(grid, {
    title: "Cross-seed NMI", hint: "Agreement with 5 Leiden re-runs at other random seeds (1.0 = perfectly reproducible)",
    unit: "NMI (0–1)", points: series("cross_seed_normalized_mutual_information"), format: num, onPointClick: onResolutionPointClick,
  });
  renderLineChart(grid, {
    title: "Cross-seed variation of information", hint: "Distance from those re-runs, in nats (lower = more reproducible)",
    unit: "distance (nats)", points: series("cross_seed_variation_of_information"), format: num, onPointClick: onResolutionPointClick,
  });

  renderConnectivityPanels();
}

// ── At the selected resolution: what the Connectivity Modifier did ─────────────
// Driven by connectivity_summary.json: communities and papers before/after in
// explicit size populations, where the removed papers went, and what happened to
// the communities of each original size. Follows the map's resolution.
// Every paper lands in exactly one part; parts are grouped by WHY a paper left.
// `floor` is the Connectivity Modifier's size floor (connectivity_summary.json).
function paperFateGroups(floor) {
  return [
    {
      label: "Kept",
      note: `in a well-connected community of ${floor} or more papers`,
      parts: [{ key: "kept", label: "Kept", color: "var(--accent)" }],
    },
    {
      label: "In groups too small to count",
      note: `under ${floor} papers, dropped without any cut being tested`,
      parts: [
        { key: "in_singletons", label: "Alone (Leiden gave the paper no community)", color: "#8a94a6" },
        { key: "in_communities_below_floor", label: `In a group of 2–${floor - 1} papers`, color: "#5d6678" },
      ],
    },
    {
      label: "Removed by the well-connectedness test",
      note: `the community had ${floor}+ papers but failed the minimum-cut test`,
      parts: [
        { key: "in_communities_dissolved_by_cuts", label: `Whole community dissolved (every piece left was under ${floor})`, color: "#e0a34b" },
        { key: "trimmed_from_surviving_communities", label: "Trimmed off a community that survived", color: "#e06c9f" },
      ],
    },
  ];
}
const OUTCOMES = [
  { key: "unchanged", label: "Unchanged" },
  { key: "trimmed", label: "Trimmed" },
  { key: "split", label: "Split" },
  { key: "dissolved", label: "Dissolved" },
];

function renderConnectivitySummary() {
  const section = document.getElementById("cm-summary-section");
  const body = document.getElementById("cm-summary-body");
  const cs = state.connectivitySummary;
  if (!section || !body || !cs || state.communityResolution == null) return;
  const key = String(state.communityResolution);
  const s = cs.by_resolution[key];
  if (!s) { section.hidden = true; return; }
  section.hidden = false;

  const n = (v) => Math.round(v).toLocaleString();
  const pct = (v, of) => `${((100 * v) / of).toFixed(1)}%`;
  const total = s.papers_total;
  const floor = cs.minimum_size;
  const isDefault = key === String(state.defaultCommunityResolution);
  document.getElementById("cm-summary-title").textContent =
    `At resolution ${key}${isDefault ? " (the map's default)" : ""}: before and after the Connectivity Modifier`;

  // Stability of this resolution's partition, from the quality metrics.
  const stability = document.getElementById("cm-summary-stability");
  const rm = currentResolutionMetrics();
  if (stability && rm) {
    const next = rm.resolution_plateau_nmi_with_next, prev = rm.resolution_plateau_nmi_with_previous;
    const seeds = rm.cross_seed_normalized_mutual_information;
    const fmt = (v) => (v == null || Number.isNaN(v) ? "n/a" : v.toFixed(3));
    stability.innerHTML =
      `<strong>Stability:</strong> ${rm.is_on_resolution_plateau ? "on" : "<strong>not</strong> on"} the stable plateau ` +
      `(agreement with the neighbouring resolutions, NMI ${fmt(prev)} below and ${fmt(next)} above; the plateau needs 0.9 on one side). ` +
      `Agreement with 5 re-runs at other random seeds: NMI ${fmt(seeds)}.`;
  }

  const rows = cs.populations.map((p) => {
    const b = s.before[p.key], a = s.after[p.key];
    const cell = (c) => `<td class="num">${n(c.communities)}</td><td class="num dim">${n(c.papers)}</td>`;
    return `<tr><th scope="row">${escapeHtml(p.label)}</th>${cell(b)}${cell(a)}</tr>`;
  }).join("");
  const table = `
    <div class="metric-tile cm-tile">
      <div class="metric-tile-title">Communities and papers</div>
      <table class="cm-table">
        <thead>
          <tr><th></th><th colspan="2">Before (all ${n(total)} papers)</th><th colspan="2">After (${n(s.papers_kept)} papers kept)</th></tr>
          <tr class="sub"><th>Population</th><th>communities</th><th>papers</th><th>communities</th><th>papers</th></tr>
        </thead>
        <tbody>${rows}</tbody>
      </table>
    </div>`;

  // Where the papers went: one 100% bar over the whole corpus.
  const valueOf = (key) => (key === "kept" ? s.papers_kept : s.removed_papers[key]);
  const groups = paperFateGroups(floor).map((g) => {
    const parts = g.parts.map((p) => ({ ...p, value: valueOf(p.key) }));
    return { ...g, parts, value: parts.reduce((acc, p) => acc + p.value, 0) };
  });
  const bar = groups.flatMap((g) => g.parts).filter((p) => p.value > 0).map((p) =>
    `<span class="cm-bar-seg" style="width:${(100 * p.value) / total}%;background:${p.color}"
       title="${escapeHtml(p.label)}: ${n(p.value)} papers (${pct(p.value, total)})"></span>`).join("");
  const legendRow = (cls, swatch, label, value) => `
    <div class="cm-legend-row ${cls}">${swatch}<span>${label}</span>
      <span class="num">${n(value)}</span><span class="num dim">${pct(value, total)}</span></div>`;
  const legend = groups.map((g) => g.parts.length === 1
    ? legendRow("cm-legend-group", `<i style="background:${g.parts[0].color}"></i>`,
        `${escapeHtml(g.label)} <span class="dim">— ${escapeHtml(g.note)}</span>`, g.value)
    : legendRow("cm-legend-group", "<i class=\"cm-legend-blank\"></i>",
        `${escapeHtml(g.label)} <span class="dim">— ${escapeHtml(g.note)}</span>`, g.value) +
      g.parts.map((p) => legendRow("cm-legend-part", `<i style="background:${p.color}"></i>`, escapeHtml(p.label), p.value)).join(""),
  ).join("");
  const papers = `
    <div class="metric-tile cm-tile">
      <div class="metric-tile-title">Where the ${n(total)} papers went</div>
      <div class="metric-tile-hint">The Connectivity Modifier keeps a community only if it has at least ${floor} papers
        (the size floor) and its minimum edge cut is above log<sub>10</sub>(size). A failing community is cut,
        its pieces are re-clustered, and pieces under ${floor} papers are dropped.</div>
      <div class="cm-bar">${bar}</div>
      <div class="cm-legend">${legend}</div>
    </div>`;

  // What happened to the communities of each original size.
  const bandLabel = Object.fromEntries(cs.origin_bands.map((b) => [b.key, b.label]));
  const outcomeRows = s.outcome_by_origin_size.map((o) => {
    const bandTotal = OUTCOMES.reduce((acc, oc) => acc + o[oc.key], 0);
    return `<tr><th scope="row">${escapeHtml(bandLabel[o.band])}</th><td class="num">${n(bandTotal)}</td>` +
      OUTCOMES.map((oc) => `<td class="num${o[oc.key] ? "" : " dim"}">${n(o[oc.key])}</td>`).join("") + "</tr>";
  }).join("");
  const sums = OUTCOMES.map((oc) => s.outcome_by_origin_size.reduce((acc, o) => acc + o[oc.key], 0));
  const outcomes = `
    <div class="metric-tile cm-tile">
      <div class="metric-tile-title">What happened to each original community</div>
      <div class="metric-tile-hint">Leiden communities by their size before the Connectivity Modifier. A split community
        becomes two or more well-connected ones, so after = unchanged + trimmed + the pieces of the split ones
        (${n(s.after.all.communities)} here).</div>
      <table class="cm-table">
        <thead><tr><th>Original size</th><th>communities</th>${OUTCOMES.map((oc) => `<th>${oc.label}</th>`).join("")}</tr></thead>
        <tbody>${outcomeRows}</tbody>
        <tfoot><tr><th scope="row">All</th><td class="num">${n(sums.reduce((a, b) => a + b, 0))}</td>${sums.map((v) => `<td class="num">${n(v)}</td>`).join("")}</tr></tfoot>
      </table>
    </div>`;

  body.innerHTML = `<div class="cm-summary-grid">${table}${papers}${outcomes}</div>`;
}

// ── Well-connectedness diagnostic + Connectivity Modifier before/after ────────
// Driven by connectivity_metrics.json (community_connectivity_metrics.py +
// community_connectivity_modifier.py). The section stays hidden if that file is
// absent, so datasets without the connectivity DAGs are unaffected.
function renderConnectivityPanels() {
  const section = document.getElementById("view-connectivity-section");
  const grid = document.getElementById("connectivity-grid");
  const cm = state.connectivityMetrics;
  if (!section || !grid || !cm || !cm.resolutions || !cm.resolutions.length) return;
  grid.innerHTML = "";
  section.hidden = false;

  const rows = cm.resolutions.slice().sort((a, b) => a.resolution - b.resolution);
  const xs = rows.map((r) => String(r.resolution));
  const series = (field) => rows.map((r, i) => ({ x: xs[i], y: r[field] }));
  const beforeAfterLegend = [
    { label: "Before CM", color: "var(--accent)" }, { label: "After CM", color: "var(--accent-after)" }];

  const pct = (y) => `${Math.round(y * 100)}%`;
  const num = (y) => y.toLocaleString(undefined, { maximumFractionDigits: 2 });

  // Well-connected % of substantive communities (diagnostic on the original
  // partition). After CM it is 100% by construction, so no second line.
  renderLineChart(grid, {
    title: "Well-connected communities",
    hint: "Share of substantive communities whose minimum edge cut exceeds log10(n). After CM this is 100% by construction.",
    unit: "% of substantive", points: series("fraction_well_connected_over_substantive_communities"),
    format: pct, onPointClick: onResolutionPointClick,
  });

  // Node coverage: share of papers in a kept community, before vs. after CM.
  const floor = state.connectivitySummary ? state.connectivitySummary.minimum_size : null;
  renderLineChart(grid, {
    title: floor ? `Papers in communities of ${floor} or more` : "Papers in communities at the size floor",
    hint: `Before: papers whose Leiden community reaches the Connectivity Modifier's size floor${floor ? ` (${floor} papers)` : ""}, so it already leaves out singletons and small fragments. After: papers the Connectivity Modifier keeps. The gap is the papers trimmed or dissolved by the minimum-cut criterion.`,
    unit: "% of papers", points: series("node_coverage_before_in_communities_at_least_min_size"),
    pointsAfter: series("node_coverage_after"), legend: beforeAfterLegend, format: pct, onPointClick: onResolutionPointClick,
  });

  // Median minimum edge cut of substantive communities.
  renderLineChart(grid, {
    title: "Median minimum edge cut",
    hint: "Median minimum edge cut of substantive communities — how many citations must be cut to split the typical one.",
    unit: "edges", points: series("median_minimum_edge_cut_size_over_substantive_communities"),
    format: num, onPointClick: onResolutionPointClick,
  });

  // How CM transformed each substantive community (the Fig. 3 taxonomy).
  const taxonomyBands = [
    { label: "Extant", color: "#4a9d7f" },
    { label: "Reduced", color: "#e0a34b" },
    { label: "Split", color: "#7c74d6" },
    { label: "Degraded", color: "#8a94a6" },
  ];
  const taxonomyRows = rows.map((r) => ({
    resolution: String(r.resolution),
    counts: [
      r.number_of_substantive_communities_extant, r.number_of_substantive_communities_reduced,
      r.number_of_substantive_communities_split, r.number_of_substantive_communities_degraded,
    ],
    total: r.number_of_original_substantive_communities,
  }));
  renderStackedBars(grid, {
    title: "What the Connectivity Modifier did to the communities of 30 or more papers",
    hint: "Extant (unchanged), reduced (trimmed), split (≥2 well-connected pieces), degraded (dissolved below the size floor). The summary at the top covers every size.",
    rows: taxonomyRows, bands: taxonomyBands, onBarClick: onResolutionPointClick,
  });
}

// ── Per-community health: real communities or artifacts? ──────────────────
// Most "communities" Leiden reports are singletons or 2-3 paper fragments, and
// no descriptive metric flags them: a 2-paper mutually-citing clique has
// internal edge density 1.0, which looks perfect. These views separate the
// artifact mass from the real structure, using the size-aware
// internal_edge_surprise score plus size composition.
//
// Size bands are ORDERED, so they take a sequential single-hue ramp (dim ->
// bright on this dark surface), not categorical hues. Validated for lightness
// monotonicity and >= 3:1 contrast against the panel surface.
const SUBSTANTIVE_MIN_SIZE = 30;
const SIZE_BANDS = [
  { key: "singleton", label: "Singleton (1 paper)", color: "#586b92" },
  { key: "tiny", label: "Tiny (2–3)", color: "#4a7cc0" },
  { key: "small", label: "Small (4–29)", color: "#5aa2e8" },
  { key: "substantive", label: `Substantive (${SUBSTANTIVE_MIN_SIZE}+)`, color: "#96d3ff" },
];

function sizeBandIndex(size) {
  if (size <= 1) return 0;
  if (size <= 3) return 1;
  if (size < SUBSTANTIVE_MIN_SIZE) return 2;
  return 3;
}

const HEALTH_METRICS = {
  internal_edge_surprise: {
    label: "Internal edge surprise",
    unit: "surprise (nats)",
    hint: "How unlikely this community's internal citations are by chance. Size-aware: a 2-paper clique scores ~7 even at density 1.0.",
    format: (y) => y.toLocaleString(undefined, { maximumFractionDigits: 1 }),
    logY: true,
  },
  internal_edge_density: {
    label: "Internal edge density",
    unit: "density (0–1)",
    hint: "Internal citations over possible ordered pairs. Misleadingly perfect for tiny communities.",
    format: (y) => y.toFixed(3),
    logY: false,
  },
  conductance: {
    label: "Conductance",
    unit: "conductance (0–1)",
    hint: "Share of the community's citation links that cross its boundary. Lower = more insular. Exactly 1.0 for every singleton.",
    format: (y) => y.toFixed(3),
    logY: false,
  },
};

// The distribution arrays for the active resolution, as an array of per-community
// objects (small enough at ~2.5k communities to materialize on each render).
function currentDistribution() {
  const cd = state.communityDistributions;
  if (!cd || state.communityResolution == null) return null;
  const d = cd.by_resolution[String(state.communityResolution)];
  if (!d) return null;
  return d.community_size.map((size, i) => ({
    community_id: d.community_id[i],
    community_size: size,
    conductance: d.conductance[i],
    internal_edge_density: d.internal_edge_density[i],
    internal_edge_surprise: d.internal_edge_surprise[i],
  }));
}

function percentileOfSorted(sorted, p) {
  if (!sorted.length) return null;
  const idx = (sorted.length - 1) * p;
  const lo = Math.floor(idx), hi = Math.ceil(idx);
  return lo === hi ? sorted[lo] : sorted[lo] + (sorted[hi] - sorted[lo]) * (idx - lo);
}

// ── Composition: how much of each partition is artifact? ──────────────────
// Stacked bar per resolution, segments in fixed band order, 2px surface gaps.
function renderStackedBars(container, opts) {
  const { title, hint, rows, onBarClick } = opts;
  // Segments default to the community size bands, but any {label,color} list works
  // (e.g. the Connectivity Modifier's extant/reduced/split/degraded taxonomy).
  const bands = opts.bands || SIZE_BANDS;
  const W = 300, H = 200, PAD = { l: 46, r: 12, t: 12, b: 42 };
  const plotW = W - PAD.l - PAD.r, plotH = H - PAD.t - PAD.b;

  const wrap = document.createElement("div");
  wrap.className = "metric-tile metric-tile-wide";
  const head = document.createElement("div");
  head.className = "metric-tile-title";
  head.textContent = title;
  wrap.appendChild(head);
  if (hint) {
    const p = document.createElement("div");
    p.className = "metric-tile-hint";
    p.textContent = hint;
    wrap.appendChild(p);
  }

  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "metric-chart" });
  const maxTotal = Math.max(...rows.map((r) => r.total));
  const yAt = (v) => PAD.t + plotH - (v / maxTotal) * plotH;
  const bandW = plotW / rows.length;
  const barW = Math.min(26, bandW * 0.62);

  // Y axis: 0 / mid / max communities.
  for (const tv of [maxTotal, maxTotal / 2, 0]) {
    const y = yAt(tv);
    svg.appendChild(svgEl("line", { x1: PAD.l, y1: y, x2: PAD.l + plotW, y2: y, class: "metric-gridline" }));
    const lab = svgEl("text", { x: PAD.l - 5, y: y + 3, class: "metric-tick", "text-anchor": "end" });
    lab.textContent = compactNumber(tv) ?? String(Math.round(tv));
    svg.appendChild(lab);
  }
  const yTitle = svgEl("text", {
    x: 11, y: PAD.t + plotH / 2, class: "metric-axis-title",
    "text-anchor": "middle", transform: `rotate(-90 11 ${PAD.t + plotH / 2})`,
  });
  yTitle.textContent = "communities";
  svg.appendChild(yTitle);
  svg.appendChild(svgEl("line", { x1: PAD.l, y1: PAD.t + plotH, x2: PAD.l + plotW, y2: PAD.t + plotH, class: "metric-axis" }));

  const labelStep = Math.max(1, Math.ceil(rows.length / 5));
  rows.forEach((row, i) => {
    const cx = PAD.l + bandW * (i + 0.5);
    let cursor = 0;
    bands.forEach((band, b) => {
      const count = row.counts[b];
      if (!count) return;
      const y0 = yAt(cursor), y1 = yAt(cursor + count);
      // 2px surface gap between stacked segments (skill: spacers), never
      // shrinking a segment out of existence.
      const h = Math.max(1, y0 - y1 - (cursor > 0 ? 2 : 0));
      const rect = svgEl("rect", {
        x: cx - barW / 2, y: y1, width: barW, height: h, rx: 1,
        fill: band.color, class: "metric-bar-seg",
      });
      rect.addEventListener("mouseenter", () => showTooltip(
        `<strong>Resolution ${escapeHtml(row.resolution)}</strong>` +
        `<div class="tt-meta">${escapeHtml(band.label)}: ${count.toLocaleString()} of ` +
        `${row.total.toLocaleString()} communities (${(100 * count / row.total).toFixed(1)}%)</div>` +
        (row.nodeShares ? `<div class="tt-meta">holding ${row.nodeShares[b].toFixed(1)}% of papers</div>` : "")));
      rect.addEventListener("mousemove", positionTooltipAt);
      rect.addEventListener("mouseleave", hideTooltipEl);
      if (onBarClick) {
        rect.style.cursor = "pointer";
        rect.addEventListener("click", () => onBarClick(row.resolution));
      }
      svg.appendChild(rect);
      cursor += count;
    });
    if (i % labelStep === 0 || i === rows.length - 1) {
      const lab = svgEl("text", { x: cx, y: PAD.t + plotH + 13, class: "metric-tick", "text-anchor": "middle" });
      lab.textContent = row.resolution;
      svg.appendChild(lab);
    }
  });
  const xTitle = svgEl("text", { x: PAD.l + plotW / 2, y: H - 3, class: "metric-axis-title", "text-anchor": "middle" });
  xTitle.textContent = "Resolution";
  svg.appendChild(xTitle);
  wrap.appendChild(svg);

  // Legend: identity is never colour-alone.
  const legend = document.createElement("div");
  legend.className = "metric-band-legend";
  legend.innerHTML = bands.map((b) =>
    `<span class="mbl-item"><i style="background:${b.color}"></i>${escapeHtml(b.label)}</span>`).join("");
  wrap.appendChild(legend);
  container.appendChild(wrap);
}

// ── Histogram of one metric at the selected resolution ────────────────────
function renderHistogram(container, opts) {
  const { title, hint, values, unit, format, excludedNote } = opts;
  const W = 300, H = 190, PAD = { l: 46, r: 12, t: 12, b: 42 };
  const plotW = W - PAD.l - PAD.r, plotH = H - PAD.t - PAD.b;
  if (!values.length) return;

  const lo = Math.min(...values), hi = Math.max(...values);
  const nBins = 24;
  const span = hi - lo || 1;
  const counts = new Array(nBins).fill(0);
  for (const v of values) {
    counts[Math.min(nBins - 1, Math.floor(((v - lo) / span) * nBins))] += 1;
  }
  const maxCount = Math.max(...counts);

  const wrap = document.createElement("div");
  wrap.className = "metric-tile";
  const head = document.createElement("div");
  head.className = "metric-tile-title";
  head.textContent = title;
  wrap.appendChild(head);
  if (hint) {
    const p = document.createElement("div");
    p.className = "metric-tile-hint";
    p.textContent = hint;
    wrap.appendChild(p);
  }

  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "metric-chart" });
  const yAt = (c) => PAD.t + plotH - (c / maxCount) * plotH;
  for (const tv of [maxCount, maxCount / 2, 0]) {
    const y = yAt(tv);
    svg.appendChild(svgEl("line", { x1: PAD.l, y1: y, x2: PAD.l + plotW, y2: y, class: "metric-gridline" }));
    const lab = svgEl("text", { x: PAD.l - 5, y: y + 3, class: "metric-tick", "text-anchor": "end" });
    lab.textContent = compactNumber(tv) ?? String(Math.round(tv));
    svg.appendChild(lab);
  }
  const yTitle = svgEl("text", {
    x: 11, y: PAD.t + plotH / 2, class: "metric-axis-title",
    "text-anchor": "middle", transform: `rotate(-90 11 ${PAD.t + plotH / 2})`,
  });
  yTitle.textContent = "communities";
  svg.appendChild(yTitle);

  const barW = plotW / nBins;
  counts.forEach((c, i) => {
    if (!c) return;
    const y = yAt(c);
    const rect = svgEl("rect", {
      x: PAD.l + i * barW + 1, y, width: Math.max(1, barW - 2),
      height: PAD.t + plotH - y, rx: 1, class: "metric-hist-bar",
    });
    const binLo = lo + (i / nBins) * span, binHi = lo + ((i + 1) / nBins) * span;
    rect.addEventListener("mouseenter", () => showTooltip(
      `<strong>${format(binLo)} – ${format(binHi)}</strong>` +
      `<div class="tt-meta">${c.toLocaleString()} communities (${(100 * c / values.length).toFixed(1)}%)</div>`));
    rect.addEventListener("mousemove", positionTooltipAt);
    rect.addEventListener("mouseleave", hideTooltipEl);
    svg.appendChild(rect);
  });

  svg.appendChild(svgEl("line", { x1: PAD.l, y1: PAD.t + plotH, x2: PAD.l + plotW, y2: PAD.t + plotH, class: "metric-axis" }));
  [[lo, PAD.l, "start"], [hi, PAD.l + plotW, "end"]].forEach(([v, x, anchor]) => {
    const lab = svgEl("text", { x, y: PAD.t + plotH + 13, class: "metric-tick", "text-anchor": anchor });
    lab.textContent = format(v);
    svg.appendChild(lab);
  });
  const xTitle = svgEl("text", { x: PAD.l + plotW / 2, y: H - 3, class: "metric-axis-title", "text-anchor": "middle" });
  xTitle.textContent = unit;
  svg.appendChild(xTitle);
  wrap.appendChild(svg);

  const note = document.createElement("div");
  note.className = "metric-tile-note";
  note.textContent = `${values.length.toLocaleString()} communities shown` + (excludedNote ? ` · ${excludedNote}` : "");
  wrap.appendChild(note);
  container.appendChild(wrap);
}

// ── Size vs health scatter: the clearest real-vs-artifact separation ───────
function renderScatter(container, opts) {
  const { title, hint, points, yUnit, yFormat, logY, thresholdY, thresholdLabel, excludedNote } = opts;
  const W = 300, H = 200, PAD = { l: 46, r: 12, t: 12, b: 42 };
  const plotW = W - PAD.l - PAD.r, plotH = H - PAD.t - PAD.b;
  if (!points.length) return;

  // x is log10(size): community sizes span 1 -> ~2,400, so a linear axis would
  // pile every small community onto the left edge.
  const xs = points.map((p) => Math.log10(Math.max(1, p.community_size)));
  const xLo = Math.min(...xs), xHi = Math.max(...xs);
  const yTransform = (v) => (logY ? Math.log10(Math.max(v, 0.1)) : v);
  const ys = points.map((p) => yTransform(p.y));
  const yLo = Math.min(...ys), yHi = Math.max(...ys);
  const xAt = (v) => PAD.l + ((v - xLo) / (xHi - xLo || 1)) * plotW;
  const yAt = (v) => PAD.t + plotH - ((v - yLo) / (yHi - yLo || 1)) * plotH;

  const wrap = document.createElement("div");
  wrap.className = "metric-tile metric-tile-wide";
  const head = document.createElement("div");
  head.className = "metric-tile-title";
  head.textContent = title;
  wrap.appendChild(head);
  if (hint) {
    const p = document.createElement("div");
    p.className = "metric-tile-hint";
    p.textContent = hint;
    wrap.appendChild(p);
  }

  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "metric-chart" });
  for (const t of [1, 0.5, 0]) {
    const y = PAD.t + plotH * (1 - t);
    svg.appendChild(svgEl("line", { x1: PAD.l, y1: y, x2: PAD.l + plotW, y2: y, class: "metric-gridline" }));
    const raw = yLo + (yHi - yLo) * t;
    const lab = svgEl("text", { x: PAD.l - 5, y: y + 3, class: "metric-tick", "text-anchor": "end" });
    const value = logY ? Math.pow(10, raw) : raw;
    lab.textContent = compactNumber(value) ?? yFormat(value);
    svg.appendChild(lab);
  }
  const yTitle = svgEl("text", {
    x: 11, y: PAD.t + plotH / 2, class: "metric-axis-title",
    "text-anchor": "middle", transform: `rotate(-90 11 ${PAD.t + plotH / 2})`,
  });
  yTitle.textContent = yUnit + (logY ? ", log" : "");
  svg.appendChild(yTitle);

  if (thresholdY != null && thresholdY > 0) {
    const ty = yAt(yTransform(thresholdY));
    if (ty > PAD.t && ty < PAD.t + plotH) {
      svg.appendChild(svgEl("line", { x1: PAD.l, y1: ty, x2: PAD.l + plotW, y2: ty, class: "metric-threshold" }));
      const lab = svgEl("text", { x: PAD.l + plotW, y: ty - 3, class: "metric-tick", "text-anchor": "end" });
      lab.textContent = thresholdLabel || "";
      svg.appendChild(lab);
    }
  }

  for (const p of points) {
    const band = SIZE_BANDS[sizeBandIndex(p.community_size)];
    const dot = svgEl("circle", {
      cx: xAt(Math.log10(Math.max(1, p.community_size))), cy: yAt(yTransform(p.y)),
      r: 2.2, fill: band.color, class: "metric-scatter-dot",
    });
    dot.addEventListener("mouseenter", () => showTooltip(
      `<strong>Community ${p.community_id}</strong>` +
      `<div class="tt-meta">${p.community_size.toLocaleString()} papers · ${escapeHtml(band.label)}</div>` +
      `<div class="tt-meta">${escapeHtml(yUnit)}: ${yFormat(p.y)}</div>`));
    dot.addEventListener("mousemove", positionTooltipAt);
    dot.addEventListener("mouseleave", hideTooltipEl);
    svg.appendChild(dot);
  }

  svg.appendChild(svgEl("line", { x1: PAD.l, y1: PAD.t + plotH, x2: PAD.l + plotW, y2: PAD.t + plotH, class: "metric-axis" }));
  for (const tick of [xLo, (xLo + xHi) / 2, xHi]) {
    const lab = svgEl("text", { x: xAt(tick), y: PAD.t + plotH + 13, class: "metric-tick", "text-anchor": "middle" });
    lab.textContent = Math.round(Math.pow(10, tick)).toLocaleString();
    svg.appendChild(lab);
  }
  const xTitle = svgEl("text", { x: PAD.l + plotW / 2, y: H - 3, class: "metric-axis-title", "text-anchor": "middle" });
  xTitle.textContent = "Community size (papers, log)";
  svg.appendChild(xTitle);
  wrap.appendChild(svg);

  const legend = document.createElement("div");
  legend.className = "metric-band-legend";
  legend.innerHTML = SIZE_BANDS.map((b) =>
    `<span class="mbl-item"><i style="background:${b.color}"></i>${escapeHtml(b.label)}</span>`).join("");
  wrap.appendChild(legend);
  if (excludedNote) {
    const note = document.createElement("div");
    note.className = "metric-tile-note";
    note.textContent = excludedNote;
    wrap.appendChild(note);
  }
  container.appendChild(wrap);
}

// ── Headline health numbers for the selected resolution ───────────────────
function renderHealthSummaryStrip() {
  const host = document.getElementById("health-summary");
  if (!host) return;
  const rm = currentResolutionMetrics();
  if (!rm) { host.innerHTML = ""; return; }

  const pct = (v) => (v == null ? "—" : `${(100 * v).toFixed(1)}%`);
  const n = (v) => (v == null ? "—" : Math.round(v).toLocaleString());
  const singletonShareOfCommunities = rm.number_of_communities
    ? rm.number_of_singleton_communities / rm.number_of_communities : null;

  const tiles = [
    {
      value: n(rm.number_of_statistically_dense_communities),
      of: `of ${n(rm.number_of_communities)} communities`,
      label: "Denser than chance",
      note: `Bonferroni-corrected p &lt; 0.05 (surprise &ge; ${rm.statistical_density_surprise_threshold != null ? rm.statistical_density_surprise_threshold.toFixed(1) : "—"} nats)`,
    },
    {
      value: pct(rm.share_of_nodes_in_statistically_dense_communities),
      of: "of all papers",
      label: "Live in those communities",
      note: "The artifact mass is large in count but small in corpus share",
    },
    {
      value: pct(singletonShareOfCommunities),
      of: `= ${pct(rm.share_of_nodes_in_singleton_communities)} of papers`,
      label: "Singletons",
      note: "Why counting communities misleads: most communities, few papers",
    },
    {
      value: rm.conductance_median_over_substantive_communities != null
        ? rm.conductance_median_over_substantive_communities.toFixed(3) : "—",
      of: `over ${n(rm.number_of_substantive_communities)} substantive communities`,
      label: "Median conductance",
      note: "Over all communities this reads 1.0 — the singleton artifact",
    },
  ];

  host.innerHTML = tiles.map((t) => `
    <div class="health-tile">
      <div class="ht-value">${t.value}</div>
      <div class="ht-of">${t.of}</div>
      <div class="ht-label">${t.label}</div>
      <div class="ht-note">${t.note}</div>
    </div>`).join("");
}

// ── Across-resolution health table (also the required table view) ─────────
function renderHealthTable() {
  const host = document.getElementById("health-table");
  if (!host || !state.resolutionMetrics) return;
  const rows = state.resolutionMetrics.resolutions;
  const pct = (v) => (v == null ? "—" : `${(100 * v).toFixed(1)}%`);
  const num = (v, d = 3) => (v == null ? "—" : v.toFixed(d));

  host.innerHTML = `
    <table class="health-table">
      <caption>Per-community health summarized per resolution. Every column names its
        population — an aggregate over <em>all</em> communities is dominated by singletons.</caption>
      <thead><tr>
        <th>Resolution</th><th>Communities</th><th>Denser than chance</th>
        <th>Papers in those</th><th>Singletons</th><th>Papers in singletons</th>
        <th>Median conductance (substantive)</th><th>Median density (size&nbsp;&ge;&nbsp;2)</th>
        <th>Papers in substantive</th>
      </tr></thead>
      <tbody>${rows.map((r) => {
        const active = String(r.resolution) === String(state.communityResolution);
        return `<tr class="${active ? "active" : ""}">
          <th scope="row">${r.resolution}</th>
          <td>${(r.number_of_communities || 0).toLocaleString()}</td>
          <td>${(r.number_of_statistically_dense_communities || 0).toLocaleString()}
              (${pct(r.share_of_communities_that_are_statistically_dense)})</td>
          <td>${pct(r.share_of_nodes_in_statistically_dense_communities)}</td>
          <td>${(r.number_of_singleton_communities || 0).toLocaleString()}</td>
          <td>${pct(r.share_of_nodes_in_singleton_communities)}</td>
          <td>${num(r.conductance_median_over_substantive_communities)}</td>
          <td>${num(r.internal_edge_density_median_over_communities_with_at_least_2_nodes)}</td>
          <td>${pct(r.share_of_nodes_in_substantive_communities)}</td>
        </tr>`;
      }).join("")}</tbody>
    </table>`;
}

// ── Interactive views for the selected resolution ─────────────────────────
function renderSelectedResolutionHealth() {
  const grid = document.getElementById("health-selected-grid");
  if (!grid) return;
  const dist = currentDistribution();
  if (!dist) { grid.innerHTML = ""; return; }

  const singletonCount = dist.filter((d) => d.community_size === 1).length;
  const shown = state.healthExcludeSingletons
    ? dist.filter((d) => d.community_size > 1) : dist;
  const excludedNote = state.healthExcludeSingletons && singletonCount
    ? `${singletonCount.toLocaleString()} singletons excluded`
    : null;
  grid.innerHTML = "";

  const histMetric = HEALTH_METRICS[state.healthHistogramMetric];
  renderHistogram(grid, {
    title: `${histMetric.label} — distribution at resolution ${state.communityResolution}`,
    hint: histMetric.hint,
    values: shown.map((d) => d[state.healthHistogramMetric]),
    unit: histMetric.unit,
    format: histMetric.format,
    excludedNote,
  });

  const rm = currentResolutionMetrics();
  const scatterMetric = HEALTH_METRICS[state.healthScatterMetric];
  renderScatter(grid, {
    title: `Size vs. ${scatterMetric.label.toLowerCase()} at resolution ${state.communityResolution}`,
    hint: "Each dot is one community. Real communities climb with size; artifacts sit low and to the left.",
    points: shown.map((d) => ({ ...d, y: d[state.healthScatterMetric] })),
    yUnit: scatterMetric.unit,
    yFormat: scatterMetric.format,
    logY: scatterMetric.logY,
    thresholdY: state.healthScatterMetric === "internal_edge_surprise" && rm
      ? rm.statistical_density_surprise_threshold : null,
    thresholdLabel: "denser than chance ↑",
    excludedNote,
  });
}

// ── Panel orchestration ───────────────────────────────────────────────────
function renderCommunityHealthPanel() {
  const section = document.getElementById("view-health-section");
  if (!section) return;
  if (!state.communityDistributions || !state.resolutionMetrics) {
    section.hidden = true;
    return;
  }
  section.hidden = false;

  // Composition + percentile ribbons across resolutions (static).
  const acrossGrid = document.getElementById("health-across-grid");
  if (acrossGrid) {
    acrossGrid.innerHTML = "";
    const byRes = state.communityDistributions.by_resolution;
    const resolutions = Object.keys(byRes).sort((a, b) => parseFloat(a) - parseFloat(b));

    const rows = resolutions.map((res) => {
      const sizes = byRes[res].community_size;
      const counts = [0, 0, 0, 0];
      const nodes = [0, 0, 0, 0];
      let totalNodes = 0;
      for (const s of sizes) {
        const b = sizeBandIndex(s);
        counts[b] += 1;
        nodes[b] += s;
        totalNodes += s;
      }
      return {
        resolution: res, counts, total: sizes.length,
        nodeShares: nodes.map((v) => (totalNodes ? 100 * v / totalNodes : 0)),
      };
    });
    renderStackedBars(acrossGrid, {
      title: "What each partition is made of",
      hint: "Communities by size band. Most are singletons or 2–3 paper fragments — the artifact mass that never reaches the map's legend.",
      rows,
      onBarClick: onResolutionPointClick,
    });

    // Percentile ribbons over substantive communities only, so the bands track
    // real structure rather than the singleton pile.
    for (const key of ["internal_edge_surprise", "internal_edge_density", "conductance"]) {
      const meta = HEALTH_METRICS[key];
      const points = resolutions.map((res) => {
        const d = byRes[res];
        const vals = [];
        for (let i = 0; i < d.community_size.length; i += 1) {
          if (d.community_size[i] >= SUBSTANTIVE_MIN_SIZE) vals.push(d[key][i]);
        }
        vals.sort((a, b) => a - b);
        return {
          x: res,
          y: percentileOfSorted(vals, 0.5),
          lo: percentileOfSorted(vals, 0.25),
          hi: percentileOfSorted(vals, 0.75),
        };
      });
      renderLineChart(acrossGrid, {
        title: `${meta.label} of substantive communities`,
        hint: `Median with the 25th–75th percentile band, over communities of ${SUBSTANTIVE_MIN_SIZE}+ papers only.`,
        unit: meta.unit,
        points,
        band: points,
        format: meta.format,
        onPointClick: onResolutionPointClick,
      });
    }
  }

  renderHealthSummaryStrip();
  renderHealthTable();
  renderSelectedResolutionHealth();
}

// Metric pickers + singleton toggle for the selected-resolution views.
function initHealthControls() {
  const hist = document.getElementById("health-histogram-metric");
  const scatter = document.getElementById("health-scatter-metric");
  const toggle = document.getElementById("health-exclude-singletons");
  const options = Object.entries(HEALTH_METRICS)
    .map(([k, m]) => `<option value="${k}">${m.label}</option>`).join("");
  if (hist) {
    hist.innerHTML = options;
    hist.value = state.healthHistogramMetric;
    hist.addEventListener("change", (e) => {
      state.healthHistogramMetric = e.target.value;
      renderSelectedResolutionHealth();
    });
  }
  if (scatter) {
    scatter.innerHTML = options;
    scatter.value = state.healthScatterMetric;
    scatter.addEventListener("change", (e) => {
      state.healthScatterMetric = e.target.value;
      renderSelectedResolutionHealth();
    });
  }
  if (toggle) {
    toggle.checked = state.healthExcludeSingletons;
    toggle.addEventListener("change", (e) => {
      state.healthExcludeSingletons = e.target.checked;
      renderSelectedResolutionHealth();
    });
  }
}

// ── Per-community keyword bars ─────────────────────────────────────────────
// community_keywords.json (build_website.py): resolution -> community id ->
// ranked [{keyword, score}], for every named community. `source` is "pipeline"
// (community_keywords.py: synonym-aware, corrected IDF) or "site" (the quick
// TF-IDF over the papers' own keyword fields that also names the legend).
function keywordItemsFor(resolution, gid) {
  const ck = state.communityKeywords;
  if (!ck || !ck.by_resolution || resolution == null) return null;
  const atRes = ck.by_resolution[String(resolution)];
  const items = atRes && atRes[String(gid)];
  return items && items.length ? items : null;
}

function truncateLabel(s, n) {
  s = String(s);
  return s.length > n ? s.slice(0, n - 1) + "…" : s;
}

// Horizontal bars, one per keyword, longest = the community's top score. Drawn
// to scale within the tile; the full keyword + score is in the hover title.
function renderKeywordBars(container, opts) {
  const { items, color, maxBars = 10 } = opts;
  const shown = items.slice(0, maxBars);
  if (!shown.length) return;
  const W = 300, ROW = 15, PAD = { l: 6, r: 40, t: 4, b: 4 }, LABEL_W = 132;
  const H = PAD.t + PAD.b + shown.length * ROW;
  const barX = PAD.l + LABEL_W;
  const barMax = W - barX - PAD.r;
  const max = Math.max(...shown.map((d) => d.score)) || 1;
  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "keyword-bars" });
  shown.forEach((d, i) => {
    const y = PAD.t + i * ROW;
    const label = svgEl("text", { x: barX - 5, y: y + ROW - 4, class: "kw-label", "text-anchor": "end" });
    label.textContent = truncateLabel(d.keyword, 24);
    const title = svgEl("title", {});
    title.textContent = `${d.keyword}: ${d.score}`;
    label.appendChild(title);
    svg.appendChild(label);
    svg.appendChild(svgEl("rect", { x: barX, y: y + 3, width: barMax, height: ROW - 6, rx: 2, class: "kw-bar-track" }));
    const w = Math.max(1, (d.score / max) * barMax);
    const bar = svgEl("rect", { x: barX, y: y + 3, width: w, height: ROW - 6, rx: 2, class: "kw-bar" });
    if (color) bar.setAttribute("style", `fill:${color}`);
    svg.appendChild(bar);
    const val = svgEl("text", { x: barX + w + 4, y: y + ROW - 4, class: "kw-value" });
    val.textContent = Number(d.score).toFixed(3);
    svg.appendChild(val);
  });
  container.appendChild(svg);
}

// Metrics tab section: one tile per named community at the selected
// resolution (largest first). Hidden when the dataset has no keyword data.
function renderKeywordsSection() {
  const section = document.getElementById("view-keywords-section");
  const grid = document.getElementById("keywords-grid");
  if (!section || !grid) return;
  const res = state.communityResolution;
  const legend = state.groupData.community || {};
  const ids = Object.keys(legend).filter((cid) => keywordItemsFor(res, cid));
  if (!state.communityKeywords || !ids.length) {
    section.hidden = true;
    grid.innerHTML = "";
    return;
  }
  section.hidden = false;
  const meta = document.getElementById("keywords-meta");
  if (meta) {
    const ck = state.communityKeywords;
    const how = ck.source === "pipeline"
      ? "from community_keywords.py (each community's synonym-canonicalised keyword list is one document; corrected IDF)"
      : "computed by the site from the papers' own keyword fields";
    meta.textContent = `${ids.length} named communities at resolution ${res}. Bars are ${ck.score_label || "TF-IDF"} scores ${how}. Click a community's name to open it on the map.`;
  }
  grid.innerHTML = "";
  ids.sort((a, b) => (legend[b].size || 0) - (legend[a].size || 0));
  const cg = citationGrouping();
  for (const cid of ids) {
    const c = legend[cid];
    const tile = document.createElement("div");
    tile.className = "metric-tile";
    const head = document.createElement("div");
    head.className = "keyword-tile-title";
    const swatch = document.createElement("span");
    swatch.className = "swatch";
    swatch.style.background = c.color;
    const btn = document.createElement("button");
    btn.type = "button";
    btn.textContent = c.name;
    btn.title = c.name;
    btn.addEventListener("click", () => { if (cg) openCommunityFromKeywords(cg.key, cid); });
    head.appendChild(swatch);
    head.appendChild(btn);
    tile.appendChild(head);
    const hint = document.createElement("div");
    hint.className = "metric-tile-hint";
    hint.textContent = `${(c.size || 0).toLocaleString()} papers · community ${cid}`;
    tile.appendChild(hint);
    renderKeywordBars(tile, { items: keywordItemsFor(res, cid), color: c.color });
    grid.appendChild(tile);
  }
}

// From a keyword tile to the map: switch to the Graph tab, colour by the
// citation grouping (through the normal Color-by control so every side effect
// runs), then open + frame the community.
function openCommunityFromKeywords(key, gid) {
  document.getElementById("tab-graph")?.click();
  const sel = document.getElementById("color-by");
  if (sel && sel.value !== key) {
    sel.value = key;
    sel.dispatchEvent(new Event("change"));
  }
  showGroupDetail(key, gid);
  frameGroup(key, gid);
}

// ── Figures tab ────────────────────────────────────────────────────────────
// figures.json (build_website.py): { site_graph, figures_dir, figures: [{file,
// kind, graph, resolution, title}] }. Figures are static files copied next to
// the data; the gallery only filters and labels them.
async function setupFigures(cfg) {
  state.figures = null;
  const tab = document.getElementById("tab-figures");
  if (tab) tab.hidden = true;
  let figs = null;
  try {
    figs = await fetch(`${sharedDir(cfg)}/figures.json`).then((r) => (r.ok ? r.json() : null));
  } catch {
    figs = null;
  }
  if (!figs || !Array.isArray(figs.figures) || !figs.figures.length) return;
  state.figures = figs;
  if (tab) tab.hidden = false;
  const cb = document.getElementById("figures-follow-resolution");
  if (cb && !cb.dataset.wired) {
    cb.dataset.wired = "1";
    cb.checked = state.figuresFollowResolution;
    cb.addEventListener("change", (e) => {
      state.figuresFollowResolution = e.target.checked;
      renderFiguresGallery();
    });
  }
  renderFiguresGallery();
}

function renderFiguresGallery() {
  const grid = document.getElementById("figures-grid");
  const count = document.getElementById("figures-count");
  if (!grid) return;
  grid.innerHTML = "";
  const figs = state.figures;
  if (!figs) return;
  const res = state.communityResolution;
  const follow = state.figuresFollowResolution && res != null;
  const base = figs.figures_dir || "figures";
  // A figure "belongs" to this map when it was made on the same graph (or
  // declares none). Figures from another graph can never line up with the
  // dropdown's community ids, so they are always listed -- and marked.
  const sameGraph = (f) => !f.graph || !figs.site_graph || figs.site_graph.includes(f.graph);
  const visible = figs.figures.filter((f) => {
    if (!follow || f.resolution == null || !sameGraph(f)) return true;
    return String(f.resolution) === String(res);
  });
  if (count) count.textContent = `${visible.length} of ${figs.figures.length} figures`;
  if (!visible.length) {
    const p = document.createElement("div");
    p.className = "figures-empty";
    p.textContent = `No figures for resolution ${res}. Untick the box to see all ${figs.figures.length}.`;
    grid.appendChild(p);
    return;
  }
  for (const f of visible) {
    const card = document.createElement("div");
    card.className = "figure-card";
    const title = document.createElement("div");
    title.className = "figure-title";
    title.textContent = f.title || f.file;
    card.appendChild(title);
    const tags = document.createElement("div");
    tags.className = "figure-tags";
    const tag = (text, cls) => {
      const s = document.createElement("span");
      s.className = "figure-tag" + (cls ? " " + cls : "");
      s.textContent = text;
      tags.appendChild(s);
    };
    if (f.kind) tag(f.kind.replace(/-/g, " "));
    if (f.resolution != null) tag(`resolution ${f.resolution}`);
    if (f.graph) tag(sameGraph(f) ? `graph: ${f.graph}` : `other graph: ${f.graph}`, sameGraph(f) ? "" : "other-graph");
    card.appendChild(tags);
    const src = `${base}/${encodeURIComponent(f.file)}`;
    const img = document.createElement("img");
    img.src = src;
    img.alt = f.title || f.file;
    img.loading = "lazy";
    card.appendChild(img);
    const link = document.createElement("a");
    link.href = src;
    link.target = "_blank";
    link.rel = "noopener";
    link.className = "meta";
    link.textContent = "Open full size";
    card.appendChild(link);
    grid.appendChild(card);
  }
}

// ── Utils ─────────────────────────────────────────────────────────────────
function escapeHtml(s) {
  if (s == null) return "";
  return String(s)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}
