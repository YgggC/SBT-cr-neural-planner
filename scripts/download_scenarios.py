"""Batch-download diverse German CommonRoad trajectory (_T-*) scenarios.

Queries the official CommonRoad web portal (https://commonroad.in.tum.de/scenarios/),
filters strictly to single-ego, 2020a, pre-recorded trajectory prediction scenarios
(obstacle_behaviors=trajectory), enforces diversity across BOTH German map prefixes
and driving tags (highway, interstate, urban, cut_in, critical, evasive, comfort, ...),
and automatically holds out unseen map prefixes into `data/test_blind/`.

Examples:
    # Preview selection without downloading
    python scripts/download_scenarios.py --total 60 --dry-run

    # Download ~60 diverse German scenarios (~50 train pool + ~10 blind test)
    python scripts/download_scenarios.py --total 60 --max-per-prefix 2 --test-ratio 0.18
"""

import argparse
import io
import json
import re
import time
import urllib.parse
import urllib.request
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import random


BASE_URL = "https://commonroad.in.tum.de"
DEFAULT_TAGS = [
    "urban",
    "highway",
    "interstate",
    "cut_in",
    "critical",
    "evasive",
    "comfort",
    "intersection",
    "merging",
    "lane_change",
]
USER_AGENT = "Mozilla/5.0 (CommonRoad-SBT-Downloader/1.0)"


def fetch_text(url: str, timeout: int = 25) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="ignore")


def fetch_bytes(url: str, timeout: int = 45) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def map_prefix(scenario_name: str) -> str:
    """Group scenarios by city/highway map prefix (e.g. DEU_A9-1_1_T-1 -> DEU_A9)."""
    return scenario_name.split("-")[0]


def fetch_available_tags() -> List[str]:
    """Read live tag slugs from /scenarios/filters/ (falls back to DEFAULT_TAGS)."""
    try:
        html = fetch_text(f"{BASE_URL}/scenarios/filters/", timeout=20)
        blocks = re.findall(r"options:\s*(\[.*?\])", html, re.S)
        for blk in blocks:
            if "'urban'" in blk or '"urban"' in blk:
                vals = re.findall(r"['\"]value['\"]\s*:\s*['\"]([^'\"]+)['\"]", blk)
                if vals:
                    return vals
    except Exception as exc:
        print(f"[warn] Could not fetch live tags ({exc}); using defaults.")
    return list(DEFAULT_TAGS)


def query_scenarios_page(
    country_prefix: str = "DEU_",
    tag: Optional[str] = None,
    min_dyn_obs: int = 4,
    page: int = 1,
    per_page: int = 100,
    version: str = "2020a",
) -> Tuple[List[Tuple[str, str]], bool]:
    """Query one page of trajectory scenarios. Returns ([(uuid, name)], has_next)."""
    params = {
        "name": country_prefix,
        "version": version,
        "obstacle_behaviors": "trajectory",
        "no_of_dynamic_obstacles_min": str(min_dyn_obs),
        "no_of_ego_vehicles_max": "1",
        "per_page": str(per_page),
        "page": str(page),
    }
    if tag:
        params["tags"] = tag
    url = f"{BASE_URL}/scenarios/?{urllib.parse.urlencode(params)}"
    html = fetch_text(url, timeout=25)

    items = re.findall(
        r'hx-get="/scenarios/([0-9a-f-]+)/".*?aria-label="Select ([^"]+)"',
        html,
        re.S,
    )
    has_next = f"page={page + 1}" in html
    return items, has_next


def collect_candidates(
    country_prefix: str,
    min_dyn_obs: int,
    max_pages_per_query: int,
    use_tags: bool,
    version: str,
) -> Dict[str, dict]:
    """Collect deduplicated candidate scenarios tagged by category."""
    catalog: Dict[str, dict] = {}
    queries: List[Optional[str]] = [None]
    if use_tags:
        tags = fetch_available_tags()
        print(f"Discovered {len(tags)} tags: {tags}")
        queries = tags + [None]

    name_re = re.compile(rf"^{re.escape(country_prefix)}.*_T-\d+$")

    for tag in queries:
        label = tag or "all"
        found_tag = 0
        for page in range(1, max_pages_per_query + 1):
            try:
                items, has_next = query_scenarios_page(
                    country_prefix=country_prefix,
                    tag=tag,
                    min_dyn_obs=min_dyn_obs,
                    page=page,
                    per_page=100,
                    version=version,
                )
            except Exception as exc:
                print(f"  [warn] query tag={label} page={page} failed: {exc}")
                break

            if not items:
                break

            for uuid, name in items:
                if not name_re.match(name):
                    continue
                if name not in catalog:
                    catalog[name] = {
                        "name": name,
                        "uuid": uuid,
                        "prefix": map_prefix(name),
                        "tags": [],
                    }
                if tag and tag not in catalog[name]["tags"]:
                    catalog[name]["tags"].append(tag)
                found_tag += 1

            if not has_next:
                break
        if found_tag > 0:
            print(f"  tag={label:16s} -> matched {found_tag} entries (catalog={len(catalog)})")

    return catalog


def select_diverse_subset(
    catalog: Dict[str, dict],
    total: int,
    max_per_prefix: int,
    seed: int,
) -> List[dict]:
    """
    Pick a diverse subset across BOTH tags and map prefixes via round-robin sampling.
    """
    rng = random.Random(seed)
    by_prefix: Dict[str, List[dict]] = defaultdict(list)
    for entry in catalog.values():
        by_prefix[entry["prefix"]].append(entry)

    # Shuffle items inside each prefix so selections aren't always index _1_1
    for pref in by_prefix:
        rng.shuffle(by_prefix[pref])

    # Prioritize prefixes that cover rarer tags first, then shuffle ties
    all_tags = sorted({t for e in catalog.values() for t in e["tags"]})
    tag_counts: Dict[str, int] = defaultdict(int)
    prefix_counts: Dict[str, int] = defaultdict(int)
    chosen: List[dict] = []
    chosen_names = set()

    # Pass 1: Cover distinct tags using fresh prefixes
    for tag in all_tags:
        if len(chosen) >= total:
            break
        candidates = [
            e for e in catalog.values()
            if tag in e["tags"]
            and e["name"] not in chosen_names
            and prefix_counts[e["prefix"]] == 0
        ]
        if candidates:
            pick = rng.choice(candidates)
            chosen.append(pick)
            chosen_names.add(pick["name"])
            prefix_counts[pick["prefix"]] += 1
            for t in pick["tags"]:
                tag_counts[t] += 1

    # Pass 2: Round-robin over all prefixes up to max_per_prefix
    prefixes = list(by_prefix.keys())
    rng.shuffle(prefixes)
    for round_idx in range(max_per_prefix):
        if len(chosen) >= total:
            break
        for pref in prefixes:
            if len(chosen) >= total:
                break
            if prefix_counts[pref] > round_idx:
                continue
            avail = [e for e in by_prefix[pref] if e["name"] not in chosen_names]
            if not avail:
                continue
            # Prefer scenario whose tags are least represented so far
            avail.sort(key=lambda e: sum(tag_counts[t] for t in e["tags"]) + rng.random())
            pick = avail[0]
            chosen.append(pick)
            chosen_names.add(pick["name"])
            prefix_counts[pref] += 1
            for t in pick["tags"]:
                tag_counts[t] += 1

    return chosen


def download_one(entry: dict, out_dir: Path, retries: int = 2) -> Tuple[str, bool, str]:
    """Download one scenario (.xml or .zip) via /scenarios/<uuid>/ and save as <name>.xml."""
    name = entry["name"]
    target_xml = out_dir / f"{name}.xml"
    if target_xml.exists() and target_xml.stat().st_size > 1000:
        return name, True, "cached"

    detail_url = f"{BASE_URL}/scenarios/{entry['uuid']}/"
    last_err = ""
    for attempt in range(retries + 1):
        try:
            html = fetch_text(detail_url, timeout=25)
            m = re.search(r'href="(https://[^"]+?\.(?:xml|zip)[^"]*)"', html)
            if not m:
                raise RuntimeError("No signed .xml/.zip link found in detail page")
            dl_url = m.group(1).replace("&amp;", "&")
            blob = fetch_bytes(dl_url, timeout=45)
            if ".zip" in dl_url.lower():
                with zipfile.ZipFile(io.BytesIO(blob)) as zf:
                    xml_members = [m_name for m_name in zf.namelist() if m_name.endswith(".xml")]
                    if not xml_members:
                        raise RuntimeError("Downloaded zip contained no .xml file")
                    xml_bytes = zf.read(xml_members[0])
            else:
                xml_bytes = blob
            out_dir.mkdir(parents=True, exist_ok=True)
            target_xml.write_bytes(xml_bytes)
            return name, True, f"ok ({len(xml_bytes)//1024}KB)"
        except Exception as exc:
            last_err = str(exc)
            time.sleep(0.8 * (attempt + 1))
    return name, False, last_err


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch-download diverse German CommonRoad _T-* scenarios.")
    parser.add_argument("--country-prefix", type=str, default="DEU_")
    parser.add_argument("--version", type=str, default="2020a")
    parser.add_argument("--min-dyn-obs", type=int, default=4)
    parser.add_argument("--total", type=int, default=60, help="Target total scenarios (train pool + blind test).")
    parser.add_argument("--max-per-prefix", type=int, default=2, help="Max scenarios per map prefix for diversity.")
    parser.add_argument("--max-pages-per-query", type=int, default=4)
    parser.add_argument("--test-ratio", type=float, default=0.18, help="Fraction of map prefixes held out in test_blind.")
    parser.add_argument("--train-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--test-dir", type=Path, default=Path("data/test_blind"))
    parser.add_argument("--manifest", type=Path, default=Path("data/download_manifest.json"))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-tags", action="store_true", help="Skip per-tag queries (faster, less tag-balanced).")
    parser.add_argument("--from-manifest", type=Path, default=None, help="Download scenarios directly from an existing manifest JSON.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.from_manifest is not None:
        with open(args.from_manifest, "r", encoding="utf-8") as f:
            prev = json.load(f)
        selected = prev["scenarios"]
        test_pref_set = set(prev.get("test_prefixes", []))
        tag_hist = prev.get("tag_coverage", {})
        print(f"Loaded {len(selected)} scenarios from manifest {args.from_manifest}")
    else:
        print(f"Querying {BASE_URL}/scenarios/ for {args.country_prefix}* ({args.version}, trajectory, dyn>={args.min_dyn_obs})...")
        catalog = collect_candidates(
            country_prefix=args.country_prefix,
            min_dyn_obs=args.min_dyn_obs,
            max_pages_per_query=args.max_pages_per_query,
            use_tags=not args.no_tags,
            version=args.version,
        )
        if not catalog:
            raise RuntimeError("No matching scenarios found.")

        uniq_prefs = sorted({e["prefix"] for e in catalog.values()})
        print(f"\nCatalog total: {len(catalog)} unique scenarios across {len(uniq_prefs)} map prefixes.")

        selected = select_diverse_subset(
            catalog,
            total=args.total,
            max_per_prefix=args.max_per_prefix,
            seed=args.seed,
        )

        # Hold out unseen map prefixes for blind testing (strict zero-leakage split)
        # Never put a prefix that already exists in train_dir into test_blind.
        existing_train_prefixes = set()
        if args.train_dir.exists():
            existing_train_prefixes = {map_prefix(p.stem) for p in args.train_dir.glob("*.xml")}

        sel_prefs = sorted({e["prefix"] for e in selected})
        eligible_for_test = [p for p in sel_prefs if p not in existing_train_prefixes]
        rng = random.Random(args.seed + 7)
        n_test_prefs = max(1, int(round(len(sel_prefs) * args.test_ratio))) if args.test_ratio > 0 and len(eligible_for_test) >= 1 else 0
        n_test_prefs = min(n_test_prefs, len(eligible_for_test))
        rng.shuffle(eligible_for_test)
        test_pref_set = set(eligible_for_test[:n_test_prefs])

        tag_hist = defaultdict(int)
        for e in selected:
            e["split"] = "test_blind" if e["prefix"] in test_pref_set else "train_pool"
            for t in e["tags"]:
                tag_hist[t] += 1

    train_items = [e for e in selected if e["split"] == "train_pool"]
    test_items = [e for e in selected if e["split"] == "test_blind"]
    sel_prefs = sorted({e["prefix"] for e in selected})
    n_test_prefs = len(test_pref_set)

    print(
        f"Selected {len(selected)} scenarios across {len(sel_prefs)} prefixes: "
        f"train_pool={len(train_items)} ({len(sel_prefs)-n_test_prefs} prefixes), "
        f"test_blind={len(test_items)} ({n_test_prefs} prefixes: {sorted(test_pref_set)})"
    )
    print("Tag coverage:", dict(sorted(tag_hist.items(), key=lambda kv: -kv[1])))

    if args.dry_run:
        print("\n[dry-run] Sample selected scenarios:")
        for e in selected[:25]:
            print(f"  [{e['split']:10s}] {e['name']:28s} prefix={e['prefix']:18s} tags={e['tags']}")
        if len(selected) > 25:
            print(f"  ... ({len(selected) - 25} more)")
        return

    args.train_dir.mkdir(parents=True, exist_ok=True)
    if test_items:
        args.test_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nDownloading with {args.workers} workers...")
    ok_cnt = 0
    fail_list = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {
            ex.submit(download_one, e, args.test_dir if e["split"] == "test_blind" else args.train_dir): e
            for e in selected
        }
        for i, fut in enumerate(as_completed(futs), 1):
            e = futs[fut]
            name, ok, msg = fut.result()
            e["status"] = msg
            if ok:
                ok_cnt += 1
            else:
                fail_list.append((name, msg))
            if i % 10 == 0 or not ok or i == len(selected):
                print(f"  [{i:3d}/{len(selected)}] {e['split']:10s} {name}: {msg}", flush=True)

    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    with open(args.manifest, "w", encoding="utf-8") as f:
        json.dump(
            {
                "country_prefix": args.country_prefix,
                "version": args.version,
                "total_selected": len(selected),
                "downloaded_ok": ok_cnt,
                "failed": len(fail_list),
                "test_prefixes": sorted(test_pref_set),
                "tag_coverage": dict(tag_hist),
                "scenarios": selected,
            },
            f,
            indent=2,
        )
    print(f"\nDone! OK={ok_cnt}/{len(selected)}, Failed={len(fail_list)}. Manifest -> {args.manifest}")
    if fail_list:
        print("Failed scenarios:", fail_list[:10])


if __name__ == "__main__":
    main()
