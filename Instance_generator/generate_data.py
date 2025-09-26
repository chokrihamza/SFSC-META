import argparse
import os
import numpy as np
import json
from math import radians
from shapely.geometry import Point, Polygon, box
from shapely.ops import unary_union

# ----------------------------
# Regions (polygon only here)
# ----------------------------
REGIONS = {
    "france_hautsdefrance": {
        # Rough polygon around Hauts-de-France (lon, lat)
        # (Inland-only outline; sea is to the NORTH)
        "polygon": [
            (1.5, 51.1), (2.8, 51.1), (4.3, 50.6),
            (3.5, 49.9), (2.2, 49.9), (1.5, 50.3),
            (1.5, 51.1)  # close polygon
        ],
        "coast_side": "N",
        "name": "France (Hauts-de-France, inland only)"
    }
}

# --------------------------------
# Projection: lon/lat -> local (x,y) in kilometers
# (equirectangular around a local origin; good enough at regional scale)
# --------------------------------
def lonlat_to_km(points_lonlat, lon0, lat0):
    R = 6371.0  # Earth radius in km
    lam = np.radians(points_lonlat[:, 0] - lon0)
    phi = np.radians(points_lonlat[:, 1] - lat0)
    x = R * np.cos(radians(lat0)) * lam
    y = R * phi
    return np.stack([x, y], axis=1).astype(np.float32)

# --------------------------------
# JSON helper
# --------------------------------
def to_jsonable(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, set):
        return list(obj)
    return str(obj)

# --------------------------------
# Sampling helpers
# --------------------------------
def sample_in_polygon(rng, polygon: Polygon, n: int) -> np.ndarray:
    """Uniform rejection sampling inside a polygon."""
    minx, miny, maxx, maxy = polygon.bounds
    pts = []
    # upper bound loop iterations so we never hang if the polygon is tiny
    attempts = 0
    limit = max(5000, 100 * n)
    while len(pts) < n and attempts < limit:
        x = rng.uniform(minx, maxx)
        y = rng.uniform(miny, maxy)
        if polygon.contains(Point(x, y)):
            pts.append((x, y))
        attempts += 1
    # Fallback: if we couldn't fill (e.g., degenerate geometry), sample on bounds.
    if len(pts) < n:
        extra = n - len(pts)
        xs = rng.uniform(minx, maxx, size=extra)
        ys = rng.uniform(miny, maxy, size=extra)
        pts.extend(zip(xs, ys))
    return np.array(pts[:n], dtype=float)

def coastal_strip_polygon(region_poly: Polygon, side: str, band_ratio: float = 0.22) -> Polygon:
    """
    Build a 'coastal band' polygon inside the region polygon by intersecting with a
    rectangular strip along the indicated side of the region's bounding box.
    """
    minx, miny, maxx, maxy = region_poly.bounds
    width = maxx - minx
    height = maxy - miny

    if side == "N":  # top band
        band = box(minx, maxy - band_ratio * height, maxx, maxy)
    elif side == "S":
        band = box(minx, miny, maxx, miny + band_ratio * height)
    elif side == "W":
        band = box(minx, miny, minx + band_ratio * width, maxy)
    elif side == "E":
        band = box(maxx - band_ratio * width, miny, maxx, maxy)
    else:
        band = region_poly.envelope  # fallback

    strip = region_poly.intersection(band)
    # If the strip is empty (polygon too narrow/rough), return the region itself as a fallback
    if strip.is_empty:
        return region_poly
    # Some strips can be multipolygons; unify them
    if hasattr(strip, "geoms"):
        strip = unary_union(strip)
    return strip

def inland_polygon(region_poly: Polygon, strip_poly: Polygon) -> Polygon:
    """Region area minus the coastal strip."""
    inland = region_poly.difference(strip_poly)
    if inland.is_empty:
        return region_poly  # fallback to whole region if strip eats everything
    if hasattr(inland, "geoms"):
        inland = unary_union(inland)
    return inland

def sample_marine_offshore(rng, region_poly: Polygon, side: str, n: int,
                           sea_offset_deg: float = 0.30, along_band_ratio: float = 0.65) -> np.ndarray:
    """
    Sample 'ports/fishers' slightly offshore along the sea side.
    For side='N' we set lat a small offset north of the bbox and
    spread lon along most of the width overlapping the region.
    """
    minx, miny, maxx, maxy = region_poly.bounds
    if side == "N":
        lat = rng.uniform(maxy + 0.1 * sea_offset_deg, maxy + sea_offset_deg, size=n)
        # keep lon range mostly overlapping region width
        lon = rng.uniform(minx + (1 - along_band_ratio) * (maxx - minx),
                          maxx - (1 - along_band_ratio) * (maxx - minx),
                          size=n)
        return np.stack([lon, lat], axis=1)

    # Fallbacks for other sides (not used in this region)
    if side == "S":
        lat = rng.uniform(miny - sea_offset_deg, miny - 0.1 * sea_offset_deg, size=n)
        lon = rng.uniform(minx, maxx, size=n)
    elif side == "W":
        lon = rng.uniform(minx - sea_offset_deg, minx - 0.1 * sea_offset_deg, size=n)
        lat = rng.uniform(miny, maxy, size=n)
    elif side == "E":
        lon = rng.uniform(maxx + 0.1 * sea_offset_deg, maxx + sea_offset_deg, size=n)
        lat = rng.uniform(miny, maxy, size=n)
    else:
        # Just outside the bbox top as a safe default
        lat = rng.uniform(maxy + 0.1 * sea_offset_deg, maxy + sea_offset_deg, size=n)
        lon = rng.uniform(minx, maxx, size=n)
    return np.stack([lon, lat], axis=1)

def mix_sample(rng, poly_a: Polygon, poly_b: Polygon, n: int, share_a: float) -> np.ndarray:
    """
    Draw 'n' points by mixing poly_a and poly_b with a given share for poly_a.
    Useful to mix coastal vs. inland for aquaculture.
    """
    n_a = int(round(n * share_a))
    n_b = n - n_a
    pts_a = sample_in_polygon(rng, poly_a, max(n_a, 0)) if n_a > 0 else np.empty((0, 2))
    pts_b = sample_in_polygon(rng, poly_b, max(n_b, 0)) if n_b > 0 else np.empty((0, 2))
    if pts_a.size == 0:
        return pts_b
    if pts_b.size == 0:
        return pts_a
    return np.vstack([pts_a, pts_b])

# --------------------------------
# Main generator
# --------------------------------
def generate_SFLP_instance(
    n_samples, n_aqua, n_marine, n_auc, n_proc, n_cus_fresh,
    n_can, n_proc_cus, n_can_cus, n_waste, n_agri_cus,
    n_pet_cus, n_phar_cus, seed=45,
    tmax_fresh=12.0, tmax_proc=24.0, tmax_can=36.0,
    tt_low=0.015, tt_high=0.040,
    region="france_hautsdefrance",
    include_lonlat=False,
    # realism knobs
    coastal_band_ratio=0.22,      # width of coastal strip (% of bbox)
    aqua_coastal_share=0.6,       # share of aquaculture placed in coastal strip
    inland_bias_proc=0.65,        # portion of processing points from inland polygon
    inland_bias_can=0.55          # portion of canning points from inland polygon
):
    rng = np.random.default_rng(seed)
    if region not in REGIONS:
        raise ValueError(f"Unknown region '{region}'. Available: {list(REGIONS.keys())}")

    region_def = REGIONS[region]
    coast_side = region_def["coast_side"]

    if "polygon" not in region_def:
        raise ValueError("Region must define a polygon.")

    poly_coords = region_def["polygon"]
    region_poly = Polygon(poly_coords)
    lon0, lat0 = region_poly.centroid.x, region_poly.centroid.y

    # 1) Build coastal and inland polygons
    coast_strip = coastal_strip_polygon(region_poly, coast_side, band_ratio=coastal_band_ratio)
    inland_poly = inland_polygon(region_poly, coast_strip)

    # 2) Sample lon/lat with realistic spatial priors
    # Marine (ports/fishers): just offshore along the north coast
    marine_ll = sample_marine_offshore(rng, region_poly, coast_side, n_marine, sea_offset_deg=0.35, along_band_ratio=0.70)

    # Auctions: near the coast (inside region, in coastal strip)
    auc_ll = sample_in_polygon(rng, coast_strip, n_auc)

    # Aquaculture: mix coastal & inland
    aqua_ll = mix_sample(rng, coast_strip, region_poly, n_aqua, share_a=aqua_coastal_share)

    # Processing & canning: inland-biased but still in region
    # We mix inland polygon and full region to allow some near-coast placements.
    proc_inland_part = max(0, min(1, inland_bias_proc))
    can_inland_part  = max(0, min(1, inland_bias_can))
    proc_ll = mix_sample(rng, inland_poly, region_poly, n_proc, share_a=proc_inland_part)
    can_ll  = mix_sample(rng, inland_poly, region_poly, n_can,  share_a=can_inland_part)

    # Customers: dispersed across entire region
    fresh_ll    = sample_in_polygon(rng, region_poly, n_cus_fresh)
    proc_cus_ll = sample_in_polygon(rng, region_poly, n_proc_cus)
    can_cus_ll  = sample_in_polygon(rng, region_poly, n_can_cus)
    waste_ll    = sample_in_polygon(rng, region_poly, n_waste)
    agri_ll     = sample_in_polygon(rng, region_poly, n_agri_cus)
    pet_ll      = sample_in_polygon(rng, region_poly, n_pet_cus)
    phar_ll     = sample_in_polygon(rng, region_poly, n_phar_cus)

    # 3) Project lon/lat to (x,y) in kilometers
    aqua_xy      = lonlat_to_km(aqua_ll,      lon0, lat0)
    marine_xy    = lonlat_to_km(marine_ll,    lon0, lat0)
    auc_xy       = lonlat_to_km(auc_ll,       lon0, lat0)
    proc_xy      = lonlat_to_km(proc_ll,      lon0, lat0)
    fresh_xy     = lonlat_to_km(fresh_ll,     lon0, lat0)
    can_xy       = lonlat_to_km(can_ll,       lon0, lat0)
    proc_cus_xy  = lonlat_to_km(proc_cus_ll,  lon0, lat0)
    can_cus_xy   = lonlat_to_km(can_cus_ll,   lon0, lat0)
    waste_xy     = lonlat_to_km(waste_ll,     lon0, lat0)
    agri_xy      = lonlat_to_km(agri_ll,      lon0, lat0)
    pet_xy       = lonlat_to_km(pet_ll,       lon0, lat0)
    phar_xy      = lonlat_to_km(phar_ll,      lon0, lat0)

    data = []
    for _ in range(n_samples):
        sample = {
            # --- Locations (projected KM) ---
            "aqua_loc": aqua_xy,
            "marine_loc": marine_xy,
            "auc_loc": auc_xy,
            "proc_loc": proc_xy,
            "fresh_cus_loc": fresh_xy,
            "can_loc": can_xy,
            "proc_cus_loc": proc_cus_xy,
            "can_cus_loc": can_cus_xy,
            "waste_loc": waste_xy,
            "agri_cus_loc": agri_xy,
            "pet_cus_loc": pet_xy,
            "phar_cus_loc": phar_xy,

            # --- Supplies / capacities ---
            "aqua_sup": np.array(rng.integers(50, 100, size=len(aqua_xy)), dtype=int),
            "marine_sup": np.array(rng.integers(50, 100, size=len(marine_xy)), dtype=int),
            "auc_cap": np.array(rng.integers(70, 120, size=len(auc_xy)), dtype=int),
            "proc_cap": np.array(rng.integers(50, 100, size=len(proc_xy)), dtype=int),
            "can_cap": np.array(rng.integers(50, 100, size=len(can_xy)), dtype=int),
            "waste_cap": np.array(rng.integers(50, 100, size=len(waste_xy)), dtype=int),

            # --- Demands ---
            "fresh_cus_dem": np.array(rng.integers(2, 5,  size=len(fresh_xy)), dtype=int),
            "proc_cus_dem":  np.array(rng.integers(20, 40, size=len(proc_cus_xy)), dtype=int),
            "can_cus_dem":   np.array(rng.integers(20, 40, size=len(can_cus_xy)), dtype=int),
            "agri_cus_dem":  np.array(rng.integers(2, 3,   size=len(agri_xy)), dtype=int),
            "pet_cus_dem":   np.array(rng.integers(2, 3,   size=len(pet_xy)), dtype=int),
            "phar_cus_dem":  np.array(rng.integers(2, 3,   size=len(phar_xy)), dtype=int),

            # --- Fixed & variable costs ---
            "auc_f_cost":   np.array(rng.integers(1000, 5000, size=len(auc_xy)), dtype=int),
            "proc_f_cost":  np.array(rng.integers(1000, 5000, size=len(proc_xy)), dtype=int),
            "can_f_cost":   np.array(rng.integers(1000, 5000, size=len(can_xy)), dtype=int),
            "waste_f_cost": np.array(rng.integers(1000, 5000, size=len(waste_xy)), dtype=int),

            "auc_pur_cost": np.array(rng.integers(20, 50, size=len(auc_xy)), dtype=int),

            "proc_pro_cost":  np.array(rng.integers(10, 30, size=len(proc_xy)), dtype=int),
            "can_pro_cost":   np.array(rng.integers(10, 30, size=len(can_xy)), dtype=int),
            "waste_pro_cost": np.array(rng.integers(5, 15,  size=len(waste_xy)), dtype=int),

            # --- Transport COST rates (per km) ---
            "T_aqua_to_auc":        int(rng.integers(1, 5)),
            "T_marine_to_auc":      int(rng.integers(1, 5)),
            "T_auc_to_proc":        int(rng.integers(1, 5)),
            "T_auc_to_can":         int(rng.integers(1, 5)),
            "T_auc_to_fresh_cus":   int(rng.integers(1, 5)),
            "T_proc_to_proc_cus":   int(rng.integers(1, 5)),
            "T_can_to_can_cus":     int(rng.integers(1, 5)),
            "T_proc_to_waste":      int(rng.integers(1, 5)),
            "T_can_to_waste":       int(rng.integers(1, 5)),
            "T_waste_to_agri_cus":  int(rng.integers(1, 5)),
            "T_waste_to_pet_cus":   int(rng.integers(1, 5)),
            "T_waste_to_phar_cus":  int(rng.integers(1, 5)),

            # --- Waste rates ---
            "waste_rate_proc": 0.2,
            "waste_rate_can":  0.3,

            # --- Perishability (per-km times in hr/km) ---
            "TT_aqua_to_auc":      float(rng.uniform(tt_low, tt_high)),
            "TT_marine_to_auc":    float(rng.uniform(tt_low, tt_high)),
            "TT_auc_to_fresh_cus": float(rng.uniform(tt_low, tt_high)),
            "TT_auc_to_proc":      float(rng.uniform(tt_low, tt_high)),
            "TT_proc_to_proc_cus": float(rng.uniform(tt_low, tt_high)),
            "TT_auc_to_can":       float(rng.uniform(tt_low, tt_high)),
            "TT_can_to_can_cus":   float(rng.uniform(tt_low, tt_high)),

            # --- End-to-end max time (hours) ---
            "T_max_fresh": float(tmax_fresh),
            "T_max_proc":  float(tmax_proc),
            "T_max_can":   float(tmax_can),

            # --- metadata ---
            "region_name": region_def["name"],
            "region_id": region,
            "proj_center_lonlat": [lon0, lat0],
        }

        if include_lonlat:
            sample.update({
                "aqua_loc_lonlat": aqua_ll,
                "marine_loc_lonlat": marine_ll,
                "auc_loc_lonlat": auc_ll,
                "proc_loc_lonlat": proc_ll,
                "fresh_cus_loc_lonlat": fresh_ll,
                "can_loc_lonlat": can_ll,
                "proc_cus_loc_lonlat": proc_cus_ll,
                "can_cus_loc_lonlat": can_cus_ll,
                "waste_loc_lonlat": waste_ll,
                "agri_cus_loc_lonlat": agri_ll,
                "pet_cus_loc_lonlat": pet_ll,
                "phar_cus_loc_lonlat": phar_ll,
            })

        data.append(sample)
    return data

# --------------------------------
# CLI
# --------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate realistic SFLP instances (projected to km).")
    parser.add_argument("--filename")
    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--problem", type=str, default="SFLP")
    parser.add_argument("--n_samples", type=int, default=1)
    parser.add_argument("--n_aqua", type=int, default=4)
    parser.add_argument("--n_marine", type=int, default=4)
    parser.add_argument("--n_auc", type=int, default=3)
    parser.add_argument("--n_proc", type=int, default=2)
    parser.add_argument("--n_cus_fresh", type=int, default=2)
    parser.add_argument("--n_can", type=int, default=2)
    parser.add_argument("--n_proc_cus", type=int, default=2)
    parser.add_argument("--n_can_cus", type=int, default=2)
    parser.add_argument("--n_waste", type=int, default=2)
    parser.add_argument("--n_agri_cus", type=int, default=2)
    parser.add_argument("--n_pet_cus", type=int, default=2)
    parser.add_argument("--n_phar_cus", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--tmax_fresh", type=float, default=12.0)
    parser.add_argument("--tmax_proc",  type=float, default=24.0)
    parser.add_argument("--tmax_can",   type=float, default=36.0)
    parser.add_argument("--tt_low",     type=float, default=0.015)
    parser.add_argument("--tt_high",    type=float, default=0.040)

    parser.add_argument("--region", type=str, default="france_hautsdefrance",
                        choices=list(REGIONS.keys()))
    parser.add_argument("--include_lonlat", action="store_true")

    # realism knobs (override if you like)
    parser.add_argument("--coastal_band_ratio", type=float, default=0.22)
    parser.add_argument("--aqua_coastal_share", type=float, default=0.60)
    parser.add_argument("--inland_bias_proc", type=float, default=0.65)
    parser.add_argument("--inland_bias_can",  type=float, default=0.55)

    opts = parser.parse_args()

    if opts.problem != "SFLP":
        raise ValueError(f"Unknown problem type: {opts.problem}")

    rng = np.random.default_rng(opts.seed)  # for filename reproducibility if needed

    data_dir = os.path.join(opts.data_dir, opts.problem)
    os.makedirs(data_dir, exist_ok=True)

    # Build output filename
    if opts.filename:
        base = opts.filename
        if not base.lower().endswith(".json"):
            base = os.path.splitext(base)[0] + ".json"
        filename = os.path.join(data_dir, base)
    else:
        filename = os.path.join(
            data_dir,
            f"SFLP_{opts.n_aqua}_{opts.n_marine}_{opts.n_auc}_{opts.n_proc}_{opts.n_cus_fresh}_"
            f"{opts.n_can}_{opts.n_proc_cus}_{opts.n_can_cus}_{opts.n_waste}_{opts.n_agri_cus}_"
            f"{opts.n_pet_cus}_{opts.n_phar_cus}_s{opts.seed}_{opts.region}.json"
        )

    dataset = generate_SFLP_instance(
        n_samples=opts.n_samples,
        n_aqua=opts.n_aqua,
        n_marine=opts.n_marine,
        n_auc=opts.n_auc,
        n_proc=opts.n_proc,
        n_cus_fresh=opts.n_cus_fresh,
        n_can=opts.n_can,
        n_proc_cus=opts.n_proc_cus,
        n_can_cus=opts.n_can_cus,
        n_waste=opts.n_waste,
        n_agri_cus=opts.n_agri_cus,
        n_pet_cus=opts.n_pet_cus,
        n_phar_cus=opts.n_phar_cus,
        seed=opts.seed,
        tmax_fresh=opts.tmax_fresh,
        tmax_proc=opts.tmax_proc,
        tmax_can=opts.tmax_can,
        tt_low=opts.tt_low,
        tt_high=opts.tt_high,
        region=opts.region,
        include_lonlat=opts.include_lonlat,
        coastal_band_ratio=opts.coastal_band_ratio,
        aqua_coastal_share=opts.aqua_coastal_share,
        inland_bias_proc=opts.inland_bias_proc,
        inland_bias_can=opts.inland_bias_can,
    )

    with open(filename, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2, default=to_jsonable)
    print(f"Dataset saved to {filename}")
