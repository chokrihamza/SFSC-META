# test_Cplex.py — solve + FOLIUM map (fixed-width edges, colored stars, auto-increment save)

import os
from typing import Dict, List, Optional, Tuple
import numpy as np
import folium

from Cplex.Cplex_model import CplexModel
from utils.data_utils import load_instance_from_file


# --- paths (adapt as needed) ---
path_to_cplex = r"C:\Program Files\IBM\ILOG\CPLEX_Studio_Community2212\cplex\bin\x64_win64\cplex.exe"
instance_path = os.path.join(
    "data", "SFLP", "SFLP_5_5_3_2_2_2_2_2_2_2_2_2_s42_france_hautsdefrance.json"
)


class FoliumPlot:
    """
    Real-world map for SFLP with Folium.

    - Uses '*_loc_lonlat' if present (preferred).
    - Else converts from projected KM coords back to lon/lat using 'proj_center_lonlat'
      (inverse equirectangular used by the realistic generator).
    - Draws nodes per layer, colored stars on opened facilities, and polylines for positive flows.
    """

    # base circle colors (for all items of the layer)
    PALETTE = {
        "aqua_loc":       "#1f77b4",
        "marine_loc":     "#17becf",
        "auc_loc":        "#ff7f0e",
        "proc_loc":       "#2ca02c",
        "fresh_cus_loc":  "#d62728",
        "can_loc":        "#9467bd",
        "proc_cus_loc":   "#8c564b",
        "can_cus_loc":    "#e377c2",
        "waste_loc":      "#7f7f7f",
        "agri_cus_loc":   "#bcbd22",
        "pet_cus_loc":    "#17a2b8",
        "phar_cus_loc":   "#ff9896",
    }

    # distinct star colors for **opened facilities**
    STAR_COLORS = {
        "auc_loc":   "red",     # opened auctions
        "proc_loc":  "green",   # opened processing plants
        "can_loc":   "purple",  # opened canning plants
        "waste_loc": "black",   # opened waste facilities
    }

    # (from_layer, to_layer, open_key_for_stars_on_from_layer, flow_key)
    EDGE_SPECS: List[Tuple[str, str, str, str]] = [
        ("aqua_loc",   "auc_loc",       "open_auc",  "x_af_ac"),
        ("marine_loc", "auc_loc",       "open_auc",  "x_mf_ac"),
        ("auc_loc",    "proc_loc",      "open_auc",  "x_ac_pu"),
        ("auc_loc",    "can_loc",       "open_auc",  "x_ac_cf"),
        ("auc_loc",    "fresh_cus_loc", "open_auc",  "x_ac_fm"),
        ("proc_loc",   "proc_cus_loc",  "open_proc", "x_pu_psd"),
        ("can_loc",    "can_cus_loc",   "open_can",  "x_cf_csd"),
        ("proc_loc",   "waste_loc",     "open_proc", "x_pu_wu"),
        ("can_loc",    "waste_loc",     "open_can",  "x_cf_wu"),
        ("waste_loc",  "agri_cus_loc",  "open_wu",   "x_wu_ag"),
        ("waste_loc",  "pet_cus_loc",   "open_wu",   "x_wu_pet"),
        ("waste_loc",  "phar_cus_loc",  "open_wu",   "x_wu_ph"),
    ]

    # ---------- helpers ----------
    @staticmethod
    def _np2(a):
        a = np.asarray(a)
        if a.ndim != 2 or a.shape[1] != 2:
            raise ValueError(f"Expected (n,2) coords, got {a.shape}")
        return a

    @staticmethod
    def _km_to_lonlat(points_km: np.ndarray, lon0: float, lat0: float) -> np.ndarray:
        """Inverse of the equirectangular projection (KM → lon/lat)."""
        R = 6371.0  # km
        x = points_km[:, 0]
        y = points_km[:, 1]
        lon = lon0 + (x / (R * np.cos(np.radians(lat0)))) * (180.0 / np.pi)
        lat = lat0 + (y / R) * (180.0 / np.pi)
        return np.stack([lon, lat], axis=1)

    def _get_lonlat(self, inst: Dict, key: str) -> np.ndarray:
        """Return lon/lat for a layer. Prefer '{key}_lonlat'; else convert from km via 'proj_center_lonlat'."""
        lonlat_key = f"{key}_lonlat"
        if lonlat_key in inst:
            return self._np2(inst[lonlat_key]).astype(float)

        if "proj_center_lonlat" not in inst:
            raise KeyError(
                f"Instance lacks '{lonlat_key}' and 'proj_center_lonlat' needed to invert KM coords."
            )
        lon0, lat0 = inst["proj_center_lonlat"]
        km = self._np2(inst[key]).astype(float)
        return self._km_to_lonlat(km, float(lon0), float(lat0))

    def _coords_cache_lonlat(self, inst: Dict) -> Dict[str, np.ndarray]:
        cache = {}
        for layer in self.PALETTE.keys():
            if layer in inst and len(inst[layer]) > 0:
                cache[layer] = self._get_lonlat(inst, layer)
        return cache

    @staticmethod
    def _median_center(cache: Dict[str, np.ndarray]) -> Tuple[float, float]:
        if not cache:
            return (48.8566, 2.3522)  # Paris fallback
        P = np.vstack(list(cache.values()))
        lat = float(np.median(P[:, 1]))
        lon = float(np.median(P[:, 0]))
        return (lat, lon)

    # ---------- drawing ----------
    def _add_points(self, m: folium.Map, coords: np.ndarray, color: str, layer_name: str):
        fg = folium.FeatureGroup(name=layer_name, overlay=True, show=True)
        for idx, (lon, lat) in enumerate(coords):
            folium.CircleMarker(
                location=(lat, lon),
                radius=4,
                weight=1,
                color="#000000",
                fill=True,
                fill_color=color,
                fill_opacity=0.9,
                popup=f"{layer_name}[{idx}]",
            ).add_to(fg)
        fg.add_to(m)

    def _add_stars(self, m: folium.Map, coords: np.ndarray, indices: List[int], layer_name: str):
        if not indices:
            return
        fg = folium.FeatureGroup(name=f"{layer_name} (selected)", overlay=True, show=True)
        star_color = self.STAR_COLORS.get(layer_name, "orange")  # fallback if missing
        for i in indices:
            if i < 0 or i >= len(coords):
                continue
            lon, lat = coords[i]
            folium.Marker(
                location=(lat, lon),
                icon=folium.Icon(color=star_color, icon="star", prefix="fa"),
                tooltip=f"{layer_name}[{i}] ★",
            ).add_to(fg)
        fg.add_to(m)

    def _add_flow_lines(self, m: folium.Map,
                        from_coords: np.ndarray, to_coords: np.ndarray,
                        edges: List[Tuple[int, int, float]], color: str,
                        name: str, threshold: float = 1e-6,
                        fixed_width: float = 3.0):
        """
        Add polylines for flows. All edges drawn with the same fixed width.
        """
        edges = [(i, j, f) for (i, j, f) in edges if f > threshold]
        if not edges:
            return
        fg = folium.FeatureGroup(name=name, overlay=True, show=True)
        for (i, j, f) in edges:
            lon1, lat1 = from_coords[i]
            lon2, lat2 = to_coords[j]
            folium.PolyLine(
                locations=[(lat1, lon1), (lat2, lon2)],
                color=color,
                weight=float(fixed_width),
                opacity=0.7,
                tooltip=f"{name}: {i}→{j}, flow={f:.3f}",
            ).add_to(fg)
        fg.add_to(m)

    # ---------- public ----------
    def plot_map(self,
                 instance: Dict,
                 solution: Dict,
                 outfile: str = "plots/sflp_map.html",
                 flow_threshold: float = 1e-6,
                 fixed_edge_width: float = 3.0):
        """
        Build the Folium map, save HTML with auto-incrementing filename, and return the map object.
        """
        os.makedirs(os.path.dirname(outfile), exist_ok=True)

        flows = solution.get("flows", {}) or {}
        coords_cache = self._coords_cache_lonlat(instance)
        center_lat, center_lon = self._median_center(coords_cache)

        m = folium.Map(location=(center_lat, center_lon), zoom_start=7, tiles="cartodbpositron")

        # base point layers
        for layer, color in self.PALETTE.items():
            if layer in coords_cache:
                self._add_points(m, coords_cache[layer], color, layer)

        # stars for opened facilities (with distinct colors)
        for sol_key, layer in [("open_auc", "auc_loc"),
                               ("open_proc", "proc_loc"),
                               ("open_can",  "can_loc"),
                               ("open_wu",   "waste_loc")]:
            if layer in coords_cache and sol_key in solution:
                indices = solution.get(sol_key) or []
                self._add_stars(m, coords_cache[layer], indices, layer)

        # flow polylines (fixed width)
        for from_layer, to_layer, _, flow_key in self.EDGE_SPECS:
            if flow_key not in flows:
                continue
            if from_layer not in coords_cache or to_layer not in coords_cache:
                continue
            color = self.PALETTE.get(from_layer, "#333333")
            self._add_flow_lines(
                m,
                coords_cache[from_layer],
                coords_cache[to_layer],
                flows[flow_key],
                color,
                name=f"{from_layer} → {to_layer}",
                threshold=flow_threshold,
                fixed_width=fixed_edge_width,
            )

        # --- auto-increment file name ---
        base, ext = os.path.splitext(outfile)
        candidate = outfile
        counter = 1
        while os.path.exists(candidate):
            candidate = f"{base}_{counter}{ext}"
            counter += 1

        folium.LayerControl(collapsed=False).add_to(m)
        m.save(candidate)
        print(f"Interactive map saved to: {candidate}")
        return m


if __name__ == "__main__":
    # 1) Load instance
    data_list = load_instance_from_file(instance_path)
    instance_dict = data_list[0]

    # 2) Solve
    model = CplexModel(instance_dict=instance_dict)
    results = model.solve_problem(path_to_cplex=path_to_cplex, log=True)

    # 3) Map
    if results and results.get("status") in ("Optimal", "Feasible"):
        plotter = FoliumPlot()
        fmap = plotter.plot_map(
            instance=instance_dict,
            solution=results,
            outfile="plots/sflp_map.html",   # will auto-increment
            flow_threshold=1e-6,
            fixed_edge_width=3.0
        )
        # In notebooks, returning `fmap` displays it; in terminal you’ll see the saved path printed.
    else:
        print("Model not feasible/optimal; skipping map.")
