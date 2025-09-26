import json
import os
import numpy as np


# ----------------------------
# Helpers
# ----------------------------
def _to_np2(points):
    """
    Ensure a (N,2) float32 array for coordinates from a JSON list.
    """
    arr = np.asarray(points, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"Expected shape (N,2) for coordinates, got {arr.shape}")
    return arr


def _pairwise_dist(A, B):
    """
    Euclidean pairwise distances between sets of points A (nA,2) and B (nB,2).
    Returns (nA, nB) float32.
    """
    A = _to_np2(A)
    B = _to_np2(B)
    diffx = A[:, None, 0] - B[None, :, 0]
    diffy = A[:, None, 1] - B[None, :, 1]
    D = np.sqrt(diffx * diffx + diffy * diffy, dtype=np.float32)
    return D.astype(np.float32, copy=False)


def _ensure_float32_vec(x, n_expected=None, name="array"):
    """
    Make a 1D float32 numpy array.
    If x is scalar and n_expected is provided, broadcast to length n_expected.
    If x is list-like, just cast.
    """
    if isinstance(x, (int, float)):
        if n_expected is None:
            return np.asarray([x], dtype=np.float32)
        return np.full((n_expected,), x, dtype=np.float32)
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim != 1:
        arr = arr.reshape(-1).astype(np.float32)
    if n_expected is not None and arr.shape[0] != n_expected:
        raise ValueError(f"{name}: expected length {n_expected}, got {arr.shape[0]}")
    return arr


def _get(inst, key):
    if key not in inst:
        raise KeyError(f"Key '{key}' not found in instance JSON.")
    return inst[key]


def _maybe(inst, primary, fallback):
    """For backward compatibility: try primary; if missing, try fallback."""
    if primary in inst:
        return inst[primary]
    if fallback in inst:
        return inst[fallback]
    raise KeyError(f"Neither '{primary}' nor '{fallback}' found in instance JSON.")


# ----------------------------
# Public API
# ----------------------------
def load_instance(instance_path, index=0):
    """
    Load a single instance dict from a JSON file that contains a list of instances.
    """
    with open(instance_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("Expected the JSON file to contain a list of instances.")
    if index < 0 or index >= len(data):
        raise IndexError(f"Index {index} out of range (n_instances={len(data)}).")
    return data[index]


def build_inputs_from_instance(inst):
    """
    Build all precomputed arrays and matrices needed by the decoder/cost function.
    Returns a dict 'pack' you can pass as **pack to cost().
    """

    # ---------------- Coordinates ----------------
    aqua_loc   = _to_np2(_get(inst, "aqua_loc"))
    marine_loc = _to_np2(_get(inst, "marine_loc"))
    auc_loc    = _to_np2(_get(inst, "auc_loc"))
    proc_loc   = _to_np2(_get(inst, "proc_loc"))
    can_loc    = _to_np2(_get(inst, "can_loc"))
    fresh_loc  = _to_np2(_get(inst, "fresh_cus_loc"))
    proc_cus   = _to_np2(_get(inst, "proc_cus_loc"))
    can_cus    = _to_np2(_get(inst, "can_cus_loc"))
    waste_loc  = _to_np2(_get(inst, "waste_loc"))
    agri_loc   = _to_np2(_get(inst, "agri_cus_loc"))
    pet_loc    = _to_np2(_get(inst, "pet_cus_loc"))
    phar_loc   = _to_np2(_get(inst, "phar_cus_loc"))

    # ---------------- Sizes ----------------
    i = marine_loc.shape[0]   # fishers
    j = aqua_loc.shape[0]     # aquaculture
    u = auc_loc.shape[0]      # auctions
    k = proc_loc.shape[0]     # processing
    l = can_loc.shape[0]      # canning
    w = fresh_loc.shape[0]    # fresh customers
    m = proc_cus.shape[0]     # processed DCs
    p = can_cus.shape[0]      # canned DCs
    o = waste_loc.shape[0]    # waste
    t = agri_loc.shape[0]     # agri final
    c = pet_loc.shape[0]      # pet final
    g = phar_loc.shape[0]     # phar final

    sizes = {
        "i": i, "j": j, "u": u, "k": k, "l": l, "w": w,
        "m": m, "p": p, "o": o, "t": t, "c": c, "g": g,
    }

    # ---------------- Parameters (vectors) ----------------
    marine_sup = _ensure_float32_vec(_get(inst, "marine_sup"), i, "marine_sup")
    aqua_sup   = _ensure_float32_vec(_get(inst, "aqua_sup"), j, "aqua_sup")
    
    auc_cap   = _ensure_float32_vec(_get(inst, "auc_cap"), u, "auc_cap")
    proc_cap  = _ensure_float32_vec(_get(inst, "proc_cap"), k, "proc_cap")
    can_cap   = _ensure_float32_vec(_get(inst, "can_cap"), l, "can_cap")
    waste_cap = _ensure_float32_vec(_get(inst, "waste_cap"), o, "waste_cap")

    fresh_dem = _ensure_float32_vec(_get(inst, "fresh_cus_dem"), w, "fresh_cus_dem")
    proc_dem  = _ensure_float32_vec(_get(inst, "proc_cus_dem"),  m, "proc_cus_dem")
    can_dem   = _ensure_float32_vec(_get(inst, "can_cus_dem"),   p, "can_cus_dem")
    agri_dem  = _ensure_float32_vec(_get(inst, "agri_cus_dem"),  t, "agri_cus_dem")
    pet_dem   = _ensure_float32_vec(_get(inst, "pet_cus_dem"),   c, "pet_cus_dem")
    phar_dem  = _ensure_float32_vec(_get(inst, "phar_cus_dem"),  g, "phar_cus_dem")

    fc_auc   = _ensure_float32_vec(_get(inst, "auc_f_cost"),   u, "auc_f_cost")
    fc_proc  = _ensure_float32_vec(_get(inst, "proc_f_cost"),  k, "proc_f_cost")
    fc_can   = _ensure_float32_vec(_get(inst, "can_f_cost"),   l, "can_f_cost")
    fc_waste = _ensure_float32_vec(_get(inst, "waste_f_cost"), o, "waste_f_cost")

    pr_proc  = _ensure_float32_vec(_get(inst, "proc_pro_cost"),  k, "proc_pro_cost")
    pr_can   = _ensure_float32_vec(_get(inst, "can_pro_cost"),   l, "can_pro_cost")
    pr_waste = _ensure_float32_vec(_get(inst, "waste_pro_cost"), o, "waste_pro_cost")

    # Purchasing at auction centers (renamed from aqua_pur_cost -> auc_pur_cost)
    pc_auc = _ensure_float32_vec(_maybe(inst, "auc_pur_cost", "aqua_pur_cost"), u, "auc_pur_cost")

    # Waste rates: allow scalar or per-facility arrays
    wr_proc = _ensure_float32_vec(_get(inst, "waste_rate_proc"),  k, "waste_rate_proc")
    wr_can  = _ensure_float32_vec(_get(inst, "waste_rate_can"),   l, "waste_rate_can")

    # ---------------- Per-km transport COST scalars ----------------
    T_aqua_to_auc      = np.float32(_get(inst, "T_aqua_to_auc"))
    T_marine_to_auc    = np.float32(_get(inst, "T_marine_to_auc"))
    T_auc_to_proc      = np.float32(_get(inst, "T_auc_to_proc"))
    T_auc_to_can       = np.float32(_get(inst, "T_auc_to_can"))
    T_auc_to_fresh     = np.float32(_get(inst, "T_auc_to_fresh_cus"))
    T_proc_to_proc_cus = np.float32(_get(inst, "T_proc_to_proc_cus"))
    T_can_to_can_cus   = np.float32(_get(inst, "T_can_to_can_cus"))
    T_proc_to_waste    = np.float32(_get(inst, "T_proc_to_waste"))
    T_can_to_waste     = np.float32(_get(inst, "T_can_to_waste"))
    T_waste_to_agri    = np.float32(_get(inst, "T_waste_to_agri_cus"))
    T_waste_to_pet     = np.float32(_get(inst, "T_waste_to_pet_cus"))
    T_waste_to_phar    = np.float32(_get(inst, "T_waste_to_phar_cus"))

    # ---------------- Per-km transit TIME scalars (NEW) ----------------
    TT_aqua_to_auc      = np.float32(_get(inst, "TT_aqua_to_auc"))
    TT_marine_to_auc    = np.float32(_get(inst, "TT_marine_to_auc"))
    TT_auc_to_fresh     = np.float32(_get(inst, "TT_auc_to_fresh_cus"))
    TT_auc_to_proc      = np.float32(_get(inst, "TT_auc_to_proc"))
    TT_proc_to_proc_cus = np.float32(_get(inst, "TT_proc_to_proc_cus"))
    TT_auc_to_can       = np.float32(_get(inst, "TT_auc_to_can"))
    TT_can_to_can_cus   = np.float32(_get(inst, "TT_can_to_can_cus"))

    # ---------------- End-to-end time limits (NEW) ----------------
    T_max_fresh = float(_get(inst, "T_max_fresh"))
    T_max_proc  = float(_get(inst, "T_max_proc"))
    T_max_can   = float(_get(inst, "T_max_can"))

    # ---------------- Distances ----------------
    D_mf_ac  = _pairwise_dist(marine_loc, auc_loc)     # (i, u)
    D_af_ac  = _pairwise_dist(aqua_loc,   auc_loc)     # (j, u)
    D_ac_pu  = _pairwise_dist(auc_loc,    proc_loc)    # (u, k)
    D_ac_cf  = _pairwise_dist(auc_loc,    can_loc)     # (u, l)
    D_ac_fm  = _pairwise_dist(auc_loc,    fresh_loc)   # (u, w)
    D_pu_psd = _pairwise_dist(proc_loc,   proc_cus)    # (k, m)
    D_cf_csd = _pairwise_dist(can_loc,    can_cus)     # (l, p)
    D_pu_wu  = _pairwise_dist(proc_loc,   waste_loc)   # (k, o)
    D_cf_wu  = _pairwise_dist(can_loc,    waste_loc)   # (l, o)
    D_wu_ag  = _pairwise_dist(waste_loc,  agri_loc)    # (o, t)
    D_wu_pet = _pairwise_dist(waste_loc,  pet_loc)     # (o, c)
    D_wu_ph  = _pairwise_dist(waste_loc,  phar_loc)    # (o, g)

    # ---------------- Per-arc transport COST matrices ----------------
    C_mf_ac  = D_mf_ac  * T_marine_to_auc
    C_af_ac  = D_af_ac  * T_aqua_to_auc
    C_ac_pu  = D_ac_pu  * T_auc_to_proc
    C_ac_cf  = D_ac_cf  * T_auc_to_can
    C_ac_fm  = D_ac_fm  * T_auc_to_fresh
    C_pu_psd = D_pu_psd * T_proc_to_proc_cus
    C_cf_csd = D_cf_csd * T_can_to_can_cus
    C_pu_wu  = D_pu_wu  * T_proc_to_waste
    C_cf_wu  = D_cf_wu  * T_can_to_waste
    C_wu_ag  = D_wu_ag  * T_waste_to_agri
    C_wu_pet = D_wu_pet * T_waste_to_pet
    C_wu_ph  = D_wu_ph  * T_waste_to_phar

    # ---------------- Per-arc transit TIME matrices (NEW, hours) ----------------
    TT_mf_ac  = D_mf_ac  * TT_marine_to_auc
    TT_af_ac  = D_af_ac  * TT_aqua_to_auc
    TT_ac_fm  = D_ac_fm  * TT_auc_to_fresh
    TT_ac_pu  = D_ac_pu  * TT_auc_to_proc
    TT_pu_psd = D_pu_psd * TT_proc_to_proc_cus
    TT_ac_cf  = D_ac_cf  * TT_auc_to_can
    TT_cf_csd = D_cf_csd * TT_can_to_can_cus

    # ---------------- Perishability masks (PREPROCESSING) ----------------
    # Default shapes
    ALLOW_ac_fm = np.zeros((u, w), dtype=bool)
    ALLOW_ac_pu = np.zeros((u, k), dtype=bool)
    ALLOW_pu_dc = np.zeros((k, m), dtype=bool)
    ALLOW_ac_cf = np.zeros((u, l), dtype=bool)
    ALLOW_cf_dc = np.zeros((l, p), dtype=bool)
    ALLOW_af_ac = np.zeros((j, u), dtype=bool)
    ALLOW_mf_ac = np.zeros((i, u), dtype=bool)

    # --- helpers for "exists source" via min-time to each auction
    # best source->auction time per auction (u,)
    best_src_to_ac = np.full((u,), np.inf, dtype=np.float32)
    if j > 0:
        best_src_to_ac = np.minimum(best_src_to_ac, TT_af_ac.min(axis=0))
    if i > 0:
        best_src_to_ac = np.minimum(best_src_to_ac, TT_mf_ac.min(axis=0))

    # A) Auction -> Fresh (u,w): exists source s: TT_s,ac + TT_ac,fm <= T_max_fresh
    if u > 0 and w > 0:
        # method using explicit "any over sources"
        mask = np.zeros((u, w), dtype=bool)
        if j > 0:
            mask |= ((TT_af_ac[:, :, None] + TT_ac_fm[None, :, :]) <= T_max_fresh).any(axis=0)
        if i > 0:
            mask |= ((TT_mf_ac[:, :, None] + TT_ac_fm[None, :, :]) <= T_max_fresh).any(axis=0)
        ALLOW_ac_fm = mask

    # B) Auction -> Processor (u,k): exists source and some dc
    #     best_dc_time_proc[k] = min_m TT_pu_psd[k,m]
    if u > 0 and k > 0 and m > 0:
        best_dc_time_proc = TT_pu_psd.min(axis=1)  # (k,)
        # Check with best source by auction:
        # best_src_to_ac[u] + TT_ac_pu[u,k] + best_dc_time_proc[k] <= T_max_proc
        ALLOW_ac_pu = (best_src_to_ac[:, None] + TT_ac_pu + best_dc_time_proc[None, :]) <= T_max_proc

    # C) Processor -> Proc customer (k,m): exists ac and source
    if k > 0 and m > 0 and u > 0:
        # best over auctions for each processor:
        # best_over_ac_for_pu[k] = min_u ( best_src_to_ac[u] + TT_ac_pu[u,k] )
        if u > 0:
            best_over_ac_for_pu = (best_src_to_ac[:, None] + TT_ac_pu).min(axis=0)  # (k,)
            ALLOW_pu_dc = (best_over_ac_for_pu[:, None] + TT_pu_psd) <= T_max_proc

    # D) Auction -> Cannery (u,l): exists source and some dc
    if u > 0 and l > 0 and p > 0:
        best_dc_time_can = TT_cf_csd.min(axis=1)  # (l,)
        ALLOW_ac_cf = (best_src_to_ac[:, None] + TT_ac_cf + best_dc_time_can[None, :]) <= T_max_can

    # E) Cannery -> Canned customer (l,p): exists ac and source
    if l > 0 and p > 0 and u > 0:
        best_over_ac_for_cf = (best_src_to_ac[:, None] + TT_ac_cf).min(axis=0)  # (l,)
        ALLOW_cf_dc = (best_over_ac_for_cf[:, None] + TT_cf_csd) <= T_max_can

    # F) Aquaculture -> Auction (j,u): must be extendable to at least one feasible downstream chain
    if j > 0 and u > 0:
        ok = np.zeros((j, u), dtype=bool)
        # fresh leg
        if w > 0:
            ok |= ((TT_af_ac[:, :, None] + TT_ac_fm[None, :, :]) <= T_max_fresh).any(axis=2)
        # processed leg (requires k,m)
        if k > 0 and m > 0:
            best_dc_time_proc = TT_pu_psd.min(axis=1)  # (k,)
            ok |= ((TT_af_ac[:, :, None] + TT_ac_pu[None, :, :] + best_dc_time_proc[None, None, :]) <= T_max_proc).any(axis=2)
        # canned leg (requires l,p)
        if l > 0 and p > 0:
            best_dc_time_can = TT_cf_csd.min(axis=1)  # (l,)
            ok |= ((TT_af_ac[:, :, None] + TT_ac_cf[None, :, :] + best_dc_time_can[None, None, :]) <= T_max_can).any(axis=2)
        ALLOW_af_ac = ok

    # G) Fishers -> Auction (i,u): same idea
    if i > 0 and u > 0:
        ok = np.zeros((i, u), dtype=bool)
        if w > 0:
            ok |= ((TT_mf_ac[:, :, None] + TT_ac_fm[None, :, :]) <= T_max_fresh).any(axis=2)
        if k > 0 and m > 0:
            best_dc_time_proc = TT_pu_psd.min(axis=1)
            ok |= ((TT_mf_ac[:, :, None] + TT_ac_pu[None, :, :] + best_dc_time_proc[None, None, :]) <= T_max_proc).any(axis=2)
        if l > 0 and p > 0:
            best_dc_time_can = TT_cf_csd.min(axis=1)
            ok |= ((TT_mf_ac[:, :, None] + TT_ac_cf[None, :, :] + best_dc_time_can[None, None, :]) <= T_max_can).any(axis=2)
        ALLOW_mf_ac = ok

    # ---------------- Pack everything ----------------
    pack = {
        # sizes
        "sizes": sizes,

        # coordinates
        "aqua_loc": aqua_loc, "marine_loc": marine_loc, "auc_loc": auc_loc,
        "proc_loc": proc_loc, "can_loc": can_loc, "fresh_loc": fresh_loc,
        "proc_cus": proc_cus, "can_cus": can_cus, "waste_loc": waste_loc,
        "agri_loc": agri_loc, "pet_loc": pet_loc, "phar_loc": phar_loc,

        # vectors
        "marine_sup": marine_sup, "aqua_sup": aqua_sup,
        "auc_cap": auc_cap, "proc_cap": proc_cap, "can_cap": can_cap, "waste_cap": waste_cap,
        "fresh_dem": fresh_dem, "proc_dem": proc_dem, "can_dem": can_dem,
        "agri_dem": agri_dem, "pet_dem": pet_dem, "phar_dem": phar_dem,

        "fc_auc": fc_auc, "fc_proc": fc_proc, "fc_can": fc_can, "fc_waste": fc_waste,
        "pr_proc": pr_proc, "pr_can": pr_can, "pr_waste": pr_waste,
        "pc_auc":  pc_auc,

        "waste_rate_proc": wr_proc,
        "waste_rate_can":  wr_can,

        # ---- COST matrices (distance × per-km COST rate)
        "C_mf_ac":  C_mf_ac,   # (i,u)
        "C_af_ac":  C_af_ac,   # (j,u)
        "C_ac_pu":  C_ac_pu,   # (u,k)
        "C_ac_cf":  C_ac_cf,   # (u,l)
        "C_ac_fm":  C_ac_fm,   # (u,w)
        "C_pu_psd": C_pu_psd,  # (k,m)
        "C_cf_csd": C_cf_csd,  # (l,p)
        "C_pu_wu":  C_pu_wu,   # (k,o)
        "C_cf_wu":  C_cf_wu,   # (l,o)
        "C_wu_ag":  C_wu_ag,   # (o,t)
        "C_wu_pet": C_wu_pet,  # (o, c)
        "C_wu_ph":  C_wu_ph,   # (o, g)

        # ---- DISTANCE matrices (for decoder convenience)
        "D_mf_ac":  D_mf_ac,
        "D_af_ac":  D_af_ac,
        "D_ac_pu":  D_ac_pu,
        "D_ac_cf":  D_ac_cf,
        "D_ac_fm":  D_ac_fm,
        "D_pu_psd": D_pu_psd,
        "D_cf_csd": D_cf_csd,
        "D_pu_wu":  D_pu_wu,
        "D_cf_wu":  D_cf_wu,
        "D_wu_ag":  D_wu_ag,
        "D_wu_pet": D_wu_pet,
        "D_wu_ph":  D_wu_ph,

        # ---- TIME matrices (distance × per-km TIME rate) — hours
        "TT_mf_ac":  TT_mf_ac,   # (i,u)
        "TT_af_ac":  TT_af_ac,   # (j,u)
        "TT_ac_pu":  TT_ac_pu,   # (u,k)
        "TT_ac_cf":  TT_ac_cf,   # (u,l)
        "TT_ac_fm":  TT_ac_fm,   # (u,w)
        "TT_pu_psd": TT_pu_psd,  # (k,m)
        "TT_cf_csd": TT_cf_csd,  # (l,p)

        # ---- TIME scalars and limits
        "TT_aqua_to_auc":      TT_aqua_to_auc,
        "TT_marine_to_auc":    TT_marine_to_auc,
        "TT_auc_to_fresh_cus": TT_auc_to_fresh,
        "TT_auc_to_proc":      TT_auc_to_proc,
        "TT_proc_to_proc_cus": TT_proc_to_proc_cus,
        "TT_auc_to_can":       TT_auc_to_can,
        "TT_can_to_can_cus":   TT_can_to_can_cus,

        "T_max_fresh": T_max_fresh,
        "T_max_proc":  T_max_proc,
        "T_max_can":   T_max_can,

        # ---- PERISHABILITY MASKS (use these in your decoder)
        "ALLOW_af_ac": ALLOW_af_ac,  # (j,u)
        "ALLOW_mf_ac": ALLOW_mf_ac,  # (i,u)
        "ALLOW_ac_fm": ALLOW_ac_fm,  # (u,w)
        "ALLOW_ac_pu": ALLOW_ac_pu,  # (u,k)
        "ALLOW_pu_dc": ALLOW_pu_dc,  # (k,m)
        "ALLOW_ac_cf": ALLOW_ac_cf,  # (u,l)
        "ALLOW_cf_dc": ALLOW_cf_dc,  # (l,p)
    }

    return pack


# ----------------------------
# Quick manual test
# ----------------------------
if __name__ == "__main__":
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    example_path = os.path.join(base, "data", "SFLP",
                                "SFLP_4_4_3_2_2_2_2_2_2_2_2_2_s42_france_hautsdefrance.json")

    if os.path.exists(example_path):
        inst = load_instance(example_path, index=0)
        pack = build_inputs_from_instance(inst)
        sz = pack["sizes"]
        print("Sizes:", sz)
        print("ALLOW_ac_pu shape:", pack["ALLOW_ac_pu"])
        print("ALLOW_pu_dc shape:", pack["ALLOW_pu_dc"])
        print("ALLOW_ac_cf shape:", pack["ALLOW_ac_cf"])
        print("ALLOW_cf_dc shape:", pack["ALLOW_cf_dc"])
        print("ALLOW_af_ac shape:", pack["ALLOW_af_ac"])
        print("ALLOW_mf_ac shape:", pack["ALLOW_mf_ac"])
        print("T_max_fresh / proc / can:", pack["T_max_fresh"], pack["T_max_proc"], pack["T_max_can"])
    else:
        print("Example JSON not found:", example_path)
