# utils/perishability.py
import numpy as np

def compute_perishability_masks(params):
    """
    Build boolean masks that forbid any edge which cannot appear in a
    time-feasible end-to-end chain (fresh / processed / canned).

    Returned masks (all boolean):
      - ALLOW_af_ac: (i, u)  aquaculture -> auction
      - ALLOW_mf_ac: (j, u)  fishers -> auction
      - ALLOW_ac_fm: (u, w)  auction -> fresh market
      - ALLOW_ac_pu: (u, k)  auction -> processor
      - ALLOW_pu_dc: (k, m)  processor -> processed customer
      - ALLOW_ac_cf: (u, l)  auction -> cannery
      - ALLOW_cf_dc: (l, p)  cannery -> canned customer
    """
    # ----- time matrices (hours)
    TT_af_ac = params["TT_af_ac"]   # shape (i, u)
    TT_mf_ac = params["TT_mf_ac"]   # shape (j, u)
    TT_ac_fm = params["TT_ac_fm"]   # shape (u, w)
    TT_ac_pu = params["TT_ac_pu"]   # shape (u, k)
    TT_pu_psd = params["TT_pu_psd"] # shape (k, m)
    TT_ac_cf = params["TT_ac_cf"]   # shape (u, l)
    TT_cf_csd = params["TT_cf_csd"] # shape (l, p)

    T_max_fresh = float(params["T_max_fresh"])
    T_max_proc  = float(params["T_max_proc"])
    T_max_can   = float(params["T_max_can"])

    # sizes
    i = TT_af_ac.shape[0] if TT_af_ac.ndim else 0
    j = TT_mf_ac.shape[0] if TT_mf_ac.ndim else 0
    u = TT_ac_fm.shape[0] if TT_ac_fm.ndim else (TT_ac_pu.shape[0] if TT_ac_pu.ndim else TT_ac_cf.shape[0])
    w = TT_ac_fm.shape[1] if TT_ac_fm.ndim else 0
    k = TT_ac_pu.shape[1] if TT_ac_pu.ndim else 0
    m = TT_pu_psd.shape[1] if TT_pu_psd.ndim else 0
    l = TT_ac_cf.shape[1] if TT_ac_cf.ndim else 0
    p = TT_cf_csd.shape[1] if TT_cf_csd.ndim else 0

    # ---------- Auction -> Fresh mask (u, w)
    # feasible if there exists a source af or mf s.t. TT_s,ac + TT_ac,fm <= T_max_fresh
    ALLOW_ac_fm = np.zeros((u, w), dtype=bool)
    if u > 0 and w > 0:
        if i > 0:
            # broadcast: (i,u,1) + (1,u,w) -> (i,u,w) then any over i
            feas_af = (TT_af_ac[:, :, None] + TT_ac_fm[None, :, :]) <= T_max_fresh
            ALLOW_ac_fm |= feas_af.any(axis=0)
        if j > 0:
            feas_mf = (TT_mf_ac[:, :, None] + TT_ac_fm[None, :, :]) <= T_max_fresh
            ALLOW_ac_fm |= feas_mf.any(axis=0)

    # ---------- Auction -> Processor mask (u, k)
    # feasible if exists a source and some dc with: TT_s,ac + TT_ac,pu + TT_pu,dc <= T_max_proc
    ALLOW_ac_pu = np.zeros((u, k), dtype=bool)
    if u > 0 and k > 0 and m > 0:
        best_dc_time_proc = TT_pu_psd.min(axis=1)  # (k,)
        if i > 0:
            feas_af = (TT_af_ac[:, :, None] + TT_ac_pu[None, :, :] + best_dc_time_proc[None, None, :]) <= T_max_proc
            ALLOW_ac_pu |= feas_af.any(axis=0)
        if j > 0:
            feas_mf = (TT_mf_ac[:, :, None] + TT_ac_pu[None, :, :] + best_dc_time_proc[None, None, :]) <= T_max_proc
            ALLOW_ac_pu |= feas_mf.any(axis=0)

    # ---------- Processor -> Proc customer mask (k, m)
    # feasible if exists a source and some auction ac with: TT_s,ac + TT_ac,pu + TT_pu,dc <= T_max_proc
    ALLOW_pu_dc = np.zeros((k, m), dtype=bool)
    if k > 0 and m > 0 and u > 0:
        # min over ac of (min source to ac + ac->pu)
        best_src_to_ac = np.full((u,), np.inf)
        if i > 0:
            best_src_to_ac = np.minimum(best_src_to_ac, TT_af_ac.min(axis=0))
        if j > 0:
            best_src_to_ac = np.minimum(best_src_to_ac, TT_mf_ac.min(axis=0))
        # best over ac for each pu: min_ac ( best_src_to_ac[ac] + TT_ac_pu[ac, pu] )
        if u > 0 and k > 0:
            best_over_ac_for_pu = (best_src_to_ac[:, None] + TT_ac_pu).min(axis=0)  # (k,)
            # now for each (pu,dc): best_over_ac_for_pu[pu] + TT_pu_psd[pu,dc] <= T_max_proc
            ALLOW_pu_dc = (best_over_ac_for_pu[:, None] + TT_pu_psd) <= T_max_proc

    # ---------- Auction -> Cannery mask (u, l)
    # feasible if exists a source and some dc with: TT_s,ac + TT_ac,cf + TT_cf,dc <= T_max_can
    ALLOW_ac_cf = np.zeros((u, l), dtype=bool)
    if u > 0 and l > 0 and p > 0:
        best_dc_time_can = TT_cf_csd.min(axis=1)  # (l,)
        if i > 0:
            feas_af = (TT_af_ac[:, :, None] + TT_ac_cf[None, :, :] + best_dc_time_can[None, None, :]) <= T_max_can
            ALLOW_ac_cf |= feas_af.any(axis=0)
        if j > 0:
            feas_mf = (TT_mf_ac[:, :, None] + TT_ac_cf[None, :, :] + best_dc_time_can[None, None, :]) <= T_max_can
            ALLOW_ac_cf |= feas_mf.any(axis=0)

    # ---------- Cannery -> Canned customer mask (l, p)
    # feasible if exists a source and some auction: TT_s,ac + TT_ac,cf + TT_cf,dc <= T_max_can
    ALLOW_cf_dc = np.zeros((l, p), dtype=bool)
    if l > 0 and p > 0 and u > 0:
        best_src_to_ac = np.full((u,), np.inf)
        if i > 0:
            best_src_to_ac = np.minimum(best_src_to_ac, TT_af_ac.min(axis=0))
        if j > 0:
            best_src_to_ac = np.minimum(best_src_to_ac, TT_mf_ac.min(axis=0))
        # best over ac for each cf
        if u > 0 and l > 0:
            best_over_ac_for_cf = (best_src_to_ac[:, None] + TT_ac_cf).min(axis=0)  # (l,)
            ALLOW_cf_dc = (best_over_ac_for_cf[:, None] + TT_cf_csd) <= T_max_can

    # ---------- Source -> Auction masks (i,u) and (j,u)
    # For a given specific source and auction, allow if it can feed ANY feasible downstream chain
    ALLOW_af_ac = np.zeros((i, u), dtype=bool)
    if i > 0 and u > 0:
        ok_fresh = (TT_af_ac[:, :, None] + TT_ac_fm[None, :, :]) <= T_max_fresh if w > 0 else None
        best_dc_time_proc = TT_pu_psd.min(axis=1) if (k > 0 and m > 0) else None
        ok_proc  = (TT_af_ac[:, :, None] + TT_ac_pu[None, :, :] + best_dc_time_proc[None, None, :]) <= T_max_proc if best_dc_time_proc is not None else None
        best_dc_time_can  = TT_cf_csd.min(axis=1) if (l > 0 and p > 0) else None
        ok_can   = (TT_af_ac[:, :, None] + TT_ac_cf[None, :, :] + best_dc_time_can[None, None, :]) <= T_max_can if best_dc_time_can is not None else None
        accum = np.zeros((i, u), dtype=bool)
        if ok_fresh is not None: accum |= ok_fresh.any(axis=2)
        if ok_proc  is not None: accum |= ok_proc.any(axis=2)
        if ok_can   is not None: accum |= ok_can.any(axis=2)
        ALLOW_af_ac = accum

    ALLOW_mf_ac = np.zeros((j, u), dtype=bool)
    if j > 0 and u > 0:
        ok_fresh = (TT_mf_ac[:, :, None] + TT_ac_fm[None, :, :]) <= T_max_fresh if w > 0 else None
        best_dc_time_proc = TT_pu_psd.min(axis=1) if (k > 0 and m > 0) else None
        ok_proc  = (TT_mf_ac[:, :, None] + TT_ac_pu[None, :, :] + best_dc_time_proc[None, None, :]) <= T_max_proc if best_dc_time_proc is not None else None
        best_dc_time_can  = TT_cf_csd.min(axis=1) if (l > 0 and p > 0) else None
        ok_can   = (TT_mf_ac[:, :, None] + TT_ac_cf[None, :, :] + best_dc_time_can[None, None, :]) <= T_max_can if best_dc_time_can is not None else None
        accum = np.zeros((j, u), dtype=bool)
        if ok_fresh is not None: accum |= ok_fresh.any(axis=2)
        if ok_proc  is not None: accum |= ok_proc.any(axis=2)
        if ok_can   is not None: accum |= ok_can.any(axis=2)
        ALLOW_mf_ac = accum

    return {
        "ALLOW_af_ac": ALLOW_af_ac,
        "ALLOW_mf_ac": ALLOW_mf_ac,
        "ALLOW_ac_fm": ALLOW_ac_fm,
        "ALLOW_ac_pu": ALLOW_ac_pu,
        "ALLOW_pu_dc": ALLOW_pu_dc,
        "ALLOW_ac_cf": ALLOW_ac_cf,
        "ALLOW_cf_dc": ALLOW_cf_dc,
    }
