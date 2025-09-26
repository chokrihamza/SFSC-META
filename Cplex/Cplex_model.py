# Cplex/Cplex_model.py
from __future__ import annotations
import os
from typing import Dict
from utils.data_utils import calculate_distance
from pulp import (
    LpProblem, LpMinimize, LpVariable, LpBinary, lpSum,
    LpStatus, value, PULP_CBC_CMD, CPLEX_CMD
)


class CplexModel:
    """
    Exact MILP for the seafood supply chain with perishability.

    Purchasing cost is charged at AUCTION centers:
        purch = sum_ac ( auc_pur_cost[ac] * (out_to_proc + out_to_can + out_to_fresh) )

    Waste created at processing/canning is split downstream.

    NEW:
      - Perishability via end-to-end time limits:
            Fresh: source -> auction -> fresh
            Processed: source -> auction -> processor -> processed-customer
            Canned: source -> auction -> cannery  -> canned-customer
      - Path-activation binaries z and Big-M constraints enforce that only
        time-feasible end-to-end paths can carry flow.
    """

    def __init__(self, instance_dict: dict):
        # ------------- Locations -------------
        self.aqua_loc         = instance_dict["aqua_loc"]
        self.marine_loc       = instance_dict["marine_loc"]
        self.auc_loc          = instance_dict["auc_loc"]
        self.proc_loc         = instance_dict["proc_loc"]
        self.fresh_cus_loc    = instance_dict["fresh_cus_loc"]
        self.can_loc          = instance_dict["can_loc"]
        self.proc_cus_loc     = instance_dict["proc_cus_loc"]
        self.can_cus_loc      = instance_dict["can_cus_loc"]
        self.waste_loc        = instance_dict["waste_loc"]
        self.agri_cus_loc     = instance_dict["agri_cus_loc"]
        self.pet_cus_loc      = instance_dict["pet_cus_loc"]
        self.phar_cus_loc     = instance_dict["phar_cus_loc"]

        # -------- Supplies / capacities ------
        self.aqua_sup   = instance_dict["aqua_sup"]
        self.marine_sup = instance_dict["marine_sup"]
        self.auc_cap    = instance_dict["auc_cap"]
        self.proc_cap   = instance_dict["proc_cap"]
        self.can_cap    = instance_dict["can_cap"]
        self.waste_cap  = instance_dict["waste_cap"]

        # --------------- Demands --------------
        self.fresh_cus_dem = instance_dict["fresh_cus_dem"]
        self.proc_cus_dem  = instance_dict["proc_cus_dem"]
        self.can_cus_dem   = instance_dict["can_cus_dem"]
        self.agri_cus_dem  = instance_dict["agri_cus_dem"]
        self.pet_cus_dem   = instance_dict["pet_cus_dem"]
        self.phar_cus_dem  = instance_dict["phar_cus_dem"]

        # ------------- Fixed costs ------------
        self.auc_f_cost   = instance_dict["auc_f_cost"]
        self.proc_f_cost  = instance_dict["proc_f_cost"]
        self.can_f_cost   = instance_dict["can_f_cost"]
        self.waste_f_cost = instance_dict["waste_f_cost"]

        # -------- Purchasing (at auctions) ----
        # Prefer auc_pur_cost; fall back to old aqua_pur_cost for backward compat
        self.auc_pur_cost = instance_dict.get("auc_pur_cost",
                                instance_dict.get("aqua_pur_cost", 0.0))

        # ---------- Production costs ----------
        self.proc_pro_cost  = instance_dict["proc_pro_cost"]
        self.can_pro_cost   = instance_dict["can_pro_cost"]
        self.waste_pro_cost = instance_dict["waste_pro_cost"]

        # ------- Transportation COST scalars (per km) -------
        self.T_aqua_to_auc        = instance_dict["T_aqua_to_auc"]
        self.T_marine_to_auc      = instance_dict["T_marine_to_auc"]
        self.T_auc_to_proc        = instance_dict["T_auc_to_proc"]
        self.T_auc_to_can         = instance_dict["T_auc_to_can"]
        self.T_auc_to_fresh_cus   = instance_dict["T_auc_to_fresh_cus"]
        self.T_proc_to_proc_cus   = instance_dict["T_proc_to_proc_cus"]
        self.T_can_to_can_cus     = instance_dict["T_can_to_can_cus"]
        self.T_proc_to_waste      = instance_dict["T_proc_to_waste"]
        self.T_can_to_waste       = instance_dict["T_can_to_waste"]
        self.T_waste_to_agri_cus  = instance_dict["T_waste_to_agri_cus"]
        self.T_waste_to_pet_cus   = instance_dict["T_waste_to_pet_cus"]
        self.T_waste_to_phar_cus  = instance_dict["T_waste_to_phar_cus"]

        # -------------- Waste rates -----------
        # Can be scalars or per-facility arrays
        self.waste_rate_proc = instance_dict["waste_rate_proc"]
        self.waste_rate_can  = instance_dict["waste_rate_can"]

        # ------- Transit TIME scalars (hours per km) -------
        self.TT_aqua_to_auc      = instance_dict["TT_aqua_to_auc"]
        self.TT_marine_to_auc    = instance_dict["TT_marine_to_auc"]
        self.TT_auc_to_fresh_cus = instance_dict["TT_auc_to_fresh_cus"]
        self.TT_auc_to_proc      = instance_dict["TT_auc_to_proc"]
        self.TT_proc_to_proc_cus = instance_dict["TT_proc_to_proc_cus"]
        self.TT_auc_to_can       = instance_dict["TT_auc_to_can"]
        self.TT_can_to_can_cus   = instance_dict["TT_can_to_can_cus"]

        # ------- End-to-end time limits (hours) -------
        self.T_max_fresh = float(instance_dict["T_max_fresh"])
        self.T_max_proc  = float(instance_dict["T_max_proc"])
        self.T_max_can   = float(instance_dict["T_max_can"])

    @staticmethod
    def _dist_matrix(A, B):
        """Return {(i,j): euclidean_distance} for all i in A, j in B."""
        return {(i, j): calculate_distance(A[i], B[j])
                for i in range(len(A)) for j in range(len(B))}

    @staticmethod
    def _rate(r, idx):
        """Support scalar OR per-facility array for waste rates."""
        try:
            return r[idx]   # array-like
        except Exception:
            return r        # scalar

    def solve_problem(self, path_to_cplex: str | None = None, log: bool = False) -> Dict:
        # ------------- Sizes -------------
        n_aqua   = len(self.aqua_loc)
        n_mar    = len(self.marine_loc)
        n_auc    = len(self.auc_loc)
        n_proc   = len(self.proc_loc)
        n_can    = len(self.can_loc)
        n_fresh  = len(self.fresh_cus_loc)
        n_proc_c = len(self.proc_cus_loc)
        n_can_c  = len(self.can_cus_loc)
        n_waste  = len(self.waste_loc)
        n_agri   = len(self.agri_cus_loc)
        n_pet    = len(self.pet_cus_loc)
        n_phar   = len(self.phar_cus_loc)

        # -------- Distance dicts ----------
        D_mf_ac  = self._dist_matrix(self.marine_loc, self.auc_loc)
        D_af_ac  = self._dist_matrix(self.aqua_loc,  self.auc_loc)
        D_ac_pu  = self._dist_matrix(self.auc_loc,   self.proc_loc)
        D_ac_cf  = self._dist_matrix(self.auc_loc,   self.can_loc)
        D_ac_fm  = self._dist_matrix(self.auc_loc,   self.fresh_cus_loc)
        D_pu_psd = self._dist_matrix(self.proc_loc,  self.proc_cus_loc)
        D_cf_csd = self._dist_matrix(self.can_loc,   self.can_cus_loc)
        D_pu_wu  = self._dist_matrix(self.proc_loc,  self.waste_loc)
        D_cf_wu  = self._dist_matrix(self.can_loc,   self.waste_loc)
        D_wu_ag  = self._dist_matrix(self.waste_loc, self.agri_cus_loc)
        D_wu_pet = self._dist_matrix(self.waste_loc, self.pet_cus_loc)
        D_wu_ph  = self._dist_matrix(self.waste_loc, self.phar_cus_loc)

        # -------- Transit TIME dicts (hours) ----------
        TT_mf_ac  = {k: D_mf_ac[k]  * self.TT_marine_to_auc    for k in D_mf_ac}
        TT_af_ac  = {k: D_af_ac[k]  * self.TT_aqua_to_auc      for k in D_af_ac}
        TT_ac_fm  = {k: D_ac_fm[k]  * self.TT_auc_to_fresh_cus for k in D_ac_fm}
        TT_ac_pu  = {k: D_ac_pu[k]  * self.TT_auc_to_proc      for k in D_ac_pu}
        TT_pu_psd = {k: D_pu_psd[k] * self.TT_proc_to_proc_cus for k in D_pu_psd}
        TT_ac_cf  = {k: D_ac_cf[k]  * self.TT_auc_to_can       for k in D_ac_cf}
        TT_cf_csd = {k: D_cf_csd[k] * self.TT_can_to_can_cus   for k in D_cf_csd}

        

        # ---------- Problem & solver ----------
        prob = LpProblem("SFLP", LpMinimize)
        # if path_to_cplex and os.path.exists(path_to_cplex):
        #     solver = CPLEX_CMD(path=path_to_cplex, msg=log)
        # else:
        solver = PULP_CBC_CMD(msg=log)

        # ---------- Decision variables ----------
        # Facility open/close
        y_auc  = LpVariable.dicts("y_auc",  range(n_auc),   0, 1, LpBinary)
        y_proc = LpVariable.dicts("y_proc", range(n_proc),  0, 1, LpBinary)
        y_can  = LpVariable.dicts("y_can",  range(n_can),   0, 1, LpBinary)
        y_wu   = LpVariable.dicts("y_wu",   range(n_waste), 0, 1, LpBinary)

        # Flows
        x_mf_ac = LpVariable.dicts("x_mf_ac", [(mf, ac) for mf in range(n_mar)  for ac in range(n_auc)],  lowBound=0)
        x_af_ac = LpVariable.dicts("x_af_ac", [(af, ac) for af in range(n_aqua) for ac in range(n_auc)], lowBound=0)

        x_ac_pu = LpVariable.dicts("x_ac_pu", [(ac, pu) for ac in range(n_auc)  for pu in range(n_proc)], lowBound=0)
        x_ac_cf = LpVariable.dicts("x_ac_cf", [(ac, cf) for ac in range(n_auc)  for cf in range(n_can)],  lowBound=0)
        x_ac_fm = LpVariable.dicts("x_ac_fm", [(ac, fm) for ac in range(n_auc)  for fm in range(n_fresh)],lowBound=0)

        x_pu_psd = LpVariable.dicts("x_pu_psd", [(pu, dc) for pu in range(n_proc) for dc in range(n_proc_c)], lowBound=0)
        x_cf_csd = LpVariable.dicts("x_cf_csd", [(cf, dc) for cf in range(n_can)  for dc in range(n_can_c)],  lowBound=0)

        x_pu_wu = LpVariable.dicts("x_pu_wu", [(pu, wu) for pu in range(n_proc) for wu in range(n_waste)], lowBound=0)
        x_cf_wu = LpVariable.dicts("x_cf_wu", [(cf, wu) for cf in range(n_can)  for wu in range(n_waste)],  lowBound=0)

        x_wu_ag  = LpVariable.dicts("x_wu_ag",  [(wu, ag) for wu in range(n_waste) for ag in range(n_agri)], lowBound=0)
        x_wu_pet = LpVariable.dicts("x_wu_pet", [(wu, pt) for wu in range(n_waste) for pt in range(n_pet)],  lowBound=0)
        x_wu_ph  = LpVariable.dicts("x_wu_ph",  [(wu, ph) for wu in range(n_waste) for ph in range(n_phar)], lowBound=0)

        # -------- Path-activation binaries for perishability ----------
        # Fresh chains: source(aqua/marine)->auction->fresh
        z_af_ac_fm = LpVariable.dicts(
            "z_af_ac_fm",
            [(af, ac, fm) for af in range(n_aqua) for ac in range(n_auc) for fm in range(n_fresh)],
            0, 1, LpBinary
        )
        z_mf_ac_fm = LpVariable.dicts(
            "z_mf_ac_fm",
            [(mf, ac, fm) for mf in range(n_mar) for ac in range(n_auc) for fm in range(n_fresh)],
            0, 1, LpBinary
        )

        # Processed chains: source -> auction -> processor -> processed-customer
        z_af_ac_pu_dc = LpVariable.dicts(
            "z_af_ac_pu_dc",
            [(af, ac, pu, dc) for af in range(n_aqua) for ac in range(n_auc)
                              for pu in range(n_proc) for dc in range(n_proc_c)],
            0, 1, LpBinary
        )
        z_mf_ac_pu_dc = LpVariable.dicts(
            "z_mf_ac_pu_dc",
            [(mf, ac, pu, dc) for mf in range(n_mar) for ac in range(n_auc)
                              for pu in range(n_proc) for dc in range(n_proc_c)],
            0, 1, LpBinary
        )

        # Canned chains: source -> auction -> cannery -> canned-customer
        z_af_ac_cf_dc = LpVariable.dicts(
            "z_af_ac_cf_dc",
            [(af, ac, cf, dc) for af in range(n_aqua) for ac in range(n_auc)
                              for cf in range(n_can)  for dc in range(n_can_c)],
            0, 1, LpBinary
        )
        z_mf_ac_cf_dc = LpVariable.dicts(
            "z_mf_ac_cf_dc",
            [(mf, ac, cf, dc) for mf in range(n_mar) for ac in range(n_auc)
                              for cf in range(n_can)  for dc in range(n_can_c)],
            0, 1, LpBinary
        )

        # --------------- Objective ---------------
        # Fixed
        fix_cost = (
            lpSum(self.auc_f_cost[ac]   * y_auc[ac]  for ac in range(n_auc))  +
            lpSum(self.proc_f_cost[pu]  * y_proc[pu] for pu in range(n_proc)) +
            lpSum(self.can_f_cost[cf]   * y_can[cf]  for cf in range(n_can))  +
            lpSum(self.waste_f_cost[wu] * y_wu[wu]   for wu in range(n_waste))
        )

        # Purchasing at auctions: price * total outbound from ac
        def q_out_of_ac(ac):
            return (lpSum(x_ac_pu[(ac, pu)] for pu in range(n_proc)) +
                    lpSum(x_ac_cf[(ac, cf)] for cf in range(n_can))  +
                    lpSum(x_ac_fm[(ac, fm)] for fm in range(n_fresh)))

        def auc_price(ac):
            try:
                return self.auc_pur_cost[ac]   # vector case
            except Exception:
                return self.auc_pur_cost      # scalar case

        purch_cost = lpSum(auc_price(ac) * q_out_of_ac(ac) for ac in range(n_auc))

        # Production costs
        prod_cost = (
            lpSum(self.proc_pro_cost[pu] * x_pu_psd[(pu, dc)]
                 for pu in range(n_proc) for dc in range(n_proc_c)) +
            lpSum(self.can_pro_cost[cf]  * x_cf_csd[(cf, dc)]
                 for cf in range(n_can)  for dc in range(n_can_c)) +
            lpSum(self.waste_pro_cost[wu] * (
                    lpSum(x_wu_ag[(wu, ag)]  for ag in range(n_agri)) +
                    lpSum(x_wu_pet[(wu, pt)] for pt in range(n_pet))  +
                    lpSum(x_wu_ph[(wu, ph)]  for ph in range(n_phar))
                 ) for wu in range(n_waste))
        )

        # Transport costs (distance * flow * per-km)
        trans_cost = (
            lpSum(D_mf_ac[(mf, ac)] * self.T_marine_to_auc    * x_mf_ac[(mf, ac)] for mf in range(n_mar)  for ac in range(n_auc)) +
            lpSum(D_af_ac[(af, ac)] * self.T_aqua_to_auc      * x_af_ac[(af, ac)] for af in range(n_aqua) for ac in range(n_auc)) +
            lpSum(D_ac_pu[(ac, pu)] * self.T_auc_to_proc      * x_ac_pu[(ac, pu)] for ac in range(n_auc)  for pu in range(n_proc)) +
            lpSum(D_ac_cf[(ac, cf)] * self.T_auc_to_can       * x_ac_cf[(ac, cf)] for ac in range(n_auc)  for cf in range(n_can)) +
            lpSum(D_ac_fm[(ac, fm)] * self.T_auc_to_fresh_cus * x_ac_fm[(ac, fm)] for ac in range(n_auc)  for fm in range(n_fresh)) +
            lpSum(D_pu_psd[(pu, dc)]* self.T_proc_to_proc_cus * x_pu_psd[(pu, dc)] for pu in range(n_proc) for dc in range(n_proc_c)) +
            lpSum(D_cf_csd[(cf, dc)]* self.T_can_to_can_cus   * x_cf_csd[(cf, dc)] for cf in range(n_can)  for dc in range(n_can_c)) +
            lpSum(D_pu_wu[(pu, wu)] * self.T_proc_to_waste    * x_pu_wu[(pu, wu)] for pu in range(n_proc) for wu in range(n_waste)) +
            lpSum(D_cf_wu[(cf, wu)] * self.T_can_to_waste     * x_cf_wu[(cf, wu)] for cf in range(n_can)  for wu in range(n_waste)) +
            lpSum(D_wu_ag[(wu, ag)] * self.T_waste_to_agri_cus* x_wu_ag[(wu, ag)] for wu in range(n_waste) for ag in range(n_agri)) +
            lpSum(D_wu_pet[(wu, pt)]* self.T_waste_to_pet_cus * x_wu_pet[(wu, pt)] for wu in range(n_waste) for pt in range(n_pet)) +
            lpSum(D_wu_ph[(wu, ph)] * self.T_waste_to_phar_cus* x_wu_ph[(wu, ph)] for wu in range(n_waste) for ph in range(n_phar))
        )

        prob += fix_cost + purch_cost + prod_cost + trans_cost

        # ---------------- Constraints ----------------
        # Source supply limits
        for af in range(n_aqua):
            prob += lpSum(x_af_ac[(af, ac)] for ac in range(n_auc)) <= self.aqua_sup[af]
        for mf in range(n_mar):
            prob += lpSum(x_mf_ac[(mf, ac)] for ac in range(n_auc)) <= self.marine_sup[mf]

        # Auction capacity & linking
        for ac in range(n_auc):
            inbound_ac = (lpSum(x_af_ac[(af, ac)] for af in range(n_aqua)) +
                          lpSum(x_mf_ac[(mf, ac)] for mf in range(n_mar)))
            prob += inbound_ac <= self.auc_cap[ac] * y_auc[ac]

        # Processing & canning capacity
        for pu in range(n_proc):
            prob += lpSum(x_ac_pu[(ac, pu)] for ac in range(n_auc)) <= self.proc_cap[pu] * y_proc[pu]
        for cf in range(n_can):
            prob += lpSum(x_ac_cf[(ac, cf)] for ac in range(n_auc)) <= self.can_cap[cf] * y_can[cf]

        # Waste capacity
        for wu in range(n_waste):
            inbound_wu = (lpSum(x_pu_wu[(pu, wu)] for pu in range(n_proc)) +
                          lpSum(x_cf_wu[(cf, wu)] for cf in range(n_can)))
            prob += inbound_wu <= self.waste_cap[wu] * y_wu[wu]

        # Auction flow conservation
        for ac in range(n_auc):
            inbound  = lpSum(x_af_ac[(af, ac)] for af in range(n_aqua)) + lpSum(x_mf_ac[(mf, ac)] for mf in range(n_mar))
            outbound = (lpSum(x_ac_pu[(ac, pu)] for pu in range(n_proc)) +
                        lpSum(x_ac_cf[(ac, cf)] for cf in range(n_can))  +
                        lpSum(x_ac_fm[(ac, fm)] for fm in range(n_fresh)))
            prob += inbound == outbound

        # Processing: split into product and waste
        for pu in range(n_proc):
            inflow_pu = lpSum(x_ac_pu[(ac, pu)] for ac in range(n_auc))
            alpha_p   = self._rate(self.waste_rate_proc, pu)
            prob += (1 - alpha_p) * inflow_pu == lpSum(x_pu_psd[(pu, dc)] for dc in range(n_proc_c))
            prob += alpha_p       * inflow_pu == lpSum(x_pu_wu[(pu, wu)]  for wu in range(n_waste))

        # Canning: split into product and waste
        for cf in range(n_can):
            inflow_cf = lpSum(x_ac_cf[(ac, cf)] for ac in range(n_auc))
            alpha_c   = self._rate(self.waste_rate_can, cf)
            prob += (1 - alpha_c) * inflow_cf == lpSum(x_cf_csd[(cf, dc)] for dc in range(n_can_c))
            prob += alpha_c       * inflow_cf == lpSum(x_cf_wu[(cf, wu)]  for wu in range(n_waste))

            # -------- Perishability time limits (bind only when z=1) --------
            M_time = 1e6  # big-M for time limits

            # Fresh
            for af in range(n_aqua):
                for ac in range(n_auc):
                    for fm in range(n_fresh):
                        prob += (TT_af_ac[(af, ac)] + TT_ac_fm[(ac, fm)]
                                <= self.T_max_fresh + M_time * (1 - z_af_ac_fm[(af, ac, fm)]))
                        
            for mf in range(n_mar):
                for ac in range(n_auc):
                    for fm in range(n_fresh):
                        prob += (TT_mf_ac[(mf, ac)] + TT_ac_fm[(ac, fm)]
                                <= self.T_max_fresh + M_time * (1 - z_mf_ac_fm[(mf, ac, fm)]))

            # Processed
            for af in range(n_aqua):
                for ac in range(n_auc):
                    for pu in range(n_proc):
                        for dc in range(n_proc_c):
                            prob += (TT_af_ac[(af, ac)] + TT_ac_pu[(ac, pu)] + TT_pu_psd[(pu, dc)]
                                    <= self.T_max_proc + M_time * (1 - z_af_ac_pu_dc[(af, ac, pu, dc)]))
            for mf in range(n_mar):
                for ac in range(n_auc):
                    for pu in range(n_proc):
                        for dc in range(n_proc_c):
                            prob += (TT_mf_ac[(mf, ac)] + TT_ac_pu[(ac, pu)] + TT_pu_psd[(pu, dc)]
                                    <= self.T_max_proc + M_time * (1 - z_mf_ac_pu_dc[(mf, ac, pu, dc)]))

            # Canned
            for af in range(n_aqua):
                for ac in range(n_auc):
                    for cf in range(n_can):
                        for dc in range(n_can_c):
                            prob += (TT_af_ac[(af, ac)] + TT_ac_cf[(ac, cf)] + TT_cf_csd[(cf, dc)]
                                    <= self.T_max_can + M_time * (1 - z_af_ac_cf_dc[(af, ac, cf, dc)]))
            for mf in range(n_mar):
                for ac in range(n_auc):
                    for cf in range(n_can):
                        for dc in range(n_can_c):
                            prob += (TT_mf_ac[(mf, ac)] + TT_ac_cf[(ac, cf)] + TT_cf_csd[(cf, dc)]
                                    <= self.T_max_can + M_time * (1 - z_mf_ac_cf_dc[(mf, ac, cf, dc)]))

            # -------- Tight Big-M activations: link flows to active paths --------
            M_af  = {af: float(self.aqua_sup[af])      for af in range(n_aqua)}
            M_mf  = {mf: float(self.marine_sup[mf])    for mf in range(n_mar)}
            M_pu  = {pu: float(self.proc_cap[pu])      for pu in range(n_proc)}
            M_cf  = {cf: float(self.can_cap[cf])       for cf in range(n_can)}
            M_fm  = {fm: float(self.fresh_cus_dem[fm]) for fm in range(n_fresh)}
            M_psd = {dc: float(self.proc_cus_dem[dc])  for dc in range(n_proc_c)}
            M_csd = {dc: float(self.can_cus_dem[dc])   for dc in range(n_can_c)}

            # Source -> Auction
            for af in range(n_aqua):
                for ac in range(n_auc):
                    rhs = (
                        lpSum(z_af_ac_fm[(af, ac, fm)] for fm in range(n_fresh)) +
                        lpSum(z_af_ac_pu_dc[(af, ac, pu, dc)] for pu in range(n_proc) for dc in range(n_proc_c)) +
                        lpSum(z_af_ac_cf_dc[(af, ac, cf, dc)] for cf in range(n_can)  for dc in range(n_can_c))
                    )
                    prob += x_af_ac[(af, ac)] <= M_af[af] * rhs
            for mf in range(n_mar):
                for ac in range(n_auc):
                    rhs = (
                        lpSum(z_mf_ac_fm[(mf, ac, fm)] for fm in range(n_fresh)) +
                        lpSum(z_mf_ac_pu_dc[(mf, ac, pu, dc)] for pu in range(n_proc) for dc in range(n_proc_c)) +
                        lpSum(z_mf_ac_cf_dc[(mf, ac, cf, dc)] for cf in range(n_can)  for dc in range(n_can_c))
                    )
                    prob += x_mf_ac[(mf, ac)] <= M_mf[mf] * rhs

            # Auction -> Fresh
            for ac in range(n_auc):
                for fm in range(n_fresh):
                    rhs = (lpSum(z_af_ac_fm[(af, ac, fm)] for af in range(n_aqua)) +
                        lpSum(z_mf_ac_fm[(mf, ac, fm)] for mf in range(n_mar)))
                    prob += x_ac_fm[(ac, fm)] <= M_fm[fm] * rhs

            # Auction -> Processor
            for ac in range(n_auc):
                for pu in range(n_proc):
                    rhs = (lpSum(z_af_ac_pu_dc[(af, ac, pu, dc)] for af in range(n_aqua) for dc in range(n_proc_c)) +
                        lpSum(z_mf_ac_pu_dc[(mf, ac, pu, dc)] for mf in range(n_mar)  for dc in range(n_proc_c)))
                    prob += x_ac_pu[(ac, pu)] <= M_pu[pu] * rhs

            # Processor -> Proc customer
            for pu in range(n_proc):
                for dc in range(n_proc_c):
                    rhs = (lpSum(z_af_ac_pu_dc[(af, ac, pu, dc)] for af in range(n_aqua) for ac in range(n_auc)) +
                        lpSum(z_mf_ac_pu_dc[(mf, ac, pu, dc)] for mf in range(n_mar)  for ac in range(n_auc)))
                    prob += x_pu_psd[(pu, dc)] <= M_psd[dc] * rhs

            # Auction -> Cannery
            for ac in range(n_auc):
                for cf in range(n_can):
                    rhs = (lpSum(z_af_ac_cf_dc[(af, ac, cf, dc)] for af in range(n_aqua) for dc in range(n_can_c)) +
                        lpSum(z_mf_ac_cf_dc[(mf, ac, cf, dc)] for mf in range(n_mar)  for dc in range(n_can_c)))
                    prob += x_ac_cf[(ac, cf)] <= M_cf[cf] * rhs

            # Cannery -> Can customer
            for cf in range(n_can):
                for dc in range(n_can_c):
                    rhs = (lpSum(z_af_ac_cf_dc[(af, ac, cf, dc)] for af in range(n_aqua) for ac in range(n_auc)) +
                        lpSum(z_mf_ac_cf_dc[(mf, ac, cf, dc)] for mf in range(n_mar)  for ac in range(n_auc)))
                    prob += x_cf_csd[(cf, dc)] <= M_csd[dc] * rhs

        # End-customer demand satisfaction
        for fm in range(n_fresh):
            prob += lpSum(x_ac_fm[(ac, fm)] for ac in range(n_auc)) == self.fresh_cus_dem[fm]
        for dc in range(n_proc_c):
            prob += lpSum(x_pu_psd[(pu, dc)] for pu in range(n_proc)) == self.proc_cus_dem[dc]
        for dc in range(n_can_c):
            prob += lpSum(x_cf_csd[(cf, dc)] for cf in range(n_can)) == self.can_cus_dem[dc]

        # Waste unit balance: outbound cannot exceed inbound (disposal allowed by slack)
        for wu in range(n_waste):
            inbound_wu = (lpSum(x_pu_wu[(pu, wu)] for pu in range(n_proc)) +
                          lpSum(x_cf_wu[(cf, wu)] for cf in range(n_can)))
            outbound_wu = (lpSum(x_wu_ag[(wu, ag)]  for ag in range(n_agri)) +
                           lpSum(x_wu_pet[(wu, pt)] for pt in range(n_pet))  +
                           lpSum(x_wu_ph[(wu, ph)]  for ph in range(n_phar)))
            prob += inbound_wu >= outbound_wu

        for ag in range(n_agri):
            prob += lpSum(x_wu_ag[(wu, ag)] for wu in range(n_waste)) == self.agri_cus_dem[ag]
        for pt in range(n_pet):
            prob += lpSum(x_wu_pet[(wu, pt)] for wu in range(n_waste)) == self.pet_cus_dem[pt]
        for ph in range(n_phar):
            prob += lpSum(x_wu_ph[(wu, ph)] for wu in range(n_waste)) == self.phar_cus_dem[ph]

        # --------------- Solve ---------------
        status = prob.solve(solver)
        status_str = LpStatus[status]
        res = {"status": status_str, "obj": None}

        if status_str in ("Optimal", "Feasible"):
            res["obj"] = value(prob.objective)

            def _v(var):
                val = getattr(var, "varValue", None)
                return 0.0 if val is None else float(val)

            res["open_auc"]  = [i for i in range(n_auc)   if _v(y_auc[i])  > 0.5]
            res["open_proc"] = [i for i in range(n_proc)  if _v(y_proc[i]) > 0.5]
            res["open_can"]  = [i for i in range(n_can)   if _v(y_can[i])  > 0.5]
            res["open_wu"]   = [i for i in range(n_waste) if _v(y_wu[i])   > 0.5]

            def nz(dct, eps=1e-7):
                out = []
                for (i, j), var in dct.items():
                    val = getattr(var, "varValue", None)
                    if val is not None and val > eps:
                        out.append((int(i), int(j), float(val)))
                return out

            res["flows"] = {
                "x_af_ac":  nz(x_af_ac),
                "x_mf_ac":  nz(x_mf_ac),
                "x_ac_pu":  nz(x_ac_pu),
                "x_ac_cf":  nz(x_ac_cf),
                "x_ac_fm":  nz(x_ac_fm),
                "x_pu_psd": nz(x_pu_psd),
                "x_cf_csd": nz(x_cf_csd),
                "x_pu_wu":  nz(x_pu_wu),
                "x_cf_wu":  nz(x_cf_wu),
                "x_wu_ag":  nz(x_wu_ag),
                "x_wu_pet": nz(x_wu_pet),
                "x_wu_ph":  nz(x_wu_ph),
            }

            # --- return objective components separately ---
            res["costs"] = {
                "total":       float(value(fix_cost + purch_cost + prod_cost + trans_cost)),
                "opening":     float(value(fix_cost)),
                "purchasing":  float(value(purch_cost)),
                "production":  float(value(prod_cost)),
                "transport":   float(value(trans_cost)),
            }

            # ---- transport cost logging (by link and by arc) ----
            def _val(var):
                v = getattr(var, "varValue", None)
                return 0.0 if v is None else float(v)

            def _trans_breakdown(var_dict, dist_dict, rate, eps=1e-9):
                total = 0.0
                rows = []  # (i, j, flow, distance, rate, cost)
                for (i, j), var in var_dict.items():
                    flow = _val(var)
                    if flow > eps:
                        d = dist_dict[(i, j)]
                        c = d * rate * flow
                        total += c
                        rows.append((int(i), int(j), float(flow), float(d), float(rate), float(c)))
                return total, rows

            link_specs = {
                "mf_ac":  (x_mf_ac,  D_mf_ac,  self.T_marine_to_auc),
                "af_ac":  (x_af_ac,  D_af_ac,  self.T_aqua_to_auc),
                "ac_pu":  (x_ac_pu,  D_ac_pu,  self.T_auc_to_proc),
                "ac_cf":  (x_ac_cf,  D_ac_cf,  self.T_auc_to_can),
                "ac_fm":  (x_ac_fm,  D_ac_fm,  self.T_auc_to_fresh_cus),
                "pu_psd": (x_pu_psd, D_pu_psd, self.T_proc_to_proc_cus),
                "cf_csd": (x_cf_csd, D_cf_csd, self.T_can_to_can_cus),
                "pu_wu":  (x_pu_wu,  D_pu_wu,  self.T_proc_to_waste),
                "cf_wu":  (x_cf_wu,  D_cf_wu,  self.T_can_to_waste),
                "wu_ag":  (x_wu_ag,  D_wu_ag,  self.T_waste_to_agri_cus),
                "wu_pet": (x_wu_pet, D_wu_pet, self.T_waste_to_pet_cus),
                "wu_ph":  (x_wu_ph,  D_wu_ph,  self.T_waste_to_phar_cus),
            }

            transport_by_link: Dict[str, float] = {}
            transport_details: Dict[str, list] = {}
            for name, (vdict, ddict, rate) in link_specs.items():
                tot, rows = _trans_breakdown(vdict, ddict, rate)
                transport_by_link[name] = float(tot)
                if rows:
                    transport_details[name] = rows  # list of tuples

            # attach to results
            res["costs"]["transport_by_link"] = transport_by_link
            res["transport_costs_detail"] = transport_details
            res["costs"]["transport_check_sum"] = float(sum(transport_by_link.values()))

            print(res["costs"])
            for k, v in res["costs"]["transport_by_link"].items():
                print(k, v)

        return res
