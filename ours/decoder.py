# ours/decoder.py

from .encoder import Encoder
import numpy as np
from .build_inputs import build_inputs_from_instance, load_instance
import os

# --- load one instance ---
instance = os.path.join("data", "SFLP", "SFLP_5_5_3_2_2_2_2_2_2_2_2_2_s42_france_hautsdefrance.json")
loaded_instance = load_instance(instance, index=0)
instance_build = build_inputs_from_instance(loaded_instance)
encoder = Encoder(instance)


class Decoder:
    def __init__(self, encoder, **kwargs):
        # sizes from encoder
        self.i = encoder.nb_aquacuture          # aquaculture
        self.j = encoder.nb_marine              # fishers
        self.u = encoder.nb_auction
        self.k = encoder.nb_processing
        self.l = encoder.nb_canning
        self.w = encoder.nb_fresh
        self.m = encoder.nb_processing_customers
        self.p = encoder.nb_canning_customers
        self.o = encoder.nb_waste_customers
        self.t = encoder.nb_agrifood_customers
        self.c = encoder.nb_pet_customers
        self.g = encoder.nb_pharmaceutical_customers
        self.params = kwargs

    # -------------------------
    # allocators
    # -------------------------
    @staticmethod
    def _greedy_allocate(order_src, order_dst, supply, demand_or_cap, total_limit=None):
        """
        Stable two-pointer greedy without masks.
        """
        S = supply.shape[0]
        T = demand_or_cap.shape[0]
        M = np.zeros((S, T), dtype=float)

        i = j = 0
        remain = float("inf") if total_limit is None else float(total_limit)

        supply = supply.copy()
        demand_or_cap = demand_or_cap.copy()
        supply[supply < 0.0] = 0.0
        demand_or_cap[demand_or_cap < 0.0] = 0.0

        while i < order_src.size and j < order_dst.size and remain > 0.0:
            s = int(order_src[i])
            t = int(order_dst[j])

            a = supply[s]
            b = demand_or_cap[t]

            if a <= 0.0:
                supply[s] = 0.0
                i += 1
                continue
            if b <= 0.0:
                demand_or_cap[t] = 0.0
                j += 1
                continue

            x = min(a, b, remain)
            if x <= 0.0:
                break

            M[s, t] += x
            supply[s] -= x
            demand_or_cap[t] -= x
            remain -= x

            if supply[s] <= 0.0:
                supply[s] = 0.0
                i += 1
            if demand_or_cap[t] <= 0.0:
                demand_or_cap[t] = 0.0
                j += 1

        return M

    @staticmethod
    def _greedy_allocate_multi_masked(order_src,
                                    order_dst,
                                    supply,
                                    demand_or_cap,
                                    allowed,          # shape (S,T) bool; True means feasible s->t
                                    total_limit=None,
                                    group_ids=None,
                                    group_limits=None):
        """
        Masked greedy allocator:
        - For each source in priority order, scan all destinations in priority order.
        - Allocate only on allowed[s,t].
        - Respect destination capacities, optional group caps, and optional total_limit.
        - Ensures infeasible arcs receive EXACTLY zero flow.
        """
        eps = 1e-12

        S = int(supply.shape[0])
        T = int(demand_or_cap.shape[0])
        M = np.zeros((S, T), dtype=float)

        # Defensive copies
        supply = np.asarray(supply, dtype=float).copy()
        demand = np.asarray(demand_or_cap, dtype=float).copy()
        allowed = np.asarray(allowed, dtype=bool)

        # Sanitize negatives
        supply[supply < 0.0] = 0.0
        demand[demand < 0.0] = 0.0

        # total remaining budget (optional)
        remain = float("inf") if total_limit is None else float(total_limit)

        # Optional group constraints
        use_groups = (group_ids is not None) and (group_limits is not None)
        if use_groups:
            group_ids = np.asarray(group_ids, dtype=int)
            if group_ids.shape[0] != T:
                raise ValueError("group_ids must have shape (T,) matching demand_or_cap")
            group_rem = {int(k): float(v) for k, v in group_limits.items()}
        else:
            group_rem = None

        # Quick pruning of sources/dests that are entirely infeasible by mask
        src_mask_any = allowed.any(axis=1)
        dst_mask_any = allowed.any(axis=0)
        order_src = np.array([int(s) for s in order_src if src_mask_any[int(s)]], dtype=int)
        order_dst = np.array([int(t) for t in order_dst if dst_mask_any[int(t)]], dtype=int)

        # Main loop: per-source, scan all destinations (reset inner pointer each source!)
        for s in order_src:
            if remain <= eps:
                break
            if supply[s] <= eps:
                continue

            for t in order_dst:
                if remain <= eps or supply[s] <= eps:
                    break
                if not allowed[s, t]:
                    continue
                if demand[t] <= eps:
                    continue

                # Effective destination capacity with group limit (if any)
                b_eff = demand[t]
                if use_groups:
                    g = int(group_ids[t])
                    if g in group_rem:
                        if group_rem[g] <= eps:
                            continue
                        b_eff = min(b_eff, group_rem[g])

                x = min(supply[s], b_eff, remain)
                if x <= eps:
                    continue

                # Allocate
                M[s, t] += x
                supply[s] -= x
                demand[t] -= x
                remain -= x

                if use_groups:
                    g = int(group_ids[t])
                    if g in group_rem:
                        group_rem[g] -= x
                        if group_rem[g] < 0.0:
                            group_rem[g] = 0.0

        # Safety: zero out numerical fuzz on disallowed arcs
        M[~allowed] = 0.0

        # Optional sanity checks (comment out if not desired)
        # assert np.all(M[~allowed] == 0.0), "Allocation leaked onto disallowed arcs"
        # assert np.all(supply >= -1e-6) and np.all(demand >= -1e-6), "Negative residuals"

        return M


    # -------------------------
    # cost function
    # -------------------------
    def cost_function(self, chromosome):
        X = chromosome

        # ----- segment the chromosome (stable priorities) -----
        S11 = X[0: self.i + self.j]
        S12 = X[self.i + self.j: self.i + self.j + self.u]
        S21 = X[self.i + self.j + self.u:self.i + self.j + 2*self.u]
        S22 = X[self.i + self.j + 2*self.u:self.i + self.j + 2*self.u + self.k + self.l + self.w]
        S31 = X[self.i + self.j + 2*self.u + self.k + self.l + self.w:self.i + self.j + 2*self.u + 2*self.k + self.l + self.w]
        S32 = X[self.i + self.j + 2*self.u + 2*self.k + self.l + self.w:self.i + self.j + 2*self.u + 2*self.k + self.l + self.w + self.m]
        S41 = X[self.i + self.j + 2*self.u + 2*self.k + self.l + self.w + self.m:self.i + self.j + 2*self.u + 2*self.k + 2*self.l + self.w + self.m]
        S42 = X[self.i + self.j + 2*self.u + 2*self.k + 2*self.l + self.w + self.m:self.i + self.j + 2*self.u + 2*self.k + 2*self.l + self.w + self.m + self.p]
        S51 = X[self.i + self.j + 2*self.u + 2*self.k + 2*self.l + self.w + self.m + self.p:self.i + self.j + 2*self.u + 3*self.k + 3*self.l + self.w + self.m + self.p]
        S52 = X[self.i + self.j + 2*self.u + 3*self.k + 3*self.l + self.w + self.m + self.p:self.i + self.j + 2*self.u + 3*self.k + 3*self.l + self.w + self.m + self.p + self.o]
        S61 = X[self.i + self.j + 2*self.u + 3*self.k + 3*self.l + self.w + self.m + self.p + self.o:self.i + self.j + 2*self.u + 3*self.k + 3*self.l + self.w + self.m + self.p + 2*self.o]
        S62 = X[self.i + self.j + 2*self.u + 3*self.k + 3*self.l + self.w + self.m + self.p + 2*self.o:self.i + self.j + 2*self.u + 3*self.k + 3*self.l + self.w + self.m + self.p + 2*self.o + self.t + self.c + self.g]

        # stable orders
        x1 = np.argsort(S11, kind="mergesort")  # (i+j) sources -> auctions
        x2 = np.argsort(S12, kind="mergesort")  # auctions
        y1 = np.argsort(S21, kind="mergesort")  # auctions
        y2 = np.argsort(S22, kind="mergesort")  # (k + w + l) destinations
        u1 = np.argsort(S31, kind="mergesort")  # processing
        u2 = np.argsort(S32, kind="mergesort")  # processed DCs
        z1 = np.argsort(S41, kind="mergesort")  # canning
        z2 = np.argsort(S42, kind="mergesort")  # canned DCs
        f1 = np.argsort(S51, kind="mergesort")  # (proc+can) -> waste
        f2 = np.argsort(S52, kind="mergesort")  # waste facilities
        q1 = np.argsort(S61, kind="mergesort")  # waste -> agri/pet/phar
        q2 = np.argsort(S62, kind="mergesort")  # agri+pet+phar customers

        # =========================
        # Pull masks prepared in build_inputs (hard filter)
        # =========================
        ALLOW_af_ac = self.params["ALLOW_af_ac"]   # (j,u)
        ALLOW_mf_ac = self.params["ALLOW_mf_ac"]   # (i,u)
        ALLOW_ac_fm = self.params["ALLOW_ac_fm"]   # (u,w)
        ALLOW_ac_pu = self.params["ALLOW_ac_pu"]   # (u,k)
        ALLOW_pu_dc = self.params["ALLOW_pu_dc"]   # (k,m)
        ALLOW_ac_cf = self.params["ALLOW_ac_cf"]   # (u,l)
        ALLOW_cf_dc = self.params["ALLOW_cf_dc"]   # (l,p)

        # =========================
        # Aquaculture/Fish -> Auction  (masked)
        # =========================
        Production_capacity_aquaculture = np.asarray(self.params['aqua_sup'], dtype=float)
        Production_capacity_fishers     = np.asarray(self.params['marine_sup'], dtype=float)

        # IMPORTANT: supply stacking order must match mask & cost stacking
        # here we use AQUA first, then FISHERS (same as your previous code)
        Combined_production = np.concatenate((Production_capacity_aquaculture,
                                              Production_capacity_fishers), axis=0).copy()

        Auction_demand = np.asarray(self.params['auc_cap'], dtype=float).copy()

        # global market requirement upper bound (like before)
        Market_demand_total = (
            float(np.sum(self.params['proc_dem']) / 0.8)
            + float(np.sum(self.params['can_dem']) / 0.7)
            + float(np.sum(self.params['fresh_dem']))
        )

        # Build allowed mask for combined sources -> auctions
        Allowed_src_to_auction = np.vstack((ALLOW_af_ac, ALLOW_mf_ac))  # shape ((j+i), u)

        xaloc_raw = self._greedy_allocate_multi_masked(
            order_src=x1,
            order_dst=x2,
            supply=Combined_production,
            demand_or_cap=Auction_demand,
            allowed=Allowed_src_to_auction,
            total_limit=Market_demand_total,
            group_ids=None,
            group_limits=None
        )
        Fij_u = xaloc_raw.copy()

        # transport cost on these arcs (stacked in the SAME order)
        TransportationCostij_u = np.vstack((self.params["C_af_ac"], self.params["C_mf_ac"]))
        fsttransportationCost = np.sum(Fij_u * TransportationCostij_u)

        # opening auctions
        OC_au = (np.sum(Fij_u, axis=0) > 0.0).astype(float)
        FC_au = self.params['fc_auc']
        OPC_autions = np.sum(OC_au * FC_au)

        # what arrived at auctions
        Auctions_capacities = np.sum(xaloc_raw, axis=0).astype(float).copy()

        # =========================
        # Auction -> (Processing, Fresh, Canning) with masks + group caps
        # =========================
        Market_demand_fresh = np.asarray(self.params['fresh_dem'], dtype=float).copy()
        Capacity_canning    = np.asarray(self.params['can_cap'], dtype=float).copy()
        Capacity_process    = np.asarray(self.params['proc_cap'], dtype=float).copy()

        Tp, Tf, Tc = self.k, self.w, self.l
        Combined_demand = np.concatenate((Capacity_process, Market_demand_fresh, Capacity_canning)).astype(float)

        group_ids = np.concatenate((
            np.full(Tp, 0, dtype=int),   # processing
            np.full(Tf, 1, dtype=int),   # fresh
            np.full(Tc, 2, dtype=int)    # canning
        ))
        group_limits = {
            0: min(float(Capacity_process.sum()), float(np.sum(self.params['proc_dem']) / 0.8)),
            2: min(float(Capacity_canning.sum()), float(np.sum(self.params['can_dem']) / 0.7)),
            # fresh (group 1) globally uncapped
        }

        # allowed (u, Tp+Tf+Tc)
        allowed = np.zeros((self.u, Tp + Tf + Tc), dtype=bool)
        allowed[:, 0:Tp]              = ALLOW_ac_pu     # ac -> proc
        allowed[:, Tp:Tp+Tf]          = ALLOW_ac_fm     # ac -> fresh
        allowed[:, Tp+Tf:Tp+Tf+Tc]    = ALLOW_ac_cf     # ac -> can

        y_alloc = self._greedy_allocate_multi_masked(
            order_src=y1,
            order_dst=y2,
            supply=Auctions_capacities.copy(),
            demand_or_cap=Combined_demand.copy(),
            allowed=allowed,
            total_limit=None,
            group_ids=group_ids,
            group_limits=group_limits
        )

        Fu_k = y_alloc[:, 0:self.k].copy()                            # Auction -> Processing
        Fu_w = y_alloc[:, self.k:self.k + self.w].copy()              # Auction -> Fresh
        Fu_l = y_alloc[:, self.k + self.w:self.k + self.w + self.l].copy()  # Auction -> Canning

        # transport + opening + purchase costs for these legs
        TransportationCostu_w = self.params["C_ac_fm"]
        forthtransportationCost = np.sum(Fu_w * TransportationCostu_w)
        purchasing_cost_fresh_customers = np.sum(self.params['pc_auc'][:, None] * Fu_w)

        TransportationCostu_l = self.params["C_ac_cf"]
        thrdtransportationCost = np.sum(Fu_l * TransportationCostu_l)
        OC_l = (np.sum(Fu_l, axis=0) > 0.0).astype(float)
        FC_l = self.params['fc_can']
        OPC_canning = np.sum(OC_l * FC_l)
        purchasing_cost_canning_factories = np.sum(self.params['pc_auc'][:, None] * Fu_l)

        TransportationCostu_k = self.params["C_ac_pu"]
        scndtransportationCost = np.sum(Fu_k * TransportationCostu_k)
        OC_k = (np.sum(Fu_k, axis=0) > 0.0).astype(float)
        FC_k = self.params['fc_proc']
        OPC_processing = np.sum(OC_k * FC_k)
        purchasing_cost_processing_units = np.sum(self.params['pc_auc'][:, None] * Fu_k)

        # =========================
        # Processing -> Processing customers  (masked)
        # =========================
        Processing_arrivals = np.sum(Fu_k, axis=0).astype(float)
        Proc_customer_dem   = np.asarray(self.params['proc_dem'], dtype=float).copy()

        Fk_m = self._greedy_allocate_multi_masked(
            order_src=u1,
            order_dst=u2,
            supply=Processing_arrivals.copy(),
            demand_or_cap=Proc_customer_dem.copy(),
            allowed=self.params["ALLOW_pu_dc"],     # (k,m)
            total_limit=None,
            group_ids=None,
            group_limits=None
        )

        TransportationCostk_m = self.params["C_pu_psd"]
        fifthtransportationCost = np.sum(Fk_m * TransportationCostk_m)

        Quantity_produced_in_process = np.sum(Fk_m, axis=1)
        Prodction_cost_processing_units = np.sum(Quantity_produced_in_process * self.params['pr_proc'])

        # =========================
        # Canning -> Canning customers (masked)
        # =========================
        Canning_arrivals = np.sum(Fu_l, axis=0).astype(float)
        Can_customer_dem = np.asarray(self.params['can_dem'], dtype=float).copy()

        Fl_p = self._greedy_allocate_multi_masked(
            order_src=z1,
            order_dst=z2,
            supply=Canning_arrivals.copy(),
            demand_or_cap=Can_customer_dem.copy(),
            allowed=self.params["ALLOW_cf_dc"],      # (l,p)
            total_limit=None,
            group_ids=None,
            group_limits=None
        )

        TransportationCostl_p = self.params["C_cf_csd"]
        sixthtransportationCost = np.sum(Fl_p * TransportationCostl_p)

        Quantity_produced_in_canning = np.sum(Fl_p, axis=1)
        Prodction_cost_canning_units = np.sum(Quantity_produced_in_canning * self.params['pr_can'])

        # =========================
        # (Proc & Can) leftovers -> Waste factories   (unchanged)
        # =========================
        sold_proc = np.sum(Fk_m, axis=1)            # shape (k,)
        sold_can  = np.sum(Fl_p, axis=1)            # shape (l,)

        left_proc = np.maximum(Processing_arrivals - sold_proc, 0.0)
        left_can  = np.maximum(Canning_arrivals - sold_can, 0.0)

        Combined_to_waste = np.concatenate((left_proc, left_can), axis=0)

        Waste_capacities = np.asarray(self.params['waste_cap'], dtype=float).copy()
        proc_dem = float(np.sum(self.params['proc_dem']))
        can_dem  = float(np.sum(self.params['can_dem']))
        waste_proc = (1 - 0.8) / 0.8 * proc_dem
        waste_can  = (1 - 0.7) / 0.7 * can_dem
        Waste_demand = waste_proc + waste_can

        # no perishability here (non-perishable by assumption)
        raloc_raw = self._greedy_allocate(
            order_src=f1,
            order_dst=f2,
            supply=Combined_to_waste.copy(),
            demand_or_cap=Waste_capacities.copy(),
            total_limit=Waste_demand
        )
        Fkl_o = raloc_raw.copy()

        TransportationCostkl_o = np.concatenate((self.params["C_pu_wu"], self.params["C_cf_wu"]), axis=0)
        seventhtransportationCost = np.sum(Fkl_o * TransportationCostkl_o)

        OC_o = (np.sum(Fkl_o, axis=0) > 0.0).astype(float)
        FC_o = self.params['fc_waste']
        OPC_waste_factory = np.sum(OC_o * FC_o)

        # =========================
        # Waste factories -> (agri, pet, pharma)
        # =========================
        Quantity_in_waste_factories = np.sum(raloc_raw, axis=0).astype(float).copy()
        Demand_waste_customers = np.concatenate(
            (
                np.asarray(self.params['agri_dem'], dtype=float),
                np.asarray(self.params['pet_dem'],  dtype=float),
                np.asarray(self.params['phar_dem'], dtype=float),
            ),
            axis=0,
        )

        haloc_raw = self._greedy_allocate(
            order_src=q1,
            order_dst=q2,
            supply=Quantity_in_waste_factories.copy(),
            demand_or_cap=Demand_waste_customers.copy(),
            total_limit=None
        )
        Fo_tcg = haloc_raw.copy()

        TransportationCosto_tcg = np.concatenate(
            (self.params["C_wu_ag"], self.params["C_wu_pet"], self.params["C_wu_ph"]), axis=1
        )
        eighthtransportationCost = np.sum(Fo_tcg * TransportationCosto_tcg)

        Quantity_produced_in_waste_factories = np.sum(haloc_raw, axis=1)
        Prodction_cost_waste_units = np.sum(Quantity_produced_in_waste_factories * self.params['pr_waste'])

        # =========================
        # Aggregate costs
        # =========================
        TPC = (
            purchasing_cost_processing_units
            + purchasing_cost_canning_factories
            + purchasing_cost_fresh_customers
        )
        TTC = (
            fsttransportationCost
            + scndtransportationCost
            + thrdtransportationCost
            + forthtransportationCost
            + fifthtransportationCost
            + sixthtransportationCost
            + seventhtransportationCost
            + eighthtransportationCost
        )
        TOC = OPC_autions + OPC_processing + OPC_canning + OPC_waste_factory
        TPrC = (
            Prodction_cost_processing_units
            + Prodction_cost_canning_units
            + Prodction_cost_waste_units
        )

        total_cost = TTC + TPC + TOC + TPrC

        result_breakdown = {
            "TTC": TTC,
            "TPC": TPC,
            "TOC": TOC,
            "TPrC": TPrC,
            "fst": fsttransportationCost,
            "scnd": scndtransportationCost,
            "thrd": thrdtransportationCost,
            "forth": forthtransportationCost,
            "fifth": fifthtransportationCost,
            "sixth": sixthtransportationCost,
            "seventh": seventhtransportationCost,
            "eighth": eighthtransportationCost,
            # flows
            "Fij_u": Fij_u,   # Aquaculture/Fish -> Auction
            "Fu_k": Fu_k,     # Auction -> Processing
            "Fu_l": Fu_l,     # Auction -> Canning
            "Fu_w": Fu_w,     # Auction -> Fresh
            "Fk_m": Fk_m,     # Processing -> Processing customers
            "Fl_p": Fl_p,     # Canning -> Canning customers
            "Fkl_o": Fkl_o,   # (Proc & Can) leftovers -> Waste
            "Fo_tcg": Fo_tcg  # Waste -> (Agri, Pet, Pharma)
        }

        return total_cost, result_breakdown


if __name__ == "__main__":
    decoder = Decoder(encoder, **instance_build)
    decoder_data = decoder.cost_function(encoder.encode())
    print(decoder_data)
