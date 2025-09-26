from .encoder import Encoder
import numpy as np
from .build_inputs import build_inputs_from_instance, load_instance
import os

# --- load one instance (as in your original) ---
instance = os.path.join("data", "SFLP", "SFLP_5_5_3_2_2_2_2_2_2_2_2_2_s42.json")
loaded_instance = load_instance(instance, index=0)
instance_build = build_inputs_from_instance(loaded_instance)
encoder = Encoder(instance)


class Decoder:
    def __init__(self, encoder, **kwargs):
        self.i = encoder.nb_aquacuture
        self.j = encoder.nb_marine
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

    @staticmethod
    def _greedy_allocate(order_src, order_dst, supply, demand_or_cap, total_limit=None):
        """
        Stable two-pointer greedy without eps or in-loop deletes.
        - order_src, order_dst: numpy index arrays (priorities).
        - supply: shape (S,), modified in place (remaining supply).
        - demand_or_cap: shape (T,), modified in place (remaining demand/capacity).
        - total_limit: optional global cap (e.g., total marketable volume).
        Returns a raw (unrounded) flow matrix M of shape (S, T).
        """
        S = supply.shape[0]
        T = demand_or_cap.shape[0]
        M = np.zeros((S, T), dtype=float)

        i = j = 0
        remain = float("inf") if total_limit is None else float(total_limit)

        # normalize any tiny negatives to 0 upfront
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
    def _greedy_allocate_multi(order_src,
                            order_dst,
                            supply,
                            demand_or_cap,
                            total_limit=None,
                            group_ids=None,          # (T,) int group id per destination col
                            group_limits=None):      # dict {group_id: cap}; omit key => no cap for that group
        """
        Stable two-pointer greedy with optional group-level caps for simultaneous blocks.
        - order_src, order_dst: numpy index arrays (priorities).
        - supply: shape (S,), modified in place (remaining supply).
        - demand_or_cap: shape (T,), modified in place (remaining demand/capacity).
        - total_limit: optional overall cap across all destinations.
        - group_ids/group_limits: optional per-group caps (e.g., processing/canning).
        If omitted, behaves like the vanilla allocator.
        Returns a raw (unrounded) flow matrix M of shape (S, T).
        """
        S = int(supply.shape[0])
        T = int(demand_or_cap.shape[0])
        M = np.zeros((S, T), dtype=float)

        # Defensive copies not needed; we modify in place as designed
        # Normalize tiny negatives
        supply[supply < 0.0] = 0.0
        demand_or_cap[demand_or_cap < 0.0] = 0.0

        # Overall remaining cap
        remain = float("inf") if total_limit is None else float(total_limit)

        # Group remaining caps
        use_groups = (group_ids is not None) and (group_limits is not None)
        if use_groups:
            # ensure array type/shape
            group_ids = np.asarray(group_ids, dtype=int)
            if group_ids.shape[0] != T:
                raise ValueError("group_ids must have shape (T,) matching demand_or_cap")
            # make a mutable copy of limits
            group_rem = {int(k): float(v) for k, v in group_limits.items()}
        else:
            group_rem = None

        i = 0  # pointer over sources in order_src
        j = 0  # pointer over destinations in order_dst

        # Main sweep
        while i < order_src.size and j < order_dst.size and remain > 0.0:
            s = int(order_src[i])
            t = int(order_dst[j])

            a = float(supply[s])
            b = float(demand_or_cap[t])

            # skip exhausted source
            if a <= 0.0:
                supply[s] = 0.0
                i += 1
                continue

            # if destination has no residual local cap, advance destination
            if b <= 0.0:
                demand_or_cap[t] = 0.0
                j += 1
                continue

            # apply group cap if enabled
            if use_groups:
                g = int(group_ids[t])
                if g in group_rem:
                    # if group is exhausted, advance destination
                    if group_rem[g] <= 0.0:
                        demand_or_cap[t] = 0.0
                        j += 1
                        continue
                    # throttle by remaining group allowance
                    b = min(b, group_rem[g])

            # flow amount
            x = min(a, b, remain)
            if x <= 0.0:
                break

            # commit
            M[s, t] += x
            supply[s] -= x
            demand_or_cap[t] -= x
            remain -= x

            # reduce group remainder
            if use_groups:
                if g in group_rem:
                    group_rem[g] -= x
                    if group_rem[g] < 0.0:
                        group_rem[g] = 0.0

            # advance pointers on exhaustion
            if supply[s] <= 0.0:
                supply[s] = 0.0
                i += 1
            if demand_or_cap[t] <= 0.0:
                demand_or_cap[t] = 0.0
                j += 1

        return M

    
    


    def cost_function(self, chromosome):
        # ----- segment the chromosome -----
        X = chromosome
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

        # ----- stable priority orders (deterministic ties) -----
        x1 = np.argsort(-S11, kind="mergesort")
        x2 = np.argsort(-S12, kind="mergesort")
        y1 = np.argsort(S21, kind="mergesort")
        y2 = np.argsort(S22, kind="mergesort")
        u1 = np.argsort(S31, kind="mergesort")
        u2 = np.argsort(S32, kind="mergesort")
        z1 = np.argsort(S41, kind="mergesort")
        z2 = np.argsort(S42, kind="mergesort")
        f1 = np.argsort(S51, kind="mergesort")
        f2 = np.argsort(S52, kind="mergesort")
        q1 = np.argsort(S61, kind="mergesort")
        q2 = np.argsort(S62, kind="mergesort")

       
        # =========================
        # Aquaculture/Fish -> Auction
        # =========================
        Production_capacity_aquaculture = np.asarray(self.params['aqua_sup'], dtype=float)
        Production_capacity_farmers = np.asarray(self.params['marine_sup'], dtype=float)
        Combined_production = np.concatenate((Production_capacity_aquaculture, Production_capacity_farmers), axis=0).copy()

        Auction_demand = np.asarray(self.params['auc_cap'], dtype=float).copy()

        Market_demand_total = np.round((
            float(np.sum(self.params['proc_dem']) / 0.8)
            + float(np.sum(self.params['can_dem']) / 0.7)
            + float(np.sum(self.params['fresh_dem']))
        ),1)

        xaloc_raw = self._greedy_allocate(x1, x2, Combined_production, Auction_demand, total_limit=Market_demand_total)

        Fij_u = xaloc_raw.copy()

        TransportationCostij_u = np.vstack((self.params["C_af_ac"], self.params["C_mf_ac"]))
        fsttransportationCost = np.sum(Fij_u * TransportationCostij_u)

        # opening auctions
        OC_au = (np.sum(Fij_u, axis=0) > 0.0).astype(float)
        FC_au = self.params['fc_auc']
        OPC_autions = np.sum(OC_au * FC_au)

       
       #######################################################################################################

        Auctions_capacities = np.sum(xaloc_raw, axis=0).astype(float).copy()  # what arrived at auctions (will be reduced in place)
        ############################################################################
        
        Market_demand_fresh = np.asarray(self.params['fresh_dem'], dtype=float).copy()
        Capacity_canning = np.asarray(self.params['can_cap'], dtype=float).copy()
        Capacity_process = np.asarray(self.params['proc_cap'], dtype=float).copy()

        #####################################################################################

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
            # fresh (group 1) intentionally uncapped globally
        }

        y_alloc = self._greedy_allocate_multi(
            order_src=y1,              # your auctions priority
            order_dst=y2,              # global dest priority over Combined_demand
            supply=Auctions_capacities.copy(),
            demand_or_cap=Combined_demand.copy(),
            total_limit=None,
            group_ids=group_ids,
            group_limits=group_limits
        )
        # y_alloc[:, :Tp] -> Fu_k (proc), y_alloc[:, Tp:Tp+Tf] -> Fu_w (fresh), y_alloc[:, Tp+Tf:] -> Fu_l (can)


        #print(y_alloc)


        # y_alloc shape: (self.u, Tp + Tf + Tc)
        Fu_k = y_alloc[:, 0:self.k].copy()                 # Auction -> Processing
        Fu_w = y_alloc[:, self.k:self.k + self.w].copy()             # Auction -> Fresh
        Fu_l = y_alloc[:, self.k + self.w:self.k + self.w + self.l].copy()       # Auction -> Canning

        # =========================
        # Auction -> Fresh Markets  (FIRST)
        # =========================
        TransportationCostu_w = self.params["C_ac_fm"]
        forthtransportationCost = np.sum(Fu_w.copy() * TransportationCostu_w)

        # purchasing cost at auctions for fresh
        purchasing_cost_fresh_customers = np.sum(self.params['pc_auc'][:, None] * Fu_w.copy())


        # =========================
        # Auction -> Canning  (THIRD)
        # =========================

        TransportationCostu_l = self.params["C_ac_cf"]
        thrdtransportationCost = np.sum(Fu_l.copy() * TransportationCostu_l)

        OC_l = (np.sum(Fu_l, axis=0) > 0.0).astype(float)
        FC_l = self.params['fc_can']
        OPC_canning = np.sum(OC_l * FC_l)

        # purchasing cost at auctions for canning
        purchasing_cost_canning_factories = np.sum(self.params['pc_auc'][:, None] * Fu_l.copy())



        # =========================
        # Auction -> Processing  (SECOND)
        # =========================
        TransportationCostu_k = self.params["C_ac_pu"]
        scndtransportationCost = np.sum(Fu_k.copy() * TransportationCostu_k)

        OC_k = (np.sum(Fu_k, axis=0) > 0.0).astype(float)
        FC_k = self.params['fc_proc']
        OPC_processing = np.sum(OC_k * FC_k)

        # purchasing cost at auctions for processing
        purchasing_cost_processing_units = np.sum(self.params['pc_auc'][:, None] * Fu_k.copy())

       
        # =========================
        # Processing -> Processing customers
        # =========================
        Processing_capacities = np.sum(Fu_k, axis=0).astype(float) # supply to sell (will be reduced in place)
        Proc_customer_dem = np.asarray(self.params['proc_dem'], dtype=float).copy()

        faloc_raw = self._greedy_allocate(u1, u2, Processing_capacities, Proc_customer_dem, total_limit=None)
        Fk_m = faloc_raw.copy()
        TransportationCostk_m = self.params["C_pu_psd"]
        fifthtransportationCost = np.sum(Fk_m * TransportationCostk_m)

        Quantity_produced_in_process = np.sum(faloc_raw, axis=1)
        Prodction_cost_processing_units = np.sum(Quantity_produced_in_process * self.params['pr_proc'])


        #=========================
        #Canning -> Canning customers
        #=========================
        Canning_capacities = np.sum(Fu_l, axis=0).astype(float) # supply to sell (will be reduced in place)
        Can_customer_dem = np.asarray(self.params['can_dem'], dtype=float).copy()

        caloc_raw = self._greedy_allocate(z1, z2, Canning_capacities, Can_customer_dem, total_limit=None)

        Fl_p = caloc_raw.copy()
        TransportationCostl_p = self.params["C_cf_csd"]
        sixthtransportationCost = np.sum(Fl_p * TransportationCostl_p)

        Quantity_produced_in_canning = np.sum(caloc_raw, axis=1)
        
        Prodction_cost_canning_units = np.sum(Quantity_produced_in_canning * self.params['pr_can'])

        # =========================
        # (Proc & Can) leftovers -> Waste factories
        # =========================
        Combined_to_waste = np.concatenate((Processing_capacities, Canning_capacities), axis=0)

        Waste_capacities = np.asarray(self.params['waste_cap'], dtype=float).copy()
        proc_dem = np.sum(self.params['proc_dem'])
        can_dem  = np.sum(self.params['can_dem'])
        waste_proc = np.round((1 - 0.8) / 0.8 * proc_dem,1)   # 0.25 * proc_dem
        waste_can  = np.round((1 - 0.7) / 0.7 * can_dem,1)

        Waste_demand = waste_proc + waste_can
        raloc_raw = self._greedy_allocate(f1, f2, Combined_to_waste, Waste_capacities, total_limit=Waste_demand)
        Fkl_o = raloc_raw.copy()
        TransportationCostkl_o = np.vstack((self.params["C_pu_wu"], self.params["C_cf_wu"]))
        print(TransportationCostkl_o)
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
                np.asarray(self.params['pet_dem'], dtype=float),
                np.asarray(self.params['phar_dem'], dtype=float),
            ),
            axis=0,
        )

        haloc_raw = self._greedy_allocate(q1, q2, Quantity_in_waste_factories, Demand_waste_customers, total_limit=None)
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
            # raw flows (full precision)
            "Fij_u": Fij_u,   # Aquaculture/Fish -> Auction
            "Fu_k": Fu_k,     # Auction -> Processing
            "Fu_l": Fu_l,     # Auction -> Canning
            "Fu_w": Fu_w,     # Auction -> Fresh
            "Fkl_o":Fkl_o,
            "Fk_m":Fk_m,
            "Fl_p":Fl_p,
            "Fo_tcg":Fo_tcg

        }
        
        return total_cost, result_breakdown
    

    


if __name__ == "__main__":
    decoder = Decoder(encoder, **instance_build)
    decoder_data = decoder.cost_function(encoder.encode())
    print(decoder_data)
