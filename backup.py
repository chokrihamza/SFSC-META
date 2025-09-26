from .encoder import Encoder
import numpy as np
from .build_inputs import build_inputs_from_instance, load_instance
import os
instance = os.path.join("data", "SFLP", "SFLP_4_4_3_2_2_2_2_2_2_2_2_2_s42.json")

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

    def cost_function(self, chromosome ):
        # segment the chromosome
        X= chromosome
        S11=X[0 : self.i + self.j]
        S12=X[self.i + self.j : self.i + self.j + self.u]
        S21=X[self.i + self.j + self.u : self.i + self.j + 2*self.u]
        S22=X[self.i + self.j + 2*self.u: self.i + self.j + 2*self.u + self.k]
        S31=X[self.i + self.j + 2*self.u + self.k: self.i + self.j + 3*self.u + self.k]
        S32=X[self.i + self.j + 3*self.u + self.k: self.i + self.j + 3*self.u + self.k + self.l]
        S41=X[self.i + self.j + 3*self.u + self.k + self.l:self.i + self.j + 4*self.u + self.k + self.l]
        S42=X[self.i + self.j + 4*self.u + self.k + self.l:self.i + self.j + 4*self.u + self.k + self.l + self.w]
        S51=X[self.i + self.j + 4*self.u + self.k + self.l + self.w: self.i + self.j + 4*self.u + 2*self.k + self.l + self.w]
        S52=X[self.i + self.j + 4*self.u + 2*self.k + self.l + self.w:self.i + self.j + 4*self.u + 2*self.k + self.l + self.w + self.m]
        S61=X[self.i + self.j + 4*self.u + 2*self.k + self.l + self.w + self.m:self.i + self.j + 4*self.u + 2*self.k + 2*self.l + self.w + self.m]
        S62=X[self.i + self.j + 4*self.u + 2*self.k + 2*self.l + self.w + self.m:self.i + self.j + 4*self.u + 2*self.k + 2*self.l + self.w + self.m + self.p]
        S71=X[self.i + self.j + 4*self.u + 2*self.k + 2*self.l + self.w + self.m + self.p:self.i + self.j + 4*self.u + 3*self.k + 3*self.l + self.w + self.m + self.p]
        S72=X[self.i + self.j + 4*self.u + 3*self.k + 3*self.l + self.w + self.m + self.p:self.i + self.j + 4*self.u + 3*self.k + 3*self.l + self.w + self.m + self.p + self.o]
        S81=X[self.i + self.j + 4*self.u + 3*self.k + 3*self.l + self.w + self.m + self.p + self.o: self.i + self.j + 4*self.u + 3*self.k + 3*self.l + self.w + self.m + self.p + 2*self.o]
        S82=X[self.i + self.j + 4*self.u + 3*self.k + 3*self.l + self.w + self.m + self.p + 2*self.o:self.i + self.j + 4*self.u + 3*self.k + 3*self.l + self.w + self.m + self.p + 2*self.o + self.t + self.c + self.g]
        # get the sorting indices
        x1 = np.argsort(S11)
        x2 = np.argsort(S12)
        y1 = np.argsort(S21)
        y2 = np.argsort(S22)
        u1 = np.argsort(S31)
        u2 = np.argsort(S32)
        z1 = np.argsort(S41)
        z2 = np.argsort(S42)
        f1 = np.argsort(S51)
        f2 = np.argsort(S52)
        q1 = np.argsort(S61)
        q2 = np.argsort(S62)
        r1 = np.argsort(S71)
        r2 = np.argsort(S72)
        h1 = np.argsort(S81)
        h2 = np.argsort(S82)
        eps = 1e-12

        xaloc = np.zeros((self.i + self.j, self.u), dtype=float)

        Production_capacity_aquaculture = self.params['aqua_sup']
        Production_capacity_farmers     = self.params['marine_sup']
        Combined_production = np.concatenate((Production_capacity_aquaculture, Production_capacity_farmers), axis=0)

        Auction_demand = self.params['auc_cap'].astype(float).copy()
        #print(Auction_demand)
        Market_demand  = float(
            np.sum(self.params['proc_dem'])/0.8
        + np.sum(self.params['can_dem']) /0.7
        + np.sum(self.params['fresh_dem'])
        )

        # assume x1, x2 are numpy arrays of indices (e.g., np.array([...], dtype=int))
        while (x1.size > 0) and (x2.size > 0) and (Market_demand > eps):
            i = int(x1[0]); j = int(x2[0])

            sup_i   = max(0.0, Combined_production[i])
            auc_j   = max(0.0, Auction_demand[j])
            md_left = max(0.0, Market_demand)

            if sup_i <= eps:
                x1 = np.delete(x1, 0)
                continue
            if auc_j <= eps:
                x2 = np.delete(x2, 0)
                continue

            alloc = min(sup_i, auc_j, md_left)
            if alloc <= eps:
                break

            xaloc[i, j] += alloc
            Combined_production[i] -= alloc
            Auction_demand[j]      -= alloc
            Market_demand          -= alloc

            # clamp & advance pointers when emptied
            if Combined_production[i] <= eps:
                Combined_production[i] = 0.0
                x1 = np.delete(x1, 0)
            if Auction_demand[j] <= eps:
                Auction_demand[j] = 0.0
                x2 = np.delete(x2, 0)
            if Market_demand <= eps:
                Market_demand = 0.0
                break

        xaloc = np.round(xaloc, 1)

        # print("xaloc",xaloc)
        # print("Auction_demand",Auction_demand)
        # Transportation cost
        Fij_u = xaloc.copy()
       
        TransportationCostij_u = np.vstack((self.params["C_af_ac"],self.params["C_mf_ac"]))

        fsttransportationCost = np.sum(Fij_u * TransportationCostij_u)



        OC_au = np.zeros((self.u), dtype=float) # OC_au meaning open/close auction center

        Quantity_in_auctions =np.sum(Fij_u,axis=0).copy() # quantity received by each auction

        for kk in range (self.u): # auction index
            if Quantity_in_auctions[kk] > 0:
                OC_au[kk] = 1

        FC_au = self.params['fc_auc'] # fixed cost auctions
        OPC_autions = np.sum(OC_au*FC_au) # opening cost auctions

 

        # yaloc = np.zeros((self.u ,self.k), dtype=float)

        # Auctions_capacities = Quantity_in_auctions.copy()
        # Capacity_process = self.params['proc_cap'].copy()
        
        # print("Capacity_process",Capacity_process)
        # Market_demand_proc = np.round(np.sum(self.params['proc_dem']/0.8),1)

        # while np.sum(Auctions_capacities) > 0 and np.sum(Capacity_process) > 0 :
        #     if Market_demand_proc == 0 :
        #         break
        #     yaloc[y1[0], y2[0]] = np.min([Auctions_capacities[y1[0]], Market_demand_proc])
        #     Market_demand_proc =  Market_demand_proc - yaloc[y1[0], y2[0]]
        #     Auctions_capacities[y1[0]] = Auctions_capacities[y1[0]] - yaloc[y1[0],y2[0]]
        #     Capacity_process[y2[0]] = Capacity_process[y2[0]] - yaloc[y1[0],y2[0]]
        #     if Capacity_process[y2[0]] == 0:
        #         y2 = np.delete(y2, 0)
                
        #     if Auctions_capacities[y1[0]] == 0:
        #         y1 = np.delete(y1, 0)
        
        # np.round(yaloc, 1, out=yaloc)  # modifies yaloc

        # print("yaloc",yaloc)


        yaloc = np.zeros((self.u, self.k), dtype=float)

        # make sure we don't mutate inputs and everything is float
        Auctions_capacities = np.asarray(Quantity_in_auctions, dtype=float).copy()   # what each auction actually received
        Capacity_process    = np.asarray(self.params['proc_cap'], dtype=float).copy()
        Market_demand_proc  = float(np.round(np.sum(self.params['proc_dem']) / 0.8, 1))

        print("Market_demand_proc",Market_demand_proc)
        # y1, y2 are numpy index arrays from argsort
        while (y1.size > 0) and (y2.size > 0) and (Market_demand_proc > eps):
            au = int(y1[0])   # current auction
            pr = int(y2[0])   # current processing unit

            auc_sup = max(0.0, Auctions_capacities[au])
            cap_pr  = max(0.0, Capacity_process[pr])
            md_left = max(0.0, Market_demand_proc)

            # advance pointers when current source/destination is (effectively) empty
            if auc_sup <= eps:
                y1 = np.delete(y1, 0)
                continue
            if cap_pr <= eps:
                y2 = np.delete(y2, 0)
                continue

            # allocate respecting ALL bounds
            alloc = min(auc_sup, cap_pr, md_left)
            if alloc <= eps:
                break

            yaloc[au, pr] += alloc
            Auctions_capacities[au] -= alloc
            Capacity_process[pr]    -= alloc
            Market_demand_proc      -= alloc

            # clamp & advance pointers
            if Auctions_capacities[au] <= eps:
                Auctions_capacities[au] = 0.0
                y1 = np.delete(y1, 0)
            if Capacity_process[pr] <= eps:
                Capacity_process[pr] = 0.0
                y2 = np.delete(y2, 0)
            if Market_demand_proc <= eps:
                Market_demand_proc = 0.0
                break

        # Only round for printing (avoid in-place rounding that can affect later steps)
        np.round(yaloc, 1, out=yaloc)  # modifies yaloc

        # print("yaloc",yaloc)


        # Transportation cost
        Fu_k = yaloc.copy()
        TransportationCostu_k = self.params["C_ac_pu"]

        scndtransportationCost = np.sum(Fu_k * TransportationCostu_k)


        OC_k = np.zeros((self.k), dtype=float) # OC_au meaning open/close auction center

        Quantity_in_processing =np.sum(Fu_k,axis=0).copy() # quantity received by each processing units

        for kk in range (self.k): # processing unit index
            if Quantity_in_processing[kk] > 0:
                OC_k[kk] = 1

        FC_k = self.params['fc_proc'] # fixed cost processing units

        OPC_processing = np.sum(OC_k*FC_k) # opening cost processing units

        purchasing_cost_processing_units = np.sum(self.params['pc_auc'][:, None] * yaloc) # puchasing cost processing units


        #Transportation cost

        # ualoc = np.zeros((self.u ,self.l), dtype=float)
        
        # Capacity_canning = self.params['can_cap'].copy()
        # Market_demand_canning = np.round(np.sum(self.params['can_dem'])/0.7,1)

        # while np.sum(Auctions_capacities) > 0 and np.sum(Capacity_canning) > 0 :
        #     if Market_demand_canning == 0 :
        #         break
        #     ualoc[u1[0], u2[0]] = np.min([Auctions_capacities[u1[0]], Market_demand_canning, Capacity_canning[u2[0]]])
        #     Market_demand_canning =  Market_demand_canning - ualoc[u1[0], u2[0]]
        #     Auctions_capacities[u1[0]] = Auctions_capacities[u1[0]] - ualoc[u1[0],u2[0]]
        #     Capacity_canning[u2[0]] = Capacity_canning[u2[0]] - ualoc[u1[0],u2[0]]
        #     if Capacity_canning[u2[0]] == 0:
        #         u2 = np.delete(u2, 0)
                
        #     if Auctions_capacities[u1[0]] == 0:
        #         u1 = np.delete(u1, 0)

        # np.round(ualoc, 1, out=ualoc)  # modifies ualoc

        # print("ualoc",ualoc)
        # # Transportation cost



        ualoc = np.zeros((self.u, self.l), dtype=float)

        # don't mutate inputs; ensure float arrays
        Capacity_canning       = np.asarray(self.params['can_cap'], dtype=float).copy()
        Market_demand_canning  = float(np.round(np.sum(self.params['can_dem']) / 0.7, 1))

        while (u1.size > 0) and (u2.size > 0) and (Market_demand_canning > eps):
            au = int(u1[0])  # auction index
            ca = int(u2[0])  # canning unit index

            auc_sup = max(0.0, Auctions_capacities[au])   # remaining stock at auction
            cap_ca  = max(0.0, Capacity_canning[ca])      # remaining canning capacity
            md_left = max(0.0, Market_demand_canning)     # remaining canning market demand

            # advance pointers if current nodes can't send/receive
            if auc_sup <= eps:
                u1 = np.delete(u1, 0)
                continue
            if cap_ca <= eps:
                u2 = np.delete(u2, 0)
                continue

            # allocate respecting ALL three bounds
            alloc = min(auc_sup, cap_ca, md_left)
            if alloc <= eps:
                break

            ualoc[au, ca]        += alloc
            Auctions_capacities[au] -= alloc
            Capacity_canning[ca]    -= alloc
            Market_demand_canning   -= alloc

            # clamp/advance
            if Auctions_capacities[au] <= eps:
                Auctions_capacities[au] = 0.0
                u1 = np.delete(u1, 0)
            if Capacity_canning[ca] <= eps:
                Capacity_canning[ca] = 0.0
                u2 = np.delete(u2, 0)
            if Market_demand_canning <= eps:
                Market_demand_canning = 0.0
                break

        # Only round for display (keep ualoc unrounded for downstream math)
        np.round(ualoc, 1, out=ualoc)  # modifies ualoc
        # print("ualoc",ualoc)



        Fu_l = ualoc.copy()
        TransportationCostu_l = self.params["C_ac_cf"]

        thrdtransportationCost = np.sum(Fu_l * TransportationCostu_l)

        OC_l = np.zeros((self.l), dtype=float) # OC_au meaning open/close auction center

        Quantity_in_canning_factories =np.sum(Fu_l,axis=0).copy() # quantity received by each canning units

        for kk in range (self.l): # canning unit index
            if Quantity_in_canning_factories[kk] > 0:
                OC_l[kk] = 1

        FC_l = self.params['fc_can'] # fixed cost canning units

        OPC_canning = np.sum(OC_l*FC_l) # opening cost canning units

        purchasing_cost_canning_factories = np.sum(self.params['pc_auc'][:, None] * ualoc)
 
        # zaloc = np.zeros((self.u ,self.w), dtype=float)

        # Market_demand_fresh = self.params['fresh_dem']

        # while np.sum(Auctions_capacities) > 0 and np.sum(Market_demand_fresh) > 0 :

        #     zaloc[z1[0], z2[0]] = np.min([Auctions_capacities[z1[0]], Market_demand_fresh[z2[0]]])
        #     Market_demand_fresh[z2[0]] =  Market_demand_fresh[z2[0]] - zaloc[z1[0], z2[0]]
        #     Auctions_capacities[z1[0]] = Auctions_capacities[z1[0]] - zaloc[z1[0],z2[0]]
        #     if Auctions_capacities[z1[0]] == 0:
        #         z1 = np.delete(z1, 0)
            
        #     if Market_demand_fresh[z2[0]] == 0:
        #         z2 = np.delete(z2, 0)

        
        # np.round(zaloc, 1, out=zaloc)  # modifies zaloc

        # print("zaloc",zaloc)
        zaloc = np.zeros((self.u, self.w), dtype=float)

        # don't mutate params; ensure float vector of per-market demands
        Market_demand_fresh = np.asarray(self.params['fresh_dem'], dtype=float).copy()
        Auctions_capacities = Auctions_capacities.copy()

        # z1, z2 are numpy index arrays from argsort
        while (z1.size > 0) and (z2.size > 0) \
            and (Auctions_capacities.sum() > eps) and (Market_demand_fresh.sum() > eps):
            au = int(z1[0])  # auction idx
            fm = int(z2[0])  # fresh market idx

            auc_sup = max(0.0, Auctions_capacities[au])   # remaining stock at this auction
            dem_fm  = max(0.0, Market_demand_fresh[fm])   # remaining demand at this fresh market

            # advance pointers if current nodes can't send/receive
            if auc_sup <= eps:
                z1 = np.delete(z1, 0)
                continue
            if dem_fm <= eps:
                z2 = np.delete(z2, 0)
                continue

            # allocate respecting BOTH bounds
            alloc = min(auc_sup, dem_fm)
            if alloc <= eps:
                break

            zaloc[au, fm] += alloc
            Auctions_capacities[au] -= alloc
            Market_demand_fresh[fm] -= alloc

            # clamp & advance
            if Auctions_capacities[au] <= eps:
                Auctions_capacities[au] = 0.0
                z1 = np.delete(z1, 0)
            if Market_demand_fresh[fm] <= eps:
                Market_demand_fresh[fm] = 0.0
                z2 = np.delete(z2, 0)


        np.round(zaloc, 1, out=zaloc)  # modifies zaloc

        # print("zaloc",zaloc)


        # Transportation cost
        Fu_w = zaloc.copy()
        TransportationCostu_w = self.params["C_ac_fm"]

        forthtransportationCost = np.sum(Fu_w * TransportationCostu_w)


 
        purchasing_cost_fresh_customers = np.sum(self.params['pc_auc'][:, None] * zaloc)
        

        # faloc = np.zeros((self.k ,self.m), dtype=float)

        # Processing_capacities = np.sum(yaloc,axis=0).copy()

        # Market_demand_processing_customers = self.params['proc_dem']

        # while np.sum(Processing_capacities) > 0 and np.sum(Market_demand_processing_customers) > 0 :

        #     faloc[f1[0], f2[0]] = np.min([Processing_capacities[f1[0]], Market_demand_processing_customers[f2[0]]])
        #     Market_demand_processing_customers[f2[0]] =  Market_demand_processing_customers[f2[0]] - faloc[f1[0], f2[0]]
        #     Processing_capacities[f1[0]] = Processing_capacities[f1[0]] - faloc[f1[0],f2[0]]
        #     if Market_demand_processing_customers[f2[0]] == 0:
        #         f2 = np.delete(f2, 0)
                
        #     if Processing_capacities[f1[0]] == 0:
        #         f1 = np.delete(f1, 0)

        # np.round(faloc, 1, out=faloc)  # modifies faloc
        

        # print("faloc",faloc)
        # --- Processing -> Processing customers (robust) ---
        eps = 1e-9

        faloc = np.zeros((self.k, self.m), dtype=float)

        # supply from processing units (what they actually received from auctions)
        Processing_capacities = np.sum(yaloc, axis=0).astype(float).copy()  # shape (k,)

        # per-customer demands (do not mutate params)
        Market_demand_processing_customers = np.asarray(self.params['proc_dem'], dtype=float).copy()  # shape (m,)

        # f1, f2 are numpy index arrays from argsort
        while (f1.size > 0) and (f2.size > 0) and (Market_demand_processing_customers.sum() > eps):
            pr = int(f1[0])  # processing unit index
            pc = int(f2[0])  # processing customer index

            sup_pr = max(0.0, Processing_capacities[pr])
            dem_pc = max(0.0, Market_demand_processing_customers[pc])

            # advance pointers if current nodes can't send/receive
            if sup_pr <= eps:
                f1 = np.delete(f1, 0)
                continue
            if dem_pc <= eps:
                f2 = np.delete(f2, 0)
                continue

            # allocate respecting BOTH bounds
            alloc = min(sup_pr, dem_pc)
            if alloc <= eps:
                break

            faloc[pr, pc] += alloc
            Processing_capacities[pr] -= alloc
            Market_demand_processing_customers[pc] -= alloc

            # clamp & advance
            if Processing_capacities[pr] <= eps:
                Processing_capacities[pr] = 0.0
                f1 = np.delete(f1, 0)
            if Market_demand_processing_customers[pc] <= eps:
                Market_demand_processing_customers[pc] = 0.0
                f2 = np.delete(f2, 0)



        np.round(faloc, 1, out=faloc)  # modifies faloc

        Fk_m = faloc.copy()
        TransportationCostk_m = self.params["C_pu_psd"]

        fifthtransportationCost = np.sum(Fk_m * TransportationCostk_m)

        # print("faloc",faloc)



        Quantity_produced_in_process = np.sum(faloc, axis=1)

        Prodction_cost_processing_units = np.sum(Quantity_produced_in_process*self.params['pr_proc'])

        #print("Prudction_cost_processing_units",Prodction_cost_processing_units)


        # caloc = np.zeros((self.l ,self.p), dtype=float)

        # Canning_capacities = np.sum(ualoc,axis=0).copy()

        # Market_demand_canning_customers = self.params['can_dem']

        # while np.sum(Canning_capacities) > 0 and np.sum(Market_demand_canning_customers) > 0 :

        #     caloc[q1[0], q2[0]] = np.min([Canning_capacities[q1[0]], Market_demand_canning_customers[q2[0]]])
        #     Market_demand_canning_customers[q2[0]] =  Market_demand_canning_customers[q2[0]] - caloc[q1[0], q2[0]]
        #     Canning_capacities[q1[0]] = Canning_capacities[q1[0]] - caloc[q1[0],q2[0]]
        #     if Market_demand_canning_customers[q2[0]] == 0:
        #         q2 = np.delete(q2, 0)
                
        #     if Canning_capacities[q1[0]] == 0:
        #         q1 = np.delete(q1, 0)
        
        # np.round(caloc, 1, out=caloc)  # modifies xaloc

        # print("caloc",caloc)

        caloc = np.zeros((self.l, self.p), dtype=float)

        # supply from canning units (what they actually received from auctions)
        Canning_capacities = np.sum(ualoc, axis=0).astype(float).copy()   # shape (l,)

        # per-customer demands (do not mutate params)
        Market_demand_canning_customers = np.asarray(self.params['can_dem'], dtype=float).copy()  # shape (p,)

        # q1, q2 are numpy index arrays from argsort
        while (q1.size > 0) and (q2.size > 0) and (Market_demand_canning_customers.sum() > eps):
            ca = int(q1[0])  # canning unit index
            cc = int(q2[0])  # canning customer index

            sup_ca = max(0.0, Canning_capacities[ca])
            dem_cc = max(0.0, Market_demand_canning_customers[cc])

            # advance pointers if current nodes can't send/receive
            if sup_ca <= eps:
                q1 = np.delete(q1, 0)
                continue
            if dem_cc <= eps:
                q2 = np.delete(q2, 0)
                continue

            # allocate respecting BOTH bounds
            alloc = min(sup_ca, dem_cc)
            if alloc <= eps:
                break

            caloc[ca, cc] += alloc
            Canning_capacities[ca] -= alloc
            Market_demand_canning_customers[cc] -= alloc

            # clamp & advance
            if Canning_capacities[ca] <= eps:
                Canning_capacities[ca] = 0.0
                q1 = np.delete(q1, 0)
            if Market_demand_canning_customers[cc] <= eps:
                Market_demand_canning_customers[cc] = 0.0
                q2 = np.delete(q2, 0)


        np.round(caloc, 1, out=caloc)  # modifies xaloc

        # print("caloc",caloc)


        Quantity_produced_in_canning = np.sum(caloc, axis=1)

        Prodction_cost_canning_units = np.sum(Quantity_produced_in_canning*self.params['pr_can'])

        # print("Prudction_cost_canning_units",Prodction_cost_canning_units)

        # Transportation cost
        Fl_p = caloc.copy()
        TransportationCostl_p = self.params["C_cf_csd"]

        sixthtransportationCost = np.sum(Fl_p * TransportationCostl_p)


        # raloc = np.zeros((self.k + self.l ,self.o), dtype=float)
        # #Total_demand_waste  = np.round((np.sum(self.params['proc_dem'])/0.8)*0.2 + (np.sum(self.params['can_dem'])/0.7)*0.3,1)
        
        # Waste_capacities = self.params['waste_cap']

        # Combined_production_to_waste = np.concatenate((Processing_capacities, Canning_capacities), axis=0) # remian of the capacity
        
        # while np.sum(Combined_production_to_waste) > 0 and np.sum(Waste_capacities) > 0 :

        #     raloc[r1[0], r2[0]] = np.min([Combined_production_to_waste[r1[0]], Waste_capacities[r2[0]]])
        #     Waste_capacities[r2[0]] =  Waste_capacities[r2[0]] - raloc[r1[0], r2[0]]
        #     Combined_production_to_waste[r1[0]] = Combined_production_to_waste[r1[0]] - raloc[r1[0],r2[0]]
        #     if Waste_capacities[r2[0]] == 0:
        #         r2 = np.delete(r2, 0)
                
        #     if Combined_production_to_waste[r1[0]] == 0:
        #         r1 = np.delete(r1, 0)

        # np.round(raloc, 1, out=raloc)  # modifies xaloc
        # print("raloc",raloc)

        raloc = np.zeros((self.k + self.l, self.o), dtype=float)

        # don't mutate inputs; ensure float arrays
        Waste_capacities = np.asarray(self.params['waste_cap'], dtype=float).copy()  # shape (o,)

        # leftover supply from processing & canning (what they *still* have after serving customers)
        Combined_production_to_waste = np.concatenate(
            (np.asarray(Processing_capacities, dtype=float),
            np.asarray(Canning_capacities, dtype=float)),
            axis=0
        ).copy()  # shape (k + l,)

        # r1, r2 are numpy index arrays from argsort
        while (r1.size > 0) and (r2.size > 0) \
            and (Combined_production_to_waste.sum() > eps) and (Waste_capacities.sum() > eps):
            src = int(r1[0])  # source: processing/canning index (0..k-1 then k..k+l-1)
            wf  = int(r2[0])  # waste factory index

            sup_src = max(0.0, Combined_production_to_waste[src])
            cap_wf  = max(0.0, Waste_capacities[wf])

            # advance pointers if current nodes can't send/receive
            if sup_src <= eps:
                r1 = np.delete(r1, 0)
                continue
            if cap_wf <= eps:
                r2 = np.delete(r2, 0)
                continue

            # allocate respecting BOTH bounds
            alloc = min(sup_src, cap_wf)
            if alloc <= eps:
                break

            raloc[src, wf] += alloc
            Combined_production_to_waste[src] -= alloc
            Waste_capacities[wf]              -= alloc

            # clamp & advance
            if Combined_production_to_waste[src] <= eps:
                Combined_production_to_waste[src] = 0.0
                r1 = np.delete(r1, 0)
            if Waste_capacities[wf] <= eps:
                Waste_capacities[wf] = 0.0
                r2 = np.delete(r2, 0)


        np.round(raloc, 1, out=raloc)  # modifies xaloc
        # print("raloc",raloc)




        # Transportation cost
        Fkl_o = raloc.copy()
        TransportationCostkl_o = np.concatenate((self.params["C_pu_wu"], self.params["C_cf_wu"]), axis=0)
        seventhtransportationCost = np.sum(Fkl_o * TransportationCostkl_o)

        OC_o = np.zeros((self.o), dtype=float) # OC_au meaning open/close waste factory

        Quantity_in_waste_factories =np.sum(Fkl_o,axis=0).copy() # quantity received by each waste factory units

        for kk in range (self.o): # waste factory index
            if Quantity_in_waste_factories[kk] > 0:
                OC_o[kk] = 1

        FC_o = self.params['fc_waste'] # fixed cost waste factory units

        OPC_waste_factory = np.sum(OC_o*FC_o) # opening cost waste factory units

        # haloc = np.zeros((self.o ,self.t + self.c + self.g), dtype=float)

        # Quantity_in_waste_factories = np.sum(raloc, axis=0)
        
        # Demand_waste_customers = np.concatenate((self.params['agri_dem'], self.params['pet_dem'], self.params['phar_dem']))

        # while np.sum(Quantity_in_waste_factories) > 0 and np.sum(Demand_waste_customers) > 0 :
    
        #     haloc[h1[0], h2[0]] = np.min([Quantity_in_waste_factories[h1[0]], Demand_waste_customers[h2[0]]])
        #     Demand_waste_customers[h2[0]] =  Demand_waste_customers[h2[0]] - haloc[h1[0], h2[0]]
        #     Quantity_in_waste_factories[h1[0]] = Quantity_in_waste_factories[h1[0]] - haloc[h1[0],h2[0]]
        #     if Demand_waste_customers[h2[0]] == 0:
        #         h2 = np.delete(h2, 0)
                
        #     if Quantity_in_waste_factories[h1[0]] == 0:
        #         h1 = np.delete(h1, 0)

        # np.round(haloc, 1, out=haloc)  # modifies xaloc

        # print(haloc)



        haloc = np.zeros((self.o, self.t + self.c + self.g), dtype=float)

        # supply from waste factories (what they actually received)
        Quantity_in_waste_factories = np.sum(raloc, axis=0).astype(float).copy()  # shape (o,)

        # per-customer demands (agri, pet, pharma) — do not mutate params
        Demand_waste_customers = np.concatenate(
            (
                np.asarray(self.params['agri_dem'], dtype=float),
                np.asarray(self.params['pet_dem'],  dtype=float),
                np.asarray(self.params['phar_dem'], dtype=float),
            )
        ).copy()  # shape (t + c + g,)

        # h1, h2 are numpy index arrays from argsort
        while (h1.size > 0) and (h2.size > 0) \
            and (Quantity_in_waste_factories.sum() > eps) and (Demand_waste_customers.sum() > eps):
            wf = int(h1[0])  # waste factory index
            wc = int(h2[0])  # waste customer index

            sup_wf = max(0.0, Quantity_in_waste_factories[wf])
            dem_wc = max(0.0, Demand_waste_customers[wc])

            # advance pointers if current nodes can't send/receive
            if sup_wf <= eps:
                h1 = np.delete(h1, 0)
                continue
            if dem_wc <= eps:
                h2 = np.delete(h2, 0)
                continue

            # allocate respecting BOTH bounds
            alloc = min(sup_wf, dem_wc)
            if alloc <= eps:
                break

            haloc[wf, wc] += alloc
            Quantity_in_waste_factories[wf] -= alloc
            Demand_waste_customers[wc]      -= alloc

            # clamp & advance
            if Quantity_in_waste_factories[wf] <= eps:
                Quantity_in_waste_factories[wf] = 0.0
                h1 = np.delete(h1, 0)
            if Demand_waste_customers[wc] <= eps:
                Demand_waste_customers[wc] = 0.0
                h2 = np.delete(h2, 0)



        np.round(haloc, 1, out=haloc)  # modifies xaloc

        # print("haloc",haloc)

        Quantity_produced_in_waste_factories = np.sum(haloc, axis=1)

        Prodction_cost_waste_units = np.sum(Quantity_produced_in_waste_factories*self.params['pr_waste'])

        # print("Prudction_cost_waste_units",Prodction_cost_waste_units)


        # Transportation cost
        Fo_tcg = haloc.copy()
        TransportationCosto_tcg = np.concatenate((self.params["C_wu_ag"], self.params["C_wu_pet"], self.params["C_wu_ph"]), axis=1)

        eighthtransportationCost = np.sum(Fo_tcg * TransportationCosto_tcg)

        TPC =  purchasing_cost_processing_units + purchasing_cost_canning_factories + purchasing_cost_fresh_customers # purchasing cost 
        TTC = fsttransportationCost + scndtransportationCost + thrdtransportationCost + forthtransportationCost + fifthtransportationCost + sixthtransportationCost + seventhtransportationCost + eighthtransportationCost
        TOC = OPC_autions + OPC_processing + OPC_canning + OPC_waste_factory
        TPrC = Prodction_cost_processing_units + Prodction_cost_canning_units + Prodction_cost_waste_units
        # print("TPC",TPC)
        # print("TTC",TTC)
        # print("TOC",TOC)
        # print("TPrc", TPrC)
        # print(TTC + TPC + TOC + TPrC)

        

        # flows = {
        #     "xaloc": xaloc,
        #     "yaloc": yaloc,
        #     "ualoc": ualoc,
        #     "zaloc": zaloc,
        #     "faloc": faloc,
        #     "caloc": caloc,
        #     "raloc": raloc,
        #     "haloc": haloc,
        # }
        # plot_result(instance, flows, threshold=1e-6)  

        total =  TTC + TPC + TOC + TPrC, {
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
    "Fij_u":Fij_u,
    "Fu_k":Fu_k,
    "Fu_l":Fu_l,
    "Fu_w":Fu_w,
    "Auctions_capacities":Auctions_capacities
}
        return total





if __name__ == "__main__":
    decoder = Decoder(encoder,**instance_build)
    decoder_data = decoder.cost_function(encoder.encode())
    print(decoder_data)

