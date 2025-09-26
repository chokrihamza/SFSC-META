# results_logger.py (or paste in the same file where you call the solver)
from pathlib import Path
from typing import Dict, List, Tuple
from prettytable import PrettyTable
import re

class ResultsLogger:
    """
    Logs flow quantities to an incremented file like:
      log_exact_model/flow_tables_001.log
    Expects `results["flows"]` with keys:
      x_af_ac, x_mf_ac, x_ac_pu, x_ac_cf, x_ac_fm,
      x_pu_psd, x_cf_csd, x_pu_wu, x_cf_wu, x_wu_ag, x_wu_pet, x_wu_ph
    and an `instance` dict with *_loc arrays to infer sizes.
    """

    # (flow_key, From label, To label, from_layer_in_instance, to_layer_in_instance)
    FLOW_SPECS: List[Tuple[str, str, str, str, str]] = [
        ("x_af_ac",  "Aquaculture", "Auction",        "aqua_loc",      "auc_loc"),
        ("x_mf_ac",  "Fisher",      "Auction",        "marine_loc",    "auc_loc"),
        ("x_ac_pu",  "Auction",     "Processing",     "auc_loc",       "proc_loc"),
        ("x_ac_cf",  "Auction",     "Canning",        "auc_loc",       "can_loc"),
        ("x_ac_fm",  "Auction",     "Market",         "auc_loc",       "fresh_cus_loc"),
        ("x_pu_psd", "Processing",  "ProcessedDist",  "proc_loc",      "proc_cus_loc"),
        ("x_cf_csd", "Canning",     "CannedDist",     "can_loc",       "can_cus_loc"),
        ("x_pu_wu",  "Processing",  "Waste",          "proc_loc",      "waste_loc"),
        ("x_cf_wu",  "Canning",     "Waste",          "can_loc",       "waste_loc"),
        ("x_wu_ag",  "Waste",       "Agri",           "waste_loc",     "agri_cus_loc"),
        ("x_wu_pet", "Waste",       "Pet",            "waste_loc",     "pet_cus_loc"),
        ("x_wu_ph",  "Waste",       "Pharma",         "waste_loc",     "phar_cus_loc"),
    ]

    @staticmethod
    def _next_log_path(prefix="flow_tables", ext=".log", folder="log_exact_model") -> Path:
        folder_path = Path(folder)
        folder_path.mkdir(parents=True, exist_ok=True)
        pat = re.compile(rf"^{re.escape(prefix)}_(\d+){re.escape(ext)}$")
        nums = [int(m.group(1)) for p in folder_path.iterdir() if (m := pat.match(p.name))]
        n = (max(nums) + 1) if nums else 1
        return folder_path / f"{prefix}_{n:03d}{ext}"

    @staticmethod
    def _table_from_flows(
        flows: List[Tuple[int, int, float]],
        n_from: int,
        n_to: int,
        from_label: str,
        to_label: str,
        fmt: str = ".1f",
        zero: str = "0",
    ) -> PrettyTable:
        # aggregate in case multiple arcs repeated
        mat = [[0.0 for _ in range(n_to)] for __ in range(n_from)]
        for i, j, v in flows or []:
            if 0 <= i < n_from and 0 <= j < n_to:
                mat[i][j] += float(v)

        table = PrettyTable()
        header = [f"{from_label}\\{to_label}"] + [f"{to_label}_{j}" for j in range(n_to)]
        table.field_names = header

        for i in range(n_from):
            row = [f"{from_label}_{i}"]
            for j in range(n_to):
                qty = mat[i][j]
                row.append(f"{qty:{fmt}}" if qty else zero)
            table.add_row(row)
        return table

    def log(self, instance: Dict, results: Dict,
            folder: str = "log_exact_model",
            prefix: str = "flow_tables",
            ext: str = ".log") -> Path:
        """
        Writes all flow tables to a new incremented log file.
        Returns the created Path.
        """
        flows_dict: Dict[str, List[Tuple[int, int, float]]] = results.get("flows", {}) or {}
        log_path = self._next_log_path(prefix=prefix, ext=ext, folder=folder)

        with open(log_path, "w", encoding="utf-8") as f:
            f.write(f"Solver status: {results.get('status')}\n")
            if results.get("obj") is not None:
                f.write(f"Objective    : {results.get('obj')}\n")
            f.write("\n")

            for key, from_label, to_label, from_layer, to_layer in self.FLOW_SPECS:
                if from_layer not in instance or to_layer not in instance:
                    continue
                n_from = len(instance[from_layer])
                n_to   = len(instance[to_layer])
                flows = flows_dict.get(key, [])  # list of (i,j,val)

                table = self._table_from_flows(
                    flows=flows,
                    n_from=n_from,
                    n_to=n_to,
                    from_label=from_label,
                    to_label=to_label,
                )
                f.write(f"=== Flow Table: {from_label} to {to_label} ({key}) ===\n")
                f.write(str(table))
                f.write("\n\n")

        return log_path
