import os
from Cplex.Cplex_model import CplexModel
from utils.data_utils import load_instance_from_file
from utils.results_logger import ResultsLogger
path_to_cplex = r'C:\Program Files\IBM\ILOG\CPLEX_Studio_Community2212\cplex\bin\x64_win64\cplex.exe'

# Enable solver log output

instance_path = os.path.join("data", "SFLP", "SFLP_5_5_3_2_2_2_2_2_2_2_2_2_s42_france_hautsdefrance.json")

instance_dict = load_instance_from_file(instance_path)[0] # Load the first instance from the list

if __name__ == "__main__":
    print("Cplex model with PuLP")
    model = CplexModel(instance_dict=instance_dict)
    results = model.solve_problem(path_to_cplex = path_to_cplex, log=True)
    print("transportation_costs",results["costs"])
    logger = ResultsLogger()
    log_file = logger.log(instance_dict, results, folder="log_exact_model", prefix="flow_tables")
    print(f"Wrote flow tables to: {log_file}")