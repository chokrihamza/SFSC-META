from .helper_function import ApplySwap,ApplyReversion
from .build_inputs import build_inputs_from_instance, load_instance
from .encoder import Encoder
from .decoder import Decoder
# -------- Parallel multi-run SA (process-based) --------
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import time
import matplotlib.pyplot as plt
import numpy as np
import random
import math
import os

instance = os.path.join("data", "SFLP", "SFLP_5_5_3_2_2_2_2_2_2_2_2_2_s42_france_hautsdefrance.json")

loaded_instance = load_instance(instance, index=0)
instance_build = build_inputs_from_instance(loaded_instance)
encoder = Encoder(instance)

decoder = Decoder(encoder,**instance_build)
current_solution = encoder.encode()
# Simulated Annealing with s
# Sub-iterations for swap, insertion, and reversion
# Simulated Annealing with sub-iterations
def simulated_annealing_with_subiterations(
    current_solution=current_solution,
    initial_temp=1200,
    min_temp=1e-3,
    alpha=0.98,
    max_iter=200,
    sub_iter=10,
    neighborhood_struct=ApplySwap,
):
    # Initialize
    current_cost, current_aux = decoder.cost_function(current_solution)  # <— keep 2nd term
    start_time = time.time()

    best_solution = current_solution.copy()
    best_cost = current_cost
    best_aux = current_aux                     # <— track the 2nd term for the best solution
    cost_history = [current_cost]

    temp = initial_temp
    iteration = 0
    hitting_time = 0.0

    while temp > min_temp and iteration < max_iter:
        for _ in range(sub_iter):
            operator = neighborhood_struct
            new_solution = operator(current_solution.copy())

            # Evaluate new solution
            new_cost, new_aux = decoder.cost_function(new_solution)  # <— keep 2nd term

            # Metropolis acceptance
            if new_cost <= current_cost:
                accept = True
            else:
                delta = new_cost - current_cost
                accept = (np.random.rand() < np.exp(-delta / temp))

            if accept:
                current_solution = new_solution.copy()
                current_cost = new_cost
                current_aux = new_aux          # <— keep current 2nd term in sync

                # Update best found so far
                if new_cost < best_cost:
                    best_solution = new_solution.copy()
                    best_cost = new_cost
                    best_aux = new_aux         # <— capture the 2nd term for the best
                    hitting_time = time.time() - start_time

        temp *= alpha
        iteration += 1
        cost_history.append(current_cost)

    # Return the extra value
    return best_solution, best_cost, best_aux, cost_history, hitting_time



# --- run & plot in main ---
if __name__ == "__main__":
    # Optional: reproducibility
    np.random.seed(45)

    # SA hyperparameters (tweak as you like)
    initial_temp = 1200
    min_temp = 1e-3
    alpha = 0.99
    max_iter = 3000
    sub_iter = 30

    best_solution, best_cost,best_aux, cost_history, hitting_time = simulated_annealing_with_subiterations(
        current_solution=current_solution,
        initial_temp=initial_temp,
        min_temp=min_temp,
        alpha=alpha,
        max_iter=max_iter,
        sub_iter=sub_iter,
        neighborhood_struct=ApplySwap,
    )

    # Console summary
    print(f"Initial cost     : {cost_history[0]:.6f}")
    print(f"Final cost       : {cost_history[-1]:.6f}")
    print(f"Best cost        : {best_cost:.6f}")
    print(f"Iterations run   : {len(cost_history)-1}")
    print(f"Hitting time (s) : {hitting_time:.3f}")
    print(f"Best values: {best_aux}")

    # Build curves
    iters = np.arange(len(cost_history))
    best_history = np.minimum.accumulate(cost_history)
    temps = initial_temp * (alpha ** iters)

    # Plot improvement over time
    fig, ax1 = plt.subplots(figsize=(9, 5))
    ax1.plot(iters, cost_history, label="Current cost", linewidth=1.5)
    ax1.plot(iters, best_history, label="Best-so-far cost", linewidth=2)
    ax1.set_xlabel("SA iteration")
    ax1.set_ylabel("Cost")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper right")

    # Temperature on secondary axis
    ax2 = ax1.twinx()
    ax2.plot(iters, temps, linestyle="--", linewidth=1, label="Temperature")
    ax2.set_ylabel("Temperature")
    ax2.set_yscale("log")

    plt.title("Simulated Annealing — Cost Improvement Over Time")
    fig.tight_layout()
    plt.savefig("sa_improvement_over_time.png", dpi=150, bbox_inches="tight")
    plt.show()