from asyncio.log import logger
import sys
import os
import time
import logging

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.append(parent_dir)

import numpy as np
from constants import DIM, BOUNDS
from DixonPriceFunction import DixonPriceFunction
from artificial_bee_colony import ArtificialBeeColony

# Вимикаємо детальний вивід кожної ітерації під час експериментів
logger.setLevel(logging.WARNING)

# 1. Генеруємо 10 випадкових seed-ів за допомогою головного генератора numpy
master_rng = np.random.default_rng(None)
SEEDS = master_rng.integers(0, 1_000_000, size=10).tolist()

PARAMS = {
    "pop_size": 40,
    "max_iter": 800,
    "limit": 100,
    "mutation_rate": 0.5,
    "stopping_criterion": "stagnation",
    "stagnation_limit": 50,
    "tolerance": 1e-6,
}

func = DixonPriceFunction(dim=DIM, bounds=BOUNDS)
exact_x = func.get_exact_optimum()

results = []
report_lines = []

def log_line(text=""):
    """Виводить рядок у консоль та зберігає його для запису у файл."""
    print(text)
    report_lines.append(text)

log_line("=" * 88)
log_line(f"ЕКСПЕРИМЕНТ 2.1.3: 10 незалежних прогонів ABC зі випадковими SEED (DIM={DIM})")
log_line(f"Згенеровані випадкові Seeds: {SEEDS}")
log_line("=" * 88)
log_line(f"{'№':<3} | {'Seed':<8} | {'Найкраще f(x)':<16} | {'Відстань L2':<14} | {'Ітерацій':<10} | {'Час (мс)':<10}")
log_line("-" * 88)

for idx, seed in enumerate(SEEDS, start=1):
    # Передаємо згенерований випадковий seed у конструктор
    abc = ArtificialBeeColony(func=func, seed=int(seed), **PARAMS)
    
    t_start = time.perf_counter()
    best_pos, best_cost, iters = abc.optimize()
    elapsed_ms = (time.perf_counter() - t_start) * 1000.0
    
    l2_dist = float(np.linalg.norm(best_pos - exact_x))
    
    results.append({
        "run": idx,
        "seed": seed,
        "best_cost": best_cost,
        "l2_dist": l2_dist,
        "iters": iters,
        "time_ms": elapsed_ms,
        "best_pos": best_pos
    })
    
    log_line(f"{idx:<3} | {seed:<8} | {best_cost:<16.8f} | {l2_dist:<14.6f} | {iters:<10d} | {elapsed_ms:<10.2f}")

# 2. Агрегована статистика за всіма прогонами
costs = np.array([r["best_cost"] for r in results])
l2s = np.array([r["l2_dist"] for r in results])
iters_arr = np.array([r["iters"] for r in results])
times_arr = np.array([r["time_ms"] for r in results])

best_run = min(results, key=lambda r: r["best_cost"])
worst_run = max(results, key=lambda r: r["best_cost"])

log_line("=" * 88)
log_line("ЗВЕДЕНА СТАТИСТИКА (за 10 випадковими прогонами):")
log_line(f"  • Найкраще f(x) (Min)  : {np.min(costs):.8f} (Seed={best_run['seed']})")
log_line(f"  • Найгірше f(x) (Max)   : {np.max(costs):.8f} (Seed={worst_run['seed']})")
log_line(f"  • Середнє f(x) (Mean)   : {np.mean(costs):.8f}")
log_line(f"  • Медіана f(x) (Median) : {np.median(costs):.8f}")
log_line(f"  • Стд. відхилення (Std) : {np.std(costs):.8f}")
log_line("-" * 88)
log_line(f"  • Середня похибка L2    : {np.mean(l2s):.6f} ± {np.std(l2s):.6f} (Min L2: {np.min(l2s):.6f})")
log_line(f"  • Середня к-сть ітерацій: {np.mean(iters_arr):.1f} (Min: {np.min(iters_arr)}, Max: {np.max(iters_arr)})")
log_line(f"  • Середній час прогону  : {np.mean(times_arr):.2f} мс")
log_line("=" * 88)

# 3. Збереження у текстовий файл у корені проєкту (папці 'code')
output_filepath = os.path.join(parent_dir, "results_2_1_3.txt")
with open(output_filepath, "w", encoding="utf-8") as f:
    f.write("\n".join(report_lines) + "\n")

log_line(f"\n[УСПІХ] Таблицю з результатами збережено у файл:\n{output_filepath}")