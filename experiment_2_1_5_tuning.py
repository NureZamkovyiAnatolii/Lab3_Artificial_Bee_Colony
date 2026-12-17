import sys
import os
import json
import logging

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.append(parent_dir)

import numpy as np
import matplotlib.pyplot as plt
from constants import DIM, BOUNDS
from DixonPriceFunction import DixonPriceFunction
from artificial_bee_colony import ArtificialBeeColony
from modified_artificial_bee_colony import ModifiedArtificialBeeColony
# Вимикаємо зайвий лог під час ітерацій перебору
logger = logging.getLogger("ModifiedArtificialBeeColony")
logger.setLevel(logging.ERROR)

func = DixonPriceFunction(dim=DIM, bounds=BOUNDS)
exact_x = func.get_exact_optimum()

# 1. Генеруємо 10 випадкових seed-ів за допомогою головного генератора numpy
master_rng = np.random.default_rng(None)
SEEDS = master_rng.integers(0, 1_000_000, size=10).tolist()

# Базові параметри для старту дослідження
base_params = {
    "pop_size": 40,
    "max_iter": 300,
    "limit": 100,
    "mutation_rate": 0.5,
    "stopping_criterion": "stagnation",
    "stagnation_limit": 50,
    "tolerance": 1e-6,
}

# Розширена сітка параметрів для дослідження їхнього впливу
param_grid = {
    "pop_size": [20, 40, 60, 80],
    "limit": [30, 50, 100, 150],
    "mutation_rate": [0.2, 0.4, 0.5, 0.7, 0.9],
    "stagnation_limit": [30, 50, 80, 100],
}

# ==============================================================================
# ВИБІР КРИТЕРІЮ ОЦІНКИ ЯКОСТІ («l2» або «fx»)
# ==============================================================================
OPTIMIZATION_METRIC = "l2"  # Оберіть: "l2" (відстань до x*) або "fx" (значення функції)


def evaluate_config(params: dict, metric_type: str = "l2") -> tuple[float, float, float]:
    """
    Універсальна функція оцінки конфігурації.
    Метрики:
    - Середнє значення обраної цілі (L2 відстань або f(x))
    - Стандартне відхилення (стабільність)
    - Середня кількість ітерацій (швидкість збіжності)
    """
    scores_list = []
    iters_list = []
    
    for s in SEEDS:
        abc = ArtificialBeeColony(func=func, seed=s, **params)
        best_pos, best_cost, iters = abc.optimize()
        
        if metric_type == "l2":
            score = float(np.linalg.norm(best_pos - exact_x))
        elif metric_type == "fx":
            score = float(best_cost)
        else:
            raise ValueError(f"Невідомий тип метрики: {metric_type}. Оберіть 'l2' або 'fx'.")
            
        scores_list.append(score)
        iters_list.append(iters)
        
    mean_score = float(np.mean(scores_list))
    std_score = float(np.std(scores_list))
    mean_iters = float(np.mean(iters_list))
    
    return mean_score, std_score, mean_iters


print("=" * 100)
print(f" ДОСЛІДЖЕННЯ ВПЛИВУ ПАРАМЕТРІВ ABC ЗА МЕТРИКОЮ: [{OPTIMIZATION_METRIC.upper()}] (Покоординатний спуск)")
print("=" * 100)

current_best_params = base_params.copy()
best_score, best_std, best_iters = evaluate_config(current_best_params, metric_type=OPTIMIZATION_METRIC)

print(f"Стартова база | Параметри: {current_best_params}")
print(f"Середнє {OPTIMIZATION_METRIC}: {best_score:.6f} (std: {best_std:.6f}) | Сер. ітерацій: {best_iters:.1f}\n" + "-" * 100)

# Покоординатний спуск (2 проходи по сітці)
for cycle in range(1, 3):
    print(f"\n>>> ЦИКЛ ДОСЛІДЖЕННЯ #{cycle} <<<")
    cycle_improved = False

    for param_name, candidates in param_grid.items():
        print(f"\n[Дослідження параметра]: '{param_name}' | Базове значення: {current_best_params[param_name]}")
        best_val_for_param = current_best_params[param_name]
        param_improved = False

        for val in candidates:
            if val == current_best_params[param_name]:
                continue

            trial_params = current_best_params.copy()
            trial_params[param_name] = val
            
            score_val, score_std, score_iters = evaluate_config(trial_params, metric_type=OPTIMIZATION_METRIC)

            if score_val < best_score:
                diff = best_score - score_val
                print(f"  -> {param_name} = {val:<5} | Сер. {OPTIMIZATION_METRIC} = {score_val:.6f} (std: {score_std:.6f}) | [ПОКРАЩЕННЯ на -{diff:.6f}]")
                best_score = score_val
                best_std = score_std
                best_iters = score_iters
                best_val_for_param = val
                param_improved = True
                cycle_improved = True
            else:
                print(f"  -> {param_name} = {val:<5} | Сер. {OPTIMIZATION_METRIC} = {score_val:.6f} (std: {score_std:.6f}) | [без покращення]")

        if param_improved:
            current_best_params[param_name] = best_val_for_param
            print(f"  [ОБРАНО НОВЕ ЗНАЧЕННЯ] {param_name} = {best_val_for_param} (Нове сер. {OPTIMIZATION_METRIC}: {best_score:.6f})")
        else:
            print(f"  [ЗАЛИШЕНО ПОПЕРЕДНЄ] {param_name} = {current_best_params[param_name]}")

    if not cycle_improved:
        print("\n[ІНФО] На цьому проході покращень не зафіксовано. Збіжність досягнута.")
        break

print("\n" + "=" * 100)
print(f"РЕЗУЛЬТАТИ ДОСЛІДЖЕННЯ ТА НАЙКРАЩІ ПАРАМЕТРИ (критерій: {OPTIMIZATION_METRIC.upper()}):")
for k, v in current_best_params.items():
    print(f"  • {k}: {v}")
print(f"Фінальне середнє значення {OPTIMIZATION_METRIC}: {best_score:.6f} (±{best_std:.6f})")
print(f"Середня кількість ітерацій до зупинки: {best_iters:.1f}")
print("=" * 100)

# ==============================================================================
# ЗБЕРЕЖЕННЯ НАЙКРАЩИХ ПАРАМЕТРИ У ФАЙЛ
# ==============================================================================
output_json_path = os.path.join(parent_dir, "best_abc_params.json")

saved_data = {
    "optimization_metric": OPTIMIZATION_METRIC,
    "optimal_parameters": current_best_params,
    "performance_metrics": {
        f"mean_{OPTIMIZATION_METRIC}": best_score,
        f"std_{OPTIMIZATION_METRIC}": best_std,
        "mean_iterations": best_iters
    },
    "evaluation_seeds": SEEDS
}

with open(output_json_path, "w", encoding="utf-8") as f:
    json.dump(saved_data, f, indent=4, ensure_ascii=False)

print(f"Найкращі параметри та метрики успішно збережено у файл: {output_json_path}")

# ==============================================================================
# ПОБУДОВА ГРАФІКІВ ДЛЯ ЗВІТУ (ЗБІЖНІСТЬ НАЙКРАЩОЇ КОНФІГУРАЦІЇ)
# ==============================================================================
print("\nБудуємо графік збіжності для фінальних оптимальних параметрів...")
best_seed = SEEDS[0]
abc_final = ArtificialBeeColony(func=func, seed=best_seed, **current_best_params)

iterations = []
l2_history = []
f_history = []

for it, foods, gbest_pos, gbest_val in abc_final.run_generator():
    iterations.append(it)
    l2_history.append(float(np.linalg.norm(gbest_pos - exact_x)))
    f_history.append(max(gbest_val, 1e-16))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

ax1.plot(iterations, l2_history, color="indigo", linewidth=2.2, label="Best-so-far L2")
ax1.set_title(f"Збіжність L2 (seed={best_seed}, ітерацій: {iterations[-1]})")
ax1.set_xlabel("Номер ітерації")
ax1.set_ylabel("Евклідова відстань L2 до x*")
ax1.grid(True, linestyle="--", alpha=0.6)
ax1.legend()

ax2.plot(iterations, f_history, color="darkcyan", linewidth=2.2, label="f(x) value")
ax2.set_yscale("log")
ax2.set_title("Динаміка цільової функції f(x)")
ax2.set_xlabel("Номер ітерації")
ax2.set_ylabel("f(x) [log scale]")
ax2.grid(True, which="both", linestyle="--", alpha=0.6)
ax2.legend()

plt.suptitle(
    f"Дослідження ABC (Метрика: {OPTIMIZATION_METRIC.upper()}) | pop={current_best_params['pop_size']}, limit={current_best_params['limit']}, "
    f"mut={current_best_params['mutation_rate']}, stag_lim={current_best_params['stagnation_limit']}",
    fontsize=10,
    fontweight="bold"
)
plt.tight_layout()
output_filename = f"{OPTIMIZATION_METRIC}_research_2_1_5_convergence.png"
plt.savefig(os.path.join(parent_dir, output_filename), dpi=300)
print(f"Графік дослідження успішно збережено у файл: {output_filename}")
plt.show()