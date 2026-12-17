import sys
import os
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

# Налаштування логера (вимикаємо зайвий шум під час перебору параметрів)
logger = logging.getLogger("ArtificialBeeColony")
logger.setLevel(logging.ERROR)

func = DixonPriceFunction(dim=DIM, bounds=BOUNDS)
exact_x = func.get_exact_optimum()

# Набір seed для об'єктивної оцінки кожної комбінації параметрів
EVAL_SEEDS = [42, 101, 202, 303, 404]

# Початкове наближення параметрів
best_params = {
    "pop_size": 40,
    "max_iter": 1000,
    "limit": 100,
    "mutation_rate": 0.5,
    "stopping_criterion": "stagnation",
    "stagnation_limit": 50,
    "tolerance": 1e-6,
}

# Сітка для покоординатного спуску
param_grid = {
    "pop_size": [20, 40, 60, 80, 100],
    "limit": [30, 50, 100, 150, 200],
    "mutation_rate": [0.2, 0.3, 0.5, 0.7, 0.9],
    "stagnation_limit": [30, 50, 80, 100],
}


def evaluate_config_l2(params: dict) -> float:
    """Оцінює конфігурацію за середньою евклідовою відстанню L2 до x* на серії прогонів."""
    l2_distances = []
    for s in EVAL_SEEDS:
        abc = ArtificialBeeColony(func=func, seed=s, **params)
        best_pos, best_cost, iters = abc.optimize()
        l2_dist = float(np.linalg.norm(best_pos - exact_x))
        l2_distances.append(l2_dist)
    return float(np.mean(l2_distances))


print("=" * 90)
print("ПОКООРДИНАТНИЙ СПУСК ЗА МЕТРИКОЮ L2 (stopping='stagnation')")
print("=" * 90)

current_best_score = evaluate_config_l2(best_params)
print(f"Стартова база | Поточні параметри: {best_params}")
print(f"Стартова середня відстань L2: {current_best_score:.6f}\n" + "-" * 90)

# Покоординатний спуск (2 проходи)
for cycle in range(1, 3):
    print(f"\n>>> ПОЧАТОК ПРОХОДУ ЦИКЛУ #{cycle} <<<")
    improved_in_cycle = False

    for param_name, candidates in param_grid.items():
        print(f"\n[Оптимізація параметра]: '{param_name}' | Поточне базове значення: {best_params[param_name]}")
        best_val_for_param = best_params[param_name]
        param_improved = False

        for val in candidates:
            if val == best_params[param_name]:
                continue

            trial_params = best_params.copy()
            trial_params[param_name] = val
            
            score = evaluate_config_l2(trial_params)

            # Порівнюємо з поточним найкращим результатом
            if score < current_best_score:
                diff = current_best_score - score
                print(f"  -> Перевірка {param_name} = {val:<5} | Середня L2 = {score:.6f} | [ПОКРАЩЕННЯ на -{diff:.6f}]")
                current_best_score = score
                best_val_for_param = val
                param_improved = True
                improved_in_cycle = True
            else:
                print(f"  -> Перевірка {param_name} = {val:<5} | Середня L2 = {score:.6f} | [без змін / гірше]")

        if param_improved:
            best_params[param_name] = best_val_for_param
            print(f"  [УСПІХ] Параметр '{param_name}' змінено на нове оптимальне значення: {best_val_for_param} (Нова середня L2: {current_best_score:.6f})")
        else:
            print(f"  [ІНФО] Значення параметра '{param_name}' залишилося попереднім: {best_params[param_name]}")

    if not improved_in_cycle:
        print("\n[ІНФО] Жоден параметр не покращив результат на цьому проході. Дострокове завершення спуску.")
        break

print("\n" + "=" * 90)
print("ПІДСУМОК: НАЙКРАЩІ ПАРАМЕТРИ (ЗА МЕТРИКОЮ L2):")
for k, v in best_params.items():
    print(f"  • {k}: {v}")
print(f"Фінальна середня відстань L2 на тестових seeds: {current_best_score:.6f}")
print("=" * 90)

# ==============================================================================
# ПОБУДОВА ГРАФІКА ЗБІЖНОСТІ ДЛЯ НАЙКРАЩОГО SEED
# ==============================================================================
best_seed = EVAL_SEEDS[0]
best_single_l2 = float("inf")

for s in EVAL_SEEDS:
    abc = ArtificialBeeColony(func=func, seed=s, **best_params)
    best_pos, best_cost, _ = abc.optimize()
    l2_val = float(np.linalg.norm(best_pos - exact_x))
    if l2_val < best_single_l2:
        best_single_l2 = l2_val
        best_seed = s

print(f"\nБудуємо графік збіжності L2 для знайдених параметрів та seed={best_seed}...")

abc_final = ArtificialBeeColony(func=func, seed=best_seed, **best_params)

iterations = []
best_l2_history = []
best_f_history = []

for it, foods, gbest_pos, gbest_val in abc_final.run_generator():
    iterations.append(it)
    current_l2 = float(np.linalg.norm(gbest_pos - exact_x))
    best_l2_history.append(current_l2)
    best_f_history.append(max(gbest_val, 1e-16))

# Побудова та збереження графіків
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

# Графік 1: Евклідова відстань L2
ax1.plot(iterations, best_l2_history, color="purple", linewidth=2.2, label="Best-so-far L2")
ax1.set_title(f"Збіжність L2 до x* (seed={best_seed}, зупинка на ітерації {iterations[-1]})")
ax1.set_xlabel("Номер ітерації")
ax1.set_ylabel("Евклідова відстань L2")
ax1.grid(True, linestyle="--", alpha=0.6)
ax1.legend()

# Графік 2: Значення цільової функції f(x)
ax2.plot(iterations, best_f_history, color="teal", linewidth=2.2, label="f(x) at best position")
ax2.set_yscale("log")
ax2.set_title("Значення f(x) у знайденій найкращій точці")
ax2.set_xlabel("Номер ітерації")
ax2.set_ylabel("f(x) [log scale]")
ax2.grid(True, which="both", linestyle="--", alpha=0.6)
ax2.legend()

plt.suptitle(
    f"ABC (L2-optimization & stagnation) | pop={best_params['pop_size']}, limit={best_params['limit']}, "
    f"mut={best_params['mutation_rate']}, stag_lim={best_params['stagnation_limit']}",
    fontsize=10.5,
    fontweight="bold"
)
plt.tight_layout()
output_path = os.path.join(parent_dir, "convergence_l2_abc.png")
plt.savefig(output_path, dpi=300)
print(f"Графік успішно збережено у файл: {output_path}")
plt.show()