import sys
import os

# Автоматичне додавання кореня 'code' до шляхів імпорту, якщо запускається напряму
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.append(parent_dir)

import numpy as np

# Імпортуємо параметри за замовчуванням (як фольбек)
from Bee.bee_constants import (
    POP_SIZE, 
    MAX_ITER, 
    LIMIT, 
    STOPPING_CRITERION,
    STAGNATION_LIMIT,
    TOLERANCE
)


class ModifiedArtificialBeeColony:
    """
    Модифікований клас-оптимізатор алгоритму штучної колонії бджіл (ABC)
    з винесеною функцією оновлення позиції за формулою з тяжінням до global best.
    """
    def __init__(
        self,
        func,
        pop_size: int = POP_SIZE,
        max_iter: int = MAX_ITER,
        limit: int = LIMIT,
        mutation_rate: float = 0.5,
        c_pull: float = 0.2,  # Коефіцієнт "підтягування" до global best (типово 0.1-0.5)[cite: 8]
        stopping_criterion: str = STOPPING_CRITERION,
        stagnation_limit: int = STAGNATION_LIMIT,
        tolerance: float = TOLERANCE,
        seed: int | None = None
    ):
        self.func = func
        self.pop_size = pop_size // 2  # Кількість робочих = спостерігачів = pop_size / 2
        self.max_iter = max_iter
        self.limit = limit
        self.dim = func.dim
        self.lb, self.ub = func.bounds
        self.mutation_rate = mutation_rate
        self.c_pull = c_pull
        self.seed = seed
        
        # Налаштування критерію зупинки
        self.stopping_criterion = stopping_criterion
        self.stagnation_limit = stagnation_limit
        self.tolerance = tolerance

        self.rng = np.random.default_rng(self.seed)

    def _initialize(self):
        """Ініціалізація популяції джерел їжі в межах [lb, ub]."""
        foods = self.rng.uniform(self.lb, self.ub, (self.pop_size, self.dim))
        fitness = np.zeros(self.pop_size)
        costs = np.zeros(self.pop_size)

        for i in range(self.pop_size):
            costs[i] = self.func(foods[i])
            fitness[i] = self._calculate_fitness(costs[i])

        trial = np.zeros(self.pop_size, dtype=int)
        
        best_idx = np.argmin(costs)
        best_pos = np.copy(foods[best_idx])
        best_cost = costs[best_idx]

        return foods, costs, fitness, trial, best_pos, best_cost

    def _calculate_fitness(self, cost: float) -> float:
        """Перетворення значення цільової функції у пристосованість (fitness)."""
        if cost >= 0:
            return 1.0 / (1.0 + cost)
        else:
            return 1.0 + abs(cost)

    def _calculate_new_position(self, foods: np.ndarray, i: int, k: int, gbest_pos: np.ndarray) -> np.ndarray:
        """
        Окрема функція оновлення позиції (швидкості/зміщення) за модифікованою формулою:
        v_ij = x_ij + phi_ij * (x_ij - x_kj) - c * r_ij * (x_ij - g_j)[cite: 8]
        """
        new_food = np.copy(foods[i])
        modified = False

        for j in range(self.dim):
            if self.rng.random() < self.mutation_rate:
                phi = self.rng.uniform(-1, 1)
                r_ij = self.rng.random()
                
                # Застосування модифікованої формули з тяжінням до глобального лідера gbest_pos[cite: 8]
                new_food[j] = (
                    foods[i, j] 
                    + phi * (foods[i, j] - foods[k, j]) 
                    - self.c_pull * r_ij * (foods[i, j] - gbest_pos[j])
                )
                modified = True

        # Якщо жодна координата не зазнала мутації за ймовірністю, змінюємо принаймні одну випадкову
        if not modified:
            j_rand = self.rng.integers(0, self.dim)
            phi = self.rng.uniform(-1, 1)
            r_ij = self.rng.random()
            
            new_food[j_rand] = (
                foods[i, j_rand] 
                + phi * (foods[i, j_rand] - foods[k, j_rand]) 
                - self.c_pull * r_ij * (foods[i, j_rand] - gbest_pos[j_rand])
            )

        return np.clip(new_food, self.lb, self.ub)

    def _generate_neighbor(self, foods: np.ndarray, i: int, gbest_pos: np.ndarray):
        """Вибирає випадкового партнера k та викликає функцію розрахунку нової позиції."""
        k = i
        while k == i:
            k = self.rng.integers(0, self.pop_size)

        return self._calculate_new_position(foods, i, k, gbest_pos)

    def optimize(self):
        """
        Запускає повний цикл оптимізації та повертає фінальний результат із виводом у консоль.
        """
        foods, costs, fitness, trial, best_pos, best_cost = self._initialize()
        stagnation_counter = 0

        print(f"[Mod-ABC] Початок оптимізації | Макс. ітерацій: {self.max_iter} | c_pull: {self.c_pull}", flush=True)

        for it in range(1, self.max_iter + 1):
            
            # Фаза 1: Робочі бджоли
            for i in range(self.pop_size):
                new_food = self._generate_neighbor(foods, i, best_pos)
                new_cost = self.func(new_food)
                new_fitness = self._calculate_fitness(new_cost)

                if new_fitness > fitness[i]:
                    foods[i] = new_food
                    costs[i] = new_cost
                    fitness[i] = new_fitness
                    trial[i] = 0
                else:
                    trial[i] += 1

            # Фаза 2: Бджоли-спостерігачі
            total_fitness = np.sum(fitness)
            probabilities = fitness / total_fitness if total_fitness > 0 else np.ones(self.pop_size) / self.pop_size

            i = 0
            t = 0
            while t < self.pop_size:
                if self.rng.random() < probabilities[i]:
                    t += 1
                    new_food = self._generate_neighbor(foods, i, best_pos)
                    new_cost = self.func(new_food)
                    new_fitness = self._calculate_fitness(new_cost)

                    if new_fitness > fitness[i]:
                        foods[i] = new_food
                        costs[i] = new_cost
                        fitness[i] = new_fitness
                        trial[i] = 0
                    else:
                        trial[i] += 1

                i = (i + 1) % self.pop_size

            # Фаза 3: Бджоли-розвідниці
            max_trial_idx = np.argmax(trial)
            if trial[max_trial_idx] > self.limit:
                foods[max_trial_idx] = self.rng.uniform(self.lb, self.ub, self.dim)
                costs[max_trial_idx] = self.func(foods[max_trial_idx])
                fitness[max_trial_idx] = self._calculate_fitness(costs[max_trial_idx])
                trial[max_trial_idx] = 0

            # Оновлення глобального рекорду
            prev_best_cost = best_cost
            current_best_idx = np.argmin(costs)
            if costs[current_best_idx] < best_cost:
                best_cost = costs[current_best_idx]
                best_pos = np.copy(foods[current_best_idx])

            # Перевірка умов зупинки за застоєм
            if self.stopping_criterion == "stagnation":
                improvement = abs(prev_best_cost - best_cost)
                if improvement < self.tolerance:
                    stagnation_counter += 1
                else:
                    stagnation_counter = 0

                if stagnation_counter >= self.stagnation_limit:
                    print(f"\n[Mod-ABC] Зупинка за критерієм ЗАСТІЙ (Stagnation) на ітерації {it}:")
                    print(f"          Значення не покращувалося протягом {self.stagnation_limit} ітерацій.")
                    break

        print(f"[Mod-ABC] Оптимізацію завершено за {it} ітерацій. Фінальне f(x) = {best_cost:.6f}\n")
        return best_pos, best_cost, it

    def run_generator(self):
        """Генератор кроків (для анімацій та покрокового виводу)."""
        foods, costs, fitness, trial, best_pos, best_cost = self._initialize()
        yield 0, np.copy(foods), np.copy(best_pos), best_cost

        stagnation_counter = 0
        for it in range(1, self.max_iter + 1):
            for i in range(self.pop_size):
                new_food = self._generate_neighbor(foods, i, best_pos)
                new_cost = self.func(new_food)
                new_fitness = self._calculate_fitness(new_cost)
                if new_fitness > fitness[i]:
                    foods[i], costs[i], fitness[i], trial[i] = new_food, new_cost, new_fitness, 0
                else:
                    trial[i] += 1

            total_fitness = np.sum(fitness)
            probabilities = fitness / total_fitness if total_fitness > 0 else np.ones(self.pop_size) / self.pop_size
            i, t = 0, 0
            while t < self.pop_size:
                if self.rng.random() < probabilities[i]:
                    t += 1
                    new_food = self._generate_neighbor(foods, i, best_pos)
                    new_cost = self.func(new_food)
                    new_fitness = self._calculate_fitness(new_cost)
                    if new_fitness > fitness[i]:
                        foods[i], costs[i], fitness[i], trial[i] = new_food, new_cost, new_fitness, 0
                    else:
                        trial[i] += 1
                i = (i + 1) % self.pop_size

            max_trial_idx = np.argmax(trial)
            if trial[max_trial_idx] > self.limit:
                foods[max_trial_idx] = self.rng.uniform(self.lb, self.ub, self.dim)
                costs[max_trial_idx] = self.func(foods[max_trial_idx])
                fitness[max_trial_idx] = self._calculate_fitness(costs[max_trial_idx])
                trial[max_trial_idx] = 0

            prev_best_cost = best_cost
            current_best_idx = np.argmin(costs)
            if costs[current_best_idx] < best_cost:
                best_cost = costs[current_best_idx]
                best_pos = np.copy(foods[current_best_idx])

            yield it, np.copy(foods), np.copy(best_pos), best_cost

            if self.stopping_criterion == "stagnation":
                if abs(prev_best_cost - best_cost) < self.tolerance:
                    stagnation_counter += 1
                else:
                    stagnation_counter = 0
                if stagnation_counter >= self.stagnation_limit:
                    break