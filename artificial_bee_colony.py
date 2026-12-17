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


class ArtificialBeeColony:
    """
    Клас-оптимізатор алгоритму штучної колонії бджіл (ABC).
    Може використовуватися повторно для будь-якої цільової функції.
    """
    def __init__(
        self,
        func,
        pop_size: int = POP_SIZE,
        max_iter: int = MAX_ITER,
        limit: int = LIMIT,
        mutation_rate: float = 0.5,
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

    def _generate_neighbor(self, foods, i):
        """Генерує нове джерело їжі з урахуванням mutation_rate."""
        new_food = np.copy(foods[i])
        
        k = i
        while k == i:
            k = self.rng.integers(0, self.pop_size)

        modified = False
        for j in range(self.dim):
            if self.rng.random() < self.mutation_rate:
                phi = self.rng.uniform(-1, 1)
                new_food[j] = foods[i, j] + phi * (foods[i, j] - foods[k, j])
                modified = True

        if not modified:
            j_rand = self.rng.integers(0, self.dim)
            phi = self.rng.uniform(-1, 1)
            new_food[j_rand] = foods[i, j_rand] + phi * (foods[i, j_rand] - foods[k, j_rand])

        return np.clip(new_food, self.lb, self.ub)

    def optimize(self):
        """
        Запускає повний цикл оптимізації та повертає фінальний результат із виводом у консоль.
        """
        foods, costs, fitness, trial, best_pos, best_cost = self._initialize()
        stagnation_counter = 0

        print(f"[ABC] Початок оптимізації | Макс. ітерацій: {self.max_iter} | Режим зупинки: {self.stopping_criterion}", flush=True)

        for it in range(1, self.max_iter + 1):
            
            # Фаза 1: Робочі бджоли
            for i in range(self.pop_size):
                new_food = self._generate_neighbor(foods, i)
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
                    new_food = self._generate_neighbor(foods, i)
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
                # Виводимо повідомлення, коли спрацьовує розвідник
                # print(f"[ABC] Ітерація {it}: Бджола-розвідниця оновила вичерпане джерело #{max_trial_idx}")
                foods[max_trial_idx] = self.rng.uniform(self.lb, self.ub, self.dim)
                costs[max_trial_idx] = self.func(foods[max_trial_idx])
                fitness[max_trial_idx] = self._calculate_fitness(costs[max_trial_idx])
                trial[max_trial_idx] = 0

            # Оновлення глобального рекорду
            current_best_idx = np.argmin(costs)
            prev_best_cost = best_cost
            
            if costs[current_best_idx] < best_cost:
                best_cost = costs[current_best_idx]
                best_pos = np.copy(foods[current_best_idx])

            # Вивід прогресу кожні 10 ітерацій
            # if it % 10 == 0 or it == 1:
            #     print(f"[ABC] Ітерація {it:3d} | Поточний мінімум f(x) = {best_cost:.6f}")

            # Перевірка умов зупинки за застоєм
            if self.stopping_criterion == "stagnation":
                improvement = abs(prev_best_cost - best_cost)
                if improvement < self.tolerance:
                    stagnation_counter += 1
                else:
                    stagnation_counter = 0

                if stagnation_counter >= self.stagnation_limit:
                    print(f"\n[ABC] Зупинка за критерієм ЗАСТІЙ (Stagnation) на ітерації {it}:")
                    print(f"       Значення не покращувалося протягом {self.stagnation_limit} ітерацій.")
                    break

        print(f"[ABC] Оптимізацію завершено за {it} ітерацій. Фінальне f(x) = {best_cost:.6f}\n")
        return best_pos, best_cost, it

    def run_generator(self):
        """Генератор кроків (для анімацій та покрокового виводу)."""
        foods, costs, fitness, trial, best_pos, best_cost = self._initialize()
        yield 0, np.copy(foods), np.copy(best_pos), best_cost

        stagnation_counter = 0
        for it in range(1, self.max_iter + 1):
            for i in range(self.pop_size):
                new_food = self._generate_neighbor(foods, i)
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
                    new_food = self._generate_neighbor(foods, i)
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

            current_best_idx = np.argmin(costs)
            prev_best_cost = best_cost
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