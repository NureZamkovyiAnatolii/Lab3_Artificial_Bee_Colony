import sys
import os

# Додаємо корінь до шляхів імпорту
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.append(parent_dir)

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

from constants import DIM, BOUNDS
from DixonPriceFunction import DixonPriceFunction
from Bee.artificial_bee_colony import ArtificialBeeColony

from Bee.modified_artificial_bee_colony import ModifiedArtificialBeeColony
# 1. Ініціалізація функції та оптимізатора
dixonPriceFunction = DixonPriceFunction(dim=DIM, bounds=BOUNDS)
# Для анімації збільшимо макс. кількість ітерацій і візьмемо менший ліміт або стандартні налаштування
abc = ModifiedArtificialBeeColony(func = dixonPriceFunction)

# 2. Підготовка фігури для анімації (2 підграфі: 1) Проекція координат x1-x2, 2) Графік збіжності)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# Налаштування першого графіка (Простір пошуку x1 vs x2)
ax1.set_xlim(BOUNDS[0], BOUNDS[1])
ax1.set_ylim(BOUNDS[0], BOUNDS[1])
ax1.set_title("Позиції джерел їжі (Бджіл) у проєкції x1-x2")
ax1.set_xlabel("x1")
ax1.set_ylabel("x2")
ax1.grid(True, linestyle="--", alpha=0.6)

# Точки бджіл на графіку (scatter plot)
scat = ax1.scatter([], [], c='orange', edgecolor='black', s=60, label='Джерела їжі')
best_dot = ax1.scatter([], [], c='red', marker='*', s=150, label='Найкраща бджола (gbest)')
ax1.legend(loc='upper right')

# Налаштування другого графіка (Графік збіжності f(x) від ітерації)
ax2.set_xlim(0, abc.max_iter)
ax2.set_yscale('log')  # Логарифмічна шкала зручна для відображення наближення до нуля
ax2.set_title("Динаміка збіжності (Значення f(x))")
ax2.set_xlabel("Ітерація")
ax2.set_ylabel("f(x) [log scale]")
ax2.grid(True, linestyle="--", alpha=0.6)

line, = ax2.plot([], [], 'b-', lw=2, label='Найкраще f(x)')
ax2.legend(loc='upper right')

# Списки для збереження історії для побудови ліній
iterations_history = []
costs_history = []

generator = abc.run_generator()

def init():
    """Ініціалізація порожніх елементів анімації."""
    scat.set_offsets(np.empty((0, 2)))
    best_dot.set_offsets(np.empty((0, 2)))
    line.set_data([], [])
    return scat, best_dot, line

def update(frame):
    """Функція оновлення кадру анімації."""
    try:
        it, foods, gbest_pos, gbest_val = next(generator)
    except StopIteration:
        return scat, best_dot, line

    # Оновлюємо координати бджіл (беремо лише перші 2 координати для 2D-вильоту x1, x2)
    xy_coords = foods[:, :2]
    scat.set_offsets(xy_coords)

    # Оновлюємо позицію найкращого глобального рішення
    best_dot.set_offsets(np.array([[gbest_pos[0], gbest_pos[1]]]))

    # Оновлюємо дані для графіка збіжності
    iterations_history.append(it)
    # Захищаємось від нульових/від'ємних значень на логарифмічній шкалі
    costs_history.append(max(gbest_val, 1e-12))
    
    line.set_data(iterations_history, costs_history)
    
    # Динамічне масштабування осей графіка збіжності за потреби
    ax2.set_xlim(0, max(10, it + 5))
    if costs_history:
        ax2.set_ylim(min(costs_history) * 0.1, max(costs_history) * 10)

    ax1.set_title(f"ABC | Ітерація: {it} | Найкраще f(x): {gbest_val:.5f}")

    return scat, best_dot, line

# Створення анімації (interval — затримка між кадрами в мс)
ani = animation.FuncAnimation(
    fig, update, init_func=init, frames=abc.max_iter + 1, interval=100, blit=False, repeat=False
)

plt.tight_layout()
plt.show()