"""
Байесовская ошибка: простой и сложный датасеты.
Самодостаточный скрипт / одна ячейка ноутбука.
"""
import time
import math
import warnings
from typing import Callable, Dict, List, Tuple

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import ncx2, qmc
from scipy.integrate import dblquad, simpson
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier

warnings.filterwarnings("ignore")
SHOW_PLOTS = True          # поставьте False для запуска без графиков
RS = 42


# ----------------------------------------------------------------------
# Быстрые векторизованные PDF (изотропные гауссианы, d = 2)
# ----------------------------------------------------------------------
def gauss2(x, y, mx, my, var):
    return np.exp(-((x - mx) ** 2 + (y - my) ** 2) / (2 * var)) / (2 * np.pi * var)


# ----------------------------------------------------------------------
# ПРОСТОЙ ДАТАСЕТ
# ----------------------------------------------------------------------
MU1, S1 = 3.0, 1.5 ** 2          # класс 0: N(0, I); класс 1: N((3,3), 2.25 I)


def simple_integrand(x, y):
    p0 = gauss2(x, y, 0.0, 0.0, 1.0)
    p1 = gauss2(x, y, MU1, MU1, S1)
    return np.minimum(0.5 * p0, 0.5 * p1)


def simple_exact() -> float:
    """Точное значение через нецентральное хи-квадрат (граница — окружность)."""
    mu1 = np.array([MU1, MU1])
    s = S1
    c = -mu1 / (s - 1)
    R2 = c @ c + (mu1 @ mu1 + 2 * s * np.log(s)) / (s - 1)
    nc0 = c @ c
    nc1 = (mu1 - c) @ (mu1 - c) / s
    return float(0.5 * ncx2.sf(R2, 2, nc0) + 0.5 * ncx2.cdf(R2 / s, 2, nc1))


# ----------------------------------------------------------------------
# Методы интегрирования на квадрате [a, b]^2 для произвольного f(x, y)
# ----------------------------------------------------------------------
def int_rectangles(f, a, b, n):
    x = np.linspace(a, b, n)
    xx, yy = np.meshgrid(x, x)
    return float(f(xx, yy).sum() * (x[1] - x[0]) ** 2), n * n


def int_trapezoid(f, a, b, n):
    x = np.linspace(a, b, n)
    xx, yy = np.meshgrid(x, x)
    z = f(xx, yy)
    return float(np.trapezoid(np.trapezoid(z, x, axis=1), x, axis=0)), n * n


def int_simpson(f, a, b, n):
    if n % 2 == 0:
        n += 1
    x = np.linspace(a, b, n)
    xx, yy = np.meshgrid(x, x)
    z = f(xx, yy)
    return float(simpson(simpson(z, x=x, axis=1), x=x, axis=0)), n * n


def gauss_nodes_custom(n: int) -> Tuple[np.ndarray, np.ndarray]:
    """Аналитические узлы/веса Гаусса-Лежандра для n = 2..5."""
    if n == 2:
        return np.array([-1, 1]) / np.sqrt(3), np.array([1.0, 1.0])
    if n == 3:
        r = np.sqrt(3 / 5)
        return np.array([-r, 0, r]), np.array([5, 8, 5]) / 9
    if n == 4:
        k = np.sqrt(6 / 5)
        p = np.sqrt((3 - 2 * k) / 7)
        q = np.sqrt((3 + 2 * k) / 7)
        s30 = np.sqrt(30)
        return (np.array([-q, -p, p, q]),
                np.array([(18 - s30) / 36, (18 + s30) / 36, (18 + s30) / 36, (18 - s30) / 36]))
    if n == 5:
        k = np.sqrt(10 / 7)
        p = np.sqrt(5 - 2 * k) / 3
        q = np.sqrt(5 + 2 * k) / 3
        s = np.sqrt(70)
        return (np.array([-q, -p, 0, p, q]),
                np.array([(322 - 13 * s) / 900, (322 + 13 * s) / 900, 128 / 225,
                          (322 + 13 * s) / 900, (322 - 13 * s) / 900]))
    return np.polynomial.legendre.leggauss(n)


def composite_gauss_nodes(a, b, m, n, custom=False):
    """Разбиваем [a, b] на m подотрезков и ставим Гаусс-n на каждый."""
    x, w = gauss_nodes_custom(n) if custom else np.polynomial.legendre.leggauss(n)
    edges = np.linspace(a, b, m + 1)
    h = np.diff(edges) / 2
    mid = (edges[:-1] + edges[1:]) / 2
    return (mid[:, None] + h[:, None] * x).ravel(), (h[:, None] * w).ravel()


def int_gauss(f, a, b, n, m=1, custom=False):
    nodes, weights = composite_gauss_nodes(a, b, m, n, custom)
    xx, yy = np.meshgrid(nodes, nodes)
    ww = np.outer(weights, weights)
    return float((f(xx, yy) * ww).sum()), nodes.size ** 2


def int_mc(f, a, b, n, seed=RS):
    rng = np.random.default_rng(seed)
    x, y = rng.uniform(a, b, n), rng.uniform(a, b, n)
    return float(f(x, y).mean() * (b - a) ** 2), n


def int_qmc(f, a, b, n, seed=RS):
    """Соболь со скрэмблированием; n округляется вверх до степени двойки."""
    m = int(np.ceil(np.log2(n)))
    pts = qmc.Sobol(d=2, scramble=True, seed=seed).random_base2(m)
    pts = qmc.scale(pts, [a, a], [b, b])
    return float(f(pts[:, 0], pts[:, 1]).mean() * (b - a) ** 2), 2 ** m


def int_dblquad(f, a, b):
    # скалярная версия на math.exp — на порядок быстрее scipy.multivariate_normal
    def g(y, x):  # dblquad вызывает func(y, x)
        p0 = math.exp(-(x * x + y * y) / 2) / (2 * math.pi)
        p1 = math.exp(-((x - MU1) ** 2 + (y - MU1) ** 2) / (2 * S1)) / (2 * math.pi * S1)
        return 0.5 * min(p0, p1)
    val, _ = dblquad(g, a, b, lambda x: a, lambda x: b, epsabs=1e-10, epsrel=1e-10)
    return float(val), -1


def compare_simple_methods():
    a, b = -8.0, 12.0
    f = simple_integrand
    exact = simple_exact()
    print("=" * 96)
    print(f"ПРОСТОЙ ДАТАСЕТ: точное значение (ncx2) = {exact:.10f}")
    print("=" * 96)
    print(f"{'Метод':<34}|{'Оценка':>14} |{'|ошибка|':>11} |{'вызовов f':>11} |{'время, c':>9}")
    print("-" * 96)

    tests: List[Tuple[str, Callable[[], Tuple[float, int]]]] = [
        ("rectangles (n=1000)", lambda: int_rectangles(f, a, b, 1000)),
        ("trapezoid (n=1000)", lambda: int_trapezoid(f, a, b, 1000)),
        ("simpson (n=1001)", lambda: int_simpson(f, a, b, 1001)),
    ]
    for n in (2, 3, 5, 10, 20, 50):
        tests.append((f"gauss-{n}, 1 панель (scipy)", lambda n=n: int_gauss(f, a, b, n)))
    for n in (2, 3, 4, 5):
        tests.append((f"gauss-{n}, 1 панель (custom)", lambda n=n: int_gauss(f, a, b, n, custom=True)))
    for n, m in ((2, 200), (3, 100), (5, 50), (5, 100)):
        tests.append((f"COMPOSITE gauss-{n} x {m} панелей", lambda n=n, m=m: int_gauss(f, a, b, n, m)))
    tests.append(("Monte Carlo (n=1e6)", lambda: int_mc(f, a, b, 1_000_000)))
    tests.append(("Quasi-MC Sobol (n=2^20)", lambda: int_qmc(f, a, b, 2 ** 20)))
    tests.append(("dblquad (adaptive)", lambda: int_dblquad(f, a, b)))

    for label, run in tests:
        t0 = time.time()
        val, ne = run()
        dt = time.time() - t0
        print(f"{label:<34}|{val:>14.8f} |{abs(val - exact):>11.2e} |{ne:>11} |{dt:>9.3f}")

    # QMC: несколько независимых скрэмблирований
    vals = [int_qmc(f, a, b, 2 ** 18, seed=s)[0] for s in range(10)]
    print(f"\nQMC, 10 скрэмблирований по 2^18: {np.mean(vals):.8f} ± {np.std(vals, ddof=1):.2e}")

    # Проверка custom vs scipy
    print("\nПроверка custom vs scipy (одна панель, [-8, 12]):")
    for n in (2, 3, 4, 5):
        v1, _ = int_gauss(f, a, b, n)
        v2, _ = int_gauss(f, a, b, n, custom=True)
        print(f"  {'OK ' if abs(v1 - v2) < 1e-12 else 'ERR'} gauss-{n}: diff = {abs(v1 - v2):.2e}")
    return exact


def convergence_plot(exact):
    a, b = -8.0, 12.0
    f = simple_integrand
    curves: Dict[str, List[Tuple[int, float]]] = {k: [] for k in
        ["rectangles", "trapezoid", "simpson", "composite gauss-5", "Monte Carlo", "Quasi-MC"]}
    for n in (51, 101, 201, 401, 801, 1601):
        for name, fn in (("rectangles", int_rectangles), ("trapezoid", int_trapezoid), ("simpson", int_simpson)):
            v, ne = fn(f, a, b, n)
            curves[name].append((ne, abs(v - exact)))
    for m in (5, 10, 20, 40, 80, 160):
        v, ne = int_gauss(f, a, b, 5, m)
        curves["composite gauss-5"].append((ne, abs(v - exact)))
    for n in (2 ** 12, 2 ** 14, 2 ** 16, 2 ** 18, 2 ** 20):
        v, ne = int_mc(f, a, b, n)
        curves["Monte Carlo"].append((ne, abs(v - exact)))
        v, ne = int_qmc(f, a, b, n)
        curves["Quasi-MC"].append((ne, abs(v - exact)))
    fig, ax = plt.subplots(figsize=(9, 6))
    for name, pts in curves.items():
        ne, er = zip(*pts)
        ax.loglog(ne, np.maximum(er, 1e-17), "o-", label=name)
    ax.set_xlabel("число вызовов f")
    ax.set_ylabel("|ошибка| относительно ncx2-эталона")
    ax.set_title("Сходимость методов (простой датасет)")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    if SHOW_PLOTS:
        plt.show()
    else:
        fig.savefig("convergence.png", dpi=120)
    plt.close(fig)


# ----------------------------------------------------------------------
# СЛОЖНЫЙ ДАТАСЕТ
# ----------------------------------------------------------------------
# компоненты: (вес внутри класса, центр x, центр y, дисперсия)
C0 = [(0.4, -2.0, -2.0, 1.0), (0.4, 2.0, 2.0, 1.0), (0.2, 0.0, 0.0, 25.0)]
C1 = [(0.4, -2.0, 2.0, 1.0), (0.4, 2.0, -2.0, 1.0), (0.2, 0.0, 0.0, 25.0)]


def mix_pdf(x, y, comps):
    return sum(w * gauss2(x, y, mx, my, v) for w, mx, my, v in comps)


def complex_integrand(x, y):
    return np.minimum(0.5 * mix_pdf(x, y, C0), 0.5 * mix_pdf(x, y, C1))


def sample_complex(n, rng):
    """Сэмплирование из истинной смеси (классы равновероятны)."""
    y = rng.integers(0, 2, n)
    comp = rng.choice(3, size=n, p=[0.4, 0.4, 0.2])
    c0 = np.array([[-2, -2], [2, 2], [0, 0]], float)
    c1 = np.array([[-2, 2], [2, -2], [0, 0]], float)
    sig = np.array([1.0, 1.0, 5.0])
    mu = np.where(y[:, None] == 0, c0[comp], c1[comp])
    X = mu + sig[comp, None] * rng.standard_normal((n, 2))
    return X, y


def bayes_error_complex_all():
    print("\n" + "=" * 96)
    print("СЛОЖНЫЙ ДАТАСЕТ")
    print("=" * 96)

    # 1) Детерминированное интегрирование: составной Гаусс на широкой области
    print("\n1) Составной Гаусс-4 (тензорный), сходимость по области и числу панелей:")
    ref = None
    for L, m in ((10, 100), (20, 200), (30, 300), (40, 400), (40, 800)):
        t0 = time.time()
        v, ne = int_gauss(complex_integrand, -L, L, 4, m)
        print(f"   область [-{L},{L}]^2, панелей {m:>3}: {v:.8f}  ({ne} вызовов, {time.time()-t0:.2f} c)")
        ref = v
    print(f"   -> опорное значение (последняя строка): {ref:.6f}")

    # 2) Старый подход: QMC на [-10, 10]^2
    v_old, _ = int_qmc(complex_integrand, -10, 10, 2 ** 20)
    v_wide, _ = int_qmc(complex_integrand, -40, 40, 2 ** 22)
    print(f"\n2) QMC на [-10,10]^2 (усечённая область): {v_old:.6f}")
    print(f"   QMC на [-40,40]^2 (2^22 точек):         {v_wide:.6f}")

    # 3) MC по E_x[min(eta, 1-eta)] — без усечения
    rng = np.random.default_rng(0)
    n = 2_000_000
    X, _ = sample_complex(n, rng)
    p0, p1 = mix_pdf(X[:, 0], X[:, 1], C0), mix_pdf(X[:, 0], X[:, 1], C1)
    eta = p1 / (p0 + p1)
    e = np.minimum(eta, 1 - eta)
    se = e.std(ddof=1) / np.sqrt(n)
    print(f"\n3) MC E[min(eta,1-eta)], n=2e6: {e.mean():.6f} ± {1.96*se:.6f} (95% ДИ)")

    # 4) Эмпирика: байесовский классификатор по истинным PDF на тестовой выборке
    n_test = 500_000
    Xt, yt = sample_complex(n_test, np.random.default_rng(1))
    q0, q1 = mix_pdf(Xt[:, 0], Xt[:, 1], C0), mix_pdf(Xt[:, 0], Xt[:, 1], C1)
    err_bayes_clf = float(np.mean((q1 > q0).astype(int) != yt))
    se_b = math.sqrt(err_bayes_clf * (1 - err_bayes_clf) / n_test)
    print(f"4) Байесовский классификатор на 5e5 тестовых точках: {err_bayes_clf:.6f} ± {1.96*se_b:.6f}")

    # 5) Модели: RF (верхняя оценка), RF с регуляризацией, 1-NN (нижняя оценка Cover-Hart)
    Xtr, ytr = sample_complex(100_000, np.random.default_rng(2))
    Xte, yte = sample_complex(50_000, np.random.default_rng(3))
    print("\n5) Обучаемые модели (100k train / 50k test) — верхние оценки, нижняя из 1-NN:")
    for name, rf in (
        ("RF, листья=1 (как в работе)", RandomForestClassifier(300, random_state=RS, n_jobs=-1)),
        ("RF, min_samples_leaf=50", RandomForestClassifier(300, min_samples_leaf=50, random_state=RS, n_jobs=-1)),
        ("RF, min_samples_leaf=200", RandomForestClassifier(300, min_samples_leaf=200, random_state=RS, n_jobs=-1)),
    ):
        rf.fit(Xtr, ytr)
        er = float(np.mean(rf.predict(Xte) != yte))
        print(f"   {name:<30}: {er:.4f} ± {1.96*math.sqrt(er*(1-er)/len(yte)):.4f}")
    k = int(np.sqrt(len(Xtr)))
    knn = KNeighborsClassifier(k, n_jobs=-1).fit(Xtr, ytr)
    er_k = float(np.mean(knn.predict(Xte) != yte))
    print(f"   kNN, k=sqrt(n)={k:<14}: {er_k:.4f}")
    e1 = float(np.mean(KNeighborsClassifier(1, n_jobs=-1).fit(Xtr, ytr).predict(Xte) != yte))
    lower = (1 - math.sqrt(max(0.0, 1 - 2 * e1))) / 2
    print(f"   1-NN ошибка = {e1:.4f}  =>  P* >= {lower:.4f} (Cover-Hart),  P* <= {e1:.4f}")
    return ref


if __name__ == "__main__":
    exact = compare_simple_methods()
    convergence_plot(exact)
    bayes_error_complex_all()