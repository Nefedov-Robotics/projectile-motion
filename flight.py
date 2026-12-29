"""Движение тела, брошенного под углом. Аналитическая и численная модели."""

from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.stats import linregress

G = 9.8  # м/с²


def height(x, v0, angle_deg):
    """Высота y в метрах на расстоянии x. Аргумент x может быть массивом."""
    if v0 <= 0 or not 0 < angle_deg < 90:
        raise ValueError("Требуется v0 > 0 и угол между 0 и 90 градусами")
    alpha = np.deg2rad(angle_deg)
    x = np.asarray(x, dtype=float)
    return x * np.tan(alpha) - G * x**2 / (2 * v0**2 * np.cos(alpha)**2)


def scales(v0, angle_deg):
    """Дальность L, высота H и время подъёма T в отсутствие сопротивления."""
    if v0 <= 0 or not 0 < angle_deg < 90:
        raise ValueError("Недопустимая скорость или угол")
    alpha = np.deg2rad(angle_deg)
    L = v0**2 * np.sin(2 * alpha) / G
    H = (v0 * np.sin(alpha))**2 / (2 * G)
    T = v0 * np.sin(alpha) / G
    return L, H, T


def read_data(source):
    """Читает CSV. Столбец velocity в исходном файле задаёт начальную скорость v."""
    data = pd.read_csv(source)
    if "v" not in data.columns:
        data = data.rename(columns={"velocity": "v"})
    data = data[["v", "a", "b"]].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(data.to_numpy()).all() or (data.v <= 0).any():
        raise ValueError("Нужны конечные значения и положительные скорости")
    if data.v.nunique() < 2:
        raise ValueError("Для регрессии нужны разные скорости")
    return data


def fit_models(data):
    """Вычисляет квартили и оценивает две прямые методом МНК."""
    quartiles = data.v.quantile([0.25, 0.50, 0.75], interpolation="linear")
    fit_a = linregress(data.v, data.a)
    fit_b = linregress(data.v**2, data.b)
    return quartiles, fit_a, fit_b


def coefficient_a(v, fit):
    """Линейная регрессия для a от скорости, м/с."""
    return fit.intercept + fit.slope * np.asarray(v)


def coefficient_b(v, fit):
    """Линейная регрессия для b от квадрата скорости. На входе сама скорость."""
    return fit.intercept + fit.slope * np.asarray(v)**2


def rhs(tau, state, angle_deg, a, b):
    """Производные по безразмерному времени tau, в порядке Vx, Vy, X, Y."""
    vx, vy, X, Y = state
    alpha = np.deg2rad(angle_deg)
    s, c = np.sin(alpha), np.cos(alpha)
    drag = s * (a + b * np.hypot(vx, vy))
    return [-drag * vx, -s - drag * vy, vx / (2 * c), 2 * vy / s]


def apex(tau, state):
    """В вершине вертикальная скорость меняет знак с плюса на минус."""
    return state[1]


def landing(tau, state):
    """Искомый ноль высоты соответствует нисходящей части траектории."""
    return state[3]


apex.direction = -1
landing.direction = -1
landing.terminal = True


def solve_motion(angle_deg, a, b):
    """Интегрирует до приземления. Сохраняет точные по допуску события."""
    if not (0 < angle_deg < 90 and a >= 0 and b >= 0):
        raise ValueError("Ожидаются угол от 0 до 90° без границ и a, b ≥ 0")
    alpha = np.deg2rad(angle_deg)
    initial = [np.cos(alpha), np.sin(alpha), 0.0, 0.0]

    def system(tau, state):
        return rhs(tau, state, angle_deg, a, b)

    # 4 — запас по времени. Вычисления прекращаются при пересечении Y = 0.
    solution = solve_ivp(system, (0.0, 4.0), initial, method="DOP853",
                         events=(apex, landing), dense_output=True,
                         rtol=1e-11, atol=1e-13, max_step=0.04)
    if solution.status != 1 or any(len(t) != 1 for t in solution.t_events):
        raise RuntimeError("Не удалось найти вершину и точку приземления")
    return solution


class Metrics(NamedTuple):
    distance: float
    max_height: float
    flight_time: float
    ascent_time: float
    impact_speed: float


def metrics(solution, v0, angle_deg):
    """Берёт экстремумы и времена из событий, без округления к шагу сетки."""
    L, H, T = scales(v0, angle_deg)
    top, end = (states[0] for states in solution.y_events)
    tau_up, tau_end = (times[0] for times in solution.t_events)
    return Metrics(L * end[2], H * top[3], T * tau_end, T * tau_up,
                   v0 * np.hypot(end[0], end[1]))


def sample(solution, v0, angle_deg, n=501):
    """Возвращает общую таблицу размерных и безразмерных величин."""
    L, H, T = scales(v0, angle_deg)
    tau = np.linspace(0, solution.t_events[1][0], n)
    tau = np.unique(np.append(tau, solution.t_events[0][0]))
    Vx, Vy, X, Y = solution.sol(tau)
    Y[-1] = 0.0  # Устраняем численный остаток в корне события.
    return pd.DataFrame({"tau": tau, "X": X, "Y": Y, "Vx": Vx, "Vy": Vy,
                         "t_s": tau * T, "x_m": X * L, "y_m": Y * H,
                         "vx_m_s": Vx * v0, "vy_m_s": Vy * v0})


def check_vacuum(solution, v0, angle_deg):
    """Проверяет все точки решения при a = b = 0 и пять итоговых величин."""
    table = sample(solution, v0, angle_deg)
    L, H, T = scales(v0, angle_deg)
    np.testing.assert_allclose(table.X, table.tau / 2, atol=1e-10, rtol=0)
    np.testing.assert_allclose(table.Y, 2 * table.tau - table.tau**2,
                               atol=1e-10, rtol=0)
    np.testing.assert_allclose(metrics(solution, v0, angle_deg),
                               [L, H, 2*T, T, v0], rtol=1e-9, atol=1e-10)
    return float(np.max(np.abs(table.y_m - height(table.x_m, v0, angle_deg))))
