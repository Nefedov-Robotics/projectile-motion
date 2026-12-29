"""Проверки модели. Запуск из папки работы командой python -m unittest -v."""

import unittest
from io import StringIO
from main import load_model

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

from charts import analytic_plot
from flight import (G, read_data, fit_models, coefficient_a, coefficient_b, scales,
                    metrics, solve_motion, sample, check_vacuum)


def dimensional_solution(v0, angle, a, b):
    """Независимый расчёт в метрах и секундах методом RK45."""
    alpha = np.deg2rad(angle)

    def dynamics(t, state):
        x, y, vx, vy = state
        rate = G / v0 * (a + b * np.hypot(vx, vy) / v0)
        return [vx, vy, -rate * vx, -G - rate * vy]

    def highest(t, state):
        return state[3]

    def ground(t, state):
        return state[1]

    highest.direction = ground.direction = -1
    ground.terminal = True
    initial = [0, 0, v0 * np.cos(alpha), v0 * np.sin(alpha)]
    result = solve_ivp(dynamics, (0, 3 * initial[3] / G), initial,
                       rtol=1e-10, atol=1e-12, events=(highest, ground), method="RK45")
    if result.status != 1:
        raise RuntimeError("Не найдено пересечение с землёй")
    peak, end = (values[0] for values in result.y_events)
    rise, total = (times[0] for times in result.t_events)
    return np.array([end[0], peak[1], total, rise, np.hypot(end[2], end[3])])


class FlightTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.v0, cls.a, cls.b = load_model()

    def test_dataset_and_regression(self):
        # Простая искусственная выборка для проверки обеих зависимостей.
        csv = "velocity,a,b\n1,3,4\n2,5,7\n3,7,12\n4,9,19\n5,11,28\n"
        data = read_data(StringIO(csv))
        quartiles, fit_a, fit_b = fit_models(data)
        np.testing.assert_allclose(quartiles, [2, 3, 4])
        np.testing.assert_allclose(coefficient_a([3, 5], fit_a), [7, 11])
        np.testing.assert_allclose(coefficient_b([3, 5], fit_b), [12, 28])

    def test_reference_case(self):
        result = metrics(solve_motion(30, self.a, self.b), self.v0, 30)
        np.testing.assert_allclose(result, [1548.213726, 345.160134,
                                            16.670413, 7.300026, 79.233534], rtol=0, atol=1e-6)

    def test_custom_speed(self):
        speed, a, b = load_model(100)
        self.assertEqual(speed, 100)
        np.testing.assert_allclose([a,b], [0.40424975463,0.88408452926])
        with self.assertRaises(ValueError):
            load_model(500)

    def test_vacuum(self):
        for speed, angle in [(1, 10), (self.v0, 30), (100, 45), (300, 80)]:
            with self.subTest(speed=speed, angle=angle):
                sol = solve_motion(angle, 0, 0)
                self.assertLess(check_vacuum(sol, speed, angle), 1e-7)

    def test_dimensional_equations(self):
        calc = metrics(solve_motion(30, self.a, self.b), self.v0, 30)
        reference = dimensional_solution(self.v0, 30, self.a, self.b)
        np.testing.assert_allclose(calc, reference, rtol=0, atol=1e-6)

    def test_energy_and_events(self):
        sol = solve_motion(30, self.a, self.b)
        table = sample(sol, self.v0, 30)
        energy = (table.vx_m_s**2 + table.vy_m_s**2) / 2 + G * table.y_m
        self.assertTrue((np.diff(energy) <= 1e-8).all())
        self.assertGreater(table.y_m.iloc[1:-1].min(), 0)
        self.assertLess(table.vy_m_s.iloc[-1], 0)
        self.assertAlmostEqual(sol.y_events[0][0, 1], 0, places=10)
        self.assertAlmostEqual(sol.y_events[1][0, 3], 0, places=10)

    def test_sliders(self):
        fig = analytic_plot(100, 30, sliders=True)
        try:
            angle, speed = fig.controls
            self.assertEqual((angle.valmin, angle.valmax, speed.valmin, speed.valmax),
                             (10, 80, 1, 300))
            for alpha, v in [(80, 1), (10, 300), (45, 120)]:
                angle.set_val(alpha)
                speed.set_val(v)
                x, y = fig.axes[0].lines[0].get_data()
                L, H, _ = scales(v, alpha)
                np.testing.assert_allclose([x[-1], y.max(), y[-1]], [L, H, 0], atol=1e-8)
        finally:
            plt.close(fig)


if __name__ == "__main__":
    unittest.main()
