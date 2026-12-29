"""Сравнение двух моделей. Параметры запуска доступны через python main.py --help."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from charts import analytic_plot, trajectory_plot, velocity_plot, regression_plot
from flight import (check_vacuum, coefficient_a, coefficient_b, fit_models,
                    metrics, read_data, sample, solve_motion)

ROOT = Path(__file__).resolve().parent


def evaluate_model(speed, low, high, fit_a, fit_b):
    """Не допускаем экстраполяции за пределы выборки."""
    if not low <= speed <= high:
        raise ValueError(f"Скорость вне выборки. Допустимый интервал [{low:.8g}, {high:.8g}] м/с.")
    a = float(coefficient_a(speed, fit_a))
    b = float(coefficient_b(speed, fit_b))
    if not np.isfinite([a, b]).all() or min(a, b) < 0:
        raise ValueError("Регрессия не дала конечные неотрицательные коэффициенты.")
    return speed, a, b


def load_model(speed=None):
    """Загружает оценённые параметры без доступа к исходным строкам наблюдений."""
    params = json.loads((ROOT / "calibration.json").read_text(encoding="utf-8"))
    return evaluate_model(params["q3"] if speed is None else speed,
                          params["min_speed"], params["max_speed"],
                          SimpleNamespace(**params["a"]), SimpleNamespace(**params["b"]))


def save(fig, target):
    fig.savefig(target, dpi=160, facecolor="white")
    plt.close(fig)


def simulate(angle, v0, a, b, out):
    """Различается только модель сопротивления. Параметры броска одинаковы."""
    vacuum = solve_motion(angle, 0, 0)
    drag = solve_motion(angle, a, b)
    error = check_vacuum(vacuum, v0, angle)
    free, air = [sample(sol, v0, angle) for sol in (vacuum, drag)]
    result = pd.DataFrame({
        "Без сопротивления": list(metrics(vacuum, v0, angle)),
        "С сопротивлением": list(metrics(drag, v0, angle))
    }, index=["Дальность, м", "Высота, м", "Время полёта, с",
              "Время подъёма, с", "Скорость при падении, м/с"])
    result["Снижение, %"] = 100 * (1 - result.iloc[:, 1] / result.iloc[:, 0])
    out.mkdir(exist_ok=True, parents=True)
    save(trajectory_plot(free, air, v0, angle, False), out / "trajectory.png")
    save(trajectory_plot(free, air, v0, angle, True), out / "dimensionless.png")
    save(velocity_plot(free, air), out / "velocity.png")
    save(analytic_plot(v0, angle), out / "analytical.png")
    result.to_csv(out / "results.csv", index_label="Показатель")
    print(f"Угол {angle:g}°, скорость {v0:.6f} м/с, a = {a:.8f}, b = {b:.8f}")
    print(result.round(4).to_string())
    print(f"Максимальная ошибка высоты без сопротивления — {error:.3g} м.")


def main():
    parser = argparse.ArgumentParser(description="Сравнить траектории тела при броске под углом.")
    parser.add_argument("--angle", type=float, default=30, help="Угол от 10 до 80 градусов")
    parser.add_argument("--speed", type=float, help="Скорость в м/с. По умолчанию Q3 выборки")
    parser.add_argument("--csv", type=Path, help="Заново оценить регрессии по CSV с полями v, a, b")
    parser.add_argument("--out", type=Path, default=Path("output"), help="Каталог результатов")
    args = parser.parse_args()
    if not 10 <= args.angle <= 80:
        parser.error("Допустимы углы от 10 до 80 градусов.")
    try:
        if args.csv is None:
            v0, a, b = load_model(args.speed)
        else:
            data = read_data(args.csv)
            quartiles, fa, fb = fit_models(data)
            speed = quartiles.loc[0.75] if args.speed is None else args.speed
            v0, a, b = evaluate_model(speed, data.v.min(), data.v.max(), fa, fb)
            args.out.mkdir(exist_ok=True, parents=True)
            print("Квартили скорости в м/с", quartiles.to_list())
            for key, fit in (("a", fa), ("b", fb)):
                save(regression_plot(data, fit, key), args.out / f"regression_{key}.png")
        simulate(args.angle, v0, a, b, args.out)
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
