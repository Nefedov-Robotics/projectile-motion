"""Запуск интерактивной модели без сопротивления воздуха."""

import matplotlib.pyplot as plt
from charts import analytic_plot


def main():
    # Ползунки непрерывно меняют угол от 10 до 80° и скорость от 1 до 300 м/с.
    figure = analytic_plot(v0=100, angle_deg=30, sliders=True)
    figure.canvas.manager.set_window_title("Траектория полёта")
    plt.show()


if __name__ == "__main__":
    main()
