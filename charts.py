"""Графики аналитической модели, регрессий и численных траекторий."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, MaxNLocator
from matplotlib.widgets import Slider

from flight import G, coefficient_a, coefficient_b, height, scales

INK, MUTED, GRID = "#142F45", "#486178", "#DDE6EB"
TEAL, INDIGO, CORAL = "#00776E", "#4D57A4", "#BD471F"


def number(value, digits=2):
    """Число с десятичной запятой и пробелами между разрядами."""
    return f"{value:,.{digits}f}".replace(",", " ").replace(".", ",")


def frame(title, subtitle, panels=1, sliders=False):
    """Задаёт общий формат рисунка с отдельной областью для заголовка."""
    fig = plt.figure(figsize=(11, 6.4 if sliders else 5.9), facecolor="white")
    fig.text(0.08, 0.925, title, color=INK, fontsize=17, weight="bold")
    sub = fig.text(0.08, 0.865, subtitle, fontsize=11.5, color=MUTED)
    area = fig.add_gridspec(1, panels, left=0.092, right=0.965,
                            top=0.783, bottom=0.32 if sliders else 0.142,
                            wspace=0.245)
    axes = [fig.add_subplot(area[0, i]) for i in range(panels)]
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(color=GRID, linewidth=0.8)
        ax.spines["right"].set_visible(False)
        ax.spines["top"].set_visible(False)
        for side in ("bottom", "left"):
            ax.spines[side].set_color("#96ADBB")
        ax.tick_params(axis="both", length=0, pad=7, colors=MUTED)
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_formatter(FuncFormatter(lambda n, _: f"{n:.6g}".replace(".", ",")))
            axis.set_major_locator(MaxNLocator(nbins=6, min_n_ticks=4))
            axis.label.set_color(INK)
            axis.label.set_size(11)
            axis.labelpad = 9
    return fig, axes, sub


def legend(ax, loc="upper left"):
    ax.legend(loc=loc, framealpha=0.96, edgecolor="none", fontsize=10,
              labelcolor=INK, borderpad=0.65, handlelength=2.5)


def analytic_plot(v0, angle_deg, sliders=False):
    """Строит параболу. В интерактивном режиме меняет её по двум ползункам."""
    fig, (ax,), info = frame("Полёт без сопротивления воздуха", "", sliders=sliders)
    ax.set_xlabel("Горизонтальная координата x, м")
    ax.set_ylabel("Высота y, м")
    curve, = ax.plot([], [], color=TEAL, lw=2.9)
    vertical, = ax.plot([], [], color="#879DA8", lw=1.1, ls="--")
    peak, = ax.plot([], [], "o", color=CORAL, markersize=8, markeredgecolor="white")
    impact, = ax.plot([], [], "o", color=TEAL, markersize=7, clip_on=False)
    label = ax.annotate("", xy=(0, 0), xytext=(0, 11), textcoords="offset points",
                        ha="center", color=INK, fontsize=10.5, weight="bold")

    def redraw(speed, angle):
        L, H, T = scales(speed, angle)
        x = np.linspace(0, L, 401)
        curve.set_data(x, height(x, speed, angle))
        vertical.set_data([L/2, L/2], [0, H])
        peak.set_data([L/2], [H])
        impact.set_data([L], [0])
        label.xy = (L/2, H)
        label.set_text(f"H = {number(H, 3 if H < 1 else 2)} м")
        # Округление границ сохраняет видимый масштаб при движении ползунков.
        unit = 10.0**np.floor(np.log10(speed**2 / G)) / 4
        xmax = np.ceil((speed**2 / G) / unit) * unit
        ax.set_xlim(0, 1.035 * xmax)
        ax.set_ylim(0, 1.22 * max(H, 0.15 * xmax))
        info.set_text(f"Угол {number(angle, 1)}°     •     Скорость {number(speed, 1)} м/с"
                      f"     •     Дальность {number(L, 3 if L < 1 else 2)} м"
                      f"     •     Полёт {number(2*T, 3)} с")
        fig.canvas.draw_idle()

    redraw(v0, angle_deg)
    if sliders:
        angle_control = Slider(fig.add_axes([0.24, 0.128, 0.59, 0.045]), "Угол, °   ",
                               10, 80, valinit=angle_deg, valfmt="%.1f", color=TEAL)
        speed_control = Slider(fig.add_axes([0.24, 0.050, 0.59, 0.045]), "Скорость, м/с   ",
                               1, 300, valinit=v0, valfmt="%.2f", color=INDIGO)

        def update(_):
            redraw(speed_control.val, angle_control.val)

        angle_control.on_changed(update)
        speed_control.on_changed(update)
        # Храним ссылки до закрытия окна.
        fig.controls = (angle_control, speed_control)
    return fig


def regression_plot(data, fit, kind):
    """Сопоставляет измерения с прогнозом, для b также показывает ось v²."""
    if kind == "a":
        title = "Линейная зависимость a от скорости"
        formula = f"a = {number(fit.intercept, 6)} + {number(fit.slope, 8)} v"
    else:
        title = "Зависимость b от квадрата скорости"
        formula = f"b = {number(fit.intercept, 6)} + {number(fit.slope, 10)} v²"
    sub = f"{formula}       •       R² = {number(fit.rvalue**2, 4)}       •       Измерений — {len(data)}"
    fig, axes, _ = frame(title, sub, panels=1 if kind == "a" else 2)
    speed = np.linspace(data.v.min(), data.v.max(), 401)
    predict = coefficient_a if kind == "a" else coefficient_b
    for i, ax in enumerate(axes):
        squared = kind == "b" and i == 0
        x = data.v**2 if squared else data.v
        x_line = speed**2 if squared else speed
        ax.scatter(x, data[kind], s=29, color=TEAL, alpha=0.72, edgecolors="white",
                   linewidths=0.45, label="Измерения")
        ax.plot(x_line, predict(speed, fit), color=CORAL, lw=2.4, label="Регрессия")
        ax.set_xlim(0, float(x.max()) * 1.045)
        ax.margins(y=0.1)
        ax.set_xlabel("Квадрат скорости v², м²/с²" if squared else "Начальная скорость v, м/с")
        ax.set_ylabel("Коэффициент " + kind)
        if squared:
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda n, _: number(n, 0)))
        legend(ax)
    return fig


def trajectory_plot(free, air, v0, angle, dimensionless):
    """Обе модели используют одни и те же масштабы L и H."""
    if dimensionless:
        title = "Траектории в безразмерных координатах"
        x, y = "X", "Y"
        xlabel, ylabel = "Горизонтальная координата X = x / L", "Высота Y = y / H"
        unit, digits = "", 3
    else:
        title = "Траектории в метрах"
        x, y = "x_m", "y_m"
        xlabel, ylabel = "Горизонтальная координата x, м", "Высота y, м"
        unit, digits = " м", 2
    sub = f"Начальная скорость {number(v0, 3)} м/с     •     Угол {number(angle, 1)}°     •     g = 9,8 м/с²"
    fig, (ax,), _ = frame(title, sub)
    crowded = air[x].max() > 0.6 * free[x].max()
    for table, color, style, name in [
        (free, INDIGO, "--", "Без сопротивления"),
        (air, TEAL, "-", "С сопротивлением")
    ]:
        ax.plot(table[x], table[y], color=color, linestyle=style, lw=2.7, label=name)
        top = table.loc[table[y].idxmax()]
        end = table[x].iloc[-1]
        ax.scatter([top[x], end], [top[y], 0], s=58, color=color, edgecolors="white",
                   linewidths=1, clip_on=False, zorder=4)
        if crowded and table is air:
            continue
        ax.annotate(number(top[y], digits) + unit, (top[x], top[y]),
                    xytext=(12, 10) if table is air else (0, 11),
                    textcoords="offset points", ha="left" if table is air else "center",
                    color=color, weight="bold", fontsize=10.5)
        ax.annotate(number(end, digits) + unit, (end, 0),
                    xytext=(10, 10) if table is air else (-32, 9),
                    textcoords="offset points", ha="left" if table is air else "right",
                    color=color, weight="bold", fontsize=10.5,
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none", alpha=0.9))
    ax.set_xlim(0, 1.055 * free[x].max())
    ax.set_ylim(0, 1.16 * free[y].max())
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    legend(ax, "upper right")
    return fig


def velocity_plot(free, air):
    """Показывает изменение обеих компонент скорости вплоть до приземления."""
    fig, axes, _ = frame("Изменение скорости в полёте",
                         "В вершине вертикальная скорость равна нулю, а горизонтальная остаётся положительной.",
                         panels=2)
    for ax, column, label in zip(axes, ["vx_m_s", "vy_m_s"],
                                 ["Горизонтальная скорость, м/с", "Вертикальная скорость, м/с"]):
        for table, color, style, name in [(free, INDIGO, "--", "Без сопротивления"),
                                          (air, TEAL, "-", "С сопротивлением")]:
            ax.plot(table.t_s, table[column], color=color, lw=2.5, ls=style, label=name)
            ax.scatter(table.t_s.iloc[-1], table[column].iloc[-1], s=34, color=color)
        ax.set_xlim(0, free.t_s.max()*1.04)
        ax.set_xlabel("Время t, с")
        ax.set_ylabel(label)
    axes[0].set_ylim(0, free.vx_m_s.max() * 1.1)
    limit = free.vy_m_s.max()*1.16
    axes[1].set_ylim(-limit, limit)
    axes[1].axhline(0, lw=1, color=MUTED)
    top = air.loc[air.y_m.idxmax()]
    axes[1].scatter(top.t_s, 0, color=CORAL, zorder=4)
    axes[1].annotate(f"{number(top.t_s)} с", (top.t_s, 0),
                     xytext=(-10, -26), textcoords="offset points", ha="right",
                     arrowprops=dict(arrowstyle="-", color=CORAL, lw=1),
                     fontsize=10, color=CORAL, weight="bold")
    legend(axes[0], "lower left")
    legend(axes[1], "upper right")
    return fig
