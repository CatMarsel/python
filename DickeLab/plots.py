"""Графики работают с переданной Figure, не создавая отдельных окон."""
import numpy as np
from matplotlib import colormaps
from matplotlib.ticker import MaxNLocator, PercentFormatter
from circuit import X, H, S, SD, Z

INK, BLUE, TEAL, GOLD = "#152944", "#4359d4", "#008577", "#d16a2c"
PAGE = 14


def axes(fig, title, x, y):
    ax = fig.add_subplot()
    ax.set_title(title, loc="left", pad=15, weight="bold", color=INK)
    ax.set(xlabel=x, ylabel=y)
    ax.spines[:].set_visible(False)
    ax.grid(axis="y", color="#e2e8f1")
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=7, labelcolor=INK)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    return ax


def probabilities(fig, data, page):
    rows = data[page*PAGE:(page+1)*PAGE]
    ax = axes(fig, "Распределение результатов", "Базисная строка  ·  q₀ слева", "Вероятность")
    x = np.arange(len(rows))
    ax.bar(x-.19, [r["probability"] for r in rows], .38, color=BLUE, label="По схеме")
    ax.bar(x+.19, [r["frequency"] for r in rows], .38, color=TEAL, label="Частота")
    ax.axhline(1/len(data), ls="--", color=GOLD, label="Полное состояние")
    ax.set_xticks(x, [r["bits"] for r in rows], rotation=55, ha="right", fontsize=9)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_ylim(0,1.3*max(1/len(data), max(max(r["frequency"],r["probability"]) for r in rows)))
    ax.legend(ncol=3, loc="upper center", frameon=False)


def diagram(fig, exp, page):
    ax = axes(fig, "Квантовая схема   /   Нажмите на гейт для просмотра матрицы", "", "")
    ax.set_axis_off()
    ax.set_xlim(-1.6, PAGE-.25)
    ax.set_ylim(exp.n-.35, -1.25)
    for q in range(exp.n):
        ax.plot([-.6, PAGE-.5], [q,q], color="#a1afc4", lw=1, zorder=0)
        ax.text(-.75,q,f"q{q}",ha="right",va="center",color=INK)
    start = page*PAGE
    for x, (wires, matrix) in enumerate(exp.circuit.operations[start:start+PAGE]):
        name = exp.circuit.names[start+x]
        ax.text(x,-.78,str(start+x+1),ha="center",color="#62738d",fontsize=8)
        if len(wires)==2:
            ax.plot([x,x], wires, color=TEAL, lw=1.7, zorder=1)
        else:
            name = "U"
            for tag, gate in {"X":X,"H":H,"S":S,"S†":SD,"Z":Z}.items():
                if np.allclose(matrix,gate):
                    name = tag
                    break
        for q in wires:
            color = TEAL if len(wires)==2 else BLUE
            ax.text(x,q,name,ha="center",va="center",fontsize=8,color="white",
                    bbox=dict(boxstyle="round,pad=.36",fc=color,ec="none"))


def band(fig, exp):
    ax = axes(fig, "Допустимые префиксы   /   В узлах указано число продолжений",
              "Длина префикса j", "Отклонение  2(s − jk/n)")
    for sign in [-1,1]:
        ax.axhline(sign*exp.b,ls="--",color=GOLD)
    for j, row in enumerate(exp.rows):
        for s, count in row.items():
            y = 2*(s-j*exp.k/exp.n)
            if j < exp.n:
                for t in [s,s+1]:
                    if t in exp.rows[j+1]:
                        ax.plot([j,j+1],[y,2*(t-(j+1)*exp.k/exp.n)],color="#9eaed8",zorder=1)
            ax.text(j,y,str(count),ha="center",va="center",color="white",fontsize=8,
                    bbox=dict(boxstyle="round,pad=.38",fc=TEAL if abs(y)<1e-8 else BLUE,ec="none"))
    ax.margins(.07,.12)


def sweep(fig, data, mode, target):
    rows, grid, a, d, error = data
    n = np.array([r["n"] for r in rows])
    b = [r["b"] for r in rows]
    if mode == "Поверхность":
        ax = fig.add_subplot(projection="3d")
        x, y = np.meshgrid(n,np.arange(1,grid.shape[1]+1))
        colors = colormaps["Reds"](.35+.65*np.clip((grid.T-target)/(1-target),0,1))
        colors[grid.T < target] = [.76,.81,.87,.65]
        ax.plot_surface(x,y,grid.T,facecolors=colors,shade=False,rstride=1,cstride=1)
        ax.plot(n,b,[r["fidelity"] for r in rows],".-",color=INK)
        ax.set(xlabel="n",ylabel="b",zlabel="F",zlim=(0,1.03))
        ax.set_title(f"F(n, b)   ·   красным отмечены узлы F ≥ {target:g}   ·   вращайте мышью")
        ax.set_box_aspect((2,1.4,1),zoom=.87)
    elif mode == "Радиус":
        ax = axes(fig, f"Минимальная полоса при F ≥ {target:g}", "Число кубитов n","Радиус b")
        ax.step(n,b,where="post",color=BLUE,label="Целый радиус")
        ax.scatter(n,[r["interpolated"] for r in rows],color=TEAL,s=20,label="Интерполяция")
        ax.plot(n,a*np.sqrt(n)+d,"--",color=GOLD,label=f"{a:.4f}√n {d:+.4f}")
        ax.legend(frameon=False)
    else:
        ax = axes(fig, "Стоимость подготовки", "Число кубитов n","Двухкубитные гейты")
        ax.plot(n,[r["gates"] for r in rows],"o-",color=BLUE,ms=4,label="Компиляция")
        ax.plot(n,rows[-1]["ratio"]*n**1.5,"--",color=GOLD,label="C · n³ᐟ² по последней точке")
        ax.legend(frameon=False)


def noise_plot(fig, rows):
    ax = axes(fig, "Какой радиус даёт наибольшую точность?", "Радиус полосы b", "Доля")
    x = [r["b"] for r in rows]
    for key, name, color in [("ideal","F без шума",BLUE),("weight","Вероятность веса k",GOLD),
                              ("noisy","F с шумом",TEAL)]:
        ax.plot(x,[r[key] for r in rows],"o-",color=color,label=name,lw=2,ms=7)
    ax.set_xticks(x)
    ax.set_ylim(0,1.2)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(frameon=False,ncol=3,loc="upper center")
