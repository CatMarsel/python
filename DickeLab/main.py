"""Запуск приложения командой python main.py."""
import os
# Для маленьких локальных матриц дополнительные потоки BLAS избыточны.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import csv
from fractions import Fraction
from math import ceil
from concurrent.futures import ThreadPoolExecutor
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from circuit import BASES
from model import Experiment, noise_series, scaling, radius
from noise import PROFILES
import plots as view


def field(parent, name, value, choices=None, width=7):
    """Подпись и поле ввода с общей строковой переменной."""
    ttk.Label(parent, text=name).pack(side="left", padx=(9,4))
    var = tk.StringVar(value=str(value))
    if choices:
        widget = ttk.Combobox(parent, textvariable=var, values=choices, width=width, state="readonly")
    else:
        widget = ttk.Entry(parent, textvariable=var, width=width)
    widget.pack(side="left")
    return var


class App(tk.Tk):
    tabs = ["Измерения", "Схема", "Полоса", "Масштабирование", "Шум"]

    def __init__(self):
        super().__init__()
        self.title("Dicke Lab   •   Подготовка состояний Дикке")
        self.geometry("1120x700")
        self.minsize(970,590)
        self.configure(bg="#eef2f8")
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.busy = False
        self.pages = [0]*5
        self.series = self.noise_rows = None
        self.tab = 0
        style = ttk.Style()
        style.theme_use("clam")
        style.configure(".", font=("Segoe UI",10), background="#eef2f8", foreground=view.INK)
        style.configure("TButton",padding=(11,6),borderwidth=0,background="#dce4f2")
        style.configure("Run.TButton",background=view.BLUE,foreground="white")
        style.map("Run.TButton",background=[("active",view.TEAL)])
        style.configure("TNotebook.Tab",padding=(15,8))
        style.map("TNotebook.Tab",background=[("selected","white")],foreground=[("selected",view.BLUE)])
        head = tk.Frame(self,bg=view.INK)
        head.pack(fill="x")
        tk.Label(head,text="DICKE   /   LAB",font=("Segoe UI",16,"bold"),fg="white",
                 bg=view.INK).pack(side="left",padx=20,pady=12)
        tk.Label(head,text="Подготовка квантовых состояний",bg=view.INK,fg="#bed0ef",
                 font=("Segoe UI",11)).pack(side="left")
        self.run_button = ttk.Button(head,text="Запустить эксперимент",style="Run.TButton",command=self.run)
        self.run_button.pack(side="right",padx=18)
        self.book = ttk.Notebook(self)
        self.book.pack(fill="x",padx=16,pady=(12,4))
        for name in self.tabs:
            self.book.add(ttk.Frame(self.book,height=1),text=name)
        self.book.bind("<<NotebookTabChanged>>", self.change_tab)
        self.controls = ttk.Frame(self)
        self.controls.pack(fill="x",padx=12,pady=6)
        self.basis = field(self.controls,"Базис","cz",BASES,8)
        self.small = ttk.Frame(self.controls)
        self.n = field(self.small,"Кубиты n",6)
        self.k = field(self.small,"Вес k",3)
        self.b = field(self.small,"Радиус b",2)
        self.shots = field(self.small,"Измерения",10000,width=9)
        self.seed = field(self.small,"Seed",42)
        self.large = ttk.Frame(self.controls)
        self.limit = field(self.large,"Максимум N",128)
        self.target = field(self.large,"Порог f","0.9")
        self.mode = field(self.large,"График","Радиус",["Радиус","Поверхность","Гейты"],13)
        ttk.Label(self.large,text="   k = n/2").pack(side="left")
        self.mode.trace_add("write",self.change_plot)
        self.noisy = ttk.Frame(self.controls)
        self.nn = field(self.noisy,"n",6,width=3)
        self.kk = field(self.noisy,"k",3,width=3)
        self.channel = field(self.noisy,"Канал","depol",["depol","phase"],6)
        self.profile = field(self.noisy,"Профиль","IBM Fez",[*PROFILES,"Свой"],11)
        self.p1 = field(self.noisy,"p₁",.000585,width=10)
        self.p2 = field(self.noisy,"p₂",.0034,width=10)
        self.profile.trace_add("write",self.preset)
        self.p1.trace_add("write",self.custom)
        self.p2.trace_add("write",self.custom)
        self.status = tk.Label(self,anchor="w",bg="white",fg=view.TEAL,font=("Segoe UI",11,"bold"),
                               padx=14,pady=10)
        self.status.pack(fill="x",padx=16,pady=(6,0))
        foot = ttk.Frame(self)
        foot.pack(side="bottom",fill="x",padx=16,pady=10)
        self.prev = ttk.Button(foot,text="←",width=4,command=lambda:self.move(-1))
        self.prev.pack(side="left")
        self.counter = ttk.Label(foot,width=14,anchor="center")
        self.counter.pack(side="left")
        self.next = ttk.Button(foot,text="→",width=4,command=lambda:self.move(1))
        self.next.pack(side="left")
        for ext in ["png","csv"]:
            ttk.Button(foot,text="Сохранить "+ext.upper(),
                       command=lambda e=ext:self.export(e)).pack(side="right",padx=4)
        self.fig = Figure(figsize=(9,4),layout="constrained")
        self.canvas = FigureCanvasTkAgg(self.fig,master=self)
        self.canvas.get_tk_widget().pack(fill="both",expand=True,padx=16)
        self.canvas.mpl_connect("button_press_event",self.gate_info)
        self.run()

    def preset(self,*args):
        name = self.profile.get()
        if name in PROFILES:
            self.setting = True
            a,b = PROFILES[name]
            self.p1.set(str(a))
            self.p2.set(str(b))
            self.setting = False

    def custom(self,*args):
        if not getattr(self,"setting",False):
            self.profile.set("Свой")

    def change_plot(self,*args):
        if self.tab == 3:
            self.draw()

    def change_tab(self,event):
        self.tab = self.book.index("current")
        for frame in [self.small,self.large,self.noisy]:
            frame.pack_forget()
        frame = [self.small,self.small,self.small,self.large,self.noisy][self.tab]
        frame.pack(side="left")
        self.draw()

    def run(self):
        if self.busy:
            return
        basis = self.basis.get()
        try:
            if self.tab < 3:
                n,k,b = int(self.n.get()),int(self.k.get()),int(self.b.get())
                if not 2 <= n <= 14 or not 1 <= k < n or not 1 <= b <= radius(n,k):
                    raise ValueError("Нужно 2 ≤ n ≤ 14, 1 ≤ k < n и 1 ≤ b ≤ " +
                                     str(radius(n,k) if 1 <= k < n else "⌈2k(n−k)/n⌉"))
                exp = Experiment(n,k,b,basis)
                shots, seed = int(self.shots.get()),int(self.seed.get())
                self.data = exp.measure(shots,seed)
                self.exp = exp
                self.small_meta = dict(n=n,k=k,b=b,basis=basis,shots=shots,seed=seed)
                self.pages[:3] = [0,0,0]
                self.draw()
                return
            if self.tab == 3:
                f = Fraction(self.target.get().replace(",","."))
                if not 0 < float(f) < 1:
                    raise ValueError("Порог должен лежать между 0 и 1")
                meta = dict(limit=int(self.limit.get()),target=f,basis=basis)
                job = scaling
            else:
                n,k = int(self.nn.get()),int(self.kk.get())
                if not 2 <= n <= 8 or not 1 <= k < n:
                    raise ValueError("Шумовая модель требует 2 ≤ n ≤ 8 и 1 ≤ k < n")
                meta = dict(n=n,k=k,basis=basis,model=self.channel.get(),
                            p1=float(self.p1.get().replace(",",".")),p2=float(self.p2.get().replace(",",".")))
                job = noise_series
            # В рабочий поток передаём только числа и строки, без виджетов Tk.
            self.busy = True
            self.run_button.config(state="disabled",text="Вычисление…")
            future = self.pool.submit(job,**meta)
            self.poll(future,self.tab,meta)
        except (ValueError,ArithmeticError) as exc:
            messagebox.showerror("Проверьте параметры",str(exc))

    def poll(self,future,tab,meta):
        if not future.done():
            self.after(80,self.poll,future,tab,meta)
            return
        self.busy = False
        self.run_button.config(state="normal",text="Запустить эксперимент")
        try:
            result = future.result()
            if tab == 3:
                self.series,self.series_meta = result,meta
            else:
                self.noise_rows,self.noise_meta = result,meta
            self.draw()
        except Exception as exc:
            messagebox.showerror("Ошибка расчёта",str(exc))

    def move(self,step):
        self.pages[self.tab] += step
        self.draw()

    def draw(self):
        """Перерисовываем последний завершённый запуск выбранной вкладки."""
        self.fig.clear()
        tab = self.tab
        page = self.pages[tab]
        count = 1
        self.records = []
        if tab < 3:
            e = self.exp
            self.meta = self.small_meta
            text = (f"n = {e.n}    k = {e.k}    b = {e.b}    /    {e.basis.upper()}    ·    "
                    f"F = {e.f:.4%}    ·    Строки {e.allowed} из {e.total}    ·    G₂ = {e.g2}")
            if tab == 0:
                text += f"    ·    {self.meta['shots']} измерений    ·    seed {self.meta['seed']}"
                self.records = self.data
                count = ceil(len(self.data)/view.PAGE)
                view.probabilities(self.fig,self.data,page)
            elif tab == 1:
                count = ceil(len(e.circuit.names)/view.PAGE)
                for i,(wires,u) in enumerate(e.circuit.operations):
                    self.records.append(dict(step=i+1,gate=e.circuit.names[i],wires=str(wires),
                                             matrix=str(u.tolist())))
                text += f"    ·    G₁ = {len(self.records)-e.g2}"
                view.diagram(self.fig,e,page)
            else:
                self.records = [dict(j=j,s=s,continuations=c) for j,row in enumerate(e.rows)
                                for s,c in row.items()]
                view.band(self.fig,e)
        elif tab == 3 and self.series:
            self.meta = self.series_meta
            self.records,grid,a,d,err = self.series
            f = float(self.meta["target"])
            text = (f"{self.meta['basis'].upper()}    ·    N = {self.meta['limit']}    ·    f = {f:g}"
                    f"    ·    b ≈ {a:.4f}√n {d:+.4f}    ·    RMSE = {err:.5f}")
            view.sweep(self.fig,self.series,self.mode.get(),f)
            if self.mode.get() == "Поверхность":
                self.records = [dict(n=r["n"],b=j+1,F=value)
                                for r,line in zip(self.records,grid) for j,value in enumerate(line)]
        elif tab == 4 and self.noise_rows:
            self.meta = m = self.noise_meta
            self.records = self.noise_rows
            best = max(self.records,key=lambda r:r["noisy"])
            text = (f"n = {m['n']}    k = {m['k']}    {m['basis'].upper()}    /    {m['model']}"
                    f"    p₁ = {m['p1']:.5g}    p₂ = {m['p2']:.5g}    ·    "
                    f"Лучший b = {best['b']}    ·    F = {best['noisy']:.3%}")
            view.noise_plot(self.fig,self.records)
        else:
            text = "Выберите параметры и нажмите «Запустить эксперимент»"
            hint = ("Серия для чётных n от 4 до N ≤ 512\nРадиус, поверхность F(n, b) и стоимость схемы"
                    if tab == 3 else "От 2 до 8 кубитов   ·   p₁ и p₂ задаются в долях единицы\n"
                    "depol — деполяризация    /    phase — фазовые ошибки Z")
            self.fig.text(.5,.5,hint,ha="center",va="center",fontsize=14,color=view.INK,linespacing=2)
        self.status.config(text=text)
        self.prev.config(state="normal" if page else "disabled")
        self.next.config(state="normal" if page+1<count else "disabled")
        self.counter.config(text=f"{page+1} / {count}")
        self.canvas.draw_idle()

    def gate_info(self,event):
        if self.tab != 1 or event.inaxes is None:
            return
        x = round(event.xdata)
        i = self.pages[1]*view.PAGE+x
        if 0 <= x < view.PAGE and i < len(self.records):
            wires, matrix = self.exp.circuit.operations[i]
            title = f"Гейт {i+1}   ·   {self.exp.circuit.names[i]}   ·   q {wires}"
            messagebox.showinfo(title,np.array2string(matrix,precision=5,suppress_small=True))

    def export(self,ext):
        if not self.records:
            messagebox.showinfo("Экспорт","Сначала запустите эксперимент")
            return
        path = filedialog.asksaveasfilename(defaultextension="."+ext,
                    initialfile=self.tabs[self.tab]+"."+ext,filetypes=[(ext.upper(),"*."+ext)])
        if not path:
            return
        try:
            if ext == "png":
                self.fig.savefig(path,dpi=200,bbox_inches="tight")
            else:
                with open(path,"w",encoding="utf-8-sig",newline="") as stream:
                    writer = csv.DictWriter(stream,fieldnames=list(self.meta)+list(self.records[0]))
                    writer.writeheader()
                    for row in self.records:
                        writer.writerow({**self.meta,**row})
        except OSError as exc:
            messagebox.showerror("Ошибка сохранения",str(exc))


if __name__ == "__main__":
    App().mainloop()
