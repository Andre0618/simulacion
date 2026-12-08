"""
NumLab - Métodos Numéricos (Simulación y Cómputo)
Requisitos:  pip install customtkinter matplotlib numpy
"""
import tkinter as tk
from tkinter import messagebox
from math import factorial
import re

import numpy as np
import customtkinter as ctk
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

ctk.set_appearance_mode("light")
ctk.set_default_color_theme("blue")

# ------------------------------------------------------------------ paleta
BG = "#FFFFFF"
SIDEBAR = "#F3F4F6"
CARD = "#FFFFFF"
FIELD = "#F9FAFB"
BORDER = "#D1D5DB"
ACCENT = "#7c5cff"
ACCENT2 = "#22d3ee"
PINK = "#f472b6"
GOOD = "#34d399"
TEXT = "#1F2937"
MUTED = "#6B7280"

# ------------------------------------------------------- evaluador seguro
SAFE = {
    "sin": np.sin, "cos": np.cos, "tan": np.tan, "exp": np.exp,
    "log": np.log, "ln": np.log, "sqrt": np.sqrt, "abs": np.abs,
    "arcsin": np.arcsin, "arccos": np.arccos, "arctan": np.arctan,
    "sinh": np.sinh, "cosh": np.cosh, "tanh": np.tanh,
    "asin": np.arcsin, "acos": np.arccos, "atan": np.arctan, "sen": np.sin,
    "pi": np.pi, "e": np.e,
}


_TOKEN = re.compile(r"\d+\.?\d*(?:e[+-]?\d+)?|\.\d+|[a-z_]+|\*\*|\S")
_SUP = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")


def normalize(expr):
    """Hace la escritura más natural: 2x -> 2*x, x^2 -> x**2, π -> pi, √ -> sqrt, ..."""
    expr = (expr.lower().replace("π", "pi").replace("√", "sqrt").replace("×", "*")
            .replace("÷", "/").replace("−", "-").replace("²", "**2").replace("³", "**3")
            .replace("^", "**").replace(",", "."))
    out = []
    for t in _TOKEN.findall(expr):
        if out:
            p = out[-1]
            p_val = p[0].isdigit() or p[0] == "." or p == ")" or p in ("x", "pi", "e")
            t_val = t[0].isdigit() or t[0] == "." or t[0].isalpha() or t == "("
            if p_val and t_val:
                out.append("*")
        out.append(t)
    return "".join(out)


def pretty(expr):
    """Versión 'bonita' de la función para mostrar en pantalla."""
    s = normalize(expr)
    s = re.sub(r"\*\*(-?\d+)", lambda m: m.group(1).translate(_SUP), s)
    return (s.replace("**", "^").replace("*", "·").replace("sqrt", "√")
             .replace("pi", "π").replace("exp(", "e^("))


def make_func(expr):
    """Convierte un texto como '2x^2 - sin(x)' en una función de x (segura y vectorizada)."""
    expr = normalize(expr)
    try:
        code = compile(expr, "<f(x)>", "eval")
    except SyntaxError:
        raise ValueError("Expresión inválida: revisa paréntesis y operadores")
    bad = [n for n in code.co_names if n not in SAFE and n != "x"]
    if bad:
        raise ValueError(f"Nombre no permitido en la función: {', '.join(bad)}")

    def f(x):
        y = eval(code, {"__builtins__": {}}, {**SAFE, "x": x})
        if isinstance(x, np.ndarray):
            return np.broadcast_to(y, x.shape).astype(float)
        return float(y)

    return f


def check_expr(expr):
    """Devuelve (ok, mensaje) para mostrar validez en vivo."""
    if not expr.strip():
        return False, "Escribe una función"
    try:
        f = make_func(expr)
        with np.errstate(all="ignore"):
            f(np.array([1.0, 2.0]))
        return True, ""
    except Exception as e:
        return False, str(e)


def parse_list(text):
    return np.array([float(v) for v in text.replace(";", ",").split(",") if v.strip()])


# ------------------------------------------------- métodos numéricos (núcleo)
def taylor_exp(x, n):
    resultado = 0
    for i in range(n):
        resultado = resultado + (x ** i) / factorial(i)
    return resultado


def biseccion(f, a, b, tol=1e-6, max_iter=100):
    fa, fb = f(a), f(b)
    if fa * fb > 0:
        raise ValueError("f(a) y f(b) deben tener signos opuestos")
    hist = []
    for i in range(max_iter):
        c = (a + b) / 2
        fc = f(c)
        hist.append(c)
        if abs(fc) < tol or abs(b - a) / 2 < tol:
            return c, i + 1, hist
        if fa * fc < 0:
            b, fb = c, fc
        else:
            a, fa = c, fc
    raise RuntimeError("No convergió")


def newton_raphson(f, df, x0, tol=1e-6, max_iter=100):
    x = x0
    hist = [x0]
    for i in range(max_iter):
        dfx = df(x)
        if dfx == 0:
            raise ValueError("La derivada es cero: el método falla")
        x_new = x - f(x) / dfx
        hist.append(x_new)
        if abs(x_new - x) < tol:
            return x_new, i + 1, hist
        x = x_new
    raise RuntimeError("No convergió")


def diferencias_divididas(x, y):
    n = len(x)
    coef = np.copy(y).astype(float)
    for j in range(1, n):
        for i in range(n - 1, j - 1, -1):
            coef[i] = (coef[i] - coef[i - 1]) / (x[i] - x[i - j])
    return coef


def polinomio_newton(coef, x_data, x):
    n = len(coef)
    resultado = coef[-1]
    for i in range(n - 2, -1, -1):
        resultado = resultado * (x - x_data[i]) + coef[i]
    return resultado


def ajuste_lineal(x, y):
    mx, my = np.mean(x), np.mean(y)
    den = np.sum((x - mx) ** 2)
    if den == 0:
        raise ValueError("No se puede calcular la regresión (varianza cero)")
    m = np.sum((x - mx) * (y - my)) / den
    return m, my - m * mx


# ------------------------------------------------------------ área de gráficas
class PlotToolbar(NavigationToolbar2Tk):
    toolitems = tuple(
        item for item in NavigationToolbar2Tk.toolitems
        if item is not None and item[0] not in ("Back", "Forward", "Subplots", "Save")
    )


class PlotArea(ctk.CTkFrame):
    def __init__(self, master):
        super().__init__(master, fg_color=CARD, corner_radius=16)
        self.fig = Figure(figsize=(6, 4.5), dpi=100, facecolor=CARD)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        self.canvas.get_tk_widget().configure(bg=CARD, highlightthickness=0)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=8, pady=(8, 0))
        tb = PlotToolbar(self.canvas, self, pack_toolbar=False)
        tb.config(background=CARD)
        for w in tb.winfo_children():
            try:
                w.config(background=CARD)
            except tk.TclError:
                pass
        tb.update()
        tb.pack(fill="x", padx=8, pady=4)

    def axes(self, n=1):
        self.fig.clear()
        axs = []
        for i in range(n):
            ax = self.fig.add_subplot(n, 1, i + 1)
            ax.set_facecolor(FIELD)
            for s in ax.spines.values():
                s.set_color(BORDER)
            ax.tick_params(colors=MUTED, labelsize=9)
            ax.grid(True, color=BORDER, alpha=0.5, linewidth=0.6)
            ax.xaxis.label.set_color(MUTED)
            ax.yaxis.label.set_color(MUTED)
            ax.title.set_color(TEXT)
            axs.append(ax)
        return axs

    def legend(self, ax):
        leg = ax.legend(facecolor=CARD, edgecolor=BORDER, labelcolor=TEXT, fontsize=9)
        return leg

    def draw(self):
        self.fig.tight_layout(pad=1.5)
        self.canvas.draw_idle()


# ----------------------------------------------------------- vista base
# ------------------------------------------------ entrada de funciones con teclado
class FunctionInput(ctk.CTkFrame):
    """Campo de función con vista previa en vivo, validación y teclado visual."""
    COL = {"n": "#232845", "o": "#33307a", "v": "#0e7490", "f": "#5b2a9e", "d": "#9d2a5e"}
    KEYS = [
        [("x", "x", "v"), ("(", "(", "o"), (")", ")", "o"), ("^", "^", "o"), ("⌫", "<back>", "d")],
        [("7", "7", "n"), ("8", "8", "n"), ("9", "9", "n"), ("÷", "/", "o"), ("C", "<clear>", "d")],
        [("4", "4", "n"), ("5", "5", "n"), ("6", "6", "n"), ("×", "*", "o"), ("π", "pi", "v")],
        [("1", "1", "n"), ("2", "2", "n"), ("3", "3", "n"), ("−", "-", "o"), ("e", "e", "v")],
        [("0", "0", "n"), (".", ".", "n"), ("x²", "^2", "v"), ("+", "+", "o"), ("√", "sqrt(", "f")],
        [("sin", "sin(", "f"), ("cos", "cos(", "f"), ("tan", "tan(", "f"), ("exp", "exp(", "f"), ("ln", "ln(", "f")],
        [("abs", "abs(", "f"), ("asin", "asin(", "f"), ("atan", "atan(", "f"), ("sinh", "sinh(", "f"), ("cosh", "cosh(", "f")],
    ]

    def __init__(self, master, label, default, prefix="f(x) = ", optional=False):
        super().__init__(master, fg_color="transparent")
        self.prefix, self.optional = prefix, optional
        ctk.CTkLabel(self, text=label, text_color=MUTED, font=("Segoe UI", 12),
                     wraplength=250, justify="left").pack(anchor="w", pady=(10, 0))
        row = ctk.CTkFrame(self, fg_color="transparent")
        row.pack(fill="x", pady=(2, 0))
        self.var = tk.StringVar(value=default)
        self.entry = ctk.CTkEntry(row, textvariable=self.var, fg_color=FIELD, border_color=BORDER,
                                  height=36, text_color=TEXT, corner_radius=10,
                                  font=("Consolas", 14))
        self.entry.pack(side="left", fill="x", expand=True)
        self.kb_btn = ctk.CTkButton(row, text="⌨", width=38, height=36, corner_radius=10,
                                    fg_color=BORDER, hover_color=ACCENT, command=self.toggle)
        self.kb_btn.pack(side="left", padx=(6, 0))

        self.preview = ctk.CTkLabel(self, text="", font=("Segoe UI", 16, "bold"), text_color=ACCENT2,
                                    wraplength=255, justify="left")
        self.preview.pack(anchor="w", pady=(6, 0))
        self.status = ctk.CTkLabel(self, text="", font=("Segoe UI", 11), wraplength=255, justify="left")
        self.status.pack(anchor="w")

        self.kb = ctk.CTkFrame(self, fg_color=FIELD, corner_radius=12)
        for r, keys in enumerate(self.KEYS):
            for c, (text, ins, kind) in enumerate(keys):
                ctk.CTkButton(self.kb, text=text, width=44, height=34, corner_radius=8,
                              fg_color=self.COL[kind], hover_color=ACCENT,
                              font=("Segoe UI", 13, "bold"), text_color="white",
                              command=lambda i=ins: self._press(i)).grid(row=r, column=c, padx=2, pady=2)
        for c in range(5):
            self.kb.columnconfigure(c, weight=1)
        ctk.CTkLabel(self.kb, text="Tip: también puedes escribir 2x, x^2 o sen(x)",
                     font=("Segoe UI", 10), text_color=MUTED).grid(row=len(self.KEYS), column=0,
                                                                   columnspan=5, pady=(2, 6))

        self.var.trace_add("write", lambda *a: self._update())
        self._update()

    # --- acciones
    def toggle(self):
        if self.kb.winfo_ismapped():
            self.kb.pack_forget()
            self.kb_btn.configure(fg_color=BORDER)
        else:
            self.kb.pack(fill="x", pady=(8, 0))
            self.kb_btn.configure(fg_color=ACCENT)

    def _press(self, ins):
        e = self.entry._entry
        if ins == "<clear>":
            self.var.set("")
        elif ins == "<back>":
            try:
                if e.selection_present():
                    e.delete("sel.first", "sel.last")
                else:
                    pos = e.index("insert")
                    if pos > 0:
                        e.delete(pos - 1)
            except tk.TclError:
                pass
        else:
            try:
                if e.selection_present():
                    e.delete("sel.first", "sel.last")
            except tk.TclError:
                pass
            pos = e.index("insert")
            e.insert(pos, ins)
            e.icursor(pos + len(ins))
        e.focus_set()

    def _update(self):
        expr = self.var.get()
        if not expr.strip():
            self.preview.configure(text="")
            if self.optional:
                self.status.configure(text="Vacío: la derivada se aproximará numéricamente", text_color=MUTED)
            else:
                self.status.configure(text="Escribe una función", text_color=MUTED)
            return
        ok, msg = check_expr(expr)
        try:
            self.preview.configure(text=self.prefix + pretty(expr))
        except Exception:
            self.preview.configure(text="")
        if ok:
            self.status.configure(text="✔ Función válida", text_color=GOOD)
        else:
            self.status.configure(text="✖ " + msg, text_color=PINK)

    def get(self):
        return self.var.get()

    def set(self, text):
        self.var.set(text)


# ------------------------------------------------ tabla de puntos
class PointsTable(ctk.CTkFrame):
    def __init__(self, master, points):
        super().__init__(master, fg_color=FIELD, corner_radius=12)
        head = ctk.CTkFrame(self, fg_color="transparent")
        head.pack(fill="x", padx=6, pady=(8, 0))
        for t in ("x", "y"):
            ctk.CTkLabel(head, text=t, width=80, text_color=ACCENT2,
                         font=("Segoe UI", 13, "bold")).pack(side="left", padx=3)
        self.body = ctk.CTkFrame(self, fg_color="transparent")
        self.body.pack(fill="x", padx=6)
        self.rows = []
        for x, y in points:
            self.add_row(str(x), str(y))
        bar = ctk.CTkFrame(self, fg_color="transparent")
        bar.pack(fill="x", padx=6, pady=8)
        for text, cmd in (("＋ Punto", self.add_row), ("📋 Pegar", self.paste), ("Limpiar", self.clear)):
            ctk.CTkButton(bar, text=text, width=74, height=28, corner_radius=8, fg_color=BORDER,
                          hover_color=ACCENT, font=("Segoe UI", 11), command=cmd).pack(side="left", padx=2)

    def add_row(self, x="", y=""):
        fr = ctk.CTkFrame(self.body, fg_color="transparent")
        fr.pack(fill="x", pady=2)
        ex = ctk.CTkEntry(fr, width=80, height=30, fg_color=CARD, border_color=BORDER, text_color=TEXT)
        ey = ctk.CTkEntry(fr, width=80, height=30, fg_color=CARD, border_color=BORDER, text_color=TEXT)
        ex.insert(0, x)
        ey.insert(0, y)
        rec = {"frame": fr, "x": ex, "y": ey}
        rm = ctk.CTkButton(fr, text="✕", width=28, height=30, fg_color="transparent",
                           hover_color=PINK, command=lambda: self.remove(rec))
        ex.pack(side="left", padx=3)
        ey.pack(side="left", padx=3)
        rm.pack(side="left")
        self.rows.append(rec)

    def remove(self, rec):
        rec["frame"].destroy()
        self.rows.remove(rec)

    def clear(self):
        for rec in list(self.rows):
            self.remove(rec)
        self.add_row()

    def paste(self):
        try:
            text = self.clipboard_get()
        except tk.TclError:
            return
        pts = []
        for line in text.strip().splitlines():
            parts = [p for p in re.split(r"[\t;,\s]+", line.strip()) if p]
            if len(parts) >= 2:
                try:
                    float(parts[0]), float(parts[1])
                    pts.append((parts[0], parts[1]))
                except ValueError:
                    pass
        if pts:
            for rec in list(self.rows):
                self.remove(rec)
            for x, y in pts:
                self.add_row(x, y)

    def get_points(self):
        xs, ys = [], []
        for rec in self.rows:
            sx = rec["x"].get().strip().replace(",", ".")
            sy = rec["y"].get().strip().replace(",", ".")
            if not sx and not sy:
                continue
            if not sx or not sy:
                raise ValueError("Hay un punto incompleto en la tabla")
            try:
                xs.append(float(sx))
                ys.append(float(sy))
            except ValueError:
                raise ValueError("La tabla tiene valores que no son números")
        return np.array(xs), np.array(ys)


class MethodView(ctk.CTkFrame):
    title = ""
    subtitle = ""

    def __init__(self, master):
        super().__init__(master, fg_color="transparent")
        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)

        left = ctk.CTkFrame(self, fg_color=CARD, corner_radius=16)
        left.grid(row=0, column=0, sticky="ns", padx=(0, 14))
        ctk.CTkButton(left, text="▶  Calcular y graficar", height=42,
                      font=("Segoe UI", 14, "bold"), fg_color=ACCENT, hover_color="#6a49f0",
                      corner_radius=12, command=self._safe_run).pack(side="bottom", fill="x",
                                                                     padx=14, pady=14)
        self.side = ctk.CTkScrollableFrame(left, width=275, fg_color="transparent")
        self.side.pack(side="top", fill="both", expand=True, padx=4, pady=(8, 0))
        ctk.CTkLabel(self.side, text=self.title, font=("Segoe UI", 20, "bold"),
                     text_color=TEXT).pack(anchor="w", padx=8, pady=(8, 0))
        ctk.CTkLabel(self.side, text=self.subtitle, font=("Segoe UI", 12), text_color=MUTED,
                     wraplength=250, justify="left").pack(anchor="w", padx=8, pady=(2, 8))

        self.entries = {}
        self.build_inputs()


        right = ctk.CTkFrame(self, fg_color="transparent")
        right.grid(row=0, column=1, sticky="nsew")
        right.columnconfigure(0, weight=1)
        right.rowconfigure(0, weight=5)
        right.rowconfigure(1, weight=2)
        self.plot = PlotArea(right)
        self.plot.grid(row=0, column=0, sticky="nsew")
        self.out = ctk.CTkTextbox(right, height=150, fg_color=CARD, corner_radius=16,
                                  font=("Consolas", 13), text_color=TEXT)
        self.out.grid(row=1, column=0, sticky="nsew", pady=(14, 0))

        self.after(300, self._safe_run)  # muestra un ejemplo al abrir

    # utilidades
    def field(self, key, label, default):
        ctk.CTkLabel(self.side, text=label, text_color=MUTED,
                     font=("Segoe UI", 12)).pack(anchor="w", padx=8, pady=(10, 0))
        e = ctk.CTkEntry(self.side, fg_color=FIELD, border_color=BORDER, height=36,
                         text_color=TEXT, corner_radius=10)
        e.insert(0, default)
        e.pack(fill="x", padx=8, pady=(2, 0))
        self.entries[key] = e

    def func_field(self, key, label, default, prefix="f(x) = ", optional=False):
        fi = FunctionInput(self.side, label, default, prefix, optional)
        fi.pack(fill="x", padx=8)
        fi.entry.bind("<Return>", lambda e: self._safe_run())
        self.entries[key] = fi

    def set_value(self, key, text):
        w = self.entries[key]
        if isinstance(w, FunctionInput):
            w.set(text)
        else:
            w.delete(0, "end")
            w.insert(0, text)

    def get(self, key):
        return self.entries[key].get().strip()

    def write(self, text):
        self.out.delete("1.0", "end")
        self.out.insert("1.0", text)

    def _safe_run(self):
        try:
            self.run()
        except Exception as e:
            messagebox.showerror("Error", str(e))

    def build_inputs(self):
        raise NotImplementedError

    def run(self):
        raise NotImplementedError


# ----------------------------------------------------------- Taylor
class TaylorView(MethodView):
    title = "Series de Taylor"
    subtitle = "Aproxima eᵡ con n términos y compara con el valor real."

    def build_inputs(self):
        self.field("x", "Valor de x", "1.5")
        ctk.CTkLabel(self.side, text="Número de términos (desliza y mira cómo cambia)",
                     text_color=MUTED, font=("Segoe UI", 12), wraplength=250,
                     justify="left").pack(anchor="w", padx=8, pady=(12, 0))
        self.n_label = ctk.CTkLabel(self.side, text="6 términos", text_color=ACCENT2,
                                    font=("Segoe UI", 15, "bold"))
        self.n_label.pack(anchor="w", padx=8)
        self.n_slider = ctk.CTkSlider(self.side, from_=1, to=20, number_of_steps=19,
                                      progress_color=ACCENT, button_color=ACCENT2,
                                      command=self._n_changed)
        self.n_slider.set(6)
        self.n_slider.pack(fill="x", padx=8, pady=(4, 0))

    def _n_changed(self, v):
        self.n_label.configure(text=f"{int(round(v))} términos")
        try:
            self.run()
        except Exception:
            pass

    def run(self):
        x = float(self.get("x"))
        n = int(round(self.n_slider.get()))
        if n <= 0:
            raise ValueError("El número de términos debe ser mayor a 0")
        approx, real = taylor_exp(x, n), np.exp(x)
        err = abs(approx - real)

        r = abs(x) + 2
        xs = np.linspace(-r, r, 500)
        true = np.exp(xs)
        ax1, ax2 = self.plot.axes(2)
        ax1.plot(xs, true, color=ACCENT2, lw=2.4, label="eˣ real")
        if n > 2:
            ax1.plot(xs, taylor_exp(xs, n - 2), "--", color=MUTED, lw=1.4, label=f"Taylor ({n-2} términos)")
        ax1.plot(xs, taylor_exp(xs, n), color=PINK, lw=2, label=f"Taylor ({n} términos)")
        ax1.scatter([x], [approx], color=GOOD, s=60, zorder=5, label=f"x = {x}")
        ax1.set_ylim(true.min() - 1, true.max() * 1.15)
        ax1.set_title("Aproximación de Taylor vs. función real")
        self.plot.legend(ax1)

        ks = np.arange(1, max(n, 10) + 4)
        errs = np.maximum([abs(taylor_exp(x, int(k)) - real) for k in ks], 1e-17)
        ax2.semilogy(ks, errs, "o-", color=PINK, lw=1.8, ms=4)
        ax2.axvline(n, color=GOOD, ls=":", label=f"n = {n}")
        ax2.set_xlabel("Número de términos")
        ax2.set_ylabel("Error absoluto")
        ax2.set_title("Convergencia del error")
        self.plot.legend(ax2)
        self.plot.draw()

        self.write(f"e^{x} ≈ {approx:.10f}\nValor real   : {real:.10f}\n"
                   f"Error absoluto: {err:.3e}\nError relativo: {err/abs(real):.3e}")


# ----------------------------------------------------------- Ecuaciones no lineales
class EcuacionesView(MethodView):
    title = "Ecuaciones no lineales"
    subtitle = "Bisección o Newton-Raphson. Puedes usar sin, cos, exp, log, sqrt, pi…"

    def build_inputs(self):
        presets = {
            "x³ − x − 2": ("x^3 - x - 2", "3x^2 - 1", "1", "2", "1.5"),
            "cos(x) − x": ("cos(x) - x", "-sin(x) - 1", "0", "1", "0.5"),
            "eˣ − 3x": ("exp(x) - 3x", "exp(x) - 3", "0", "1", "0.5"),
            "x² − 2  (√2)": ("x^2 - 2", "2x", "1", "2", "1.5"),
            "sin(x) − x/2": ("sin(x) - x/2", "cos(x) - 0.5", "1.5", "2.5", "2"),
        }

        def apply_preset(name):
            for key, val in zip(("f", "df", "a", "b", "x0"), presets[name]):
                self.set_value(key, val)

        ctk.CTkLabel(self.side, text="Ejemplos rápidos", text_color=MUTED,
                     font=("Segoe UI", 12)).pack(anchor="w", padx=8, pady=(4, 0))
        menu = ctk.CTkOptionMenu(self.side, values=list(presets), command=apply_preset,
                                 fg_color=FIELD, button_color=ACCENT, button_hover_color="#6a49f0")
        menu.set("Elige un ejemplo…")
        menu.pack(fill="x", padx=8, pady=(2, 0))
        self.func_field("f", "Función f(x)  — toca ⌨ para el teclado", "x^3 - x - 2")
        self.func_field("df", "Derivada f'(x)  (opcional, solo Newton)", "3x^2 - 1",
                        prefix="f'(x) = ", optional=True)
        ctk.CTkLabel(self.side, text="Método", text_color=MUTED,
                     font=("Segoe UI", 12)).pack(anchor="w", padx=8, pady=(10, 0))
        self.method = ctk.CTkSegmentedButton(self.side, values=["Bisección", "Newton-Raphson"],
                                             selected_color=ACCENT, selected_hover_color="#6a49f0")
        self.method.set("Bisección")
        self.method.pack(fill="x", padx=8, pady=(4, 0))
        self.field("a", "Intervalo a (bisección)", "1")
        self.field("b", "Intervalo b (bisección)", "2")
        self.field("x0", "Valor inicial x₀ (Newton)", "1.5")
        self.field("tol", "Tolerancia", "1e-6")

    def run(self):
        f = make_func(self.get("f"))
        tol = float(self.get("tol"))
        usa_newton = self.method.get() == "Newton-Raphson"

        if usa_newton:
            if self.get("df"):
                df = make_func(self.get("df"))
            else:
                h = 1e-6
                df = lambda x: (f(x + h) - f(x - h)) / (2 * h)
            raiz, it, hist = newton_raphson(f, df, float(self.get("x0")), tol)
            lo, hi = min(hist), max(hist)
        else:
            a, b = float(self.get("a")), float(self.get("b"))
            raiz, it, hist = biseccion(f, a, b, tol)
            lo, hi = a, b
        pad = max((hi - lo) * 0.4, 0.5)
        xs = np.linspace(lo - pad, hi + pad, 600)

        fvals = [float(f(c)) for c in hist]
        ax1, ax2 = self.plot.axes(2)
        ax1.plot(xs, f(xs), color=ACCENT2, lw=2.2, label="f(x)")
        ax1.axhline(0, color=MUTED, lw=1)
        if usa_newton:
            for k in range(min(len(hist) - 1, 6)):
                ax1.plot([hist[k], hist[k]], [0, fvals[k]], ":", color=MUTED, lw=1)
                ax1.plot([hist[k], hist[k + 1]], [fvals[k], 0], "--", color=PINK, lw=1.2)
        ax1.scatter(hist, fvals, c=np.linspace(0, 1, len(hist)), cmap="cool", s=30, zorder=4,
                    label="iteraciones")
        ax1.scatter([raiz], [0], color=GOOD, s=110, marker="*", zorder=6, label=f"raíz ≈ {raiz:.6f}")
        ax1.set_title(f"{self.method.get()}:  f(x) = {pretty(self.get('f'))}")
        self.plot.legend(ax1)

        ax2.semilogy(range(1, len(fvals) + 1), np.maximum(np.abs(fvals), 1e-17), "o-",
                     color=PINK, lw=1.8, ms=4)
        ax2.set_xlabel("Iteración")
        ax2.set_ylabel("|f(xₖ)|")
        ax2.set_title("Convergencia")
        self.plot.draw()

        lines = [f"Raíz: {raiz:.8f}   |   Iteraciones: {it}   |   f(raíz) = {float(f(raiz)):.2e}",
                 "", f"{'k':>4}  {'x_k':>16}  {'f(x_k)':>14}"]
        for k, (c, fc) in enumerate(zip(hist, fvals), 1):
            if k > 12:
                lines.append("   ...")
                break
            lines.append(f"{k:>4}  {c:>16.8f}  {fc:>14.3e}")
        self.write("\n".join(lines))


# ----------------------------------------------------------- Interpolación
class InterpolacionView(MethodView):
    title = "Interpolación de Newton"
    subtitle = "Polinomio por diferencias divididas. Los puntos x deben ser distintos."

    def build_inputs(self):
        ctk.CTkLabel(self.side, text="Puntos (edita la tabla o pega desde Excel)",
                     text_color=MUTED, font=("Segoe UI", 12)).pack(anchor="w", padx=8, pady=(6, 2))
        self.table = PointsTable(self.side, [(1, 2.1), (2, 3.9), (3, 9.2), (4, 15.8), (5, 26.1)])
        self.table.pack(fill="x", padx=8)
        self.field("xe", "Evaluar en x =", "2.5")

    def run(self):
        xp, yp = self.table.get_points()
        if len(xp) != len(yp):
            raise ValueError("Los puntos x e y deben tener igual cantidad")
        if len(xp) < 2:
            raise ValueError("Se necesitan al menos 2 puntos")
        if len(set(xp)) != len(xp):
            raise ValueError("Los valores de x no pueden repetirse")
        xe = float(self.get("xe"))
        coef = diferencias_divididas(xp, yp)
        pe = polinomio_newton(coef, xp, xe)

        pad = (xp.max() - xp.min()) * 0.15 or 1
        xs = np.linspace(min(xp.min(), xe) - pad, max(xp.max(), xe) + pad, 500)
        ys = polinomio_newton(coef, xp, xs)

        (ax,) = self.plot.axes(1)
        ax.plot(xs, ys, color=ACCENT2, lw=2.2, label=f"P(x) grado {len(xp)-1}")
        ax.scatter(xp, yp, color=PINK, s=70, zorder=5, label="datos")
        ax.scatter([xe], [pe], color=GOOD, s=130, marker="*", zorder=6, label=f"P({xe}) = {pe:.4f}")
        ax.vlines(xe, min(ys.min(), 0) if ys.min() < 0 else ax.get_ylim()[0], pe,
                  colors=GOOD, linestyles=":", lw=1)
        ax.set_title("Interpolación polinómica de Newton")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        self.plot.legend(ax)
        self.plot.draw()

        lines = [f"P({xe}) = {pe:.8f}", "", "Coeficientes (diferencias divididas):"]
        lines += [f"  c{i} = {c:.6f}" for i, c in enumerate(coef)]
        self.write("\n".join(lines))


# ----------------------------------------------------------- Ajuste lineal
class AjusteView(MethodView):
    title = "Ajuste lineal"
    subtitle = "Regresión por mínimos cuadrados con R² y residuos."

    def build_inputs(self):
        ctk.CTkLabel(self.side, text="Datos (edita la tabla o pega desde Excel)",
                     text_color=MUTED, font=("Segoe UI", 12)).pack(anchor="w", padx=8, pady=(6, 2))
        self.table = PointsTable(self.side, [(1, 2.2), (2, 4.1), (3, 6.3), (4, 7.8),
                                             (5, 10.4), (6, 11.9), (7, 14.2)])
        self.table.pack(fill="x", padx=8)
        self.field("xp", "Predecir y para x =", "8")

    def run(self):
        x, y = self.table.get_points()
        if len(x) != len(y) or len(x) < 2:
            raise ValueError("Se necesitan al menos 2 puntos y la misma cantidad de x e y")
        m, b = ajuste_lineal(x, y)
        xp = float(self.get("xp"))
        yp = m * xp + b
        yhat = m * x + b
        ss_res = np.sum((y - yhat) ** 2)
        ss_tot = np.sum((y - y.mean()) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot else 1.0

        xs = np.linspace(min(x.min(), xp), max(x.max(), xp), 200)
        ax1, ax2 = self.plot.axes(2)
        ax1.scatter(x, y, color=PINK, s=60, zorder=4, label="datos")
        ax1.plot(xs, m * xs + b, color=ACCENT2, lw=2.2, label=f"y = {m:.4f}x + {b:.4f}")
        ax1.vlines(x, y, yhat, colors=MUTED, lw=1, linestyles=":")
        ax1.scatter([xp], [yp], color=GOOD, s=130, marker="*", zorder=6, label=f"predicción ({xp}, {yp:.3f})")
        ax1.set_title(f"Ajuste lineal  (R² = {r2:.4f})")
        self.plot.legend(ax1)

        ax2.bar(x, y - yhat, color=[GOOD if r >= 0 else PINK for r in (y - yhat)], width=0.5)
        ax2.axhline(0, color=MUTED, lw=1)
        ax2.set_xlabel("x")
        ax2.set_ylabel("Residuo")
        ax2.set_title("Residuos")
        self.plot.draw()

        self.write(f"y = {m:.6f}·x + {b:.6f}\nPendiente  : {m:.6f}\nIntercepto : {b:.6f}\n"
                   f"R²         : {r2:.6f}\nSuma de residuos² : {ss_res:.6f}\n"
                   f"Predicción en x = {xp}: y ≈ {yp:.6f}")


# ----------------------------------------------------------- Aplicación
class App(ctk.CTk):
    def __init__(self):
        super().__init__(fg_color=BG)
        self.title("NumLab · Métodos Numéricos")
        self.geometry("1320x780")
        self.minsize(1100, 680)
        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)

        nav = ctk.CTkFrame(self, width=230, fg_color=SIDEBAR, corner_radius=0)
        nav.grid(row=0, column=0, sticky="ns")
        nav.grid_propagate(False)
        ctk.CTkLabel(nav, text="∑ NumLab", font=("Segoe UI", 26, "bold"),
                     text_color=ACCENT2).pack(anchor="w", padx=22, pady=(28, 0))
        ctk.CTkLabel(nav, text="Simulación y Cómputo", font=("Segoe UI", 12),
                     text_color=MUTED).pack(anchor="w", padx=22, pady=(0, 24))

        self.content = ctk.CTkFrame(self, fg_color="transparent")
        self.content.grid(row=0, column=1, sticky="nsew", padx=18, pady=18)
        self.content.columnconfigure(0, weight=1)
        self.content.rowconfigure(0, weight=1)

        items = [
            ("ℯˣ   Series de Taylor", TaylorView),
            ("ƒ(x)=0   Ecuaciones no lineales", EcuacionesView),
            ("∿   Interpolación de Newton", InterpolacionView),
            ("📈   Ajuste de curvas", AjusteView),
        ]
        self.views, self.buttons = {}, {}
        for label, cls in items:
            view = cls(self.content)
            view.grid(row=0, column=0, sticky="nsew")
            self.views[label] = view
            btn = ctk.CTkButton(nav, text=label, anchor="w", height=44, corner_radius=10,
                                fg_color="transparent", hover_color=CARD, text_color=TEXT,
                                font=("Segoe UI", 14), command=lambda l=label: self.show(l))
            btn.pack(fill="x", padx=14, pady=3)
            self.buttons[label] = btn

        ctk.CTkLabel(nav, text="UV Tuluá · 2026", font=("Segoe UI", 11),
                     text_color=MUTED).pack(side="bottom", pady=16)
        self.show(items[0][0])

    def show(self, name):
        self.views[name].tkraise()
        for label, btn in self.buttons.items():
            btn.configure(fg_color=ACCENT if label == name else "transparent")


if __name__ == "__main__":
    App().mainloop()