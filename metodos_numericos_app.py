"""
NumLab - Métodos Numéricos (Simulación y Cómputo)
Requisitos:  pip install customtkinter matplotlib numpy
"""
import tkinter as tk
from math import isfinite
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
BG = "#F2F5FA"
SIDEBAR = "#13213A"
NAV_ACTIVE = "#263B60"
NAV_TEXT = "#D7E1F4"
CARD = "#FFFFFF"
FIELD = "#F6F8FC"
BORDER = "#D8E1ED"
ACCENT = "#2456D4"
ACCENT_HOVER = "#1D46AF"
ACCENT_LIGHT = "#EAF0FF"
TEAL = "#087F83"
ORANGE = "#BC5541"
GOOD = "#16705A"
ERROR = "#A12E35"
TEXT = "#172742"
MUTED = "#52647D"
FONT = "Segoe UI"
MONO = "Consolas"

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


# ------------------------------------------------- métodos numéricos (núcleo)
def terminos_taylor_exp(x, n):
    termino = np.ones_like(x, dtype=float) if isinstance(x, np.ndarray) else 1.0
    for k in range(n):
        yield termino
        termino = termino * (x / (k + 1))


def taylor_exp(x, n):
    return sum(terminos_taylor_exp(x, n))


def numero_finito(texto, campo):
    try:
        valor = float(texto.replace(",", "."))
    except ValueError as exc:
        raise ValueError(f"{campo}: escribe un número válido.") from exc
    if not isfinite(valor):
        raise ValueError(f"{campo}: escribe un número finito.")
    return valor


def evaluar_finito(funcion, x, nombre="f"):
    try:
        with np.errstate(all="ignore"):
            valor = float(funcion(x))
    except (ArithmeticError, TypeError, ValueError) as exc:
        raise ValueError(f"{nombre} no está definida en x = {x:.10g}.") from exc
    if not isfinite(valor):
        raise ValueError(f"{nombre} no es finita en x = {x:.10g}. Revisa su dominio.")
    return valor


def validar_tolerancia(tol):
    if not isfinite(tol) or tol <= 0:
        raise ValueError("La tolerancia debe ser un número finito mayor que cero.")


def biseccion(f, a, b, tol=1e-6, max_iter=100):
    validar_tolerancia(tol)
    if not (isfinite(a) and isfinite(b)) or a >= b:
        raise ValueError("Escribe extremos finitos con a menor que b.")
    fa = evaluar_finito(f, a)
    if fa == 0:
        return a, 0, [a]
    fb = evaluar_finito(f, b)
    if fb == 0:
        return b, 0, [b]
    if (fa < 0) == (fb < 0):
        raise ValueError("f(a) y f(b) deben tener signos opuestos.")

    hist = []
    for iteracion in range(1, max_iter + 1):
        c = a / 2 + b / 2 if a < 0 < b else a + (b - a) / 2
        fc = evaluar_finito(f, c)
        hist.append(c)
        if fc == 0 or (max(c - a, b - c) <= tol and abs(fc) <= tol):
            return c, iteracion, hist
        if c == a or c == b:
            break
        if (fa < 0) != (fc < 0):
            b = c
        else:
            a, fa = c, fc
    raise RuntimeError("Bisección no alcanzó la tolerancia. Revisa la continuidad de f en el intervalo.")


def newton_raphson(f, df, x0, tol=1e-6, max_iter=100):
    validar_tolerancia(tol)
    if not isfinite(x0):
        raise ValueError("El valor inicial debe ser finito.")
    x = x0
    hist = [x0]
    fx = evaluar_finito(f, x)
    if fx == 0:
        return x, 0, hist

    for iteracion in range(1, max_iter + 1):
        dfx = evaluar_finito(df, x, "La derivada")
        if dfx == 0:
            raise ValueError("La derivada es cero. Elige otro valor inicial o revisa la derivada.")
        x_new = x - fx / dfx
        if not isfinite(x_new):
            raise ValueError("Newton-Raphson produjo un valor fuera del rango numérico.")
        fx_new = evaluar_finito(f, x_new)
        hist.append(x_new)
        if fx_new == 0 or (abs(x_new - x) <= tol and abs(fx_new) <= tol):
            return x_new, iteracion, hist
        if x_new == x:
            break
        x, fx = x_new, fx_new
    raise RuntimeError("Newton-Raphson no alcanzó la tolerancia. Revisa el valor inicial y la derivada.")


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
    toolitems = (
        ("Home", "Restablecer la vista", "home", "home"),
        ("Pan", "Desplazar la gráfica", "move", "pan"),
        ("Zoom", "Ampliar una región", "zoom_to_rect", "zoom"),
        ("Save", "Guardar la gráfica", "filesave", "save_figure"),
    )


class PlotArea(ctk.CTkFrame):
    def __init__(self, master):
        super().__init__(master, fg_color=CARD, corner_radius=16, border_width=1, border_color=BORDER)
        header = ctk.CTkFrame(self, fg_color="transparent")
        header.pack(fill="x", padx=16, pady=(8, 0))
        ctk.CTkLabel(header, text="Visualización", font=(FONT, 16, "bold"), text_color=TEXT).pack(side="left")

        self.fig = Figure(figsize=(6.5, 3.2), dpi=100, facecolor=CARD, layout="constrained")
        self.fig.get_layout_engine().set(w_pad=0.14, h_pad=0.08, wspace=0.07)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        self.canvas.get_tk_widget().configure(bg=CARD, highlightthickness=0)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=12, pady=(4, 10))
        tb = PlotToolbar(self.canvas, header, pack_toolbar=False)
        tb.config(background=CARD)
        tb.pack(side="right")
        self.toolbar = tb

    def axes(self, n=1):
        self.fig.clear()
        axs = self.fig.subplots(1, n, squeeze=False)[0]
        for ax in axs:
            ax.set_facecolor(FIELD)
            for s in ax.spines.values():
                s.set_color(BORDER)
            ax.tick_params(colors=MUTED, labelsize=9)
            ax.grid(True, color=BORDER, alpha=0.75, linewidth=0.6)
            ax.set_axisbelow(True)
            for label in (ax.xaxis.label, ax.yaxis.label):
                label.set(color=MUTED, fontsize=9)
            ax.title.set(color=TEXT, fontsize=11, fontweight="semibold")
        return axs

    def legend(self, ax):
        ax.legend(facecolor=CARD, edgecolor=BORDER, labelcolor=TEXT, fontsize=8)

    def draw(self):
        self.toolbar.update()
        self.canvas.draw_idle()

    def clear(self):
        self.fig.clear()
        self.fig.text(0.5, 0.5, "Corrige los datos y vuelve a calcular.", ha="center", va="center", color=MUTED)
        self.draw()


# ----------------------------------------------------------- vista base
# ------------------------------------------------ entrada de funciones con teclado
class FunctionInput(ctk.CTkFrame):
    """Campo de función con vista previa en vivo, validación y teclado visual."""
    COL = {"n": "#314563", "o": "#3159A8", "v": TEAL, "f": "#4B4686", "d": ERROR}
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
        ctk.CTkLabel(self, text=label, text_color=TEXT, font=(FONT, 12, "bold"),
                     wraplength=250, justify="left").pack(anchor="w", pady=(8, 0))
        row = ctk.CTkFrame(self, fg_color="transparent")
        row.pack(fill="x", pady=(2, 0))
        self.var = tk.StringVar(value=default)
        self.entry = ctk.CTkEntry(row, textvariable=self.var, fg_color=FIELD, border_color=BORDER,
                                  height=36, text_color=TEXT, corner_radius=10,
                                  font=(MONO, 14))
        self.entry.pack(side="left", fill="x", expand=True)
        self.kb_btn = ctk.CTkButton(row, text="⌨", width=38, height=36, corner_radius=10,
                                    fg_color=ACCENT_LIGHT, text_color=ACCENT, hover_color=BORDER,
                                    command=self.toggle)
        self.kb_btn.pack(side="left", padx=(6, 0))

        self.preview = ctk.CTkLabel(self, text="", height=20, font=(FONT, 14, "bold"), text_color=TEAL,
                                    wraplength=255, justify="left")
        self.preview.pack(anchor="w", pady=(4, 0))
        self.status = ctk.CTkLabel(self, text="", height=18, font=(FONT, 11), wraplength=255, justify="left")

        self.kb = ctk.CTkFrame(self, fg_color=FIELD, corner_radius=12)
        for r, keys in enumerate(self.KEYS):
            for c, (text, ins, kind) in enumerate(keys):
                ctk.CTkButton(self.kb, text=text, width=44, height=34, corner_radius=8,
                              fg_color=self.COL[kind], hover_color=ACCENT,
                              font=(FONT, 13, "bold"), text_color="white",
                              command=lambda i=ins: self._press(i)).grid(row=r, column=c, padx=2, pady=2)
        for c in range(5):
            self.kb.columnconfigure(c, weight=1)
        ctk.CTkLabel(self.kb, text="También puedes escribir 2x, x^2 o sen(x)",
                     font=(FONT, 10), text_color=MUTED).grid(row=len(self.KEYS), column=0,
                                                                   columnspan=5, pady=(2, 6))

        self.var.trace_add("write", lambda *a: self._update())
        self._update()

    # --- acciones
    def toggle(self):
        if self.kb.winfo_ismapped():
            self.kb.pack_forget()
            self.kb_btn.configure(fg_color=ACCENT_LIGHT, text_color=ACCENT)
        else:
            self.kb.pack(fill="x", pady=(8, 0))
            self.kb_btn.configure(fg_color=ACCENT, text_color=CARD)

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
                self.status.configure(text="Si se deja vacía, se aproxima numéricamente.", text_color=MUTED)
            else:
                self.status.configure(text="Escribe una función", text_color=MUTED)
            self.status.pack(anchor="w", after=self.preview)
            return
        ok, msg = check_expr(expr)
        try:
            self.preview.configure(text=self.prefix + pretty(expr))
        except Exception:
            self.preview.configure(text="")
        if ok:
            self.status.pack_forget()
        else:
            self.status.configure(text=msg, text_color=ERROR)
            self.status.pack(anchor="w", after=self.preview)

    def get(self):
        return self.var.get()

    def set(self, text):
        self.var.set(text)


# ------------------------------------------------ tabla de puntos
class PointsTable(ctk.CTkFrame):
    def __init__(self, master, points):
        super().__init__(master, fg_color=FIELD, corner_radius=12)
        head = ctk.CTkFrame(self, fg_color="transparent")
        head.pack(fill="x", padx=10, pady=(6, 0))
        for t in ("x", "y"):
            ctk.CTkLabel(head, text=t, width=86, text_color=TEAL,
                         font=(FONT, 13, "bold")).pack(side="left", padx=3)
        self.body = ctk.CTkFrame(self, fg_color="transparent")
        self.body.pack(fill="x", padx=10)
        self.rows = []
        for x, y in points:
            self.add_row(str(x), str(y))
        bar = ctk.CTkFrame(self, fg_color="transparent")
        bar.pack(fill="x", padx=8, pady=8)
        for text, cmd in (("+ Punto", self.add_row), ("Pegar", self.paste), ("Limpiar", self.clear)):
            ctk.CTkButton(bar, text=text, width=64, height=28, corner_radius=7, fg_color=ACCENT_LIGHT,
                          hover_color=BORDER, text_color=ACCENT, font=(FONT, 11, "bold"),
                          command=cmd).pack(side="left", fill="x", expand=True, padx=2)
        self.feedback = ctk.CTkLabel(self, text="", text_color=ERROR, font=(FONT, 11),
                                     wraplength=222, justify="left")

    def add_row(self, x="", y=""):
        fr = ctk.CTkFrame(self.body, fg_color="transparent")
        fr.pack(fill="x", pady=2)
        ex = ctk.CTkEntry(fr, width=86, height=29, fg_color=CARD, border_color=BORDER, text_color=TEXT)
        ey = ctk.CTkEntry(fr, width=86, height=29, fg_color=CARD, border_color=BORDER, text_color=TEXT)
        ex.insert(0, x)
        ey.insert(0, y)
        rec = {"frame": fr, "x": ex, "y": ey}
        rm = ctk.CTkButton(fr, text="×", width=28, height=29, fg_color="transparent",
                           hover_color=BORDER, text_color=MUTED, command=lambda: self.remove(rec))
        ex.pack(side="left", padx=3)
        ey.pack(side="left", padx=3)
        rm.pack(side="left")
        self.rows.append(rec)

    def remove(self, rec):
        rec["frame"].destroy()
        self.rows.remove(rec)

    def clear(self):
        self.feedback.pack_forget()
        for rec in list(self.rows):
            self.remove(rec)
        self.add_row()

    def paste(self):
        try:
            pts = self.clipboard_points(self.clipboard_get())
        except tk.TclError:
            self.feedback.configure(text="Copia dos columnas y vuelve a pulsar Pegar.")
        except ValueError as exc:
            self.feedback.configure(text=str(exc))
        else:
            self.feedback.pack_forget()
            for rec in list(self.rows):
                self.remove(rec)
            for x, y in pts:
                self.add_row(x, y)
            return
        self.feedback.pack(anchor="w", padx=10, pady=(0, 6))

    @staticmethod
    def clipboard_points(text):
        pts = []
        for number, line in enumerate(text.splitlines(), 1):
            if not line.strip():
                continue
            line = line.strip(" ")
            if "\t" in line or ";" in line:
                parts = re.split(r"[\t;]", line)
            elif len(line.split()) > 1 and not re.search(r",\s|\s,", line):
                parts = line.split()
            else:
                parts = line.split(",")
            if len(parts) < 2:
                raise ValueError(f"Falta la segunda coordenada en la fila pegada {number}.")
            x, y = (part.strip() for part in parts[:2])
            if not pts and (x.lower(), y.lower()) == ("x", "y"):
                continue
            numero_finito(x, f"x en la fila pegada {number}")
            numero_finito(y, f"y en la fila pegada {number}")
            pts.append((x, y))
        if not pts:
            raise ValueError("Copia al menos una fila con valores de x e y.")
        return pts

    def get_points(self):
        xs, ys = [], []
        for fila, rec in enumerate(self.rows, 1):
            sx = rec["x"].get().strip()
            sy = rec["y"].get().strip()
            if not sx and not sy:
                continue
            if not sx or not sy:
                raise ValueError(f"Completa las dos coordenadas de la fila {fila}.")
            xs.append(numero_finito(sx, f"x en la fila {fila}"))
            ys.append(numero_finito(sy, f"y en la fila {fila}"))
        return np.array(xs), np.array(ys)


class MethodView(ctk.CTkFrame):
    title = ""
    subtitle = ""

    def __init__(self, master):
        super().__init__(master, fg_color="transparent")
        self.columnconfigure(1, weight=1)
        self.rowconfigure(1, weight=1)

        heading = ctk.CTkFrame(self, fg_color="transparent")
        heading.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 16))
        ctk.CTkLabel(heading, text=self.title, font=(FONT, 29, "bold"), text_color=TEXT).pack(anchor="w")
        ctk.CTkLabel(heading, text=self.subtitle, font=(FONT, 13), text_color=MUTED,
                     justify="left", wraplength=710).pack(anchor="w")

        left = ctk.CTkFrame(self, width=300, fg_color=CARD, corner_radius=16,
                            border_width=1, border_color=BORDER)
        left.grid(row=1, column=0, sticky="ns", padx=(0, 16))
        left.pack_propagate(False)
        ctk.CTkLabel(left, text="Datos de entrada", font=(FONT, 16, "bold"), text_color=TEXT).pack(
            anchor="w", padx=16, pady=(12, 4))
        ctk.CTkFrame(left, height=1, fg_color=BORDER).pack(fill="x", padx=16)

        footer = ctk.CTkFrame(left, fg_color="transparent")
        footer.pack(side="bottom", fill="x", padx=16, pady=(8, 14))
        self.error = ctk.CTkLabel(footer, text="", font=(FONT, 12), text_color=ERROR, wraplength=265,
                                  justify="left", anchor="w")
        ctk.CTkButton(footer, text="Calcular y graficar", height=40, fg_color=ACCENT,
                      hover_color=ACCENT_HOVER, font=(FONT, 13, "bold"),
                      corner_radius=9, command=self._safe_run).pack(side="bottom", fill="x")
        self.side = ctk.CTkScrollableFrame(left, fg_color="transparent",
                                           scrollbar_button_color=BORDER, scrollbar_button_hover_color=MUTED)
        self.side.pack(fill="both", expand=True, padx=(10, 8), pady=(4, 0))

        self.entries = {}
        self.field_labels = {}
        self.build_inputs()

        right = ctk.CTkFrame(self, fg_color="transparent")
        right.grid(row=1, column=1, sticky="nsew")
        right.columnconfigure(0, weight=1)
        right.rowconfigure(0, weight=3, minsize=200)
        right.rowconfigure(1, weight=2, minsize=192)
        self.plot = PlotArea(right)
        self.plot.grid(row=0, column=0, sticky="nsew")

        solution = ctk.CTkFrame(right, fg_color=CARD, corner_radius=16, border_width=1, border_color=BORDER)
        solution.grid(row=1, column=0, sticky="nsew", pady=(12, 0))
        solution.pack_propagate(False)
        ctk.CTkLabel(solution, text="Solución", font=(FONT, 13, "bold"), text_color=MUTED, height=20).pack(
            anchor="w", padx=16, pady=(9, 0))
        self.result = ctk.CTkLabel(solution, text="", font=(FONT, 23, "bold"), text_color=ACCENT, height=30)
        self.result.pack(anchor="w", padx=16)
        self.metrics = ctk.CTkFrame(solution, fg_color="transparent")
        self.metric_labels = []
        for column in range(3):
            self.metrics.columnconfigure(column, weight=1, uniform="metric")
            metric = ctk.CTkFrame(self.metrics, fg_color=ACCENT_LIGHT, corner_radius=8)
            metric.grid(row=0, column=column, sticky="ew", padx=3)
            name = ctk.CTkLabel(metric, text="", text_color=MUTED, font=(FONT, 11), height=17)
            value = ctk.CTkLabel(metric, text="", text_color=TEXT, font=(MONO, 14, "bold"), height=19)
            name.pack(anchor="w", padx=9, pady=(3, 0))
            value.pack(anchor="w", padx=9, pady=(0, 4))
            self.metric_labels.append((name, value))

        self.out = ctk.CTkTextbox(solution, height=70, fg_color=FIELD, border_spacing=7, corner_radius=8,
                                  font=(MONO, 12), text_color=TEXT, state="disabled", wrap="none",
                                  scrollbar_button_color=BORDER, scrollbar_button_hover_color=MUTED)
        self.out.pack(fill="both", expand=True, padx=16, pady=(7, 12))

    def field(self, key, label, default, parent=None):
        if parent is None:
            parent = self.side
        ctk.CTkLabel(parent, text=label, text_color=TEXT, height=21,
                     font=(FONT, 12, "bold")).pack(anchor="w", padx=7, pady=(8, 0))
        entry = ctk.CTkEntry(parent, fg_color=FIELD, border_color=BORDER, height=34,
                             text_color=TEXT, font=(MONO, 13), corner_radius=8)
        entry.insert(0, default)
        entry.pack(fill="x", padx=7, pady=(1, 0))
        entry.bind("<Return>", lambda event: self._safe_run())
        self.entries[key] = entry
        self.field_labels[key] = label

    def func_field(self, key, label, default, prefix="f(x) = ", optional=False, parent=None):
        entry = FunctionInput(self.side if parent is None else parent, label, default, prefix, optional)
        entry.pack(fill="x", padx=7)
        entry.entry.bind("<Return>", lambda event: self._safe_run())
        self.entries[key] = entry

    def set_value(self, key, text):
        entry = self.entries[key]
        if isinstance(entry, FunctionInput):
            entry.set(text)
        else:
            entry.delete(0, "end")
            entry.insert(0, text)

    def get(self, key):
        return self.entries[key].get().strip()

    def number(self, key):
        return numero_finito(self.get(key), self.field_labels[key])

    def write_details(self, text):
        self.out.configure(state="normal")
        self.out.delete("1.0", "end")
        self.out.insert("1.0", text)
        self.out.configure(state="disabled")
        self.out.yview_moveto(0)

    def write(self, result, metrics, details):
        self.result.configure(text=result, text_color=ACCENT)
        for (name_label, value_label), (name, value) in zip(self.metric_labels, metrics):
            name_label.configure(text=name)
            value_label.configure(text=value)
        self.metrics.pack(fill="x", padx=13, pady=(5, 0), before=self.out)
        self.write_details(details)

    def _safe_run(self):
        self.error.pack_forget()
        try:
            self.run()
        except (ArithmeticError, TypeError, ValueError, RuntimeError) as exc:
            self.error.configure(text=str(exc))
            self.error.pack(fill="x", pady=(0, 8))
            self.result.configure(text="Cálculo pendiente", text_color=TEXT)
            self.metrics.pack_forget()
            self.write_details("")
            self.plot.clear()

    def build_inputs(self):
        raise NotImplementedError

    def run(self):
        raise NotImplementedError


# ----------------------------------------------------------- Taylor
class TaylorView(MethodView):
    title = "Series de Taylor"
    subtitle = "Aproxima la función exponencial alrededor de x = 0 y observa cómo cambia el error."

    def build_inputs(self):
        self.field("x", "Valor de x", "1.5")
        row = ctk.CTkFrame(self.side, fg_color="transparent")
        row.pack(fill="x", padx=7, pady=(12, 1))
        ctk.CTkLabel(row, text="Número de términos", text_color=TEXT, font=(FONT, 12, "bold")).pack(side="left")
        self.n_label = ctk.CTkLabel(row, text="6", width=38, height=24, corner_radius=7,
                                    fg_color=ACCENT_LIGHT, font=(MONO, 13, "bold"), text_color=ACCENT)
        self.n_label.pack(side="right")
        self.n_slider = ctk.CTkSlider(self.side, from_=1, to=20, number_of_steps=19,
                                     fg_color=BORDER, progress_color=ACCENT, button_color=ACCENT,
                                     button_hover_color=ACCENT_HOVER, command=self._n_changed)
        self.n_slider.set(6)
        self.n_slider.pack(fill="x", padx=7, pady=(4, 0))
        limits = ctk.CTkFrame(self.side, fg_color="transparent")
        limits.pack(fill="x", padx=7)
        ctk.CTkLabel(limits, text="1", font=(FONT, 11), text_color=MUTED).pack(side="left")
        ctk.CTkLabel(limits, text="20", font=(FONT, 11), text_color=MUTED).pack(side="right")

    def _n_changed(self, value):
        self.n_label.configure(text=str(round(value)))
        self._safe_run()

    def run(self):
        x = self.number("x")
        n = round(self.n_slider.get())
        terminos = list(terminos_taylor_exp(x, 20))
        sumas = np.cumsum(terminos)
        approx = sumas[n - 1]
        pad = max(2.0, abs(x) * 0.2)
        xs = np.linspace(min(0, x) - pad, max(0, x) + pad, 400)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            real = np.exp(x)
            curva = np.exp(xs)
            errores = np.abs(sumas - real)
            relativo = errores[n - 1] / real
        if not (np.isfinite(errores).all() and isfinite(relativo) and np.isfinite(curva).all()):
            raise ValueError("El cálculo o la gráfica exceden el rango numérico. Usa un valor de x más cercano a 0.")

        ax1, ax2 = self.plot.axes(2)
        ax1.plot(xs, curva, color=TEAL, lw=2.2, label="eˣ")
        ax1.plot(xs, taylor_exp(xs, n), color=ACCENT, lw=2, ls="--", label=f"Taylor ({n} términos)")
        ax1.scatter([x], [approx], color=ORANGE, s=42, zorder=5)
        ax1.set(title="Función y aproximación", xlabel="x", ylabel="y")
        self.plot.legend(ax1)

        ks = np.arange(1, len(errores) + 1)
        ax2.plot(ks, errores, "o-", color=ACCENT, lw=1.5, ms=3)
        ax2.scatter([n], [errores[n - 1]], color=ORANGE, s=40, zorder=5)
        ax2.set(yscale="symlog", xlabel="Términos", ylabel="Error absoluto", title="Error de aproximación")
        ax2.set_ylim(bottom=0)
        self.plot.draw()

        lines = ["Término k = x^k/k!. La aproximación es la suma desde k = 0 hasta n − 1.",
                 "", f"{'k':>3}  {'Término':>15}  {'Suma parcial':>15}"]
        lines.extend(f"{k:>3}  {term:>15.8g}  {suma:>15.8g}"
                     for k, (term, suma) in enumerate(zip(terminos[:n], sumas[:n])))
        self.write(f"e^{x:.8g} ≈ {approx:.10g}",
                   (("Valor de referencia", f"{real:.10g}"), ("Error absoluto", f"{errores[n - 1]:.3e}"),
                    ("Error relativo", f"{relativo:.3e}")),
                   "\n".join(lines))


# ----------------------------------------------------------- Ecuaciones no lineales
class EcuacionesView(MethodView):
    title = "Ecuaciones no lineales"
    subtitle = "Encuentra una raíz de f(x) = 0 y sigue el residuo en cada iteración."
    presets = {
        "x³ − x − 2": ("x^3 - x - 2", "3x^2 - 1", "1", "2", "1.5"),
        "cos(x) − x": ("cos(x) - x", "-sin(x) - 1", "0", "1", "0.5"),
        "eˣ − 3x": ("exp(x) - 3x", "exp(x) - 3", "0", "1", "0.5"),
        "x² − 2": ("x^2 - 2", "2x", "1", "2", "1.5"),
        "sin(x) − x/2": ("sin(x) - x/2", "cos(x) - 0.5", "1.5", "2.5", "2"),
    }

    def build_inputs(self):
        ctk.CTkLabel(self.side, text="Método", text_color=TEXT, font=(FONT, 12, "bold")).pack(anchor="w", padx=7)
        self.method = ctk.CTkSegmentedButton(
            self.side, values=["Bisección", "Newton-Raphson"], fg_color=FIELD, text_color=TEXT,
            selected_color=ACCENT_LIGHT, selected_hover_color=BORDER, unselected_color=FIELD,
            unselected_hover_color=BORDER, font=(FONT, 12, "bold"), command=self.change_method)
        self.method.set("Bisección")
        self.method.pack(fill="x", padx=7)

        ctk.CTkLabel(self.side, text="Ejemplo", text_color=TEXT, font=(FONT, 12, "bold")).pack(
            anchor="w", padx=7, pady=(7, 0))
        menu = ctk.CTkOptionMenu(self.side, values=list(self.presets), command=self.apply_preset,
                                 fg_color=FIELD, button_color=ACCENT, button_hover_color=ACCENT_HOVER,
                                 text_color=TEXT, dropdown_fg_color=CARD, dropdown_text_color=TEXT,
                                 dropdown_hover_color=ACCENT_LIGHT, font=(FONT, 13), height=32)
        menu.set(next(iter(self.presets)))
        menu.pack(fill="x", padx=7)
        self.func_field("f", "Función f(x)", "x^3 - x - 2")

        controls = ctk.CTkFrame(self.side, fg_color="transparent")
        controls.pack(fill="x")
        self.interval_fields = ctk.CTkFrame(controls, fg_color="transparent")
        for column, (key, label, default) in enumerate((("a", "Extremo a", "1"), ("b", "Extremo b", "2"))):
            self.interval_fields.columnconfigure(column, weight=1, uniform="endpoints")
            cell = ctk.CTkFrame(self.interval_fields, fg_color="transparent")
            cell.grid(row=0, column=column, sticky="ew")
            self.field(key, label, default, parent=cell)
        self.newton_fields = ctk.CTkFrame(controls, fg_color="transparent")
        self.field("x0", "Valor inicial x₀", "1.5", parent=self.newton_fields)
        self.func_field("df", "Derivada f′(x) (opcional)", "", prefix="f′(x) = ", optional=True,
                        parent=self.newton_fields)
        self.interval_fields.pack(fill="x")
        self.field("tol", "Tolerancia", "1e-6")

    def apply_preset(self, name):
        for key, value in zip(("f", "df", "a", "b", "x0"), self.presets[name]):
            self.set_value(key, value)
        self._safe_run()

    def change_method(self, method):
        if method == "Newton-Raphson":
            self.interval_fields.pack_forget()
            self.newton_fields.pack(fill="x")
        else:
            self.newton_fields.pack_forget()
            self.interval_fields.pack(fill="x")
        self._safe_run()

    def run(self):
        f = make_func(self.get("f"))
        tol = self.number("tol")
        usa_newton = self.method.get() == "Newton-Raphson"

        if usa_newton:
            if self.get("df"):
                df = make_func(self.get("df"))
                derivada = f"Se usa f′(x) = {pretty(self.get('df'))}."
            else:
                def df(x):
                    h = 1e-6 * max(1.0, abs(x))
                    return (f(x + h) - f(x - h)) / (2 * h)

                derivada = "Derivada aproximada por diferencias centrales."
            raiz, it, hist = newton_raphson(f, df, self.number("x0"), tol)
            lo, hi = min(hist), max(hist)
            procedimiento = f"x siguiente = x − f(x)/f′(x). {derivada}"
        else:
            lo, hi = self.number("a"), self.number("b")
            raiz, it, hist = biseccion(f, lo, hi, tol)
            procedimiento = "c = (a + b)/2. Se conserva la mitad con cambio de signo."
        inicio = 0 if usa_newton or it == 0 else 1
        pasos = range(inicio, inicio + len(hist))
        fvals = [evaluar_finito(f, x) for x in hist]
        pad = max((hi / 2 - lo / 2) * 0.35, 0.5)
        xs = np.linspace(lo - pad, hi + pad, 500)
        with np.errstate(all="ignore"):
            ys = f(xs)
        ys = np.where(np.isfinite(ys), ys, np.nan)

        ax1, ax2 = self.plot.axes(2)
        ax1.plot(xs, ys, color=TEAL, lw=2, label="f(x)")
        ax1.axhline(0, color=MUTED, lw=1)
        if usa_newton:
            for k in range(min(len(hist) - 1, 6)):
                ax1.plot([hist[k], hist[k]], [0, fvals[k]], ":", color=MUTED, lw=1)
                ax1.plot([hist[k], hist[k + 1]], [fvals[k], 0], "--", color=ORANGE, lw=1.1)
        ax1.scatter(hist, fvals, color=ACCENT, s=24, zorder=4, label="Iteraciones")
        ax1.scatter([raiz], [fvals[-1]], color=ORANGE, s=90, marker="*", zorder=6, label="Raíz")
        ax1.set(title="Función y raíz", xlabel="x", ylabel="f(x)")
        self.plot.legend(ax1)

        ax2.plot(pasos, np.abs(fvals), "o-", color=ACCENT, lw=1.5, ms=3)
        ax2.set(yscale="symlog", xlabel="Iteración", ylabel="|f(xₖ)|", title="Convergencia del residuo")
        ax2.set_ylim(bottom=0)
        self.plot.draw()

        lines = [procedimiento, f"f(x) = {pretty(self.get('f'))}", "",
                 f"{'k':>3}  {'xₖ':>16}  {'f(xₖ)':>14}"]
        lines.extend(f"{k:>3}  {x:>16.9g}  {fx:>14.5e}" for k, x, fx in zip(pasos, hist, fvals))
        self.write(f"Raíz  x ≈ {raiz:.10g}",
                   (("Iteraciones", str(it)), ("Residuo |f(x)|", f"{abs(fvals[-1]):.3e}"),
                    ("Tolerancia", f"{tol:.2e}")), "\n".join(lines))


# ----------------------------------------------------------- Interpolación
class InterpolacionView(MethodView):
    title = "Interpolación de Newton"
    subtitle = "Construye un polinomio por diferencias divididas a partir de puntos con valores de x distintos."

    def build_inputs(self):
        ctk.CTkLabel(self.side, text="Puntos de interpolación", text_color=TEXT, font=(FONT, 12, "bold")).pack(
            anchor="w", padx=7, pady=(3, 2))
        self.table = PointsTable(self.side, [(1, 2.1), (2, 3.9), (3, 9.2), (4, 15.8), (5, 26.1)])
        self.table.pack(fill="x", padx=7)
        self.field("xe", "Valor de x a evaluar", "2.5")

    def run(self):
        xp, yp = self.table.get_points()
        if len(xp) < 2:
            raise ValueError("Agrega al menos dos puntos.")
        if len(set(xp)) != len(xp):
            raise ValueError("Los valores de x no pueden repetirse.")
        xe = self.number("xe")
        minimo, maximo = xp.min(), xp.max()
        pad = (maximo - minimo) * 0.15
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            coef = diferencias_divididas(xp, yp)
            pe = polinomio_newton(coef, xp, xe)
            xs = np.linspace(min(minimo, xe) - pad, max(maximo, xe) + pad, 400)
            ys = polinomio_newton(coef, xp, xs)
        tipo = "Interpolación" if minimo <= xe <= maximo else "Extrapolación"

        (ax,) = self.plot.axes()
        ax.plot(xs, ys, color=ACCENT, lw=2.2, label="P(x)")
        ax.scatter(xp, yp, color=TEAL, s=44, zorder=5, label="Datos")
        ax.scatter([xe], [pe], color=ORANGE, s=100, marker="*", zorder=6, label=tipo)
        ax.axvline(xe, color=ORANGE, ls=":", lw=1)
        ax.set(title="Polinomio interpolante", xlabel="x", ylabel="y")
        self.plot.legend(ax)
        self.plot.draw()

        lines = ["Cada cₖ es la diferencia dividida f[x₀, …, xₖ].",
                 "P(x) = c₀ + c₁(x − x₀) + c₂(x − x₀)(x − x₁) + …", "",
                 f"{'k':>3}  {'xₖ':>14}  {'cₖ':>14}"]
        lines.extend(f"{k:>3}  {x:>14.7g}  {c:>14.7g}" for k, (x, c) in enumerate(zip(xp, coef)))
        self.write(f"P({xe:.8g}) = {pe:.10g}",
                   (("Puntos", str(len(xp))), ("Grado máximo", str(len(xp) - 1)), ("Evaluación", tipo)),
                   "\n".join(lines))


# ----------------------------------------------------------- Ajuste lineal
class AjusteView(MethodView):
    title = "Ajuste lineal"
    subtitle = "Ajusta una recta por mínimos cuadrados y compara la predicción con los datos observados."

    def build_inputs(self):
        ctk.CTkLabel(self.side, text="Datos observados", text_color=TEXT, font=(FONT, 12, "bold")).pack(
            anchor="w", padx=7, pady=(3, 2))
        self.table = PointsTable(self.side, [(1, 2.2), (2, 4.1), (3, 6.3), (4, 7.8),
                                             (5, 10.4), (6, 11.9), (7, 14.2)])
        self.table.pack(fill="x", padx=7)
        self.field("xp", "Valor de x para predecir", "8")

    def run(self):
        x, y = self.table.get_points()
        if len(x) < 2:
            raise ValueError("Agrega al menos dos puntos.")
        xp = self.number("xp")
        minimo, maximo = x.min(), x.max()
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            m, b = ajuste_lineal(x, y)
            yp = m * xp + b
            yhat = m * x + b
            residuos = y - yhat
            ss_res = np.sum(residuos ** 2)
            ss_tot = np.sum((y - y.mean()) ** 2)
            r2 = 1 - ss_res / ss_tot if ss_tot else 1.0
            xs = np.linspace(min(minimo, xp), max(maximo, xp), 200)
            ys = m * xs + b

        ax1, ax2 = self.plot.axes(2)
        ax1.scatter(x, y, color=TEAL, s=35, zorder=4, label="Datos")
        ax1.plot(xs, ys, color=ACCENT, lw=2.2, label="Recta ajustada")
        ax1.vlines(x, y, yhat, colors=MUTED, lw=1, linestyles=":")
        ax1.scatter([xp], [yp], color=ORANGE, s=90, marker="*", zorder=6, label="Predicción")
        ax1.set(title="Recta de mínimos cuadrados", xlabel="x", ylabel="y")
        self.plot.legend(ax1)

        ax2.vlines(x, 0, residuos, colors=TEAL, lw=1.5)
        ax2.scatter(x, residuos, color=TEAL, s=23, zorder=4)
        ax2.axhline(0, color=MUTED, lw=1)
        ax2.set(title="Residuos del ajuste", xlabel="x", ylabel="y − ŷ")
        self.plot.draw()

        note = " (extrapolación)" if xp < minimo or xp > maximo else ""
        lines = [f"Para x = {xp:.8g} se obtiene ŷ ≈ {yp:.10g}{note}.",
                 f"Suma de residuos al cuadrado = {ss_res:.6g}.", "",
                 f"{'x':>12}  {'y':>12}  {'ŷ':>12}  {'Residuo':>12}"]
        lines.extend(f"{xi:>12.6g}  {yi:>12.6g}  {ajuste:>12.6g}  {res:>12.6g}"
                     for xi, yi, ajuste, res in zip(x, y, yhat, residuos))
        self.write(f"ŷ = {m:.7g}x {'−' if b < 0 else '+'} {abs(b):.7g}",
                   (("R²", f"{r2:.6f}"), ("Predicción ŷ", f"{yp:.8g}"),
                    ("Suma de residuos²", f"{ss_res:.5g}")), "\n".join(lines))


# ----------------------------------------------------------- Aplicación
class App(ctk.CTk):
    def __init__(self):
        super().__init__(fg_color=BG)
        self.title("NumLab · Métodos Numéricos")
        screen_width, screen_height = self.winfo_screenwidth(), self.winfo_screenheight()
        width = min(1320, screen_width - 52)
        height = min(800, screen_height - 100)
        self.minsize(1040, 640)
        self.geometry(f"{width}x{height}+{max(0, (screen_width - width) // 2)}"
                      f"+{max(0, (screen_height - height) // 2 - 20)}")
        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)

        nav = ctk.CTkFrame(self, width=206, fg_color=SIDEBAR, corner_radius=0)
        nav.grid(row=0, column=0, sticky="nsew")
        nav.pack_propagate(False)
        brand = ctk.CTkFrame(nav, fg_color="transparent")
        brand.pack(fill="x", padx=17, pady=(24, 7))
        ctk.CTkLabel(brand, text="∑", width=34, height=34, corner_radius=8, fg_color=ACCENT,
                     font=(FONT, 23, "bold"), text_color=CARD).pack(side="left")
        ctk.CTkLabel(brand, text="NumLab", font=(FONT, 23, "bold"), text_color=CARD).pack(side="left", padx=(8, 0))
        ctk.CTkLabel(nav, text="Simulación y\nComputación Numérica", font=(FONT, 12),
                     text_color=NAV_TEXT, justify="left").pack(anchor="w", padx=18, pady=(0, 16))
        ctk.CTkFrame(nav, height=1, fg_color=NAV_ACTIVE).pack(fill="x", padx=17, pady=(0, 12))

        self.content = ctk.CTkFrame(self, fg_color="transparent")
        self.content.grid(row=0, column=1, sticky="nsew", padx=22, pady=(17, 18))
        self.content.columnconfigure(0, weight=1)
        self.content.rowconfigure(0, weight=1)

        items = [
            ("Series de Taylor", TaylorView),
            ("Ecuaciones no lineales", EcuacionesView),
            ("Interpolación de Newton", InterpolacionView),
            ("Ajuste lineal", AjusteView),
        ]
        self.views, self.buttons = {}, {}
        for label, cls in items:
            view = cls(self.content)
            view.grid(row=0, column=0, sticky="nsew")
            self.views[label] = view
            btn = ctk.CTkButton(nav, text=label, anchor="w", height=41, corner_radius=8, border_spacing=10,
                                 fg_color="transparent", hover_color=NAV_ACTIVE, text_color=NAV_TEXT,
                                 font=(FONT, 13, "bold"), command=lambda l=label: self.show(l))
            btn.pack(fill="x", padx=11, pady=2)
            self.buttons[label] = btn

        ctk.CTkLabel(nav, text="Universidad del Valle · Tuluá", font=(FONT, 11),
                     text_color=NAV_TEXT).pack(side="bottom", anchor="w", padx=17, pady=16)
        self.show(items[0][0])

    def show(self, name):
        view = self.views[name]
        view.tkraise()
        for label, btn in self.buttons.items():
            active = label == name
            btn.configure(fg_color=NAV_ACTIVE if active else "transparent", text_color=CARD if active else NAV_TEXT)
        if not view.result.cget("text"):
            view._safe_run()


if __name__ == "__main__":
    App().mainloop()
