# NumLab · Métodos Numéricos

Proyecto de la asignatura **Simulación y Computación Numérica** de la Universidad del Valle, sede Tuluá. La aplicación permite cambiar los datos, resolver el problema y consultar la gráfica y los pasos del cálculo.

## Ejecutar en Windows

Abre PowerShell en la carpeta del proyecto. Necesitas Python 3.10 o superior con Tcl/Tk. Crea el entorno e instala las dependencias la primera vez.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Abre NumLab con este comando.

```powershell
.\.venv\Scripts\python.exe metodos_numericos_app.py
```

Selecciona un módulo en el menú lateral y pulsa **Calcular y graficar** después de editar los campos. En las ecuaciones puedes escribir expresiones como `x^2 - 2` o usar el teclado de la aplicación. Para interpolación y ajuste puedes introducir pares a mano o pegar dos columnas desde una hoja de cálculo. El panel **Solución** muestra el resultado, las métricas y el detalle desplazable.

## Métodos y soluciones

### 1. Serie de Taylor para la exponencial

**Problema.** Aproximar $e^{1.5}$ usando seis términos de la serie centrada en $0$.

$$
T_n(x) = \sum_{k=0}^{n-1} \frac{x^k}{k!}
$$

1. Sustituye $x=1.5$ y calcula los términos de $k=0$ a $k=5$.
2. Suma $1+1.5+1.125+0.5625+0.2109375+0.06328125$ para obtener $T_6(1.5)=4.46171875$.
3. Compara con $e^{1.5}\approx 4.48168907$. El error absoluto es $0.01997032$ y el relativo es aproximadamente $0.004456$.

En NumLab, ingresa `1.5` y selecciona `6` términos. Mueve el deslizador para comparar los errores de las sumas parciales.

### 2. Bisección

**Problema.** Encontrar la raíz positiva de $f(x)=x^2-2$ en $[1,2]$ con tolerancia $10^{-6}$.

1. Evalúa los extremos. Como $f(1)=-1$ y $f(2)=2$, hay al menos una raíz en el intervalo porque $f$ es continua.
2. Calcula el punto medio $c=(a+b)/2$. Conserva la mitad en la que la función cambia de signo.

| Paso | $a$ | $b$ | $c$ | $f(c)$ |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 2 | 1.5 | 0.25 |
| 2 | 1 | 1.5 | 1.25 | −0.4375 |
| 3 | 1.25 | 1.5 | 1.375 | −0.109375 |
| 4 | 1.375 | 1.5 | 1.4375 | 0.06640625 |

3. Continúa hasta encontrar una raíz exacta o hasta que tanto la distancia máxima del punto medio a los extremos como $|f(c)|$ sean menores o iguales a la tolerancia. Si un extremo ya es raíz, NumLab lo devuelve con cero iteraciones.

El método llega a $c\approx 1.414213657$ en 21 iteraciones. El residuo es aproximadamente $2.69\times10^{-7}$, por debajo de la tolerancia. En NumLab, selecciona **Bisección** y el ejemplo **x² − 2**.

### 3. Newton-Raphson

**Problema.** Resolver $f(x)=x^2-2$ a partir de $x_0=1.5$, con $f'(x)=2x$ y tolerancia $10^{-6}$.

$$
x_{k+1}=x_k-\frac{f(x_k)}{f'(x_k)}
$$

1. Calcula $x_1=1.5-(1.5^2-2)/(2\cdot1.5)\approx 1.416666667$.
2. Aplica la misma fórmula para obtener $x_2\approx 1.414215686$ y $x_3\approx 1.414213562$.
3. Comprueba el tamaño del paso y el residuo. NumLab acepta la solución cuando encuentra una raíz exacta o ambos valores son menores o iguales a la tolerancia. Con estos datos lo consigue en cuatro iteraciones y obtiene $x\approx 1.414213562$.

Selecciona **Newton-Raphson** y el ejemplo **x² − 2**. Puedes dejar vacía la derivada para que la aplicación la aproxime por diferencias centrales.

### 4. Interpolación de Newton

**Problema.** Construir el polinomio que pasa por $(0,1)$, $(1,3)$ y $(2,7)$. Evaluarlo en $x=1.5$.

1. Calcula las primeras diferencias divididas. Se obtiene $f[0,1]=(3-1)/(1-0)=2$ y $f[1,2]=(7-3)/(2-1)=4$.
2. Calcula $f[0,1,2]=(4-2)/(2-0)=1$. Los coeficientes de Newton son $1$, $2$ y $1$.
3. Sustituye en $P(x)=1+2(x-0)+(x-0)(x-1)$. Se obtiene $P(1.5)=4.75$.
4. Comprueba que $P(0)=1$, $P(1)=3$ y $P(2)=7$.

Limpia la tabla del módulo **Interpolación de Newton**, ingresa los tres pares y escribe `1.5` como valor a evaluar.

### 5. Ajuste lineal por mínimos cuadrados

**Problema.** Ajustar una recta a $(1,2)$, $(2,3)$ y $(3,5)$ y predecir la respuesta en $x=4$.

$$
m = \frac{\sum_i (x_i-\bar{x})(y_i-\bar{y})}{\sum_i (x_i-\bar{x})^2}
\qquad b=\bar{y}-m\bar{x}
$$

1. Calcula $\bar{x}=2$ y $\bar{y}=10/3$. Al sustituir en las fórmulas se obtiene $m=3/2$ y $b=1/3$.
2. Usa $\hat{y}=\frac{3}{2}x+\frac{1}{3}$. Para $x=4$, la predicción es $\hat{y}=19/3\approx6.333333$ y es una extrapolación.
3. Comprueba el ajuste con los residuos $1/6$, $-1/3$ y $1/6$. Su suma de cuadrados es $1/6$ y $R^2=27/28\approx0.964286$.

Limpia la tabla del módulo **Ajuste lineal** e introduce estos datos y el valor `4` para la predicción.

## Pruebas

Para verificar los casos límite de los solvers y el pegado de datos, ejecuta este comando con el entorno ya preparado.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
