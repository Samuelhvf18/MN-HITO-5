"""Práctica H5. Ejecutar: python resolver_h5.py
Dependencias: numpy, scipy, matplotlib. El menú permite elegir uno de seis bloques.
Las gráficas se abren en pantalla y las tablas CSV se escriben en resultados_h5/.
"""
from dataclasses import dataclass
from pathlib import Path
from math import ceil, pi
import csv

import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import solve_banded


@dataclass
class Resultado:
    ejercicio: int
    x: np.ndarray
    t: np.ndarray
    u: np.ndarray
    exacta: np.ndarray

    @property
    def error(self):
        return np.abs(self.u - self.exacta)


def exacta(e, x, t):
    if e in (24, 25, 26, 27):
        return np.exp(-t) * np.sin(pi * x)
    if e in (30, 31):
        return np.exp(-pi**2 * t) * np.sin(pi*x) + x*(1-x)
    if e in (34, 35):
        return np.exp(-t) * np.cos(x)
    if e in (39, 40):
        return np.sin(pi*x) * np.cos(pi*t)
    if e in (41, 42):
        return np.exp(-t) * np.sin(x)
    return np.sin(2*pi*x) * (np.sin(2*pi*t) + np.cos(2*pi*t))


def resolver(e, n):
    calor = e < 39
    aislado = e in (34, 35)
    forzada = e in (41, 42)
    velocidad = e in (43, 44)
    longitud = pi if aislado or forzada else 1.
    final = .2 if aislado else .1 if e in (30, 31) else 1.
    h = longitud / n
    alfa = 1/pi**2 if e in (24, 25, 26, 27) else 1.
    pasos_dados = {24: 5, 26: 5, 30: 5, 34: 4, 39: 4, 41: 5, 43: 4}
    if e in pasos_dados:
        pasos = pasos_dados[e]
    elif calor:
        # Aproximadamente la mitad del crítico explícito.
        pasos = ceil(final / (h*h / (4*alfa)) - 1e-10)
    elif e == 42:
        pasos = n  # 10 o 20, según la consigna.
    else:
        pasos = 2*n  # Courant 0.5.
    k = final / pasos
    x = np.linspace(0, longitud, n+1)
    t = np.linspace(0, final, pasos+1)
    u = np.zeros((pasos+1, n+1))
    u[0] = exacta(e, x, 0.)
    if not aislado:
        u[0, [0, -1]] = 0.
    interior = slice(1, -1)

    if calor:
        r = alfa*k / h**2
        if e in (26, 27):
            # Tres diagonales del sistema de Euler hacia atrás.
            bandas = np.zeros((3, n-1))
            bandas[0, 1:] = -r
            bandas[1] = 1+2*r
            bandas[2, :-1] = -r
            for j in range(pasos):
                u[j+1, interior] = solve_banded((1, 1), bandas, u[j, interior])
        else:
            if r > .5 + 1e-12:
                raise ValueError("Paso de calor inestable")
            fuente = 2. if e in (30, 31) else 0.
            for j in range(pasos):
                v = u[j]
                u[j+1, interior] = v[interior] + r*np.diff(v, 2) + k*fuente
                if aislado:
                    u[j+1, 0] = v[0] + 2*r*(v[1]-v[0])
                    u[j+1, -1] = v[-1] + 2*r*(v[-2]-v[-1])
    else:
        c = k/h
        if c > 1 + 1e-12:
            raise ValueError("Paso de onda inestable")
        xi = x[interior]
        g = np.zeros_like(xi)
        if forzada:
            g = -np.sin(xi)
        elif velocidad:
            g = 2*pi*np.sin(2*pi*xi)

        def fuerza(tiempo):
            return 2*np.exp(-tiempo)*np.sin(xi) if forzada else 0.

        # Taylor incorpora la velocidad y la aceleración iniciales.
        u[1, interior] = u[0, interior] + k*g + .5*(c*c*np.diff(u[0], 2) + k*k*fuerza(0.))
        for j in range(1, pasos):
            u[j+1, interior] = (2*u[j, interior] - u[j-1, interior]
                                + c*c*np.diff(u[j], 2) + k*k*fuerza(t[j]))
    return Resultado(e, x, t, u, exacta(e, x[None, :], t[:, None]))


MALLAS = {24: [4], 25: [10, 20, 50], 26: [4], 27: [10, 20, 50],
          30: [4], 31: [20, 50], 34: [4], 35: [30], 39: [4], 40: [10, 20, 50],
          41: [5], 42: [10, 20], 43: [4], 44: [10, 20]}

BLOQUES = {
    "1": ("Calor con extremos a cero", (24, 25, 26, 27)),
    "2": ("Calor con fuente constante", (30, 31)),
    "3": ("Calor con extremos aislados", (34, 35)),
    "4": ("Cuerda con velocidad inicial cero", (39, 40)),
    "5": ("Cuerda con fuerza externa", (41, 42)),
    "6": ("Cuerda con velocidad inicial distinta de cero", (43, 44)),
}

TIEMPOS_PERFILES = {
    24: (.4, 1.), 25: (None, 1.), 26: (.4, 1.), 27: (None, 1.),
    30: (.04, .1), 31: (None, .1), 34: (.1, .2), 35: (None, .2),
    39: (.25, .75), 40: (.5, 1.), 41: (.4, 1.), 42: (.5, 1.),
    43: (.25, .75), 44: (.25, .75),
}


def guardar_tabla(z, carpeta):
    n = len(z.x)-1
    with (carpeta / f"ej{z.ejercicio}_N{n}.csv").open("w", newline="", encoding="utf-8") as f:
        escritor = csv.writer(f)
        escritor.writerow(["t", "x", "numerica", "exacta", "error_absoluto"])
        for j, t in enumerate(z.t):
            escritor.writerows(zip(np.repeat(t, n+1), z.x, z.u[j], z.exacta[j], z.error[j]))


def perfiles(e, resultados):
    fig, ejes = plt.subplots(1, 2, figsize=(9.1, 3.1), constrained_layout=True)
    fig.canvas.manager.set_window_title(f"Ejercicio {e}")
    fig.suptitle(f"Ejercicio {e} · Solución numérica y exacta")
    colores = ["#006b78", "#bc521e", "#534792"]
    for ax, tiempo in zip(ejes, TIEMPOS_PERFILES[e]):
        if tiempo is None:
            # Comparar también la evolución entre el inicio y el final.
            punto = 0. if e == 35 else .5
            tf = resultados[0].t[-1]
            tiempos_finos = np.linspace(0, tf, 400)
            ax.plot(tiempos_finos, exacta(e, punto, tiempos_finos), color="black", label="Exacta")
            for z, color, marca in zip(resultados, colores, ["o", "s", "^"]):
                i = int(np.argmin(abs(z.x-punto)))
                ax.plot(z.t, z.u[:, i], ls="none", color=color, marker=marca, ms=4,
                        markerfacecolor="none", markevery=max(1, len(z.t)//14),
                        label=f"N = {len(z.x)-1}")
            ax.set(xlabel="Tiempo t", ylabel="u(x, t)", title=f"x = {punto:g}")
            ax.grid(alpha=.22)
            ax.legend(fontsize=8, frameon=False)
            continue
        x = np.linspace(0, resultados[0].x[-1], 400)
        ax.plot(x, exacta(e, x, tiempo), color="black", lw=1.5, label="Exacta")
        for z, color, marca in zip(resultados, colores, ["o", "s", "^"]):
            j = int(np.argmin(abs(z.t-tiempo)))
            if not np.isclose(z.t[j], tiempo):
                raise ValueError("El perfil requiere un nivel temporal de la malla")
            ax.plot(z.x, z.u[j], ls="none", marker=marca, ms=4, markerfacecolor="none",
                    color=color, markevery=max(1, (len(z.x)-1)//18), label=f"N = {len(z.x)-1}")
        ax.set(xlabel="Posición x", ylabel="u(x, t)", title=f"t = {tiempo:g}")
        ax.grid(alpha=.22)
        ax.legend(fontsize=8, frameon=False)


def grafica_espacio_tiempo(resultados):
    fig, ejes = plt.subplots(2, 3, figsize=(9.1, 4.9), constrained_layout=True)
    fig.canvas.manager.set_window_title("Ejercicio 44 · Espacio y tiempo")
    fig.suptitle("Ejercicio 44 · Evolución en espacio y tiempo")
    for fila, z in enumerate(resultados):
        for ax, datos, titulo in zip(ejes[fila], [z.u, z.exacta, z.error],
                                     ["Numérica", "Exacta", "Error absoluto"]):
            error = titulo == "Error absoluto"
            imagen = ax.pcolormesh(z.x, z.t, datos, shading="nearest",
                                   cmap="magma" if error else "RdBu_r",
                                   vmin=0 if error else -1.5, vmax=None if error else 1.5)
            ax.set(title=f"{titulo} · N = {len(z.x)-1}", xlabel="Posición x", ylabel="Tiempo t",
                   xlim=(0, 1), ylim=(0, 1))
            fig.colorbar(imagen, ax=ax, shrink=.8)


def ejecutar_bloque(opcion, carpeta):
    titulo, ejercicios = BLOQUES[opcion]
    carpeta.mkdir(exist_ok=True)
    resumen_path = carpeta / f"resumen_bloque_{opcion}.csv"
    with resumen_path.open("w", newline="", encoding="utf-8") as f:
        resumen = csv.writer(f)
        resumen.writerow(["ejercicio", "N", "M", "h", "k", "error_max_final", "error_max_global"])
        for e in ejercicios:
            mallas = MALLAS[e]
            resultados = [resolver(e, n) for n in mallas]
            for n, z in zip(mallas, resultados):
                guardar_tabla(z, carpeta)
                resumen.writerow([e, n, len(z.t)-1, z.x[1], z.t[1], z.error[-1].max(), z.error.max()])
            perfiles(e, resultados)
            if e == 44:
                grafica_espacio_tiempo(resultados)
    print(f"Bloque {opcion} · {titulo}")
    print(f"Tablas y resumen en {carpeta}")
    print("Cierra las ventanas de las gráficas para volver al menú.")
    try:
        plt.show(block=True)
    finally:
        plt.close("all")


def main():
    carpeta = Path(__file__).resolve().parent / "resultados_h5"
    while True:
        print("\nPráctica H5 de Métodos Numéricos")
        for numero, (titulo, ejercicios) in BLOQUES.items():
            lista = ", ".join(map(str, ejercicios))
            print(f"{numero}. {titulo} (ejercicios {lista})")
        print("0. Salir")
        try:
            opcion = input("Escoge un bloque: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if opcion == "0":
            return
        if opcion not in BLOQUES:
            print("Opción inválida. Elige un número del 0 al 6.")
            continue
        ejecutar_bloque(opcion, carpeta)


if __name__ == "__main__":
    main()
