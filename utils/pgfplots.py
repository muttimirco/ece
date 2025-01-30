import numpy as np
import matplotlib.pyplot as plt

# Configura Matplotlib per usare LaTeX
plt.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "pgf.rcfonts": False,
    "axes.grid": True,
    "grid.alpha": 0.5,
    "grid.linestyle": "dotted",
    "xtick.major.size": 4,
    "ytick.major.size": 4,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "axes.linewidth": 1.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# Crea dati di esempio
x = np.linspace(-2, 2, 100)
y = np.exp(-x**2) * np.sin(5 * x)

# Crea il grafico
fig, ax = plt.subplots(figsize=(5, 4))
ax.plot(x, y, label=r"$e^{-x^2} \sin(5x)$", color="black", linewidth=1.5)

# Etichette e legende in stile LaTeX
ax.set_xlabel(r"$x$", fontsize=12)
ax.set_ylabel(r"$y$", fontsize=12)
ax.legend(frameon=False, fontsize=10)

# Salva in formato compatibile con LaTeX
plt.show()