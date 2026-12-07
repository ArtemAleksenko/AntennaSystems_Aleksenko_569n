"""
Лабораторна робота №2. Дослідження директорної антени.
Алексенко Артем, група 569н. Варіант 1: f = 400 МГц, N = 6.

Розрахунок нормованих ДС директорної антени у площинах H та E
за методикою навчального посібника (Тоцький О.В., Науменко В.В., ч. 1, підрозд. 1.3-1.4).
"""
import os

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brentq

# ---------------- вихідні дані ----------------
VARIANT = 1
f = 400e6          # частота, Гц
N = 6              # число елементів антени
c = 3e8            # швидкість світла, м/с

lam = c / f                # довжина хвилі
d = 0.25 * lam             # середня відстань між вібраторами
k = 2 * np.pi / lam        # хвильове число
L = d * (N - 1)            # повна довжина антени

OUT = os.path.dirname(os.path.abspath(__file__))


# ---------------- функції ДС ----------------
def psi(theta):
    """(1.15) зсув фази полів сусідніх вібраторів"""
    return k * d * (1 - np.cos(theta))


def F_C(theta):
    """(1.14) множник решітки"""
    p = np.atleast_1d(psi(theta)).astype(float)
    out = np.ones_like(p)
    nz = np.abs(np.sin(p / 2)) > 1e-12
    out[nz] = np.sin(N * p[nz] / 2) / (N * np.sin(p[nz] / 2))
    return np.abs(out)


def F_1E(theta):
    """ДС напівхвильового вібратора у площині E"""
    th = np.atleast_1d(theta).astype(float)
    out = np.zeros_like(th)
    ok = np.abs(np.cos(th)) > 1e-12
    out[ok] = np.cos(np.pi / 2 * np.sin(th[ok])) / np.cos(th[ok])
    return np.abs(out)


def F_H(theta):
    """(1.12) F_1H = 1"""
    return F_C(theta)


def F_E(theta):
    """(1.13)"""
    return F_1E(theta) * F_C(theta)


def half_power_angle(func):
    """кут, на якому нормована ДС дорівнює 0.707"""
    return np.degrees(brentq(lambda t: func(t)[0] - 1 / np.sqrt(2), 1e-6, np.radians(89.9)))


# ---------------- покрокові розрахунки ----------------
print(f"Варіант {VARIANT}: f = {f/1e6:.0f} МГц, N = {N}")
print(f"λ = c/f = {lam:.4f} м")
print(f"d_сер = 0.25·λ = {d:.4f} м")
print(f"k = 2π/λ = {k:.4f} рад/м")
print(f"L = d_сер·(N-1) = {L:.4f} м")

# нулі (1.19)
nulls = []
m = 1
while True:
    arg = 1 - m * lam / (N * d)
    if arg < -1:
        break
    th0 = np.degrees(np.arccos(arg))
    print(f"θ0{m} = arccos(1 - {m}·λ/(N·d)) = arccos({arg:.4f}) = {th0:.2f}°")
    if th0 <= 90:
        nulls.append(th0)
    m += 1

# максимуми бічних пелюсток (1.21) та їх рівні (1.23)
maxima = []
n = 1
while True:
    arg = 1 - (2 * n + 1) * lam / (2 * N * d)
    if arg < -1:
        break
    thm = np.degrees(np.arccos(arg))
    lvl = 1 / (N * np.sin((2 * n + 1) * np.pi / (2 * N)))
    print(f"θmax{n} = arccos({arg:.4f}) = {thm:.2f}°,  F_H(θmax{n}) = 1/(N·sin((2n+1)π/2N)) = {lvl:.4f}")
    if thm <= 90:
        maxima.append((thm, lvl))
    n += 1

print(f"F_H(0) = {F_H(0.0)[0]:.4f}")
print(f"F_H(π/2) = {F_H(np.pi/2)[0]:.4f}")
print(f"F_1E(π/2) = {F_1E(np.pi/2)[0]:.4f} (границя), F_E(π/2) = {F_E(np.pi/2)[0]:.4f}")

# числові значення на щільній сітці
th = np.radians(np.linspace(0, 90, 90001))
fe = F_E(th)
# бічна пелюстка у площині E - максимум після першого нуля
i0 = np.searchsorted(np.degrees(th), nulls[0])
iE = i0 + np.argmax(fe[i0:])
thE_max, FE_max = np.degrees(th[iE]), fe[iE]
print(f"Площина E: максимум бічної пелюстки θmaxE = {thE_max:.2f}°, F_E = {FE_max:.4f}")
# уточнений (чисельний) максимум бічної пелюстки у площині H
fh = F_H(th)
iH = i0 + np.argmax(fh[i0:])
thH_max, FH_max = np.degrees(th[iH]), fh[iH]
print(f"Площина H (чисельно): θmaxH = {thH_max:.2f}°, F_H = {FH_max:.4f}")
maxima = [(thH_max, FH_max)]

thH05 = half_power_angle(F_H)
thE05 = half_power_angle(F_E)
print(f"Рівень 0.707: θH = {thH05:.2f}°, θE = {thE05:.2f}°")
print(f"Ширина головної пелюстки 2θ0.5: H = {2*thH05:.2f}°, E = {2*thE05:.2f}°")

# напівемпірична оцінка (1.16) для порівняння: 2θ0.5 ≈ B·sqrt(λ/L), B ≈ 55-60
print(f"sqrt(λ/L) = {np.sqrt(lam/L):.3f}")

# ---------------- графік у прямокутній системі ----------------
deg = np.linspace(0, 90, 2001)
r = np.radians(deg)
fig, ax = plt.subplots(figsize=(12, 6.8))
ax.plot(deg, F_1E(r), label=r"$F_{1E}(\theta)$")
ax.plot(deg, F_H(r), label=r"$F_H(\theta)$")
ax.plot(deg, F_E(r), label=r"$F_E(\theta)$")
ax.axhline(0.707, color="grey", ls=":", lw=1)
for t, col, name in [(thH05, "red", "H"), (thE05, "green", "E")]:
    ax.plot([t, t], [0, 0.707], color=col, ls="--", lw=0.8)
    ax.plot(t, 0.707, "o", color=col, label=f"Рівень половинної потужності в площині {name}")
    ax.annotate(f"(0.707, {t:.2f}°)", xy=(t, 0.707), xytext=(t + 4, 0.80),
                arrowprops=dict(arrowstyle="->"), fontsize=9)
for thm, lvl in maxima:
    ax.plot(thm, lvl, "ko", label=r"$\theta_{max}$ FH")
    ax.annotate(f"({thm:.2f}°, {lvl:.3f})", xy=(thm, lvl), xytext=(thm - 14, lvl + 0.08),
                arrowprops=dict(arrowstyle="->"), fontsize=9)
ax.plot(thE_max, FE_max, "o", color="grey", label=r"$\theta_{max}$ FE")
ax.annotate(f"({thE_max:.2f}°, {FE_max:.3f})", xy=(thE_max, FE_max), xytext=(thE_max - 16, FE_max + 0.1),
            arrowprops=dict(arrowstyle="->"), fontsize=9)
for i, t0 in enumerate(nulls):
    ax.plot(t0, 0, "bo", label=r"$\theta_{min}$ FH та FE" if i == 0 else None)
    ax.annotate(f"θ0 = {t0:.2f}°", xy=(t0, 0), xytext=(t0 - 3, -0.06), fontsize=9, annotation_clip=False)
ax.set_xlim(0, 90)
ax.set_ylim(0, 1.02)
ax.set_xticks(np.arange(0, 91, 2))
ax.set_yticks(np.arange(0, 1.01, 0.1))
ax.tick_params(axis="x", labelsize=8)
ax.grid(True, which="both", lw=0.4)
ax.set_xlabel("θ°", labelpad=14)
ax.set_ylabel("|Fh(θ°)|, |Fe(θ°)|, |F1e(θ°)|")
ax.set_title(f"Нормовані ДС директорної антени (f = {f/1e6:.0f} МГц, N = {N})")
h, lab = ax.get_legend_handles_labels()
uniq = dict(zip(lab, h))
ax.legend(uniq.values(), uniq.keys(), loc="upper right", fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "dn_linear.png"), dpi=150)

# ---------------- графік у полярній системі ----------------
degp = np.linspace(-90, 90, 3601)
rp = np.radians(degp)
fig2 = plt.figure(figsize=(8, 8))
axp = fig2.add_subplot(projection="polar")
axp.set_theta_zero_location("N")
axp.set_theta_direction(-1)
axp.plot(rp, F_H(np.abs(rp)), "b", label=r"$F_H(\theta)$")
axp.plot(rp, F_E(np.abs(rp)), "r", label=r"$F_E(\theta)$")
for thm, lvl in maxima:
    axp.plot([np.radians(thm), -np.radians(thm)], [lvl, lvl], "ko", label="Макс. FH")
axp.plot([np.radians(thE_max), -np.radians(thE_max)], [FE_max, FE_max], "o", color="grey", label="Макс. FE")
axp.set_rlim(0, 1)
axp.set_thetagrids(np.arange(0, 360, 10))
axp.set_title("Радіальна діаграма спрямованості FH та FE", pad=20)
h, lab = axp.get_legend_handles_labels()
uniq = dict(zip(lab, h))
axp.legend(uniq.values(), uniq.keys(), loc="lower left")
fig2.tight_layout()
fig2.savefig(os.path.join(OUT, "dn_polar.png"), dpi=150)

if __name__ == "__main__" and os.environ.get("NO_SHOW") is None:
    plt.show()
