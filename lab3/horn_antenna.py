"""
Лабораторна робота №3. Дослідження хвилеводних та рупорних випромінювачів.
Алексенко Артем, група 569н. Варіант 1: λ = 2.5 см, ap x bp = 10 x 10 см.

Розрахунок нормованих ДС пірамідального рупора у площинах E та H
за методикою навчального посібника (Тоцький О.В., Науменко В.В., ч. 1, підрозд. 3.6-3.7).
"""
import os

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brentq

# ---------------- вихідні дані ----------------
VARIANT = 1
lam = 2.5    # довжина хвилі, см
ap = 10.0    # розмір розкриву у площині H, см
bp = 10.0    # розмір розкриву у площині E, см

OUT = os.path.dirname(os.path.abspath(__file__))


# ---------------- функції ДС ----------------
def F_1(theta):
    """ДС елемента Гюйгенса (1 + cos θ) / 2"""
    return (1 + np.cos(theta)) / 2


def F_CE(theta):
    """множник площини E: sin(π bp/λ sinθ) / (π bp/λ sinθ)"""
    u = np.pi * bp / lam * np.sin(np.atleast_1d(theta).astype(float))
    return np.abs(np.sinc(u / np.pi))          # np.sinc(x) = sin(πx)/(πx)


def F_CH(theta):
    """множник площини H: cos(π ap/λ sinθ) / (1 - (2 ap/λ sinθ)^2)"""
    s = np.sin(np.atleast_1d(theta).astype(float))
    x = 2 * ap / lam * s
    out = np.empty_like(x)
    sing = np.abs(1 - x ** 2) < 1e-9
    out[~sing] = np.cos(np.pi * ap / lam * s[~sing]) / (1 - x[~sing] ** 2)
    out[sing] = np.pi / 4                      # границя 0/0 при x = ±1
    return np.abs(out)


def F_E(theta):
    """(3.42)"""
    return F_CE(theta) * F_1(theta)


def F_H(theta):
    """(3.41)"""
    return F_CH(theta) * F_1(theta)


def half_power(func):
    return np.degrees(brentq(lambda t: func(t)[0] - 1 / np.sqrt(2), 1e-6, np.radians(30)))


def num_max(func, a, b):
    t = np.radians(np.linspace(a, b, 20001))
    f = func(t)
    i = np.argmax(f)
    return np.degrees(t[i]), f[i]


# ---------------- покрокові розрахунки ----------------
print(f"Варіант {VARIANT}: λ = {lam} см, ap x bp = {ap:g} x {bp:g} см")
print(f"ap/λ = {ap/lam:.2f}, bp/λ = {bp/lam:.2f}")

print("\n--- Площина E ---")
print(f"F_CE(0) = {F_CE(0.0)[0]:.3f}")
nullsE, n = [], 1
while n * lam / bp <= 1:
    t = np.degrees(np.arcsin(n * lam / bp))
    nullsE.append(t)
    print(f"θ0{n} = arcsin({n}·λ/bp) = arcsin({n*lam/bp:.4f}) = {t:.2f}°")
    n += 1
maxE, n = [], 1
while (2 * n + 1) * lam / (2 * bp) <= 1:
    t = np.degrees(np.arcsin((2 * n + 1) * lam / (2 * bp)))
    lvl = 2 / ((2 * n + 1) * np.pi)
    tn, fn = num_max(F_E, nullsE[n - 1], nullsE[n] if n < len(nullsE) else 90)
    maxE.append((t, lvl, F_1(np.radians(t)), tn, fn))
    print(f"θm{n} = arcsin({(2*n+1)*lam/(2*bp):.4f}) = {t:.2f}°, F_CE = 2/((2n+1)π) = {lvl:.4f}, "
          f"F_1E = {F_1(np.radians(t)):.4f}, F_E ≈ {lvl*F_1(np.radians(t)):.4f}; "
          f"чисельно θ = {tn:.2f}°, F_E = {fn:.4f} ({20*np.log10(fn):.1f} дБ)")
    n += 1

print("\n--- Площина H ---")
print(f"F_CH(0) = {F_CH(0.0)[0]:.3f}")
nullsH, n = [], 1
while (2 * n + 1) * lam / (2 * ap) <= 1:
    t = np.degrees(np.arcsin((2 * n + 1) * lam / (2 * ap)))
    nullsH.append(t)
    print(f"θ0{n} = arcsin({2*n+1}·λ/(2ap)) = arcsin({(2*n+1)*lam/(2*ap):.4f}) = {t:.2f}°")
    n += 1
maxH, n = [], 1
while (n + 1) * lam / ap <= 1:
    t = np.degrees(np.arcsin((n + 1) * lam / ap))
    lvl = 1 / abs(1 - (2 * (n + 1)) ** 2)
    lo = nullsH[n - 1]
    hi = nullsH[n] if n < len(nullsH) else 90
    tn, fn = num_max(F_H, lo, hi)
    maxH.append((t, lvl, F_1(np.radians(t)), tn, fn))
    print(f"θm{n} = arcsin({(n+1)*lam/ap:.4f}) = {t:.2f}°, F_CH = 1/|1-4(n+1)^2| = {lvl:.4f}, "
          f"F_1H = {F_1(np.radians(t)):.4f}, F_H ≈ {lvl*F_1(np.radians(t)):.4f}; "
          f"чисельно θ = {tn:.2f}°, F_H = {fn:.4f} ({20*np.log10(fn):.1f} дБ)")
    n += 1

print(f"\nF_E(90°) = {F_E(np.pi/2)[0]:.4f}, F_H(90°) = {F_H(np.pi/2)[0]:.4f}")

tE, tH = half_power(F_E), half_power(F_H)
print(f"\nРівень 0.707: θE = {tE:.2f}°, θH = {tH:.2f}°")
print(f"Ширина головної пелюстки (розрахунок за ДС): 2θ0.5E = {2*tE:.2f}°, 2θ0.5H = {2*tH:.2f}°")
print(f"За наближеними формулами: 2θ0.5E ≈ 53·λ/bp = {53*lam/bp:.2f}°, 2θ0.5H ≈ 80·λ/ap = {80*lam/ap:.2f}°")
D = 0.52 * 4 * np.pi * ap * bp / lam ** 2
print(f"КСД оптимального рупора D ≈ 0.52·4π·ap·bp/λ² = {D:.1f} ({10*np.log10(D):.1f} дБ)")

# ---------------- графік у прямокутній системі ----------------
deg = np.linspace(0, 90, 9001)
r = np.radians(deg)
fig, axes = plt.subplots(2, 1, figsize=(12, 11))
for ax, (name, Fc, F, t05, nulls, mx, col) in zip(axes, [
        ("E", F_CE, F_E, tE, nullsE, maxE, "tab:green"),
        ("H", F_CH, F_H, tH, nullsH, maxH, "tab:orange")]):
    ax.plot(deg, Fc(r), color="tab:blue", lw=1, ls="--", label=rf"$F_{{C{name}}}(\theta)$")
    ax.plot(deg, F_1(r), color="tab:gray", lw=1, ls="-.", label=rf"$F_{{1{name}}}(\theta)=(1+\cos\theta)/2$")
    ax.plot(deg, F(r), color=col, lw=2, label=rf"$F_{name}(\theta)$")
    ax.axhline(0.707, color="grey", ls=":", lw=1)
    ax.plot([t05, t05], [0, 0.707], color="red", ls="--", lw=0.8)
    ax.plot(t05, 0.707, "ro", label=f"Рівень 0.707: θ = {t05:.2f}°, 2θ0.5 = {2*t05:.2f}°")
    for i, t0 in enumerate(nulls):
        ax.plot(t0, 0, "bo", label=r"$\theta_{0}$ (нулі)" if i == 0 else None)
        ax.annotate(f"{t0:.2f}°", xy=(t0, 0), xytext=(t0 - 1.5, -0.075), fontsize=8, annotation_clip=False)
    for i, (_, _, _, tn, fn) in enumerate(mx):
        ax.plot(tn, fn, "ko", label="Максимуми бічних пелюсток" if i == 0 else None)
        ax.annotate(f"({tn:.2f}°, {fn:.3f})", xy=(tn, fn), xytext=(tn + 1, fn + 0.12),
                    arrowprops=dict(arrowstyle="->", lw=0.7), fontsize=8)
    ax.set_xlim(0, 90)
    ax.set_ylim(0, 1.02)
    ax.set_xticks(np.arange(0, 91, 2))
    ax.set_yticks(np.arange(0, 1.01, 0.1))
    ax.tick_params(axis="x", labelsize=8)
    ax.grid(True, lw=0.4)
    ax.set_xlabel("θ°", labelpad=12)
    ax.set_ylabel(f"|F{name}(θ)|")
    ax.set_title(f"Нормована ДС пірамідального рупора у площині {name} "
                 f"(λ = {lam} см, ap x bp = {ap:g} x {bp:g} см)")
    ax.legend(loc="upper right", fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "horn_linear.png"), dpi=150)

# порівняльний графік E та H у дБ
fig3, ax3 = plt.subplots(figsize=(12, 5.5))
ax3.plot(deg, 20 * np.log10(np.maximum(F_E(r), 1e-4)), "g", label=r"$F_E(\theta)$")
ax3.plot(deg, 20 * np.log10(np.maximum(F_H(r), 1e-4)), color="tab:orange", label=r"$F_H(\theta)$")
ax3.axhline(-3, color="r", ls=":", lw=1, label="–3 дБ (0.707)")
ax3.set_xlim(0, 90); ax3.set_ylim(-50, 1)
ax3.set_xticks(np.arange(0, 91, 5))
ax3.grid(True, lw=0.4)
ax3.set_xlabel("θ°"); ax3.set_ylabel("F(θ), дБ")
ax3.set_title("Нормовані ДС пірамідального рупора у площинах E та H, дБ")
ax3.legend()
fig3.tight_layout()
fig3.savefig(os.path.join(OUT, "horn_db.png"), dpi=150)

# ---------------- графік у полярній системі ----------------
degp = np.linspace(-90, 90, 7201)
rp = np.radians(degp)
fig2 = plt.figure(figsize=(8, 8))
axp = fig2.add_subplot(projection="polar")
axp.set_theta_zero_location("N")
axp.set_theta_direction(-1)
axp.plot(rp, F_H(np.abs(rp)), color="tab:orange", label=r"$F_H(\theta)$")
axp.plot(rp, F_E(np.abs(rp)), "g", label=r"$F_E(\theta)$")
axp.set_rlim(0, 1)
axp.set_thetagrids(np.arange(0, 360, 10))
axp.set_title("Радіальна діаграма спрямованості FH та FE", pad=20)
axp.legend(loc="lower left")
fig2.tight_layout()
fig2.savefig(os.path.join(OUT, "horn_polar.png"), dpi=150)

if __name__ == "__main__" and os.environ.get("NO_SHOW") is None:
    plt.show()
