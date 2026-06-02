import numpy as np
import matplotlib.pyplot as plt


def sinusoid(n: np.ndarray, A: float, Omega0: float, phi: float) -> np.ndarray:
    # raise NotImplementedError
    x = A * np.cos(Omega0 * n + phi)
    return x


def time_shift_sinusoid(n: np.ndarray, A: float, Omega0: float, phi: float, n0: int) -> np.ndarray:
    # raise NotImplementedError
    # x = sinusoid(n, A, Omega0, phi)
    
    # y = np.zeros_like(x)
    
    # if abs(n0) >= len(x):
    #     return y
    
    # if n0 == 0:
    #     y[:] = x[:]
    # elif n0 > 0:
    #     y[n0:] = x[:-n0]
    # elif n0 < 0:
    #     y[:n0] = x[-n0:]
    # return y
    return A * np.cos(Omega0 * (n - n0) + phi)


def phase_change_sinusoid(n: np.ndarray, A: float, Omega0: float, phi: float, phi0: float) -> np.ndarray:
    # raise NotImplementedError
    return A * np.cos(Omega0 * n + phi + phi0)
        


# -----------------------------
# 2) Utility functions
# -----------------------------
def mse(a: np.ndarray, b: np.ndarray) -> float:
    """Mean squared error between two sequences of equal length."""
    return float(np.mean((a - b) ** 2))


def stem_plot(ax, n, x, label):
    """A nicer stem plot for discrete-time sequences."""
    markerline, stemlines, baseline = ax.stem(n, x, label=label)
    baseline.set_visible(False)
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("n")
    ax.set_ylabel("Amplitude")


# -----------------------------
# 3) Main experiment
# -----------------------------
def main():
    # Base sinusoid parameters (you may change these to experiment)
    A = 1.0
    Omega0 = np.pi / 4
    phi = 0.0

    # Index range
    n = np.arange(-20, 21)

    # Original signal
    x = sinusoid(n, A, Omega0, phi)

    # -------------------------
    # Part A: Time shift -> Phase change
    # -------------------------
    n0 = 4  # integer time shift
    x_time = time_shift_sinusoid(n, A, Omega0, phi, n0)

    # Equivalent phase shift
    phi0_equiv = -Omega0 * n0
    x_phase_equiv = phase_change_sinusoid(n, A, Omega0, phi, phi0_equiv)

    err_A = mse(x_time, x_phase_equiv)
    print("[Part A] MSE between time-shifted and equivalent phase-changed:", err_A)

    # ---- Figure A1: original x[n]
    fig1, ax1 = plt.subplots(figsize=(9, 4))
    stem_plot(ax1, n, x, "original x[n]")
    ax1.set_title("Part A1: Original Sinusoid x[n]")
    ax1.legend()
    fig1.tight_layout()

    # ---- Figure A2: time-shifted x[n-n0]
    fig2, ax2 = plt.subplots(figsize=(9, 4))
    stem_plot(ax2, n, x_time, f"time shift by n0={n0}")
    ax2.set_title(f"Part A2: Time-Shifted Sinusoid (n0 = {n0})")
    ax2.legend()
    fig2.tight_layout()

    # ---- Figure A3: equivalent phase-changed signal
    fig3, ax3 = plt.subplots(figsize=(9, 4))
    stem_plot(ax3, n, x_phase_equiv, f"phase change by phi0={phi0_equiv:.3f}")
    ax3.set_title(f"Part A3: Phase-Changed Sinusoid (phi0 = {phi0_equiv:.3f})")
    ax3.legend()
    fig3.tight_layout()

    # -------------------------
    # Part B: Phase change -> Try to match with integer time shift
    # -------------------------
    phi0 = 2 # np.pi / 2  # arbitrary phase change
    x_phase = phase_change_sinusoid(n, A, Omega0, phi, phi0)

    # ---- Figure B1: arbitrary phase-changed signal
    fig4, ax4 = plt.subplots(figsize=(9, 4))
    stem_plot(ax4, n, x_phase, f"phase change by phi0={phi0:.3f}")
    ax4.set_title(f"Part B1: Arbitrary Phase Change (phi0 = {phi0:.3f})")
    ax4.legend()
    fig4.tight_layout()

    # Search over integer shifts to see if any shift matches this phase change
    k_min, k_max = -12, 12
    best_k = None
    best_err = None

    for k in range(k_min, k_max + 1):
        x_time_k = time_shift_sinusoid(n, A, Omega0, phi, k)
        e = mse(x_time_k, x_phase)
        if (best_err is None) or (e < best_err):
            best_err = e
            best_k = k

    print(f"[Part B] Best matching integer shift in [{k_min},{k_max}] is k={best_k} with MSE={best_err}")

    x_time_best = time_shift_sinusoid(n, A, Omega0, phi, best_k)

    # ---- Figure B2: best matching time-shifted signal
    fig5, ax5 = plt.subplots(figsize=(9, 4))
    stem_plot(ax5, n, x_time_best, f"best time shift k={best_k}")
    ax5.set_title(f"Part B2: Best Integer Time Shift (k = {best_k})")
    ax5.legend()
    fig5.tight_layout()

    plt.show()


if __name__ == "__main__":
    main()
