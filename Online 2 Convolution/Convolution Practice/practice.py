import os
import numpy as np
import matplotlib.pyplot as plt


# ----------------------------
# Continuous-time Signal Class
# ----------------------------
class ContinuousSignal:
    """
    Models a continuous-time signal x(t) via a Python function.
    The function must accept a numpy array t and return a numpy array x(t).
    """

    def __init__(self, func):
        self.func = func

    def __call__(self, t: np.ndarray) -> np.ndarray:
        return self.func(t)

    def shift(self, shift: float):
        # x(t - shift)
        return ContinuousSignal(lambda t: self.func(t - shift))

    def add(self, other):
        return ContinuousSignal(lambda t: self.func(t) + other.func(t))

    def multiply(self, other):
        return ContinuousSignal(lambda t: self.func(t) * other.func(t))

    def multiply_const_factor(self, scaler: float):
        return ContinuousSignal(lambda t: scaler * self.func(t))

    def plot(self, t_min: float, t_max: float, num_points: int, title: str = "", ax=None, label=None):
        t = np.linspace(t_min, t_max, num_points)
        x = self.func(t)

        if ax is None:
            fig, ax = plt.subplots()

        ax.plot(t, x, label=label)
        ax.set_xlabel("t (Time)")
        ax.set_ylabel("x(t)")
        ax.set_title(title)
        ax.grid(True)

        if label is not None:
            ax.legend()

        return ax


# ------------------------------------------
# Continuous-time LTI System (Partial Class)
# ------------------------------------------
class LTI_Continuous:
    def __init__(self, impulse_response: ContinuousSignal):
        self.impulse_response = impulse_response

    @staticmethod
    def _rect_impulse(delta: float, tk: float):
        """
        Rectangular impulse approximation:
          δ_Δ(t - tk) = 1/Δ  for tk <= t < tk+Δ
                      0    otherwise
        """
        inv = 1.0 / delta

        def f(t):
            t = np.asarray(t)
            return inv * ((t >= tk) & (t < (tk + delta))).astype(float)

        return ContinuousSignal(f)

    def linear_combination_of_impulses(self, input_signal: ContinuousSignal, delta: float, T: float):
        """
        Approximate:
          x(t) ≈ Σ_k x(tk) Δ δ_Δ(t - tk)
        where tk = kΔ over the window [-T, T].

        Returns:
          impulses: list[ContinuousSignal]  (δ_Δ(t - tk))
          coeffs:   list[float]            (ck = x(tk)Δ)
          tks:      np.ndarray
        """
        # Include t = T by extending a hair, but keep impulses within [-T, T] sampling region
        tks = np.arange(-T, T, delta)

        x_at_tk = input_signal(tks)
        coeffs = (x_at_tk * delta).tolist()
        impulses = [self._rect_impulse(delta, tk) for tk in tks]

        return impulses, coeffs, tks

    def output_approx(self, input_signal: ContinuousSignal, delta: float):
        raise NotImplementedError("Not required in this practice.")


# ----------------------------
# Helpers
# ----------------------------
def unit_step(t):
    t = np.asarray(t)
    return (t >= 0).astype(float)


def reconstruct_from_impulses(impulses, coeffs):
    """
    Build a ContinuousSignal for x_hat(t) = Σ ck * impulse_k(t).
    """
    def f(t):
        t = np.asarray(t)
        y = np.zeros_like(t, dtype=float)
        for imp, ck in zip(impulses, coeffs):
            y += ck * imp(t)
        return y

    return ContinuousSignal(f)


# ----------------------------
# Main
# ----------------------------
def main():
    # Saving folder requirement
    out_dir = "continuous practice"
    os.makedirs(out_dir, exist_ok=True)

    # Visualization window
    T = 3.0

    # Input signal: x(t) = e^{-t} u(t)
    x = ContinuousSignal(lambda t: np.exp(-t) * unit_step(t))

    # Impulse response (not used for output here): h(t) = u(t)
    h = ContinuousSignal(lambda t: unit_step(t))
    system = LTI_Continuous(h)

    # ----------------------------
    # Figure 1: Input Signal
    # ----------------------------
    fig1, ax1 = plt.subplots(figsize=(6, 3))
    x.plot(-T, T, 2000, title="x(t), INF = 3", ax=ax1)
    fig1.tight_layout()
    fig1.savefig(os.path.join(out_dir, "figure1_input_signal.png"), dpi=200)
    plt.close(fig1)

    # ----------------------------
    # Figure 2: Components + Reconstruction (pick one Δ)
    # ----------------------------
    delta_fig2 = 0.5
    impulses, coeffs, tks = system.linear_combination_of_impulses(x, delta_fig2, T=T)

    # Component signals: xk(t) = ck * δ_Δ(t - tk)
    components = [imp.multiply_const_factor(ck) for imp, ck in zip(impulses, coeffs)]
    x_hat = reconstruct_from_impulses(impulses, coeffs)

    n_components = len(components)
    n_total = n_components + 1  # + reconstructed plot

    ncols = 3
    nrows = int(np.ceil(n_total / ncols))

    fig2, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(10, 10))
    axes = np.array(axes).reshape(-1)

    # Plot each component
    for i, (tk, comp) in enumerate(zip(tks, components)):
        comp.plot(-T, T, 2000, title=f"δ(t - ({tk:.1f})) x({tk:.1f})Δ", ax=axes[i])
        axes[i].set_ylim(-0.05, 1.05)

    # Reconstructed in the next slot
    idx_rec = n_components
    x_hat.plot(-T, T, 2000, title="Reconstructed Signal", ax=axes[idx_rec])
    axes[idx_rec].set_ylim(-0.05, 1.05)

    # Hide unused axes
    for j in range(n_total, len(axes)):
        axes[j].axis("off")

    fig2.suptitle("Impulses multiplied by coefficients", y=0.995)
    fig2.tight_layout()
    fig2.savefig(os.path.join(out_dir, "figure2_components_and_reconstruction.png"), dpi=200)
    plt.close(fig2)

    # ----------------------------
    # Figure 3: Reconstruction with varying Δ
    # ----------------------------
    deltas = [0.5, 0.1, 0.05, 0.01]
    fig3, axes3 = plt.subplots(2, 2, figsize=(10, 7))
    axes3 = axes3.ravel()

    for ax, d in zip(axes3, deltas):
        impulses_d, coeffs_d, _ = system.linear_combination_of_impulses(x, d, T=T)
        x_hat_d = reconstruct_from_impulses(impulses_d, coeffs_d)

        # Overlay x(t) and x_hat(t)
        x.plot(-T, T, 2000, title=f"Δ = {d}", ax=ax, label="x(t)")
        x_hat_d.plot(-T, T, 2000, title=f"Δ = {d}", ax=ax, label="Reconstructed")
        ax.set_ylim(-0.05, 1.05)

    fig3.suptitle("Reconstruction of input signal with varying Δ", y=0.98)
    fig3.tight_layout()
    fig3.savefig(os.path.join(out_dir, "figure3_varying_delta.png"), dpi=200)
    plt.close(fig3)

    print(f"Saved plots to: {out_dir}/")


if __name__ == "__main__":
    main()
