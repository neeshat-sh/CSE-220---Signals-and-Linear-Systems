import numpy as np
import matplotlib.pyplot as plt

class SmartIrrigation:
    def __init__(self, a=0.5, b=1.0, t_max=20, dt=0.01):
        # pass
        self.a = a
        self.b = b
        self.t_max = t_max
        self.dt = dt
        self.t = np.arange(0, t_max, dt)

    def u_step(self):
        # pass
        return np.ones_like(self.t)
    def u_ramp(self):
        # pass
        return 0.1 * self.t
    def u_sin(self):
        # pass
        return np.sin(0.5 * self.t)
    def u_exponential(self): 
        # pass
        return 1 - np.exp(-0.3 * self.t)
    def u_pulse(self):
        # pass
        return np.where((self.t >= 0) & (self.t < 5), 1, 0)
    def e_error(self):
        return -0.02 * self.t + 0.08 * np.sin(8 * self.t) 
    def u_corrupted(self, u):
        return u + self.e_error()
    def u_error_A(self, u):
        return self.u_corrupted(u)
    
    def laplace_transform(self, f, s):
        # pass
        t = self.t
        dt = self.dt

        g = f * np.exp(-s * t)

        result = 0.5 * g[0] + 0.5 * g[-1] + np.sum(g[1:-1])

        return result * dt

    def inverse_laplace(self, s_list, F_s_values):
        # pass
        omega = np.imag(s_list)
        delta_w = omega[1] - omega[0]

        h_t = np.zeros_like(self.t, dtype=float)

        for i, t in enumerate(self.t):
            terms = F_s_values * np.exp(s_list * t)

            summation = 0.5 * terms[0] + np.sum(terms[1:-1]) + 0.5 * terms[-1]

            h_t[i] = np.real((delta_w / (2 * np.pi)) * summation)

        return h_t

    def H_s(self, s, U_s):
        # pass
        return (self.b / (s + self.a)) * U_s
    def steady_state(self, h):
        """Mean of last 5% of signal."""
        # pass
        n = len(h)
        start = int(0.95 * n)
        return np.mean(h[start:])

    def time_constant(self, h):
        """Time to first reach 63.2% of steady-state."""
        # pass
        h_ss = self.steady_state(h)
        target = 0.632 * h_ss

        indices = np.where(h >= target)[0]
        if len(indices) == 0:
            return None

        return self.t[indices[0]]


    def rise_time(self, h):
        """Time to go from 10% to 90% of steady-state."""
        # pass
        h_ss = self.steady_state(h)
        h10 = 0.1 * h_ss
        h90 = 0.9 * h_ss

        idx10 = np.where(h >= h10)[0]
        idx90 = np.where(h >= h90)[0]

        if len(idx10) == 0 or len(idx90) == 0:
            return None

        return self.t[idx90[0]] - self.t[idx10[0]]

    def settling_time(self, h):
        """Time after which h(t) stays permanently within ±2% of h_ss."""
        # pass
        h_ss = self.steady_state(h)
        band = 0.02 * abs(h_ss)

        for i in range(len(h)):
            if np.all(np.abs(h[i:] - h_ss) <= band):
                return self.t[i]

        return None

    def overshoot(self, h):
        """Percentage overshoot: (h_max - h_ss) / h_ss * 100."""
        # pass
        h_ss = self.steady_state(h)
        h_max = np.max(h)

        if h_max <= h_ss or h_ss == 0:
            return 0.0

        return ((h_max - h_ss) / h_ss) * 100

    def compute_metrics(self, h):
       
        return {
            "steady_state":  self.steady_state(h),
            "time_constant": self.time_constant(h),
            "rise_time":     self.rise_time(h),
            "settling_time": self.settling_time(h),
            "overshoot_%":   self.overshoot(h),
        }

    def euler_simulate(self, u):
        """
        Euler method for dh/dt = -a*h(t) + b*u(t)
        h[n+1] = h[n] + dt * (-a*h[n] + b*u[n])
        """
        h = np.zeros_like(self.t)
        for n in range(len(self.t) - 1):
            dhdt = -self.a * h[n] + self.b * u[n]
            h[n + 1] = h[n] + self.dt * dhdt
        return h
    
    def compute_bromwich_params(self):
        sigma_max = -self.a  

        c = max(sigma_max + 0.1, 0.1)  

        c_cap = np.log(100) / self.t_max
        c = min(c, c_cap)

        W = min(80, 0.8 * np.pi / self.dt)

        d_omega_target = np.pi / (4 * self.t_max)
        N_min = int(np.ceil(2 * W / d_omega_target))
        N = 1 << (N_min - 1).bit_length() 

        return c, W, N
    
    def ise(self, h, h_target_ss):
        return np.trapezoid((h_target_ss - h) ** 2, self.t)
    
    def energy(self, h):
        return np.trapezoid(h ** 2, self.t)
    
    def shift_input_interp(self, u, delay):
        """
        Shift signal using interpolation:
        u_shifted(t) = u(t - delay)
        """

        t_shifted = self.t - delay

        u_shifted = np.interp(
            t_shifted,        # new x values
            self.t,           # original x
            u,                # original signal
            left=0.0,         # for t < delay → 0
            right=0.0         # optional (safe)
        )

        return u_shifted


# Change values of a, b to experiment with different system dynamics
system = SmartIrrigation(a=0.5, b=1.0, t_max=20, dt=0.01)

c, W, N = system.compute_bromwich_params()

delta_w = 2 * W / N
omega = -W + np.arange(N) * delta_w
s_list = c + 1j * omega

# Only the two required inputs
inputs = {
    "Step Input": system.u_step(),
    "Exponential Input": system.u_exponential(),
}

for name, u_clean in inputs.items():
    print(f"\nProcessing: {name}...")

    # Corrupted input
    u_corr = system.u_error_A(u_clean)

    # ---------- Clean response ----------
    U_s_clean = np.array([system.laplace_transform(u_clean, s) for s in s_list])
    H_s_clean = system.H_s(s_list, U_s_clean)
    h_clean = system.inverse_laplace(s_list, H_s_clean)

    h_target_ss = system.steady_state(h_clean)
    
    ise_clean = system.ise(h_clean, h_target_ss)
    energy_clean = system.energy(h_clean)

    # ---------- Corrupted response ----------
    U_s_corr = np.array([system.laplace_transform(u_corr, s) for s in s_list])
    H_s_corr = system.H_s(s_list, U_s_corr)
    h_corr = system.inverse_laplace(s_list, H_s_corr)

    ise_corr = system.ise(h_corr, h_target_ss)
    energy_corr = system.energy(h_corr)

    # ---------- Print metrics ----------
    print(f"  Clean response:")
    print(f"    ISE    = {ise_clean}")
    print(f"    Energy = {energy_clean}")

    print(f"  Corrupted response:")
    print(f"    ISE    = {ise_corr}")
    print(f"    Energy = {energy_corr}")

    # ---------- Plot ----------
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"Smart Irrigation — {name}", fontsize=13, fontweight='bold')

    # Left: clean
    axes[0].plot(system.t, u_clean, 'b--', lw=1.8, label='Input u(t)')
    axes[0].plot(system.t, h_clean, 'g', lw=2.2, label='Output h(t)')
    axes[0].set_title("Clean Input")
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Signal Value")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    # Right: corrupted
    axes[1].plot(system.t, u_corr, 'b--', lw=1.8, label='Corrupted input u(t)')
    axes[1].plot(system.t, h_corr, 'r', lw=2.2, label='Output h(t)')
    axes[1].set_title("Corrupted Input")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Signal Value")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plt.show()