import numpy as np
import matplotlib.pyplot as plt


class SmartIrrigation:
    def __init__(self, a=0.5, b=1.0, t_max=20, dt=0.01):
        self.a = a
        self.b = b
        self.t_max = t_max
        self.dt = dt
        self.t = np.arange(0, t_max, dt)

    # ----------------------------
    # Input signals
    # ----------------------------
    def u_step(self):
        return np.ones_like(self.t)

    def u_ramp(self):
        return 0.1 * self.t

    def u_sin(self):
        return np.sin(0.5 * self.t)

    def u_exponential(self):
        return 1 - np.exp(-0.3 * self.t)

    def u_pulse(self):
        return np.where((self.t >= 0) & (self.t < 5), 1.0, 0.0)

    # ----------------------------
    # Numerical Laplace tools
    # ----------------------------
    def laplace_transform(self, f, s):
        g = f * np.exp(-s * self.t)
        result = 0.5 * g[0] + np.sum(g[1:-1]) + 0.5 * g[-1]
        return result * self.dt

    def inverse_laplace(self, s_list, F_s_values):
        omega = np.imag(s_list)
        delta_w = omega[1] - omega[0]

        out = np.zeros_like(self.t, dtype=float)

        for i, t in enumerate(self.t):
            terms = F_s_values * np.exp(s_list * t)
            summation = 0.5 * terms[0] + np.sum(terms[1:-1]) + 0.5 * terms[-1]
            out[i] = np.real((delta_w / (2 * np.pi)) * summation)

        return out

    def H_s(self, s, U_s):
        return (self.b / (s + self.a)) * U_s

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

    def build_s_list(self):
        c, W, N = self.compute_bromwich_params()
        delta_w = 2 * W / N
        omega = -W + np.arange(N) * delta_w
        return c + 1j * omega

    # ----------------------------
    # Helpers
    # ----------------------------
    def shift_input_interp(self, u, delay):
        t_shifted = self.t - delay
        return np.interp(t_shifted, self.t, u, left=0.0, right=0.0)

    def scale_time_interp(self, u, a_scale):
        """
        Time scaling: f(a t)
        For a_scale > 1 -> compression
        For 0 < a_scale < 1 -> expansion
        """
        t_scaled = a_scale * self.t
        return np.interp(t_scaled, self.t, u, left=0.0, right=0.0)

    def simulate_output_from_input(self, u, s_list):
        U_s = np.array([self.laplace_transform(u, s) for s in s_list])
        H_s_vals = self.H_s(s_list, U_s)
        h = self.inverse_laplace(s_list, H_s_vals)
        return U_s, H_s_vals, h

    def max_abs_error(self, x, y):
        return np.max(np.abs(x - y))

    # ----------------------------
    # Plotting + reporting helper
    # ----------------------------
    def plot_property_comparison(
        self,
        title,
        input_left,
        output_left,
        left_title,
        left_input_label,
        left_output_label,
        input_right,
        output_right,
        right_title,
        right_input_label,
        right_output_label,
    ):
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle(title, fontsize=13, fontweight='bold')

        axes[0].plot(self.t, input_left, 'b--', lw=1.8, label=left_input_label)
        axes[0].plot(self.t, output_left, 'g', lw=2.2, label=left_output_label)
        axes[0].set_title(left_title)
        axes[0].set_xlabel("Time (s)")
        axes[0].set_ylabel("Signal Value")
        axes[0].grid(True, alpha=0.3)
        axes[0].legend()

        axes[1].plot(self.t, input_right, 'b--', lw=1.8, label=right_input_label)
        axes[1].plot(self.t, output_right, 'r', lw=2.2, label=right_output_label)
        axes[1].set_title(right_title)
        axes[1].set_xlabel("Time (s)")
        axes[1].set_ylabel("Signal Value")
        axes[1].grid(True, alpha=0.3)
        axes[1].legend()

        plt.tight_layout()
        plt.show()

    # ----------------------------
    # Property 1: time shifting
    # L{f(t-t0)u(t-t0)} = e^{-s t0} F(s)
    # ----------------------------
    def verify_time_shifting(self, inputs, t0=3.0):
        s_list = self.build_s_list()

        for name, u in inputs.items():
            print(f"\n=== Time-shifting: {name} ===")

            u_shifted = self.shift_input_interp(u, t0)

            U_s_original, _, _ = self.simulate_output_from_input(u, s_list)

            U_s_property = np.exp(-s_list * t0) * U_s_original
            H_s_property = self.H_s(s_list, U_s_property)
            h_property = self.inverse_laplace(s_list, H_s_property)

            U_s_direct, _, h_direct = self.simulate_output_from_input(u_shifted, s_list)

            input_error = self.max_abs_error(U_s_property, U_s_direct)
            output_error = self.max_abs_error(h_property, h_direct)

            print(f"Max |U_property - U_direct| = {input_error:.6e}")
            print(f"Max |h_property - h_direct| = {output_error:.6e}")

            self.plot_property_comparison(
                title=f"Time-shifting Property — {name}",
                input_left=u_shifted,
                output_left=h_property,
                left_title="Via s-domain property",
                left_input_label=f"Shifted input u(t-{t0})",
                left_output_label="Output via property",
                input_right=u_shifted,
                output_right=h_direct,
                right_title="Via direct time-domain shift",
                right_input_label=f"Shifted input u(t-{t0})",
                right_output_label="Output via direct transform",
            )

    # ----------------------------
    # Property 2: s-domain shift (frequency shifting)
    # L{e^{a t} f(t)} = F(s-a)
    # ----------------------------
    def verify_s_domain_shift(self, inputs, a_shift=0.4):
        s_list = self.build_s_list()

        for name, u in inputs.items():
            print(f"\n=== S-domain shift: {name} ===")

            u_modified = np.exp(a_shift * self.t) * u

            U_s_shifted_arg = np.array([self.laplace_transform(u, s - a_shift) for s in s_list])
            H_s_property = self.H_s(s_list, U_s_shifted_arg)
            h_property = self.inverse_laplace(s_list, H_s_property)

            U_s_direct, _, h_direct = self.simulate_output_from_input(u_modified, s_list)

            input_error = self.max_abs_error(U_s_shifted_arg, U_s_direct)
            output_error = self.max_abs_error(h_property, h_direct)

            print(f"Max |U_property - U_direct| = {input_error:.6e}")
            print(f"Max |h_property - h_direct| = {output_error:.6e}")

            self.plot_property_comparison(
                title=f"S-domain Shift Property — {name}",
                input_left=u_modified,
                output_left=h_property,
                left_title="Via property: F(s-a)",
                left_input_label=f"Modified input e^({a_shift}t)u(t)",
                left_output_label="Output via property",
                input_right=u_modified,
                output_right=h_direct,
                right_title="Via direct time-domain multiplication",
                right_input_label=f"Modified input e^({a_shift}t)u(t)",
                right_output_label="Output via direct transform",
            )

    # ----------------------------
    # Property 3: time scaling
    # L{f(a t)} = (1/a) F(s/a),   a > 0
    # ----------------------------
    def verify_time_scaling(self, inputs, a_scale=2.0):
        s_list = self.build_s_list()

        for name, u in inputs.items():
            print(f"\n=== Time-scaling: {name} ===")

            u_scaled = self.scale_time_interp(u, a_scale)

            U_s_property = (1.0 / a_scale) * np.array(
                [self.laplace_transform(u, s / a_scale) for s in s_list]
            )
            H_s_property = self.H_s(s_list, U_s_property)
            h_property = self.inverse_laplace(s_list, H_s_property)

            U_s_direct, _, h_direct = self.simulate_output_from_input(u_scaled, s_list)

            input_error = self.max_abs_error(U_s_property, U_s_direct)
            output_error = self.max_abs_error(h_property, h_direct)

            print(f"Max |U_property - U_direct| = {input_error:.6e}")
            print(f"Max |h_property - h_direct| = {output_error:.6e}")

            self.plot_property_comparison(
                title=f"Time-scaling Property — {name}",
                input_left=u_scaled,
                output_left=h_property,
                left_title="Via property: (1/a)F(s/a)",
                left_input_label=f"Scaled input u({a_scale}t)",
                left_output_label="Output via property",
                input_right=u_scaled,
                output_right=h_direct,
                right_title="Via direct time scaling",
                right_input_label=f"Scaled input u({a_scale}t)",
                right_output_label="Output via direct transform",
            )

    # ----------------------------
    # Property 4: linearity
    # L{c1 f1 + c2 f2} = c1 F1 + c2 F2
    # ----------------------------
    def verify_linearity(self, u1, u2, c1=2.0, c2=-0.5, label1="u1", label2="u2"):
        s_list = self.build_s_list()

        print(f"\n=== Linearity: {label1} and {label2} ===")

        u_combined = c1 * u1 + c2 * u2

        U1, _, _ = self.simulate_output_from_input(u1, s_list)
        U2, _, _ = self.simulate_output_from_input(u2, s_list)

        U_s_property = c1 * U1 + c2 * U2
        H_s_property = self.H_s(s_list, U_s_property)
        h_property = self.inverse_laplace(s_list, H_s_property)

        U_s_direct, _, h_direct = self.simulate_output_from_input(u_combined, s_list)

        input_error = self.max_abs_error(U_s_property, U_s_direct)
        output_error = self.max_abs_error(h_property, h_direct)

        print(f"Max |U_property - U_direct| = {input_error:.6e}")
        print(f"Max |h_property - h_direct| = {output_error:.6e}")

        self.plot_property_comparison(
            title="Linearity Property",
            input_left=u_combined,
            output_left=h_property,
            left_title="Via property: c1F1 + c2F2",
            left_input_label=f"{c1}{label1} + {c2}{label2}",
            left_output_label="Output via property",
            input_right=u_combined,
            output_right=h_direct,
            right_title="Via direct superposition in time domain",
            right_input_label=f"{c1}{label1} + {c2}{label2}",
            right_output_label="Output via direct transform",
        )


# ==========================================================
# Main
# ==========================================================
if __name__ == "__main__":
    system = SmartIrrigation(a=0.5, b=1.0, t_max=20, dt=0.01)

    inputs = {
        "Step Input": system.u_step(),
        "Exponential Input": system.u_exponential(),
    }

    # ----------------------------
    # Choose ONE property to verify
    # ----------------------------

    # system.verify_time_shifting(inputs, t0=3.0)
    system.verify_s_domain_shift(inputs, a_shift=0.4)
    # system.verify_time_scaling(inputs, a_scale=2.0)
    # system.verify_linearity(
    #     system.u_step(),
    #     system.u_exponential(),
    #     c1=2.0,
    #     c2=-0.5,
    #     label1="step",
    #     label2="exp"
    # )