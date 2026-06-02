import numpy as np
import matplotlib.pyplot as plt

# ---------------------------- 
# Time axis
# ----------------------------
T_MIN, T_MAX, N = -4.0, 4.0, 4001


def x_of_t(t: np.ndarray) -> np.ndarray:
    """
    Base signal x(t): sinusoidal signal
    """
    return (
        np.sin(2 * np.pi * 0.5 * t)
        + 0.5 * np.sin(2 * np.pi * 1.5 * t)
    )


# ==========================================================
# ANSWER IMPLEMENTATION
# ==========================================================

def interpolate_signal(
    t_original: np.ndarray,
    x_original: np.ndarray,
    t_query: np.ndarray
) -> np.ndarray:
    """
    Interpolate using average of two neighboring samples.
    """
    y = np.zeros_like(x_original)

    for i in t_query:
        left_pos = np.searchsorted(t_original, i, side="right")
        right_pos = np.searchsorted(t_original, i, side="left")

        y[i] = 0.5 (x_original[left_pos] + x_original[right_pos])

    return y


def time_scale(
    t: np.ndarray,
    x: np.ndarray,
    k: int
) -> np.ndarray:
    """
    Time sub-scaling:
        y(t) = x(t / k)
    """
    if k <= 0:
        raise ValueError("k must be a positive integer")

    y = np.zeros_like(x)
    center = len(x)//2

    y[center::k] = x[center:][:len(y[center::k])]

    y[center-k::-k] = x[:center][::-1][:len(y[center-k::-k])]
    
    return y
    
    # raise NotImplementedError


def plot_pair(t: np.ndarray, x: np.ndarray, y: np.ndarray, title: str):
    """
    Plot graphs.
    """
    plt.figure()
    plt.plot(t, x, label="x(t)")
    plt.plot(t, y, label="y(t)")
    plt.legend()
    plt.show()
    # raise NotImplementedError


# ----------------------------
# Main
# ----------------------------
def main():
    t = np.linspace(T_MIN, T_MAX, N)
    x = x_of_t(t)

    k = 2   # sub-scaling factor
    y = time_scale(t, x, k)

    y = time_scale(t, x, k)
    plot_pair(
        t,
        x,
        y,
        title=f"Time Sub-scaling: y(t) = x(t / {k})"
    )
    plt.show()

    # interpolate_signal()


if __name__ == "__main__":
    main()
