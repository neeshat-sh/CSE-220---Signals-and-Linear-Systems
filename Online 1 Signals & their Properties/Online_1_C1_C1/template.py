import numpy as np
import matplotlib.pyplot as plt

T_MIN, T_MAX, N = -4.0, 4.0, 4001

def build_x_of_t(t: np.ndarray) -> np.ndarray:
    """
    Base signal x(t).
    """
    # Combination of components (can be replaced)
    # 1) Triangular pulse centered at 0
    tri0 = np.zeros_like(t, dtype=float)
    m0 = np.abs(t) <= 1.0
    tri0[m0] = 1.0 - np.abs(t[m0])

    # 2) Windowed ramp (odd-ish component)
    ramp = np.zeros_like(t, dtype=float)
    m1 = np.abs(t) <= 1.0
    ramp[m1] = t[m1]

    # 3) Shifted triangular pulse (breaks symmetry)
    tri_shift = np.zeros_like(t, dtype=float)
    u = t - 1.2
    m2 = np.abs(u) <= 1.0
    tri_shift[m2] = 1.0 - np.abs(u[m2])

    return tri0 + 0.6 * ramp + 0.4 * tri_shift


def time_reverse(x: np.ndarray) -> np.ndarray:
    """
    Given samples x(t), return samples of x(-t)
    """
    # raise NotImplementedError
    return x[::-1]


def even_odd_decompose(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Must call time_reverse(...) inside this function.
    """
    # raise NotImplementedError
    xr = time_reverse(x)
    x_e = (x + xr) / 2
    x_o = (x - xr) / 2
    return x_e, x_o

def time_shift_signal(x : np.ndarray, k : int) -> np.ndarray:
    # implement this function
    y = np.zeros_like(x)
    if k == 0:
        y[:] = x[:]
    elif k > 0:
        y[k:] = x[:-k]
    elif k < 0:
        y[:k] = x[-k:]
    return y
    # None



# ----------------------------
# Provided plotting (do not modify)
# ----------------------------
def plot_three(t: np.ndarray, x: np.ndarray, xe: np.ndarray, xo: np.ndarray):
    plt.figure()
    plt.plot(t, x, label="x(t)")
    plt.plot(t, xe, label="xe(t)")
    plt.plot(t, xo, label="xo(t)")
    plt.title("Even–Odd Decomposition")
    plt.xlabel("t")
    plt.ylabel("Amplitude")
    plt.grid(True)
    plt.legend()


def plot_pair(t: np.ndarray, x: np.ndarray, xr: np.ndarray):
    plt.figure()
    plt.plot(t, x, label="x(t)")
    plt.plot(t, xr, label="x(-t)")
    plt.title("Time Reversal")
    plt.xlabel("t")
    plt.ylabel("Amplitude")
    plt.grid(True)
    plt.legend()

def plot_pair_scaled(t: np.ndarray, x: np.ndarray, x_scaled: np.ndarray, scale: int):
    plt.figure()
    plt.plot(t, x, label="x(t)")
    plt.plot(t, x_scaled, label="x_scaled(t/" + str(scale) + ")")
    plt.title("x_scaled")
    plt.xlabel("t")
    plt.ylabel("Amplitude")
    plt.grid(True)
    plt.legend()


def time_scale_signal(x : np.ndarray, k : int) -> np.ndarray:
    # implement this function
    if k <= 0:
        raise ValueError("k must be a positive integer")

    y = np.zeros_like(x)
    center = len(x)//2

    # right (include center)
    y[center::k] = x[center:][:len(y[center::k])]

    # left (exclude center)
    y[center-k::-k] = x[:center][::-1][:len(y[center-k::-k])]
    
    # print(y)
    
    return y
    # None

# ----------------------------
# Main (provided)
# ----------------------------
def main():
    t = np.linspace(T_MIN, T_MAX, N)
    x = build_x_of_t(t)

    # Compute time reverse and even odd components
    # xr = time_reverse(x)
    # xe, xo = even_odd_decompose(x)
    
    # print("Reconstruction check:", np.allclose(x, xe + xo))
    # print("Even symmetry check:", np.allclose(xe, xe[::-1]))
    # print("Odd symmetry check:", np.allclose(xo, -xo[::-1]))
    
    # Plot x(t), x(-t), xe(t) and xo(t) using the previously defined functions
    # plot_pair(t, x, xr)
    # plot_three(t, x, xe, xo)
    
    # scale = 2
    # x_scaled = time_scale_signal(x, scale)
    # plt.figure()
    # plt.plot(t, x_scaled, label="x_scaled(t/" + str(scale) + ")")
    # plt.figure()
    # plt.plot(t,x,label="x(t)")
    # plt.show()
    
    


if __name__ == "__main__":
    main()