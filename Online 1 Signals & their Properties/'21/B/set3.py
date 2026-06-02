import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple

INF = 8

def plot(
        signal, 
        title=None, 
        y_range=(-1, 3), 
        figsize = (8, 3),
        x_label='n (Time Index)',
        y_label='x[n]',
        saveTo=None
    ):
    plt.figure(figsize=figsize)
    plt.xticks(np.arange(-INF, INF + 1, 1))
    
    y_range = (y_range[0], max(np.max(signal), y_range[1]) + 1)
    # set y range of 
    plt.ylim(*y_range)
    plt.stem(np.arange(-INF, INF + 1, 1), signal)
    plt.title(title)
    plt.xlabel(x_label)
    plt.ylabel(y_label)
    plt.grid(True)
    if saveTo is not None:
        plt.savefig(saveTo)
    # plt.show()

def init_signal():
    return np.zeros(2 * INF + 1)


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

def time_scale_signal_interpolate(x : np.ndarray, k : int) -> np.ndarray:
    # implement this function
    y = time_scale_signal(x, k)

    N = len(y)
    n = np.arange(N)
    center = N // 2
    t = n - center

    known_mask = (t % k == 0)
    missing_mask = ~known_mask

    known_idx = n[known_mask]

    # Find insertion positions
    left_pos = np.searchsorted(known_idx, n, side="right") - 1
    right_pos = np.searchsorted(known_idx, n, side="left")

    # Boolean masks for edge cases
    no_left = left_pos < 0                 # indices before first known
    no_right = right_pos >= len(known_idx) # indices after last known

    # Clip for safe indexing
    left_pos_clipped = np.clip(left_pos, 0, len(known_idx)-1)
    right_pos_clipped = np.clip(right_pos, 0, len(known_idx)-1)

    left_idx = known_idx[left_pos_clipped]
    right_idx = known_idx[right_pos_clipped]

    # Gather neighbor values
    left_vals = y[left_idx]
    right_vals = y[right_idx]

    # Apply your rule: if no left neighbor, use 0; if no right neighbor, use 0
    left_vals = np.where(no_left, 0.0, left_vals)
    right_vals = np.where(no_right, 0.0, right_vals)

    # Compute simple average
    avg_vals = (left_vals + right_vals) / 2.0

    # Fill only missing values
    y[missing_mask] = avg_vals[missing_mask]
    
    print(y)
    return y
    # None


def main():
    img_root = 'images'
    signal = init_signal()
    signal[INF] = 1
    signal[INF+1] = .5
    signal[INF-1] = 2
    signal[INF + 2] = 1
    signal[INF - 2] = .5

    plot(signal, title='Original Signal(x[n])', saveTo=f'{img_root}/x[n].png')
    plot(time_scale_signal(signal, 3), title='x[n/3]', saveTo=f'{img_root}/x[n divided by 3].png')
    plot(time_scale_signal(signal, 1), title='x[n/1]', saveTo=f'{img_root}/x[n divided by 1].png')
    plot(time_scale_signal_interpolate(signal, 3), title='x[n/3] with interpolation', saveTo=f'{img_root}/x[n divided by 3]_with_interpolation.png')
    plot(time_scale_signal_interpolate(signal, 1), title='x[n/1] with interpolation', saveTo=f'{img_root}/x[n divided by 1]_with_interpolation.png')

main()
