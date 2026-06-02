import numpy as np
import matplotlib.pyplot as plt
from discrete_framework import DiscreteSignal, FFTAnalyzerMixedRadix
#implement the necessary functions here

image = plt.imread("image.png")
shifted_image = plt.imread("shifted_image.png")

plt.figure(figsize=(12, 8))

# Original Image
plt.subplot(2, 3, 1)
plt.imshow(image, cmap='gray')
plt.title("Original Image")
plt.axis('off')

# Shifted Image
plt.subplot(2, 3, 2)
plt.imshow(shifted_image, cmap='gray')
plt.title(f"Shifted Image")
plt.axis('off')


H, W = image.shape

# avoid borders: skip top 10% and bottom 10%
start_row = H // 10
end_row   = H - (H // 10)

best_r = start_row
best_var = -1.0

for r in range(start_row, end_row):
    row = image[r, :]          # the whole row r (all columns)
    v = np.var(row)          # variance of that row
    if v > best_var:
        best_var = v
        best_r = r

print("best row:", best_r, "variance:", best_var)

start_col = W // 10
end_col   = W - (W // 10)

best_c = start_col
best_var = -1.0

for c in range(start_col, end_col):
    col = image[:, c]          # the whole column c (all rows)
    v = np.var(col)          # variance of that column
    if v > best_var:
        best_var = v
        best_c = c

print("best col:", best_c, "variance:", best_var)


analyzer = FFTAnalyzerMixedRadix()

def circular_xcorr_shift(a, b, analyzer):
    """
    Returns signed shift s such that b is approximately a shifted by s (circularly).
    """
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    N = len(a)

    a = a - np.mean(a)
    b = b - np.mean(b)

    A = analyzer.compute_dft(DiscreteSignal(a))
    B = analyzer.compute_dft(DiscreteSignal(b))

    R = A * np.conjugate(B)              # spectrum of cross-correlation
    r = analyzer.compute_idft(R).real    # correlation sequence (real part)

    m = int(np.argmax(r))                # peak index

    # convert peak index to signed shift in [-N/2, N/2)
    if m > N // 2:
        m = m - N

    return m

a_row = image[best_r, :]
b_row = shifted_image[best_r, :]
dx = circular_xcorr_shift(a_row, b_row, analyzer)
print("dx =", dx)


a_col = image[:, best_c]
b_col = shifted_image[:, best_c]
dy = circular_xcorr_shift(a_col, b_col, analyzer)
print("dy =", dy)

reversed_shifted_image = np.roll(shifted_image, shift=(dy, dx), axis=(0, 1))


# Reversed Shifted Image
plt.subplot(2, 3, 3)
plt.imshow(reversed_shifted_image, cmap='gray')
plt.title("Reversed Shifted Image")
plt.axis('off')

plt.tight_layout()
plt.show()
