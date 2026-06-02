import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from discrete_framework import DiscreteSignal, FFTAnalyzerMixedRadix

image = Image.open("encrypted_image.tiff")

# Convert the image to a NumPy array
encrypted_image = np.array(image)

plt.figure(figsize=(8, 6))

# Encrypted image
plt.subplot(1, 2, 1)
plt.imshow(encrypted_image, cmap='gray')
plt.title("Encrypted Image")
plt.axis('off')


rows = len(encrypted_image)
cols = len(encrypted_image[0])

min_val = None
min_row = 0
min_col = 0

for r in range(rows):
    for c in range(cols):
        val = int(encrypted_image[r][c])
        if (min_val is None) or (val < min_val):
            min_val = val
            min_row = r
            
key_row_idx = min_row

analyzer = FFTAnalyzerMixedRadix()

key_row = encrypted_image[key_row_idx].astype(np.float64)
H = analyzer.compute_dft(DiscreteSignal(key_row)) 

eps = 1e-12

decrypted = np.empty((rows, cols), dtype=np.float64)

for r in range(rows):
    if r == key_row_idx:
        decrypted[r] = encrypted_image[r].astype(np.float64)
        continue

    enc_row = encrypted_image[r].astype(np.float64)

    E = analyzer.compute_dft(DiscreteSignal(enc_row)) 

    X = np.zeros_like(E, dtype=np.complex128)
    # mask = np.abs(H) > eps
    X = E / H  

    dec_row = analyzer.compute_idft(X).real
    decrypted[r] = dec_row


# Decrypted image
plt.subplot(1, 2, 2)
plt.imshow(decrypted, cmap='gray')
plt.title("Decrypted Image")
plt.axis('off')

plt.show()