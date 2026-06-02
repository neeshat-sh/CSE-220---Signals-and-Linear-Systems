import numpy as np
import matplotlib.pyplot as plt
from imageio import imread

# =====================================================
# Continuous Image Class
# =====================================================
class ContinuousImage:
    """
    Represents an image as a continuous 2D signal.
    """
    def __init__(self, image_path):
        self.image = imread(image_path, mode='L')
        self.image = self.image / np.max(self.image)

        # Define continuous spatial axes
        self.x = np.linspace(-1, 1, self.image.shape[1]) # W columns
        self.y = np.linspace(-1, 1, self.image.shape[0]) # H rows

    def show(self, title="Image"):
        plt.imshow(self.image, cmap='gray')
        plt.title(title)
        plt.axis('off')
        plt.show()


# =====================================================
# 2D Continuous Fourier Transform Class
# =====================================================
class CFT2D:
    """
    Computes 2D Continuous Fourier Transform
    using separability and numerical integration.
    """

    def __init__(self, image_obj:ContinuousImage):
        self.I = image_obj.image
        self.x = image_obj.x
        self.y = image_obj.y
        
        self.real = None
        self.imag = None

    def compute_cft(self):
        """
        Compute real and imaginary parts of 2D CFT.
        """
        # pass
        I = self.I
        x = self.x
        y = self.y
        
        u_vals = np.linspace(-1, 1, 225)
        v_vals = np.linspace(-1, 1, 225)
        
        # (rows, columns) = (v, u)
        real = np.empty((len(v_vals), len(u_vals)), dtype=float)
        imag = np.empty((len(v_vals), len(u_vals)), dtype=float)
        
        # H, W = I.shape
        X = x[None, :]      # row vector [ x0  x1  x2  ...  x(W-1) ]  # (1, W)         
        Y = y[:, None]      # column vector [ y0 ]                    # (H, 1) 
                                        #   [ y1 ]
                                        #   [ y2 ]
                                        #   [ ...]
                                        #   [ y(H-1) ]
                                                                        
        for iv, v in enumerate(v_vals):
            for iu, u in enumerate(u_vals):
                phase = 2 * np.pi * (u * X + v * Y)   # (H, W)

                # Real: ∬ I(x,y) cos(2π(ux+vy)) dx dy
                integrand_real = I * np.cos(phase)
                temp_real = np.trapezoid(integrand_real, x, axis=1)  # integrate over x -> (H,)
                real[iv, iu] = np.trapezoid(temp_real, y)            # integrate over y -> scalar

                # Imag: -∬ I(x,y) sin(2π(ux+vy)) dx dy
                integrand_imag = I * np.sin(phase)
                temp_imag = np.trapezoid(integrand_imag, x, axis=1)
                imag[iv, iu] = -np.trapezoid(temp_imag, y)
        
        self.real = real
        self.imag = imag
        
        return real, imag

                
    def plot_magnitude(self):
        """
        Plot log-scaled magnitude spectrum.
        """
        # pass
        if(self.real is None):
            self.compute_cft()
        
        mag = np.sqrt(self.real**2 + self.imag**2)
        log_mag = np.log1p(mag)

        plt.figure(figsize=(5,5))
        plt.imshow(log_mag, cmap="inferno")
        plt.title("2D CFT Magnitude Spectrum")
        plt.axis("off")
        plt.tight_layout()
        plt.show()


# =====================================================
# Frequency Filtering
# =====================================================
class FrequencyFilter:
    def low_pass(self, real, imag, cutoff):
        rows, cols = real.shape
        cx, cy = rows//2, cols//2

        for i in range(rows):
            for j in range(cols):
                if np.sqrt((i-cx)**2 + (j-cy)**2) > cutoff:
                    real[i,j] = 0
                    imag[i,j] = 0
        return real, imag
    
# =====================================================
# Inverse 2D Continuous Fourier Transform
# =====================================================
class InverseCFT2D:
    """
    Reconstructs image from 2D frequency spectrum.
    """

    def __init__(self, real, imag, x, y):
        self.real=real 
        self.imag = imag
        self.x = x
        self.y = y

    def reconstruct(self):
        """
        Perform inverse 2D CFT using numerical integration.
        """
        # pass
        real = self.real
        imag = self.imag
        x = self.x
        y = self.y

        u_vals = np.linspace(-1, 1, real.shape[1])  # along x-frequency axis
        v_vals = np.linspace(-1, 1, real.shape[0])  # along y-frequency axis

        reconstructed = np.zeros((len(y), len(x)), dtype=float)

        # For each spatial point (x_i, y_j)
        for j, yj in enumerate(y):
            for i, xi in enumerate(x):

                # Build the integrand over (v,u) grid:
                # phase = 2π( u*xi + v*yj )
                # Use broadcasting: v as (rows,1), u as (1,cols)
                
                U = u_vals[None, :]    # shape (1, Nu)
                V = v_vals[:, None]    # shape (Nv, 1)
                
                ux = U * xi            # shape (1, Nu)
                vy = V * yj            # shape (Nv, 1)
                
                phase_argument = ux + vy   # shape (Nv, Nu)
                
                phase = 2 * np.pi * phase_argument

                # (real+jimag)(cosθ+jsinθ)
                # real⋅cosθ−imag⋅sinθ
                integrand = real * np.cos(phase) - imag * np.sin(phase)

                # Double integral: integrate over u, then over v
                inner = np.trapezoid(integrand, u_vals, axis=1)
                reconstructed[j, i] = np.trapezoid(inner, v_vals)

        # Optional: keep values in display range
        reconstructed = np.clip(reconstructed, 0, 1)

        return reconstructed


# =====================================================
# Main Execution (Task 2)
# =====================================================
img = ContinuousImage("noisy_image.png")
img.show("Original Image")

cft2d = CFT2D(img)
real, imag = cft2d.compute_cft()
cft2d.plot_magnitude()

filt = FrequencyFilter()
real_f, imag_f = filt.low_pass(real, imag, cutoff=40)

icft2d = InverseCFT2D(real_f, imag_f, img.x, img.y)
denoised = icft2d.reconstruct()

plt.imshow(denoised, cmap='gray')
plt.title("Reconstructed (Denoised) Image")
plt.axis('off')
plt.show()