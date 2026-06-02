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
        self.x = np.linspace(-1, 1, self.image.shape[1]) 
        self.y = np.linspace(-1, 1, self.image.shape[0]) 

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
        
        real = np.empty((len(v_vals), len(u_vals)), dtype=float)
        imag = np.empty((len(v_vals), len(u_vals)), dtype=float)
        
        X = x[None, :]        
        Y = y[:, None] 
                                                                        
        for iv, v in enumerate(v_vals):
            for iu, u in enumerate(u_vals):
                phase = 2 * np.pi * (u * X + v * Y)  
               
                integrand_real = I * np.cos(phase)
                temp_real = np.trapezoid(integrand_real, x, axis=1)  
                real[iv, iu] = np.trapezoid(temp_real, y)            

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

        u_vals = np.linspace(-1, 1, real.shape[1])  
        v_vals = np.linspace(-1, 1, real.shape[0])  

        reconstructed = np.zeros((len(y), len(x)), dtype=float)

        
        for j, yj in enumerate(y):
            for i, xi in enumerate(x):
                U = u_vals[None, :]    
                V = v_vals[:, None]    
                
                ux = U * xi           
                vy = V * yj           
                
                phase_argument = ux + vy   
                
                phase = 2 * np.pi * phase_argument

                integrand = real * np.cos(phase) - imag * np.sin(phase)

                inner = np.trapezoid(integrand, u_vals, axis=1)
                reconstructed[j, i] = np.trapezoid(inner, v_vals)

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