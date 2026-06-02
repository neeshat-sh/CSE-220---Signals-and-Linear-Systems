import numpy as np
import matplotlib.pyplot as plt

# =====================================================
# Abstract Base Class for Continuous-Time Signals
# =====================================================
class ContinuousSignal:
    """
    Abstract base class for all continuous-time signals.
    Every signal must be defined over a time axis t.
    """

    def __init__(self, t):
        self.t = t

    def values(self):
        """
        Returns the signal values evaluated over time axis t.
        Must be implemented by subclasses.
        """
        raise NotImplementedError("Subclasses must implement this method.")

    def plot(self, title="Signal"):
        """
        Plot the signal in the time domain.
        """
        plt.plot(self.t, self.values())
        plt.xlabel("Time (t)")
        plt.ylabel("Amplitude")
        plt.title(title)
        plt.grid(True)
        plt.show()


# =====================================================
# Signal Generator Class
# =====================================================
class SignalGenerator(ContinuousSignal):
    """
    Generates various continuous-time signals.
    Each method returns a numpy array of signal samples.
    """

    def sine(self, amplitude, frequency):
        """Generate a sine wave."""
        # pass
        A = amplitude
        pi = np.pi
        f = frequency
        t = self.t
        return A * np.sin(2 * pi * f * t)

    def cosine(self, amplitude, frequency):
        """Generate a cosine wave."""
        # pass
        A = amplitude
        pi = np.pi
        f = frequency
        t = self.t
        return A * np.cos(2 * pi * f * t)

    def square(self, amplitude, frequency):
        """Generate a square wave using sign of sine."""
        # pass
        A = amplitude
        pi = np.pi
        f = frequency
        t = self.t
        return A * np.sign(np.sin(2 * pi * f * t))

    def sawtooth(self, amplitude, frequency):
        """Generate a sawtooth wave."""
        # pass
        A = amplitude
        pi = np.pi
        f = frequency
        t = self.t
        return A * (2 * (f * t - np.floor(0.5 + f * t)))

    def triangle(self, amplitude, frequency):
        """Generate a triangle wave."""
        # pass
        A = amplitude
        pi = np.pi
        f = frequency
        t = self.t
        return (2 * A / pi) * np.arcsin(np.sin(2 * pi * f * t))

    def cubic(self, coefficient):
        """Generate a cubic polynomial signal."""
        # pass
        c = coefficient
        t = self.t
        return c * (t ** 3)

    def parabolic(self, coefficient):
        """Generate a parabolic signal."""
        # pass
        c = coefficient
        t = self.t
        return c * (t ** 2)

    def rectangular(self, width):
        """Generate a rectangular window centered at t=0."""
        # pass
        t = self.t
        return np.where(np.abs(t) <= (width/2), 1.0, 0.0)

    def pulse(self, start, end):
        """Generate a finite pulse active between start and end."""
        # pass
        t = self.t
        return np.where((start <= t) & (t <= end), 1.0, 0.0)


# =====================================================
# Composite Signal Class
# =====================================================
class CompositeSignal(ContinuousSignal):
    """
    Combines multiple signals into a single composite signal.
    """

    def __init__(self, t):
        super().__init__(t)
        self.components = []

    def add_component(self, signal):
        """
        Add a signal component to the composite signal.
        """
        # pass
        self.components.append(signal)

    def values(self):
        """
        Sum all signal components.
        """
        # pass
        composite_signal = np.zeros_like(self.t, dtype=float)
        for component in self.components:
            composite_signal += component
            
        return composite_signal
        


# =====================================================
# Continuous Fourier Transform Analyzer
# =====================================================
class CFTAnalyzer:
    """
    Computes the Continuous Fourier Transform (CFT)
    using numerical integration (np.trapz).
    """

    def __init__(self, signal, t, frequencies):
        self.signal = signal
        self.t = t
        self.frequencies = frequencies

    def compute_cft(self):
        """
        Compute real and imaginary parts of the CFT.
        """
        # pass
        x_t = self.signal.values()
        t = self.t
        f = self.frequencies
        
        real = np.empty_like(f, dtype=float)
        imag = np.empty_like(f, dtype=float)
        
        for k, fk in enumerate(f):
            real[k] = np.trapezoid(x_t * np.cos(2 * np.pi * fk * t), t)
            imag[k] = -np.trapezoid(x_t * np.sin(2 * np.pi * fk * t), t)
            
        return (real, imag)

    def plot_spectrum(self):
        """
        Plot magnitude spectrum of the signal.
        """
        # pass
        real, imag = self.compute_cft()
        
        magnitude = np.sqrt((real ** 2) + (imag ** 2))
        
        plt.plot(self.frequencies, magnitude)
        plt.xlabel("Frequency")
        plt.ylabel("Magnitude")
        plt.title("CFT Magnitude Spectrum")
        plt.grid(True)
        plt.show()



# =====================================================
# Inverse Continuous Fourier Transform
# =====================================================
class InverseCFT:
    """
    Reconstructs time-domain signal using ICFT.
    """

    def __init__(self, spectrum, frequencies, t):
        self.spectrum = spectrum
        self.frequencies = frequencies
        self.t = t

    def reconstruct(self):
        """
        Perform inverse CFT using numerical integration.
        """
        # pass
        real, imag = self.spectrum
        f = self.frequencies
        t = self.t
        
        x_reconstructed = np.empty_like(t, dtype=float)
        
        # Inverse CFT uses X(f) * e^{j2πft}. Expanding (real + j*imag)(cos + j*sin)
        # gives real*cos - imag*sin (since j^2 = -1). The minus ensures correct
        # reconstruction of the real signal.
        for i, tn in enumerate(t):
            x_reconstructed[i] = np.trapezoid(real * np.cos(2 * np.pi * f * tn) 
                                               - imag * np.sin(2 * np.pi * f * tn), f)
        
        return x_reconstructed

# =====================================================
# Main Execution (Task 1)
# =====================================================
t = np.linspace(-4, 4, 3000)
gen = SignalGenerator(t)

composite = CompositeSignal(t)
composite.add_component(gen.sine(2, 1))
composite.add_component(gen.cosine(0.5, 3))
composite.add_component(gen.square(1, 1))
composite.add_component(gen.cubic(1) * gen.rectangular(2))

composite.plot("Composite Signal")

frequencies = np.linspace(-10, 10, 1000)
cft = CFTAnalyzer(composite, t, frequencies)
cft.plot_spectrum()

icft = InverseCFT(cft.compute_cft(), frequencies, t)
x_rec = icft.reconstruct()

plt.plot(t, composite.values(), label="Original")
plt.plot(t, x_rec, '--', label="Reconstructed")
plt.legend()
plt.title("Reconstruction using ICFT")
plt.show()
