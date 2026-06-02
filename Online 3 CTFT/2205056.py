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
    
    def gaussian(self, a):
        t = self.t
        return np.exp(-a * (t ** 2))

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
        composite_signal = np.zeros_like(self.t, dtype=complex)
        for component in self.components:
            composite_signal += component
            
        return composite_signal
        


# =====================================================
# Continuous Fourier Transform Analyzer
# =====================================================
class CFTAnalyzer:
    def __init__(self, signal, t, frequencies):
        self.signal = signal
        self.t = t
        self.frequencies = frequencies

    def compute_cft(self):
        x_t = self.signal.values().astype(complex)
        real_part = np.zeros(len(self.frequencies), dtype=float)
        imag_part = np.zeros(len(self.frequencies), dtype=float)

        for i, f in enumerate(self.frequencies):
            cos_component = np.cos(2 * np.pi * f * self.t)
            sin_component = np.sin(2 * np.pi * f * self.t)

            # Full complex integrand: x(t) * e^{-j2pift}
            integrand = x_t * (cos_component - 1j * sin_component)

            # Integrate real and imaginary parts separately
            real_part[i] = np.trapezoid(integrand.real, self.t)
            imag_part[i] = np.trapezoid(integrand.imag, self.t)

        return (real_part, imag_part)


    def plot_spectrum(self):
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
    def __init__(self, spectrum, frequencies, t):
        self.spectrum = spectrum
        self.frequencies = frequencies
        self.t = t

    def reconstruct(self):
        real_spectrum = self.spectrum[0]
        imag_spectrum = self.spectrum[1]
        reconstructed_signal = np.zeros(len(self.t)).astype(complex)
        for i, t_val in enumerate(self.t):
            cos_basis = np.cos(2 * np.pi * self.frequencies * t_val)
            sin_basis = np.sin(2 * np.pi * self.frequencies * t_val)
            real_integrand = real_spectrum * cos_basis - imag_spectrum * sin_basis
            imag_integrand = real_spectrum * sin_basis + imag_spectrum * cos_basis

            real_val = np.trapezoid(real_integrand, self.frequencies)
            imag_val = np.trapezoid(imag_integrand, self.frequencies)

            reconstructed_signal[i] = real_val + 1j * imag_val
            
        return reconstructed_signal


class _SignalWrapper(ContinuousSignal):
    def __init__(self, t, vals):
        super().__init__(t)
        self._vals = vals
    def values(self):
        return self._vals


class MSE:
    def __init__(self, frequencies):
        self.frequencies = frequencies
        
    def mseMagnitude(self, X_real, X_imag, Y_real, Y_imag):
        X_mag = np.sqrt(X_real**2 + X_imag**2)
        Y_mag = np.sqrt(Y_real**2 + Y_imag**2)
        mse_mag = np.mean((X_mag - Y_mag)**2)
        
        return mse_mag
    
    def msePhase(self, X_real, X_imag, Y_real, Y_imag):
        X_phase = np.arctan2(X_imag, X_real)
        Y_phase = np.arctan2(Y_imag, Y_real)
        
        phase_err = Y_phase - X_phase
        phase_err = (phase_err + np.pi) % (2*np.pi) - np.pi
        mse_phase = np.mean(phase_err**2)
        
        return mse_phase
        

# =====================================================
# Main Execution (Task 1)
# =====================================================
t = np.linspace(-5, 5, 2000)
gen = SignalGenerator(t)
gen_sin = SignalGenerator(4 * t)

a = 0.5
fcos = 2 / np.pi
cosine = CompositeSignal(t)
cosine.add_component(gen.cosine(a, fcos))
# cosine.plot("cos")

fsine = 3 / np.pi
sine = CompositeSignal(t)
sine.add_component(gen.sine(a, fsine))
# sine.plot("sin")

x_values = cosine.values() + sine.values()
x = _SignalWrapper(t, x_values)
x.plot("x")

dt = t[1] - t[0]
y1_values = np.gradient(x.values(), dt)
y1 = _SignalWrapper(t, y1_values)
# y1.plot("y1")

y2_values = np.gradient(y1.values(), dt)
y2 = _SignalWrapper(t, y2_values)
# y2.plot("y2")

y3_values = np.gradient(y2.values(), dt)
y3 = _SignalWrapper(t, y3_values)
# y3.plot("y2")

frequencies = np.linspace(-10, 10, 1000)
cft_x = CFTAnalyzer(x, t, frequencies)
cft_y1 = CFTAnalyzer(y1, t, frequencies)
cft_y2 = CFTAnalyzer(y2, t, frequencies)
cft_y3 = CFTAnalyzer(y3, t, frequencies)

X_r, X_i = cft_x.compute_cft()
Y1_r, Y1_i = cft_y1.compute_cft()
Y2_r, Y2_i = cft_y2.compute_cft()
Y3_r, Y3_i = cft_y3.compute_cft()

X = X_r + 1j * X_i
Y1 = Y1_r + 1j * Y1_i
Y2 = Y2_r + 1j * Y2_i
Y3 = Y3_r + 1j * Y3_i

X_j2pif = 1j * 2 * np.pi * frequencies * X
X_j2pif_2 = ((1j * 2 * np.pi * frequencies) ** 2) * X
X_j2pif_3 = ((1j * 2 * np.pi * frequencies) ** 3) * X

mse = MSE(frequencies)
mse_mag1 = mse.mseMagnitude(X_j2pif.real, X_j2pif.imag, Y1.real, Y1.imag)
mse_mag2 = mse.mseMagnitude(X_j2pif_2.real, X_j2pif_2.imag, Y2.real, Y2.imag)
mse_mag3 = mse.mseMagnitude(X_j2pif_3.real, X_j2pif_3.imag, Y3.real, Y3.imag)

mse_phase1 = mse.msePhase(X_j2pif.real, X_j2pif.imag, Y1.real, Y1.imag)
mse_phase2 = mse.msePhase(X_j2pif_2.real, X_j2pif_2.imag, Y1.real, Y1.imag)
mse_phase3 = mse.msePhase(X_j2pif_3.real, X_j2pif_3.imag, Y1.real, Y1.imag)

print("1st Derivative: ")
print(mse_mag1, mse_phase1)
print("2nd Derivative: ")
print(mse_mag2, mse_phase2)
print("3rd Derivative: ")
print(mse_mag3, mse_phase3)


# ---------------------------------- 
plt.figure(figsize=(10, 4))
plt.plot(frequencies, np.abs(Y1), label="|Y1|")
plt.plot(frequencies, np.abs(X_j2pif), '--', label="|j2πfX(f)|")
plt.title("Y1 MAG Compare")
plt.legend()
plt.grid(True)
plt.show()

plt.figure(figsize=(10, 4))
plt.plot(frequencies, np.angle(Y1), label="<Y1")
plt.plot(frequencies, np.angle(X_j2pif), '--', label="<j2πfX(f)")
plt.title("Y1 PHASE Compare")
plt.legend()
plt.grid(True)
plt.show()




# ---------------------------------- 
plt.figure(figsize=(10, 4))
plt.plot(frequencies, np.abs(Y2), label="|Y2|")
plt.plot(frequencies, np.abs(X_j2pif_2), '--', label="|(j2πf)^2 X(f)|")
plt.title("Y2 MAG Compare")
plt.legend()
plt.grid(True)
plt.show()

plt.figure(figsize=(10, 4))
plt.plot(frequencies, np.angle(Y2), label="<Y2")
plt.plot(frequencies, np.angle(X_j2pif_2), '--', label="<(j2πf)^2 X(f)")
plt.title("Y2 PHASE Compare")
plt.legend()
plt.grid(True)
plt.show()



# ---------------------------------- 
plt.figure(figsize=(10, 4))
plt.plot(frequencies, np.abs(Y3), label="|Y3|")
plt.plot(frequencies, np.abs(X_j2pif_3), '--', label="|(j2πf)^3 X(f)|")
plt.title("Y3 MAG Compare")
plt.legend()
plt.grid(True)
plt.show()

plt.figure(figsize=(10, 4))
plt.plot(frequencies, np.angle(Y3), label="<Y3")
plt.plot(frequencies, np.angle(X_j2pif_3), '--', label="<(j2πf)^3 X(f)")
plt.title("Y3 PHASE Compare")
plt.legend()
plt.grid(True)
plt.show()