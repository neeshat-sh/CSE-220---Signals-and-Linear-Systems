import numpy as np

class DiscreteSignal:
    """
    Represents a discrete-time signal.
    """
    def __init__(self, data):
        # Ensure data is a numpy array, potentially complex
        self.data = np.array(data, dtype=np.complex128)

    def __len__(self):
        return len(self.data)
        
    def pad(self, new_length):
        """
        Zero-pad or truncate signal to new_length.
        Returns a new DiscreteSignal object.
        """
        # TODO: Implement padding logic
        # Placeholder return to prevent crash
        # return DiscreteSignal(np.zeros(new_length))
        if new_length == len(self.data):
            return DiscreteSignal(self.data.copy())

        elif new_length > len(self.data):
            padded_data = np.concatenate(
                            (self.data, np.zeros(new_length - len(self.data), dtype=np.complex128))
                                        )           
            return DiscreteSignal(padded_data)

        else:  # new_length < len(self.data)
            truncated_data = self.data[:new_length]
            return DiscreteSignal(truncated_data)

    def interpolate(self, new_length):
        """
        Resample signal to new_length using linear interpolation.
        Required for Task 4 (Drawing App).
        """
        # TODO: Implement interpolation logic
        # return DiscreteSignal(np.zeros(new_length))
        N = len(self.data)
        if new_length == N:
            return DiscreteSignal(self.data.copy())
        old_axis = np.arange(start=0, stop=N)
        new_axis = np.linspace(start=0, stop=N, num=new_length, endpoint=False)
        data_real = self.data.real
        data_imag = self.data.imag
        
        real_interp = np.interp(new_axis, old_axis, data_real)
        imag_interp = np.interp(new_axis, old_axis, data_imag)
        interp_data = real_interp + 1j * imag_interp
        return DiscreteSignal(interp_data)


class DFTAnalyzer:
    """
    Performs Discrete Fourier Transform using O(N^2) method.
    """
    def compute_dft(self, signal: DiscreteSignal):
        """
        Compute DFT using naive summation.
        Returns: numpy array of complex frequency coefficients.
        """
        N = len(signal)
        # TODO: Implement Naive DFT equation
        # Placeholder: Return zeros so UI doesn't crash
        # return np.zeros(N, dtype=np.complex128)
        X = np.zeros(N, dtype=np.complex128)
        for k in range(N):
            accumulator = 0J
            for n in range(N):
                accumulator += signal.data[n] * np.exp(-1j * (2 * np.pi / N) * k * n)
            X[k] = accumulator
            
        return X

    def compute_idft(self, spectrum):
        """
        Compute Inverse DFT using naive summation.
        Returns: numpy array (time-domain samples).
        """
        # TODO: Implement Naive IDFT equation
        # return np.zeros(len(spectrum), dtype=np.complex128)
        X = spectrum
        N = len(X)
        x = np.zeros(N, dtype=np.complex128)
        for n in range(N):
            accumulator = 0J
            for k in range(N):
                accumulator += X[k] * np.exp(1j * (2 * np.pi / N) * k * n)
            x[n] = accumulator / N
        
        return x

class FFTAnalyzer(DFTAnalyzer):
    def compute_dft(self, signal: DiscreteSignal):
        N = len(signal)
        if N <= 0 or (N & (N - 1)) != 0:
            raise ValueError("FFT-based DFT requires length to be a power of 2.")
        return self._fft_recursive(signal.data)

    def _fft_recursive(self, x):
        N = len(x)
        if N == 1:
            return x.astype(np.complex128)

        E = self._fft_recursive(x[::2])
        O = self._fft_recursive(x[1::2])

        k = np.arange(N // 2)
        W = np.exp(-2j * np.pi * k / N)
        T = W * O

        X = np.empty(N, dtype=np.complex128)
        X[:N // 2] = E + T
        X[N // 2:] = E - T
        return X
        
    def compute_idft(self, spectrum):
        X = np.array(spectrum, dtype=np.complex128)
        N = len(X)
        if N <= 0 or (N & (N - 1)) != 0:
            raise ValueError("FFT-based IDFT requires length to be a power of 2.")
        
        return self._ifft_recursive(X) / N
    
    def _ifft_recursive(self, X):
        n = len(X)
        if n == 1:
            return X.astype(np.complex128)

        E = self._ifft_recursive(X[::2])
        O = self._ifft_recursive(X[1::2])

        k = np.arange(n // 2)
        W = np.exp(+2j * np.pi * k / n)   
        T = W * O

        y = np.empty(n, dtype=np.complex128)
        y[:n//2] = E + T
        y[n//2:] = E - T
        return y


class FFTAnalyzerMixedRadix(DFTAnalyzer):
    def compute_dft(self, signal: DiscreteSignal):
        x = np.asarray(signal.data, dtype=np.complex128)
        return self._fft_mixed_radix(x)

    def compute_idft(self, spectrum):
        X = np.asarray(spectrum, dtype=np.complex128)
        N = len(X)
        return np.conjugate(self._fft_mixed_radix(np.conjugate(X))) / N


    def _choose_factor(self, N: int) -> int:
        """Return a factor r of N. If N is prime, returns N."""
        if N % 2 == 0:
            return 2
        f = 3
        while f * f <= N:
            if N % f == 0:
                return f
            f += 2
        return N  # prime


    def _fft_mixed_radix(self, x: np.ndarray) -> np.ndarray:
        N = len(x)

        if N == 1:
            out = np.empty(1, dtype=np.complex128)
            out[0] = x[0]
            return out

        r = self._choose_factor(N)
        if r == N:
            return super().compute_dft(DiscreteSignal(x))

        m = N // r

        subseqs = []
        for j in range(r):
            xj = np.empty(m, dtype=np.complex128)
            for q in range(m):
                xj[q] = x[r * q + j]
            subseqs.append(xj)


        sub_ffts = []
        for j in range(r):
            Fj = self._fft_mixed_radix(subseqs[j])  
            sub_ffts.append(Fj)

        
        X = np.empty(N, dtype=np.complex128)
        for k in range(N):
            s = 0j
            km = k % m
            for j in range(r):
                twiddle = np.exp(-2j * np.pi * k * j / N)
                s += twiddle * sub_ffts[j][km]
            X[k] = s

        return X