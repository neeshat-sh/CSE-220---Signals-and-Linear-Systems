import math
import cmath
import numpy as np
from discrete_framework import DiscreteSignal, FFTAnalyzerMixedRadix

analyzer = FFTAnalyzerMixedRadix()

def fft(a):
    # pass
    return analyzer.compute_dft(DiscreteSignal(a))

def ifft(a):
    # pass
    return analyzer.compute_idft(a)


def weighted_polynomial_multiply(p, q, w):
    """
    Computes r = (p * w) convolved with q  (linear convolution)
    where (p*w) is elementwise multiplication.
    """
    if len(p) != len(w):
        raise ValueError("w must have the same length as p")

    N = len(p) + len(q) - 1

    p = np.asarray(p, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)

    # elementwise weighting, then zero-pad to N
    pw_sig = DiscreteSignal(p * w).pad(N)
    q_sig  = DiscreteSignal(q).pad(N)

    # FFT -> multiply -> IFFT
    PW = fft(pw_sig.data)
    Q  = fft(q_sig.data)
    Rk = PW * Q
    r  = ifft(Rk).real

    # round to nearest integer coefficients
    return np.rint(r).astype(int)
    
if __name__ == "__main__":
    p = [1, 3, 2, 6, 7]
    q = [4,1]
    w = [3, 2, 1, 5, 6]
 

    R = weighted_polynomial_multiply(p, q, w)

    print("Result:", R)