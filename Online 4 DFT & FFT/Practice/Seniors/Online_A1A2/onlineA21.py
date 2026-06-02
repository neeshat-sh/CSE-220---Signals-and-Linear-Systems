import numpy as np
from discrete_framework import DiscreteSignal, FFTAnalyzerMixedRadix

# Example usage
x = 123
y = 456

#converting to digit arrays(discrete signal)
x_digits = [int(digit) for digit in str(x)]

y_digits = [int(digit) for digit in str(y)]


x_signal = DiscreteSignal(x_digits)
y_signal = DiscreteSignal(y_digits)

N = len(x_digits) + len(y_digits) - 1

x_signal = x_signal.pad(N)
y_signal = y_signal.pad(N)

analyzer = FFTAnalyzerMixedRadix()

X = analyzer.compute_dft(x_signal)
Y = analyzer.compute_dft(y_signal)

XY = X * Y

x_conv_y = analyzer.compute_idft(XY) 

coeffs = np.rint(x_conv_y.real).astype(int)
carry = 0
for i in range(len(coeffs) - 1, -1, -1):
    total = coeffs[i] + carry
    coeffs[i] = total % 10
    carry = total // 10
    
if carry > 0:
    carry_digits = [int(d) for d in str(carry)]
    result_digits = carry_digits + coeffs.tolist()
else:
    result_digits = coeffs.tolist()
    
    
print(result_digits)

