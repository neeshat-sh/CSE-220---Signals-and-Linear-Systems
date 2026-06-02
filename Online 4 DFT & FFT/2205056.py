import numpy as np
from discrete_framework import DiscreteSignal, FFTAnalyzerMixedRadix

x_digits = [9, 9, 9]
y_digits = [9, 9]

x = DiscreteSignal(x_digits)
y = DiscreteSignal(y_digits)

N = len(x_digits) + len(y_digits) - 1

x = x.pad(N)
y = y.pad(N)

analyzer = FFTAnalyzerMixedRadix()

X = analyzer.compute_dft(x)
Y = analyzer.compute_dft(y)

XY = X * Y

x_conv_y = analyzer.compute_idft(XY) 

coeffs = np.round(x_conv_y.real).astype(int)

carry = 0
for i in range(0, len(coeffs)):
    total = coeffs[i] + carry
    coeffs[i] = total % 10
    carry = total // 10
    
if carry > 0:
    carry_digits = [int(d) for d in str(carry)]    
    result_digits = coeffs.tolist() + carry_digits
else:
    result_digits = coeffs.tolist()
        

print(result_digits)



