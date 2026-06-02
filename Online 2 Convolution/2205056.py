import numpy as np
import matplotlib.pyplot as plt
import os

INF = 50

class Signal:
    def __init__(self, INF: int):
        self.INF = int(INF)
        self.n = np.arange(-self.INF, self.INF + 1, 1)
        self.x_n = np.zeros_like(self.n, dtype=float)

    def copy(self):
        s = Signal(self.INF)
        s.x_n = self.x_n.copy()
        return s

    def set_value_at_time(self, k, value):
        idx = k + self.INF
        if idx < 0 or idx >= len(self.x_n):
            raise IndexError(f"k={k} out of range for INF={self.INF}")
        self.x_n[idx] = value

    def get_value_at_time(self, k):
        idx = k + self.INF
        if idx < 0 or idx >= len(self.x_n):
            raise IndexError(f"k={k} out of range for INF={self.INF}")
        return self.x_n[idx]
    
    def shift(self, k: int):
        k = int(k)
        old_n = self.n
        new_n = old_n + k
        
        new_INF = int(max(abs(new_n.min()), abs(new_n.max())))
        
        shifted = Signal(new_INF)
        
        for i, val in enumerate(self.x_n):
            if val != 0:
                shifted.set_value_at_time(new_n[i], val)            
    
        return shifted

    def add(self, other):
        if not isinstance(other, Signal):
            raise TypeError("other must be a Signal")
        
        new_INF = max(self.INF, other.INF)
        result = Signal(new_INF)
        for k in range(-new_INF, new_INF + 1):
            val = 0
            if -self.INF <= k <= self.INF:
                val += self.x_n[k + self.INF]
            if -other.INF <= k <= other.INF:
                val += other.x_n[k + other.INF]
            result.set_value_at_time(k, val)

        return result
    
    def sub(self, other):
        if not isinstance(other, Signal):
            raise TypeError("other must be a Signal")
        
        new_INF = max(self.INF, other.INF)
        result = Signal(new_INF)
        for k in range(-new_INF, new_INF + 1):
            val = 0
            if -self.INF <= k <= self.INF:
                val += self.x_n[k + self.INF]
            if -other.INF <= k <= other.INF:
                val -= other.x_n[k + other.INF]
            result.set_value_at_time(k, val)

        return result

    def multiply(self, scalar):
        new_Signal = Signal(self.INF)
        new_Signal.x_n = scalar * self.x_n
        return new_Signal

    def plot(self, title):
        nonzero_indices = np.where(self.x_n != 0)[0]
        
        if len(nonzero_indices) > 0:
            first_nonzero = nonzero_indices[0]
            last_nonzero = nonzero_indices[-1]
            
            padding = 0
            
            first_time = first_nonzero - self.INF + padding # padding added
            last_time = last_nonzero - self.INF + padding # padding added
            
            trimmed_INF = int(max(abs(first_time), abs(last_time)))
            
            trimmed = Signal(trimmed_INF)
            for i in range(first_nonzero, last_nonzero + 1):
                time_idx = i - self.INF
                if -trimmed_INF <= time_idx <= trimmed_INF:
                    trimmed.set_value_at_time(time_idx, self.x_n[i])
            
            plt.figure(figsize=(10,4))
            plt.stem(trimmed.n, trimmed.x_n)
            plt.xlabel("n")
            plt.xticks(range(-trimmed.INF, trimmed.INF + 1, 2))
            plt.grid(True)
            plt.title(title)
            plt.tight_layout()
            plt.show()
        else:
            plt.figure(figsize=(10,4))
            plt.stem(self.n, self.x_n)
            plt.xlabel("n")
            plt.xticks(range(-INF, INF + 1, 2))
            plt.grid(True)
            plt.title(title)
            plt.tight_layout()
            plt.show()


class LTI_System:
    def __init__(self, impulse_response: Signal):
        self.impulse_response = impulse_response

    def linear_combination_of_impulses(self, input_signal: Signal):
        INF = input_signal.INF
        unit_impulse = Signal(INF)
        unit_impulse.set_value_at_time(0, 1)
        
        nonzero_coeff_idx = np.where(input_signal.x_n != 0)[0] # gives the indices of nonzero coefficients
        
        coeffs = input_signal.x_n[nonzero_coeff_idx]
        k_values = nonzero_coeff_idx - INF # shift the indices by INF to get proper time alignment
                
        impulses = []
        for k in k_values:
                impulses.append(unit_impulse.shift(k))

        return (impulses, coeffs)

    def output(self, input_signal: Signal):
        INF = input_signal.INF
        y = Signal(INF)

        pair = self.linear_combination_of_impulses(input_signal)
        impulses = pair[0]
        coeffs = pair[1]
        
        for impulse, coeff in zip(impulses, coeffs):
            for k in range(-impulse.INF, impulse.INF + 1):
                idx = k + impulse.INF
                if (impulse.x_n[idx] != 0):
                    h_shifted = self.impulse_response.shift(k)
                    y = y.add(h_shifted.multiply(coeff))
                    break
                    
        return y 
    
def read_signal_from_file(filename: str, INF: int) -> Signal:
    sig = Signal(INF)
    with open(filename, "r", encoding="utf-8") as f:
        nstart, nend = map(int, f.readline().strip().split())
        vals = list(map(float, f.readline().strip().split()))
    assert len(vals) == (nend - nstart + 1)
    for i, v in enumerate(vals):
        sig.set_value_at_time(nstart + i, v)
    return sig

def first_difference(sig: Signal) -> Signal:
    """
    Returns Δsig[n] = sig[n] - sig[n-1] (assume outside range is 0).
    Must use Signal.shift/add/multiply.
    """
    # TODO
    # raise NotImplementedError
    first_diff = sig.copy()
    first_diff = first_diff.sub(sig.shift(1))
    return first_diff


def impulse_from_step_response(step_response: Signal) -> Signal:
    """
    Given s[n], compute h[n] = s[n] - s[n-1] (with s[-1]=0).
    Must use only Signal operations.
    """
    # TODO
    # raise NotImplementedError
    imp_from_step = first_difference(step_response)
    return imp_from_step


def output_using_step_response(x: Signal, step_response: Signal) -> Signal:
    """
    Compute y[n] using ONLY step response:
        y = (Δx * s)
    You must reuse your Offline 1 LTI_System machinery (linear combination of impulses).
    """
    # TODO
    # raise NotImplementedError
    first_diff_x = first_difference(x)
    system = LTI_System(step_response)
    
    return system.output(first_diff_x)
    
# Main (demo workflow)
if __name__ == "__main__":
    # Choose INF large enough for your signals

    base_dir = os.path.dirname(os.path.abspath(__file__))
    step_response_path = os.path.join(base_dir, "step_response.txt") 
    input_signal_path = os.path.join(base_dir, "input_signal.txt") 
    
    # ---- Load provided files ----
    s = read_signal_from_file(step_response_path, INF)
    x = read_signal_from_file(input_signal_path, INF)

    # ---- Part 1: recover impulse response ----
    h = first_difference(s)

    s.plot("Step Response s[n]")
    h.plot("Recovered Impulse Response h[n] = s[n] - s[n-1]")

    # ---- Part 2: output using only step response ----
    dx = first_difference(x)
    y_s = output_using_step_response(x, s)

    x.plot("Input x[n]")
    dx.plot("First Difference Δx[n]")
    y_s.plot("Output y_s[n] computed via step response")

    # ---- Part 3: verify with impulse-response method ----
    sys_h = LTI_System(h)
    y_h = sys_h.output(x)
    y_h.plot("Output y_h[n] computed via impulse response")

    # Check if outputs match closely
    if np.allclose(y_s.x_n, y_h.x_n, atol=1e-6):
        print("Outputs match closely!")
    else:
        print("Outputs differ!")