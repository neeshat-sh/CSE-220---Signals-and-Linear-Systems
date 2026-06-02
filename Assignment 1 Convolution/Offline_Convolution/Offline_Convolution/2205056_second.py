import numpy as np
import matplotlib.pyplot as plt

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

    def multiply(self, scalar):
        new_Signal = Signal(self.INF)
        new_Signal.x_n = scalar * self.x_n
        return new_Signal

    def plot(self, title):
        nonzero_indices = np.where(self.x_n != 0)[0]
        
        if len(nonzero_indices) > 0:
            first_nonzero = nonzero_indices[0]
            last_nonzero = nonzero_indices[-1]
            
            padding = 3
            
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
            plt.xticks(range(-self.INF, self.INF + 1, 2))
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
        
if __name__ == "__main__":

    with open("input_signal.txt", "r") as f:
        n_start, n_end = map(int, f.readline().split())

        arr = np.fromstring(f.read(), dtype=int, sep=' ')
        
    INF = max(abs(n_start), abs(n_end))
    time_array = np.arange(-INF, INF + 1, 1)
    
    x = Signal(INF)
    for k, a in zip(time_array, arr):
        x.set_value_at_time(k, a)
    
    x.plot("Input Signal x[n]")    
    
    h = Signal(INF)
    for k in range (-2, 3):
        h.set_value_at_time(k, 1/5)
    
    system = LTI_System(h)
    y = system.output(x)
    
    y.plot("Output signal y[n]")
    


