import numpy as np
import matplotlib.pyplot as plt

T = 3
t = np.linspace(-T, T, 3000)
delta = 0.5
k_values = np.arange(-T/delta, T/delta, 1)


class ContinuousSignal:
    def __init__(self, func):
        self.func = func
        
    def shift(self, shift):
        def new_func(t):
            return self.func(t - shift)
        return ContinuousSignal(new_func)
    
    def add(self, other):
        def new_func(t):
            return self.func(t) + other.func(t)
        return ContinuousSignal(new_func)
    
    def multiply(self, other):
        def new_func(t):
            return self.func(t) * other.func(t)
        return ContinuousSignal(new_func)
    
    def multiply_const_factor(self, scaler):
        def new_func(t):
            return self.func(t) * scaler
        return ContinuousSignal(new_func)
    
    def plot(self, t_min, t_max, num_points, title="continuous time signal"):
        t = np.linspace(t_min, t_max, num_points)
        x = self.func(t)
        
        plt.figure()
        plt.plot(t, x)
        plt.xlabel("t")
        plt.ylabel("x(t)")
        plt.title(title)
        plt.show()
    
    
    
class LTI_Continuous:
    def __init__(self, impulse_response):
        if not isinstance(impulse_response, ContinuousSignal):
            raise TypeError("impulse response is not continuous")
        self.impulse_response = impulse_response
    
    def linear_combination_of_impulses(self, input_signal, delta):
        t_k = k_values * delta
        x_tk = input_signal.func(t_k)
        coeffs =  x_tk * delta
        
        impulses = []
        
        for tk in t_k:
            def gen_impulse(t, tk = tk):
                return np.where((t >= tk) & (t <= tk + delta), 1.0 / delta, 0.0)  
            impulses.append(gen_impulse)
            
        return impulses, coeffs
                 
        
    def output_approx(self, input_signal, delta):
        raise NotImplementedError
       
       
def main():
    def impulse(t):
        return np.where((t >= 0) & (t <= delta), 1.0 / delta, 0.0)
    impulse_sig = ContinuousSignal(impulse)
    
    # impulse_func = ContinuousSignal(impulse)
    # impulse_func.plot(-4, 4, 1000)
    
    # impulse_func_shifted = impulse_func.shift(2)
    # impulse_func_shifted.plot(-4, 4, 1000)
    
    def u(t):
        return np.where(t >= 0, 1.0, 0.0)
    unit_step = ContinuousSignal(u)
    # unit_step.plot(-4, 4, 1000)
    
    def exp(t):
        return np.exp(-t)
    exp_sig = ContinuousSignal(exp)
    # exp_sig.plot(-4, 4, 1000)
    
    x_t = unit_step.multiply(exp_sig)
    x_t.plot(-4, 4, 1000)
    
    s = None
    for i in range(int(3/delta) + 1):
        t = impulse_sig.shift(i * delta).multiply_const_factor(delta * x_t(delta * i))
        s = s.add(t) if s else t
        
    s.plot()
        
    
if __name__ == "__main__":
    main()
        
        
        
        
        
        
    
            