import numpy as np
import matplotlib.pyplot as plt

T = 3

class ContinuousSignal:
    def __init__(self, func):
        if not callable(func):
            raise TypeError("")
        self.func = func
        
    def shift(self, shift):
        def new_func(t):
            t = np.array(t)
            return self.func(t - shift)
        return ContinuousSignal(new_func)
    
    def add(self, other):
        def new_func(t):
            t = np.array(t)
            return self.func(t) + other.func(t)
        return ContinuousSignal(new_func)
    
    def sub(self, other):
        def new_func(t):
            t = np.array(t)
            return self.func(t) - other.func(t)
        return ContinuousSignal(new_func)
    
    def multiply(self, other):
        def new_func(t):
            t = np.array(t)
            return self.func(t) * other.func(t)
        return ContinuousSignal(new_func)
    
    def multiply_const_factor(self, scalar):
        def new_func(t):
            t = np.array(t)
            return self.func(t) * scalar
        return ContinuousSignal(new_func)
    
    def plot(self, t_min, t_max, num_points=1000, title="Continuous Signal"):
        t = np.linspace(t_min, t_max, num_points)
        x = self.func(t)
        
        plt.figure()
        plt.plot(t, x)
        plt.title(title)
        plt.xlabel("t")
        plt.ylabel("x(t)")
        plt.grid(True)
        plt.show()
        
class LTI_Continuous:
    def __init__(self, impulse_response):
        if not isinstance(impulse_response, ContinuousSignal):
            raise TypeError("impulse_response must be a ContinuousSignal instance.")
        self.impulse_response = impulse_response
        
    def linear_combination_of_impulses(self, input_signal, delta):
        t_k = np.arange(-T, T, delta)      # interval start
        tau = t_k + delta/2                # midpoint

        coeffs = np.asarray(input_signal.func(tau)) * delta

        impulses = []
        for tau_k in tau:
            def rect_impulse(t, tau_k=tau_k):
                t = np.asarray(t)
                return np.where((t >= tau_k - delta/2) & (t < tau_k + delta/2), 1.0/delta, 0.0)
            impulses.append(ContinuousSignal(rect_impulse))

        return impulses, coeffs

    
    def output_approx(self, input_signal, delta):
        t_k = np.arange(-T, T, delta)
        tau = t_k + delta/2

        coeffs = np.asarray(input_signal.func(tau)) * delta

        y = ContinuousSignal(lambda t: np.zeros_like(np.asarray(t), dtype=float))

        for tau_k, coeff in zip(tau, coeffs):
            s = self.impulse_response.shift(tau_k).multiply_const_factor(coeff)
            y = y.add(s)

        return y
    
    def output_convolution_integral(self, input_signal: ContinuousSignal, num_points=1001):
        # y(t) = ∫ x(τ) h(t-τ) dτ  over τ in [-T, T]
        def y(t):
            t = np.asarray(t)
            tau = np.linspace(-T, T, num_points)

            x_tau = input_signal.func(tau)          # shape: (N,)
            # Build h(t - tau) for each t (vectorized):
            # t[:, None] - tau[None, :] => shape: (len(t), N)
            
            """
                [[t0 - τ0, t0 - τ1, t0 - τ2],
                [t1 - τ0, t1 - τ1, t1 - τ2],
                [t2 - τ0, t2 - τ1, t2 - τ2]]
            """
            
            h_t_minus_tau = self.impulse_response.func(t[:, None] - tau[None, :])
            
            """
                    x_tau -> x_tau[None, :]
                    [x(τ0), x(τ1), x(τ2)] -> [[x(τ0), x(τ1), x(τ2)]]
            """
            integrand = x_tau[None, :] * h_t_minus_tau
            # integrand.shape == (len(t), len(tau))
            """
                axis 0 → different values of t (output time)
                axis 1 → different values of τ (integration variable)
                
                axis=0 → operates down the rows (along columns)
                axis=1 → operates across the columns (along rows)
            """
            return np.trapezoid(integrand, tau, axis=1)  # integrate over τ

        return ContinuousSignal(y)
        
   
def main():
    def unit_step(t):
        t = np.asarray(t)
        return (t >= 0).astype(float)
    
    # input x(t) = e^{-t} u(t)
    x = ContinuousSignal(lambda t: np.exp(-np.asarray(t)) * unit_step(t))
    
    # impulse response h(t) = u(t)
    h = ContinuousSignal(lambda t: unit_step(t))
    
    # LTI system defined by impulse response
    system = LTI_Continuous(h) 
    
    
    x.plot(-T, T)
    y = system.output_convolution_integral(x)
    y.plot(-T, T)
    
    # def impulse(t, delta=0.05):
    #     t = np.asarray(t)
    #     return np.where((t >= -delta/2) & (t < delta/2), 1.0 / delta, 0.0)
        
    
    # # CT-1
    # # h(t)=δ(t)
    # h1 = ContinuousSignal(impulse)
    # # h1.plot(-T, T)
    
    # # CT-2
    # # h(t)=δ(t−2)
    # h2 = ContinuousSignal(impulse).shift(2)
    # # h2.plot(-T, T)
    
    # # CT-3
    # # h(t)=δ(t)+δ(t−1)
    # h3 = ContinuousSignal(impulse).add(ContinuousSignal(impulse).shift(1))
    # # h3.plot(-T,T)

    # # CT-4
    # # h(t)=u(t)−u(t−3)
    # h4 = ContinuousSignal(unit_step).sub(ContinuousSignal(unit_step).shift(3))  
    # # h4.plot(-4,4)   
    
    # # CT-5
    # # h(t)=h(t)=e^(−t) u(t)
    # def exp(t, a=1):
    #     t = np.asarray(t)
    #     return np.exp(a * t)
    
    # h5 = ContinuousSignal(lambda t: exp(t, -1)).multiply(ContinuousSignal(unit_step))
    # # h5.plot(-T, T)
    
    # # CT-6
    # # h(t)=e^(−(t−1))u(t−1)
    # h6 = ContinuousSignal(lambda t: exp(t, -1)).multiply(ContinuousSignal(unit_step)).shift(1)
    # # h6.plot(-T,T)
    
    # # CT-7
    # # h(t)=e^(−0.5t)sin(2πt)u(t)
    # def sinusoid(t, w=1):
    #     return np.sin(w * t)
    
    # h7 = ContinuousSignal(lambda t: exp(t, -0.5)).multiply(ContinuousSignal(lambda t: sinusoid(t, 2 * np.pi))).multiply(ContinuousSignal(unit_step))
    # # h7.plot(-T, T)
    
    # # CT-8
    # # h(t)=e^(−∣t∣)
    # def exp_abs(t, a=1):
    #     t = np.asarray(t)
    #     return np.exp(a * np.abs(t))
    
    # h8 = ContinuousSignal(lambda t: exp_abs(t, -1))
    # # h8.plot(-T, T)
    
    # # CT-9
    # # h(t)=δ(t)−δ(t−1)+u(t−2)
    # h9 = ContinuousSignal(impulse).sub(ContinuousSignal(impulse).shift(1)).add(ContinuousSignal(unit_step).shift(2))
    # # h9.plot(-T,T)
    
    # # CT-10
    # # h(t)=te^(−t)u(t)
    # h10 = ContinuousSignal(lambda t: np.asarray(t)).multiply(ContinuousSignal(lambda t: exp(t, -1)).multiply(ContinuousSignal(unit_step)))
    # # h10.plot(-T,T)
    
    # h11 = ContinuousSignal(lambda t: np.asarray(t) * np.exp(-np.asarray(t)) * unit_step(t))
    # # h11.plot(-T, T)
       
if __name__ == "__main__":
    main()

    
    
    
       
        

        
