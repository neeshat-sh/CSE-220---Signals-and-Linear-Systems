import numpy as np
import matplotlib.pyplot as plt

from ID_2205056_first import Signal
from ID_2205056_first import LTI_System  
        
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
    


