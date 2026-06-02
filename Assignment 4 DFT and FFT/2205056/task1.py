import tkinter as tk
import numpy as np
# import math
from discrete_framework import DiscreteSignal, DFTAnalyzer, FFTAnalyzer, FFTAnalyzerMixedRadix

class DoodlingApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Fourier Epicycles Doodler")
        
        # --- UI Layout ---
        self.canvas = tk.Canvas(root, width=800, height=600, bg="white")
        self.canvas.pack()
        
        control_frame = tk.Frame(root)
        control_frame.pack(pady=10)
        
        # Buttons
        tk.Button(control_frame, text="Clear Canvas", command=self.clear).pack(side=tk.LEFT, padx=5)
        tk.Button(control_frame, text="Draw Epicycles", command=self.run_transform).pack(side=tk.LEFT, padx=5)
        
        # Toggle Switch (Radio Buttons)
        self.use_fft = tk.BooleanVar(value=False)
        tk.Label(control_frame, text=" |  Algorithm: ").pack(side=tk.LEFT, padx=5)
        tk.Radiobutton(control_frame, text="Naive DFT", variable=self.use_fft, value=False).pack(side=tk.LEFT)
        tk.Radiobutton(control_frame, text="FFT", variable=self.use_fft, value=True).pack(side=tk.LEFT)

        # State Variables
        self.points = []
        self.drawing = False
        self.fourier_coeffs = None
        self.is_animating = False
        self.after_id = None

        # Bindings
        self.canvas.bind("<Button-1>", self.start_draw)
        self.canvas.bind("<B1-Motion>", self.draw)
        self.canvas.bind("<ButtonRelease-1>", self.end_draw)

    def start_draw(self, event):
        self.is_animating = False
        if self.after_id:
            self.root.after_cancel(self.after_id)
        self.canvas.delete("all")
        self.points = []
        self.drawing = True

    def draw(self, event):
        if self.drawing:
            x, y = event.x, event.y
            self.points.append((x, y))
            r = 2
            self.canvas.create_oval(x-r, y-r, x+r, y+r, fill="black", outline="black")

    def end_draw(self, event):
        self.drawing = False

    def clear(self):
        self.canvas.delete("all")
        self.points = []
        self.is_animating = False
        if self.after_id:
            self.root.after_cancel(self.after_id)

    def draw_epicycle(self, x, y, radius):
        """
        Helper method for students to draw a circle (epicycle).
        x, y: Center coordinates
        radius: Radius of the circle
        """
        self.canvas.create_oval(x-radius, y-radius, x+radius, y+radius, outline="blue", tags="epicycle")

    def run_transform(self):
        if not self.points: return
        
        self.is_animating = False
        if self.after_id is not None:
            self.root.after_cancel(self.after_id)
            self.after_id = None
        
        # TODO: Implementation
        # 1. Convert (x,y) points to Complex Signal
        # 2. Select Algorithm 
        # 3. Compute Transform
        
        N = len(self.points)
        z = np.zeros(N, dtype=np.complex128)
        
        accumulated_x = 0
        accumulated_y = 0
        
        for i, (x, y) in enumerate(self.points):
            accumulated_x += x
            accumulated_y += y
            z[i] = x + 1j * y
        
        mean_x = accumulated_x / N
        mean_y = accumulated_y / N
        
        mean_point = mean_x + 1j * mean_y
        
        z_mean = z - mean_point
        signal = DiscreteSignal(z_mean)
        
        if not self.use_fft.get():
            analyzer = DFTAnalyzer()
            # analyzer = FFTAnalyzerMixedRadix()
            spectrum = analyzer.compute_dft(signal)
            used_N = len(signal)
        else:
            analyzer = FFTAnalyzer()
            
            N0 = len(signal)
            used_N = 1 << (N0 - 1).bit_length()
            
            signal_powerOf2 = signal.interpolate(used_N)
            
            spectrum = analyzer.compute_dft(signal_powerOf2)
        
        
        self.fourier_coeffs = spectrum
        self.num_frames = used_N
        self.animate_epicycles(mean_point)

    def animate_epicycles(self, center_offset):
        self.is_animating = True
        self.time_step = 0
        # self.num_frames = ...
        
        self.center_offset = center_offset
        self.trail = []
        self.update_frame()

    def update_frame(self):
        if not self.is_animating: return
        
        self.canvas.delete("epicycle") 
        
        # TODO: Implementation
        # 1. Calculate the current time 't' based on self.time_step
        # 2. Reconstruct the signal value 'z' at time 't' 
        # 3. Draw the epicycles:
        # 4. Draw the tips
        N = self.num_frames
        
        t = self.time_step % N
        
        if not hasattr(self, "freq_order") or self.freq_order is None or len(self.freq_order) != N:
            order = [0]
            for m in range(1, (N // 2) + 1):
                order.append(m)
                order.append(-m)
            self.freq_order = [k % N for k in order[:N]]
            
        current = self.center_offset
        
        scale = 1.0 / N
        
        for k in self.freq_order:
            Xk = self.fourier_coeffs[k]

            radius = abs(Xk) * scale

            start = current

            rot = Xk * np.exp(1j * (2 * np.pi / N) * k * t)

            current = current + rot * scale

            self.draw_epicycle(start.real, start.imag, radius)

            self.canvas.create_line(
                start.real, start.imag,
                current.real, current.imag,
                fill="red",
                tags="epicycle"
            )
            
        tip = current
        
        if not hasattr(self, "trail"):
            self.trail = []
        self.trail.append((tip.real, tip.imag))
        
        if len(self.trail) > 1:
            self.canvas.create_line(self.trail, fill="black", tags="trail")

        r = 4
        self.canvas.create_oval(
            tip.real - r, tip.imag - r,
            tip.real + r, tip.imag + r,
            fill="red",
            outline="red",
            tags="epicycle"
        )
        
        self.time_step = (self.time_step + 1)
        
        # Loop animation
        self.after_id = self.root.after(50, self.update_frame)

if __name__ == "__main__":
    root = tk.Tk()
    app = DoodlingApp(root)
    root.mainloop()