import cv2
import numpy as np
import math
from discrete_framework import DiscreteSignal, FFTAnalyzerMixedRadix


def fft(x):
    """
    Compute 1D FFT
    """
    # pass
    signal = DiscreteSignal(x)
    analyzer = FFTAnalyzerMixedRadix()
    return analyzer.compute_dft(signal)

def ifft(X):
    """
    Compute 1D inverse FFT using the FFT function
    """
    # pass
    analyzer = FFTAnalyzerMixedRadix()
    return analyzer.compute_idft(X)

def reconstruct_image_using_fft(original_path, shifted_path, output_path):
    
    original_img = cv2.imread(original_path)
    shifted_img = cv2.imread(shifted_path)

    if original_img is None or shifted_img is None:
        print("Error: Could not load images.")
        return

    if original_img.shape != shifted_img.shape:
        print("Error: Image dimensions do not match.")
        return
    
    # Convert the original and shifted color images to grayscale.
    orig_gray = cv2.cvtColor(original_img, cv2.COLOR_BGR2GRAY)
    shift_gray = cv2.cvtColor(shifted_img, cv2.COLOR_BGR2GRAY)
    
    def circular_xcorr_shift(a, b):
        a = a.astype(np.float64)
        b = b.astype(np.float64)
        
        a = a - np.mean(a)
        b = b - np.mean(b)
        
        A = fft(a)
        B = fft(b)
        
        R = A * np.conjugate(B)
        r = ifft(R)
        
        m = int(np.argmax(r))
        
        N = len(a)
        if m > N // 2:
            m = m - N
            
        return m
    
    rows = len(orig_gray)
    cols = len(orig_gray[0])
    
    reconstructed_img = np.empty((rows, cols), dtype=np.float64)
    
    for r in range(rows):
        dy = circular_xcorr_shift(orig_gray[r], shift_gray[r])
        
        reconstructed_img[r] = np.roll(shift_gray[r], dy, axis=0)
    
     #implement

    print("Reconstructing image using manual FFT...")

    #implement the rest

    cv2.imwrite(output_path, reconstructed_img)
    
if __name__ == "__main__":
    reconstruct_image_using_fft("original_image.png", "shifted_image.jpg", "reconstructed_image_fft.jpg")