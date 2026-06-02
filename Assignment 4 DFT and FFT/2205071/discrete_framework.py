import numpy as np

class DiscreteSignal:
    """
    Represents a discrete-time signal.
    """
    def __init__(self, data):
        # Ensure data is a numpy array, potentially complex
        self.data = np.array(data, dtype=np.complex128)

    def __len__(self):
        return len(self.data)
        
    def pad(self, new_length):
        """
        Zero-pad or truncate signal to new_length.
        Returns a new DiscreteSignal object.
        """
        # TODO: Implement padding logic
        N = len(self)
        if new_length == N:
            return DiscreteSignal(self.data)
        elif new_length < N:
            return DiscreteSignal(self.data[:new_length])
        else:
            padded_data = np.zeros(new_length,dtype=np.complex128)
            padded_data[:N] = self.data
            return DiscreteSignal(padded_data)

    def interpolate(self, new_length):
        """
        Resample signal to new_length using linear interpolation.
        Required for Task 4 (Drawing App).
        """
        # TODO: Implement interpolation logic
        N = len(self.data)
        if new_length == N:
            return DiscreteSignal(np.zeros(new_length, dtype=np.complex128))
        if N == 1:
            return DiscreteSignal(np.full(new_length, self.data[0], dtype=np.complex128))
        old_time=np.linspace(0, 1, N)
        new_time=np.linspace(0, 1, new_length)
        real_interp=np.interp(new_time, old_time, self.data.real)
        imag_interp=np.interp(new_time, old_time, self.data.imag)
        return DiscreteSignal(real_interp + 1j*imag_interp) 


class DFTAnalyzer:
    """
    Performs Discrete Fourier Transform using O(N^2) method.
    """
    def compute_dft(self, signal: DiscreteSignal):
        """
        Compute DFT using naive summation.
        Returns: numpy array of complex frequency coefficients.
        """
        N= len(signal)
        n= np.arange(N)
        k= n.reshape((N, 1))          
        W= np.exp(-1j*2*np.pi*k*n/N)  
        return np.dot(W,signal.data)  

    def compute_idft(self, spectrum):
        """
        Compute Inverse DFT using naive summation.
        Returns: numpy array (time-domain samples).
        """
        N= len(spectrum)
        n= np.arange(N)
        k= n.reshape((N,1))
        W_inv= np.exp(1j*2*np.pi*k*n/N)
        return np.dot(W_inv,spectrum)/N


class FastFourierTransform (DFTAnalyzer):
    """
    Performs Fast Fourier Transform using O(Nlog(N)) method.
    """
    def bit_reverse(self,signal:DiscreteSignal):
        """
        Reorder signal samples in bit-reversed order.
        Returns: numpy array of reordered samples.
        """
        N = len(signal)
        n_bits = int(np.log2(N))
        reversed=np.zeros(N,dtype=np.complex128)
        for i in range(N):
            rev_i=0
            for j in range(n_bits):
                rev_i= rev_i<<1 | ((i>>j)&1)
            reversed[rev_i]=signal.data[i]
        return reversed
    
    def is_power_of_two(self,n):
        return n!=0 and n&(n-1)==0
    
    def find_smallest_prime_factor(self,n):
        """Find the smallest prime factor of n. If n is prime, returns n itself."""
        for i in range(2,int(np.sqrt(n))+1):
            if n%i==0:
                return i,n//i
        return n,1
    
    def radix_2_fft(self,signal:DiscreteSignal):
        signal.data = self.bit_reverse(signal).copy()
        data = signal.data
        N = len(data)
        if  N <= 1:
            return data
        for s in range(1,int(np.log2(N))+1):
            M=2**s
            W_M=np.exp(-1J*2*np.pi/M)
            for l  in range (0,N-M+1,M):
                W=1
                for k in range(M//2):
                    g=data[l+k]
                    h=W*data[l+k+M//2]
                    data[l+k]=g+h
                    data[l+k+M//2]=g-h
                    W*=W_M
        return data
    
    def mixed_radix_fft(self,signal:DiscreteSignal):
        data=np.array(signal.data,dtype=np.complex128)
        N=len(data)
        if N<=1:
            return data
        p,q=self.find_smallest_prime_factor(N)
        if q==1:
            return self.bluestein_fft(signal)
        matrix=data.reshape((p,q))
        interm=np.zeros((p,q),dtype=np.complex128)
        for i in range(p):
            interm[i,:]=self.mixed_radix_fft(DiscreteSignal(matrix[i,:]))
        i_indices=np.arange(p).reshape((-1,1))
        j_indices=np.arange(q).reshape((1,-1))
        W=np.exp(-1j*2*np.pi*i_indices*j_indices/N)
        interm=interm*W
        output=np.zeros((p,q),dtype=np.complex128)
        for j in range(q):
            output[:,j]=self.mixed_radix_fft(DiscreteSignal(interm[:,j]))
        return output.flatten()
    
    def bluestein_fft(self,signal:DiscreteSignal):
        N=len(signal)
        M=1
        while M<2*N-1:
            M<<=1
        n=np.arange(N)
        chirp=np.exp(-1j*np.pi*(n**2)/N)
        a=np.zeros(M,dtype=np.complex128)
        a[:N]=signal.data*chirp
        b=np.zeros(M,dtype=np.complex128)
        b[:N]=np.conjugate(chirp)
        b[M-N+1:]=np.conjugate(chirp[:0:-1])
        A= self.radix_2_fft(DiscreteSignal(a))
        B= self.radix_2_fft(DiscreteSignal(b))
        C=A*B
        y= self.compute_ifft(C)
        return y[:N]*chirp

    def compute_fft(self, signal: DiscreteSignal):
        """
        Compute FFT using Radix-2 Decimation-in-Time (DIT) Cooley-Tukey Algorithm.
        Returns: numpy array of complex frequency coefficients.
        """
        data = signal.data
        N = len(data)
        if self.is_power_of_two(N):
            return self.radix_2_fft(signal)
        else:
            return self.bluestein_fft(signal)

    def compute_ifft(self, spectrum):
        """
        Compute Inverse FFT using Cooley-Tukey algorithm.
        Returns: numpy array (time-domain samples).
        """
        N = len(spectrum)
        conjugated = np.conjugate(spectrum)
        fft_result = self.compute_fft(DiscreteSignal(conjugated))
        return np.conjugate(fft_result) / N        
       
