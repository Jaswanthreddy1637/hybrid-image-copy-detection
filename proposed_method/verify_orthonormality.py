import numpy as np
from scipy.special import gammaln

def build_orthonormal_krawtchouk(N=32, order=15, p=0.5):
    x = np.arange(N, dtype=np.float64)
    n_minus_1 = N - 1
    log_w = gammaln(n_minus_1 + 1) - gammaln(x + 1) - gammaln(n_minus_1 - x + 1) + x * np.log(p) + (n_minus_1 - x) * np.log(1.0 - p)
    sqrt_w = np.exp(0.5 * log_w)
    V = np.zeros((N, order), dtype=np.float64)
    for n in range(order):
        V[:, n] = (x ** n) * sqrt_w
    Q, _ = np.linalg.qr(V)
    return Q.astype(np.float32)

def build_orthonormal_meixner(N=32, order=15, beta=3.0, c=0.7):
    x = np.arange(N, dtype=np.float64)
    log_w = gammaln(beta + x) - gammaln(beta) - gammaln(x + 1) + x * np.log(c) + beta * np.log(1.0 - c)
    sqrt_w = np.exp(0.5 * log_w)
    V = np.zeros((N, order), dtype=np.float64)
    for n in range(order):
        V[:, n] = (x ** n) * sqrt_w
    Q, _ = np.linalg.qr(V)
    return Q.astype(np.float32)

def build_orthonormal_tchebichef(N=32, order=15):
    x = np.arange(N, dtype=np.float64)
    V = np.zeros((N, order), dtype=np.float64)
    for n in range(order):
        V[:, n] = x ** n
    Q, _ = np.linalg.qr(V)
    return Q.astype(np.float32)

if __name__ == '__main__':
    for name, fn in [('Tchebichef', build_orthonormal_tchebichef),
                     ('Krawtchouk', build_orthonormal_krawtchouk),
                     ('Meixner', build_orthonormal_meixner)]:
        T = fn(32, 15)
        gram = T.T @ T
        diag = np.diag(gram)
        off_diag = np.max(np.abs(gram - np.diag(diag)))
        print(f"=== {name} ===")
        print(f"  Shape: {T.shape}")
        print(f"  Diagonal min/max: {np.min(diag):.6f} / {np.max(diag):.6f}")
        print(f"  Max off-diagonal correlation: {off_diag:.2e}")
