"""Par A/B de oscilones exactos. Unidades T=anchura=1. Sólo requiere NumPy."""
import numpy as np

H = 0.5
C = 0.25
L = H / 3
A = 1 / 8
BETA = C / (2 * H)
GAMMA = 27 * C / (16 * H**2)


class Oscilon:
    """Borde, datos de Cauchy, campo y primeras derivadas. Admite arrays."""
    def __init__(self, clase, delta):
        if clase not in ('A', 'B') or not 0 < delta < 0.25:
            raise ValueError('Se requiere A o B y 0 < delta < 1/4')
        self.clase = clase
        self.delta = float(delta)
        self.D = H * (self.delta + C / 2)
        self.qstar = 1 - self.D

    def retraso(self, u):
        u = np.asarray(u)
        extra = BETA*u**2 if self.clase == 'A' else GAMMA*np.maximum(u-L, 0)**3
        return self.delta*u + extra

    def borde(self, s):
        s = np.asarray(s)
        if self.clase == 'A':
            return (1-self.delta-C)*s + C*s**2/(2*H)
        return (1-self.delta)*s - (27*C*H/16)*((2/3)**3-np.maximum(2/3-s/H, 0)**3)

    def integral_borde(self, s):
        s = np.asarray(s)
        if self.clase == 'A':
            return (1-self.delta-C)*s*s/2 + C*s**3/(6*H)
        a = 2/3
        return ((1-self.delta)*s*s/2 - (27*C*H/16)
                *(a**3*s-H*(a**4-np.maximum(a-s/H, 0)**4)/4))

    def _invertir(self, w, lenta):
        """Inversa d o e=2u-d, saturada en [0,H], incluidas las ramas planas de velocidad."""
        w = np.asarray(w, dtype=float)
        limite = self.D if lenta else 1-self.D
        ans = np.where(w <= 0, 0., H)
        mask = (w > 0) & (w < limite)
        if np.any(mask):
            v = w[mask]
            lo, hi = np.zeros_like(v), np.full_like(v, H)
            for _ in range(52):
                m = (lo+hi)/2
                d = self.retraso(m)
                bajo = (d if lenta else 2*m-d) < v
                lo = np.where(bajo, m, lo)
                hi = np.where(bajo, hi, m)
            ans[mask] = (lo+hi)/2
        return ans

    def pinv(self, z):
        return H-self._invertir(self.qstar-np.asarray(z), False)

    def minv(self, z):
        return H-self._invertir(self.D-np.asarray(z), True)

    def psi(self, x):
        x = np.asarray(x)
        return np.where(x <= self.qstar, self.pinv(x),
                        H-self._invertir(x-self.qstar, True))

    def _g(self, z):
        z = np.clip(z, 0, 1)
        p = self.pinv(z)
        m = H-self._invertir(z-self.qstar,True)
        left = p*z - p*p/2-self.integral_borde(p)
        right = H**2 - (1-z)*m + m*m/2-self.integral_borde(m)
        return np.where(z <= self.qstar, left, right)

    def _fp(self,z,t):
        s = np.minimum(t,self.pinv(z))
        return s*z - s*s/2 - self.integral_borde(s)

    def _fm(self,w,t):
        s = np.minimum(t,self.minv(-w))
        return (t-s)*w+(t*t-s*s)/2-self.integral_borde(t)+self.integral_borde(s)

    def campo(self,t,q):
        """Fórmula de d'Alembert por primitivas de polinomios e inversas monótonas."""
        t = np.mod(t,1.0)
        sgn = np.where(t<=H,1,-1)
        t = np.minimum(t,1-t)
        q = np.asarray(q)
        a,b = q-t,q+t
        solape = self._fp(b,t)-self._fp(b-1,t)-self._fm(a,t)+self._fm(a-1,t)
        return sgn*(self._g(b)-self._g(a)-solape)/2

    def derivadas(self,t,q):
        """Semisuma y semidiferencia de los dos invariantes característicos."""
        t = np.mod(t,1.0)
        signo_q = np.where(t<=H,1,-1)
        t = np.minimum(t,1-t)
        q = np.asarray(q)
        occ_p = np.minimum(self.pinv(q+t),t)-np.minimum(self.pinv(q+t-1),t)
        occ_m = np.minimum(self.minv(1+t-q),t)-np.minimum(self.minv(t-q),t)
        vp = self.psi(q+t)-occ_p
        vm = self.psi(q-t)-occ_m
        return (vp+vm)/2, signo_q*(vp-vm)/2
