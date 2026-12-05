"""Energía del campo truncado y derivadas de control. T = 1, H = 1/2."""
import numpy as np
from scipy.special import roots_legendre
from scipy.optimize import brentq
from oscilones import H, L, Oscilon
from hiperbola import Hiperbola

class Recta(Oscilon):
    def __init__(self,delta):
        self.delta=delta
        self.D=H*delta
        self.qstar=1-self.D
    def borde(self,s): return (1-self.delta)*s
    def retraso(self,u): return self.delta*u
    def _invertir(self,w,lenta):
        return np.clip(w/(self.delta if lenta else 2-self.delta),0,H)
    def pinv(self,z): return np.clip(z/(2-self.delta),0,H)
    def minv(self,z): return np.clip(z/self.delta,0,H)
    def psi(self,z):
        return np.where(z<=self.qstar,self.pinv(z),self.minv(1-z))

class Hiper(Hiperbola):
    borde=Hiperbola.y
    retraso=Hiperbola.d
    def derivadas(self,t,q):
        ft,fx,_=self.parches(t,q)
        return ft,fx

def modelo(k,delta):
    if k=='R': return Recta(delta)
    if k=='H': return Hiper(1,delta)
    return Oscilon(k,delta)

def gauss(nudos,orden):
    p,w=roots_legendre(orden)
    x=np.unique(nudos)
    h=np.diff(x)/2
    return ((x[:-1]+h)[:,None]+h[:,None]*p).ravel(),(h[:,None]*w).ravel()

def inv_y(b,z):
    z=np.asarray(z)
    lo=np.zeros_like(z)
    hi=np.full_like(z,H)
    for _ in range(55):
        m=(lo+hi)/2
        bajo=b.borde(m)<z
        lo=np.where(bajo,m,lo)
        hi=np.where(bajo,hi,m)
    return np.where(z<=0,0,np.where(z>=b.borde(H),H,(lo+hi)/2))

def modos(b,n,q,orden=7,tipo=np.float64):
    """Primitivas acumuladas en los extremos exactos de las ventanas I(q)."""
    q=np.asarray(q,dtype=tipo)
    s0=inv_y(b,q-1)
    s1=inv_y(b,q)
    nodos=np.unique(np.r_[np.linspace(0,H,n+1,dtype=tipo),H-L,s0,s1])
    i0,i1=np.searchsorted(nodos,s0),np.searchsorted(nodos,s1)
    s,w=gauss(nodos,orden)
    y=b.borde(s)
    a=np.empty((n,q.size),dtype=tipo)
    c=np.empty_like(a)
    for j in range(1,n+1):
        om=tipo(2)*np.arccos(tipo(-1))*j
        z=w*np.sin(om*s)
        def prim(f):
            v=np.r_[tipo(0),np.cumsum(f.reshape(-1,orden).sum(axis=1),dtype=tipo)]
            return v[i1]-v[i0]
        co=prim(z*np.cos(om*y))
        si=prim(z*np.sin(om*y))
        x=q*om
        v=2*np.sin(om*(s1+s0)/2)*np.sin(om*(s1-s0)/2)/om
        a[j-1]=4/om*(v-np.cos(x)*co-np.sin(x)*si)
        c[j-1]=4/om*(np.sin(x)*co-np.cos(x)*si)
    return a,c

def energia(b,n,oq=5,os=7,ft=8):
    Y=b.borde(H)
    cortes=np.unique(np.r_[0,Y,b.borde(H-L),b.qstar,1,1+b.borde(H-L),1+Y])
    paneles=np.unique(np.concatenate([np.linspace(l,r,max(1,int(np.ceil(n*(r-l))))+1)
                            for l,r in zip(cortes[:-1],cortes[1:])]))
    q,w=gauss(paneles,oq)
    a,c=modos(b,n,q,os)
    j=np.arange(1,n+1)
    quad=np.dot(w,((a*a+c*c).sum(axis=0)))/4
    pot_lineal=2/np.pi**4*np.sum(1/j[::2].astype(float)**4)
    nt=ft*n
    masa_neg=0.
    num_pot_directa=0.
    for i in range(0,len(q),192):
        ww=w[i:i+192]
        bn=a[:,i:i+192]/(2*np.pi*j[:,None])
        spec=np.zeros((nt//2+1,bn.shape[1]),complex)
        spec[1:n+1]=-0.5j*nt*bn
        campo=np.fft.irfft(spec,n=nt,axis=0)[:nt//2]
        masa_neg+=4/nt*np.dot(ww,np.maximum(-campo,0).sum(axis=0))
        num_pot_directa+=2/nt*np.dot(ww,np.abs(campo).sum(axis=0))
    total=quad+pot_lineal+masa_neg
    return dict(cuadratica=quad,pot_lineal=pot_lineal,correccion_signo=masa_neg,
                potencial=pot_lineal+masa_neg,E_media=total,defecto=1/24-total,
                potencial_trap_directo=num_pot_directa,puntos_q=len(q),puntos_t=nt)

def objetivos(b,n,densidad):
    """Malla regular y cortes de parches, con submallas a escala delta y 1/N."""
    y=b.borde
    Y=y(H)
    P=lambda s:s+y(s)
    M=lambda s:s-y(s)
    a=1/8
    crit=np.unique([0,Y,b.qstar,1,1+Y,b.qstar-a,1-b.D/2,P(H-L),1-M(H-L)])
    shifts=np.unique([0,b.delta/8,b.delta/2,1/(8*n),1/(2*n),1/n])
    qs=np.unique(np.clip(np.r_[np.linspace(0,1+Y,densidad+1),
                (crit[:,None]+shifts).ravel(),(crit[:,None]-shifts).ravel()],0,1+Y))
    ins=inv_y(b,qs);outs=inv_y(b,qs-1)
    comb=np.r_[[0,1,b.qstar], [f(s) for s in (0,H-L,H)
                  for f in (P,lambda t:1-M(t),lambda t:1+P(t),lambda t:-M(t))]]
    tiempos=[np.zeros_like(qs),np.full_like(qs,H),ins,outs,np.full_like(qs,b.D)]
    for p in np.unique(comb):
        tiempos.append(np.abs(qs-p))
    centros=np.stack(tiempos,axis=1)
    times=np.clip(np.concatenate([centros+d for d in np.r_[shifts,-shifts[1:]]],axis=1),0,H)
    mallas=np.broadcast_to(np.linspace(0,H,densidad+1),(len(qs),densidad+1))
    return qs,np.concatenate([mallas,times],axis=1)

def maximos(b,n,densidad=48,os=7,tipo=np.float64):
    qs,ts=objetivos(b,n,densidad)
    a,c=modos(b,n,qs,os,tipo)
    om=2*np.arccos(tipo(-1))*np.arange(1,n+1,dtype=tipo)
    maximos=np.zeros(2)
    for i,q in enumerate(qs):
        tt=np.unique(ts[i]).astype(tipo)
        dt,dx=b.derivadas(tt,tipo(q))
        theta=tt[:,None]*om
        errs=[np.max(np.abs(dt-np.sum(np.cos(theta)*a[:,i],axis=1))),
              np.max(np.abs(dx-np.sum(np.sin(theta)*c[:,i],axis=1)))]
        maximos=np.maximum(maximos,errs)
    at,_=modos(b,n,[tipo(b.qstar)],os,tipo)
    traza=float(H-np.sum(at))
    return dict(traza_t=traza,deficit_local=1-4*(H-traza)**2,
                max_t=float(maximos[0]),max_q=float(maximos[1]),
                E_muestreado=float(max(maximos)),filas_q=len(qs))

def tau(b,n):
    if b.D<=1/n: return H
    return brentq(lambda u:b.retraso(u)-1/n,0,H,xtol=1e-15)
