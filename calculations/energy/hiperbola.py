"""Oscilón de Hahne et al. (JHEP 01 (2020) 006, §III.E), T=1, V=0.
Convención de semionda positiva. Trazas de derivadas por dos vías independientes.
"""
import numpy as np
from scipy.special import roots_legendre, sici

H = 0.5
AUX = 0.125

class Hiperbola:
    def __init__(self, alpha, delta):
        if not (alpha > 0 and 0 < delta < 1):
            raise ValueError('Se requiere alpha>0 y 0<delta<1')
        self.alpha, self.delta = alpha, delta
        self.k = np.sqrt(delta/(2-delta))
        self.pH = (1-delta)/np.sqrt(delta*(2-delta))
        self.p0 = self.pH-alpha*H
        if self.p0<0:
            raise ValueError('La semionda no es creciente: p(0)<0')
        self.gH, self.g0 = np.hypot(1,self.pH), np.hypot(1,self.p0)
        self.D = self.d(H)
        self.qstar = 1-self.D
        self.bar = self.D/H

    def d(self,u):
        p = self.pH-self.alpha*np.asarray(u)
        g = np.hypot(1,p)
        return u*(self.k+1/(g+p))/(self.gH+g)

    def y(self,s):
        p = self.p0+self.alpha*np.asarray(s)
        return s*(p+self.p0)/(np.hypot(1,p)+self.g0)

    def tau(self,n):
        eta=1/n
        return min(H,eta/2+eta/(2*self.k*(self.k+self.alpha*eta)))

    def patch_parameters(self):
        # Parámetros de III.32-33 recalculados en precisión extendida.
        ld=np.longdouble
        delta,alpha=ld(self.delta),ld(self.alpha)
        p0=(1-delta)/np.sqrt(delta*(2-delta))-alpha*ld(H)
        g0=np.hypot(ld(1),p0)
        return (g0+p0)/alpha,1/((g0+p0)*alpha)

    def parches(self,t,q):
        """Derivadas de III.34-43 con las regiones de III.44-48 (0<=t<=1/2)."""
        t,q=np.broadcast_arrays(np.asarray(t,np.longdouble),np.asarray(q,np.longdouble))
        shape=t.shape
        t,q=t.ravel(),q.ravel()
        dt=np.zeros_like(t); dx=np.zeros_like(t)
        label=np.full(t.shape,'vac',dtype='U3')
        AA,BB=self.patch_parameters()
        d=np.longdouble(self.D); qs=1-d
        inside=(q>=self.y(t))&(q<=1+self.y(t))
        # La primera asignación gana sobre un empalme; las primeras derivadas coinciden.
        for right in (False,True):
            x=1-q if right else q
            a,b=(-BB,-AA) if right else (AA,BB)
            j=d if right else qs
            masks=((x>=t)&(x+t<=j),(x<t)&(x+t<=j),(x<=t)&(x+t>=j))
            for i,region in enumerate(masks,1):
                take=inside&(label=='vac')&region
                xx,tt=x[take],t[take]
                if i==1:
                    U,V=xx+tt+a,xx-tt+a
                    T=(2*tt-xx-b)/2+a*b*(1/U+1/V)/4
                    X=-tt/2+a*b*(1/U-1/V)/4
                elif i==2:
                    U,V=xx+tt+a,xx-tt+b
                    fac=(a*b/(U*V)-1)/4
                    T,X=fac*(V-U),fac*(V+U)
                else:
                    U,V=xx+tt+b-1,xx-tt+b
                    T=(xx+2*tt+a-H)/2-a*b*(1/U+1/V)/4
                    X=(tt-H)/2-a*b*(1/U-1/V)/4
                # El artículo toma una primera semionda negativa.
                dt[take]=-T
                dx[take]=X if right else -X
                label[take]=('R' if right else 'L')+str(i)
        take=inside&(label=='vac'); x=q[take]; tt=t[take]
        U,V=x+tt+BB-1,x-tt+AA
        fac=(1-AA*BB/(U*V))/4
        dt[take]=-fac*(V-U)-2*tt+H
        dx[take]=-fac*(V+U);label[take]='C'
        return tuple(v.reshape(shape) for v in (dt,dx,label))

    def caracteristicas(self,t,q):
        # Inversas algebraicas independientes de la selección de parches.
        # s=(P-M?); a partir de la hipérbola en coordenadas nulas:
        # M = k0*P/(1/k0+alpha*P); s=(P+M)/2.
        k0=1/(self.g0+self.p0)
        def pinv(z):
            z=np.clip(z,0,self.qstar)
            return .5*z*(1+k0/(1/k0+self.alpha*z))
        def minv(z):
            z=np.clip(z,0,self.D)
            return .5*z*(1+(1/k0)/(k0-self.alpha*z))
        def psi(z):
            return np.where(z<=self.qstar,pinv(z),minv(1-z))
        p=psi(q+t)-np.minimum(t,pinv(q+t))+np.minimum(t,pinv(q+t-1))
        m=psi(q-t)-np.minimum(t,minv(1+t-q))+np.minimum(t,minv(t-q))
        return (p+m)/2,(p-m)/2

def gauss(nudos,orden):
    p,w=roots_legendre(orden)
    x=np.unique(np.clip(nudos,0,H))
    h=np.diff(x)/2
    return ((x[:-1]+h)[:,None]+h[:,None]*p).ravel(),(h[:,None]*w).ravel()

def perfil(z):
    if z==0: return .25
    return .25-sici(np.pi*z)[0]/(2*np.pi)+np.sin(np.pi*z/2)**2/(np.pi**2*z)

def recta(n,delta):
    j=np.arange(1,n+1)
    w=np.pi*j
    den=delta*(2-delta)
    t=.5-np.sum(((1-(-1.)**j)+2*np.sin(w*delta/2)**2/den)/w**2)
    x=(1-delta)/(2*(2-delta))-np.sum(np.sin(w*delta)**2/(den*w**2))
    return t,x

def trazas_parches(b,n,orden=12):
    result=[]
    d=np.longdouble(b.D)
    for t0,q,espacial,signo in [(0,1-d,False,1),(d,1,True,-1),(AUX,1-d-AUX,True,1)]:
        splits=np.array([0,H,t0,q,1-q,abs(1-d-q),abs(d-(1-q))],dtype=np.longdouble)
        # Sobre estas tres trazas sólo cruzan fronteras rectilíneas interiores.
        t,w=gauss(np.r_[np.linspace(0,H,n+1),splits],orden)
        dt,dx,_=b.parches(t,q)
        def D(w):
            return (2*n+1)*np.sinc((2*n+1)*w)/np.sinc(w)
        dt0,dx0,_=b.parches(t0,q)
        if espacial:
            result.append(float(signo*(dx0-np.dot(w,(D(t0-t)-D(t0+t))*dx))))
        else:
            result.append(float(dt0-2*np.dot(w,D(t)*dt)))
    return np.array(result)

def trazas_modales(b,n):
    s,w=gauss(np.linspace(0,H,n+5),14)
    y=b.y(s); ts=np.array([0.,b.D,AUX]); qs=np.array([b.qstar,1.,b.qstar-AUX])
    exact=np.array([b.caracteristicas(t,q)[int(j>0)] for j,(t,q) in enumerate(zip(ts,qs))])
    app=np.zeros(3)
    for j in range(1,n+1):
        om=2*np.pi*j; common=4/om*w*np.sin(om*s)
        app[0]+=np.dot(common,1-np.cos(om*(qs[0]-y)))
        for i in (1,2):
            app[i]+=np.sin(om*ts[i])*np.dot(common,np.sin(om*(qs[i]-y)))
    return (exact-app)*[1,-1,1]
