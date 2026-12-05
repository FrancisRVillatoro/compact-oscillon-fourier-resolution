"""Generate the matched-pair data tables."""
from pathlib import Path
import csv
import numpy as np
from scipy.special import roots_legendre, sici, gamma
from scipy.integrate import quad
from scipy.optimize import brentq
from oscilones import H,C,L,A,GAMMA,Oscilon
ROOT=Path(__file__).resolve().parent

def escribir(nombre, columnas, filas):
    with (ROOT/nombre).open('w',newline='') as f:
        out=csv.writer(f)
        out.writerow(columnas)
        out.writerows(filas)

def gauss(nudos, orden):
    puntos,pesos=roots_legendre(orden)
    x=np.unique(nudos)
    m=(x[:-1]+x[1:])/2
    h=np.diff(x)/2
    return (m[:,None]+h[:,None]*puntos).ravel(),(h[:,None]*pesos).ravel()

def perfil(z):
    if z==0: return L/2
    k=2*np.pi*z
    return L*(np.pi/2-sici(k*L)[0])/np.pi + 2*np.sin(k*L/2)**2/(np.pi*k)

def traza_cauchy(b,n,espacial,orden=10):
    q=b.qstar-A if espacial else b.qstar
    posiciones=[0,1,b.qstar]
    for s in [0,H-L,H]:
        p,m=s+b.borde(s),s-b.borde(s)
        posiciones.extend([p,1-m,1+p,-m])
    base=np.array([0,A,H,b.D]+[abs(q-x) for x in posiciones])
    shifts=H*2.0**(-np.arange(1,48))
    knots=np.r_[np.linspace(0,H,n+1),base,(base[:,None]+shifts).ravel(),(base[:,None]-shifts).ravel()]
    t,w=gauss(np.clip(knots,0,H),orden)
    def dirichlet(s):
        return (2*n+1)*np.sinc((2*n+1)*s)/np.sinc(s)
    dt,dx=b.derivadas(t,q)
    if espacial:
        return b.derivadas(A,q)[1]-np.dot(w,(dirichlet(A-t)-dirichlet(A+t))*dx)
    return H-2*np.dot(w,dirichlet(t)*dt)

def traza_modal(b,n):
    t,w=gauss(np.r_[np.linspace(0,H,n+4),H-L],12)
    y=b.borde(t)
    st=sx=0.
    for j in range(1,n+1):
        a=2*np.pi*j
        f=(4/a)*w*np.sin(a*t)
        st+=np.dot(f,1-np.cos(a*(b.qstar-y)))
        sx+=np.sin(a*A)*np.dot(f,np.sin(a*(b.qstar-A-y)))
    z=brentq(lambda s:s+b.borde(s)-(b.qstar-2*A),0,H)
    return np.array([H-st,(H-z)/2-sx])

def obtener_trazas():
    rows=[]
    for regimen in ('N^-2','1/N','3/N','N^-1/2'):
        for n in (64,256,1024,4096,16384):
            delta={'N^-2':n**-2.,'1/N':1/n,'3/N':3/n,'N^-1/2':n**-.5}[regimen]
            for label in ('A','B'):
                b=Oscilon(label,delta)
                tt,tx=[traza_cauchy(b,n,esp) for esp in (False,True)]
                err=None
                if n<=256:
                    err=max(abs(np.array([tt,tx])-traza_modal(b,n)))
                    assert err<2e-10
                tau=H if b.D<=1/n else brentq(lambda u:b.retraso(u)-1/n,0,H)
                rows.append([regimen,label,n,delta,tau,tt,tx,err])
    escribir('trazas.csv',['regimen','borde','N','delta','tau','traza_t','traza_x','diferencia_modal'],rows)
    return rows

def pruebas_campo():
    rows=[]
    for delta in [1/16,1/256]:
        for label in ['A','B']:
            b=Oscilon(label,delta)
            for t in (0.,.125,.25,.375,.5,.75):
                s=min(t,1-t)
                y=b.borde(s)
                pts=[y,1+y]
                for a in [0,H-L,H]:
                    pp,mm=a+b.borde(a),a-b.borde(a)
                    for z in [pp,1-mm,1+pp,-mm]:
                        pts.extend([z-s,z+s])
                base=np.unique(np.clip(np.r_[np.linspace(y,1+y,81),pts],y,1+y))
                shifts=2.**(-np.arange(4,36))
                knots=np.clip(np.r_[base,(np.array(pts)[:,None]+shifts).ravel(),(np.array(pts)[:,None]-shifts).ravel()],y,1+y)
                q,w=gauss(knots,12)
                f=b.campo(t,q)
                dt,dx=b.derivadas(t,q)
                energy=np.dot(w,.5*(dt*dt+dx*dx)+abs(f))
                outside=np.r_[np.linspace(-.5,y,13),np.linspace(y+1,2,13)]
                vac=max(abs(b.campo(t,outside)))
                sign=(1 if t<=H else -1)
                defect=max(0.,-np.min(sign*f))
                assert max(abs(energy-1/24),vac,defect)<1e-10
                rows.append([label,delta,t,energy,vac,defect])
    escribir('campo_controles.csv',['borde','delta','t','energia','residuo_exterior','defecto_signo'],rows)
    return max(abs(r[3]-1/24) for r in rows),max(r[4] for r in rows)

def campo_integrado(b,t,q):
    # Segunda evaluación escalar de d'Alembert por cuadratura directa.
    # Invierte s +/- y(s) con Brent y no utiliza las primitivas de campo().
    a,upper=q-t,q+t
    trans=H-L
    def p(s): return s+b.borde(s)
    def m(s): return s-b.borde(s)
    def velocidad(x):
        if not 0<x<1: return 0.
        f,z=(p,x) if x<=b.qstar else (m,1-x)
        return brentq(lambda s:f(s)-z,0,H,xtol=5e-15)
    pts=[x for x in (0.,1.,p(trans),1-m(trans),b.qstar) if a<x<upper]
    initial=quad(velocidad,a,upper,points=pts,epsabs=4e-14,epsrel=4e-13)[0]
    def overlap(s):
        return max(0.,min(upper-s,1+b.borde(s))-max(a+s,b.borde(s)))
    breaks=[trans] if 0<trans<t else []
    for f,z in ((p,upper),(p,upper-1),(m,-a),(m,1-a)):
        if f(0)<z<f(t): breaks.append(brentq(lambda s:f(s)-z,0,t,xtol=5e-15))
    area=quad(overlap,0,t,points=breaks,epsabs=4e-14,epsrel=4e-13)[0]
    return (initial-area)/2

def cotejar_campos():
    rows=[]
    for k in ('A','B'):
        for delta in (1/16,1/256):
            b=Oscilon(k,delta)
            for t in (1/8,5/16):
                for offset in (-.03,.02,.37,.81,.97,1.05):
                    q=float(b.borde(t)+offset)
                    closed=float(b.campo(t,q))
                    direct=campo_integrado(b,t,q)
                    rows.append((k,delta,t,q,closed,direct,abs(closed-direct)))
    escribir('campo_cotejo.csv',['borde','delta','t','q','campo_primitivas','campo_cuadratura','error_absoluto'],rows)
    err=max(row[-1] for row in rows)
    assert err<5e-13
    return err

if __name__=='__main__':
    data=obtener_trazas()
    e,v=pruebas_campo()
    ee=cotejar_campos()
    print("Cotejo de campos completos:",ee)
    print('Máximos de error absoluto en energía y vacío:',e,v)
    print('Diferencia entre proyección modal y Cauchy:',max(r[7] for r in data if r[7] is not None))
    print('Perfiles z=0,1,3:',[perfil(z) for z in (0,1,3)])
    print('Constante subdominante:',gamma(1/3)/(2*np.pi*(2*np.pi*GAMMA)**(1/3)))
