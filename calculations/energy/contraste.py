"""Energía independiente a N=32: coeficientes proyectados de las derivadas exactas."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from medicion import modelo, energia, modos, inv_y, gauss, H, L
from verificar import tabla

def medir(k):
    n=32; b=modelo(k,n**-2.)
    s0=H-L
    split=np.unique(np.r_[0,b.borde(s0),b.borde(H),b.qstar,1,1+b.borde(s0),1+b.borde(H)])
    q,w=gauss(np.unique(np.r_[np.linspace(0,1+b.borde(H),4*n+1),split]),4)
    joins=[0,1,b.qstar]
    for s in (0,s0,H):
        p,m=s+b.borde(s),s-b.borde(s)
        joins.extend((p,1-m,1+p,-m))
    om=2*np.pi*np.arange(1,n+1)
    co=[];si=[]
    for x in q:
        cuts=np.r_[0,H,abs(x-np.array(joins)),inv_y(b,x),inv_y(b,x-1)]
        sh=.5*2.**(-np.arange(1,38,2))
        t,v=gauss(np.unique(np.clip(np.r_[np.linspace(0,H,n+1),cuts,
              (cuts[:,None]+sh).ravel(),(cuts[:,None]-sh).ravel()],0,H)),10)
        dt,dx=b.derivadas(t,x)
        theta=om[:,None]*t
        co.append(4*np.dot(np.cos(theta),v*np.asarray(dt,float)))
        si.append(4*np.dot(np.sin(theta),v*np.asarray(dx,float)))
    a,c=np.array(co).T,np.array(si).T
    # Evaluación real de las dos derivadas y el campo en toda la semionda.
    # No usa Parseval, FFT ni la descomposición del potencial.
    t,v=gauss(np.linspace(0,H,4*n+1),8)
    theta=t[:,None]*om
    field=np.sin(theta)@(a/om[:,None])
    ft=np.cos(theta)@a
    fx=np.sin(theta)@c
    ref=float(2*v@((ft*ft+fx*fx)/2+abs(field))@w)
    value=energia(b,n,6,8,12)['E_media']
    return dict(borde=k,N=n,delta=b.delta,E_doble_integral=ref,
                E_ventana=value,diferencia=abs(ref-value))

if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:
        tabla('integracion_independiente.csv',list(pool.map(medir,'ABRH')))
