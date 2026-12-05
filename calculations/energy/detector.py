"""Sensor espacial en la sección t=0 y refinamiento del caso N=1024."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import numpy as np
from scipy.integrate import quad
from scipy.special import sici
from medicion import modelo, energia, modos, gauss, H, L
from verificar import tabla

def g_limite(longitud,z):
    # N (E - E_N) para un tramo de longitud dada.
    def integrando(h):
        x=2*np.pi*z*h
        return (longitud-h)*(1-h)*(np.cos(x)-x*(np.pi/2-sici(x)[0]))
    return quad(integrando,0,longitud,epsabs=2e-15)[0]/(2*np.pi**2)

def sensor(b,n,h,orden):
    lo,hi=b.qstar-h/2,b.qstar+h/2
    saltos=np.array([b.qstar,1,b.qstar+b.delta*L,1-((H-L)-b.borde(H-L))])
    offsets=2.**(-np.arange(4,43))
    split=np.clip(np.r_[np.linspace(lo,hi,max(24,int(np.ceil(8*h*n)))+1),saltos,
            (saltos[:,None]+offsets).ravel(),(saltos[:,None]-offsets).ravel()],lo,hi)
    q,w=gauss(np.unique(split),orden)
    a,_=modos(b,n,q,8)
    exacta=np.array(b.derivadas(0,q)[0],float)**2/2
    rec=a.sum(axis=0)**2/2
    return float(w@exacta),float(w@rec),float(w@abs(exacta-rec))

def medir(job):
    k,n=job; b=modelo(k,n**-2.)
    h=1/32
    ex,rec,l1=sensor(b,n,h,8)
    ex2,rec2,l12=sensor(b,n,h,12)
    return dict(borde=k,N=n,delta=b.delta,anchura=h,E_sensor=ex,E_sensor_N=rec,
                deficit_sensor_rel=(ex-rec)/ex,error_L1_rel=l1/ex,
                cambio_refinamiento=max(abs(ex-ex2),abs(rec-rec2)),cambio_L1=abs(l1-l12))

def refinar(k):
    n=1024;b=modelo(k,n**-2.)
    e=energia(b,n,7,9,16)
    return dict(borde=k,N=n,E_media=e['E_media'],deficit_global_rel=24*e['defecto'],
                N_defecto=n*e['defecto'])

if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:
        tabla('detector.csv',list(pool.map(medir,product('ABRH',(64,128,256,512,1024)))))
    with ProcessPoolExecutor(2) as pool:
        tabla('refinamiento_1024.csv',list(pool.map(refinar,'ABRH')))
    tabla('coeficientes_limite.csv',[dict(L=j,z=z,C=g_limite(j,z)) for j in (0.,1/6,1/2) for z in (0.,1.,3.)])
