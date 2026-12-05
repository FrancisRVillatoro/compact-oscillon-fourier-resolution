"""Reproduce las tablas de la fase 4. Ejecutar con OPENBLAS_NUM_THREADS=1."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import os, csv
import numpy as np
from medicion import modelo, energia, maximos, tau, modos, inv_y, gauss, H, L
from hiperbola import recta
OUT=Path(__file__).resolve().parent
REG={'N^-2':-2.,'1/N':-1.,'N^-1/2':-.5}
def tabla(name,rows):
    with (OUT/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)

def fila(job):
    k,r,n=job
    delta=n**REG[r]
    b=modelo(k,delta)
    e=energia(b,n,oq=6,os=8,ft=12)
    m=maximos(b,n,densidad=48,os=8)
    return dict(borde=k,regimen=r,N=n,delta=delta,tau=tau(b,n),**m,**e,
                deficit_global_rel=24*e['defecto'],N_defecto=n*e['defecto'])

def refinamiento(job):
    k,r,n=job
    b=modelo(k,n**REG[r])
    base=energia(b,n,oq=6,os=8,ft=12)
    t0=maximos(b,n,densidad=48,os=8)
    e=base['E_media']
    qq=[b.qstar,1,b.qstar-1/8,b.borde(.21),1+b.borde(.29)]
    ac=modos(b,n,qq,8)
    ace=modos(b,n,np.array(qq,np.longdouble),12,np.longdouble)
    return dict(borde=k,regimen=r,N=n,
                cambio_orden_s=abs(energia(b,n,6,12,12)['E_media']-e),
                cambio_orden_q=abs(energia(b,n,10,8,12)['E_media']-e),
                cambio_paso_t=abs(energia(b,n,6,8,24)['E_media']-e),
                cambio_malla_maximos=abs(maximos(b,n,96,8)['E_muestreado']-t0['E_muestreado']),
                cambio_modos_extendida=float(np.max(np.abs(np.array(ac)-np.array(ace)))),
                cambio_traza_extendida=float(abs(np.sum(ac[0][:,0])-np.sum(ace[0][:,0]))))

def proyeccion(job):
    k,r,n=job
    b=modelo(k,n**REG[r])
    # Proyección directa en el campo exacto, independiente de la ventana móvil.
    s0=H-L
    joins=[0,1,b.qstar]
    for s in (0,s0,H):
        p,m=s+b.borde(s),s-b.borde(s)
        joins.extend((p,1-m,1+p,-m))
    qs=np.unique([b.qstar,1,b.qstar-1/8,b.borde(.21),1+b.borde(.29),.23,1.14])
    a,c=modos(b,n,qs,8)
    err=0.;trace_err=0.
    om=2*np.pi*np.arange(1,n+1)
    for i,q in enumerate(qs):
        cuts=np.r_[0,H,abs(q-np.array(joins)),inv_y(b,q),inv_y(b,q-1)]
        shifts=.5*2.**(-np.arange(1,43))
        t,w=gauss(np.unique(np.clip(np.r_[np.linspace(0,H,n+1),cuts,
              (cuts[:,None]+shifts).ravel(),(cuts[:,None]-shifts).ravel()],0,H)),12)
        ft,fx=b.derivadas(t,q)
        phase=om[:,None]*t
        cc=4*np.dot(np.cos(phase),w*np.array(ft,float))
        ss=4*np.dot(np.sin(phase),w*np.array(fx,float))
        err=max(err,np.max(abs(cc-a[:,i])),np.max(abs(ss-c[:,i])))
        if q==b.qstar: trace_err=abs(np.sum(cc-a[:,i]))
    ert=erx=''
    if k=='R':
        rt,rx=recta(n,b.delta)
        ct,cx=modos(b,n,[b.qstar,1],8)
        ert=abs(H-ct[:,0].sum()-rt)
        xrec=np.dot(cx[:,1],np.sin(om*b.D))
        erx=abs(xrec-b.derivadas(b.D,1.)[1]-rx)
    return dict(borde=k,regimen=r,N=n,max_dif_coef=err,dif_traza_temporal=trace_err,
                dif_recta_t=ert,dif_recta_q=erx)

def escala_alta(job):
    k,n=job
    b=modelo(k,n**-2.)
    ee=energia(b,n,oq=5,os=7,ft=8)
    a,_=modos(b,n,[b.qstar])
    tr=H-a.sum()
    return dict(borde=k,N=n,delta=b.delta,traza_t=tr,deficit_local=1-4*(H-tr)**2,
                **ee,N_defecto=n*ee['defecto'],deficit_global_rel=24*ee['defecto'])

if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=int(os.environ.get('OSC_PROCESOS','3'))) as pool:
        for name,fun,jobs in [
            ('energias.csv',fila,product('ABRH',REG,(32,64,128,256,512))),
            ('controles.csv',proyeccion,product('ABRH',('N^-2','1/N'),(32,64))),
            ('refinamientos.csv',refinamiento,product('ABRH',('N^-2','N^-1/2'),(64,256))),
            ('limite.csv',escala_alta,product('ABRH',(1024,)))]:
            tabla(name,list(pool.map(fun,jobs)))
            print(name,flush=True)
