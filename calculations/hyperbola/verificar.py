"""Generate the hyperbolic-edge data tables."""
import csv
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
from hiperbola import H, AUX, Hiperbola, perfil, recta, trazas_parches, trazas_modales

ROOT=Path(__file__).resolve().parent

def escribir(name,head,rows):
    with (ROOT/name).open('w',newline='') as f:
        out=csv.writer(f)
        out.writerow(head);out.writerows(rows)

def validar_parches():
    rng=np.random.default_rng(20261202)
    rows=[]
    for alpha,delta in [(.5,.4),(1,.2),(3,.125),(3,.002)]:
        b=Hiperbola(alpha,delta)
        t=rng.uniform(0,H,12000);q=rng.uniform(-.05,1+b.y(H)+.05,t.size)
        dt,dx,labs=b.parches(t,q); v,w=b.caracteristicas(t,q)
        for tag in np.unique(labs):
            ix=labs==tag
            rows.append([alpha,delta,tag,np.sum(ix),float(max(abs(dt[ix]-v[ix]))),float(max(abs(dx[ix]-w[ix])))])
    assert set(r[2] for r in rows)==set(['L1','L2','L3','R1','R2','R3','C','vac'])
    assert max(max(r[4:]) for r in rows)<2e-12
    escribir('control_parches.csv',['alpha','delta','region','puntos','error_dt','error_dq'],rows)

def verificar():
    rows=[]
    for alpha in (.5,1.,3.):
        for n in (64,256,1024,4096,8192):
            for reg,delta in [('N^-2',n**-2.),('1/N',1/n),('3/N',3/n),('N^-1/2',n**-.5)]:
                b=Hiperbola(alpha,delta)
                tt,xx,aux=trazas_parches(b,n)
                ref=np.array([tt,xx,aux])
                err=None
                if n<=256:
                    err=float(max(abs(ref-trazas_modales(b,n))))
                    assert err<2e-8,(n,alpha,delta,err)
                quaderr=float(max(abs(ref-trazas_parches(b,n,8))))
                assert quaderr<1e-8,(alpha,n,reg,quaderr)
                tinv=H if b.D<=1/n else brentq(lambda u:b.d(u)-1/n,0,H,xtol=1e-15)
                terr=abs(tinv-b.tau(n))
                assert terr<1e-13
                t0,x0=recta(n,b.bar)
                rows.append([alpha,reg,n,delta,b.bar,b.D,b.tau(n),tt,xx,aux,t0,x0,
                             perfil(n*b.bar),perfil(2*n*b.bar),err,quaderr,terr])
    escribir('trazas.csv',['alpha','camino','N','delta_final','delta_cuerda','D','tau',
                          'T_punta','X_borde','X_aux','T_recta','X_recta','F_cuerda','F_2cuerda',
                          'error_modal','error_cuadratura','error_tau'],rows)
    print('máximos modal, refinamiento, tau:',max(r[14] for r in rows if r[14] is not None),max(r[15] for r in rows),max(r[16] for r in rows))
    return rows

if __name__=='__main__':
    validar_parches()
    datos=verificar()
