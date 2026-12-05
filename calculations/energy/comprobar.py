"""Verifica los CSV que acompañan al informe; devuelve error si falla un control."""
import csv
from math import pi
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def read(n):
    with (ROOT/n).open() as f: return list(csv.DictReader(f))

rows=read('energias.csv')
assert len(rows)==60
for r in rows:
    num=lambda k:float(r[k])
    assert abs(num('E_media')-(num('cuadratica')+num('potencial')))<1e-14
    assert abs(num('deficit_global_rel')-24*(1/24-num('E_media')))<1e-14
    assert abs(num('deficit_local')-4*num('traza_t')*(1-num('traza_t')))<1e-13
    assert num('E_muestreado')>=abs(num('traza_t'))-1e-10
    assert 0<num('tau')<=.5
ctl=read('controles.csv')
assert len(ctl)==16 and max(float(r['max_dif_coef']) for r in ctl)<1e-11
ref=read('refinamientos.csv')
for key,tol in [('cambio_orden_s',1e-13),('cambio_orden_q',4e-9),
                ('cambio_paso_t',1e-9),('cambio_malla_maximos',1e-9),
                ('cambio_modos_extendida',1e-11)]:
    assert max(float(r[key]) for r in ref)<tol
alt=read('integracion_independiente.csv')
assert len(alt)==4 and max(float(r['diferencia']) for r in alt)<3e-8
fine={r['borde']:float(r['E_media']) for r in read('refinamiento_1024.csv')}
for r in read('limite.csv'):
    assert abs(float(r['E_media'])-fine[r['borde']])<4e-12
assert len(read('detector.csv'))==20
for r in read('coeficientes_limite.csv'):
    if float(r['z'])==0:
        l=float(r['L'])
        assert abs(float(r['C'])-(l*l-l**3/3)/(4*pi*pi))<1e-16
print('Controles de la fase 4 correctos.')
