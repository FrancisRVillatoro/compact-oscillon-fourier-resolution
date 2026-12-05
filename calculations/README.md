# Reproducing the numerical results

The three directories are self-contained. Their scripts and their tabulated numerical outputs travel together. The programs use Python 3, NumPy and SciPy. NumPy 2.3.5 and SciPy 1.17.0 were used for the supplied tables on Linux, where NumPy's long double has an extended mantissa. No network access or GPU is required. Running the following commands in this directory regenerates the CSV files in place. The independent quadrature and parameter-refinement runs are included.

~~~sh
export OPENBLAS_NUM_THREADS=1
(cd pair && python verificar.py)
(cd hyperbola && python verificar.py)
(cd energy && python verificar.py && python contraste.py && python detector.py && python comprobar.py)
~~~

To check the consistency of the saved energy data without rerunning the quadratures, use the following command.

~~~sh
(cd energy && python comprobar.py)
~~~

The programs write positions as `q`, where the paper writes $x$, and call the gap of the paper the delay (`retraso`). The README of the repository lists the other correspondences.

## Matched pair

* `oscilones.py` constructs the initial data of boundaries A and B and evaluates the resulting field and its derivatives by characteristics. `verificar.py` generates three files.
* `trazas.csv` contains 40 rows (two boundaries, four paths and five cutoffs). `traza_t` is the error of the temporal derivative at the tip, $\mathcal{T}_N$. `traza_x` is the signed error of the spatial derivative at the interior point $t=1/8$, $x=x_*-1/8$, which the paper calls $\mathcal{S}_N$. `diferencia_modal` is the difference between the two independent procedures of Appendix C, recorded at $N=64$ and $256$; an empty entry at higher $N$ means the comparison was not performed.
* `campo_cotejo.csv` compares the field values computed from primitives or by quadrature in the characteristic cone at 48 positions and times. `campo_controles.csv` contains 24 energy, exterior-vacuum and sign checks.

## Constant proper acceleration

* `hiperbola.py` implements the hyperbolic trajectory, its closed-form gap and dwell time, the differentiated exact patches, the independent evaluation by characteristics, the temporal projections and the chord, which is the straight edge with the same displacement.
* `trazas.csv` contains 60 rows (three accelerations, four paths and five cutoffs). `T_punta` is the error of the temporal derivative at the tip, $\mathcal{T}_N$, `X_borde` is minus the error of the spatial derivative at $t=D$, $x=1$, which the paper calls $\mathcal{X}_N$, and `X_aux` is the interior error $\mathcal{S}_N$ defined above. `error_modal` is filled at $N=64$ and $256$. `error_cuadratura` is the change from 8 to 12 Gauss nodes per panel. `error_tau` compares the closed-form dwell time with the numerical inversion of the gap.
* `control_parches.csv` gives counts and maximum derivative differences, by patch and parameter choice, for 48,000 points. The fixed random seed is part of the driver.

## Energy and aperture

* `energias.csv` records 60 complete reconstructions (four edges, three paths and five cutoffs). Each row contains the dwell time `tau`, the signed error at the tip `traza_t`, the sampled maxima of the two derivative errors and the energy components. R is the straight edge and H the hyperbola at unit proper acceleration.
* `limite.csv` records four additional calculations at $N=1024$, $\delta=N^{-2}$. `refinamiento_1024.csv` gives their refined total energies, which are used in the paper. `detector.csv` comprises 20 measurements in an aperture of width $1/32$ centred on the tip of the initial velocity. Local, aperture and total relative deficits are fractions. Multiply each by 100 for the percentages in the paper.
* `controles.csv` contains the independent coefficient projections for 16 parameter choices; `refinamientos.csv` varies individual quadrature, mesh and precision settings for 16 parameter choices. `integracion_independiente.csv` records four independent energy comparisons at $N=32$. `coeficientes_limite.csv` tabulates the limiting coefficient $\Lambda_L(z)$ of the paper, in column `C`, for three lengths $L$ and three values of $z$.
* `E_media` denotes the spatially integrated, period-averaged energy of the truncated field. `defecto` is $1/24-E_{\rm media}$, and `deficit_global_rel` is 24 times this value. The `potencial` column includes sign reversals of the reconstructed field. The derivative maxima are sampled in space and time; the theorem of the paper supplies the uniform bounds.
