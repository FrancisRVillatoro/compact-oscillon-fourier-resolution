# Code and data for "A dwell-time criterion for the temporal Fourier resolution of compact oscillons with moving boundaries"

Francisco R. Villatoro, Escuela de Ingenierías Industriales, Universidad de Málaga, Spain ([ORCID 0000-0003-4314-6213](https://orcid.org/0000-0003-4314-6213)).

This repository accompanies the article *A dwell-time criterion for the temporal Fourier resolution of compact oscillons with moving boundaries*, submitted to *Wave Motion*. It contains the Python programs that evaluate the exact compact oscillons of the signum-Gordon equation and the errors of their temporal Fourier series truncated after $N$ harmonics, the 13 CSV files of numerical results that these programs produce, and the scripts that print the tables and draw every figure of the article from those results.

## Contents

| Path | Content |
| --- | --- |
| `check_static.py` | Normalization check with the static oscillon. |
| `check_identities.py` | Independent check of the integral identities for the errors at prescribed points. |
| `make_tables.py` | Tables 1 and 3 and the other numbers quoted in the text. |
| `make_figures.py` | The 18 panels of Figures 1 to 5, as separate vector PDF files. |
| `calculations/pair/` | Boundaries A and B of Section 5: exact field, errors at prescribed points and field checks. |
| `calculations/hyperbola/` | The edge with constant proper acceleration of Section 6: exact patches, errors and patch checks. |
| `calculations/energy/` | The four families of Sections 7 and 8: sampled errors, energies, aperture and controls. |
| `calculations/README.md` | Commands that regenerate the 13 CSV files, parameters of each run and column definitions. |

## Requirements

Python 3 with NumPy and SciPy, and Matplotlib for the figures. No network access, GPU or LaTeX installation is needed; the figures use the Computer Modern fonts bundled with Matplotlib. The supplied tables were reproduced using Python 3.12.16, NumPy 2.3.5 and SciPy 1.17.0 on Linux. `check_identities.py`, `make_tables.py` and `make_figures.py` were last run with Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1 and Matplotlib 3.11.2. The hyperbola checks use NumPy's extended-precision floating-point type, whose precision depends on the platform.

## Reproduce the figures and tables

Run these commands from the root of the repository. `check_identities.py`, `make_tables.py` and `make_figures.py` take less than ten seconds each.

~~~sh
export OPENBLAS_NUM_THREADS=1
python check_static.py
python check_identities.py
python calculations/energy/comprobar.py
python make_tables.py
python make_figures.py
~~~

* `check_static.py` compares the period-averaged energy of the first harmonic of the static oscillon with the analytical value $4/\pi^4$, obtained by averaging Eq. (58) of [Klimas, Livramento and Streibel](https://arxiv.org/abs/2610.10746v1) at unit period.
* `check_identities.py` evaluates by quadrature the integral identities for the errors at the tip, at an interior point and at the edge, and compares them with the tabulated errors, which were obtained from the exact field. It also checks the closed sums for a straight edge and the bounds of Lemma 4 and Proposition 3. It needs only NumPy and does not import any other program of the repository.
* `comprobar.py` checks the consistency of the supplied energy data.
* `make_tables.py` prints Tables 1 and 3 and the numbers quoted in Sections 5, 7 and 8, including the dwell times of the infinitely differentiable trajectories of Section 5.3. With the option `--latex` it prints the rows of the two tables in LaTeX form.
* `make_figures.py` writes the 18 panels to the subdirectory `figures`, which git ignores, and prints the numbers of Figures 1 to 4 quoted in the text.

To regenerate the CSV files themselves, follow [the calculation instructions](calculations/README.md).

## From the article to the code and data

Paths in the second column are relative to `calculations`.

| Result | Data and interpretation |
| --- | --- |
| Figure 1, panels `fig1_*.pdf` | No table is read. The exact field of boundary A with $\delta=0.2$ and its temporal Fourier coefficients with $N=16$ are evaluated by `make_figures.py` with `Oscilon` (`energy/oscilones.py`) and `modos` (`energy/medicion.py`). The space-time diagram uses closed formulae. |
| Figure 2, top panels `fig2_gaps.pdf` and `fig2_profiles.pdf` | Closed formulae for the gaps and for the initial velocity profiles at $N=256$, $\delta=N^{-2}$. |
| Figure 2, bottom left `fig2_signal.pdf` | Exact velocity at the tip and its reconstruction with $N=256$ harmonics, evaluated by `make_figures.py` with `Oscilon.derivadas` and `modos`. |
| Figure 2, bottom right `fig2_tip_error.pdf` | `pair/trazas.csv`, column `traza_t` on the path `regimen=N^-2`. |
| Figure 3, top left `fig3_worldline.pdf` | Closed formulae of `Hiperbola` (`energy/hiperbola.py`) for $\alpha=3$, $\delta=0.16$. |
| Figure 3, other panels `fig3_tip.pdf`, `fig3_edge.pdf` and `fig3_arc_chord.pdf` | A sweep of 68 values of $N\delta$ for $\alpha=0.5$, 1 and 3 and $N=64$ and 1024, computed by `make_figures.py` with `trazas_parches`, `recta` and `perfil` of `energy/hiperbola.py`. The last panel uses $N=1024$ only. |
| Table 1, hyperbolic edge at $\alpha=1$, $N=8192$ | `hyperbola/trazas.csv`, columns `T_punta`, `X_borde` and `T_recta`. The profiles are evaluated at $z=N\delta$ with `perfil`, and the leading-order difference between arc and chord is evaluated by `make_tables.py`. |
| Table 2, the four families | Analytical. |
| Figure 4, `fig4_error_t.pdf` and `fig4_error_x.pdf` | `energy/energias.csv`, columns `tau`, `max_t` and `max_q` of the 60 rows. |
| Table 3, three energy deficits | `energy/limite.csv` (`deficit_local`), `energy/detector.csv` (`deficit_sensor_rel`, `N=1024`) and `energy/refinamiento_1024.csv` (`deficit_global_rel`). These columns are fractions and the table gives percentages. |
| Figure 5, panels `fig5_*.pdf` | `energy/energias.csv` with `regimen=N^-2` for $N=32,\dots,512$, `energy/limite.csv` and `energy/refinamiento_1024.csv` for $N=1024$, `energy/detector.csv` for the aperture, and `energy/coeficientes_limite.csv` at $z=0$ for the limits of the scaled deficit. |
| Numbers quoted in Sections 5, 7 and 8 | Printed by `make_tables.py`. |
| Numbers quoted for Figures 1 to 4 and in Section 6 | Printed by `make_figures.py`. |
| Controls of Appendix C | `pair/trazas.csv` (`diferencia_modal`), `pair/campo_cotejo.csv`, `pair/campo_controles.csv`, `hyperbola/trazas.csv` (`error_modal`), `hyperbola/control_parches.csv`, `energy/controles.csv`, `energy/integracion_independiente.csv`, `energy/limite.csv` with `energy/refinamiento_1024.csv`, and the output of `check_identities.py` and `check_static.py`. |

## Notation

The programs and the tables keep the names under which they were written. The article uses the following symbols.

| Programs and tables | Article |
| --- | --- |
| `q` | position $x$ |
| `qstar` | tip of the initial velocity profile, $x_*$ |
| `borde` (function) | trajectory of the left edge, $y(t)$ |
| `borde` (column) `A`, `B`, `R`, `H` | boundaries A and B, straight edge, hyperbolic edge |
| `retraso`, `d` | gap $d(u)$ |
| `tau` | dwell time $\tau_N$ |
| `delta`, `delta_final` | $\delta=1-v(H)$ |
| `delta_cuerda`, `bar` | $\bar\delta=D/H$ |
| `regimen`, `camino` | path $\delta(N)$ |
| `traza_t`, `T_punta` | error at the tip, $\mathcal{T}_N$ |
| `traza_x`, `X_aux` | error of the spatial derivative at the interior point, $\mathcal{S}_N$ |
| `X_borde` | error at the edge, $\mathcal{X}_N$ |
| `T_recta`, `X_recta` | the same errors for the chord, $\mathcal{T}_N^{\rm c}$ and $\mathcal{X}_N^{\rm c}$ |
| `perfil`, `F_cuerda`, `F_2cuerda` | profile $F$, and its values at $N\bar\delta$ and $2N\bar\delta$ |
| `max_t`, `max_q` | sampled values of $\varepsilon_t$ and $\varepsilon_x$ |
| `deficit_local` | relative deficit of the energy density at the velocity peak |
| `deficit_sensor_rel`, `anchura` | relative deficit of the energy in the aperture, and its width |
| `E_media`, `deficit_global_rel` | period-averaged total energy $\overline{E}_N$ and its relative deficit |
| `N_defecto` | scaled deficit $N(E-\overline{E}_N)$ |
| `coeficientes_limite.csv`, column `C` | limiting coefficient $\Lambda_L(z)$ |

## Glossary

The programs in `calculations` keep their original Spanish names, comments and messages. The most frequent words are *borde* (edge or boundary), *retraso* (gap), *traza* (error at a prescribed point), *punta* (tip), *recta* (straight edge), *cuerda* (chord), *hipérbola* (hyperbola), *parches* (patches), *características* (characteristics), *régimen* and *camino* (path), *modos* (Fourier coefficients), *energía* and *energías* (energy), *defecto* and *déficit* (deficit), *sensor* and *detector* (aperture), *ventana* (window), *anchura* (width), *cotejo* (comparison), *controles* (checks), *refinamiento* (refinement), *contraste* (independent comparison), *medición* (measurement), *verificar* (generate and verify), *comprobar* (check) and *semionda* (half period). The energy calculations are called *fase 4* in some messages.

## License

The code is distributed under the MIT License (`LICENSE`).

## Citation

If you use this code or these data, please cite the article and this repository. The file `CITATION.cff` gives the citation of the repository.

## Funding

This work was supported by the Universidad de Málaga, Spain, through its Plan Propio de Investigación, Transferencia y Divulgación Científica (project PRO-B4-2026-011).
