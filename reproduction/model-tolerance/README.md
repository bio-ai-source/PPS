# Angular tolerance in RPE1 replays

Use the environment in `reproduction/requirements.txt`. From the reproduction directory run

```sh
OPENBLAS_NUM_THREADS=1 python model-tolerance/tolerance.py
python model-tolerance/plot_tolerance.py
python rival-power/check_tolerance_geometry.py
```

The first script widens the archived RPE1 moment arcs at three visits by a declared per-visit angular deviation, then tests all three candidate rates against the exact projected set by intersecting their phase arcs on the circle. The same 10,000 draws serve every tolerance. At tolerance zero the script checks the four tracked outcomes against the baseline replay. The expanded arcs preserve every previously feasible candidate. With equal spacing the two rivals must remain aliases. Angles in the CSV are in degrees. The expansion uses a tolerance per slope family independently of the sampling uncertainty in the arcs.

The two-family overlap threshold describes existence of a matching pair of laws under bounded departures from each rate line. With gap 60 degrees per hour the shifted schedule reaches overlap at a per-visit tolerance of 6.25 degrees. This worst-case condition does not constrain the success fraction on each specific observed trajectory. Supplementary Note 3 gives the proof. The geometry script checks the threshold by enumerating periodic lifts and solving a linear program. The figure script reads the dense RPE1 reference, the split-direction window replay and the angular sensitivity CSV.
