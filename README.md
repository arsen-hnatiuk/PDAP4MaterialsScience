# sisso
Code to reproduce the experiments in

To run the code, install the sissopp_env conda environment from https://gitlab.com/sissopp_developers/sissopp.

Then, run
```
python test/cv_test.py --experiment <data set name>
```
for the simple experiment, and
```
python test/ext_test.py --experiment <data set name>
```
for the hierarchical experiment. The dataset names are
```
"band_gap", "bulk_modulus", "cohesive_energy", "lattice_constant", "singlet_fission", "thermal_conductivity"
```

The results of the tests are saved in
```
test/results_cv/
```
and
```
test/results_ext/
```
respectively.