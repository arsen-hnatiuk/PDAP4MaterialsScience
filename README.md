# PDAP4MaterialsScience
Code to reproduce the experiments in 

To run the code, install the `sissopp_env` conda environment from https://gitlab.com/sissopp_developers/sissopp.

Then, in that environment and from the `test` directory, run
```
python direct_test.py --experiment <target property>
```
for the direct experiment, and
```
python hierarchical_test.py --experiment <target property>
```
for the hierarchical experiment. The target properties are
```
"band_gap", "bulk_modulus", "cohesive_energy", "lattice_constant", "sf_driving_force", "thermal_conductivity"
```

The results of the tests are saved in `test/results_direct/` and `test/results_hierarchical/`, respectively.

To generate the plots that appear in the paper, use the `test/generate_plots.py` script. It uses hard-coded vaules that were taken directly from the experimental results.

The clean input data needs to be in the folder `test/data/<target_property>/clean_<target_property>.csv`. The first column has to be the unique data point identifier and the name of the column has to start with "#". This column will not be used in the symbolic feature generation. If a feature has a unit, it should appear in parentheses after the feature name. If the feature has a definition range, it should appear after a pipe "|" inside square brackets after the feature name and its unit. The column header of a feature called "L_min_prim" with the unit AA and definition range [1,100] should look like this: `L_min_prim (AA) | [1.0; 100.0]`. The target property follows the same rules as the features.