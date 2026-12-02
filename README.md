# PDAP4MaterialScience
Code to reproduce the experiments in 

To run the code, install the sissopp_env conda environment from https://gitlab.com/sissopp_developers/sissopp.

Then, in that environment, run
```
python test/direct_test.py --experiment <target property>
```
for the direct experiment, and
```
python test/hierarchical_test.py --experiment <target property>
```
for the hierarchical experiment. The target properties are
```
"band_gap", "bulk_modulus", "cohesive_energy", "lattice_constant", "singlet_fission", "thermal_conductivity"
```

The results of the tests are saved in `test/results_direct/` and `test/results_hierarchical/`, respectively.

To generate the plots that appear in the paper, use the `test/generate_plots.py` script. It uses hard-coded vaules that were taken directly from the experimental results.

Lastly, the notebook `test/process_data_and_models.ipynb` contains example code for preprocessing materials data into a SISSO-readable format, as well as code to format the computed models into a Tex-friendly form.