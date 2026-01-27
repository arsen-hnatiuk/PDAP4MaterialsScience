import pandas as pd
import numpy as np
from sklearn.model_selection import KFold
from sklearn.metrics import root_mean_squared_error
import os
import json
import time
import sys
import logging
from itertools import combinations
from sissopp import Inputs
from sissopp import FeatureSpace, SISSORegressor
from sissopp.py_interface import import_dataframe
from sissopp.postprocess.load_models import load_model
from sissopp.py_interface.import_dataframe import strip_units

module_path = os.path.abspath(os.path.join(".."))
if module_path not in sys.path:
    sys.path.append(module_path)
src_path = os.path.abspath(os.path.join("../src"))
if src_path not in sys.path:
    sys.path.append(src_path)
lib_path = os.path.abspath(os.path.join("../src/lib"))
if lib_path not in sys.path:
    sys.path.append(lib_path)
from lib.pdap import PDAP
from lib.measure import Measure
from sisso import SISSO


# Constants

rung = 2
max_dim = 5
max_dim_pdap = 5
alphas = np.logspace(-2, -0, 25).tolist()
n_sis = 50
n_res = 10
alpha = 5e-2
path = f"thermal_conductivity_full_rung_{rung}"  # f"bulk_modulus_rung_{rung}"
property = "log kappa_L"  # "lattice_constant"
property_unit = "Unitless"  # "AA","eV/AA^3"
initial_data_path = "raw_data/thermal_conductivity/thermal_conductivity_data.csv"  # "raw_data/hi_sisso/clean_lattice.csv"

ops = [
    "add",
    "sub",
    "abs_diff",
    "mult",
    "div",
    "inv",
    "exp",
    "sq",
    "cb",
    "sqrt",
    "cbrt",
    "log",
    "abs",
    "six_pow",
    "neg_exp",
]


# Load Data

df_features_target_units = pd.read_csv(initial_data_path, index_col=0)
df_features_target = strip_units(df_features_target_units)
df_features = df_features_target.copy().drop(columns=[property])


# Functions


def get_sisso_inputs(
    data_path: str, dim: int = max_dim, leave_out_inds: np.ndarray = np.array([])
):
    json_contents = {
        "data_file": data_path,
        "property_key": property,
        "desc_dim": int(min(dim, max_dim)),
        "n_sis_select": n_sis,
        "max_rung": rung,
        "n_rung_store": max(0, rung - 1),
        "n_rung_generate": 0 if rung < 3 else 1,
        "calc_type": "regression",
        "min_abs_feat_val": 1e-3,
        "max_abs_feat_val": 1e5,
        "n_residual": n_res,
        "n_models_store": 1,
        "leave_out_frac": 0.0,
        "leave_out_inds": leave_out_inds.tolist(),
        "opset": ops,
    }
    with open(f"local.json", "w") as outfile:
        json.dump(json_contents, outfile, indent=4)
    inputs = Inputs("local.json")
    feature_space = FeatureSpace(inputs)
    return inputs, feature_space


def generate_features(data_path: str, leave_out_indices: np.ndarray = np.array([])):
    inputs, feature_space = get_sisso_inputs(
        data_path, leave_out_inds=leave_out_indices
    )
    expressions = np.array([cur_feat.expr for cur_feat in feature_space.phi])
    units = np.array([cur_feat.unit for cur_feat in feature_space.phi])
    evals = np.array([cur_feat.value for cur_feat in feature_space.phi])
    print(f"Generated feature space of shape {evals.shape}")
    del feature_space, inputs
    return expressions, units, evals


def sparsify_pdap(u_exact, n: int, features: np.ndarray, y: np.ndarray):
    error = 1e14
    min_error = 10 * error
    combinatorial_combinations = combinations(u_exact.support, n)
    optimal_combination = None
    optimal_coefficients = None
    for combination in combinatorial_combinations:
        combination = np.array(combination).flatten()
        submatrix = np.vstack((features[combination], np.ones(features.shape[1]))).T
        try:
            least_squares, res, rank, s = np.linalg.lstsq(submatrix, y, rcond=None)
            local_error = root_mean_squared_error(
                np.matmul(submatrix, least_squares), y
            )
        except np.linalg.LinAlgError:
            local_error = min_error
        if local_error < min_error:
            min_error = local_error
            optimal_combination = combination
            optimal_coefficients = least_squares
    return optimal_combination, optimal_coefficients


# Initialization

initial_expressions, initial_units, initial_features = generate_features(
    initial_data_path
)
initial_df = pd.DataFrame(initial_features.T, columns=initial_expressions)

full_target = df_features_target[property].to_numpy()

kf_out = KFold(n_splits=5, random_state=10, shuffle=True)

indices_train_out = []
indices_test = []

for train_index, test_index in kf_out.split(df_features_target):
    indices_train_out.append(train_index)
    indices_test.append(test_index)

kf_in = KFold(n_splits=5, random_state=10, shuffle=True)

indices_train_in = []
indices_validation = []

for train_index, test_index in kf_in.split(
    df_features_target.iloc[indices_train_out[0], :]
):
    indices_train_in.append(train_index)
    indices_validation.append(test_index)

# df = pd.read_csv("raw_data/hi_sisso/cubic.csv", index_col=0)
# df_unseen_test = pd.concat(
#     [
#         df[df["A"] == "Na"],
#         df[df["A"] == "La"],
#         df[df["B"] == "V"],
#         df[df["B"] == "Pd"],
#         df[df["B"] == "Ge"],
#         df[df["B"] == "Bi"],
#     ]
# ).drop_duplicates()
# df_unseen_train_out = pd.concat([df, df_unseen_test]).drop_duplicates(
#     keep=False
# )  # drop all duplicates

# indices_train_out_unseen = df_unseen_train_out["id"].to_list()
# indices_test_unseen = df_unseen_test["id"].to_list()

# indices_train_in_unseen = []
# indices_validation_unseen = []

# for train_index, test_index in kf_in.split(df.iloc[indices_train_out_unseen, :]):
#     indices_train_in_unseen.append(train_index)
#     indices_validation_unseen.append(test_index)

# indices_train_out.append(np.array(indices_train_out_unseen))
# indices_test.append(np.array(indices_test_unseen))


# Cross-Validation


def main():
    sisso_time = 14564.194780826569
    pdap_time = 0
    all_sisso_rmses = [
        0.12315883924699535,
        0.6531752138168447,
        0.14818419934612298,
        0.3406894548559998,
        0.3105953431877676,
    ]
    all_pdap_rmses = []
    for fold in range(len(indices_train_out)):
        train_indices = indices_train_out[fold]
        test_indices = indices_test[fold]
        train_features = initial_features[:, train_indices]
        y = full_target[train_indices]
        sisso_rmses = []
        pdap_rmses = []

        for iteration in range(5):
            logging.info(
                "&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&"
            )
            logging.info(f"Fold {fold+1}, iteration {iteration+1}")
            if fold < 5:
                cv_indices = indices_train_in[iteration]
                val_indices = indices_validation[iteration]
            else:
                cv_indices = indices_train_in_unseen[iteration]
                val_indices = indices_validation_unseen[iteration]
            leave_out_idices = np.hstack((test_indices, train_indices[val_indices]))
            inner_features = train_features[:, cv_indices]
            inner_y = y[cv_indices]
            validation_df = df_features.iloc[train_indices].iloc[val_indices]
            validation_features = train_features[:, val_indices]
            validation_y = y[val_indices]

            # # SISSO
            # t = time.time()
            # report = {}
            # inputs, feature_space = get_sisso_inputs(initial_data_path, leave_out_inds=leave_out_idices)
            # exp_sisso = SISSORegressor(inputs, feature_space)
            # logging.getLogger().setLevel(logging.CRITICAL) # Supress logging
            # exp_sisso.fit()
            # logging.getLogger().setLevel(logging.INFO) # Return logging
            # local_sisso_rmse = []
            # for i in range(max_dim):
            #     model = load_model(f"models/train_dim_{i+1}_model_0.dat")
            #     coefs = model.coefs[0]
            #     constant = coefs[-1]
            #     selected_coefficients = coefs[:-1]
            #     selected_expressions = np.array([feat.expr for feat in model.feats])
            #     preds_val = model.eval_many(validation_df.values)
            #     rmse_val = root_mean_squared_error(validation_y, preds_val)
            #     local_sisso_rmse.append(rmse_val)
            #     report[f"dim_{i+1}"] = {
            #         "expressions": selected_expressions.tolist(),
            #         "coefficients": selected_coefficients,
            #         "constant": constant,
            #         "rmse_val": rmse_val
            #     }
            # sisso_rmses.append(local_sisso_rmse)
            # logging.info(f"SISSO: {local_sisso_rmse}")
            # with open(f"{path}/sisso_{fold}_{iteration}.json",'w') as outfile:
            #     json.dump(report, outfile, indent=4)
            # del exp_sisso, inputs, feature_space
            # sisso_time += time.time() - t

            # PDAP
            t = time.time()
            report = {}
            local_pdap_rmse = []
            u = Measure()
            c = 0
            for i, alpha in enumerate(alphas[::-1]):
                logging.info(f"alpha: {alpha}")
                exp_pdap = PDAP(K_transpose=inner_features, target=inner_y, alpha=alpha)
                u, c = exp_pdap.solve(tol=1e-10, u_0=u, c_0=c)
                if len(u.coefficients):
                    positions, solution = sparsify_pdap(
                        u, len(u.coefficients), inner_features, inner_y
                    )
                    constant = solution[-1]
                    selected_coefficients = solution[:-1]
                else:
                    constant = c
                    positions = u.support.flatten()
                    selected_coefficients = u.coefficients
                if len(positions):
                    selected_expressions = initial_expressions[positions]
                    preds_val = (
                        np.dot(
                            validation_features[positions, :].T, selected_coefficients
                        )
                        + constant
                    )
                else:
                    selected_expressions = np.array([])
                    preds_val = constant * np.ones(len(validation_y))
                rmse_val = root_mean_squared_error(validation_y, preds_val)
                local_pdap_rmse.append(rmse_val)
                report[i] = {
                    "alpha": alpha,
                    "expressions": selected_expressions.tolist(),
                    "coefficients": selected_coefficients.tolist(),
                    "constant": constant,
                    "rmse_val": rmse_val,
                }
                del exp_pdap
            pdap_rmses.append(local_pdap_rmse[::-1])
            logging.info(f"PDAP: {local_pdap_rmse[::-1]}")
            with open(f"{path}/pdap_{fold}_{iteration}.json", "w") as outfile:
                json.dump(report, outfile, indent=4)
            pdap_time += time.time() - t

            del inner_features, inner_y, validation_features, validation_y

        # Computing new features based on inner loop
        logging.info(
            f"------------------- Computing new features based on inner loop {fold+1} ------------------"
        )
        test_y = full_target[test_indices]

        # # SISSO
        # t = time.time()
        # sisso_df = df_features_target_units.copy()
        # sisso_rmses = np.array(sisso_rmses)
        # sisso_mean_rmses = sisso_rmses.mean(axis=0)
        # logging.info(f"SISSO mean RMSEs: {sisso_mean_rmses}")
        # sisso_std_rmses = sisso_rmses.std(axis=0)
        # logging.info(f"SISSO std RMSEs: {sisso_std_rmses}")
        # best_dim_sisso = np.argmin(sisso_mean_rmses + sisso_std_rmses) + 1
        # logging.info(
        #     f"Best SISSO dimension: {best_dim_sisso} with RMSE {sisso_mean_rmses[best_dim_sisso-1]:.4f} +/- {sisso_std_rmses[best_dim_sisso-1]:.4f}"
        # )

        # # Initial training to determine best features and model
        # inputs, feature_space = get_sisso_inputs(
        #     initial_data_path, dim=best_dim_sisso, leave_out_inds=test_indices
        # )
        # exp_sisso = SISSORegressor(inputs, feature_space)
        # logging.getLogger().setLevel(logging.CRITICAL)  # Supress logging
        # exp_sisso.fit()
        # logging.getLogger().setLevel(logging.INFO)  # Return logging
        # model = load_model(f"models/train_dim_{best_dim_sisso}_model_0.dat")
        # model_test = load_model(
        #     f"models/train_dim_{best_dim_sisso}_model_0.dat",
        #     f"models/test_dim_{best_dim_sisso}_model_0.dat",
        # )
        # added_constant = model.coefs[0][-1]
        # added_coefs = model.coefs[0][:-1]
        # added_features = []
        # for i, feat in enumerate(model_test.feats):
        #     expression = feat.expr
        #     added_features.append(expression)
        #     try:
        #         vals = initial_df[expression].values
        #     except KeyError:
        #         vals = np.zeros(len(initial_features[0]))
        #         vals[train_indices] = feat.value
        #         vals[test_indices] = feat.test_value
        #     if str(feat.unit) == "Unitless":
        #         sisso_df[f"feature_{i}"] = vals
        #     else:
        #         sisso_df[f"feature_{i} ({feat.unit})"] = vals
        # model_feature = model.eval_many(df_features.values)
        # if property_unit == "Unitless":
        #     sisso_df[f"model"] = model_feature
        # else:
        #     sisso_df[f"model ({property_unit})"] = model_feature
        # sisso_df_train = sisso_df.iloc[train_indices]
        # sisso_df_test = strip_units(sisso_df.iloc[test_indices])
        # sisso_df_test.drop(columns=[property], inplace=True)
        # sisso_df_path = f"{path}/sisso_features_fold_{fold}.csv"
        # sisso_df_train.to_csv(sisso_df_path)
        # del exp_sisso, sisso_df, inputs, feature_space

        # # Second training on extended feature set for testing
        # inputs, feature_space = get_sisso_inputs(sisso_df_path, dim=best_dim_sisso)
        # exp_sisso = SISSORegressor(inputs, feature_space)
        # logging.getLogger().setLevel(logging.CRITICAL)  # Supress logging
        # exp_sisso.fit()
        # logging.getLogger().setLevel(logging.INFO)  # Return logging
        # model = load_model(f"models/train_dim_{best_dim_sisso}_model_0.dat")
        # coefs = model.coefs[0]
        # constant = coefs[-1]
        # selected_coefficients = coefs[:-1]
        # selected_expressions = np.array([feat.expr for feat in model.feats])
        # preds_test = model.eval_many(sisso_df_test.values)
        # rmse_test = root_mean_squared_error(test_y, preds_test)
        # logging.info(f"SISSO test RMSE: {rmse_test}")
        # all_sisso_rmses.append(rmse_test)
        # report = {
        #     "cv_means": sisso_mean_rmses.tolist(),
        #     "cv_stds": sisso_std_rmses.tolist(),
        #     "model_features": added_features,
        #     "model_coefs": added_coefs,
        #     "model_constant": added_constant,
        #     "expressions": selected_expressions.tolist(),
        #     "coefficients": selected_coefficients,
        #     "constant": constant,
        #     "rmse_test": rmse_test,
        # }
        # with open(f"{path}/sisso_{fold}.json", "w") as outfile:
        #     json.dump(report, outfile, indent=4)
        # del exp_sisso, inputs, feature_space, sisso_df_train, sisso_df_test
        # sisso_time += time.time() - t

        # PDAP
        t = time.time()
        pdap_df = df_features_target_units.copy()
        pdap_rmses = np.array(pdap_rmses)
        pdap_mean_rmses = pdap_rmses.mean(axis=0)
        logging.info(f"PDAP mean RMSEs: {pdap_mean_rmses}")
        pdap_std_rmses = pdap_rmses.std(axis=0)
        logging.info(f"PDAP std RMSEs: {pdap_std_rmses}")
        initial_alpha_pos = np.argmin(pdap_mean_rmses)
        cv_value_to_beat = pdap_mean_rmses[initial_alpha_pos] + pdap_std_rmses[
            initial_alpha_pos
        ] / np.sqrt(
            5
        )  # CV+1SE
        best_alpha_pos = (
            np.argwhere(pdap_mean_rmses < cv_value_to_beat).flatten()[-1] + 1
        )  #  np.argmin(pdap_mean_rmses + pdap_std_rmses)
        best_alpha = alphas[best_alpha_pos]
        logging.info(
            f"Best alpha: {best_alpha} with RMSE {pdap_mean_rmses[best_alpha_pos]:.4f}"
        )

        # Initial training to determine best features and model
        u = Measure()
        c = 0
        for local_i, alpha in enumerate(alphas[best_alpha_pos:][::-1]):
            exp_pdap = PDAP(K_transpose=train_features, target=y, alpha=alpha)
            u, c = exp_pdap.solve(tol=1e-10, u_0=u, c_0=c)
            if len(u.coefficients) >= 20:
                break
            elif local_i != len(alphas[best_alpha_pos:]) - 1:
                del exp_pdap
        # solution_found = False
        # while not solution_found:
        #    exp_pdap = PDAP(K_transpose=train_features, target=y, alpha=best_alpha)
        #    u, c = exp_pdap.solve(tol=1e-10)
        #    if len(u.coefficients) > 50:
        #        logging.info(f"Solution too large at alpha {best_alpha}")
        #        best_alpha_pos += 1
        #        best_alpha = alphas[best_alpha_pos]
        #        del exp_pdap
        #    else:
        #        solution_found = True
        if len(u.coefficients):
            positions, solution = sparsify_pdap(
                u, len(u.coefficients), train_features, y
            )
            added_constant = solution[-1]
            added_coefs = solution[:-1]
        else:
            positions = np.array([])
            added_constant = c
            added_coefs = np.array([])
        # added_constant = c
        # added_coefs = u.coefficients
        # positions = u.support.flatten()
        added_features = []
        for i, position in enumerate(positions):
            expression = initial_expressions[position]
            unit = initial_units[position]
            added_features.append(expression)
            if str(unit) == "Unitless":
                pdap_df[f"feature_{i}"] = initial_features[position, :]
            else:
                pdap_df[f"feature_{i} ({unit})"] = initial_features[position, :]
        if len(positions):
            model_feature = (
                np.dot(initial_features[positions, :].T, added_coefs) + added_constant
            )
        else:
            model_feature = added_constant
        if property_unit == "Unitless":
            pdap_df[f"model"] = model_feature
        else:
            pdap_df[f"model ({property_unit})"] = model_feature
        pdap_df_path = f"{path}/pdap_features_fold_{fold}.csv"
        pdap_df.to_csv(pdap_df_path)
        del exp_pdap, pdap_df

        # Second training on extended feature set for testing
        pdap_expressions, pdap_units, pdap_features = generate_features(pdap_df_path)
        pdap_train_features = pdap_features[:, train_indices]
        pdap_test_features = pdap_features[:, test_indices]
        exp_pdap = PDAP(K_transpose=pdap_train_features, target=y, alpha=best_alpha)
        u, c = exp_pdap.solve(tol=1e-10)
        if len(u.coefficients):
            positions, solution = sparsify_pdap(
                u, len(u.coefficients), pdap_train_features, y
            )
            constant = solution[-1]
            selected_coefficients = solution[:-1]
            selected_expressions = pdap_expressions[positions]
        else:
            constant = c
            selected_coefficients = np.array([])
            selected_expressions = np.array([])
        # constant = c
        # selected_coefficients = u.coefficients
        # positions = u.support.flatten()
        if len(selected_coefficients):
            preds_test = (
                np.dot(pdap_test_features[positions, :].T, selected_coefficients)
                + constant
            )
        else:
            preds_test = constant * np.ones(len(test_y))
        rmse_test = root_mean_squared_error(test_y, preds_test)
        logging.info(f"PDAP test RMSE: {rmse_test}")
        all_pdap_rmses.append(rmse_test)
        report = {
            "cv_means": pdap_mean_rmses.tolist(),
            "cv_stds": pdap_std_rmses.tolist(),
            "model_features": added_features,
            "model_coefs": added_coefs.tolist(),
            "model_constant": added_constant,
            "expressions": selected_expressions.tolist(),
            "coefficients": selected_coefficients.tolist(),
            "constant": constant,
            "alpha": best_alpha,
            "rmse_test": rmse_test,
        }
        with open(f"{path}/pdap_{fold}.json", "w") as outfile:
            json.dump(report, outfile, indent=4)
        del exp_pdap, pdap_features, pdap_train_features, pdap_test_features
        pdap_time += time.time() - t

    logging.info(
        "==============================================================================="
    )
    logging.info(f"Total SISSO time: {sisso_time:.2f} seconds")
    logging.info(f"SISSO test RMSEs over folds: {all_sisso_rmses}")
    logging.info(
        f"SISSO average test RMSE: {np.mean(all_sisso_rmses):.4f} +/- {np.std(all_sisso_rmses):.4f}"
    )
    logging.info(f"Total PDAP time: {pdap_time:.2f} seconds")
    logging.info(f"PDAP test RMSEs over folds: {all_pdap_rmses}")
    logging.info(
        f"PDAP average test RMSE: {np.mean(all_pdap_rmses):.4f} +/- {np.std(all_pdap_rmses):.4f}"
    )
    report = {
        "sisso_all": all_sisso_rmses,
        "sisso_mean": np.mean(all_sisso_rmses),
        "sisso_std": np.std(all_sisso_rmses),
        "sisso_time": sisso_time,
        "max_sisso_dim": max_dim,
        "alphas": alphas,
        "pdap_all": all_pdap_rmses,
        "pdap_mean": np.mean(all_pdap_rmses),
        "pdap_std": np.std(all_pdap_rmses),
        "pdap_time": pdap_time,
    }
    with open(f"{path}/final_report.json", "w") as outfile:
        json.dump(report, outfile, indent=4)


if __name__ == "__main__":
    main()
