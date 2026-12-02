# import pandas as pd
# import numpy as np
# from sklearn.model_selection import KFold
# from sklearn.metrics import root_mean_squared_error
# import os
# import json
# import time
# from pathlib import Path
# from collections import defaultdict
# import argparse
# import sys
# import logging
# from itertools import combinations
# from sissopp import Inputs
# from sissopp import FeatureSpace, SISSORegressor
# from sissopp.py_interface import import_dataframe
# from sissopp.postprocess.load_models import load_model
# from sissopp.py_interface.import_dataframe import strip_units

# module_path = os.path.abspath(os.path.join(".."))
# if module_path not in sys.path:
#     sys.path.append(module_path)
# src_path = os.path.abspath(os.path.join("../src"))
# if src_path not in sys.path:
#     sys.path.append(src_path)
# lib_path = os.path.abspath(os.path.join("../src/lib"))
# if lib_path not in sys.path:
#     sys.path.append(lib_path)
# from lib.pdap import PDAP
# from lib.measure import Measure


# def get_sisso_inputs(
#     data_path: str, dim: int, leave_out_inds: np.ndarray = np.array([])
# ):
#     rung = 2
#     n_sis = 50
#     n_res = 10
#     ops = [
#         "add",
#         "sub",
#         "abs_diff",
#         "mult",
#         "div",
#         "inv",
#         "exp",
#         "sq",
#         "cb",
#         "sqrt",
#         "cbrt",
#         "log",
#         "abs",
#         "six_pow",
#         "neg_exp",
#     ]
#     json_contents = {
#         "data_file": data_path,
#         "property_key": property,
#         "desc_dim": int(min(dim, max_dim)),
#         "n_sis_select": n_sis,
#         "max_rung": rung,
#         "n_rung_store": max(0, rung - 1),
#         "n_rung_generate": 0 if rung < 3 else 1,
#         "calc_type": "regression",
#         "min_abs_feat_val": 1e-3,
#         "max_abs_feat_val": 1e5,
#         "n_residual": n_res,
#         "n_models_store": 1,
#         "leave_out_frac": 0.0,
#         "leave_out_inds": leave_out_inds.tolist(),
#         "opset": ops,
#     }
#     with open(f"local.json", "w") as outfile:
#         json.dump(json_contents, outfile, indent=4)
#     inputs = Inputs("local.json")
#     feature_space = FeatureSpace(inputs)
#     return inputs, feature_space


# def generate_features(data_path: str, leave_out_indices: np.ndarray = np.array([])):
#     inputs, feature_space = get_sisso_inputs(
#         data_path, dim=max_dim, leave_out_inds=leave_out_indices
#     )
#     expressions = np.array([cur_feat.expr for cur_feat in feature_space.phi])
#     units = np.array([cur_feat.unit for cur_feat in feature_space.phi])
#     evals = np.array([cur_feat.value for cur_feat in feature_space.phi])
#     print(f"Generated feature space of shape {evals.shape}")
#     del feature_space, inputs
#     return expressions, units, evals


# def sparsify_pdap(u_exact: Measure, n: int, features: np.ndarray, y: np.ndarray):
#     error = 1e14
#     min_error = 10 * error
#     optimal_combination = None
#     optimal_coefficients = None
#     if not n:
#         submatrix = np.ones((features.shape[1], 1))
#         # try:
#         least_squares, res, rank, s = np.linalg.lstsq(submatrix, y, rcond=None)
#         local_error = root_mean_squared_error(np.matmul(submatrix, least_squares), y)
#         # except np.linalg.LinAlgError:
#         #     local_error = min_error
#         if local_error < min_error:
#             min_error = local_error
#             optimal_combination = np.array([])
#             optimal_coefficients = least_squares
#     else:
#         combinatorial_combinations = combinations(u_exact.support, n)
#         for combination in combinatorial_combinations:
#             combination = np.array(combination).flatten()
#             submatrix = np.vstack((features[combination], np.ones(features.shape[1]))).T
#             try:
#                 least_squares, res, rank, s = np.linalg.lstsq(submatrix, y, rcond=None)
#                 local_error = root_mean_squared_error(
#                     np.matmul(submatrix, least_squares), y
#                 )
#             except np.linalg.LinAlgError:
#                 local_error = min_error
#             if local_error < min_error:
#                 min_error = local_error
#                 optimal_combination = combination
#                 optimal_coefficients = least_squares
#     return optimal_combination, optimal_coefficients


# def process_cv_positions(positions: list, coefficients: list):
#     coef_dict = defaultdict(list)
#     for pos, coef in zip(positions, coefficients):
#         coef_dict[pos].append(coef)
#         # dict where each position has all coefficients listed
#     aggregated_dict = defaultdict(list)
#     for pos, coefs in coef_dict.items():
#         i = len(coefs)
#         aggregated_dict[i].append((pos, np.sum(coefs)))
#         # dict where positions are aggregated by the number of times they appear
#     for i in aggregated_dict.keys():
#         aggregated_dict[i] = sorted(
#             aggregated_dict[i], key=lambda x: x[1], reverse=True
#         )
#     final_order = []
#     for count in list(range(5))[::-1]:
#         final_order += [x[0] for x in aggregated_dict[count]]
#     return final_order


# def initialize():
#     df_features_target_units = pd.read_csv(initial_data_path, index_col=0)
#     df_features_target = strip_units(df_features_target_units)
#     df_features = df_features_target.copy().drop(columns=[property])
#     logging.info(f"Initial Features: {len(df_features.columns)}")

#     initial_expressions, initial_units, initial_features = generate_features(
#         initial_data_path
#     )
#     initial_df = pd.DataFrame(initial_features.T, columns=initial_expressions)
#     full_target = df_features_target[property].to_numpy()

#     kf_out = KFold(n_splits=5, random_state=10, shuffle=True)
#     indices_train_out = []
#     indices_test = []
#     for train_index, test_index in kf_out.split(df_features_target):
#         indices_train_out.append(train_index)
#         indices_test.append(test_index)

#     kf_in = KFold(n_splits=5, random_state=10, shuffle=True)
#     indices_train_in = []
#     indices_validation = []
#     for train_index, test_index in kf_in.split(
#         df_features_target.iloc[indices_train_out[0], :]
#     ):
#         indices_train_in.append(train_index)
#         indices_validation.append(test_index)
#     return (
#         indices_train_in,
#         indices_train_out,
#         indices_test,
#         indices_validation,
#         initial_features,
#         initial_expressions,
#         initial_units,
#         initial_df,
#         full_target,
#         df_features_target_units,
#         df_features,
#     )


# def cross_validation():
#     (
#         indices_train_in,
#         indices_train_out,
#         indices_test,
#         indices_validation,
#         initial_features,
#         initial_expressions,
#         initial_units,
#         initial_df,
#         full_target,
#         df_features_target_units,
#         df_features,
#     ) = initialize()

#     sisso_time = 31451.119705438614
#     pdap_time = 0
#     all_sisso_rmses = [
#         0.09225761920573938,
#         0.08594630227397222,
#         0.08553182054330546,
#         0.08129589979821701,
#         0.10362275448599934,
#     ]
#     all_pdap_rmses = []
#     no_shortcut = True
#     no_feature_shortcut = False
#     for fold in range(len(indices_train_out)):
#         train_indices = indices_train_out[fold]
#         test_indices = indices_test[fold]
#         train_features = initial_features[:, train_indices]
#         y = full_target[train_indices]
#         if no_shortcut:
#             # FEATURES GENERATION
#             logging.info(
#                 f"------------------- Computing new features outer loop {fold+1} ------------------"
#             )

#             # # SISSO
#             # t = time.time()
#             # sisso_report = {}
#             # sisso_df = df_features_target_units.copy()
#             # inputs, feature_space = get_sisso_inputs(
#             #     initial_data_path, dim=max_dim, leave_out_inds=test_indices
#             # )
#             # exp_sisso = SISSORegressor(inputs, feature_space)
#             # logging.getLogger().setLevel(logging.CRITICAL)  # Supress logging
#             # exp_sisso.fit()
#             # logging.getLogger().setLevel(logging.INFO)  # Return logging
#             # model = load_model(f"models/train_dim_{max_dim}_model_0.dat")
#             # model_test = load_model(
#             #     f"models/train_dim_{max_dim}_model_0.dat",
#             #     f"models/test_dim_{max_dim}_model_0.dat",
#             # )
#             # added_constant = model.coefs[0][-1]
#             # added_coefs = model.coefs[0][:-1]
#             # added_features = []
#             # for i, feat in enumerate(model_test.feats):
#             #     expression = feat.expr
#             #     added_features.append(expression)
#             #     try:
#             #         vals = initial_df[expression].values
#             #     except KeyError:
#             #         vals = np.zeros(len(initial_features[0]))
#             #         vals[train_indices] = feat.value
#             #         vals[test_indices] = feat.test_value
#             #     if str(feat.unit) == "Unitless":
#             #         sisso_df[f"feature_{i}"] = vals
#             #     else:
#             #         sisso_df[f"feature_{i} ({feat.unit})"] = vals
#             # model_feature = model.eval_many(df_features.values)
#             # if property_unit == "Unitless":
#             #     sisso_df[f"model"] = model_feature
#             # else:
#             #     sisso_df[f"model ({property_unit})"] = model_feature
#             # sisso_df_path = f"{path}/sisso_features_fold_{fold}.csv"
#             # sisso_df.to_csv(sisso_df_path)
#             # sisso_df_features = strip_units(sisso_df).copy().drop(columns=[property])
#             # sisso_report.update(
#             #     {
#             #         "model_features": added_features,
#             #         "model_coefs": added_coefs,
#             #         "model_constant": added_constant,
#             #     }
#             # )
#             # del exp_sisso, inputs, feature_space
#             # sisso_time += time.time() - t

#             # PDAP
#             t = time.time()
#             pdap_report = {}
#             pdap_df = df_features_target_units.copy()
#             all_best_positions = []
#             all_best_coefficients = []

#             # Find model from simple cv test
#             exp_name = path.split("/")[-1]
#             model_path = f"results_cv/{exp_name}/pdap_{fold}.json"
#             with open(model_path, "r") as json_file:
#                 json_data = json.load(json_file)
#                 model_expressions = json_data["expressions"]
#                 model_coefs = np.array(json_data["coefficients"])
#                 model_constant = json_data["constant"]
#             model_positions = []
#             for expression in model_expressions:
#                 position = np.argwhere(initial_expressions == expression).flatten()[0]
#                 model_positions.append(position)
#             if len(model_positions):
#                 model_feature = (
#                     np.dot(
#                         initial_features[np.array(model_positions), :].T, model_coefs
#                     )
#                     + model_constant
#                 )
#             else:
#                 model_feature = model_constant
#             logging.info(f"Retrieved model with {len(model_positions)} features")

#             if no_feature_shortcut:
#                 # Choose features based on performance in a CV
#                 for iteration in range(len(indices_train_in)):
#                     logging.info("-|" * 25)
#                     logging.info(f"PDAP pre-inner fold {iteration+1}")
#                     logging_path = f"results_cv/{exp_name}/pdap_{fold}_{iteration}.json"
#                     cv_indices = indices_train_in[iteration]
#                     val_indices = indices_validation[iteration]
#                     inner_y = y[cv_indices]
#                     validation_y = y[val_indices]

#                     pdap_inner_features = train_features[:, cv_indices]
#                     pdap_validation_features = train_features[:, val_indices]
#                     u = Measure()
#                     c = 0
#                     validation_error = np.inf
#                     best_positions = []
#                     best_coefficients = []
#                     for i, alpha in enumerate(alphas[::-1]):
#                         logging.info(f"alpha: {alpha}")

#                         # exp_pdap = PDAP(
#                         #     K_transpose=pdap_inner_features, target=inner_y, alpha=alpha
#                         # )
#                         # logging.info(len(u.coefficients))
#                         # u, c = exp_pdap.solve(tol=1e-10, u_0=u, c_0=c)
#                         # del exp_pdap

#                         with open(logging_path, "r") as json_file:
#                             json_data = json.load(json_file)[f"{i}"]
#                             logged_expressions = json_data["expressions"]
#                             logged_coefs = np.array(json_data["coefficients"])
#                             logged_constant = json_data["constant"]
#                         logged_positions = []
#                         for expression in logged_expressions:
#                             position = np.argwhere(
#                                 initial_expressions == expression
#                             ).flatten()[0]
#                             logged_positions.append([position])
#                         c = logged_constant
#                         u = Measure(support=logged_positions, coefficients=logged_coefs)
#                         logging.info(
#                             f"Retrieved saved solution of dimension {len(u.coefficients)}"
#                         )

#                         if len(u.coefficients):
#                             positions, solution = sparsify_pdap(
#                                 u, len(u.coefficients), pdap_inner_features, inner_y
#                             )
#                             constant = solution[-1]
#                             selected_coefficients = solution[:-1]
#                         else:
#                             constant = c
#                             positions = u.support.flatten()
#                             selected_coefficients = u.coefficients
#                         if len(positions):
#                             selected_expressions = initial_expressions[positions]
#                             preds_val = (
#                                 np.dot(
#                                     pdap_validation_features[positions, :].T,
#                                     selected_coefficients,
#                                 )
#                                 + constant
#                             )
#                             weighted_coefficients = [
#                                 coef * np.linalg.norm(pdap_inner_features[pos, :])
#                                 for coef, pos in zip(
#                                     np.abs(selected_coefficients), positions
#                                 )
#                             ]
#                         else:
#                             selected_expressions = np.array([])
#                             preds_val = constant * np.ones(len(validation_y))
#                             weighted_coefficients = np.abs(selected_coefficients)
#                         rmse_val = root_mean_squared_error(validation_y, preds_val)
#                         if rmse_val < validation_error:
#                             validation_error = rmse_val
#                             best_positions = list(positions)
#                             best_coefficients = list(weighted_coefficients)
#                     all_best_positions += best_positions
#                     all_best_coefficients += best_coefficients
#                     del (
#                         pdap_inner_features,
#                         inner_y,
#                         pdap_validation_features,
#                         validation_y,
#                     )
#                 ordered_positions = process_cv_positions(
#                     all_best_positions, all_best_coefficients
#                 )
#                 added_positions = []
#                 svd_features = []
#                 for pos in ordered_positions:
#                     if len(added_positions) < 10:
#                         local_svd_features = svd_features.copy()
#                         local_svd_features.append(train_features[pos])
#                         U, S, Vh = np.linalg.svd(np.array(local_svd_features))
#                         if np.min(S) > 1e-5:
#                             added_positions.append([pos])
#                             svd_features.append(train_features[pos])
#                 logging.info(
#                     f"Selected {len(added_positions)} features for feature space extension"
#                 )
#                 added_features = []
#                 for i, position in enumerate(np.array(added_positions).flatten()):
#                     expression = initial_expressions[position]
#                     unit = initial_units[position]
#                     added_features.append(expression)
#                     if str(unit) == "Unitless":
#                         pdap_df[f"feature_{i}"] = initial_features[position, :]
#                     else:
#                         pdap_df[f"feature_{i} ({unit})"] = initial_features[position, :]
#                 pdap_df_path = f"{path}/pdap_features_fold_{fold}.csv"
#                 pdap_df.to_csv(pdap_df_path)
#                 pdap_expressions, pdap_units, pdap_features = generate_features(
#                     pdap_df_path
#                 )
#                 pdap_train_features = pdap_features[:, train_indices]
#                 pdap_report.update(
#                     {
#                         "added_features": added_features,
#                     }
#                 )
#             else:
#                 pdap_df_path = f"results_ext/{exp_name}/sisso_features_fold_{fold}.csv"
#                 pdap_expressions, pdap_units, pdap_features = generate_features(
#                     pdap_df_path
#                 )
#                 pdap_train_features = pdap_features[:, train_indices]
#                 pdap_report.update(
#                     {
#                         "added_features": "sisso ext experiment",
#                     }
#                 )
#             pdap_time += time.time() - t

#             # INNER LOOP
#             sisso_rmses = []
#             pdap_rmses = []
#             for iteration in range(len(indices_train_in)):
#                 logging.info(
#                     "&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&"
#                 )
#                 logging.info(f"Fold {fold+1}, iteration {iteration+1}")
#                 cv_indices = indices_train_in[iteration]
#                 val_indices = indices_validation[iteration]
#                 inner_y = y[cv_indices]
#                 validation_y = y[val_indices]

#                 # # SISSO
#                 # t = time.time()
#                 # leave_out_indices = np.hstack((test_indices, train_indices[val_indices]))
#                 # sisso_validation_df = sisso_df_features.iloc[train_indices].iloc[
#                 #     val_indices
#                 # ]
#                 # report = {}
#                 # inputs, feature_space = get_sisso_inputs(
#                 #     sisso_df_path, dim=max_dim, leave_out_inds=leave_out_indices
#                 # )
#                 # exp_sisso = SISSORegressor(inputs, feature_space)
#                 # logging.getLogger().setLevel(logging.CRITICAL)  # Supress logging
#                 # exp_sisso.fit()
#                 # logging.getLogger().setLevel(logging.INFO)  # Reactivate logging
#                 # local_sisso_rmse = []
#                 # for i in range(max_dim):
#                 #     model = load_model(f"models/train_dim_{i+1}_model_0.dat")
#                 #     coefs = model.coefs[0]
#                 #     constant = coefs[-1]
#                 #     selected_coefficients = coefs[:-1]
#                 #     selected_expressions = np.array([feat.expr for feat in model.feats])
#                 #     preds_val = model.eval_many(sisso_validation_df.values)
#                 #     valid_indices = (~np.isinf(preds_val)) & (~np.isnan(preds_val))
#                 #     rmse_val = root_mean_squared_error(
#                 #         validation_y[valid_indices], preds_val[valid_indices]
#                 #     )
#                 #     local_sisso_rmse.append(rmse_val)
#                 #     report[f"dim_{i+1}"] = {
#                 #         "expressions": selected_expressions.tolist(),
#                 #         "coefficients": selected_coefficients,
#                 #         "constant": constant,
#                 #         "rmse_val": rmse_val,
#                 #     }
#                 # sisso_rmses.append(local_sisso_rmse)
#                 # logging.info(f"SISSO: {local_sisso_rmse}")
#                 # with open(f"{path}/sisso_{fold}_{iteration}.json", "w") as outfile:
#                 #     json.dump(report, outfile, indent=4)
#                 # del exp_sisso, inputs, feature_space
#                 # sisso_time += time.time() - t

#                 # PDAP
#                 t = time.time()
#                 pdap_inner_features = pdap_train_features[:, cv_indices]
#                 pdap_validation_features = pdap_train_features[:, val_indices]
#                 report = {}
#                 local_pdap_rmse = []
#                 validation_error = np.inf
#                 u = Measure()
#                 c = 0
#                 for i, alpha in enumerate(alphas[::-1]):
#                     logging.info(f"alpha: {alpha}")
#                     exp_pdap = PDAP(
#                         K_transpose=pdap_inner_features, target=inner_y, alpha=alpha
#                     )
#                     logging.info(len(u.coefficients))
#                     u, c = exp_pdap.solve(tol=1e-10, u_0=u, c_0=c)
#                     del exp_pdap
#                     if len(u.coefficients) >= 19:
#                         break
#                 u = u + Measure(support=[[len(pdap_features)]], coefficients=np.ones(1))
#                 local_pdap_features = np.vstack((pdap_features, model_feature))[
#                     :, train_indices
#                 ]
#                 local_pdap_expressions = np.hstack(
#                     (pdap_expressions, np.array(["model"]))
#                 )
#                 local_inner_features = local_pdap_features[:, cv_indices]
#                 local_validation_features = local_pdap_features[:, val_indices]
#                 for dim in range(11):  # Up to 10 dimensions
#                     if dim < len(u.coefficients):
#                         positions, solution = sparsify_pdap(
#                             u, dim, local_inner_features, inner_y
#                         )
#                         constant = solution[-1]
#                         selected_coefficients = solution[:-1]
#                     if len(positions):
#                         selected_expressions = local_pdap_expressions[positions]
#                         preds_val = (
#                             np.dot(
#                                 local_validation_features[positions, :].T,
#                                 selected_coefficients,
#                             )
#                             + constant
#                         )
#                     else:
#                         selected_expressions = np.array([])
#                         preds_val = constant * np.ones(len(validation_y))
#                     rmse_val = root_mean_squared_error(validation_y, preds_val)
#                     logging.info(f"{dim}: {rmse_val}")
#                     local_pdap_rmse.append(rmse_val)
#                     report[dim] = {
#                         "alpha": alpha,
#                         "expressions": selected_expressions.tolist(),
#                         "coefficients": selected_coefficients.tolist(),
#                         "constant": constant,
#                         "rmse_val": rmse_val,
#                     }
#                 pdap_rmses.append(local_pdap_rmse)
#                 logging.info(f"PDAP: {local_pdap_rmse}")
#                 with open(f"{path}/pdap_{fold}_{iteration}.json", "w") as outfile:
#                     json.dump(report, outfile, indent=4)
#                 pdap_time += time.time() - t

#                 del (
#                     pdap_inner_features,
#                     inner_y,
#                     pdap_validation_features,
#                     validation_y,
#                     local_pdap_features,
#                     local_inner_features,
#                     local_validation_features,
#                     local_pdap_expressions,
#                 )
#         else:
#             # Find model from simple cv test
#             exp_name = path.split("/")[-1]
#             model_path = f"results_cv/{exp_name}/pdap_{fold}.json"
#             with open(model_path, "r") as json_file:
#                 json_data = json.load(json_file)
#                 model_expressions = json_data["expressions"]
#                 model_coefs = np.array(json_data["coefficients"])
#                 model_constant = json_data["constant"]
#             model_positions = []
#             for expression in model_expressions:
#                 position = np.argwhere(initial_expressions == expression).flatten()[0]
#                 model_positions.append(position)
#             if len(model_positions):
#                 model_feature = (
#                     np.dot(
#                         initial_features[np.array(model_positions), :].T, model_coefs
#                     )
#                     + model_constant
#                 )
#             else:
#                 model_feature = model_constant
#             logging.info(f"Retrieved model with {len(model_positions)} features")
#             pdap_df_path = f"{path}/pdap_features_fold_{fold}.csv"
#             pdap_expressions, pdap_units, pdap_features = generate_features(
#                 pdap_df_path
#             )
#             pdap_train_features = pdap_features[:, train_indices]
#             pdap_report_path = f"{path}/pdap_{fold}.json"
#             with open(pdap_report_path, "r") as json_file:
#                 pdap_report = json.load(json_file)

#         # Outer loop: selecting parameter based on inner loop and evaluating model
#         logging.info(f"------------------- Outer loop {fold+1} ------------------")
#         test_y = full_target[test_indices]

#         # # SISSO
#         # t = time.time()
#         # sisso_test_df = sisso_df_features.iloc[test_indices]
#         # sisso_rmses = np.array(sisso_rmses)
#         # sisso_mean_rmses = sisso_rmses.mean(axis=0)
#         # logging.info(f"SISSO mean RMSEs: {sisso_mean_rmses}")
#         # sisso_std_rmses = sisso_rmses.std(axis=0)
#         # logging.info(f"SISSO std RMSEs: {sisso_std_rmses}")
#         # best_dim_sisso = np.argmin(sisso_mean_rmses) + 1
#         # logging.info(
#         #     f"Best SISSO dimension: {best_dim_sisso} with RMSE {sisso_mean_rmses[best_dim_sisso-1]:.4f}"
#         # )

#         # inputs, feature_space = get_sisso_inputs(
#         #     sisso_df_path, dim=best_dim_sisso, leave_out_inds=test_indices
#         # )
#         # exp_sisso = SISSORegressor(inputs, feature_space)
#         # logging.getLogger().setLevel(logging.CRITICAL)  # Supress logging
#         # exp_sisso.fit()
#         # logging.getLogger().setLevel(logging.INFO)  # Return logging
#         # model = load_model(f"models/train_dim_{best_dim_sisso}_model_0.dat")
#         # coefs = model.coefs[0]
#         # constant = coefs[-1]
#         # selected_coefficients = coefs[:-1]
#         # selected_expressions = np.array([feat.expr for feat in model.feats])
#         # preds_test = model.eval_many(sisso_test_df.values)
#         # valid_indices = (~np.isinf(preds_test)) & (~np.isnan(preds_test))
#         # rmse_test = root_mean_squared_error(
#         #     test_y[valid_indices], preds_test[valid_indices]
#         # )
#         # logging.info(f"SISSO test RMSE: {rmse_test}")
#         # all_sisso_rmses.append(rmse_test)
#         # sisso_report.update(
#         #     {
#         #         "cv_means": sisso_mean_rmses.tolist(),
#         #         "cv_stds": sisso_std_rmses.tolist(),
#         #         "expressions": selected_expressions.tolist(),
#         #         "coefficients": selected_coefficients,
#         #         "constant": constant,
#         #         "rmse_test": rmse_test,
#         #     }
#         # )
#         # with open(f"{path}/sisso_{fold}.json", "w") as outfile:
#         #     json.dump(sisso_report, outfile, indent=4)
#         # del exp_sisso, inputs, feature_space
#         # sisso_time += time.time() - t

#         # PDAP
#         t = time.time()
#         if no_shortcut:
#             pdap_rmses = np.array(pdap_rmses)
#             pdap_mean_rmses = pdap_rmses.mean(axis=0)
#             pdap_std_rmses = pdap_rmses.std(axis=0)
#         else:
#             pdap_mean_rmses = np.array(pdap_report["cv_means"])
#             pdap_std_rmses = np.array(pdap_report["cv_stds"])
#         logging.info(f"PDAP mean RMSEs: {pdap_mean_rmses}")
#         logging.info(f"PDAP std RMSEs: {pdap_std_rmses}")
#         best_dim = np.argmin(pdap_mean_rmses + pdap_std_rmses)
#         u = Measure()
#         c = 0
#         for i, alpha in enumerate(alphas[::-1]):
#             logging.info(f"alpha: {alpha}")
#             exp_pdap = PDAP(K_transpose=pdap_train_features, target=y, alpha=alpha)
#             logging.info(len(u.coefficients))
#             u, c = exp_pdap.solve(tol=1e-10, u_0=u, c_0=c)
#             del exp_pdap
#             if len(u.coefficients) >= 19:
#                 break
#         u = u + Measure(support=[[len(pdap_train_features)]], coefficients=np.ones(1))
#         pdap_features = np.vstack((pdap_features, model_feature))
#         pdap_expressions = np.hstack((pdap_expressions, np.array(["model"])))
#         pdap_train_features = pdap_features[:, train_indices]
#         pdap_test_features = pdap_features[:, test_indices]
#         positions, solution = sparsify_pdap(
#             u, min(best_dim, len(u.coefficients)), pdap_train_features, y
#         )
#         constant = solution[-1]
#         selected_coefficients = solution[:-1]
#         selected_expressions = pdap_expressions[positions]
#         if len(selected_coefficients):
#             preds_test = (
#                 np.dot(pdap_test_features[positions, :].T, selected_coefficients)
#                 + constant
#             )
#         else:
#             preds_test = constant * np.ones(len(test_y))
#         rmse_test = root_mean_squared_error(test_y, preds_test)
#         all_pdap_rmses.append(rmse_test)
#         logging.info(f"PDAP test RMSE: {rmse_test}")
#         pdap_report.update(
#             {
#                 "cv_means": pdap_mean_rmses.tolist(),
#                 "cv_stds": pdap_std_rmses.tolist(),
#                 "expressions": selected_expressions.tolist(),
#                 "coefficients": selected_coefficients.tolist(),
#                 "constant": constant,
#                 "rmse_test": rmse_test,
#             }
#         )
#         with open(f"{path}/pdap_{fold}.json", "w") as outfile:
#             json.dump(pdap_report, outfile, indent=4)
#         del pdap_features, pdap_train_features, pdap_test_features
#         if no_shortcut:
#             pdap_time += time.time() - t

#     logging.info(
#         "==============================================================================="
#     )
#     logging.info(f"Total SISSO time: {sisso_time:.2f} seconds")
#     logging.info(f"SISSO test RMSEs over folds: {all_sisso_rmses}")
#     logging.info(
#         f"SISSO average test RMSE: {np.mean(all_sisso_rmses):.4f} +/- {np.std(all_sisso_rmses):.4f}"
#     )
#     logging.info(f"Total PDAP time: {pdap_time:.2f} seconds")
#     logging.info(f"PDAP test RMSEs over folds: {all_pdap_rmses}")
#     logging.info(
#         f"PDAP average test RMSE: {np.mean(all_pdap_rmses):.4f} +/- {np.std(all_pdap_rmses):.4f}"
#     )
#     report = {
#         "sisso_all": all_sisso_rmses,
#         "sisso_mean": np.mean(all_sisso_rmses),
#         "sisso_std": np.std(all_sisso_rmses),
#         "sisso_time": sisso_time,
#         "max_sisso_dim": max_dim,
#         "alphas": alphas,
#         "pdap_all": all_pdap_rmses,
#         "pdap_mean": np.mean(all_pdap_rmses),
#         "pdap_std": np.std(all_pdap_rmses),
#         "pdap_time": pdap_time,
#     }
#     with open(f"{path}/final_report.json", "w") as outfile:
#         json.dump(report, outfile, indent=4)


# if __name__ == "__main__":
#     parser = argparse.ArgumentParser()
#     parser.add_argument(
#         "--experiment",
#         type=str,
#         help='["bulk_modulus", "cohesive_energy", "lattice_constant", "band_gap", "singlet_fission", "thermal_conductivity"]',
#     )
#     args = parser.parse_args()

#     rung = 2
#     max_dim = 5
#     if args.experiment == "band_gap":
#         alphas = np.logspace(-1.5, -0.5, 50).tolist()
#         extension_alphas = alphas
#         path = f"results_dim/band_gap_rung_{rung}"
#         Path(path).mkdir(parents=True, exist_ok=True)
#         property = "band_gap"
#         property_unit = "eV"
#         initial_data_path = "raw_data/band_gap/clean_band_gap.csv"
#     elif args.experiment == "bulk_modulus":
#         alphas = np.logspace(-1.75, -0.75, 50).tolist()
#         extension_alphas = alphas
#         path = f"results_dim/bulk_modulus_rung_{rung}"
#         Path(path).mkdir(parents=True, exist_ok=True)
#         property = "bulk_modulus"
#         property_unit = "eV/AA^3"
#         initial_data_path = "raw_data/hi_sisso/clean_bulk_modulus.csv"
#     elif args.experiment == "cohesive_energy":
#         alphas = np.logspace(-2.5, -1.5, 50).tolist()
#         extension_alphas = np.logspace(-1.5, -0.75, 25).tolist()
#         path = f"results_dim/cohesive_energy_rung_{rung}"
#         Path(path).mkdir(parents=True, exist_ok=True)
#         property = "cohesive_energy"
#         property_unit = "eV/atom"
#         initial_data_path = "raw_data/hi_sisso/clean_cohesive_energy.csv"
#     elif args.experiment == "lattice_constant":
#         alphas = np.logspace(-3, -2, 50).tolist()
#         extension_alphas = np.logspace(-2, -1.5, 25).tolist()
#         path = f"results_dim/lattice_constant_rung_{rung}"
#         Path(path).mkdir(parents=True, exist_ok=True)
#         property = "lattice_constant"
#         property_unit = "AA"
#         initial_data_path = "raw_data/hi_sisso/clean_lattice_constant.csv"
#     elif args.experiment == "singlet_fission":
#         alphas = np.logspace(-1.5, -0.5, 50).tolist()
#         extension_alphas = alphas
#         path = f"results_dim/singlet_fission_rung_{rung}"
#         Path(path).mkdir(parents=True, exist_ok=True)
#         property = "SF Driving Force"
#         property_unit = "eV"
#         initial_data_path = "raw_data/singlet_fission/clean_singlet_fission.csv"
#     elif args.experiment == "thermal_conductivity":
#         alphas = np.logspace(-2, -1, 50).tolist()
#         extension_alphas = np.logspace(-1, -0.5, 25).tolist()
#         path = f"results_dim/thermal_conductivity_rung_{rung}"
#         Path(path).mkdir(parents=True, exist_ok=True)
#         property = "log kappa_L"
#         property_unit = "Unitless"
#         initial_data_path = (
#             "raw_data/thermal_conductivity/clean_thermal_conductivity.csv"
#         )
#     else:
#         raise ValueError(
#             "Experiment must be one of ['bulk_modulus', 'cohesive_energy', 'lattice_constant', 'band_gap', 'singlet_fission', 'thermal_conductivity']"
#         )

#     cross_validation()
