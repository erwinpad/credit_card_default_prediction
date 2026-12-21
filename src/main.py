# %%
import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold, RandomizedSearchCV, train_test_split, TunedThresholdClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from PreProcessing import (
summary,x_distributions,null_invalid_duplicates,outliers,
correlations,clean_categories)
from metrics_functions import (plot_roc_curve,metrics_on_training,metrics_on_testing,confusio_matrix,stratified_k_fold)

# %%

if __name__ == "__main__":
    BASE_DIR = Path(__file__).resolve().parent.parent
    df = pd.read_excel(BASE_DIR / "data" / "default of credit card clients.xlsx", header=1)
    summary(df)
    x_distributions(df)
    null_invalid_duplicates(df)
    
    continuous_col = (
     ["LIMIT_BAL","AGE"] + [f"BILL_AMT{i}" for i in range(1,7)]
    + [f"PAY_AMT{i}" for i in range(1,7)]
)
    outliers(df,continuous_col)
    correlations(df)
    
    # %%
    X=df.drop(columns=["ID","default payment next month"])
    y=df["default payment next month"]
    
   ## SPLITTING
    X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)
    X_train = clean_categories(X_train)
    X_test = clean_categories(X_test)

    ##COLUMN TRANSFORMER
    categorical_cols = ["SEX","EDUCATION","MARRIAGE"]
    numeric_cols = [col for col in X_train.columns if col not in categorical_cols]

    col_transformer = ColumnTransformer(transformers=[
        ("categorical", OneHotEncoder(handle_unknown="ignore"),categorical_cols),
        ("numeric",StandardScaler(),numeric_cols),
    ])  

    #%% LOGISTIC REGRESSION
    lg_model = Pipeline(steps=[
        ("ColTransformer",col_transformer),
        ("LogisticRegression",LogisticRegression(max_iter=1000)),
    ]
    )
    ## CV
    stratified_k_fold(lg_model,X_train,y_train,"LogisticRegression",5,42)

    lg_model.fit(X_train,y_train)
    
    # %% PREDICTIONS AND PROBABILITIES
    y_pred = lg_model.predict(X_test)
    y_train_pred = lg_model.predict(X_train)
    probabilities = lg_model.predict_proba(X_test)

    results = pd.DataFrame(
    probabilities,
    columns=[f"probability_class_{cls}" for cls in lg_model.classes_],
    index=X_test.index,
    )
    results["predicted_class"] = y_pred

    results["actual_class"] = y_test

    print(results.head(30))

# %% COEFFICIENTS
    variables_names = lg_model.named_steps["ColTransformer"].get_feature_names_out()
    coefficients = pd.Series(lg_model.named_steps["LogisticRegression"].coef_[0], index=variables_names)

    print(coefficients.sort_values(ascending=False))

# %% METRICS
    metrics_on_testing(y_test,y_pred)
    metrics_on_training(y_train,y_train_pred)
    confusio_matrix(y_test,y_pred)
    plot_roc_curve(y_test,probabilities[:,1],model_name="Logistic Regression")
    
                        

 # %% FINDIND AND USING A BETTER THRESHOLD

    model_pro = TunedThresholdClassifierCV(
        estimator=lg_model, scoring="f1",cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
    )

    model_pro.fit(X_train,y_train)
    #CV
    stratified_k_fold(model_pro, X_train, y_train, "LogisticRegression Tuned", 5, 42)

    y_pro_pred = model_pro.predict(X_test)
    y_train_pro_pred = model_pro.predict(X_train)
    print(model_pro.best_threshold_)
    print(model_pro.best_score_)

    # %% LOGISTIC REGRRESION WITH TRESHHOLD 0.29
    print(f"Logistic Regression with {model_pro.best_threshold_:.2f} cutoff threshold")
    metrics_on_testing(y_test,y_pro_pred)
    metrics_on_training(y_train,y_train_pro_pred)
    confusio_matrix(y_test,y_pro_pred)

    # %% RANDOM FOREST

    rf_model = Pipeline(steps=[
        ("ColTransformer", col_transformer),
        ("RandomForest", RandomForestClassifier(oob_score=True,random_state=42,n_jobs=1))
    ])

    stratified_k_fold(rf_model,X_train,y_train,"RandomForets",5,42)
    param_distributions = {
        "RandomForest__n_estimators": [100,200,300,500],
        "RandomForest__max_depth":[6,10,15,20,None],
        "RandomForest__min_samples_split":[2,5,10,20],
        "RandomForest__min_samples_leaf":[1,2,5,10],
        "RandomForest__max_features": ["sqrt", "log2", 0.5],
        "RandomForest__class_weight": [None, "balanced", "balanced_subsample"],
    }
    #%% TUNNING
    rf_param_search = RandomizedSearchCV(
        estimator=rf_model,
        param_distributions=param_distributions,
        n_iter=10,
        scoring=["f1", "precision", "recall", "roc_auc"],
        refit="f1",
        cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42),
        random_state=42,
        n_jobs=-1,
        verbose=1,
    )
    rf_param_search.fit(X_train,y_train)
    
    best_rf = rf_param_search.best_estimator_
    rf_step = best_rf.named_steps["RandomForest"]
    print(f"OOB Accuracy: {rf_step.oob_score_:.4f}")

    print("Best RF Hyperparameters:",rf_param_search.best_params_)
    print(f"Best RF CV F1-Score:{rf_param_search.best_score_:.4f}")
   
    result_rf=pd.DataFrame(rf_param_search.cv_results_)
    print(
            result_rf.sort_values("rank_test_f1")[
            ["params", "mean_test_f1", "std_test_f1", "mean_test_precision", "mean_test_recall", "mean_test_roc_auc"]
            ].head()
         )

    # %% COEFFICIENTS
   
    feature_names = best_rf.named_steps["ColTransformer"].get_feature_names_out()

    importances = pd.Series(
    best_rf.named_steps["RandomForest"].feature_importances_,
    index=feature_names,
    ).sort_values(ascending=False)

    print("\nFeature importances:\n",importances)

    # %% PREDICTING AND VALIDATION
    y_rf_pred = best_rf.predict(X_test)
    y_rf_train_pred = best_rf.predict(X_train)
    rf_probabilites = best_rf.predict_proba(X_test)
    

    metrics_on_testing(y_test, y_rf_pred)
    metrics_on_training(y_train, y_rf_train_pred)
    confusio_matrix(y_test, y_rf_pred)
    plot_roc_curve(y_test, rf_probabilites[:, 1], model_name="Random Forest (Tuned)")
 
    # %% HISTOGRAM GRADIENTT BOOSTING
    hgb_model = Pipeline(steps=[
        ("ColTransformer", col_transformer),
        ("HistGB", HistGradientBoostingClassifier(random_state=42))
    ])

    ## cross validation
    stratified_k_fold(hgb_model, X_train, y_train, "HistGradientBoosting", 5, 42)
    
    hgb_param_distributions = {
        "HistGB__learning_rate":[0.01,0.03,0.05,0.1],
        "HistGB__max_iter":[100,200,300,500],
        "HistGB__max_leaf_nodes":[15,31,63],
        "HistGB__max_depth":[3,5,8,None],
        "HistGB__min_samples_leaf":[20,50,100],
        "HistGB__l2_regularization":[0.0,0.1,1.0,5.0],
        "HistGB__class_weight":[None,"balanced"],
    }

    hgb_param_search = RandomizedSearchCV(
        estimator = hgb_model,
        param_distributions= hgb_param_distributions,
        n_iter=15,
        scoring=["f1", "precision", "recall", "roc_auc"],
        refit="f1",
        cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42),
        random_state=42,
        n_jobs=-1,
        verbose=1,
    )
    hgb_param_search.fit(X_train, y_train)
    ## TUNNING
    best_hgb = hgb_param_search.best_estimator_
    print("Best HGB Hyperparameters:",hgb_param_search.best_params_)
    print(f"Best CV f1 score:{hgb_param_search.best_score_:.4f}")

    result_hgb = pd.DataFrame(hgb_param_search.cv_results_)
    print(
            result_hgb.sort_values("rank_test_f1")[
            ["params", "mean_test_f1", "std_test_f1", "mean_test_precision", "mean_test_recall", "mean_test_roc_auc"]
            ].head()
         )
    y_pred_hgb = best_hgb.predict(X_test)
    y_train_pred_hgb = best_hgb.predict(X_train)
    probabilities_hgb = best_hgb.predict_proba(X_test)

    metrics_on_testing(y_test,y_pred_hgb)
    metrics_on_training(y_train,y_train_pred_hgb)
    confusio_matrix(y_test,y_pred_hgb)
    plot_roc_curve(y_test, probabilities_hgb[:, 1], model_name="HistGradientBoosting")

    # %% SUPPORT VECTOR MACHINE
    svm_model = Pipeline(steps=[
    ("ColTransformer", col_transformer),
    ("SVM", SVC(kernel="rbf", cache_size=200, tol=1e-2, random_state=42)),
    ])

# 1. Stratified subsample JUST for hyperparameter search
    X_sub, _, y_sub, _ = train_test_split(
    X_train, y_train,
    train_size=8000,
    stratify=y_train,
    random_state=42,
    )

# 2. Drop slow linear kernel from SVC (test LinearSVC separately if desired)
    svm_param_grid = {
    "SVM__kernel": ["rbf"],
    "SVM__C": [0.1, 1, 10],
    "SVM__gamma": ["scale", 0.01, 0.1],
    "SVM__class_weight": [None, "balanced"],
    }

    svm_param_search = GridSearchCV(
    estimator=svm_model,
    param_grid=svm_param_grid,
    scoring=["f1", "precision", "recall", "roc_auc"],
    refit="f1",
    cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
    n_jobs=-1,
    verbose=2,
    )

    svm_param_search.fit(X_sub, y_sub)

    print("Best SVM Hyperparameters:", svm_param_search.best_params_)
    print(f"Best SVM Subsample CV F1-Score: {svm_param_search.best_score_:.4f}")
    result_svm = pd.DataFrame(svm_param_search.cv_results_)
    print(
    result_svm.sort_values("rank_test_f1")[
        ["params", "mean_test_f1", "std_test_f1", "mean_test_precision", "mean_test_recall", "mean_test_roc_auc"]
    ].head()
    )

    # 3. Refit the winning hyperparameters on the FULL X_train (same 5-fold CV for fair comparison)
    best_svm = svm_param_search.best_estimator_
    stratified_k_fold(best_svm, X_train, y_train, "SVM (tuned)", 5, 42)
    best_svm.fit(X_train, y_train)

    y_pred_svm = best_svm.predict(X_test)
    y_train_pred_svm = best_svm.predict(X_train)

    metrics_on_testing(y_test, y_pred_svm)
    metrics_on_training(y_train, y_train_pred_svm)
    confusio_matrix(y_test, y_pred_svm)

    # 4. Fast ROC curve without Platt-scaling 5-fold CV
    scores_svm = best_svm.decision_function(X_test)
    plot_roc_curve(y_test, scores_svm, model_name="SVM")

    # %% NAIVE BAYES
    nb_model = Pipeline(steps=[
    ("ColTransformer", col_transformer),
    ("NB", GaussianNB()),
    ])

    stratified_k_fold(nb_model, X_train, y_train, "GaussianNB", 5, 42)

    # %% NAIVE BAYES - GRID SEARCH TUNING

    nb_param_grid = {
    "NB__var_smoothing": np.logspace(-9, 0, 10),
    "NB__priors": [None, [0.5, 0.5]],
    }

    nb_param_search = GridSearchCV(
    estimator=nb_model,
    param_grid=nb_param_grid,
    scoring=["f1", "precision", "recall", "roc_auc"],
    refit="f1",
    cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
    n_jobs=-1,
    verbose=1,
    )

    nb_param_search.fit(X_train, y_train)

    
    best_nb = nb_param_search.best_estimator_
    print("Best NB Hyperparameters:", nb_param_search.best_params_)
    print(f"Best NB CV F1-Score: {nb_param_search.best_score_:.4f}")

    result_nb = pd.DataFrame(nb_param_search.cv_results_)
    print(
            result_nb.sort_values("rank_test_f1")[
            ["params", "mean_test_f1", "std_test_f1", "mean_test_precision", "mean_test_recall", "mean_test_roc_auc"]
            ].head()
         )
    # %% NAIVE BAYES - RESULTS & FINAL EVALUATION
    y_pred_nb = best_nb.predict(X_test)
    y_train_pred_nb = best_nb.predict(X_train)
    probabilities_nb = best_nb.predict_proba(X_test)

    metrics_on_testing(y_test, y_pred_nb)
    metrics_on_training(y_train, y_train_pred_nb)
    confusio_matrix(y_test, y_pred_nb)
    plot_roc_curve(y_test, probabilities_nb[:, 1], model_name="GaussianNB")


    # %% KNN
    knn_model = Pipeline(steps=[
    ("ColTransformer", col_transformer),
    ("KNN", KNeighborsClassifier()),
    ])

    stratified_k_fold(knn_model, X_train, y_train, "KNN", 5, 42)

    # %% TUNNING
    knn_param_grid = {
    "KNN__n_neighbors": [5, 11, 15, 25, 35, 51],
    "KNN__weights": ["uniform", "distance"],
    "KNN__p": [1, 2],  # 1 = Manhattan, 2 = Euclidean
    }

    knn_param_search = GridSearchCV(
    estimator=knn_model,
    param_grid=knn_param_grid,
    scoring=["f1", "precision", "recall", "roc_auc"],
    refit="f1",
    cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
    n_jobs=-1,
    verbose=1,
    )

    knn_param_search.fit(X_train, y_train)

    # %% KNN EVALUATION
    best_knn = knn_param_search.best_estimator_
    print("Best KNN Hyperparameters:", knn_param_search.best_params_)
    print(f"Best KNN CV F1-Score: {knn_param_search.best_score_:.4f}")

    result_knn = pd.DataFrame(knn_param_search.cv_results_)
    print(
            result_knn.sort_values("rank_test_f1")[
            ["params", "mean_test_f1", "std_test_f1", "mean_test_precision", "mean_test_recall", "mean_test_roc_auc"]
            ].head()
         )

    y_pred_knn = best_knn.predict(X_test)
    y_train_pred_knn = best_knn.predict(X_train)
    probabilities_knn = best_knn.predict_proba(X_test)

    metrics_on_testing(y_test, y_pred_knn)
    metrics_on_training(y_train, y_train_pred_knn)
    confusio_matrix(y_test, y_pred_knn)
    plot_roc_curve(y_test, probabilities_knn[:, 1], model_name="KNN")
# %%
