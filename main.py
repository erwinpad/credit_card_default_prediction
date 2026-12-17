# %%
import pandas as pd


from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold,RandomizedSearchCV, train_test_split, TunedThresholdClassifierCV, FixedThresholdClassifier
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
    df = pd.read_excel("D:/Visual Codes/Credit_Fraud/data/default of credit card clients.xlsx",header=1)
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


    lg_model = Pipeline(steps=[
        ("ColTransformer",col_transformer),
        ("LogisticRegression",LogisticRegression(max_iter=1000)),
    ]
    )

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
        estimator=lg_model, scoring="f1",cv=5,
    )

    model_pro.fit(X_train,y_train)
    y_pro_pred = model_pro.predict(X_test)
    y_train_pro_pred = model_pro.predict(X_train)
    print(model_pro.best_threshold_)
    print(model_pro.best_score_)
    # %% LOGISTIC REGRRESION WITH TRESHHOLD 0.29


    print("Logistics regression with 0.29 cutoff threshold")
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
    
    rf_param_search = RandomizedSearchCV(
        estimator=rf_model,
        param_distributions=param_distributions,
        n_iter=10,
        scoring= "f1",
        cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42),
        random_state=42,
        n_jobs=-1,
        verbose=1,
    )
    rf_param_search.fit(X_train,y_train)
    # %%
    best_rf = rf_param_search.best_estimator_
    rf_step = best_rf.named_steps["RandomForest"]
    print(f"OOB Accuracy: {rf_step.oob_score_:.4f}")

    print("Best RF Hyperparameters:",rf_param_search.best_params_)
    print(f"Best RF CV F1-Score:{rf_param_search.best_score_:.4f}")
   
    result_rf=pd.DataFrame(rf_param_search.cv_results_)
    result_rf.sort_values("rank_test_score").head()

    # %% Validating
   
    stratified_k_fold(best_rf,X_train,y_train, "Random Forest Tunned",5,42)


    feature_names = rf_model.named_steps["ColTransformer"].get_feature_names_out()

    importances = pd.Series(
    best_rf.named_steps["RandomForest"].feature_importances_,
    index=feature_names,
    ).sort_values(ascending=False)

    print("\nFeature importances:\n",importances)

    # %%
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
        scoring="f1",
        cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42),
        random_state=42,
        n_jobs=-1,
        verbose=1,
    )
    hgb_param_search.fit(X_train, y_train)

    best_hgb = hgb_param_search.best_estimator_
    print("Best HGB Hyperparameters:",hgb_param_search.best_params_)
    print(f"Best CV f1 score:{hgb_param_search.best_score_:.4f}")

    result_hgb = pd.DataFrame(hgb_param_search.cv_results_)
    print(result_hgb.sort_values("rank_test_score")[["params", "mean_test_score", "std_test_score"]].head())

    y_pred_hgb = best_hgb.predict(X_test)
    y_train_pred_hgb = best_hgb.predict(X_train)
    probabilities_hgb = best_hgb.predict_proba(X_test)

    metrics_on_testing(y_test,y_pred_hgb)
    metrics_on_training(y_train,y_train_pred_hgb)
    confusio_matrix(y_test,y_pred_hgb)
    plot_roc_curve(y_test, probabilities_hgb[:, 1], model_name="HistGradientBoosting")

# %%
