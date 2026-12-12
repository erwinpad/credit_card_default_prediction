# %%
import pandas as pd

from sklearn.base import clone
from sklearn.model_selection import train_test_split, TunedThresholdClassifierCV, FixedThresholdClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from PreProcessing import (
summary,x_distributions,null_invalid_duplicates,outliers,
correlations,clean_categories)
from metrics_functions import (plot_roc_curve,metrics_on_training,metrics_on_testing,confusio_matrix)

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


    model = Pipeline(steps=[
        ("ColTransformer",col_transformer),
        ("LogisticRegression",LogisticRegression(max_iter=1000)),
    ]
    )
    model.fit(X_train,y_train)
    
# %% PREDICTIONS AND PROBABILITIES
    y_pred = model.predict(X_test)
    y_train_pred = model.predict(X_train)
    probabilities = model.predict_proba(X_test)

    results = pd.DataFrame(
    probabilities,
    columns=[f"probability_class_{cls}" for cls in model.classes_],
    index=X_test.index,
    )
    results["predicted_class"] = y_pred

    results["actual_class"] = y_test

    print(results.head(30))

# %% COEFFICIENTS
    variables_names = model.named_steps["ColTransformer"].get_feature_names_out()
    coefficients = pd.Series(model.named_steps["LogisticRegression"].coef_[0], index=variables_names)

    print(coefficients.sort_values(ascending=False))

# %% METRICS
    metrics_on_testing(y_test,y_pred)
    metrics_on_training(y_train,y_train_pred)
    confusio_matrix(y_test,y_pred)
    plot_roc_curve(y_test,probabilities[:,1],model_name="Logistic Regression")
    
                        

 # %% FINDIND AND USING A BETTER THRESHOLD

    model_pro = TunedThresholdClassifierCV(
    estimator=model, scoring="f1",cv=5,
    )

    model_pro.fit(X_train,y_train)
    y_pro_pred = model_pro.predict(X_test)

    print(model_pro.best_threshold_)
    print(model_pro.best_score_)
# %% LOGISTIC REGRRESION WITH TRESHHOLD 0.29

    model_029 = FixedThresholdClassifier(estimator=clone(model),threshold=0.29,)
    model_029.fit(X_train,y_train)

    y_029_pred = model_029.predict(X_test)
    y_train_pred_029 = model_029.predict(X_train)

    print("Logistics regression with 0.29 cutoff threshold")
    metrics_on_testing(y_test,y_029_pred)
    metrics_on_training(y_train,y_train_pred_029)
    confusio_matrix(y_test,y_029_pred)