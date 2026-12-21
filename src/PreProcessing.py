# %% 
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# %%  DATA VALIDATION
def summary(df):
    print(df.describe(include="all").T)
    df.info()

##DISTRIBUTIONS
def x_distributions(df):
    df.select_dtypes(include="number").hist(bins=30,figsize=(15,10))
    plt.tight_layout()
    plt.show()
    

## NULL, NAN, INVALID, DUPLICATES
def null_invalid_duplicates(df):
    checks = {
        "missing values": df.isna().sum().sum(),
        "duplicate rows": df.duplicated().sum(),
        "invalid marital category": df["MARRIAGE"].eq(0).sum(),
        "invalid education categories": (df["EDUCATION"].notna() & ~df["EDUCATION"].isin([1,2,3,4])).sum(),  
    }
    for issue,count in checks.items():
        if count:
            print(f"{issue}: {count} found")
        else:
            print(f"No {issue} found")


## outliers
def outliers(df,columns):
     values = df[columns]
     q1 = values.quantile(0.25)
     q3 = values.quantile(0.75)
     iqr = q3 - q1 
     outlier_values = values.lt(q1-1.5*iqr) | values.gt(q3 + 1.5 * iqr)
     print()
     print(outlier_values.sum())

## CORRELATION
def correlations(df):

    corr = df.corr(method="spearman")
    plt.figure(figsize=(14,12))
    sns.heatmap(corr,cmap="coolwarm",center=0,vmin=-1,vmax=1)
    plt.title("Spearman Correlation")
    plt.tight_layout()
    plt.show()

def clean_categories(df):
    df_clean = df.copy()
    df_clean["EDUCATION"] = df_clean["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    df_clean["MARRIAGE"] = df_clean["MARRIAGE"].replace({0: 3})
    return df_clean

# %%
