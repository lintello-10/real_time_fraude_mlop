import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline

class FraudFeatureEngineer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        X_ = X.copy()
        X_['IsNight'] = X_['Hour'].apply(lambda x: 1 if 0 <= x <= 4 else 0)
        X_['AmountPerDistance'] = X_['Amount'] / (X_['DistanceToHome'] + 1)
        return X_

numeric_features = ['Amount', 'DistanceToHome', 'Hour', 'CustomerAge', 'AmountPerDistance', 'IsNight'] 
categorical_features = ['Category', 'IsForeignTransaction'] 

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_features),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_features)
    ],
    remainder='passthrough'
)

full_pipeline = Pipeline([
    ('feature_engineer', FraudFeatureEngineer()), 
    ('preprocessor', preprocessor)               
])