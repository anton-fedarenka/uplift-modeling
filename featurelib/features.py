import pandas as pd
import numpy as np
import dask.dataframe as dd
import datetime
import functools
import sklearn.base as skbase
import featurelib as fl
from category_encoders.leave_one_out import LeaveOneOutEncoder

'''
The module implements the calculation of new features using the library format given in `featurelib` module. 
'''

class DayOfWeekReceiptsCalcer(fl.DateFeatureCalcer):
    '''
    Calculating the number of purchases (receipts) on the specific weekday (from 0 to 6, Mon = 0), 
    for `delta` days before the `date_to` (excluding the `date_to`).
    '''
    name = 'day_of_week_receipts'
    keys = ['client_id']
    
    def __init__(self, delta: int, **kwargs):
        self.delta = delta
        super().__init__(**kwargs)
        
            
    def compute(self) -> dd.DataFrame:        
        receipts = self.engine.get_table('receipts')

        date_to = datetime.datetime.combine(self.date_to, datetime.datetime.min.time())
        date_from = date_to - datetime.timedelta(days=self.delta)
        date_mask = (receipts['transaction_datetime'] >= date_from) & (receipts['transaction_datetime'] < date_to)

        receipts = (
            receipts
            .loc[date_mask]
            .assign(week_day = lambda d: d.transaction_datetime.dt.dayofweek.astype('category').cat.as_known())
        )
        
        receipts_pivot = receipts.pivot_table(index='client_id',
                                             columns='week_day',
                                             values='transaction_id',
                                             aggfunc='count')
        receipts_pivot = receipts_pivot.rename(columns={col: f"purchases_count_dw{col}__{self.delta}d" for col in receipts_pivot.columns}).reset_index()
        receipts_pivot.columns.name = None
        return receipts_pivot


class FavouriteStoreCalcer(fl.DateFeatureCalcer):
    '''
    The customer's most frequently visited store (based on number of purchases) is calculated. 
    If there are multiple stores, the store with the highest number is selected.
    '''
    name = "favourite_store"
    keys = ['client_id']
    
    def __init__(self, delta: int, **kwargs):
        self.delta = delta
        super().__init__(**kwargs)        
            
    def compute(self) -> dd.DataFrame:        
        receipts = self.engine.get_table('receipts')

        date_to = datetime.datetime.combine(self.date_to, datetime.datetime.min.time())
        date_from = date_to - datetime.timedelta(days=self.delta)
        date_mask = (receipts['transaction_datetime'] >= date_from) & (receipts['transaction_datetime'] < date_to)

        result = (
            receipts
            .loc[date_mask]
            .groupby(['client_id'])
            .store_id
            .apply(lambda x: x.value_counts()\
                              .sort_index(ascending=False)\
                              .idxmax(), 
                   meta=(f"favourite_store_id__{self.delta}d",'int'))
            .reset_index()
            .rename(columns={'index':'client_id'})
        )
        
        return result

    
class ExpressionTransformer(skbase.BaseEstimator, skbase.TransformerMixin):
    """
    Calculating the number of purchases on weekends (Sat and Sun) 
    over the last 60 days (see DayOfWeekReceiptsCalcer)

    Args:
        :expression: str, "regular" expression for calculating a feature. (See example below)
        :col_result: str, the column with the result
    """
    def __init__(self, expression: str, col_result: str):
        self.expression = expression
        self.col_result = col_result
        
    def fit(self, *args, **kwargs):
        return self
    
    def transform(self, data: pd.DataFrame, *args, **kwargs) -> pd.DataFrame:        
        result = pd.eval(f"{self.col_result} = {self.expression.replace('{d}','data')}", target = data)
        return result
        
        
class LOOMeanTargetEncoder(skbase.BaseEstimator, skbase.TransformerMixin):    
    '''
    A wrapper for LeaveOneOutEncoder from the category_encoders library of sklearn 
    (https://contrib.scikit-learn.org/category_encoders/leaveoneout.html)

    '''
    def __init__(self, 
                 col_categorical: str, # the column with a categorical feature to encode
                 col_target: str, # the column with target value
                 col_result: str, # the column with the result 
                ):
        self.col_categorical = col_categorical
        self.col_target = col_target
        self.col_result = col_result
        self.encoder_ = LeaveOneOutEncoder(cols=self.col_categorical)
    
    def fit(self, data: pd.DataFrame, *args, **kwargs):
        #X = data.drop(self.col_target, axis=1)
        X = data[self.col_categorical]
        y = data[self.col_target]
        self.encoder_.fit(X, y)
        return self

    def transform(self, data: pd.DataFrame, *args, **kwargs) -> pd.DataFrame:
        X = data[self.col_categorical]
        y = None
        if self.col_target in data:
            y = data[self.col_target]
        res_df = self.encoder_.transform(X,y,*args,**kwargs).rename(columns={self.col_categorical: self.col_result})
        res_df = data.join(res_df)
        return res_df
        