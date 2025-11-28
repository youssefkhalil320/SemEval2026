"""
Main pipeline for AI-generated code detection
SemEval 2026 Task 13 - Subtask A
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
import lightgbm as lgb
from feature_extraction import CodeFeatureExtractor
import warnings
warnings.filterwarnings('ignore')


class CodeDetectionPipeline:
    """Complete pipeline for code detection"""
    
    # def __init__(self, use_ensemble=True):
    #     self.feature_extractor = CodeFeatureExtractor()
    #     self.scaler = StandardScaler()
    #     self.use_ensemble = use_ensemble
    #     self.models = []
    #     self.feature_names = []
    
    def __init__(self, use_ensemble=True, use_feature_selection=False, top_k_features=30):
        self.feature_extractor = CodeFeatureExtractor()
        self.scaler = StandardScaler()
        self.use_ensemble = use_ensemble
        self.use_feature_selection = use_feature_selection
        self.top_k_features = top_k_features
        
        self.models = []
        self.feature_names = []
        self.selected_feature_idx = None  # indices of selected features

    def extract_features(self, df, code_column='code'):
        """Extract features from code snippets"""
        print(f"Extracting features from {len(df)} samples...")
        
        code_list = df[code_column].fillna("").astype(str).tolist()
        features, feature_names = self.feature_extractor.extract_batch(code_list)
        
        self.feature_names = feature_names
        print(f"Extracted {len(feature_names)} features")
        
        return features
    
    # def train(self, train_df, val_df, code_column='code', label_column='label'):
    #     """Train the models"""
    #     print("\n" + "="*80)
    #     print("TRAINING PIPELINE")
    #     print("="*80)
        
    #     # Extract features
    #     X_train = self.extract_features(train_df, code_column)
    #     y_train = train_df[label_column].values
        
    #     X_val = self.extract_features(val_df, code_column)
    #     y_val = val_df[label_column].values
        
    #     # Scale features
    #     print("\nScaling features...")
    #     X_train_scaled = self.scaler.fit_transform(X_train)
    #     X_val_scaled = self.scaler.transform(X_val)
        
    #     # Train models
    #     if self.use_ensemble:
    #         print("\nTraining ensemble of models...")
    #         self.models = self._train_ensemble(X_train_scaled, y_train, X_val_scaled, y_val)
    #     else:
    #         print("\nTraining single model...")
    #         self.models = [self._train_single_model(X_train_scaled, y_train)]
        
    #     # Evaluate
    #     print("\n" + "="*80)
    #     print("VALIDATION RESULTS")
    #     print("="*80)
    #     self.evaluate(X_val_scaled, y_val)

    def train(self, train_df, val_df, code_column='code', label_column='label'):
        """Train the models"""
        print("\n" + "="*80)
        print("TRAINING PIPELINE")
        print("="*80)
        
        # Extract features (full set)
        X_train_full = self.extract_features(train_df, code_column)
        y_train = train_df[label_column].values
        
        X_val_full = self.extract_features(val_df, code_column)
        y_val = val_df[label_column].values
        
        # Optionally do feature selection
        if self.use_feature_selection:
            X_train = self._select_top_features(X_train_full, y_train)
            X_val = X_val_full[:, self.selected_feature_idx]
        else:
            X_train = X_train_full
            X_val = X_val_full
        
        # Scale features
        print("\nScaling features...")
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_val_scaled = self.scaler.transform(X_val)
        
        # Train models
        if self.use_ensemble:
            print("\nTraining ensemble of models...")
            self.models = self._train_ensemble(X_train_scaled, y_train, X_val_scaled, y_val)
        else:
            print("\nTraining single model...")
            self.models = [self._train_single_model(X_train_scaled, y_train)]
        
        # Evaluate
        print("\n" + "="*80)
        print("VALIDATION RESULTS")
        print("="*80)
        self.evaluate(X_val_scaled, y_val)
        
    def _train_ensemble(self, X_train, y_train, X_val, y_val):
        """Train ensemble of models"""
        models = []
        
        # Model 1: LightGBM
        print("\n1. Training LightGBM...")
        lgb_params = {
            'objective': 'binary',
            'metric': 'binary_logloss',
            'boosting_type': 'gbdt',
            'num_leaves': 31,
            'learning_rate': 0.05,
            'feature_fraction': 0.8,
            'bagging_fraction': 0.8,
            'bagging_freq': 5,
            'verbose': -1,
            'max_depth': 7,
            'min_child_samples': 20,
        }
        
        train_data = lgb.Dataset(X_train, label=y_train)
        val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
        
        lgb_model = lgb.train(
            lgb_params,
            train_data,
            num_boost_round=500,
            valid_sets=[train_data, val_data],
            valid_names=['train', 'val'],
            callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)]
        )
        models.append(('lgb', lgb_model))
        
        # Model 2: Random Forest
        print("\n2. Training Random Forest...")
        rf_model = RandomForestClassifier(
            n_estimators=200,
            max_depth=15,
            min_samples_split=10,
            min_samples_leaf=5,
            max_features='sqrt',
            random_state=42,
            n_jobs=-1
        )
        rf_model.fit(X_train, y_train)
        models.append(('rf', rf_model))
        
        # Model 3: Gradient Boosting
        print("\n3. Training Gradient Boosting...")
        gb_model = GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=7,
            min_samples_split=10,
            min_samples_leaf=5,
            subsample=0.8,
            random_state=42
        )
        gb_model.fit(X_train, y_train)
        models.append(('gb', gb_model))
        
        # Model 4: Logistic Regression (for diversity)
        print("\n4. Training Logistic Regression...")
        lr_model = LogisticRegression(
            C=1.0,
            max_iter=1000,
            random_state=42,
            n_jobs=-1
        )
        lr_model.fit(X_train, y_train)
        models.append(('lr', lr_model))
        
        return models
    
    def _train_single_model(self, X_train, y_train):
        """Train a single LightGBM model"""
        lgb_params = {
            'objective': 'binary',
            'metric': 'binary_logloss',
            'boosting_type': 'gbdt',
            'num_leaves': 31,
            'learning_rate': 0.05,
            'feature_fraction': 0.8,
            'verbose': -1,
        }
        
        train_data = lgb.Dataset(X_train, label=y_train)
        lgb_model = lgb.train(lgb_params, train_data, num_boost_round=300)
        
        return ('lgb', lgb_model)
    
    def predict_proba(self, X):
        """Predict probabilities using ensemble"""
        if not self.models:
            raise ValueError("Models not trained yet!")
        
        predictions = []
        
        for name, model in self.models:
            if name == 'lgb':
                pred = model.predict(X)
            else:
                pred = model.predict_proba(X)[:, 1]
            predictions.append(pred)
        
        # Average predictions
        ensemble_pred = np.mean(predictions, axis=0)
        return ensemble_pred
    
    def predict(self, X, threshold=0.5):
        """Predict binary labels"""
        proba = self.predict_proba(X)
        return (proba >= threshold).astype(int)
    
    def evaluate(self, X_val, y_val):
        """Evaluate model performance"""
        y_pred_proba = self.predict_proba(X_val)
        y_pred = (y_pred_proba >= 0.5).astype(int)
        
        acc = accuracy_score(y_val, y_pred)
        f1 = f1_score(y_val, y_pred)
        precision = precision_score(y_val, y_pred)
        recall = recall_score(y_val, y_pred)
        
        print(f"\nAccuracy:  {acc:.4f}")
        print(f"F1-Score:  {f1:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")
        
        # Show individual model performance
        if len(self.models) > 1:
            print("\n" + "-"*80)
            print("Individual Model Performance:")
            print("-"*80)
            
            for name, model in self.models:
                if name == 'lgb':
                    pred_proba = model.predict(X_val)
                else:
                    pred_proba = model.predict_proba(X_val)[:, 1]
                
                pred = (pred_proba >= 0.5).astype(int)
                model_acc = accuracy_score(y_val, pred)
                model_f1 = f1_score(y_val, pred)
                
                print(f"{name.upper():6s} - Accuracy: {model_acc:.4f}, F1: {model_f1:.4f}")
        
        return acc, f1
    
    def get_feature_importance(self, top_k=20):
        """Get feature importance from the models"""
        if not self.models:
            return None
        
        # Get importance from LightGBM (usually the best model)
        for name, model in self.models:
            if name == 'lgb':
                importance = model.feature_importance(importance_type='gain')
                feature_imp = pd.DataFrame({
                    'feature': self.feature_names,
                    'importance': importance
                }).sort_values('importance', ascending=False)
                
                print("\n" + "="*80)
                print(f"TOP {top_k} MOST IMPORTANT FEATURES")
                print("="*80)
                print(feature_imp.head(top_k).to_string(index=False))
                
                return feature_imp
        
        return None
    
    def _select_top_features(self, X, y):
        """
        Fit a small LightGBM model on full features and select top-K by gain.
        Returns the reduced X and stores selected_feature_idx + feature_names.
        """
        print(f"\n[Feature selection] Selecting top {self.top_k_features} features using LightGBM importance...")
        
        lgb_params_fs = {
            'objective': 'binary',
            'metric': 'binary_logloss',
            'boosting_type': 'gbdt',
            'num_leaves': 31,
            'learning_rate': 0.05,
            'feature_fraction': 0.8,
            'bagging_fraction': 0.8,
            'bagging_freq': 5,
            'verbose': -1,
        }
        
        train_data_fs = lgb.Dataset(X, label=y)
        fs_model = lgb.train(
            lgb_params_fs,
            train_data_fs,
            num_boost_round=200
        )
        
        importance = fs_model.feature_importance(importance_type='gain')
        # indices of features sorted by importance (descending)
        sorted_idx = np.argsort(importance)[::-1]
        self.selected_feature_idx = sorted_idx[:self.top_k_features]
        
        # keep only selected feature names
        self.feature_names = [self.feature_names[i] for i in self.selected_feature_idx]
        
        print("\n[Feature selection] Top features:")
        for i in self.selected_feature_idx[:10]:
            print(f"  {self.feature_names[self.selected_feature_idx.tolist().index(i)]}")
        
        # return reduced matrix
        return X[:, self.selected_feature_idx]


# def main():
#     """Main execution function"""
    
#     # File paths
#     data_path = Path("./sem-eval-2026-task-13-subtask-a/Task_A")
    
#     print("Loading data...")
#     train_df = pd.read_parquet(data_path / "train.parquet")
#     val_df = pd.read_parquet(data_path / "validation.parquet")
#     test_df = pd.read_parquet(data_path / "test.parquet")
    
#     print(f"\nTrain size: {len(train_df)}")
#     print(f"Val size: {len(val_df)}")
#     print(f"Test size: {len(test_df)}")
    
#     # Identify code column
#     code_col = None
#     for col in ['code', 'text', 'snippet', 'source']:
#         if col in train_df.columns:
#             code_col = col
#             print(f"\nCode column: '{code_col}'")
#             break
    
#     if code_col is None:
#         raise ValueError("Could not find code column in dataframe!")
    
#     # Identify label column
#     label_col = None
#     for col in ['label', 'target', 'is_machine_generated']:
#         if col in train_df.columns:
#             label_col = col
#             print(f"Label column: '{label_col}'")
#             break
    
#     if label_col is None:
#         raise ValueError("Could not find label column in dataframe!")
    
#     # Train pipeline
#     pipeline = CodeDetectionPipeline(use_ensemble=True)
#     pipeline.train(train_df, val_df, code_column=code_col, label_column=label_col)
    
#     # Show feature importance
#     pipeline.get_feature_importance(top_k=20)
    
#     # Make predictions on test set
#     print("\n" + "="*80)
#     print("GENERATING TEST PREDICTIONS")
#     print("="*80)
    
#     X_test = pipeline.extract_features(test_df, code_col)
#     X_test_scaled = pipeline.scaler.transform(X_test)
#     test_pred_proba = pipeline.predict_proba(X_test_scaled)
    
#     # Create submission
#     submission_df = pd.read_csv(data_path / "sample_submission.csv")
    
#     # Identify the prediction column
#     pred_col = None
#     for col in submission_df.columns:
#         if col.lower() not in ['id', 'index']:
#             pred_col = col
#             break
    
#     # Convert probabilities to binary labels (0 or 1)
#     test_pred_labels = (test_pred_proba >= 0.5).astype(int)
    
#     if pred_col:
#         submission_df[pred_col] = test_pred_labels
#     else:
#         # If not found, use the second column
#         submission_df.iloc[:, 1] = test_pred_labels
    
#     # Save submission
#     submission_df.to_csv('submission.csv', index=False)
#     print("\nSubmission saved to 'submission.csv'")
#     print(f"Shape: {submission_df.shape}")
#     print(f"\nFirst few predictions:")
#     print(submission_df.head(10))
    
#     print("\n" + "="*80)
#     print("PIPELINE COMPLETE!")
#     print("="*80)


# if __name__ == "__main__":
#     main()

def main():
    """Main execution function with optional feature selection support."""
    
    # ------------------------------------------------------------------
    # 1. Load data
    # ------------------------------------------------------------------
    data_path = Path("./sem-eval-2026-task-13-subtask-a/Task_A")
    
    print("Loading data...")
    train_df = pd.read_parquet(data_path / "train.parquet")
    val_df   = pd.read_parquet(data_path / "validation.parquet")
    test_df  = pd.read_parquet(data_path / "test.parquet")
    
    print(f"\nTrain size: {len(train_df)}")
    print(f"Val size:   {len(val_df)}")
    print(f"Test size:  {len(test_df)}")
    
    # ------------------------------------------------------------------
    # 2. Identify code and label columns
    # ------------------------------------------------------------------
    code_col = None
    for col in ['code', 'text', 'snippet', 'source']:
        if col in train_df.columns:
            code_col = col
            break
    
    if code_col is None:
        raise ValueError("Could not find code column in dataframe!")
    
    print(f"\nCode column: '{code_col}'")
    
    label_col = None
    for col in ['label', 'target', 'is_machine_generated']:
        if col in train_df.columns:
            label_col = col
            break
    
    if label_col is None:
        raise ValueError("Could not find label column in dataframe!")
    
    print(f"Label column: '{label_col}'")
    
    # ------------------------------------------------------------------
    # 3. Initialize and train pipeline
    # ------------------------------------------------------------------
    # Toggle use_feature_selection / top_k_features as you like
    pipeline = CodeDetectionPipeline(
        use_ensemble=True,
        use_feature_selection=True,   # set to False to disable feature selection
        top_k_features=30             # try 20, 30, 40, ...
    )
    
    pipeline.train(
        train_df,
        val_df,
        code_column=code_col,
        label_column=label_col
    )
    
    # ------------------------------------------------------------------
    # 4. Show feature importance (for the final LightGBM model)
    # ------------------------------------------------------------------
    pipeline.get_feature_importance(top_k=20)
    
    # ------------------------------------------------------------------
    # 5. Generate predictions for test set
    # ------------------------------------------------------------------
    print("\n" + "="*80)
    print("GENERATING TEST PREDICTIONS")
    print("="*80)
    
    # IMPORTANT: don't call pipeline.extract_features here
    # or you'll overwrite feature_names used for selection.
    # Instead, go directly through the underlying extractor.
    code_list_test = test_df[code_col].fillna("").astype(str).tolist()
    X_test_full, _ = pipeline.feature_extractor.extract_batch(code_list_test)
    
    # Apply same feature selection as in training (if enabled)
    if getattr(pipeline, "use_feature_selection", False) and pipeline.selected_feature_idx is not None:
        print(f"\nApplying feature selection to test set (top {len(pipeline.selected_feature_idx)} features)...")
        X_test = X_test_full[:, pipeline.selected_feature_idx]
    else:
        X_test = X_test_full
    
    # Scale using the scaler fitted on training data
    X_test_scaled = pipeline.scaler.transform(X_test)
    
    # Predict probabilities and then binary labels
    test_pred_proba = pipeline.predict_proba(X_test_scaled)
    test_pred_labels = (test_pred_proba >= 0.5).astype(int)
    
    # ------------------------------------------------------------------
    # 6. Create submission file
    # ------------------------------------------------------------------
    submission_df = pd.read_csv(data_path / "sample_submission.csv")
    
    # Identify prediction column (first non-id-like column)
    pred_col = None
    for col in submission_df.columns:
        if col.lower() not in ['id', 'index']:
            pred_col = col
            break
    
    if pred_col is None:
        # If not found, fall back to the second column
        pred_col = submission_df.columns[1]
    
    # Sanity check: length match
    if len(submission_df) != len(test_pred_labels):
        raise ValueError(
            f"Length mismatch: submission file has {len(submission_df)} rows, "
            f"but there are {len(test_pred_labels)} predictions."
        )
    
    submission_df[pred_col] = test_pred_labels
    
    # Save submission
    out_path = Path("submission.csv")
    submission_df.to_csv(out_path, index=False)
    
    print(f"\nSubmission saved to '{out_path}'.")
    print(f"Shape: {submission_df.shape}")
    print("\nFirst few predictions:")
    print(submission_df.head(10))
    
    print("\n" + "="*80)
    print("PIPELINE COMPLETE!")
    print("="*80)


if __name__ == "__main__":
    main()
