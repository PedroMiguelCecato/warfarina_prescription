"""
model_trainer.py
================
Responsabilidade ÚNICA: treinar modelos com otimização de hiperparâmetros via Optuna.

Modelos suportados:
    - XGBoost          → regressão e classificação
    - LightGBM         → regressão e classificação
    - Random Forest    → regressão e classificação
    - ElasticNet       → APENAS regressão  (Pipeline: StandardScaler + ElasticNet)
    - Logistic Reg.    → APENAS classificação (Pipeline: StandardScaler + LogReg)

TrainingResult é uma inner class (NamedTuple) do ModelTrainer.
Não precisa ser importado separadamente — ele viaja junto.

Retorno de cada método train_*:
    ModelTrainer.TrainingResult com os campos:
        model_name, model, best_params, study,
        cv_metric, metric_name,
        training_time_seconds,
        n_trials_requested, n_trials_completed, n_trials_pruned

    Acesso por atributo:
        result = trainer.train_xgboost()
        result.model        # estimador treinado
        result.study        # optuna.Study
        result.cv_metric    # MAE (reg) ou Accuracy (clf), sempre positivo
        result.best_params  # hiperparâmetros ótimos

    Desempacotamento (NamedTuple):
        model, params, study, metric, *_ = trainer.train_xgboost()
"""

import time
import warnings
from typing import Any, Dict, Optional, Tuple

import numpy as np
import optuna
import pandas as pd
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import ElasticNet, LogisticRegression
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import lightgbm as lgb
import xgboost as xgb

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)


class ModelTrainer:
    """
    Treinador automatizado de modelos com otimização Optuna.

    A task (regressão ou classificação) é definida UMA VEZ no __init__.
    Cada método train_* adapta automaticamente o comportamento à task,
    e levanta ValueError claro quando o modelo não é compatível.

    Parameters
    ----------
    X_train      : pd.DataFrame  — features sem NaN/Inf
    y_train      : pd.Series     — target
    task         : "regression" | "classification"
    random_state : int
    n_splits     : int           — folds do TimeSeriesSplit
    verbose      : bool

    Exemplo — regressão
    -------------------
    >>> trainer = ModelTrainer(X_train, y_train, task="regression")
    >>> result  = trainer.train_xgboost(n_trials=100)
    >>> result.model        # XGBRegressor treinado
    >>> result.study        # optuna.Study completo
    >>> result.cv_metric    # MAE de CV (positivo)
    >>> result.best_params  # hiperparâmetros ótimos
    >>> print(result.summary())

    Desempacotamento (útil em scripts compactos):
    >>> model, params, study, cv, name, *_ = trainer.train_lightgbm()

    Exemplo — classificação
    -----------------------
    >>> trainer = ModelTrainer(X_train, y_train, task="classification")
    >>> result  = trainer.train_xgboost()          # XGBClassifier
    >>> result  = trainer.train_logistic_regression()  # Pipeline(scaler + LogReg)
    >>> result  = trainer.train_elasticnet()        # ← ValueError (só regressão)

    Treinar tudo de uma vez
    -----------------------
    >>> all_results = trainer.train_all()           # dict[str, TrainingResult]
    >>> all_results["xgboost"].cv_metric
    """

    _SUPPORTED_TASKS = ("regression", "classification")

    # ==================================================================
    # TrainingResult — inner NamedTuple, contrato com Evaluator/Registry
    # ==================================================================

    class TrainingResult:
        """
        Saída de todos os métodos train_*.
        Passado diretamente para ModelEvaluator e ModelRegistry.

        É uma NamedTuple, portanto suporta desempacotamento posicional:
            model, params, study, cv_metric, metric_name, *_ = result

        Fields
        ------
        model_name            : str   — "XGBoost", "LightGBM", etc.
        model                 : Any   — estimador treinado ou Pipeline
        best_params           : dict  — hiperparâmetros ótimos do Optuna
        study                 : Any   — optuna.Study (análises extras)
        cv_metric             : float — métrica de CV positiva
                                        (MAE para regressão, Accuracy para clf)
        metric_name           : str   — "MAE" | "Accuracy"
        training_time_seconds : float
        n_trials_requested    : int
        n_trials_completed    : int
        n_trials_pruned       : int

        Propriedades helpers
        --------------------
        cv_mae      : float — cv_metric se MAE, senão nan
        is_pipeline : bool  — True se model for um sklearn Pipeline
        task        : str   — "regression" | "classification" (inferido)
        """

        __slots__ = (
            "model_name", "model", "best_params", "study",
            "cv_metric", "metric_name",
            "training_time_seconds",
            "n_trials_requested", "n_trials_completed", "n_trials_pruned",
        )

        def __init__(
            self,
            model_name: str,
            model: Any,
            best_params: dict,
            study: Any,
            cv_metric: float,
            metric_name: str,
            training_time_seconds: float,
            n_trials_requested: int,
            n_trials_completed: int,
            n_trials_pruned: int,
        ):
            self.model_name = model_name
            self.model = model
            self.best_params = best_params
            self.study = study
            self.cv_metric = cv_metric
            self.metric_name = metric_name
            self.training_time_seconds = training_time_seconds
            self.n_trials_requested = n_trials_requested
            self.n_trials_completed = n_trials_completed
            self.n_trials_pruned = n_trials_pruned

        # --- Iteração (desempacotamento posicional) ---
        def __iter__(self):
            """Permite: model, params, study, cv, name, *_ = result"""
            yield self.model_name
            yield self.model
            yield self.best_params
            yield self.study
            yield self.cv_metric
            yield self.metric_name
            yield self.training_time_seconds
            yield self.n_trials_requested
            yield self.n_trials_completed
            yield self.n_trials_pruned

        def __repr__(self):
            return (
                f"TrainingResult(model_name={self.model_name!r}, "
                f"cv_metric={self.cv_metric:.4f}, "
                f"metric_name={self.metric_name!r})"
            )

        # --- Propriedades helpers ---

        @property
        def cv_mae(self) -> float:
            """MAE de CV. nan se a tarefa for classificação."""
            return self.cv_metric if self.metric_name == "MAE" else float("nan")

        @property
        def is_pipeline(self) -> bool:
            """True se o modelo encapsula um sklearn Pipeline."""
            return hasattr(self.model, "named_steps")

        @property
        def task(self) -> str:
            """'regression' ou 'classification', inferido do metric_name."""
            return "regression" if self.metric_name == "MAE" else "classification"

        def summary(self) -> str:
            lines = [
                "=" * 60,
                f"  Modelo   : {self.model_name}",
                f"  Task     : {self.task}",
                f"  {self.metric_name} (CV)  : {self.cv_metric:.6f}",
                f"  Pipeline : {self.is_pipeline}",
                f"  Trials   : {self.n_trials_completed} completos / "
                f"{self.n_trials_pruned} podados",
                f"  Tempo    : {self.training_time_seconds / 60:.2f} min",
                "=" * 60,
            ]
            return "\n".join(lines)

    # ==================================================================
    # __init__
    # ==================================================================

    def __init__(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        task: str = "regression",
        random_state: int = 42,
        n_splits: int = 5,
        verbose: bool = True,
    ):
        if task not in self._SUPPORTED_TASKS:
            raise ValueError(
                f"task='{task}' inválido. Use um de: {self._SUPPORTED_TASKS}"
            )

        self.X_train = X_train.copy()
        self.y_train = y_train.copy()
        self.task = task
        self.random_state = random_state
        self.n_splits = n_splits
        self.verbose = verbose

        self.tscv = TimeSeriesSplit(n_splits=n_splits)
        self._validate_data()

        if self.verbose:
            self._print_init_banner()

    # ------------------------------------------------------------------
    # Validação de dados
    # ------------------------------------------------------------------

    def _validate_data(self):
        """Garante que X_train/y_train estejam limpos antes de treinar."""
        if not isinstance(self.X_train, pd.DataFrame):
            raise TypeError("X_train deve ser um pandas DataFrame.")

        if len(self.X_train) != len(self.y_train):
            raise ValueError(
                f"X_train ({len(self.X_train)} linhas) e y_train "
                f"({len(self.y_train)} linhas) têm tamanhos diferentes."
            )

        n_nans = self.X_train.isnull().sum().sum()
        if n_nans > 0:
            cols = self.X_train.columns[self.X_train.isnull().any()].tolist()
            raise ValueError(f"X_train contém {n_nans} NaN(s) nas colunas: {cols}")

        numeric_cols = self.X_train.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) and np.isinf(self.X_train[numeric_cols].values).any():
            raise ValueError("X_train contém valores infinitos.")

        y = pd.Series(self.y_train)
        if y.isnull().any():
            raise ValueError(f"y_train contém {y.isnull().sum()} valor(es) nulo(s).")

        zero_var = self.X_train.columns[self.X_train.std() == 0].tolist()
        if zero_var:
            warnings.warn(
                f"Features com variância zero (considere remover): {zero_var}"
            )

        if self.task == "classification":
            n_classes = pd.Series(self.y_train).nunique()
            if n_classes < 2:
                raise ValueError(
                    "Classificação requer pelo menos 2 classes em y_train."
                )

    def _print_init_banner(self):
        print("=" * 60)
        print("  ModelTrainer inicializado")
        print("=" * 60)
        print(f"  Tarefa       : {self.task}")
        print(f"  X_train      : {self.X_train.shape}")
        print(f"  CV folds     : {self.n_splits}")
        print(f"  Random state : {self.random_state}")
        print("=" * 60 + "\n")

    # ------------------------------------------------------------------
    # Helpers internos
    # ------------------------------------------------------------------

    def _require_task(self, model_name: str, required: str):
        """Erro claro quando o modelo não é compatível com a task do trainer."""
        if self.task != required:
            raise ValueError(
                f"{model_name} só suporta task='{required}', "
                f"mas o trainer foi criado com task='{self.task}'."
            )

    def _create_study(self, name: str, n_startup: int = 20) -> optuna.Study:
        sampler = TPESampler(
            seed=self.random_state,
            n_startup_trials=n_startup,
            multivariate=True,
        )
        pruner = MedianPruner(n_startup_trials=10, n_warmup_steps=5)
        return optuna.create_study(
            direction="maximize",
            sampler=sampler,
            pruner=pruner,
            study_name=name,
        )

    def _cv_score(
        self,
        estimator,
        scoring: str = "neg_mean_absolute_error",
    ) -> Tuple[float, float]:
        """Retorna (mean, std) do cross_val_score."""
        scores = cross_val_score(
            estimator,
            self.X_train,
            self.y_train,
            cv=self.tscv,
            scoring=scoring,
            n_jobs=1,
            error_score="raise",
        )
        return float(np.mean(scores)), float(np.std(scores))

    def _build_result(
        self,
        model_name: str,
        model: Any,
        best_params: Dict,
        study: optuna.Study,
        start_time: float,
        n_trials: int,
        metric_name: str,
    ) -> "ModelTrainer.TrainingResult":
        """Monta e retorna o TrainingResult após o treino."""
        elapsed = time.time() - start_time
        completed = [
            t for t in study.trials
            if t.state == optuna.trial.TrialState.COMPLETE
        ]
        pruned = [
            t for t in study.trials
            if t.state == optuna.trial.TrialState.PRUNED
        ]

        # cv_metric sempre positivo:
        #   regressão  → study.best_value é neg_MAE → inversão de sinal
        #   classificação → study.best_value já é accuracy positiva
        cv_metric = -study.best_value if metric_name == "MAE" else study.best_value

        if self.verbose:
            print(f"\n✅ {model_name} — {metric_name} (CV): {cv_metric:.6f}")
            print(f"   Trials : {len(completed)} completos / {len(pruned)} podados")
            print(f"   Tempo  : {elapsed / 60:.2f} min\n")

        return ModelTrainer.TrainingResult(
            model_name=model_name,
            model=model,
            best_params=best_params,
            study=study,
            cv_metric=cv_metric,
            metric_name=metric_name,
            training_time_seconds=elapsed,
            n_trials_requested=n_trials,
            n_trials_completed=len(completed),
            n_trials_pruned=len(pruned),
        )

    # ==================================================================
    # XGBoost — regressão e classificação
    # ==================================================================

    def train_xgboost(
        self,
        n_trials: int = 100,
        timeout: Optional[int] = 3600,
    ) -> "ModelTrainer.TrainingResult":
        """
        Treina XGBoost. Comportamento automático pela task do trainer:
            task='regression'     → XGBRegressor  (objective=reg:squarederror)
            task='classification' → XGBClassifier (objective=binary:logistic)
        """
        if self.verbose:
            print(f"🚀 Treinando XGBoost [{self.task}] — {n_trials} trials")

        is_clf = self.task == "classification"
        scoring = "accuracy" if is_clf else "neg_mean_absolute_error"
        metric_name = "Accuracy" if is_clf else "MAE"

        def objective(trial):
            params = {
                "objective":    "binary:logistic" if is_clf else "reg:squarederror",
                "eval_metric":  "logloss"          if is_clf else "mae",
                "random_state": self.random_state,
                "tree_method":  "hist",
                "n_jobs":       -1,
                "n_estimators":      trial.suggest_int("n_estimators", 300, 2000, step=100),
                "max_depth":         trial.suggest_int("max_depth", 3, 10),
                "learning_rate":     trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "min_child_weight":  trial.suggest_int("min_child_weight", 1, 10),
                "subsample":         trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree":  trial.suggest_float("colsample_bytree", 0.6, 1.0),
                "colsample_bylevel": trial.suggest_float("colsample_bylevel", 0.6, 1.0),
                "gamma":             trial.suggest_float("gamma", 0.0, 5.0),
                "reg_alpha":         trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
                "reg_lambda":        trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
                "max_delta_step":    trial.suggest_int("max_delta_step", 0, 5),
            }
            model_cls = xgb.XGBClassifier if is_clf else xgb.XGBRegressor
            mean, std = self._cv_score(model_cls(**params), scoring)
            return mean - 0.1 * std

        study = self._create_study("xgboost_opt")
        start = time.time()
        study.optimize(
            objective, n_trials=n_trials, timeout=timeout,
            n_jobs=1, show_progress_bar=self.verbose,
        )

        best = study.best_trial.params.copy()
        best.update({
            "objective":   "binary:logistic" if is_clf else "reg:squarederror",
            "eval_metric": "logloss"          if is_clf else "mae",
            "random_state": self.random_state,
            "tree_method":  "hist",
            "n_jobs":       -1,
        })

        model_cls = xgb.XGBClassifier if is_clf else xgb.XGBRegressor
        model = model_cls(**best)
        model.fit(self.X_train, self.y_train)

        return self._build_result(
            "XGBoost", model, best, study, start, n_trials, metric_name
        )

    # ==================================================================
    # LightGBM — regressão e classificação
    # ==================================================================

    def train_lightgbm(
        self,
        n_trials: int = 100,
        timeout: Optional[int] = 3600,
    ) -> "ModelTrainer.TrainingResult":
        """
        Treina LightGBM.
            task='regression'     → LGBMRegressor
            task='classification' → LGBMClassifier
        """
        if self.verbose:
            print(f"💡 Treinando LightGBM [{self.task}] — {n_trials} trials")

        is_clf = self.task == "classification"
        scoring = "accuracy" if is_clf else "neg_mean_absolute_error"
        metric_name = "Accuracy" if is_clf else "MAE"

        def objective(trial):
            params = {
                "objective":    "binary"        if is_clf else "regression",
                "metric":       "binary_logloss" if is_clf else "mae",
                "verbosity":    -1,
                "random_state": self.random_state,
                "n_jobs":       -1,
                "force_col_wise": True,
                "boosting_type":  "gbdt",
                "n_estimators":      trial.suggest_int("n_estimators", 300, 1500, step=100),
                "learning_rate":     trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "num_leaves":        trial.suggest_int("num_leaves", 15, 127),
                "max_depth":         trial.suggest_int("max_depth", 3, 12),
                "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
                "subsample":         trial.suggest_float("subsample", 0.6, 1.0),
                "subsample_freq":    1,
                "colsample_bytree":  trial.suggest_float("colsample_bytree", 0.6, 1.0),
                "reg_alpha":         trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
                "reg_lambda":        trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
                "min_split_gain":    trial.suggest_float("min_split_gain", 0.0, 0.5),
            }
            model_cls = lgb.LGBMClassifier if is_clf else lgb.LGBMRegressor
            mean, std = self._cv_score(model_cls(**params), scoring)
            return mean - 0.05 * std

        study = self._create_study("lightgbm_opt")
        start = time.time()
        study.optimize(
            objective, n_trials=n_trials, timeout=timeout,
            n_jobs=1, show_progress_bar=self.verbose,
        )

        best = study.best_trial.params.copy()
        best.update({
            "objective":    "binary"         if is_clf else "regression",
            "metric":       "binary_logloss"  if is_clf else "mae",
            "verbosity":    -1,
            "random_state": self.random_state,
            "n_jobs":       -1,
            "force_col_wise": True,
            "boosting_type":  "gbdt",
        })

        model_cls = lgb.LGBMClassifier if is_clf else lgb.LGBMRegressor
        model = model_cls(**best)
        model.fit(self.X_train, self.y_train)

        return self._build_result(
            "LightGBM", model, best, study, start, n_trials, metric_name
        )

    # ==================================================================
    # Random Forest — regressão e classificação
    # ==================================================================

    def train_randomforest(
        self,
        n_trials: int = 80,
        timeout: Optional[int] = 3600,
    ) -> "ModelTrainer.TrainingResult":
        """
        Treina Random Forest.
            task='regression'     → RandomForestRegressor
            task='classification' → RandomForestClassifier
        """
        if self.verbose:
            print(f"🌲 Treinando RandomForest [{self.task}] — {n_trials} trials")

        is_clf = self.task == "classification"
        scoring = "accuracy" if is_clf else "neg_mean_absolute_error"
        metric_name = "Accuracy" if is_clf else "MAE"
        criteria = (
            ["gini", "entropy", "log_loss"]
            if is_clf
            else ["squared_error", "absolute_error", "friedman_mse"]
        )

        def objective(trial):
            params = {
                "random_state": self.random_state,
                "n_jobs":       -1,
                "bootstrap":    True,
                "n_estimators": trial.suggest_int("n_estimators", 100, 1000, step=50),
                "max_depth":    trial.suggest_categorical("max_depth", [6, 10, 15, 20, None]),
                "max_features": trial.suggest_categorical(
                    "max_features", ["sqrt", "log2", 0.3, 0.5, 0.7]
                ),
                "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
                "min_samples_leaf":  trial.suggest_int("min_samples_leaf", 1, 10),
                "max_samples":       trial.suggest_categorical(
                    "max_samples", [0.6, 0.7, 0.8, 0.9, None]
                ),
                "criterion":              trial.suggest_categorical("criterion", criteria),
                "min_impurity_decrease":  trial.suggest_float("min_impurity_decrease", 0.0, 0.01),
                "max_leaf_nodes":         trial.suggest_categorical(
                    "max_leaf_nodes", [None, 50, 100, 200, 500]
                ),
                "ccp_alpha": trial.suggest_float("ccp_alpha", 0.0, 0.01),
            }
            model_cls = RandomForestClassifier if is_clf else RandomForestRegressor
            mean, std = self._cv_score(model_cls(**params), scoring)
            return mean - 0.05 * std

        study = self._create_study("randomforest_opt")
        start = time.time()
        study.optimize(
            objective, n_trials=n_trials, timeout=timeout,
            n_jobs=1, show_progress_bar=self.verbose,
        )

        best = study.best_trial.params.copy()
        best.update({"random_state": self.random_state, "n_jobs": -1, "bootstrap": True})

        model_cls = RandomForestClassifier if is_clf else RandomForestRegressor
        model = model_cls(**best)
        model.fit(self.X_train, self.y_train)

        return self._build_result(
            "RandomForest", model, best, study, start, n_trials, metric_name
        )

    # ==================================================================
    # ElasticNet — APENAS regressão
    # ==================================================================

    def train_elasticnet(
        self,
        n_trials: int = 80,
        timeout: Optional[int] = 3600,
    ) -> "ModelTrainer.TrainingResult":
        """
        Treina ElasticNet via Pipeline(StandardScaler → ElasticNet).

        REQUER task='regression'. Levanta ValueError para classificação.
        Use dados BRUTOS para predição — o Pipeline escala internamente.
        """
        self._require_task("ElasticNet", "regression")

        if self.verbose:
            print(f"📏 Treinando ElasticNet [regression] — {n_trials} trials")

        def objective(trial):
            params = {
                "alpha":     trial.suggest_float("alpha", 1e-5, 10.0, log=True),
                "l1_ratio":  trial.suggest_float("l1_ratio", 0.0, 1.0),
                "max_iter":  10000,
                "tol":       trial.suggest_float("tol", 1e-5, 1e-3, log=True),
                "selection": trial.suggest_categorical("selection", ["cyclic", "random"]),
                "random_state": self.random_state,
            }
            pipe = Pipeline([
                ("scaler", StandardScaler()),
                ("model",  ElasticNet(**params)),
            ])
            mean, std = self._cv_score(pipe)
            return mean - 0.05 * std

        study = self._create_study("elasticnet_opt")
        start = time.time()
        study.optimize(
            objective, n_trials=n_trials, timeout=timeout,
            n_jobs=-1, show_progress_bar=self.verbose,
        )

        best = study.best_trial.params.copy()
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("model",  ElasticNet(**best, max_iter=10000, random_state=self.random_state)),
        ])
        pipe.fit(self.X_train, self.y_train)

        return self._build_result("ElasticNet", pipe, best, study, start, n_trials, "MAE")

    # ==================================================================
    # Logistic Regression — APENAS classificação
    # ==================================================================

    def train_logistic_regression(
        self,
        n_trials: int = 60,
        timeout: Optional[int] = 1800,
    ) -> "ModelTrainer.TrainingResult":
        """
        Treina LogisticRegression via Pipeline(StandardScaler → LogisticRegression).

        REQUER task='classification'. Levanta ValueError para regressão.
        Use dados BRUTOS para predição — o Pipeline escala internamente.
        """
        self._require_task("LogisticRegression", "classification")

        if self.verbose:
            print(f"📊 Treinando LogisticRegression [classification] — {n_trials} trials")

        def objective(trial):
            solver  = trial.suggest_categorical("solver",  ["lbfgs", "saga"])
            penalty = trial.suggest_categorical("penalty", ["l2", "l1", "elasticnet", None])

            # lbfgs não suporta l1 nem elasticnet → força l2
            if penalty in ("l1", "elasticnet") and solver == "lbfgs":
                penalty = "l2"

            # elasticnet exige saga
            if penalty == "elasticnet":
                solver = "saga"

            l1_ratio = (
                trial.suggest_float("l1_ratio", 0.0, 1.0)
                if penalty == "elasticnet"
                else None
            )

            params = {
                "C":            trial.suggest_float("C", 1e-4, 100.0, log=True),
                "penalty":      penalty,
                "solver":       solver,
                "max_iter":     5000,
                "random_state": self.random_state,
                "l1_ratio":     l1_ratio,
                "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
            }
            pipe = Pipeline([
                ("scaler", StandardScaler()),
                ("model",  LogisticRegression(**params)),
            ])
            mean, std = self._cv_score(pipe, scoring="accuracy")
            return mean - 0.05 * std

        study = self._create_study("logistic_opt")
        start = time.time()
        study.optimize(
            objective, n_trials=n_trials, timeout=timeout,
            n_jobs=-1, show_progress_bar=self.verbose,
        )

        best = study.best_trial.params.copy()
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("model",  LogisticRegression(
                **best, max_iter=5000, random_state=self.random_state
            )),
        ])
        pipe.fit(self.X_train, self.y_train)

        return self._build_result(
            "LogisticRegression", pipe, best, study, start, n_trials, "Accuracy"
        )

    # ==================================================================
    # Treinar tudo de uma vez
    # ==================================================================

    def train_all(
        self,
        n_trials_dict: Optional[Dict[str, int]] = None,
        timeout: Optional[int] = None,
    ) -> Dict[str, "ModelTrainer.TrainingResult"]:
        """
        Treina todos os modelos compatíveis com a task.

        Parameters
        ----------
        n_trials_dict : dict opcional
            Ex.: {"xgboost": 100, "lightgbm": 80, "randomforest": 60}
            Se None, usa defaults por task.
        timeout : int opcional — timeout por modelo em segundos.

        Returns
        -------
        dict[str, TrainingResult]
            Chave = nome do modelo em minúsculo.
            Ex.: results["xgboost"].model
                 results["lightgbm"].study
        """
        defaults = (
            {"xgboost": 100, "lightgbm": 100, "randomforest": 80, "elasticnet": 60}
            if self.task == "regression"
            else {"xgboost": 100, "lightgbm": 100, "randomforest": 80, "logistic_regression": 60}
        )
        cfg = n_trials_dict or defaults

        method_map = {
            "xgboost":             self.train_xgboost,
            "lightgbm":            self.train_lightgbm,
            "randomforest":        self.train_randomforest,
            "elasticnet":          self.train_elasticnet,
            "logistic_regression": self.train_logistic_regression,
        }

        results: Dict[str, ModelTrainer.TrainingResult] = {}
        for key, n_trials in cfg.items():
            if key not in method_map:
                print(f"⚠️  Modelo desconhecido: '{key}' — ignorado.")
                continue
            try:
                results[key] = method_map[key](n_trials=n_trials, timeout=timeout)
            except Exception as exc:
                print(f"❌ Erro ao treinar '{key}': {exc}")

        return results
