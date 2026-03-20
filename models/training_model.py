import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time
import warnings
import joblib
import pickle
import json
import traceback
from pathlib import Path
from datetime import datetime
from typing import Dict, Tuple, Optional, Any, Union, List
from pathlib import Path
from scipy.stats import ks_2samp

# ML Libraries
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, check_scoring
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import xgboost as xgb
import lightgbm as lgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNet
from sklearn.linear_model import LogisticRegression

# Optuna
import optuna
from optuna.samplers import TPESampler
from optuna.pruners import MedianPruner

warnings.filterwarnings('ignore')


class ModelTrainer:
    """
    Classe para treinamento automatizado de modelos com otimização Optuna.
    
    Modelos Suportados:
    - XGBoost (Gradient Boosting)
    - LightGBM (Gradient Boosting)
    - Random Forest (Ensemble)
    - ElasticNet (Regressão Linear Regularizada)
    
    Exemplo de uso:
        trainer = ModelTrainer(X_train, y_train, random_state=42, n_splits=5)
        
        # Treinar modelo
        best_params, model, study = trainer.train_xgboost(n_trials=100)
        
        # Diagnosticar
        diagnostics = trainer.diagnose_model(model, X_test, y_test, "XGBoost")
        
        # Comparar todos
        trainer.compare_all_models()
    """
    
    def __init__(self, 
                 X_train: pd.DataFrame, 
                 y_train: pd.Series,
                 random_state: int = 42,
                 n_splits: int = 5,
                 verbose: bool = True):
        """
        Inicializa o treinador de modelos.
        
        Args:
            X_train: Features de treinamento
            y_train: Target de treinamento
            random_state: Seed para reprodutibilidade
            n_splits: Número de folds para TimeSeriesSplit
            verbose: Se True, mostra logs detalhados
        """
        self.X_train = X_train
        self.y_train = y_train
        self.random_state = random_state
        self.n_splits = n_splits
        self.verbose = verbose
        
        # Configurar TimeSeriesSplit
        self.tscv = TimeSeriesSplit(n_splits=n_splits)
        
        # Histórico de treinamentos
        self.training_history = []
        
        # Armazenar modelos treinados
        self.trained_models = {}
        
        # Scaler para modelos lineares
        # self.scaler = None
        
        # Armazenar diagnósticos
        self.diagnostics_history = {}
        
        # Validações
        self._validate_data()
        
        if self.verbose:
            print("=" * 70)
            print("✅ ModelTrainer Inicializado")
            print("=" * 70)
            print(f"📊 Shape X_train: {self.X_train.shape}")
            print(f"📊 Shape y_train: {self.y_train.shape}")
            print(f"🔢 Número de features: {self.X_train.shape[1]}")
            print(f"🔄 Cross-validation folds: {self.n_splits}")
            print(f"🎲 Random state: {self.random_state}")
            print("=" * 70 + "\n")
    
    def _validate_data(self):
        """Validação robusta dos dados."""
        if not isinstance(self.X_train, pd.DataFrame):
            raise TypeError("X_train deve ser um pandas DataFrame")
        
        if not isinstance(self.y_train, (pd.Series, np.ndarray)):
            raise TypeError("y_train deve ser um pandas Series ou numpy array")
        
        if len(self.X_train) != len(self.y_train):
            raise ValueError("X_train e y_train devem ter o mesmo número de amostras")
        
        # Verificação de NaNs
        n_nans = self.X_train.isnull().sum().sum()
        if n_nans > 0:
            nan_cols = self.X_train.columns[self.X_train.isnull().any()].tolist()
            raise ValueError(f"X_train contém {n_nans} valores nulos nas colunas: {nan_cols}")
        
        # Verificar valores infinitos
        numeric_cols = self.X_train.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            n_infs = np.isinf(self.X_train[numeric_cols].values).sum()
            if n_infs > 0:
                raise ValueError(f"X_train contém {n_infs} valores infinitos")
        
        # Verificar y_train
        y_series = pd.Series(self.y_train) if not isinstance(self.y_train, pd.Series) else self.y_train
        if y_series.isnull().any():
            raise ValueError(f"y_train contém {y_series.isnull().sum()} valores nulos")
        
        if np.isinf(y_series.values).any():
            raise ValueError("y_train contém valores infinitos")
        
        # Alertar sobre variância zero
        zero_var_cols = self.X_train.columns[self.X_train.std() == 0].tolist()
        if zero_var_cols:
            warnings.warn(f"⚠️ Features com variância zero (considere remover): {zero_var_cols}")
    
    def _create_optuna_study(self,
                         study_name: str,
                         n_startup_trials: int = 20) -> optuna.Study:
        """
        Cria um estudo Optuna configurado.

        Args:
            study_name: Nome do estudo
            n_startup_trials: Número de trials aleatórios iniciais antes do TPE

        Returns:
            Estudo Optuna configurado
        """
        sampler = TPESampler(
            seed=self.random_state,
            n_startup_trials=n_startup_trials,
            multivariate=True
        )

        # ✏️ ALTERADO: n_startup_trials agora consistente com o sampler.
        # Antes era hardcoded em 10 — agora recebe o mesmo valor do parâmetro.
        # n_warmup_steps=2: ignora os 2 primeiros folds de cada trial ao julgar
        # se deve podar (folds iniciais do TimeSeriesSplit têm menos dados,
        # scores naturalmente piores — não devem triggerar pruning precoce)
        pruner = MedianPruner(
            n_startup_trials=n_startup_trials,  # ✏️ ALTERADO: 10 → n_startup_trials
            n_warmup_steps=2                    # ✏️ ALTERADO: 5 → 2
        )

        study = optuna.create_study(
            direction="maximize",
            sampler=sampler,
            pruner=pruner,
            study_name=study_name
        )

        return study

    def _calculate_cv_score(self,
                        model: Any,
                        X: pd.DataFrame = None,
                        y: pd.Series = None,
                        scoring: str = "neg_mean_absolute_error",
                        trial: optuna.trial.Trial = None   # ✏️ NOVO: recebe trial para pruning
                        ) -> Tuple[float, float]:
        """
        Calcula score de cross-validation.

        Args:
            model: Modelo a ser avaliado
            X: Features (usa self.X_train se None)
            y: Target (usa self.y_train se None)
            scoring: Métrica de avaliação
            trial: Trial do Optuna para pruning intermediário (opcional)

        Returns:
            Tuple (mean_score, std_score)
        """
        X = X if X is not None else self.X_train
        y = y if y is not None else self.y_train

        # ✏️ ALTERADO: substituímos cross_val_score por loop manual sobre os folds.
        # Isso permite reportar o score de cada fold ao Optuna (trial.report),
        # ativando o MedianPruner — que antes estava declarado mas nunca acionado.
        # Quando trial=None (chamadas externas), comportamento é idêntico ao original.
        scorer = check_scoring(model, scoring=scoring)
        scores = []

        for step, (train_idx, val_idx) in enumerate(self.tscv.split(X, y)):
            X_fold_train, X_fold_val = X.iloc[train_idx], X.iloc[val_idx]
            y_fold_train, y_fold_val = y.iloc[train_idx], y.iloc[val_idx]

            model.fit(X_fold_train, y_fold_train)
            fold_score = scorer(model, X_fold_val, y_fold_val)
            scores.append(fold_score)

            # Reportar progresso ao Optuna para pruning
            if trial is not None:
                trial.report(float(np.mean(scores)), step=step)
                if trial.should_prune():
                    raise optuna.exceptions.TrialPruned()

        return float(np.mean(scores)), float(np.std(scores))

    """
    def _create_optuna_study(self, 
                            study_name: str,
                            n_startup_trials: int = 20) -> optuna.Study:
        
        sampler = TPESampler(
            seed=self.random_state,
            n_startup_trials=n_startup_trials,
            multivariate=True
        )
        
        pruner = MedianPruner(
            n_startup_trials=10,
            n_warmup_steps=5
        )
        
        study = optuna.create_study(
            direction="maximize",
            sampler=sampler,
            pruner=pruner,
            study_name=study_name
        )
        
        return study

    def _calculate_cv_score(self, 
                           model: Any,
                           X: pd.DataFrame = None,
                           y: pd.Series = None,
                           scoring: str = "neg_mean_absolute_error") -> Tuple[float, float]:
        
        X = X if X is not None else self.X_train
        y = y if y is not None else self.y_train
        
        scores = cross_val_score(
            model,
            X,
            y,
            cv=self.tscv,
            scoring=scoring,
            n_jobs=1,
            error_score='raise'
        )
        
        return float(np.mean(scores)), float(np.std(scores))
        """
    
    def _save_training_record(self, 
                             model_name: str,
                             best_params: Dict,
                             best_score: float,
                             training_time: float,
                             n_trials: int,
                             study: optuna.Study,
                             model: Any):
        """Salva registro do treinamento no histórico."""
        record = {
            'model_name': model_name,
            'timestamp': pd.Timestamp.now(),
            'best_params': best_params,
            'best_cv_mae': -best_score,
            'training_time_minutes': training_time / 60,
            'n_trials': n_trials,
            'n_completed_trials': len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]),
            'n_pruned_trials': len([t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED])
        }
        
        self.training_history.append(record)
        self.trained_models[model_name] = {
            'model': model,
            'params': best_params,
            'study': study,
            'cv_mae': -best_score
        }
    
    # ========================================================================
    # XGBOOST TRAINING
    # ========================================================================
    def train_xgboost(self,
                    n_trials: int = 150,                    # ✏️ ALTERADO: 100→150
                    timeout: Optional[int] = 3600,
                    penalty_weight: float = 0.1,            # ✏️ NOVO: configurável
                    plot_results: bool = True,
                    output_dir_plots: str = "plots/") -> Tuple[Dict, xgb.XGBRegressor, optuna.Study]:
        """
        Treina XGBoost com otimização Optuna.

        Args:
            n_trials: Número de trials para otimização
            timeout: Timeout em segundos (None = sem limite)
            penalty_weight: Peso da penalidade de variância no score ajustado.
                            0.0 = ignora variância, 0.3 = prioriza estabilidade.
            plot_results: Se True, plota gráficos de otimização
            output_dir_plots: Diretório para salvar os gráficos de otimização

        Returns:
            Tuple contendo:
            - best_params: Dicionário com melhores hiperparâmetros
            - model: Modelo XGBoost treinado com melhores parâmetros
            - study: Objeto study do Optuna (para análises adicionais)
        """

        if self.verbose:
            print("=" * 70)
            print("🚀 TREINAMENTO XGBOOST COM OPTUNA")
            print("=" * 70)
            print(f"🎯 Número de trials: {n_trials}")
            print(f"⏱️ Timeout: {timeout if timeout else 'Sem limite'} segundos")
            print("=" * 70 + "\n")

        # silenciar logs verbosos — apenas warnings aparecem
        optuna.logging.set_verbosity(optuna.logging.WARNING)

        def objective(trial):
            """Função objetivo para otimização do XGBoost."""

            params = {
                "objective": "reg:squarederror",
                "eval_metric": "mae",
                "random_state": self.random_state,
                "tree_method": "hist",
                # n_jobs=1 aqui pois cross_val_score já paralela os folds
                # e XGBoost com n_jobs=-1 dentro de CV causa contenção de threads
                "n_jobs": 1,                                  # ✏️ ALTERADO: -1 → 1

                # Parâmetros estruturais
                "n_estimators": trial.suggest_int("n_estimators", 300, 2000, step=100),
                "max_depth": trial.suggest_int("max_depth", 3, 10),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),

                # Sampling
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                "colsample_bylevel": trial.suggest_float("colsample_bylevel", 0.6, 1.0),

                # Regularização
                "gamma": trial.suggest_float("gamma", 0.0, 5.0),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),

                # ✏️ REMOVIDO: scale_pos_weight — parâmetro de classificação,
                # ignorado silenciosamente pelo XGBoost em regressão

                "max_delta_step": trial.suggest_int("max_delta_step", 0, 5),
            }

            model = xgb.XGBRegressor(**params)

            # ✏️ ALTERADO: passar trial para ativar o pruning por fold
            mean_score, std_score = self._calculate_cv_score(model, trial=trial)

            # penalty_weight agora é parâmetro configurável em vez de 0.1 fixo
            penalty = penalty_weight * std_score
            adjusted_score = mean_score - penalty

            trial.set_user_attr("mean_score", mean_score)
            trial.set_user_attr("std_score", std_score)
            trial.set_user_attr("mae", -mean_score)

            return adjusted_score

        study = self._create_optuna_study(
            study_name="xgboost_optimization",
            n_startup_trials=20
        )

        start_time = time.time()

        # n_jobs=1 intencional: paralelismo já está no nível do XGBoost e dos folds
        study.optimize(
            objective,
            n_trials=n_trials,
            timeout=timeout,
            n_jobs=1,
            show_progress_bar=self.verbose
        )

        training_time = time.time() - start_time

        best_params = study.best_trial.params.copy()
        best_params.update({
            "objective": "reg:squarederror",
            "eval_metric": "mae",
            "random_state": self.random_state,
            "tree_method": "hist",
            "n_jobs": -1   # modelo final pode usar todos os cores livremente
        })

        # Modelo final treinado com 100% dos dados de treino.
        # n_estimators foi otimizado em folds menores (~80% dos dados) —
        # comportamento esperado em CV, não é um bug.
        final_model = xgb.XGBRegressor(**best_params)
        final_model.fit(self.X_train, self.y_train)

        self._save_training_record(
            model_name="XGBoost",
            best_params=best_params,
            best_score=study.best_value,
            training_time=training_time,
            n_trials=n_trials,
            study=study,
            model=final_model
        )

        if self.verbose:
            self._print_training_results(
                model_name="XGBoost",
                study=study,
                best_params=best_params,
                training_time=training_time
            )

        if plot_results:
            self.plot_optimization_results(
                study, model_name="XGBoost", output_dir=output_dir_plots
            )

        return best_params, final_model, study    
    
    # ========================================================================
    # LIGHTGBM TRAINING
    # ========================================================================
    def train_lightgbm(self,
                    n_trials: int = 150,                   # ✏️ ALTERADO: 100 → 150
                    timeout: Optional[int] = 3600,
                    penalty_weight: float = 0.1,           # ✏️ NOVO: configurável 
                    plot_results: bool = True,
                    output_dir_plots: str = "plots/") -> Tuple[Dict, lgb.LGBMRegressor, optuna.Study]:
        """
        Treina LightGBM com otimização Optuna.

        Args:
            n_trials: Número de trials para otimização
            timeout: Timeout em segundos (None = sem limite)
            penalty_weight: Peso da penalidade de variância no score ajustado.
                            0.0 = ignora variância, 0.3 = prioriza estabilidade.
                            Manter consistente com outros modelos para comparações justas.
            plot_results: Se True, plota gráficos de otimização
            output_dir_plots: Diretório para salvar os gráficos de otimização

        Returns:
            Tuple contendo:
            - best_params: Dicionário com melhores hiperparâmetros
            - model: Modelo LightGBM treinado
            - study: Objeto study do Optuna
        """

        if self.verbose:
            print("=" * 70)
            print("💡 TREINAMENTO LIGHTGBM COM OPTUNA")
            print("=" * 70)
            print(f"🎯 Número de trials: {n_trials}")
            print(f"⏱️ Timeout: {timeout if timeout else 'Sem limite'} segundos")
            print("=" * 70 + "\n")

        # silenciar logs verbosos do Optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)

        def objective(trial):
            """Função objetivo para otimização do LightGBM."""

            # ✏️ ALTERADO: max_depth sorteado primeiro para limitar num_leaves.
            # LightGBM cresce leaf-wise: num_leaves > 2^max_depth é combinação
            # inválida que desperdiça o trial. Upper bound dinâmico evita isso.
            max_depth = trial.suggest_int("max_depth", 4, 12)
            max_leaves_for_depth = min(127, 2 ** max_depth)
            num_leaves = trial.suggest_int("num_leaves", 15, max_leaves_for_depth)

            params = {
                "objective": "regression",
                "metric": "mae",
                "verbosity": -1,
                "random_state": self.random_state,
                "n_jobs": 1,              # ✏️ ALTERADO: -1 → 1 durante CV para evitar
                                        # contenção de threads entre folds
                "force_col_wise": True,
                "boosting_type": "gbdt",

                # Parâmetros estruturais
                "n_estimators": trial.suggest_int("n_estimators", 300, 1500, step=100),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "num_leaves": num_leaves,  
                "max_depth": max_depth,    
                "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),

                # Regularização
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "subsample_freq": 1,      # fixo em 1: subsampling aplicado a cada iteração — comportamento padrão e estável
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
                "min_split_gain": trial.suggest_float("min_split_gain", 0.0, 0.5)
            }

            model = lgb.LGBMRegressor(**params)

            # ✏️ ALTERADO: passar trial para ativar pruning por fold
            mean_score, std_score = self._calculate_cv_score(model, trial=trial)

            # ✏️ ALTERADO: penalty_weight configurável em vez de 0.05 hardcoded
            penalty = penalty_weight * std_score
            adjusted_score = mean_score - penalty

            trial.set_user_attr("mean_score", mean_score)
            trial.set_user_attr("std_score", std_score)
            trial.set_user_attr("mae", -mean_score)

            return adjusted_score

        study = self._create_optuna_study(
            study_name="lightgbm_optimization",
            n_startup_trials=20
        )

        start_time = time.time()

        # n_jobs=1 intencional: paralelismo já está no nível dos folds e do LightGBM
        study.optimize(
            objective,
            n_trials=n_trials,
            timeout=timeout,
            n_jobs=1,
            show_progress_bar=self.verbose
        )

        training_time = time.time() - start_time

        best_params = study.best_trial.params.copy()
        best_params.update({
            "objective": "regression",
            "metric": "mae",
            "verbosity": -1,
            "random_state": self.random_state,
            "n_jobs": -1,              # modelo final usa todos os cores livremente
            "force_col_wise": True,
            "boosting_type": "gbdt"
        })

        # Modelo final treinado com 100% dos dados de treino.
        # n_estimators foi otimizado em folds menores — comportamento esperado em CV.
        final_model = lgb.LGBMRegressor(**best_params)
        final_model.fit(self.X_train, self.y_train)

        self._save_training_record(
            model_name="LightGBM",
            best_params=best_params,
            best_score=study.best_value,
            training_time=training_time,
            n_trials=n_trials,
            study=study,
            model=final_model
        )

        if self.verbose:
            self._print_training_results(
                model_name="LightGBM",
                study=study,
                best_params=best_params,
                training_time=training_time
            )

        if plot_results:
            self.plot_optimization_results(
                study, model_name="LightGBM", output_dir=output_dir_plots
            )

        return best_params, final_model, study
    
    # ========================================================================
    # RANDOM FOREST TRAINING
    # ========================================================================
    def train_randomforest(self,
                        n_trials: int = 150,                  # ✏️ ALTERADO: 100 → 150
                        timeout: Optional[int] = 3600,
                        penalty_weight: float = 0.1,          # ✏️ NOVO: configurável e consistente com outros modelos
                        plot_results: bool = True,
                        output_dir_plots: str = "plots/") -> Tuple[Dict, RandomForestRegressor, optuna.Study]:
        """
        Treina Random Forest com otimização Optuna.

        Args:
            n_trials: Número de trials para otimização
            timeout: Timeout em segundos (None = sem limite)
            penalty_weight: Peso da penalidade de variância no score ajustado.
                            Manter consistente com outros modelos para comparações justas.
            plot_results: Se True, plota gráficos de otimização
            output_dir_plots: Diretório para salvar os gráficos de otimização

        Returns:
            Tuple contendo:
            - best_params: Dicionário com melhores hiperparâmetros
            - model: Modelo Random Forest treinado
            - study: Objeto study do Optuna
        """

        if self.verbose:
            print("=" * 70)
            print("🌲 TREINAMENTO RANDOM FOREST COM OPTUNA")
            print("=" * 70)
            print(f"🎯 Número de trials: {n_trials}")
            print(f"⏱️ Timeout: {timeout if timeout else 'Sem limite'} segundos")
            print("=" * 70 + "\n")
        
        # silenciar logs verbosos — apenas warnings aparecem
        optuna.logging.set_verbosity(optuna.logging.WARNING)

        def objective(trial):
            """Função objetivo para otimização do Random Forest."""

            params = {
                "random_state": self.random_state,
                "n_jobs": 1,              # ✏️ ALTERADO: -1 → 1 durante CV para evitar contenção de threads entre folds
                "bootstrap": True,
                # ✏️ ALTERADO: oob_score=False durante otimização por dois motivos:
                # 1. Bootstrap OOB usa amostras aleatórias — viola ordem temporal do tscv
                # 2. Tem custo computacional real sem ser usado em nenhum lugar do código
                "oob_score": False,

                # Número de árvores
                "n_estimators": trial.suggest_int("n_estimators", 100, 1000, step=50),

                # Profundidade e estrutura
                "max_depth": trial.suggest_categorical("max_depth", [6, 10, 15, 20, None]),
                "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", 0.3, 0.5, 0.7]),

                # Controle de amostragem
                "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),

                # Bootstrap sampling
                "max_samples": trial.suggest_categorical("max_samples", [0.6, 0.7, 0.8, 0.9, None]),

                # ✏️ ALTERADO: removido "absolute_error" do espaço de busca.
                # RF com absolute_error usa ordenação por nó — 3-5x mais lento que
                # squared_error/friedman_mse sem ganho proporcional de qualidade
                # em targets com distribuição razoavelmente simétrica.
                # Se seu target tiver muitos outliers, considere reintroduzir.
                "criterion": trial.suggest_categorical("criterion", ["squared_error", "friedman_mse"]),

                # Complexidade
                "min_impurity_decrease": trial.suggest_float("min_impurity_decrease", 0.0, 0.01),

                # ✏️ ALTERADO: max_leaf_nodes removido do espaço de busca.
                # Com max_depth já presente, max_leaf_nodes cria redundância:
                # o mais restritivo dos dois domina silenciosamente, fazendo o
                # Optuna explorar combinações onde um parâmetro é irrelevante.
                # max_depth é o mecanismo primário de controle de complexidade aqui.

                "ccp_alpha": trial.suggest_float("ccp_alpha", 0.0, 0.01)
            }

            model = RandomForestRegressor(**params)

            # ✏️ ALTERADO: passar trial para ativar pruning por fold
            mean_score, std_score = self._calculate_cv_score(model, trial=trial)

            # ✏️ ALTERADO: penalty_weight configurável em vez de 0.05 hardcoded
            penalty = penalty_weight * std_score
            adjusted_score = mean_score - penalty

            trial.set_user_attr("mean_score", mean_score)
            trial.set_user_attr("std_score", std_score)
            trial.set_user_attr("mae", -mean_score)

            return adjusted_score

        study = self._create_optuna_study(
            study_name="randomforest_optimization",
            n_startup_trials=20
        )

        start_time = time.time()

        # n_jobs=1 intencional: RandomForest já paralela internamente,
        # e o loop de folds é sequencial por natureza temporal
        study.optimize(
            objective,
            n_trials=n_trials,
            timeout=timeout,
            n_jobs=1,
            show_progress_bar=self.verbose
        )

        training_time = time.time() - start_time

        best_params = study.best_trial.params.copy()
        best_params.update({
            "random_state": self.random_state,
            "n_jobs": -1,          # modelo final usa todos os cores livremente
            "bootstrap": True,
            # ✏️ ALTERADO: oob_score reativado APENAS no modelo final —
            # aqui não há CV, não há violação temporal, e o score pode
            # ser útil para diagnóstico posterior do modelo treinado
            "oob_score": True,
        })

        final_model = RandomForestRegressor(**best_params)
        final_model.fit(self.X_train, self.y_train)

        self._save_training_record(
            model_name="RandomForest",
            best_params=best_params,
            best_score=study.best_value,
            training_time=training_time,
            n_trials=n_trials,
            study=study,
            model=final_model
        )

        if self.verbose:
            self._print_training_results(
                model_name="RandomForest",
                study=study,
                best_params=best_params,
                training_time=training_time
            )

        if plot_results:
            self.plot_optimization_results(
                study, model_name="RandomForest", output_dir=output_dir_plots
            )

        return best_params, final_model, study

    # ========================================================================
    # ELASTICNET TRAINING
    # ========================================================================
    def train_elasticnet(self,
                        n_trials: int = 80,
                        timeout: Optional[int] = 3600,
                        penalty_weight: float = 0.1,            # ✏️ NOVO: configurável e consistente com outros modelos
                        plot_results: bool = True,
                        output_dir_plots: str = "plots/") -> Tuple[Dict, Pipeline, optuna.Study]:
                        # ✏️ ALTERADO: tipo de retorno corrigido — Pipeline, não mais ...StandardScaler
        """
        Treina ElasticNet com otimização Optuna.

        O modelo retornado é um Pipeline sklearn que já contém o StandardScaler
        internamente — não é necessário escalar os dados antes de predict().

        Args:
            n_trials: Número de trials para otimização
            timeout: Timeout em segundos (None = sem limite)
            penalty_weight: Peso da penalidade de variância no score ajustado.
                            Manter consistente com outros modelos para comparações justas.
            plot_results: Se True, plota gráficos de otimização
            output_dir_plots: Diretório para salvar os gráficos de otimização

        Returns:
            Tuple contendo:
            - best_params: Dicionário com melhores hiperparâmetros
            - model: Pipeline (StandardScaler + ElasticNet) treinado — usar diretamente
                    para predições com dados brutos, sem escalar manualmente
            - study: Objeto study do Optuna
        """   
        if self.verbose:
            print("=" * 70)
            print("📏 TREINAMENTO ELASTICNET COM OPTUNA")
            print("=" * 70)
            print(f"🎯 Número de trials: {n_trials}")
            print(f"⏱️ Timeout: {timeout if timeout else 'Sem limite'} segundos")
            print("⚠️ ATENÇÃO: ElasticNet trabalha com a normalização dos dados")
            print("=" * 70 + "\n")
        
        # silenciar logs verbosos — apenas warnings aparecem
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        
        def objective(trial):
            """Função objetivo para otimização do ElasticNet."""

            params = {
                "alpha": trial.suggest_float("alpha", 1e-5, 10.0, log=True),
                "l1_ratio": trial.suggest_float("l1_ratio", 0.0, 1.0),
                "max_iter": 10000,
                # ✏️ REMOVIDO: tol do espaço de busca — parâmetro de convergência
                # do solver, não de performance preditiva. Com max_iter=10000,
                # raramente é o fator limitante. Fixado no padrão do sklearn.
                "tol": 1e-4,
                "selection": trial.suggest_categorical("selection", ["cyclic", "random"]),
                "random_state": self.random_state
            }

            pipeline = Pipeline([
                ('scaler', StandardScaler()),
                ('model', ElasticNet(**params))
            ])

            # ✏️ ALTERADO: passar trial para ativar pruning por fold
            mean_score, std_score = self._calculate_cv_score(pipeline, trial=trial)

            # ✏️ ALTERADO: penalty_weight configurável em vez de 0.05 hardcoded
            penalty = penalty_weight * std_score
            adjusted_score = mean_score - penalty

            trial.set_user_attr("mean_score", mean_score)
            trial.set_user_attr("std_score", std_score)
            trial.set_user_attr("mae", -mean_score)

            l1_ratio = params['l1_ratio']
            if l1_ratio < 0.1:
                reg_type = "Ridge (L2)"
            elif l1_ratio > 0.9:
                reg_type = "Lasso (L1)"
            else:
                reg_type = f"ElasticNet ({l1_ratio:.0%}L1, {1-l1_ratio:.0%}L2)"
            trial.set_user_attr("regularization_type", reg_type)

            return adjusted_score

        # ✏️ ALTERADO: n_startup_trials reduzido para 10 — espaço de busca do
        # ElasticNet tem apenas 3 dimensões reais, não precisa de 20 trials
        # aleatórios para o TPE começar a convergir
        study = self._create_optuna_study(
            study_name="elasticnet_optimization",
            n_startup_trials=10                  # ✏️ ALTERADO: 20 → 10
        )

        start_time = time.time()

        # ✏️ ALTERADO: n_jobs=1 — com n_jobs=-1, trials paralelos compartilham
        # o mesmo objeto Pipeline/StandardScaler, causando race condition silenciosa
        # onde o scaler de um trial contamina o estado de outro
        study.optimize(
            objective,
            n_trials=n_trials,
            timeout=timeout,
            n_jobs=1,                            # ✏️ ALTERADO: -1 → 1
            show_progress_bar=self.verbose
        )

        training_time = time.time() - start_time

        best_params = study.best_trial.params.copy()

        final_model = Pipeline([
            ('scaler', StandardScaler()),
            ('model', ElasticNet(
                **best_params,
                max_iter=10000,
                tol=1e-4,                        # ✏️ consistente com o objetivo
                random_state=self.random_state
            ))
        ])

        final_model.fit(self.X_train, self.y_train)

        self._save_training_record(
            model_name="ElasticNet",
            best_params=best_params,
            best_score=study.best_value,
            training_time=training_time,
            n_trials=n_trials,
            study=study,
            model=final_model
        )

        model_inner = final_model.named_steps['model']
        n_features_nonzero = np.sum(model_inner.coef_ != 0)
        reg_type = study.best_trial.user_attrs.get('regularization_type', 'N/A')

        if self.verbose:
            self._print_training_results(
                model_name="ElasticNet",
                study=study,
                best_params=best_params,
                training_time=training_time
            )
            print(f"📊 Features selecionadas: {n_features_nonzero}/{len(self.X_train.columns)}")
            print(f"📊 Tipo de regularização: {reg_type}")
            print(f"🔁 Iterações para convergência: {model_inner.n_iter_}")
            print()

        if plot_results:
            self.plot_optimization_results(
                study, model_name="ElasticNet", output_dir=output_dir_plots
            )
            self._plot_elasticnet_coefficients(model_inner)

        return best_params, final_model, study   # ✏️ ALTERADO: scaler removido do retorno


    def _plot_elasticnet_coefficients(self, model: ElasticNet, top_n: int = 20):
        """Plota coeficientes do ElasticNet."""

        # Desembrulhar pipeline se necessário
        if hasattr(model, 'named_steps'):
            model_to_plot = model.named_steps['model']
        else:
            model_to_plot = model

        if not hasattr(model_to_plot, 'coef_'):
            print("⚠️ O modelo fornecido não possui coeficientes (não é um modelo linear).")
            return

        # ✏️ BUGFIX: usar model_to_plot.coef_ em todo lugar após o desembrulho.
        # Antes usava model.coef_ — se model fosse um Pipeline, isso quebraria
        # silenciosamente pois Pipeline não tem atributo coef_ diretamente.
        coef_df = pd.DataFrame({
            'feature': self.X_train.columns,
            'coefficient': model_to_plot.coef_,          # ✏️ CORRIGIDO
            'abs_coefficient': np.abs(model_to_plot.coef_)  # ✏️ CORRIGIDO
        }).sort_values('abs_coefficient', ascending=False)

        coef_nonzero = coef_df[coef_df['coefficient'] != 0].head(top_n)

        if len(coef_nonzero) == 0:
            print("⚠️ Todos os coeficientes foram zerados pela regularização")
            return

        plt.figure(figsize=(12, max(6, len(coef_nonzero) * 0.3)))

        colors = ['green' if c > 0 else 'red' for c in coef_nonzero['coefficient']]

        plt.barh(coef_nonzero['feature'], coef_nonzero['coefficient'], color=colors, alpha=0.7)
        plt.xlabel('Coeficiente')
        plt.ylabel('Feature')
        plt.title(f'ElasticNet - Top {len(coef_nonzero)} Coeficientes Mais Importantes')
        plt.axvline(x=0, color='black', linestyle='--', linewidth=0.8)
        plt.grid(True, alpha=0.3, axis='x')
        plt.tight_layout()
        plt.show()

        # ✏️ CORRIGIDO: usar model_to_plot.coef_ para consistência
        print(f"✅ Total de features com coef ≠ 0: {np.sum(model_to_plot.coef_ != 0)}/{len(model_to_plot.coef_)}")
    
    # ========================================================================
    # TREINAMENTO DE TODOS OS MODELOS
    # ========================================================================
    def train_all_models(self,
                        n_trials_dict: Optional[Dict[str, int]] = None,
                        timeout: Optional[int] = None,
                        penalty_weight: float = 0.1,       # ✏️ NOVO: repassado a todos os modelos
                        plot_individual: bool = False) -> Dict[str, Tuple]:
        """
        Treina todos os modelos disponíveis sequencialmente.

        Args:
            n_trials_dict: Dicionário com número de trials por modelo.
                        Ex: {'xgboost': 150, 'lightgbm': 150,
                                'randomforest': 150, 'elasticnet': 80}
            timeout: Timeout por modelo em segundos (None = sem limite)
            penalty_weight: Peso da penalidade de variância, repassado a todos
                            os modelos para garantir comparações justas.
            plot_individual: Se True, plota gráfico de cada modelo individualmente

        Returns:
            Dicionário com resultados de todos os modelos.
            Chaves: 'XGBoost', 'LightGBM', 'RandomForest', 'ElasticNet'
        """

        # ✏️ ALTERADO: valores padrão atualizados para refletir correções anteriores
        if n_trials_dict is None:
            n_trials_dict = {
                'xgboost':      150,   # ✏️ ALTERADO: 100 → 150
                'lightgbm':     150,   # ✏️ ALTERADO: 100 → 150
                'randomforest': 150,   # ✏️ ALTERADO: 80  → 150
                'elasticnet':    80    # mantido: espaço de busca menor
            }

        results = {}

        print("\n" + "=" * 70)
        print("🚀 INICIANDO TREINAMENTO DE TODOS OS MODELOS")
        print("=" * 70)
        print(f"Modelos a treinar: {list(n_trials_dict.keys())}")
        print(f"Total de trials:   {sum(n_trials_dict.values())}")
        print(f"Penalty weight:    {penalty_weight}")
        print("=" * 70 + "\n")

        start_total = time.time()

        # XGBoost
        if 'xgboost' in n_trials_dict:
            try:
                params, model, study = self.train_xgboost(
                    n_trials=n_trials_dict['xgboost'],
                    timeout=timeout,
                    penalty_weight=penalty_weight,          # ✏️ NOVO
                    plot_results=plot_individual
                )
                results['XGBoost'] = (params, model, study)
            except Exception as e:
                print(f"❌ Erro ao treinar XGBoost: {e}")
                traceback.print_exc()                       # ✏️ NOVO: stack trace completo

        # LightGBM
        if 'lightgbm' in n_trials_dict:
            try:
                params, model, study = self.train_lightgbm(
                    n_trials=n_trials_dict['lightgbm'],
                    timeout=timeout,
                    penalty_weight=penalty_weight,          # ✏️ NOVO
                    plot_results=plot_individual
                )
                results['LightGBM'] = (params, model, study)
            except Exception as e:
                print(f"❌ Erro ao treinar LightGBM: {e}")
                traceback.print_exc()                       # ✏️ NOVO

        # Random Forest
        if 'randomforest' in n_trials_dict:
            try:
                params, model, study = self.train_randomforest(
                    n_trials=n_trials_dict['randomforest'],
                    timeout=timeout,
                    penalty_weight=penalty_weight,          # ✏️ NOVO
                    plot_results=plot_individual
                )
                results['RandomForest'] = (params, model, study)
            except Exception as e:
                print(f"❌ Erro ao treinar Random Forest: {e}")
                traceback.print_exc()                       # ✏️ NOVO

        # ElasticNet
        if 'elasticnet' in n_trials_dict:
            try:
                params, model, study = self.train_elasticnet(
                    n_trials=n_trials_dict['elasticnet'],
                    timeout=timeout,
                    penalty_weight=penalty_weight,          # ✏️ NOVO
                    plot_results=plot_individual
                )
                results['ElasticNet'] = (params, model, study)
            except Exception as e:
                print(f"❌ Erro ao treinar ElasticNet: {e}")
                traceback.print_exc()                       # ✏️ NOVO

        total_time = time.time() - start_total

        print("\n" + "=" * 70)
        print("✅ TREINAMENTO DE TODOS OS MODELOS CONCLUÍDO")
        print("=" * 70)
        print(f"⏱️ Tempo total: {total_time/60:.2f} minutos")
        print(f"📊 Modelos treinados: {len(results)}/{len(n_trials_dict)}")
        print("=" * 70 + "\n")

        # ✏️ NOVO: guarda antes de comparar — evita erro se todos falharem
        if results:
            self.compare_all_models()
        else:
            print("⚠️ Nenhum modelo foi treinado com sucesso — compare_all_models ignorado.")

        return results
    
    # ========================================================================
    # MÉTODO DE DIAGNÓSTICO
    # ========================================================================
    def diagnose_model(self,
                    model: Any,
                    X_test: pd.DataFrame,
                    y_test: pd.Series,
                    model_name: str = "Modelo",
                    error_threshold: float = 0.5) -> Dict:   # ✏️ NOVO: threshold configurável
        """
        Diagnóstico completo de problemas no modelo.

        Args:
            model: Modelo treinado (Pipeline ou modelo nativo)
            X_test: Features de teste
            y_test: Target de teste
            model_name: Nome do modelo
            error_threshold: Threshold para reportar % de erros acima desse valor.
                            Deve ser definido com base na escala do seu target.

        Returns:
            Dicionário com métricas e diagnósticos
        """
        print("\n" + "=" * 80)
        print(f"🔍 DIAGNÓSTICO COMPLETO - {model_name}")
        print("=" * 80)

        y_pred_train = model.predict(self.X_train)
        y_pred_test  = model.predict(X_test)

        # Métricas base
        mae_train  = mean_absolute_error(self.y_train, y_pred_train)
        mae_test   = mean_absolute_error(y_test, y_pred_test)
        rmse_train = np.sqrt(mean_squared_error(self.y_train, y_pred_train))
        rmse_test  = np.sqrt(mean_squared_error(y_test, y_pred_test))
        r2_train   = r2_score(self.y_train, y_pred_train)
        r2_test    = r2_score(y_test, y_pred_test)

        # ✏️ NOVO: MAPE — métrica adimensional, útil para comparar entre problemas
        def safe_mape(y_true, y_pred):
            mask = y_true != 0
            return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100

        mape_train = safe_mape(np.array(self.y_train), y_pred_train)
        mape_test  = safe_mape(np.array(y_test), y_pred_test)

        mae_gap  = (mae_test  - mae_train)  / mae_train  * 100
        rmse_gap = (rmse_test - rmse_train) / rmse_train * 100

        print(f"\n{'📊 Métrica':<15} {'Train':>15} {'Test':>15} {'Gap':>15}")
        print("-" * 80)
        print(f"{'MAE':<15} {mae_train:>15.4f} {mae_test:>15.4f} {mae_gap:>14.2f}%")
        print(f"{'RMSE':<15} {rmse_train:>15.4f} {rmse_test:>15.4f} {rmse_gap:>14.2f}%")
        print(f"{'MAPE':<15} {mape_train:>14.2f}% {mape_test:>14.2f}% {'-':>15}")  # ✏️ NOVO
        print(f"{'R²':<15} {r2_train:>15.4f} {r2_test:>15.4f} {'-':>15}")
        print("-" * 80)

        # ✏️ NOVO: interpretação automática do gap
        if mae_gap > 20:
            print("⚠️  Gap MAE > 20%: sinal de overfitting — modelo memoriza treino")
        elif mae_gap < -5:
            print("⚠️  Gap MAE negativo: modelo performa melhor no teste — verificar distribuição")
        else:
            print("✅  Gap MAE dentro do esperado")

        # Análise de erros
        errors_train = np.abs(self.y_train - y_pred_train)
        errors_test  = np.abs(y_test - y_pred_test)

        print("\n📊 ANÁLISE DE ERROS")
        print(f"Erro médio Train:   {errors_train.mean():.4f}")
        print(f"Erro médio Test:    {errors_test.mean():.4f}")
        print(f"Erro máximo Train:  {errors_train.max():.4f}")
        print(f"Erro máximo Test:   {errors_test.max():.4f}")
        # ✏️ ALTERADO: threshold configurável em vez de 0.5 hardcoded
        print(f"% erros > {error_threshold} (Train): "
            f"{(errors_train > error_threshold).sum() / len(errors_train) * 100:.1f}%")
        print(f"% erros > {error_threshold} (Test):  "
            f"{(errors_test > error_threshold).sum() / len(errors_test) * 100:.1f}%")

        # Distribuição do target
        print("\n📊 DISTRIBUIÇÃO DO TARGET")
        print(f"Train - Mean: {self.y_train.mean():.4f}, Std: {self.y_train.std():.4f}, "
            f"Range: [{self.y_train.min():.2f}, {self.y_train.max():.2f}]")
        print(f"Test  - Mean: {y_test.mean():.4f}, Std: {y_test.std():.4f}, "
            f"Range: [{y_test.min():.2f}, {y_test.max():.2f}]")

        ks_stat, ks_pvalue = ks_2samp(self.y_train, y_test)
        print(f"\n🧪 Teste KS (Treino vs Teste): p-value = {ks_pvalue:.4f}")
        if ks_pvalue < 0.05:
            print("⚠️  ALERTA: Distribuições de treino e teste são diferentes!")
        else:
            print("✅  Distribuições são estatisticamente similares")

        # Data leakage
        print("\n🚨 VERIFICAÇÃO DE DATA LEAKAGE")
        # Nota: correlação de Pearson detecta apenas relações lineares.
        # Modelos de árvore podem explorar dependências não-lineares que
        # esta verificação não captura — use como triagem, não como garantia.
        suspicious = [
            (col, self.X_train[col].corr(self.y_train))
            for col in self.X_train.columns
            if abs(self.X_train[col].corr(self.y_train)) > 0.95
        ]
        if suspicious:
            for col, corr in suspicious:
                print(f"  ⚠️  {col}: correlação extrema = {corr:.4f}")
        else:
            print("  ✅  Nenhuma feature com correlação linear extrema detectada")

        # Feature importance
        print("\n📊 IMPORTÂNCIA DAS FEATURES")
        inner_model = model.named_steps['model'] if hasattr(model, 'named_steps') else model
        importances = None
        if hasattr(inner_model, 'feature_importances_'):
            importances = inner_model.feature_importances_
        elif hasattr(inner_model, 'coef_'):
            importances = np.abs(inner_model.coef_)

        if importances is not None:
            feat_imp = (pd.Series(importances, index=self.X_train.columns)
                        .sort_values(ascending=False)
                        .head(10))
            for feat, val in feat_imp.items():
                print(f"  {feat:<30} {val:.4f}")

        # Gráficos
        self._plot_diagnostic_charts(
            self.y_train, y_pred_train,
            y_test, y_pred_test,
            errors_train, errors_test,
            model_name
        )

        diagnostic_result = {
            'mae_train': mae_train,
            'mae_test': mae_test,
            'rmse_train': rmse_train,
            'rmse_test': rmse_test,
            'mape_train': mape_train,                  
            'mape_test': mape_test,                       
            'r2_train': r2_train,
            'r2_test': r2_test,
            'mae_gap_percent': mae_gap,
            'rmse_gap_percent': rmse_gap,
            'suspicious_features': suspicious,
            'ks_test_pvalue': ks_pvalue
        }

        self.diagnostics_history[model_name] = diagnostic_result
        return diagnostic_result


    def _plot_diagnostic_charts(self, y_train, y_pred_train, y_test, y_pred_test,
                                errors_train, errors_test, model_name):

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle(f'Diagnóstico — {model_name}', fontsize=14, fontweight='bold')

        # Real vs Predito (Train)
        axes[0, 0].scatter(y_train, y_pred_train, alpha=0.5, s=10)
        min_val = min(y_train.min(), y_pred_train.min())
        max_val = max(y_train.max(), y_pred_train.max())
        axes[0, 0].plot([min_val, max_val], [min_val, max_val], 'r--', lw=2)
        axes[0, 0].set_xlabel('Real')
        axes[0, 0].set_ylabel('Predito')
        axes[0, 0].set_title('Train — Real vs Predito')
        axes[0, 0].grid(True, alpha=0.3)

        # Real vs Predito (Test)
        axes[0, 1].scatter(y_test, y_pred_test, alpha=0.5, s=10, color='orange')
        min_val = min(y_test.min(), y_pred_test.min())
        max_val = max(y_test.max(), y_pred_test.max())
        axes[0, 1].plot([min_val, max_val], [min_val, max_val], 'r--', lw=2)
        axes[0, 1].set_xlabel('Real')
        axes[0, 1].set_ylabel('Predito')
        axes[0, 1].set_title('Test — Real vs Predito')
        axes[0, 1].grid(True, alpha=0.3)

        # Distribuição de erros
        axes[1, 0].hist(errors_train, bins=50, alpha=0.6, label='Train', color='blue')
        axes[1, 0].hist(errors_test,  bins=50, alpha=0.6, label='Test',  color='red')
        axes[1, 0].set_xlabel('Erro Absoluto')
        axes[1, 0].set_ylabel('Frequência')
        axes[1, 0].set_title('Distribuição dos Erros')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)

        # ✏️ ALTERADO: índice normalizado [0,1] para comparação honesta entre
        # train e test que têm tamanhos diferentes. Antes, ambos eram plotados
        # com índice absoluto, dando impressão falsa de mesma escala temporal.
        x_train_norm = np.linspace(0, 1, len(errors_train))
        x_test_norm  = np.linspace(0, 1, len(errors_test))
        axes[1, 1].plot(x_train_norm, errors_train, alpha=0.6,
                        label='Train', linewidth=0.8, color='blue')
        axes[1, 1].plot(x_test_norm,  errors_test,  alpha=0.6,
                        label='Test',  linewidth=0.8, color='red')
        axes[1, 1].set_xlabel('Proporção da amostra (0 = início, 1 = fim)')
        axes[1, 1].set_ylabel('Erro Absoluto')
        axes[1, 1].set_title('Erros ao Longo das Amostras (normalizado)')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()
    
    # ========================================================================
    # VISUALIZAÇÃO E ANÁLISE
    # ========================================================================
    def _print_training_results(self,
                                model_name: str,
                                study: optuna.Study,
                                best_params: Dict,
                                training_time: float):
        """Imprime resultados do treinamento."""

        print("\n" + "=" * 70)
        print(f"✅ RESULTADOS - {model_name.upper()}")
        print("=" * 70)

        n_complete = len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])
        n_pruned   = len([t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED])

        print(f"\n⏱️ Tempo de treinamento: {training_time/60:.2f} minutos")
        print(f"🎯 Trials completados:  {n_complete}")
        print(f"✂️ Trials podados:      {n_pruned}")

        # ✏️ ALTERADO: usar user_attr "mae" que é o MAE puro, sem a penalidade de variância.
        # study.best_value é o score ajustado (mae + penalty) — exibi-lo como MAE era enganoso.
        best_mae_pure = study.best_trial.user_attrs.get("mae", -study.best_value)
        print(f"\n📊 Melhor score ajustado: {study.best_value:.4f}")
        print(f"📊 MAE equivalente (puro): {best_mae_pure:.4f}")

        print("\n🎯 MELHORES HIPERPARÂMETROS:")
        print("-" * 70)

        config_params = {'objective', 'eval_metric', 'random_state', 'tree_method',
                        'n_jobs', 'verbosity', 'force_col_wise', 'boosting_type',
                        'metric', 'max_iter', 'tol'}

        for param, value in sorted(best_params.items()):
            if param not in config_params:
                if isinstance(value, float):
                    fmt = f"{value:.2e}" if value < 0.01 else f"{value:.4f}"
                else:
                    fmt = str(value)
                print(f"  • {param:<25} {fmt}")

        print("\n📈 IMPORTÂNCIA DOS HIPERPARÂMETROS (Top 5):")
        print("-" * 70)
        try:
            param_importance = optuna.importance.get_param_importances(study)
            for i, (param, importance) in enumerate(
                sorted(param_importance.items(), key=lambda x: x[1], reverse=True)[:5], 1
            ):
                print(f"  {i}. {param:<25} {importance:.4f}")
        except Exception:                          # ✏️ ALTERADO: except nu → except Exception
            print("  (Necessário ≥2 trials completos)")

        print("=" * 70 + "\n")

    def plot_optimization_results(self,
                                study: optuna.Study,
                                model_name: str = "Model",
                                save_plots: bool = True,
                                output_dir: str = "optimization_plots"):
        """Plota resultados da otimização Optuna em layout 2x2."""

        if save_plots:
            Path(output_dir).mkdir(exist_ok=True)

        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle(f'Otimização {model_name} — Análise Completa',
                    fontsize=16, fontweight='bold')

        trials = study.trials
        trial_numbers = [t.number for t in trials if t.state == optuna.trial.TrialState.COMPLETE]
        trial_values  = [-t.value  for t in trials if t.state == optuna.trial.TrialState.COMPLETE]

        # 1. Histórico de otimização
        ax1 = axes[0, 0]
        if trial_values:
            ax1.plot(trial_numbers, trial_values, 'o-', alpha=0.6,
                    label='Trial MAE', markersize=4)
            ax1.plot(trial_numbers, np.minimum.accumulate(trial_values),
                    'r-', linewidth=2, label='Best MAE')
            ax1.set_xlabel('Trial Number', fontsize=11)
            ax1.set_ylabel('MAE', fontsize=11)
            ax1.set_title('Histórico de Otimização', fontsize=12, fontweight='bold')
            ax1.legend()
            ax1.grid(True, alpha=0.3)

        # 2. Importância dos parâmetros
        ax2 = axes[0, 1]
        try:
            param_importance = optuna.importance.get_param_importances(study)
            params      = list(param_importance.keys())[:8]
            importances = [param_importance[p] for p in params]
            colors = plt.cm.viridis(np.linspace(0, 1, len(params)))
            bars = ax2.barh(params, importances, color=colors)
            ax2.set_xlabel('Importância', fontsize=11)
            ax2.set_title('Importância dos Hiperparâmetros', fontsize=12, fontweight='bold')
            ax2.invert_yaxis()
            for bar, imp in zip(bars, importances):
                ax2.text(bar.get_width(), bar.get_y() + bar.get_height() / 2,
                        f'{imp:.3f}', va='center', ha='left', fontsize=9)
        except Exception:                          # ✏️ ALTERADO: except nu → except Exception
            ax2.text(0.5, 0.5, 'Dados insuficientes\n(≥2 trials necessários)',
                    ha='center', va='center', transform=ax2.transAxes, fontsize=12)
            ax2.set_title('Importância dos Hiperparâmetros', fontsize=12, fontweight='bold')

        # 3. Distribuição de scores
        ax3 = axes[1, 0]
        if trial_values:
            n_bins = min(30, max(10, len(trial_values) // 3))
            ax3.hist(trial_values, bins=n_bins, alpha=0.7, color='skyblue', edgecolor='black')
            ax3.axvline(min(trial_values), color='red', linestyle='--', linewidth=2,
                        label=f'Melhor: {min(trial_values):.4f}')
            ax3.axvline(np.median(trial_values), color='orange', linestyle='--', linewidth=2,
                        label=f'Mediana: {np.median(trial_values):.4f}')
            ax3.set_xlabel('MAE', fontsize=11)
            ax3.set_ylabel('Frequência', fontsize=11)
            ax3.set_title('Distribuição dos Scores (MAE)', fontsize=12, fontweight='bold')
            ax3.legend()
            ax3.grid(True, alpha=0.3, axis='y')

        # 4. Estatísticas resumidas
        ax4 = axes[1, 1]
        ax4.axis('off')
        if trial_values:
            best_mae   = min(trial_values)
            worst_mae  = max(trial_values)
            mean_mae   = float(np.mean(trial_values))
            median_mae = float(np.median(trial_values))
            std_mae    = float(np.std(trial_values))
            improvement = (worst_mae - best_mae) / worst_mae * 100 if worst_mae > 0 else 0.0
            top_10_count = len([v for v in trial_values
                                if v <= np.percentile(trial_values, 10)])
            n_complete = len([t for t in trials if t.state == optuna.trial.TrialState.COMPLETE])
            n_pruned   = len([t for t in trials if t.state == optuna.trial.TrialState.PRUNED])

            stats_text = (
                f"📊 ESTATÍSTICAS DA OTIMIZAÇÃO\n"
                f"{'='*38}\n\n"
                f"Trials Completados:  {n_complete}\n"
                f"Trials Podados:      {n_pruned}\n\n"
                f"Melhor MAE:          {best_mae:.6f}\n"
                f"Pior MAE:            {worst_mae:.6f}\n"
                f"MAE Médio:           {mean_mae:.6f}\n"
                f"MAE Mediano:         {median_mae:.6f}\n"
                f"Desvio Padrão:       {std_mae:.6f}\n\n"
                f"Melhoria:            {improvement:.2f}%\n"
                f"Trials no Top 10%:   {top_10_count}"
            )
            ax4.text(0.05, 0.95, stats_text, transform=ax4.transAxes,
                    fontsize=9, verticalalignment='top', fontfamily='monospace',  # ✏️ fontsize 10→9
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))

        plt.tight_layout()

        if save_plots:
            plot_path = Path(output_dir) / f"{model_name.lower()}_optimization.png"
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            print(f"✅ Plot salvo em: {plot_path}")

        plt.show()
    
    def compare_all_models(self):
        """Compara todos os modelos usando diagnósticos salvos."""
        if not self.diagnostics_history:
            print("⚠️ Nenhum modelo diagnosticado ainda. Execute diagnose_model() primeiro.")
            return

        data_for_df = []
        for model_name, diagnostic in self.diagnostics_history.items():
            row = {'model_name': model_name}
            row.update(diagnostic)
            data_for_df.append(row)

        df = pd.DataFrame(data_for_df)

        if self.training_history:
            training_df = pd.DataFrame(self.training_history)
            df = df.merge(
                training_df[['model_name', 'training_time_minutes', 'n_trials', 'best_cv_mae']],
                on='model_name', how='left'
            )
        else:
            df['training_time_minutes'] = np.nan
            df['n_trials']              = np.nan
            df['best_cv_mae']           = np.nan

        df = df.sort_values('mae_test', ascending=True).reset_index(drop=True)

        print("\n" + "=" * 120)
        print(f"{'🏆 RANKING FINAL: PERFORMANCE NO CONJUNTO DE TESTE':^120}")
        print("=" * 120)

        # ✏️ ALTERADO: MAPE adicionado na tabela principal
        print(f"\n{'Pos':<5} {'Modelo':<15} {'MAE Test':<12} {'MAPE Test':<12} "
            f"{'Gap %':<10} {'RMSE Test':<12} {'R² Test':<10} {'KS p-val':<10} {'Status':<20}")
        print("-" * 120)

        for idx, row in df.iterrows():
            status = []
            status_emoji = "✅"

            if row['mae_gap_percent'] > 50:
                status.append("Overfit Severo");  status_emoji = "🚨"
            elif row['mae_gap_percent'] > 30:
                status.append("Overfit Alto");    status_emoji = "❌"
            elif row['mae_gap_percent'] > 15:
                status.append("Overfit Moderado"); status_emoji = "⚠️"
            else:
                status.append("OK")

            if row['ks_test_pvalue'] < 0.01:
                status.append("Drift Severo");    status_emoji = "🚨"
            elif row['ks_test_pvalue'] < 0.05:
                status.append("Drift Detectado")
                if status_emoji == "✅": status_emoji = "⚠️"

            n_suspicious = len(row['suspicious_features']) if isinstance(row['suspicious_features'], list) else 0
            if n_suspicious > 0:
                status.append(f"{n_suspicious} Feature(s) Suspeita(s)")
                if status_emoji == "✅": status_emoji = "⚠️"

            if row['r2_test'] < 0.3:
                status.append("R² Baixo")
                if status_emoji == "✅": status_emoji = "⚠️"

            status_str = " | ".join(status) if len(status) > 1 else status[0]

            # ✏️ ALTERADO: MAPE na linha da tabela
            mape_str = f"{row['mape_test']:.2f}%" if 'mape_test' in row and pd.notna(row['mape_test']) else "N/A"
            print(f"{idx+1:<5} {row['model_name']:<15} {row['mae_test']:<12.6f} "
                f"{mape_str:<12} {row['mae_gap_percent']:>8.2f}%  "
                f"{row['rmse_test']:<12.6f} {row['r2_test']:<10.4f} "
                f"{row['ks_test_pvalue']:<10.4f} {status_emoji} {status_str:<18}")

        print("-" * 120)

        best = df.iloc[0]
        print(f"\n{'🥇 MELHOR MODELO':^120}")
        print("-" * 120)
        print(f"Modelo:              {best['model_name']}")
        print(f"MAE (Test):          {best['mae_test']:.6f}")
        print(f"RMSE (Test):         {best['rmse_test']:.6f}")
        print(f"R² (Test):           {best['r2_test']:.4f}")
        if 'mape_test' in best and pd.notna(best['mape_test']):
            print(f"MAPE (Test):         {best['mape_test']:.2f}%")  # ✏️ NOVO
        print(f"Gap MAE:             {best['mae_gap_percent']:.2f}%")
        print(f"Gap RMSE:            {best['rmse_gap_percent']:.2f}%")
        print(f"KS Test p-value:     {best['ks_test_pvalue']:.4f}")
        if 'training_time_minutes' in best and pd.notna(best['training_time_minutes']):
            print(f"Tempo de treino:     {best['training_time_minutes']:.2f} minutos")
        if 'best_cv_mae' in best and pd.notna(best['best_cv_mae']):
            print(f"MAE (CV):            {best['best_cv_mae']:.6f}")

        print(f"\n{'⚠️ ANÁLISE DE PROBLEMAS':^120}")
        print("-" * 120)

        overfit_models = df[df['mae_gap_percent'] > 15]
        if not overfit_models.empty:
            print(f"\n🔴 Modelos com Overfitting (Gap > 15%):")
            for _, row in overfit_models.iterrows():
                print(f"   • {row['model_name']:<15} Gap: {row['mae_gap_percent']:>6.2f}%")
        else:
            print("\n✅ Nenhum modelo com overfitting significativo")

        drift_models = df[df['ks_test_pvalue'] < 0.05]
        if not drift_models.empty:
            print(f"\n🔴 Modelos com Data Drift (p-value < 0.05):")
            for _, row in drift_models.iterrows():
                print(f"   • {row['model_name']:<15} p-value: {row['ks_test_pvalue']:.4f}")
        else:
            print("\n✅ Nenhum modelo com data drift detectado")

        models_with_leakage = df[
            df['suspicious_features'].apply(lambda x: len(x) if isinstance(x, list) else 0) > 0
        ]
        if not models_with_leakage.empty:
            print(f"\n🔴 Modelos com Features Suspeitas de Leakage:")
            for _, row in models_with_leakage.iterrows():
                n_sus = len(row['suspicious_features'])
                print(f"   • {row['model_name']:<15} {n_sus} feature(s) com correlação > 0.95")
                for feat, corr in row['suspicious_features'][:3]:
                    print(f"       - {feat}: {corr:.4f}")
        else:
            print("\n✅ Nenhuma feature suspeita de leakage detectada")

        print("=" * 120 + "\n")

        self._plot_model_comparison(df)

    def _plot_model_comparison(self, df: pd.DataFrame):
        """
        Visualização comparativa unificada dos modelos.
        ✏️ Substituiu _plot_model_comparison e _plot_model_comparison_v2.
        Layout reorganizado: 2 figuras de 2x2 (máx 2 gráficos por linha).
        """
        models = df['model_name'].values
        x_pos  = np.arange(len(models))
        width  = 0.35

        # ─────────────────────────────────────────────
        # FIGURA 1: Métricas de performance
        # ─────────────────────────────────────────────
        fig1, axes1 = plt.subplots(2, 2, figsize=(16, 12))
        fig1.suptitle('🏆 Comparação de Modelos — Performance',
                    fontsize=16, fontweight='bold')

        # 1. MAE Train vs Test
        ax = axes1[0, 0]
        b1 = ax.bar(x_pos - width/2, df['mae_train'], width,
                    label='Train', color='#3498db', alpha=0.8)
        b2 = ax.bar(x_pos + width/2, df['mae_test'],  width,
                    label='Test',  color='#e74c3c', alpha=0.8)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(models, rotation=45, ha='right', fontsize=9)
        ax.set_ylabel('MAE', fontsize=10)
        ax.set_title('MAE: Treino vs Teste', fontsize=12, fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3, axis='y')
        for bar in b2:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h,
                    f'{h:.3f}', ha='center', va='bottom', fontsize=8)

        # 2. RMSE Train vs Test
        ax = axes1[0, 1]
        b1 = ax.bar(x_pos - width/2, df['rmse_train'], width,
                    label='Train', color='#9b59b6', alpha=0.8)
        b2 = ax.bar(x_pos + width/2, df['rmse_test'],  width,
                    label='Test',  color='#e67e22', alpha=0.8)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(models, rotation=45, ha='right', fontsize=9)
        ax.set_ylabel('RMSE', fontsize=10)
        ax.set_title('RMSE: Treino vs Teste', fontsize=12, fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3, axis='y')

        # 3. R² Train vs Test
        ax = axes1[1, 0]
        ax.plot(models, df['r2_train'], marker='o', linewidth=2,
                markersize=8, label='Train', color='#3498db')
        ax.plot(models, df['r2_test'],  marker='s', linewidth=2,
                markersize=8, label='Test',  color='#e74c3c')
        ax.set_xticklabels(models, rotation=45, ha='right', fontsize=9)
        ax.set_ylabel('R²', fontsize=10)
        ax.set_ylim([max(0, df['r2_test'].min() - 0.1),
                    min(1.0, df['r2_test'].max() + 0.05)])
        ax.set_title('R² Score (Train vs Test)', fontsize=12, fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

        # 4. Mapa de calor — métricas normalizadas
        ax = axes1[1, 1]
        metrics = ['mae_test', 'rmse_test', 'mae_gap_percent', 'r2_test']
        metrics_available = [m for m in metrics if m in df.columns]

        if metrics_available:
            df_norm = df[['model_name'] + metrics_available].copy()
            for col in metrics_available:
                rng = df[col].max() - df[col].min()
                if col == 'r2_test':
                    # ✏️ R² maior é melhor — não inverter
                    df_norm[col] = (df[col] - df[col].min()) / rng if rng > 0 else 0.5
                else:
                    # ✏️ BUGFIX: guarda contra divisão por zero quando todos os valores são iguais
                    df_norm[col] = 1 - ((df[col] - df[col].min()) / rng) if rng > 0 else 0.5

            heatmap_data = df_norm[metrics_available].values.T
            im = ax.imshow(heatmap_data, cmap='RdYlGn', aspect='auto', vmin=0, vmax=1)
            ax.set_xticks(np.arange(len(models)))
            ax.set_yticks(np.arange(len(metrics_available)))
            ax.set_xticklabels(models, rotation=45, ha='right', fontsize=9)
            metric_labels = {'mae_test': 'MAE Test', 'rmse_test': 'RMSE Test',
                            'mae_gap_percent': 'Gap MAE %', 'r2_test': 'R² Test'}
            ax.set_yticklabels([metric_labels.get(m, m) for m in metrics_available], fontsize=9)
            ax.set_title('Mapa de Performance\n(Verde=Melhor, Vermelho=Pior)',
                        fontsize=12, fontweight='bold')
            for i in range(len(metrics_available)):
                for j in range(len(models)):
                    val = heatmap_data[i, j]
                    ax.text(j, i, f'{val:.2f}', ha='center', va='center',
                            color='white' if val < 0.5 else 'black', fontsize=8)
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04).set_label('Score Norm.', fontsize=9)

        fig1.tight_layout()
        plt.show()

        # ─────────────────────────────────────────────
        # FIGURA 2: Diagnóstico e ranking
        # ─────────────────────────────────────────────
        fig2, axes2 = plt.subplots(2, 2, figsize=(16, 12))
        fig2.suptitle('🏆 Comparação de Modelos — Diagnóstico e Ranking',
                    fontsize=16, fontweight='bold')

        # 5. Gap de overfitting
        ax = axes2[0, 0]
        colors_gap = ['#2ecc71' if g < 10 else '#f39c12' if g < 30 else '#e74c3c'
                    for g in df['mae_gap_percent']]
        bars = ax.bar(models, df['mae_gap_percent'], color=colors_gap,
                    alpha=0.8, edgecolor='black')
        ax.axhline(10, color='green', linestyle='--', alpha=0.6,
                linewidth=1.5, label='Ótimo (10%)')
        ax.axhline(30, color='red',   linestyle='--', alpha=0.6,
                linewidth=1.5, label='Crítico (30%)')
        ax.set_xticklabels(models, rotation=45, ha='right', fontsize=9)
        ax.set_ylabel('Gap (%)', fontsize=10)
        ax.set_title('Gap de MAE — Indicador de Overfitting', fontsize=12, fontweight='bold')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3, axis='y')
        for bar, gap in zip(bars, df['mae_gap_percent']):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    f'{gap:.1f}%', ha='center', va='bottom', fontsize=8, fontweight='bold')

        # 6. KS Test p-value
        ax = axes2[0, 1]
        colors_ks = ['#2ecc71' if p >= 0.05 else '#f39c12' if p >= 0.01 else '#e74c3c'
                    for p in df['ks_test_pvalue']]
        bars = ax.bar(models, df['ks_test_pvalue'], color=colors_ks,
                    alpha=0.8, edgecolor='black')
        ax.axhline(0.05, color='red',     linestyle='--', linewidth=2,
                alpha=0.7, label='α = 0.05')
        ax.axhline(0.01, color='darkred', linestyle='--', linewidth=2,
                alpha=0.7, label='α = 0.01')
        ax.set_xticklabels(models, rotation=45, ha='right', fontsize=9)
        ax.set_ylabel('p-value', fontsize=10)
        ax.set_title('KS Test — Similaridade Train vs Test', fontsize=12, fontweight='bold')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3, axis='y')
        ax.text(0.98, 0.98, 'p > 0.05: Similares ✅\np < 0.05: Drift ⚠️',
                transform=ax.transAxes, fontsize=8, ha='right', va='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        # 7. Tempo de treinamento
        ax = axes2[1, 0]
        if 'training_time_minutes' in df.columns and not df['training_time_minutes'].isna().all():
            times = df['training_time_minutes'].fillna(0)
            colors_time = plt.cm.YlOrRd(times / times.max() if times.max() > 0 else times)
            bars = ax.barh(models, times, color=colors_time, edgecolor='black')
            ax.set_xlabel('Minutos', fontsize=10)
            ax.set_title('Tempo de Treinamento', fontsize=12, fontweight='bold')
            ax.invert_yaxis()
            for bar, t in zip(bars, times):
                if t > 0:
                    ax.text(bar.get_width(), bar.get_y() + bar.get_height() / 2,
                            f' {t:.1f}m', va='center', fontsize=8)
        else:
            ax.text(0.5, 0.5, 'Dados de tempo\nnão disponíveis',
                    ha='center', va='center', transform=ax.transAxes, fontsize=10)
            ax.set_title('Tempo de Treinamento', fontsize=12, fontweight='bold')

        # 8. Ranking final por MAE (com medalhas)
        ax = axes2[1, 1]
        df_sorted = df.sort_values('mae_test', ascending=False)
        n = len(df_sorted)
        colors_rank = []
        for i in range(n):
            rank = n - i
            if rank == 1:   colors_rank.append('#FFD700')
            elif rank == 2: colors_rank.append('#C0C0C0')
            elif rank == 3: colors_rank.append('#CD7F32')
            else:           colors_rank.append('#95a5a6')

        bars = ax.barh(df_sorted['model_name'], df_sorted['mae_test'],
                    color=colors_rank, edgecolor='black', alpha=0.85)
        ax.set_xlabel('MAE (Test)', fontsize=10)
        ax.set_title('🏆 Ranking Final por MAE', fontsize=12, fontweight='bold')
        ax.invert_yaxis()
        for i, (bar, mae) in enumerate(zip(bars, df_sorted['mae_test'])):
            rank = n - i
            medal = "🥇" if rank == 1 else "🥈" if rank == 2 else "🥉" if rank == 3 else f"{rank}º"
            ax.text(bar.get_width(), bar.get_y() + bar.get_height() / 2,
                    f' {mae:.4f} {medal}', va='center', fontsize=9, fontweight='bold')

        # Rodapé figura 2
        footer = (f"📊 {len(df)} modelos | "
                f"🥇 Melhor: {df.iloc[0]['model_name']} (MAE: {df.iloc[0]['mae_test']:.6f})  |  "
                f"Gap: Verde (<10%) Ótimo · Laranja (10–30%) Moderado · Vermelho (>30%) Crítico")
        fig2.text(0.5, 0.01, footer, ha='center', fontsize=9,
                bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.3))

        fig2.tight_layout(rect=[0, 0.04, 1, 1])
        plt.show()

    def get_training_history(self) -> pd.DataFrame:
        """Retorna histórico de treinamentos como DataFrame."""
        if not self.training_history:
            print("⚠️ Nenhum treinamento realizado ainda")
            return pd.DataFrame()
        
        df = pd.DataFrame(self.training_history)
        return df.sort_values('best_cv_mae')
    
    def get_best_model(self) -> Tuple[str, Any, Dict, float]:
        """Retorna informações do melhor modelo treinado."""
        if not self.trained_models:
            print("⚠️ Nenhum modelo treinado ainda")
            return None
        
        best_name = min(self.trained_models.items(), 
                       key=lambda x: x[1]['cv_mae'])[0]
        best_data = self.trained_models[best_name]
        
        return (best_name, 
                best_data['model'], 
                best_data['params'], 
                best_data['cv_mae'])
    
    def print_training_summary(self):
        """Imprime resumo detalhado de todos os treinamentos."""
        
        if not self.training_history:
            print("⚠️ Nenhum treinamento realizado ainda")
            return
        
        df = self.get_training_history()
        
        print("\n" + "=" * 70)
        print("📋 RESUMO DETALHADO DE TREINAMENTOS")
        print("=" * 70)
        
        for idx, row in df.iterrows():
            print(f"\n{'='*70}")
            print(f"🔹 {row['model_name']}")
            print(f"{'='*70}")
            print(f"  📊 MAE (CV):           {row['best_cv_mae']:.6f}")
            print(f"  ⏱️ Tempo:              {row['training_time_minutes']:.2f} minutos")
            print(f"  🎯 Trials:             {row['n_completed_trials']}/{row['n_trials']}")
            print(f"  ✂️ Trials podados:     {row['n_pruned_trials']}")
            print(f"  📅 Data:               {row['timestamp'].strftime('%Y-%m-%d %H:%M:%S')}")
        
        print("\n" + "=" * 70)
        print(f"🏆 MELHOR MODELO: {df.iloc[0]['model_name']}")
        print(f"📊 MAE: {df.iloc[0]['best_cv_mae']:.6f}")
        print("=" * 70 + "\n")

    # ========================================================================
    # Salvamento dos modelos e resultados
    # ========================================================================
    def save_model(self,
                model_name: str,
                output_dir: str = "trained_models",
                include_diagnostics: bool = True,
                compress: bool = True) -> Dict[str, Path]:
        """
        Salva modelo (Pipeline para ElasticNet, modelo direto para outros).

        Arquivos salvos:
        - {base_name}_model.pkl       Modelo treinado (Pipeline se ElasticNet)
        - {base_name}_params.json     Hiperparâmetros
        - {base_name}_metadata.json   Métricas e informações
        - {base_name}_diagnostics.json Diagnósticos (se disponível)
        - {base_name}_README.txt      Instruções de uso

        Args:
            model_name: Nome do modelo ("XGBoost", "LightGBM", etc.)
            output_dir: Diretório onde salvar os arquivos
            include_diagnostics: Se True, salva diagnósticos (se existir)
            compress: Se True, usa compressão joblib nível 3 (menor arquivo)

        Returns:
            Dicionário com caminhos dos arquivos salvos
        """

        if model_name not in self.trained_models:
            available = list(self.trained_models.keys())
            raise ValueError(
                f"Modelo '{model_name}' não encontrado. "
                f"Disponíveis: {available}. "
                f"Execute train_{model_name.lower()}() primeiro."
            )

        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        model_data = self.trained_models[model_name]
        model  = model_data['model']
        params = model_data['params']

        # ✏️ ALTERADO: capturar datetime uma única vez — antes eram 3 chamadas
        # separadas que podiam divergir sob carga do sistema
        now       = datetime.now()
        timestamp = now.strftime("%Y%m%d_%H%M%S")
        base_name = f"{model_name}_{timestamp}"

        saved_files  = {}
        is_pipeline  = hasattr(model, 'named_steps')
        model_type   = "Pipeline (Scaler + Modelo)" if is_pipeline else "Modelo"

        if self.verbose:
            print(f"\n💾 SALVANDO MODELO: {model_name}")
            print("=" * 70)

        # 1. Modelo
        model_file = output_path / f"{base_name}_model.pkl"
        joblib.dump(model, model_file, compress=3 if compress else 0)
        saved_files['model'] = model_file

        if self.verbose:
            size_mb = model_file.stat().st_size / (1024 * 1024)
            print(f"✅ {model_type} salvo: {model_file.name} ({size_mb:.2f} MB)")
            if is_pipeline:
                print(f"   📦 Pipeline steps: {list(model.named_steps.keys())}")

        # 2. Hiperparâmetros
        params_serializable = {'_is_pipeline': is_pipeline}
        if is_pipeline:
            params_serializable['_pipeline_steps'] = list(model.named_steps.keys())
        for key, value in params.items():
            params_serializable[key] = (
                value if isinstance(value, (int, float, str, bool, type(None))) else str(value)
            )

        params_file = output_path / f"{base_name}_params.json"
        with open(params_file, 'w', encoding='utf-8') as f:
            json.dump(params_serializable, f, indent=4, ensure_ascii=False)
        saved_files['params'] = params_file

        if self.verbose:
            print(f"✅ Parâmetros salvos: {params_file.name}")

        # 3. Metadata
        metadata = {
            'model_name':       model_name,
            'timestamp':        timestamp,
            'training_date':    now.isoformat(),   # ✏️ reutiliza `now` capturado acima
            'random_state':     self.random_state,
            'n_splits_cv':      self.n_splits,
            'cv_mae':           model_data.get('cv_mae', None),
            'n_features':       self.X_train.shape[1],
            'n_samples_train':  len(self.X_train),
            'feature_names':    list(self.X_train.columns),
            'is_pipeline':      is_pipeline
        }

        if is_pipeline and 'model' in model.named_steps:
            inner = model.named_steps['model']
            if hasattr(inner, 'coef_'):
                n_nz = int(np.sum(inner.coef_ != 0))
                metadata['n_features_selected'] = n_nz
                metadata['sparsity_ratio']       = float(n_nz / len(inner.coef_))

        if self.training_history:
            for record in self.training_history:
                if record['model_name'] == model_name:
                    metadata['training_time_minutes'] = record['training_time_minutes']
                    metadata['n_trials']              = record['n_trials']
                    metadata['n_completed_trials']    = record['n_completed_trials']
                    break

        metadata_file = output_path / f"{base_name}_metadata.json"
        with open(metadata_file, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=4, ensure_ascii=False)
        saved_files['metadata'] = metadata_file

        if self.verbose:
            print(f"✅ Metadata salvo: {metadata_file.name}")

        # 4. Diagnósticos
        if include_diagnostics and model_name in self.diagnostics_history:
            diagnostics = self.diagnostics_history[model_name]
            diag_serial = {}
            for key, value in diagnostics.items():
                if key == 'suspicious_features':
                    diag_serial[key] = [
                        {'feature': feat, 'correlation': float(corr)}
                        for feat, corr in value
                    ]
                elif isinstance(value, np.number):
                    diag_serial[key] = float(value)
                elif isinstance(value, (int, float, str, bool, type(None))):
                    diag_serial[key] = value
                else:
                    diag_serial[key] = str(value)

            diagnostics_file = output_path / f"{base_name}_diagnostics.json"
            with open(diagnostics_file, 'w', encoding='utf-8') as f:
                json.dump(diag_serial, f, indent=4, ensure_ascii=False)
            saved_files['diagnostics'] = diagnostics_file

            if self.verbose:
                print(f"✅ Diagnósticos salvos: {diagnostics_file.name}")

        # 5. README
        usage_note = (
            "# ⚠️ Pipeline: use dados BRUTOS — normalização é automática\n"
            "predictions = model.predict(X_test)  # X_test sem escalar"
            if is_pipeline else
            "predictions = model.predict(X_test)"
        )
        diag_line   = f"- Diagnósticos: {saved_files['diagnostics'].name}" if 'diagnostics' in saved_files else ""
        sparse_line = (f"- Features Selecionadas: {metadata.get('n_features_selected', 'N/A')}"
                    if is_pipeline else "")

        # ✏️ ALTERADO: textwrap.dedent remove indentação Python do literal de string
        import textwrap
        readme_content = textwrap.dedent(f"""
            {'='*70}
            MODELO SALVO: {model_name}
            {'='*70}

            Data de Salvamento: {now.strftime('%Y-%m-%d %H:%M:%S')}
            Versão: {timestamp}
            Tipo: {model_type}

            ARQUIVOS:
            - Modelo:      {saved_files['model'].name}
            - Parâmetros:  {saved_files['params'].name}
            - Metadata:    {saved_files['metadata'].name}
            {diag_line}

            INFORMAÇÕES DO MODELO:
            - MAE (CV):           {model_data.get('cv_mae', 'N/A')}
            - Features:           {self.X_train.shape[1]}
            - Amostras de Treino: {len(self.X_train)}
            {sparse_line}

            COMO CARREGAR E USAR:
    ```python
            import joblib

            model = joblib.load("{saved_files['model']}")
            {usage_note}

            # Ou com metadata completo:
            model, metadata = ModelTrainer.load_model_complete(
                base_name="{base_name}",
                model_dir="{output_dir}"
            )
    ```
            {'='*70}
        """).strip()

        readme_file = output_path / f"{base_name}_README.txt"
        with open(readme_file, 'w', encoding='utf-8') as f:
            f.write(readme_content)
        saved_files['readme'] = readme_file

        if self.verbose:
            print(f"✅ README criado: {readme_file.name}")
            print("=" * 70)
            print(f"\n📁 Arquivos salvos em: {output_path.absolute()}")
            print(f"📦 Total de arquivos:  {len(saved_files)}")

        return saved_files


    def save_all_models(self,
                        output_dir: str = "saved_models",
                        compress: bool = True) -> Dict[str, Dict[str, Path]]:
        """
        Salva todos os modelos treinados.

        Args:
            output_dir: Diretório base para salvar
            compress: Se True, usa compressão

        Returns:
            Dicionário com caminhos de todos os modelos salvos
        """

        if not self.trained_models:
            print("⚠️ Nenhum modelo treinado. Treine modelos primeiro.")
            return {}

        print(f"\n💾 SALVANDO TODOS OS MODELOS ({len(self.trained_models)} modelos)")
        print("=" * 70)

        all_saved = {}

        for model_name in self.trained_models.keys():
            try:
                saved_files = self.save_model(
                    model_name=model_name,
                    output_dir=output_dir,
                    compress=compress
                )
                all_saved[model_name] = saved_files
            except Exception as e:
                print(f"❌ Erro ao salvar {model_name}: {e}")
                traceback.print_exc()          # ✏️ NOVO: stack trace completo

        print("\n" + "=" * 70)
        print(f"✅ SALVAMENTO CONCLUÍDO: {len(all_saved)}/{len(self.trained_models)} modelos")
        print("=" * 70)

        return all_saved


    @staticmethod
    def load_model(model_path: Union[str, Path],
                verbose: bool = True) -> Any:   # ✏️ NOVO: controle de verbosidade
        """
        Carrega apenas o modelo (sem metadata).

        Args:
            model_path: Caminho para o arquivo .pkl do modelo
            verbose: Se True, imprime mensagens de progresso

        Returns:
            Modelo carregado (Pipeline ou modelo direto)
        """
        model_path = Path(model_path)

        if not model_path.exists():
            raise FileNotFoundError(f"Arquivo não encontrado: {model_path}")

        if verbose:
            print(f"📥 Carregando modelo: {model_path.name}")

        model = joblib.load(model_path)

        if verbose:
            print(f"✅ Modelo carregado com sucesso!")

        return model


    @staticmethod
    def load_model_complete(base_name: str,
                            model_dir: str = "saved_models") -> Tuple[Any, Dict]:
        """
        Carrega modelo (Pipeline ou direto) com todos os metadados.

        Args:
            base_name: Nome base do modelo (ex: "XGBoost_20240315_143022")
            model_dir: Diretório onde o modelo está salvo

        Returns:
            Tuple (model, metadata)
            - Para ElasticNet: model é Pipeline (scaler + modelo)
            - Para outros:     model direto
            - metadata inclui params e diagnostics se disponíveis
        """
        model_dir = Path(model_dir)

        print(f"\n📥 CARREGANDO MODELO COMPLETO: {base_name}")
        print("=" * 70)

        model_file = model_dir / f"{base_name}_model.pkl"
        if not model_file.exists():
            raise FileNotFoundError(f"Modelo não encontrado: {model_file}")

        model       = joblib.load(model_file)
        is_pipeline = hasattr(model, 'named_steps')
        model_type  = "Pipeline" if is_pipeline else "Modelo"

        print(f"✅ {model_type} carregado: {model_file.name}")
        if is_pipeline:
            print(f"   📦 Pipeline steps: {list(model.named_steps.keys())}")

        metadata = {}

        metadata_file = model_dir / f"{base_name}_metadata.json"
        if metadata_file.exists():
            with open(metadata_file, 'r', encoding='utf-8') as f:
                metadata = json.load(f)
            print(f"✅ Metadata carregado: {metadata_file.name}")
        else:
            print("⚠️ Metadata não encontrado")

        params_file = model_dir / f"{base_name}_params.json"
        if params_file.exists():
            with open(params_file, 'r', encoding='utf-8') as f:
                metadata['params'] = json.load(f)
            print(f"✅ Parâmetros carregados: {params_file.name}")

        diagnostics_file = model_dir / f"{base_name}_diagnostics.json"
        if diagnostics_file.exists():
            with open(diagnostics_file, 'r', encoding='utf-8') as f:
                metadata['diagnostics'] = json.load(f)
            print(f"✅ Diagnósticos carregados: {diagnostics_file.name}")

        print("=" * 70)

        if metadata:
            print(f"\n📊 INFORMAÇÕES DO MODELO:")
            print(f"   Modelo:       {metadata.get('model_name', 'N/A')}")
            print(f"   Tipo:         {model_type}")
            print(f"   Data treino:  {metadata.get('training_date', 'N/A')}")
            print(f"   MAE (CV):     {metadata.get('cv_mae', 'N/A')}")
            print(f"   Features:     {metadata.get('n_features', 'N/A')}")
            print(f"   Amostras:     {metadata.get('n_samples_train', 'N/A')}")
            if is_pipeline:
                if 'n_features_selected' in metadata:
                    print(f"   Feat. selecionadas: {metadata['n_features_selected']}")
                    print(f"   Esparsidade:        {metadata.get('sparsity_ratio', 0):.2%}")
                print(f"\n   ⚠️ Use dados BRUTOS — Pipeline normaliza automaticamente")

        return model, metadata

    def list_saved_models(self, model_dir: str = "saved_models") -> pd.DataFrame:
        """
        Lista todos os modelos salvos em um diretório.

        Args:
            model_dir: Diretório onde procurar modelos

        Returns:
            DataFrame com informações dos modelos salvos, ordenado por data
        """
        model_dir = Path(model_dir)

        if not model_dir.exists():
            print(f"⚠️ Diretório não encontrado: {model_dir}")
            return pd.DataFrame()

        model_files = list(model_dir.glob("*_model.pkl"))

        if not model_files:
            print(f"⚠️ Nenhum modelo encontrado em: {model_dir}")
            return pd.DataFrame()

        models_info = []

        for model_file in model_files:
            base_name     = model_file.stem.replace('_model', '')
            metadata_file = model_dir / f"{base_name}_metadata.json"

            info = {
                'base_name': base_name,
                'model_file': model_file.name,
                'size_mb':   round(model_file.stat().st_size / (1024 * 1024), 2),
                'modified':  datetime.fromtimestamp(model_file.stat().st_mtime)
            }

            if metadata_file.exists():
                # ✏️ NOVO: try/except por arquivo — metadata corrompido não derruba a listagem
                try:
                    with open(metadata_file, 'r', encoding='utf-8') as f:
                        metadata = json.load(f)

                    info['model_name']     = metadata.get('model_name', 'N/A')
                    info['cv_mae']         = metadata.get('cv_mae', None)
                    info['n_features']     = metadata.get('n_features', None)
                    info['training_date']  = metadata.get('training_date', 'N/A')
                    # ✏️ NOVO: exibir tipo Pipeline na listagem
                    info['is_pipeline']    = metadata.get('is_pipeline', False)
                    info['feat_selected']  = metadata.get('n_features_selected', None)

                except Exception:
                    info['model_name']    = '⚠️ metadata corrompido'
                    info['cv_mae']        = None
                    info['n_features']    = None
                    info['training_date'] = 'N/A'
                    info['is_pipeline']   = None
                    info['feat_selected'] = None
            else:
                info['model_name']    = 'N/A'
                info['cv_mae']        = None
                info['n_features']    = None
                info['training_date'] = 'N/A'
                info['is_pipeline']   = None
                info['feat_selected'] = None

            models_info.append(info)

        df = pd.DataFrame(models_info).sort_values('modified', ascending=False)

        print(f"\n📋 MODELOS SALVOS EM: {model_dir.absolute()}")
        print("=" * 100)
        print(df.to_string(index=False))
        print("=" * 100)
        print(f"Total: {len(df)} modelos")

        return df

    # ✏️ REMOVIDAS: save_model_scaler e load_model_complete_scaled
    # Ambas estavam marcadas como "a remover" nas docstrings.
    # O scaler agora está dentro do Pipeline — save_model e load_model_complete
    # lidam com ambos os casos (Pipeline e modelo direto) de forma transparente.