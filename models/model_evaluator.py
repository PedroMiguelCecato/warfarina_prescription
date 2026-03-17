"""
model_evaluator.py
==================
Responsabilidade ÚNICA: avaliar e comparar modelos treinados.

Recebe objetos TrainingResult (vindos do ModelTrainer) e dados de teste,
produz diagnósticos detalhados e comparações visuais.

Fluxo de uso:
    result = trainer.train_xgboost(n_trials=100)

    evaluator = ModelEvaluator(X_train, y_train, task="regression")
    diag = evaluator.diagnose(result, X_test, y_test)

    evaluator.compare([result1, result2, result3])
"""

import warnings
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from scipy.stats import ks_2samp
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)

# Import apenas para type hint — sem acoplamento circular
from models.model_trainer import TrainingResult

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# Dataclass de diagnóstico — contrato entre ModelEvaluator → ModelRegistry
# ---------------------------------------------------------------------------

@dataclass
class DiagnosticResult:
    """
    Saída do ModelEvaluator.diagnose().
    Carregada pelo ModelRegistry ao salvar diagnósticos.

    Campos comuns (regressão e classificação)
    -----------------------------------------
    model_name        : nome do modelo
    task              : "regression" | "classification"
    suspicious_features : lista de (feature, correlação) com |corr| > 0.95
    ks_stat           : estatística KS entre treino e teste
    ks_pvalue         : p-value do teste KS

    Campos de regressão (None para classificação)
    ---------------------------------------------
    mae_train, mae_test, rmse_train, rmse_test,
    r2_train, r2_test, mae_gap_pct, rmse_gap_pct

    Campos de classificação (None para regressão)
    ---------------------------------------------
    acc_train, acc_test, f1_train, f1_test,
    auc_train, auc_test, acc_gap_pct
    """
    model_name: str
    task: str

    # --- regressão ---
    mae_train: Optional[float] = None
    mae_test:  Optional[float] = None
    rmse_train: Optional[float] = None
    rmse_test:  Optional[float] = None
    r2_train:  Optional[float] = None
    r2_test:   Optional[float] = None
    mae_gap_pct:  Optional[float] = None
    rmse_gap_pct: Optional[float] = None

    # --- classificação ---
    acc_train: Optional[float] = None
    acc_test:  Optional[float] = None
    f1_train:  Optional[float] = None
    f1_test:   Optional[float] = None
    auc_train: Optional[float] = None
    auc_test:  Optional[float] = None
    acc_gap_pct: Optional[float] = None

    # --- comuns ---
    suspicious_features: List = field(default_factory=list)
    ks_stat:   float = 0.0
    ks_pvalue: float = 1.0

    def to_dict(self) -> Dict:
        import dataclasses
        return dataclasses.asdict(self)


# ---------------------------------------------------------------------------
# ModelEvaluator
# ---------------------------------------------------------------------------

class ModelEvaluator:
    """
    Avalia e compara modelos treinados.

    Parameters
    ----------
    X_train : pd.DataFrame — features de treino (para cálculo de métricas in-sample)
    y_train : pd.Series    — target de treino
    task    : "regression" | "classification"
    verbose : bool

    Exemplo
    -------
    >>> evaluator = ModelEvaluator(X_train, y_train, task="regression")
    >>> diag = evaluator.diagnose(result_xgb, X_test, y_test)
    >>> evaluator.compare([result_xgb, result_lgb, result_rf])
    """

    def __init__(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        task: str = "regression",
        verbose: bool = True,
    ):
        self.X_train = X_train
        self.y_train = y_train
        self.task = task
        self.verbose = verbose
        self._diagnostics: Dict[str, DiagnosticResult] = {}

    # ------------------------------------------------------------------
    # Predição segura (Pipeline ou estimador direto)
    # ------------------------------------------------------------------

    @staticmethod
    def _predict(model: Any, X: pd.DataFrame) -> np.ndarray:
        return model.predict(X)

    @staticmethod
    def _predict_proba(model: Any, X: pd.DataFrame) -> Optional[np.ndarray]:
        try:
            return model.predict_proba(X)[:, 1]
        except Exception:
            return None

    # ------------------------------------------------------------------
    # Diagnóstico individual
    # ------------------------------------------------------------------

    def diagnose(
        self,
        result: TrainingResult,
        X_test: pd.DataFrame,
        y_test: pd.Series,
    ) -> DiagnosticResult:
        """
        Diagnóstico completo de um TrainingResult.

        Parameters
        ----------
        result : TrainingResult — saída do ModelTrainer
        X_test : pd.DataFrame
        y_test : pd.Series

        Returns
        -------
        DiagnosticResult — armazenado internamente e retornado
        """
        model = result.model
        name  = result.model_name

        if self.verbose:
            print(f"\n{'='*70}")
            print(f"  🔍 DIAGNÓSTICO — {name}")
            print(f"{'='*70}")

        y_pred_train = self._predict(model, self.X_train)
        y_pred_test  = self._predict(model, X_test)

        if self.task == "regression":
            diag = self._diagnose_regression(name, y_pred_train, y_pred_test, y_test)
        else:
            diag = self._diagnose_classification(name, model, y_pred_train, y_pred_test, y_test, X_test)

        # --- Leakage check ---
        diag.suspicious_features = self._check_leakage()

        # --- KS test (distribuição do target) ---
        diag.ks_stat, diag.ks_pvalue = ks_2samp(self.y_train, y_test)
        if self.verbose:
            self._print_ks(diag.ks_pvalue)
            if diag.suspicious_features:
                print(f"\n🚨 Features suspeitas de leakage:")
                for f, c in diag.suspicious_features:
                    print(f"   {f}: corr = {c:.4f}")
            else:
                print("\n✅ Nenhuma feature suspeita de leakage")

        # --- Gráficos ---
        if self.task == "regression":
            self._plot_regression_diagnostics(name, y_pred_train, y_pred_test, y_test)
        else:
            self._plot_classification_diagnostics(name, model, y_pred_train, y_pred_test, y_test, X_test)

        # --- Feature importance ---
        if self.verbose:
            self._print_feature_importance(model)

        self._diagnostics[name] = diag
        return diag

    # ------------------------------------------------------------------
    # Diagnóstico — Regressão
    # ------------------------------------------------------------------

    def _diagnose_regression(
        self,
        name: str,
        y_pred_train: np.ndarray,
        y_pred_test: np.ndarray,
        y_test: pd.Series,
    ) -> DiagnosticResult:
        mae_tr  = mean_absolute_error(self.y_train, y_pred_train)
        mae_te  = mean_absolute_error(y_test, y_pred_test)
        rmse_tr = np.sqrt(mean_squared_error(self.y_train, y_pred_train))
        rmse_te = np.sqrt(mean_squared_error(y_test, y_pred_test))
        r2_tr   = r2_score(self.y_train, y_pred_train)
        r2_te   = r2_score(y_test, y_pred_test)

        mae_gap  = (mae_te - mae_tr) / mae_tr * 100
        rmse_gap = (rmse_te - rmse_tr) / rmse_tr * 100

        if self.verbose:
            print(f"\n{'Métrica':<12} {'Train':>12} {'Test':>12} {'Gap':>10}")
            print("-" * 50)
            print(f"{'MAE':<12} {mae_tr:>12.4f} {mae_te:>12.4f} {mae_gap:>9.2f}%")
            print(f"{'RMSE':<12} {rmse_tr:>12.4f} {rmse_te:>12.4f} {rmse_gap:>9.2f}%")
            print(f"{'R²':<12} {r2_tr:>12.4f} {r2_te:>12.4f} {'—':>10}")

            err_tr = np.abs(self.y_train - y_pred_train)
            err_te = np.abs(y_test - y_pred_test)
            print(f"\n  % erros > 0.5 (Train): {(err_tr > 0.5).mean()*100:.1f}%")
            print(f"  % erros > 0.5 (Test) : {(err_te > 0.5).mean()*100:.1f}%")

        return DiagnosticResult(
            model_name=name, task="regression",
            mae_train=mae_tr, mae_test=mae_te,
            rmse_train=rmse_tr, rmse_test=rmse_te,
            r2_train=r2_tr, r2_test=r2_te,
            mae_gap_pct=mae_gap, rmse_gap_pct=rmse_gap,
        )

    # ------------------------------------------------------------------
    # Diagnóstico — Classificação
    # ------------------------------------------------------------------

    def _diagnose_classification(
        self,
        name: str,
        model: Any,
        y_pred_train: np.ndarray,
        y_pred_test: np.ndarray,
        y_test: pd.Series,
        X_test: pd.DataFrame,
    ) -> DiagnosticResult:
        acc_tr = accuracy_score(self.y_train, y_pred_train)
        acc_te = accuracy_score(y_test, y_pred_test)
        f1_tr  = f1_score(self.y_train, y_pred_train, average="weighted", zero_division=0)
        f1_te  = f1_score(y_test, y_pred_test, average="weighted", zero_division=0)
        acc_gap = (acc_tr - acc_te) / acc_tr * 100

        proba_tr = self._predict_proba(model, self.X_train)
        proba_te = self._predict_proba(model, X_test)
        auc_tr = roc_auc_score(self.y_train, proba_tr) if proba_tr is not None else None
        auc_te = roc_auc_score(y_test, proba_te) if proba_te is not None else None

        if self.verbose:
            print(f"\n{'Métrica':<12} {'Train':>12} {'Test':>12} {'Gap':>10}")
            print("-" * 50)
            print(f"{'Accuracy':<12} {acc_tr:>12.4f} {acc_te:>12.4f} {acc_gap:>9.2f}%")
            print(f"{'F1':<12} {f1_tr:>12.4f} {f1_te:>12.4f} {'—':>10}")
            if auc_te is not None:
                print(f"{'AUC':<12} {auc_tr:>12.4f} {auc_te:>12.4f} {'—':>10}")
            print(f"\n{classification_report(y_test, y_pred_test, zero_division=0)}")

        return DiagnosticResult(
            model_name=name, task="classification",
            acc_train=acc_tr, acc_test=acc_te,
            f1_train=f1_tr, f1_test=f1_te,
            auc_train=auc_tr, auc_test=auc_te,
            acc_gap_pct=acc_gap,
        )

    # ------------------------------------------------------------------
    # Helpers internos
    # ------------------------------------------------------------------

    def _check_leakage(self, threshold: float = 0.95):
        return [
            (col, self.X_train[col].corr(self.y_train))
            for col in self.X_train.columns
            if abs(self.X_train[col].corr(self.y_train)) > threshold
        ]

    def _print_ks(self, pvalue: float):
        print(f"\n🧪 KS test (treino vs teste): p-value = {pvalue:.4f}")
        if pvalue < 0.05:
            print("   ⚠️ Distribuições diferentes detectadas (data drift)")
        else:
            print("   ✅ Distribuições estatisticamente similares")

    def _print_feature_importance(self, model: Any):
        inner = model.named_steps["model"] if hasattr(model, "named_steps") else model
        importances = None
        if hasattr(inner, "feature_importances_"):
            importances = inner.feature_importances_
        elif hasattr(inner, "coef_"):
            coef = inner.coef_
            importances = np.abs(coef.ravel())

        if importances is None:
            return

        feat_imp = (
            pd.Series(importances, index=self.X_train.columns)
            .sort_values(ascending=False)
            .head(10)
        )
        print("\n📊 Top-10 features:")
        for feat, val in feat_imp.items():
            print(f"   {feat:<35} {val:.4f}")

    # ------------------------------------------------------------------
    # Plots — Regressão
    # ------------------------------------------------------------------

    def _plot_regression_diagnostics(
        self, name, y_pred_train, y_pred_test, y_test
    ):
        err_tr = np.abs(self.y_train - y_pred_train)
        err_te = np.abs(y_test - y_pred_test)

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle(f"Diagnóstico Regressão — {name}", fontsize=13, fontweight="bold")

        for ax, y_real, y_pred, title, color in [
            (axes[0, 0], self.y_train, y_pred_train, "Train — Real vs Predito", "steelblue"),
            (axes[0, 1], y_test, y_pred_test, "Test — Real vs Predito", "coral"),
        ]:
            ax.scatter(y_real, y_pred, alpha=0.4, s=10, color=color)
            lo, hi = min(y_real.min(), y_pred.min()), max(y_real.max(), y_pred.max())
            ax.plot([lo, hi], [lo, hi], "r--", lw=1.5)
            ax.set_xlabel("Real"); ax.set_ylabel("Predito")
            ax.set_title(title); ax.grid(alpha=0.3)

        axes[1, 0].hist(err_tr, bins=40, alpha=0.6, label="Train", color="steelblue")
        axes[1, 0].hist(err_te, bins=40, alpha=0.6, label="Test",  color="coral")
        axes[1, 0].set_xlabel("Erro Absoluto"); axes[1, 0].set_ylabel("Frequência")
        axes[1, 0].set_title("Distribuição dos Erros"); axes[1, 0].legend(); axes[1, 0].grid(alpha=0.3)

        axes[1, 1].plot(err_tr.values, alpha=0.5, label="Train", lw=0.8, color="steelblue")
        axes[1, 1].plot(err_te.values, alpha=0.5, label="Test",  lw=0.8, color="coral")
        axes[1, 1].set_xlabel("Índice"); axes[1, 1].set_ylabel("Erro Absoluto")
        axes[1, 1].set_title("Erros por Amostra"); axes[1, 1].legend(); axes[1, 1].grid(alpha=0.3)

        plt.tight_layout(); plt.show()

    # ------------------------------------------------------------------
    # Plots — Classificação
    # ------------------------------------------------------------------

    def _plot_classification_diagnostics(
        self, name, model, y_pred_train, y_pred_test, y_test, X_test
    ):
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        fig.suptitle(f"Diagnóstico Classificação — {name}", fontsize=13, fontweight="bold")

        for ax, y_real, y_pred, title in [
            (axes[0], self.y_train, y_pred_train, "Matriz Confusão — Train"),
            (axes[1], y_test,       y_pred_test,  "Matriz Confusão — Test"),
        ]:
            cm = confusion_matrix(y_real, y_pred)
            im = ax.imshow(cm, cmap="Blues")
            ax.set_title(title)
            ax.set_xlabel("Predito"); ax.set_ylabel("Real")
            for i in range(cm.shape[0]):
                for j in range(cm.shape[1]):
                    ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                            color="white" if cm[i, j] > cm.max() / 2 else "black")
            plt.colorbar(im, ax=ax)

        plt.tight_layout(); plt.show()

    # ------------------------------------------------------------------
    # Comparação de múltiplos modelos
    # ------------------------------------------------------------------

    def compare(
        self,
        results: List[TrainingResult],
        X_test: pd.DataFrame,
        y_test: pd.Series,
    ) -> pd.DataFrame:
        """
        Diagnostica e compara vários TrainingResults de uma vez.

        Parameters
        ----------
        results : list de TrainingResult
        X_test, y_test : dados de teste

        Returns
        -------
        pd.DataFrame com ranking dos modelos
        """
        for r in results:
            if r.model_name not in self._diagnostics:
                self.diagnose(r, X_test, y_test)

        return self._ranking_table()

    def _ranking_table(self) -> pd.DataFrame:
        rows = []
        for name, d in self._diagnostics.items():
            row = {"model": name}
            if d.task == "regression":
                row.update({
                    "mae_test":  d.mae_test,
                    "rmse_test": d.rmse_test,
                    "r2_test":   d.r2_test,
                    "mae_gap%":  d.mae_gap_pct,
                    "ks_pvalue": d.ks_pvalue,
                })
            else:
                row.update({
                    "acc_test":  d.acc_test,
                    "f1_test":   d.f1_test,
                    "auc_test":  d.auc_test,
                    "acc_gap%":  d.acc_gap_pct,
                    "ks_pvalue": d.ks_pvalue,
                })
            rows.append(row)

        sort_col = "mae_test" if self.task == "regression" else "acc_test"
        asc      = True if self.task == "regression" else False
        df = pd.DataFrame(rows).sort_values(sort_col, ascending=asc).reset_index(drop=True)

        print("\n" + "=" * 80)
        print("  🏆 RANKING DE MODELOS")
        print("=" * 80)
        print(df.to_string(index=False))
        print("=" * 80 + "\n")

        self._plot_comparison(df)
        return df

    # ------------------------------------------------------------------
    # Plot de comparação
    # ------------------------------------------------------------------

    def _plot_comparison(self, df: pd.DataFrame):
        is_reg = self.task == "regression"
        models = df["model"].values
        x = np.arange(len(models))

        if is_reg:
            fig, axes = plt.subplots(1, 3, figsize=(16, 5))
            fig.suptitle("Comparação de Modelos — Regressão", fontsize=13, fontweight="bold")

            # MAE
            axes[0].bar(x, df["mae_test"], color="steelblue", alpha=0.8)
            axes[0].set_title("MAE (Test)"); axes[0].set_xticks(x); axes[0].set_xticklabels(models, rotation=30)
            axes[0].grid(alpha=0.3, axis="y")

            # Gap%
            colors = ["#2ecc71" if g < 15 else "#f39c12" if g < 30 else "#e74c3c" for g in df["mae_gap%"]]
            axes[1].bar(models, df["mae_gap%"], color=colors, alpha=0.8)
            axes[1].axhline(15, color="orange", ls="--", lw=1, label="15%")
            axes[1].axhline(30, color="red",    ls="--", lw=1, label="30%")
            axes[1].set_title("Gap MAE% (overfitting)"); axes[1].set_xticklabels(models, rotation=30)
            axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3, axis="y")

            # R²
            axes[2].bar(x, df["r2_test"], color="coral", alpha=0.8)
            axes[2].set_title("R² (Test)"); axes[2].set_xticks(x); axes[2].set_xticklabels(models, rotation=30)
            axes[2].set_ylim([0, 1]); axes[2].grid(alpha=0.3, axis="y")

        else:
            fig, axes = plt.subplots(1, 3, figsize=(16, 5))
            fig.suptitle("Comparação de Modelos — Classificação", fontsize=13, fontweight="bold")

            axes[0].bar(x, df["acc_test"], color="steelblue", alpha=0.8)
            axes[0].set_title("Accuracy (Test)"); axes[0].set_xticks(x); axes[0].set_xticklabels(models, rotation=30)
            axes[0].grid(alpha=0.3, axis="y")

            axes[1].bar(x, df["f1_test"], color="coral", alpha=0.8)
            axes[1].set_title("F1 (Test)"); axes[1].set_xticks(x); axes[1].set_xticklabels(models, rotation=30)
            axes[1].grid(alpha=0.3, axis="y")

            auc_vals = df["auc_test"].fillna(0)
            axes[2].bar(x, auc_vals, color="mediumseagreen", alpha=0.8)
            axes[2].set_title("AUC (Test)"); axes[2].set_xticks(x); axes[2].set_xticklabels(models, rotation=30)
            axes[2].grid(alpha=0.3, axis="y")

        plt.tight_layout(); plt.show()

    # ------------------------------------------------------------------
    # Plot da otimização Optuna (histórico de um TrainingResult)
    # ------------------------------------------------------------------

    def plot_optimization(self, result: TrainingResult):
        """Plota o histórico de otimização de um TrainingResult."""
        study = result.study
        trials = study.trials
        completed = [t for t in trials if t.state == optuna.trial.TrialState.COMPLETE]

        nums   = [t.number for t in completed]
        values = [-t.value if result.metric_name == "MAE" else t.value for t in completed]

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle(f"Otimização Optuna — {result.model_name}", fontsize=13, fontweight="bold")

        # Histórico
        axes[0].plot(nums, values, "o-", alpha=0.5, markersize=3, label="Trial")
        axes[0].plot(nums, np.minimum.accumulate(values) if result.metric_name == "MAE"
                     else np.maximum.accumulate(values),
                     "r-", lw=2, label="Best")
        axes[0].set_xlabel("Trial"); axes[0].set_ylabel(result.metric_name)
        axes[0].set_title("Histórico de Otimização"); axes[0].legend(); axes[0].grid(alpha=0.3)

        # Importância de hiperparâmetros
        try:
            import optuna
            imp = optuna.importance.get_param_importances(study)
            keys = list(imp.keys())[:8]
            vals = [imp[k] for k in keys]
            axes[1].barh(keys, vals, color="steelblue", alpha=0.8)
            axes[1].set_xlabel("Importância")
            axes[1].set_title("Importância dos Hiperparâmetros")
            axes[1].invert_yaxis(); axes[1].grid(alpha=0.3, axis="x")
        except Exception:
            axes[1].text(0.5, 0.5, "Dados insuficientes", ha="center", va="center",
                         transform=axes[1].transAxes)
            axes[1].set_title("Importância dos Hiperparâmetros")

        plt.tight_layout(); plt.show()

    # ------------------------------------------------------------------
    # Acesso ao histórico interno
    # ------------------------------------------------------------------

    def get_diagnostic(self, model_name: str) -> Optional[DiagnosticResult]:
        """Retorna DiagnosticResult de um modelo já diagnosticado."""
        return self._diagnostics.get(model_name)

    def get_all_diagnostics(self) -> Dict[str, DiagnosticResult]:
        """Retorna todos os diagnósticos armazenados."""
        return dict(self._diagnostics)


# Import tardio para evitar circular (usado só no plot_optimization)
try:
    import optuna
except ImportError:
    pass
