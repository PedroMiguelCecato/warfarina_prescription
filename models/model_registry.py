"""
model_registry.py
=================
Responsabilidade ÚNICA: persistência de modelos treinados e seus metadados.

Salva, carrega e lista modelos em disco.
Recebe TrainingResult (ModelTrainer) e DiagnosticResult (ModelEvaluator).

Estrutura de arquivos por modelo salvo:
    <output_dir>/
        <ModelName>_<timestamp>_model.pkl        ← modelo (ou Pipeline)
        <ModelName>_<timestamp>_params.json      ← hiperparâmetros
        <ModelName>_<timestamp>_metadata.json    ← info de treino + feature names
        <ModelName>_<timestamp>_diagnostics.json ← métricas de diagnóstico (opcional)
        <ModelName>_<timestamp>_README.txt       ← instruções de uso

Fluxo de uso:
    registry = ModelRegistry(output_dir="saved_models")
    registry.save(result, diagnostic=diag)        # salva tudo
    model, meta = registry.load("XGBoost_20240315_143022")  # carrega
    df = registry.list_models()                   # lista disco
"""

import json
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import joblib
import numpy as np
import pandas as pd

from models.model_trainer import TrainingResult
from models.model_evaluator import DiagnosticResult

warnings.filterwarnings("ignore")


class ModelRegistry:
    """
    Gerencia persistência de modelos treinados.

    Parameters
    ----------
    output_dir : str | Path — diretório base para salvar/carregar modelos
    compress   : bool       — usar compressão joblib (menor arquivo, mais lento)
    verbose    : bool

    Exemplo
    -------
    >>> registry = ModelRegistry(output_dir="saved_models")

    >>> # Salvar
    >>> saved = registry.save(result_xgb, diagnostic=diag_xgb)
    >>> print(saved["model"])   # Path do arquivo .pkl

    >>> # Carregar
    >>> model, meta = registry.load("XGBoost_20240315_143022")
    >>> preds = model.predict(X_new)   # X_new em dados BRUTOS (Pipeline escala internamente)

    >>> # Listar
    >>> df = registry.list_models()
    """

    def __init__(
        self,
        output_dir: Union[str, Path] = "saved_models",
        compress: bool = True,
        verbose: bool = True,
    ):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.compress = compress
        self.verbose = verbose

    # ------------------------------------------------------------------
    # Salvar
    # ------------------------------------------------------------------

    def save(
        self,
        result: TrainingResult,
        diagnostic: Optional[DiagnosticResult] = None,
        X_train_columns: Optional[pd.Index] = None,
    ) -> Dict[str, Path]:
        """
        Salva um TrainingResult (e opcionalmente um DiagnosticResult) em disco.

        Parameters
        ----------
        result          : TrainingResult — saída do ModelTrainer
        diagnostic      : DiagnosticResult — saída do ModelEvaluator (opcional)
        X_train_columns : colunas do X_train (para metadata); se None, extraído do resultado

        Returns
        -------
        dict[str, Path] — caminhos dos arquivos salvos
            Chaves: "model", "params", "metadata", "diagnostics" (se fornecido), "readme"
        """
        name = result.model_name
        ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
        base = f"{name}_{ts}"

        saved: Dict[str, Path] = {}

        if self.verbose:
            print(f"\n💾 Salvando {name} → {self.output_dir / base}_*")

        # ---- 1. Modelo --------------------------------------------------
        model_path = self.output_dir / f"{base}_model.pkl"
        joblib.dump(result.model, model_path, compress=3 if self.compress else 0)
        saved["model"] = model_path

        is_pipeline = hasattr(result.model, "named_steps")
        if self.verbose:
            size_mb = model_path.stat().st_size / 1_048_576
            kind = "Pipeline" if is_pipeline else "Modelo"
            print(f"   ✅ {kind} ({size_mb:.2f} MB): {model_path.name}")

        # ---- 2. Hiperparâmetros -----------------------------------------
        params_path = self.output_dir / f"{base}_params.json"
        params_out = {
            k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v))
            for k, v in result.best_params.items()
        }
        params_out["_is_pipeline"]    = is_pipeline
        params_out["_metric_name"]    = result.metric_name
        params_out["_cv_metric"]      = result.cv_metric
        if is_pipeline:
            params_out["_pipeline_steps"] = list(result.model.named_steps.keys())

        self._write_json(params_path, params_out)
        saved["params"] = params_path

        # ---- 3. Metadata ------------------------------------------------
        metadata: Dict[str, Any] = {
            "model_name": name,
            "timestamp": ts,
            "training_date": datetime.now().isoformat(),
            "task": result.metric_name,          # "MAE" → regressão, "Accuracy" → classificação
            "metric_name": result.metric_name,
            "cv_metric": result.cv_metric,
            "is_pipeline": is_pipeline,
            "training_time_minutes": result.training_time_seconds / 60,
            "n_trials_requested": result.n_trials_requested,
            "n_trials_completed": result.n_trials_completed,
            "n_trials_pruned": result.n_trials_pruned,
        }

        # Feature names (tenta extrair do modelo)
        feat_names = self._extract_feature_names(result.model, X_train_columns)
        if feat_names:
            metadata["feature_names"] = feat_names
            metadata["n_features"]    = len(feat_names)

        # Sparsidade ElasticNet
        if is_pipeline and "model" in result.model.named_steps:
            inner = result.model.named_steps["model"]
            if hasattr(inner, "coef_"):
                coef = inner.coef_.ravel()
                metadata["n_features_selected"] = int(np.sum(coef != 0))
                metadata["sparsity_ratio"]       = float(np.sum(coef != 0) / len(coef))

        metadata_path = self.output_dir / f"{base}_metadata.json"
        self._write_json(metadata_path, metadata)
        saved["metadata"] = metadata_path

        # ---- 4. Diagnóstico (opcional) ----------------------------------
        if diagnostic is not None:
            diag_dict = self._serialize_diagnostic(diagnostic)
            diag_path = self.output_dir / f"{base}_diagnostics.json"
            self._write_json(diag_path, diag_dict)
            saved["diagnostics"] = diag_path
            if self.verbose:
                print(f"   ✅ Diagnóstico: {diag_path.name}")

        # ---- 5. README --------------------------------------------------
        readme_path = self.output_dir / f"{base}_README.txt"
        self._write_readme(readme_path, name, ts, base, is_pipeline, metadata, saved)
        saved["readme"] = readme_path

        if self.verbose:
            print(f"   📁 {len(saved)} arquivo(s) salvos em {self.output_dir.absolute()}\n")

        return saved

    def save_all(
        self,
        results: Dict[str, TrainingResult],
        diagnostics: Optional[Dict[str, DiagnosticResult]] = None,
    ) -> Dict[str, Dict[str, Path]]:
        """
        Salva todos os modelos de um dicionário {nome: TrainingResult}.

        Parameters
        ----------
        results     : dict retornado por ModelTrainer.train_all()
        diagnostics : dict retornado por ModelEvaluator.get_all_diagnostics() (opcional)

        Returns
        -------
        dict[model_name, dict[file_key, Path]]
        """
        diagnostics = diagnostics or {}
        all_saved: Dict[str, Dict[str, Path]] = {}

        for key, result in results.items():
            try:
                diag = diagnostics.get(result.model_name)
                all_saved[result.model_name] = self.save(result, diagnostic=diag)
            except Exception as exc:
                print(f"❌ Erro ao salvar {result.model_name}: {exc}")

        print(f"\n✅ {len(all_saved)}/{len(results)} modelos salvos.")
        return all_saved

    # ------------------------------------------------------------------
    # Carregar
    # ------------------------------------------------------------------

    def load(self, base_name: str) -> Tuple[Any, Dict]:
        """
        Carrega modelo + metadata a partir do base_name.

        Parameters
        ----------
        base_name : str — ex. "XGBoost_20240315_143022"
                          (sem extensão, sem sufixo _model)

        Returns
        -------
        (model, metadata_dict)
            model pode ser Pipeline (ElasticNet/LogisticRegression) ou estimador direto.
            Use dados BRUTOS para predição — o Pipeline escala internamente.

        Exemplo
        -------
        >>> model, meta = registry.load("XGBoost_20240315_143022")
        >>> preds = model.predict(X_test)
        """
        if self.verbose:
            print(f"\n📥 Carregando {base_name}")

        model_path = self.output_dir / f"{base_name}_model.pkl"
        if not model_path.exists():
            raise FileNotFoundError(f"Modelo não encontrado: {model_path}")

        model = joblib.load(model_path)
        is_pipeline = hasattr(model, "named_steps")

        if self.verbose:
            kind = "Pipeline" if is_pipeline else "Modelo"
            print(f"   ✅ {kind} carregado: {model_path.name}")
            if is_pipeline:
                print(f"      Steps: {list(model.named_steps.keys())}")

        # Metadata
        meta: Dict[str, Any] = {}
        meta_path = self.output_dir / f"{base_name}_metadata.json"
        if meta_path.exists():
            with open(meta_path, encoding="utf-8") as f:
                meta = json.load(f)
            if self.verbose:
                print(f"   ✅ Metadata: {meta_path.name}")

        # Params
        params_path = self.output_dir / f"{base_name}_params.json"
        if params_path.exists():
            with open(params_path, encoding="utf-8") as f:
                meta["params"] = json.load(f)

        # Diagnostics
        diag_path = self.output_dir / f"{base_name}_diagnostics.json"
        if diag_path.exists():
            with open(diag_path, encoding="utf-8") as f:
                meta["diagnostics"] = json.load(f)
            if self.verbose:
                print(f"   ✅ Diagnóstico: {diag_path.name}")

        if self.verbose and is_pipeline:
            print(f"\n   ⚠️  Pipeline detectado — use dados BRUTOS para predição.")

        return model, meta

    def load_latest(self, model_name: str) -> Tuple[Any, Dict]:
        """
        Carrega a versão mais recente de um modelo pelo nome.

        Parameters
        ----------
        model_name : str — ex. "XGBoost"

        Returns
        -------
        (model, metadata_dict)
        """
        candidates = sorted(
            self.output_dir.glob(f"{model_name}_*_model.pkl"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if not candidates:
            raise FileNotFoundError(f"Nenhum modelo '{model_name}' em {self.output_dir}")

        base = candidates[0].stem.replace("_model", "")
        return self.load(base)

    # ------------------------------------------------------------------
    # Listar
    # ------------------------------------------------------------------

    def list_models(self) -> pd.DataFrame:
        """
        Lista todos os modelos salvos no diretório.

        Returns
        -------
        pd.DataFrame com colunas: base_name, model_name, cv_metric, metric_name,
                                  n_features, training_date, size_mb
        """
        model_files = sorted(self.output_dir.glob("*_model.pkl"), reverse=True)

        if not model_files:
            print(f"⚠️ Nenhum modelo encontrado em {self.output_dir}")
            return pd.DataFrame()

        rows = []
        for mf in model_files:
            base = mf.stem.replace("_model", "")
            row  = {
                "base_name": base,
                "size_mb": round(mf.stat().st_size / 1_048_576, 3),
                "modified": datetime.fromtimestamp(mf.stat().st_mtime),
            }
            meta_path = self.output_dir / f"{base}_metadata.json"
            if meta_path.exists():
                with open(meta_path, encoding="utf-8") as f:
                    meta = json.load(f)
                row.update({
                    "model_name":    meta.get("model_name", "?"),
                    "metric_name":   meta.get("metric_name", "?"),
                    "cv_metric":     meta.get("cv_metric"),
                    "n_features":    meta.get("n_features"),
                    "training_date": meta.get("training_date", "?")[:19],
                    "is_pipeline":   meta.get("is_pipeline", False),
                })
            rows.append(row)

        df = pd.DataFrame(rows)
        print(f"\n📋 Modelos em {self.output_dir.absolute()}")
        print("=" * 100)
        print(df.to_string(index=False))
        print("=" * 100)
        return df

    def delete(self, base_name: str) -> int:
        """
        Remove todos os arquivos de um modelo pelo base_name.

        Returns
        -------
        int — número de arquivos removidos
        """
        files = list(self.output_dir.glob(f"{base_name}_*"))
        for f in files:
            f.unlink()
        print(f"🗑️ {len(files)} arquivo(s) removido(s) para '{base_name}'")
        return len(files)

    # ------------------------------------------------------------------
    # Helpers internos
    # ------------------------------------------------------------------

    @staticmethod
    def _write_json(path: Path, data: Dict):
        def _convert(obj):
            if isinstance(obj, (np.integer,)):
                return int(obj)
            if isinstance(obj, (np.floating,)):
                return float(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            return str(obj)

        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4, ensure_ascii=False, default=_convert)

    @staticmethod
    def _extract_feature_names(model: Any, columns: Optional[pd.Index]) -> Optional[list]:
        if columns is not None:
            return list(columns)
        # Tenta extrair de estimador com feature_names_in_
        inner = model.named_steps.get("model", model) if hasattr(model, "named_steps") else model
        if hasattr(inner, "feature_names_in_"):
            return list(inner.feature_names_in_)
        return None

    @staticmethod
    def _serialize_diagnostic(d: DiagnosticResult) -> Dict:
        raw = d.to_dict()
        # suspicious_features é lista de tuplas → lista de dicts
        raw["suspicious_features"] = [
            {"feature": f, "correlation": c}
            for f, c in (raw.get("suspicious_features") or [])
        ]
        # Converter None e numpy types
        for k, v in raw.items():
            if isinstance(v, float) and np.isnan(v):
                raw[k] = None
        return raw

    def _write_readme(
        self, path: Path, name: str, ts: str, base: str,
        is_pipeline: bool, metadata: Dict, saved: Dict
    ):
        usage = (
            "# Pipeline: use dados BRUTOS — normalização é automática\n"
            f"    preds = model.predict(X_test)\n"
        ) if is_pipeline else (
            f"    preds = model.predict(X_test)\n"
        )

        diag_line = (
            f"- Diagnóstico: {saved['diagnostics'].name}\n"
            if "diagnostics" in saved else ""
        )

        content = f"""
{'='*60}
MODELO: {name}
{'='*60}
Timestamp : {ts}
Métrica   : {metadata.get('metric_name','?')} = {metadata.get('cv_metric','?')}
Features  : {metadata.get('n_features','?')}
Pipeline  : {is_pipeline}

ARQUIVOS:
- Modelo      : {saved['model'].name}
- Parâmetros  : {saved['params'].name}
- Metadata    : {saved['metadata'].name}
{diag_line}
COMO USAR:
    from model_registry import ModelRegistry
    registry = ModelRegistry(output_dir="saved_models")

    model, meta = registry.load("{base}")
    {usage}
    # Ou carregue a versão mais recente pelo nome:
    model, meta = registry.load_latest("{name}")
{'='*60}
""".strip()

        path.write_text(content, encoding="utf-8")
