======================================================================
            MODELO SALVO: ElasticNet
            ======================================================================

            Data de Salvamento: 2026-04-09 07:05:16
            Versão: 20260409_070516
            Tipo: Pipeline (Scaler + Modelo)

            ARQUIVOS:
            - Modelo:      ElasticNet_20260409_070516_model.pkl
            - Parâmetros:  ElasticNet_20260409_070516_params.json
            - Metadata:    ElasticNet_20260409_070516_metadata.json
            - Diagnósticos: ElasticNet_20260409_070516_diagnostics.json

            INFORMAÇÕES DO MODELO:
            - MAE (CV):           1.4617335201645294
            - Features:           9
            - Amostras de Treino: 5173
            - Features Selecionadas: 5

            COMO CARREGAR E USAR:
    ```python
            import joblib

            model = joblib.load("dose_prescrita_results\original_merged\trained_models\elasticnet\ElasticNet_20260409_070516_model.pkl")
            # ⚠️ Pipeline: use dados BRUTOS — normalização é automática
predictions = model.predict(X_test)  # X_test sem escalar

            # Ou com metadata completo:
            model, metadata = ModelTrainer.load_model_complete(
                base_name="ElasticNet_20260409_070516",
                model_dir="dose_prescrita_results/original_merged/trained_models/elasticnet"
            )
    ```
            ======================================================================