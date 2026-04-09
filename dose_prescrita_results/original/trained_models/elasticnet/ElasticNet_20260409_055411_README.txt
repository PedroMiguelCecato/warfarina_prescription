======================================================================
            MODELO SALVO: ElasticNet
            ======================================================================

            Data de Salvamento: 2026-04-09 05:54:11
            Versão: 20260409_055411
            Tipo: Pipeline (Scaler + Modelo)

            ARQUIVOS:
            - Modelo:      ElasticNet_20260409_055411_model.pkl
            - Parâmetros:  ElasticNet_20260409_055411_params.json
            - Metadata:    ElasticNet_20260409_055411_metadata.json
            - Diagnósticos: ElasticNet_20260409_055411_diagnostics.json

            INFORMAÇÕES DO MODELO:
            - MAE (CV):           1.2705693654123764
            - Features:           7
            - Amostras de Treino: 5471
            - Features Selecionadas: 7

            COMO CARREGAR E USAR:
    ```python
            import joblib

            model = joblib.load("dose_prescrita_results\original\trained_models\elasticnet\ElasticNet_20260409_055411_model.pkl")
            # ⚠️ Pipeline: use dados BRUTOS — normalização é automática
predictions = model.predict(X_test)  # X_test sem escalar

            # Ou com metadata completo:
            model, metadata = ModelTrainer.load_model_complete(
                base_name="ElasticNet_20260409_055411",
                model_dir="dose_prescrita_results/original/trained_models/elasticnet"
            )
    ```
            ======================================================================