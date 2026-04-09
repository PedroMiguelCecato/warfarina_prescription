======================================================================
            MODELO SALVO: ElasticNet
            ======================================================================

            Data de Salvamento: 2026-04-09 07:42:14
            Versão: 20260409_074214
            Tipo: Pipeline (Scaler + Modelo)

            ARQUIVOS:
            - Modelo:      ElasticNet_20260409_074214_model.pkl
            - Parâmetros:  ElasticNet_20260409_074214_params.json
            - Metadata:    ElasticNet_20260409_074214_metadata.json
            - Diagnósticos: ElasticNet_20260409_074214_diagnostics.json

            INFORMAÇÕES DO MODELO:
            - MAE (CV):           1.18287289240807
            - Features:           19
            - Amostras de Treino: 3976
            - Features Selecionadas: 8

            COMO CARREGAR E USAR:
    ```python
            import joblib

            model = joblib.load("dose_prescrita_results\original_merged_final\trained_models\elasticnet\ElasticNet_20260409_074214_model.pkl")
            # ⚠️ Pipeline: use dados BRUTOS — normalização é automática
predictions = model.predict(X_test)  # X_test sem escalar

            # Ou com metadata completo:
            model, metadata = ModelTrainer.load_model_complete(
                base_name="ElasticNet_20260409_074214",
                model_dir="dose_prescrita_results/original_merged_final/trained_models/elasticnet"
            )
    ```
            ======================================================================