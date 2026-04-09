======================================================================
            MODELO SALVO: ElasticNet
            ======================================================================

            Data de Salvamento: 2026-04-09 06:36:59
            Versão: 20260409_063659
            Tipo: Pipeline (Scaler + Modelo)

            ARQUIVOS:
            - Modelo:      ElasticNet_20260409_063659_model.pkl
            - Parâmetros:  ElasticNet_20260409_063659_params.json
            - Metadata:    ElasticNet_20260409_063659_metadata.json
            - Diagnósticos: ElasticNet_20260409_063659_diagnostics.json

            INFORMAÇÕES DO MODELO:
            - MAE (CV):           1.1852662590079854
            - Features:           17
            - Amostras de Treino: 4132
            - Features Selecionadas: 10

            COMO CARREGAR E USAR:
    ```python
            import joblib

            model = joblib.load("dose_prescrita_results\original_final\trained_models\elasticnet\ElasticNet_20260409_063659_model.pkl")
            # ⚠️ Pipeline: use dados BRUTOS — normalização é automática
predictions = model.predict(X_test)  # X_test sem escalar

            # Ou com metadata completo:
            model, metadata = ModelTrainer.load_model_complete(
                base_name="ElasticNet_20260409_063659",
                model_dir="dose_prescrita_results/original_final/trained_models/elasticnet"
            )
    ```
            ======================================================================