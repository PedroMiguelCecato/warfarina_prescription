======================================================================
            MODELO SALVO: ElasticNet
            ======================================================================

            Data de Salvamento: 2026-03-26 21:40:07
            Versão: 20260326_214007
            Tipo: Pipeline (Scaler + Modelo)

            ARQUIVOS:
            - Modelo:      ElasticNet_20260326_214007_model.pkl
            - Parâmetros:  ElasticNet_20260326_214007_params.json
            - Metadata:    ElasticNet_20260326_214007_metadata.json
            - Diagnósticos: ElasticNet_20260326_214007_diagnostics.json

            INFORMAÇÕES DO MODELO:
            - MAE (CV):           1.1692489803166028
            - Features:           17
            - Amostras de Treino: 4189
            - Features Selecionadas: 10

            COMO CARREGAR E USAR:
    ```python
            import joblib

            model = joblib.load("dose_prescrita_results\trained_models_original_final\elasticnet\ElasticNet_20260326_214007_model.pkl")
            # ⚠️ Pipeline: use dados BRUTOS — normalização é automática
predictions = model.predict(X_test)  # X_test sem escalar

            # Ou com metadata completo:
            model, metadata = ModelTrainer.load_model_complete(
                base_name="ElasticNet_20260326_214007",
                model_dir="dose_prescrita_results/trained_models_original_final/elasticnet"
            )
    ```
            ======================================================================