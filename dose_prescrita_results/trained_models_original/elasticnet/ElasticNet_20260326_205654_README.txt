======================================================================
            MODELO SALVO: ElasticNet
            ======================================================================

            Data de Salvamento: 2026-03-26 20:56:54
            Versão: 20260326_205654
            Tipo: Pipeline (Scaler + Modelo)

            ARQUIVOS:
            - Modelo:      ElasticNet_20260326_205654_model.pkl
            - Parâmetros:  ElasticNet_20260326_205654_params.json
            - Metadata:    ElasticNet_20260326_205654_metadata.json
            - Diagnósticos: ElasticNet_20260326_205654_diagnostics.json

            INFORMAÇÕES DO MODELO:
            - MAE (CV):           1.2537232548080137
            - Features:           7
            - Amostras de Treino: 5463
            - Features Selecionadas: 3

            COMO CARREGAR E USAR:
    ```python
            import joblib

            model = joblib.load("dose_prescrita_results\trained_models_original\elasticnet\ElasticNet_20260326_205654_model.pkl")
            # ⚠️ Pipeline: use dados BRUTOS — normalização é automática
predictions = model.predict(X_test)  # X_test sem escalar

            # Ou com metadata completo:
            model, metadata = ModelTrainer.load_model_complete(
                base_name="ElasticNet_20260326_205654",
                model_dir="dose_prescrita_results/trained_models_original/elasticnet"
            )
    ```
            ======================================================================