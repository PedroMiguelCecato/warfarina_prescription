======================================================================
            MODELO SALVO: ElasticNet
            ======================================================================

            Data de Salvamento: 2026-03-26 22:56:01
            Versão: 20260326_225601
            Tipo: Pipeline (Scaler + Modelo)

            ARQUIVOS:
            - Modelo:      ElasticNet_20260326_225601_model.pkl
            - Parâmetros:  ElasticNet_20260326_225601_params.json
            - Metadata:    ElasticNet_20260326_225601_metadata.json
            - Diagnósticos: ElasticNet_20260326_225601_diagnostics.json

            INFORMAÇÕES DO MODELO:
            - MAE (CV):           1.402324032060083
            - Features:           9
            - Amostras de Treino: 4987
            - Features Selecionadas: 9

            COMO CARREGAR E USAR:
    ```python
            import joblib

            model = joblib.load("dose_prescrita_results\trained_models_original_merged\elasticnet\ElasticNet_20260326_225601_model.pkl")
            # ⚠️ Pipeline: use dados BRUTOS — normalização é automática
predictions = model.predict(X_test)  # X_test sem escalar

            # Ou com metadata completo:
            model, metadata = ModelTrainer.load_model_complete(
                base_name="ElasticNet_20260326_225601",
                model_dir="dose_prescrita_results/trained_models_original_merged/elasticnet"
            )
    ```
            ======================================================================