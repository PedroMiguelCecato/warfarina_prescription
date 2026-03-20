======================================================================
            MODELO SALVO: ElasticNet
            ======================================================================

            Data de Salvamento: 2026-03-20 01:52:30
            Versão: 20260320_015230
            Tipo: Pipeline (Scaler + Modelo)

            ARQUIVOS:
            - Modelo:      ElasticNet_20260320_015230_model.pkl
            - Parâmetros:  ElasticNet_20260320_015230_params.json
            - Metadata:    ElasticNet_20260320_015230_metadata.json
            - Diagnósticos: ElasticNet_20260320_015230_diagnostics.json

            INFORMAÇÕES DO MODELO:
            - MAE (CV):           1.2331953866692578
            - Features:           17
            - Amostras de Treino: 4432
            - Features Selecionadas: 12

            COMO CARREGAR E USAR:
    ```python
            import joblib

            model = joblib.load("dose_prescrita_results\trained_models_final\elasticnet\ElasticNet_20260320_015230_model.pkl")
            # ⚠️ Pipeline: use dados BRUTOS — normalização é automática
predictions = model.predict(X_test)  # X_test sem escalar

            # Ou com metadata completo:
            model, metadata = ModelTrainer.load_model_complete(
                base_name="ElasticNet_20260320_015230",
                model_dir="dose_prescrita_results/trained_models_final/elasticnet"
            )
    ```
            ======================================================================