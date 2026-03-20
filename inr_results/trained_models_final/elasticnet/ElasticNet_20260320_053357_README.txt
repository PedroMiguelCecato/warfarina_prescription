======================================================================
            MODELO SALVO: ElasticNet
            ======================================================================

            Data de Salvamento: 2026-03-20 05:33:57
            Versão: 20260320_053357
            Tipo: Pipeline (Scaler + Modelo)

            ARQUIVOS:
            - Modelo:      ElasticNet_20260320_053357_model.pkl
            - Parâmetros:  ElasticNet_20260320_053357_params.json
            - Metadata:    ElasticNet_20260320_053357_metadata.json
            - Diagnósticos: ElasticNet_20260320_053357_diagnostics.json

            INFORMAÇÕES DO MODELO:
            - MAE (CV):           0.6174470347008165
            - Features:           15
            - Amostras de Treino: 4432
            - Features Selecionadas: 9

            COMO CARREGAR E USAR:
    ```python
            import joblib

            model = joblib.load("inr_results\trained_models_final\elasticnet\ElasticNet_20260320_053357_model.pkl")
            # ⚠️ Pipeline: use dados BRUTOS — normalização é automática
predictions = model.predict(X_test)  # X_test sem escalar

            # Ou com metadata completo:
            model, metadata = ModelTrainer.load_model_complete(
                base_name="ElasticNet_20260320_053357",
                model_dir="inr_results/trained_models_final/elasticnet"
            )
    ```
            ======================================================================