======================================================================
            MODELO SALVO: ElasticNet
            ======================================================================

            Data de Salvamento: 2026-03-20 08:06:03
            Versão: 20260320_080603
            Tipo: Pipeline (Scaler + Modelo)

            ARQUIVOS:
            - Modelo:      ElasticNet_20260320_080603_model.pkl
            - Parâmetros:  ElasticNet_20260320_080603_params.json
            - Metadata:    ElasticNet_20260320_080603_metadata.json
            - Diagnósticos: ElasticNet_20260320_080603_diagnostics.json

            INFORMAÇÕES DO MODELO:
            - MAE (CV):           1.3534207914099696
            - Features:           7
            - Amostras de Treino: 6146
            - Features Selecionadas: 3

            COMO CARREGAR E USAR:
    ```python
            import joblib

            model = joblib.load("dose_prescrita_results\trained_models\elasticnet\ElasticNet_20260320_080603_model.pkl")
            # ⚠️ Pipeline: use dados BRUTOS — normalização é automática
predictions = model.predict(X_test)  # X_test sem escalar

            # Ou com metadata completo:
            model, metadata = ModelTrainer.load_model_complete(
                base_name="ElasticNet_20260320_080603",
                model_dir="dose_prescrita_results/trained_models/elasticnet"
            )
    ```
            ======================================================================