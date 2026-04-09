======================================================================
            MODELO SALVO: ElasticNet
            ======================================================================

            Data de Salvamento: 2026-03-20 03:34:47
            Versão: 20260320_033447
            Tipo: Pipeline (Scaler + Modelo)

            ARQUIVOS:
            - Modelo:      ElasticNet_20260320_033447_model.pkl
            - Parâmetros:  ElasticNet_20260320_033447_params.json
            - Metadata:    ElasticNet_20260320_033447_metadata.json
            - Diagnósticos: ElasticNet_20260320_033447_diagnostics.json

            INFORMAÇÕES DO MODELO:
            - MAE (CV):           0.691034694124616
            - Features:           5
            - Amostras de Treino: 6146
            - Features Selecionadas: 4

            COMO CARREGAR E USAR:
    ```python
            import joblib

            model = joblib.load("inr_results\trained_models\elasticnet\ElasticNet_20260320_033447_model.pkl")
            # ⚠️ Pipeline: use dados BRUTOS — normalização é automática
predictions = model.predict(X_test)  # X_test sem escalar

            # Ou com metadata completo:
            model, metadata = ModelTrainer.load_model_complete(
                base_name="ElasticNet_20260320_033447",
                model_dir="inr_results/trained_models/elasticnet"
            )
    ```
            ======================================================================