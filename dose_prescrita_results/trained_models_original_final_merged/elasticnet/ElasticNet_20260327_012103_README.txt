======================================================================
            MODELO SALVO: ElasticNet
            ======================================================================

            Data de Salvamento: 2026-03-27 01:21:03
            Versão: 20260327_012103
            Tipo: Pipeline (Scaler + Modelo)

            ARQUIVOS:
            - Modelo:      ElasticNet_20260327_012103_model.pkl
            - Parâmetros:  ElasticNet_20260327_012103_params.json
            - Metadata:    ElasticNet_20260327_012103_metadata.json
            - Diagnósticos: ElasticNet_20260327_012103_diagnostics.json

            INFORMAÇÕES DO MODELO:
            - MAE (CV):           1.189450536228982
            - Features:           19
            - Amostras de Treino: 4002
            - Features Selecionadas: 8

            COMO CARREGAR E USAR:
    ```python
            import joblib

            model = joblib.load("dose_prescrita_results\trained_models_original_final_merged\elasticnet\ElasticNet_20260327_012103_model.pkl")
            # ⚠️ Pipeline: use dados BRUTOS — normalização é automática
predictions = model.predict(X_test)  # X_test sem escalar

            # Ou com metadata completo:
            model, metadata = ModelTrainer.load_model_complete(
                base_name="ElasticNet_20260327_012103",
                model_dir="dose_prescrita_results/trained_models_original_final_merged/elasticnet"
            )
    ```
            ======================================================================