======================================================================
        MODELO SALVO: RandomForest
        ======================================================================

        Data de Salvamento: 2026-03-27 01:21:01
        Versão: 20260327_012101
        Tipo: Modelo

        ARQUIVOS:
        - Modelo:      RandomForest_20260327_012101_model.pkl
        - Parâmetros:  RandomForest_20260327_012101_params.json
        - Metadata:    RandomForest_20260327_012101_metadata.json


        INFORMAÇÕES DO MODELO:
        - MAE (CV):           1.3274375330726051
        - Features:           19
        - Amostras de Treino: 4002


        COMO CARREGAR E USAR:
```python
        import joblib

        model = joblib.load("dose_prescrita_results\trained_models_original_final_merged\randomforest\RandomForest_20260327_012101_model.pkl")
        predictions = model.predict(X_test)

        # Ou com metadata completo:
        model, metadata = ModelTrainer.load_model_complete(
            base_name="RandomForest_20260327_012101",
            model_dir="dose_prescrita_results/trained_models_original_final_merged/randomforest"
        )
```
        ======================================================================