======================================================================
        MODELO SALVO: RandomForest
        ======================================================================

        Data de Salvamento: 2026-03-26 22:56:00
        Versão: 20260326_225600
        Tipo: Modelo

        ARQUIVOS:
        - Modelo:      RandomForest_20260326_225600_model.pkl
        - Parâmetros:  RandomForest_20260326_225600_params.json
        - Metadata:    RandomForest_20260326_225600_metadata.json


        INFORMAÇÕES DO MODELO:
        - MAE (CV):           1.5730378162103242
        - Features:           9
        - Amostras de Treino: 4987


        COMO CARREGAR E USAR:
```python
        import joblib

        model = joblib.load("dose_prescrita_results\trained_models_original_merged\randomforest\RandomForest_20260326_225600_model.pkl")
        predictions = model.predict(X_test)

        # Ou com metadata completo:
        model, metadata = ModelTrainer.load_model_complete(
            base_name="RandomForest_20260326_225600",
            model_dir="dose_prescrita_results/trained_models_original_merged/randomforest"
        )
```
        ======================================================================