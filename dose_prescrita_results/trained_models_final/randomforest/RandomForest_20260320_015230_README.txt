======================================================================
        MODELO SALVO: RandomForest
        ======================================================================

        Data de Salvamento: 2026-03-20 01:52:30
        Versão: 20260320_015230
        Tipo: Modelo

        ARQUIVOS:
        - Modelo:      RandomForest_20260320_015230_model.pkl
        - Parâmetros:  RandomForest_20260320_015230_params.json
        - Metadata:    RandomForest_20260320_015230_metadata.json


        INFORMAÇÕES DO MODELO:
        - MAE (CV):           1.322142236686695
        - Features:           17
        - Amostras de Treino: 4432


        COMO CARREGAR E USAR:
```python
        import joblib

        model = joblib.load("dose_prescrita_results\trained_models_final\randomforest\RandomForest_20260320_015230_model.pkl")
        predictions = model.predict(X_test)

        # Ou com metadata completo:
        model, metadata = ModelTrainer.load_model_complete(
            base_name="RandomForest_20260320_015230",
            model_dir="dose_prescrita_results/trained_models_final/randomforest"
        )
```
        ======================================================================