======================================================================
        MODELO SALVO: RandomForest
        ======================================================================

        Data de Salvamento: 2026-03-26 20:56:54
        Versão: 20260326_205654
        Tipo: Modelo

        ARQUIVOS:
        - Modelo:      RandomForest_20260326_205654_model.pkl
        - Parâmetros:  RandomForest_20260326_205654_params.json
        - Metadata:    RandomForest_20260326_205654_metadata.json


        INFORMAÇÕES DO MODELO:
        - MAE (CV):           1.5743033938351785
        - Features:           7
        - Amostras de Treino: 5463


        COMO CARREGAR E USAR:
```python
        import joblib

        model = joblib.load("dose_prescrita_results\trained_models_original\randomforest\RandomForest_20260326_205654_model.pkl")
        predictions = model.predict(X_test)

        # Ou com metadata completo:
        model, metadata = ModelTrainer.load_model_complete(
            base_name="RandomForest_20260326_205654",
            model_dir="dose_prescrita_results/trained_models_original/randomforest"
        )
```
        ======================================================================