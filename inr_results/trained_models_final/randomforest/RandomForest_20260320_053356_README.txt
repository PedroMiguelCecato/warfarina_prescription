======================================================================
        MODELO SALVO: RandomForest
        ======================================================================

        Data de Salvamento: 2026-03-20 05:33:56
        Versão: 20260320_053356
        Tipo: Modelo

        ARQUIVOS:
        - Modelo:      RandomForest_20260320_053356_model.pkl
        - Parâmetros:  RandomForest_20260320_053356_params.json
        - Metadata:    RandomForest_20260320_053356_metadata.json


        INFORMAÇÕES DO MODELO:
        - MAE (CV):           0.6180647917373683
        - Features:           15
        - Amostras de Treino: 4432


        COMO CARREGAR E USAR:
```python
        import joblib

        model = joblib.load("inr_results\trained_models_final\randomforest\RandomForest_20260320_053356_model.pkl")
        predictions = model.predict(X_test)

        # Ou com metadata completo:
        model, metadata = ModelTrainer.load_model_complete(
            base_name="RandomForest_20260320_053356",
            model_dir="inr_results/trained_models_final/randomforest"
        )
```
        ======================================================================