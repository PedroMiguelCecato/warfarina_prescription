======================================================================
        MODELO SALVO: RandomForest
        ======================================================================

        Data de Salvamento: 2026-03-20 03:34:47
        Versão: 20260320_033447
        Tipo: Modelo

        ARQUIVOS:
        - Modelo:      RandomForest_20260320_033447_model.pkl
        - Parâmetros:  RandomForest_20260320_033447_params.json
        - Metadata:    RandomForest_20260320_033447_metadata.json


        INFORMAÇÕES DO MODELO:
        - MAE (CV):           0.6893548347309405
        - Features:           5
        - Amostras de Treino: 6146


        COMO CARREGAR E USAR:
```python
        import joblib

        model = joblib.load("inr_results\trained_models\randomforest\RandomForest_20260320_033447_model.pkl")
        predictions = model.predict(X_test)

        # Ou com metadata completo:
        model, metadata = ModelTrainer.load_model_complete(
            base_name="RandomForest_20260320_033447",
            model_dir="inr_results/trained_models/randomforest"
        )
```
        ======================================================================