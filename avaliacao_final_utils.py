"""Contratos, avaliação retrospectiva e publicação da rodada congelada."""

import hashlib
import io
import json
import os
import platform
import shutil
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from itertools import combinations, product
from pathlib import Path
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd


ROUND_ID = "d8bf4affff4ba0ea67c40e212a1afe9f3cf8390dd8c05858f35f69f5dda835ff"
SPLIT_ID = "346a2f007fb168cb3712671818d8b480506161d13e38cce5be47a54a5717633a"
AUDITORIA_SHA256 = "1134c2c445011f2253700b81069940fa135d75add355b2cc5d24d1be63dc8697"
PROTOCOLO_SHA256 = "29590d766dee77828008c2d30ee69e51f9bc945fd3f18ea1b6a068326f081729"
AUDITORIA = Path("results/auditoria_final/manifesto_artefatos.json")
PROTOCOLO = Path("docs/protocolo_avaliacao_final.json")
SPLIT = Path("data/split_data_training")
DESTINO = Path("results/avaliacao_final")
CONCLUIDA = "AVALIACAO_FINAL_CONCLUIDA"

CLEAN = "df_base_clean"
INCREMENTED = "df_base_incremented"
DATASETS = (CLEAN, INCREMENTED)
ESCOPOS_BASE = dict(zip(DATASETS, ("clean_completa", "incremented_completa")))
PAREADO = "pareado"
MODELOS = ("elasticnet", "randomforest", "lightgbm", "xgboost")
BASELINE = "baseline_dose_atual"
COMPARADORES = (*MODELOS, BASELINE)
ROTULOS_MODELOS = dict(zip(
    COMPARADORES, ("ElasticNet", "RandomForest", "LightGBM", "XGBoost", "Baseline — dose atual")
))
PACOTES = tuple(product(DATASETS, MODELOS))
TARGET = "dose_prescrita"
TOLERANCIA = 1.25
IDS = ("paciente", "record_id", "fonte_dados")
FEATURES_CLEAN = ("dose_atual", "inr", "inr_min", "inr_max", "inr_medio_alvo", "inr_medio_erro")
FEATURES = {
    CLEAN: FEATURES_CLEAN,
    INCREMENTED: (*FEATURES_CLEAN, "month", "inr_lag_1", "inr_lag_2", "inr_lag_3",
                  "inr_lag_4", "inr_roll_window_2", "inr_roll_window_4", "dose_atual_lag_1",
                  "dose_atual_lag_2", "dose_atual_roll_window_2"),
}
HISTORICO = ("history_count", "history_latest_date")
ARQUIVOS_MODELO = ("model.pkl", "metadata.json", "params.json", "trials.csv",
                   "cv_metrics.csv", "cv_predictions.csv")
PLOTS_COMUNS = ("metricas_cv.png", "optuna_hiperparametros.png", "optuna_historico.png")
PLOTS_MODELO = {
    "elasticnet": ("coeficientes.png",),
    "randomforest": ("importancia_features.png",),
    "lightgbm": ("importancia_features.png", "curva_boosting_cv.png"),
    "xgboost": ("importancia_features.png", "curva_boosting_cv.png"),
}
CLASSES = dict(zip(MODELOS, ("Pipeline", "RandomForestRegressor", "LGBMRegressor", "XGBRegressor")))


class ErroAvaliacao(ValueError):
    """A rodada não satisfaz um contrato obrigatório."""


@dataclass(frozen=True)
class PacoteValidado:
    caminho: Path
    sha256: str
    metadata: dict
    params: dict


@dataclass(frozen=True)
class Publicacao:
    manifesto: dict
    tabelas: dict[str, pd.DataFrame]


def _exigir(condicao, mensagem):
    if not condicao:
        raise ErroAvaliacao(mensagem)


def _json_canonico(dados):
    return json.dumps(dados, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")


def _hash_bytes(conteudo):
    return hashlib.sha256(conteudo).hexdigest()


def _hash_arquivo(caminho):
    with caminho.open("rb") as arquivo:
        return hashlib.file_digest(arquivo, "sha256").hexdigest()


def _ler_json(caminho, sha256=None):
    try:
        conteudo = caminho.read_bytes()
    except (OSError, ValueError) as erro:
        raise ErroAvaliacao(f"Falha ao ler {caminho}: {erro}") from erro
    if sha256 is not None:
        _exigir(_hash_bytes(conteudo) == sha256, f"{caminho}: SHA-256 divergente.")
    try:
        dados = json.loads(conteudo)
    except ValueError as erro:
        raise ErroAvaliacao(f"JSON inválido em {caminho}: {erro}") from erro
    _exigir(isinstance(dados, dict), f"{caminho}: JSON deve conter um objeto.")
    return dados


def _caminho_local(raiz, caminho):
    resolvido = (raiz / caminho).resolve()
    _exigir(resolvido.is_relative_to(raiz.resolve()), f"Caminho fora da raiz: {caminho}")
    return resolvido


def _pasta_modelo(dataset, modelo):
    return Path("models") / modelo / dataset / "oficial"


def _inventario_oficial():
    caminhos = {(SPLIT / nome).as_posix(): (None, None)
                for nome in ("configuracao_split.json", "manifesto_pacientes.csv")}
    for dataset in DATASETS:
        for lado in ("train", "test"):
            caminhos[(SPLIT / dataset / f"{lado}.xlsx").as_posix()] = (None, dataset)
    for dataset, modelo in PACOTES:
        pasta = _pasta_modelo(dataset, modelo)
        plots = Path("plots/training") / modelo / dataset / "oficial"
        for nome in ARQUIVOS_MODELO:
            caminhos[(pasta / nome).as_posix()] = (modelo, dataset)
        for nome in (*PLOTS_COMUNS, *PLOTS_MODELO[modelo]):
            caminhos[(plots / nome).as_posix()] = (modelo, dataset)
    return caminhos


def _validar_ids(dados, contexto, campo_rodada="round_id"):
    _exigir(dados.get(campo_rodada) == ROUND_ID, f"{contexto}: Round ID divergente.")
    _exigir(dados.get("split_id") == SPLIT_ID, f"{contexto}: Split ID divergente.")


def _validar_inventario(manifesto, inventario):
    entradas = manifesto.get("arquivos")
    _exigir(isinstance(entradas, list) and len(entradas) == len(inventario),
            f"Manifesto fora do inventário esperado de {len(inventario)} artefatos.")
    vistos = set()
    for entrada in entradas:
        caminho = entrada["caminho"]
        _exigir(caminho in inventario and caminho not in vistos,
                f"Caminho inesperado ou duplicado no manifesto: {caminho}")
        _exigir((entrada["modelo"], entrada["dataset"]) == inventario[caminho],
                f"Identidade de pacote divergente no manifesto: {caminho}")
        vistos.add(caminho)


def _verificar_arquivos(raiz, entradas):
    falhas = []
    for entrada in entradas:
        nome = entrada["caminho"]
        try:
            caminho = _caminho_local(raiz, nome)
            tamanho = caminho.stat().st_size
            digest = _hash_arquivo(caminho)
            if tamanho != entrada["tamanho_bytes"] or digest != entrada["sha256"]:
                falhas.append(f"{nome}: tamanho ou SHA-256 divergente.")
        except (OSError, ErroAvaliacao) as erro:
            falhas.append(f"{nome}: {erro}")
    if falhas:
        total = len(entradas)
        resumo = f"Integridade: {total - len(falhas)}/{total} artefatos verificados."
        raise ErroAvaliacao("\n".join((resumo, *falhas)))


def validar_manifesto_auditoria(raiz):
    """Verifica a âncora e os bytes dos 90 arquivos, sem desserializar modelos ou planilhas."""
    caminho = _caminho_local(raiz, AUDITORIA)
    try:
        conteudo = caminho.read_bytes()
        manifesto = json.loads(conteudo)
    except (OSError, ValueError) as erro:
        raise ErroAvaliacao(f"Falha no manifesto de auditoria: {erro}") from erro
    _validar_ids(manifesto, "Auditoria", "id_rodada_sha256")
    _exigir(_hash_bytes(conteudo) == AUDITORIA_SHA256, "SHA-256 do manifesto de auditoria divergente.")
    _exigir(manifesto["versao_manifesto"] == 1 and manifesto["algoritmo_hash"] == "SHA-256",
            "Versão ou algoritmo do manifesto incompatível.")
    _validar_inventario(manifesto, _inventario_oficial())
    _verificar_arquivos(raiz, manifesto["arquivos"])
    return manifesto


def validar_protocolo(raiz):
    """Exige a versão pré-especificada, inclusive os cortes vindos do treino clean."""
    protocolo = _ler_json(raiz / PROTOCOLO)
    _validar_ids(protocolo, "Protocolo")
    _exigir(_hash_bytes(_json_canonico(protocolo)) == PROTOCOLO_SHA256,
            "Protocolo diferente da versão congelada antes do holdout.")
    return protocolo


def validar_ambiente(protocolo, pacotes=()):
    """Valida versões relevantes à leitura, desserialização e cálculo."""
    esperado = protocolo["ambiente_execucao"]
    observado = {"python": platform.python_version()}
    for biblioteca in esperado.keys() - {"python"}:
        try:
            observado[biblioteca] = version(biblioteca)
        except PackageNotFoundError as erro:
            raise ErroAvaliacao(f"Dependência ausente no kernel: {biblioteca}.") from erro
    desvios = [f"{k}={observado[k]} (esperado {v})" for k, v in esperado.items() if observado[k] != v]
    _exigir(not desvios, "Versões incompatíveis no kernel: " + ", ".join(desvios))
    for pacote in pacotes:
        metadata = pacote.metadata
        essenciais = esperado.keys() - ({"lightgbm", "xgboost"} - {metadata["modelo"]})
        versoes = metadata.get("versoes", {})
        desvios = [k for k in sorted(essenciais) if versoes.get(k) != observado[k]]
        _exigir(not desvios, f"{pacote.caminho}: versões divergentes ou ausentes: {desvios}")
    return dict(sorted(observado.items()))


def _validar_proveniencia_dose(protocolo, config, entradas):
    dose = protocolo["regras_dose"]
    treino = config["datasets"][CLEAN]["train"]
    _exigir(
        dose["sha256_treino_canonico"] == treino["sha256"]
        and dose["n_registros_fonte"] == treino["registros"]
        and dose["sha256_treino_arquivo"] == entradas[dose["fonte"]]["sha256"],
        "A proveniência dos cortes de dose diverge do treino clean congelado.",
    )


def carregar_split_validado(raiz, protocolo, manifesto):
    config = _ler_json(raiz / SPLIT / "configuracao_split.json")
    assinavel = {k: v for k, v in config.items() if k not in {"split_id", "timestamp"}}
    _exigir(config.get("split_id") == SPLIT_ID and _hash_bytes(_json_canonico(assinavel)) == SPLIT_ID,
            "Split ID canônico divergente.")
    _exigir(config["target"] == TARGET and tuple(config["datasets"]) == DATASETS,
            "Alvo ou bases divergentes na configuração do split.")
    entradas = {entrada["caminho"]: entrada for entrada in manifesto["arquivos"]}
    _validar_proveniencia_dose(protocolo, config, entradas)

    caminho = raiz / SPLIT / "manifesto_pacientes.csv"
    conteudo = caminho.read_bytes()
    _exigir(_hash_bytes(conteudo.replace(b"\r\n", b"\n")) == config["manifesto_sha256"],
            "SHA-256 canônico do manifesto de pacientes divergente.")
    pacientes = pd.read_csv(io.BytesIO(conteudo), dtype={
        "paciente": "string", "fonte_dados": "string", "partition": "string",
        "estrato": "string", "validation_fold": "Int64",
    })
    colunas = ("paciente", "fonte_dados", *(f"n_{d}" for d in DATASETS),
               "estrato", "partition", "validation_fold")
    _exigir(tuple(pacientes.columns) == colunas, "Schema inválido no manifesto de pacientes.")
    _exigir(pacientes["paciente"].str.fullmatch(r"P\d{4}").fillna(False).all()
            and pacientes["paciente"].is_unique and pacientes["fonte_dados"].notna().all()
            and pacientes["estrato"].isin(("pouco", "medio", "muito")).all()
            and set(pacientes["partition"]) == {"train", "test"}
            and pacientes["validation_fold"].notna().eq(pacientes["partition"].eq("train")).all(),
            "IDs, origens, estratos, partições ou folds inválidos no manifesto de pacientes.")
    for dataset in DATASETS:
        n = pacientes[f"n_{dataset}"]
        _exigir(n.notna().all() and pd.api.types.is_integer_dtype(n) and n.ge(0).all(),
                f"Contagens inválidas no manifesto de pacientes: {dataset}.")
        for lado in ("train", "test"):
            resumo = config["datasets"][dataset][lado]
            elegiveis = n[pacientes["partition"].eq(lado) & n.gt(0)]
            _exigir((int(elegiveis.sum()), len(elegiveis)) == (resumo["registros"], resumo["pacientes"]),
                    f"Contagens de partição divergentes: {dataset}/{lado}.")
    return config, pacientes


def validar_pacote_modelo(raiz, dataset, modelo, config, manifesto):
    rel = _pasta_modelo(dataset, modelo)
    pasta = _caminho_local(raiz, rel)
    hashes = {e["caminho"]: e["sha256"] for e in manifesto["arquivos"]}
    metadata = _ler_json(pasta / "metadata.json", hashes[(rel / "metadata.json").as_posix()])
    params = _ler_json(pasta / "params.json", hashes[(rel / "params.json").as_posix()])
    treino = config["datasets"][dataset]["train"]
    contexto = f"{modelo}/{dataset}"
    _exigir(metadata.get("split_id") == SPLIT_ID, f"{contexto}: Split ID divergente.")
    esperado = {
        "modelo": modelo, "estimador": CLASSES[modelo], "dataset": dataset, "modo": "oficial",
        "target": TARGET, "features": list(FEATURES[dataset]), "sha256_treino": treino["sha256"],
        "n_registros_treino": treino["registros"], "seed": config["seed"], "n_splits": config["n_splits"],
    }
    for campo, valor in esperado.items():
        _exigir(metadata.get(campo) == valor, f"{contexto}: {campo} divergente em metadata.json.")
    chaves = {"hiperparametros", "fixos_cv", "fixos_fit_final"}
    if modelo == "lightgbm":
        chaves.add("parametros_derivados")
    _exigir(params.keys() == chaves and all(isinstance(params[k], dict) for k in chaves)
            and all(metadata.get(k) == params[k] for k in chaves),
            f"{contexto}: params.json incompatível com os metadados.")
    return PacoteValidado(pasta / "model.pkl", hashes[(rel / "model.pkl").as_posix()], metadata, params)


def _estimador_esperado(modelo):
    if modelo == "lightgbm":
        from lightgbm import LGBMRegressor
        return LGBMRegressor
    if modelo == "xgboost":
        from xgboost import XGBRegressor
        return XGBRegressor
    if modelo == "randomforest":
        from sklearn.ensemble import RandomForestRegressor
        return RandomForestRegressor
    from sklearn.pipeline import Pipeline
    return Pipeline


def carregar_modelo_validado(pacote):
    """Desserializa somente os mesmos bytes conferidos no manifesto."""
    from sklearn.utils.validation import check_is_fitted

    metadata = pacote.metadata
    nome = metadata["modelo"]
    try:
        conteudo = pacote.caminho.read_bytes()
        _exigir(_hash_bytes(conteudo) == pacote.sha256, "SHA-256 do PKL não confere.")
        modelo = joblib.load(io.BytesIO(conteudo))
        _exigir(type(modelo) is _estimador_esperado(nome), "Classe do estimador divergente.")
        check_is_fitted(modelo)
        _exigir(list(modelo.feature_names_in_) == metadata["features"]
                and modelo.n_features_in_ == len(metadata["features"]),
                "Ordem ou quantidade de features divergente no estimador.")

        estimador = modelo
        if nome == "elasticnet":
            from sklearn.linear_model import ElasticNet
            from sklearn.preprocessing import StandardScaler

            _exigir(list(modelo.named_steps) == ["scaler", "model"], "Pipeline ElasticNet inválido.")
            scaler = modelo.named_steps["scaler"]
            estimador = modelo.named_steps["model"]
            _exigir(type(scaler) is StandardScaler and type(estimador) is ElasticNet,
                    "Classes do pipeline ElasticNet divergentes.")
            check_is_fitted(scaler, attributes=["scale_", "mean_", "feature_names_in_"])
            check_is_fitted(estimador, attributes=["coef_"])
            _exigir(list(scaler.feature_names_in_) == metadata["features"],
                    "Ordem das features divergente no scaler.")
        params = pacote.params
        efetivos = {**params["hiperparametros"], **params["fixos_fit_final"]}
        if nome == "lightgbm":
            efetivos.pop("leaf_ratio")
            efetivos.update(params["parametros_derivados"])
        observados = estimador.get_params(deep=False)
        _exigir(all(k in observados and observados[k] == v for k, v in efetivos.items()),
                "Parâmetros efetivos divergem do ajuste final congelado.")
    except Exception as erro:
        raise ErroAvaliacao(f"Modelo inválido ou não carregável em {pacote.caminho}: {erro}") from erro
    return modelo


def _hash_registros(tabela):
    csv = tabela.sort_values("record_id").to_csv(
        index=False, lineterminator="\n", float_format="%.13g",
        date_format="%Y-%m-%dT%H:%M:%S.%f",
    )
    return _hash_bytes(csv.encode("utf-8"))


def _schema_tabela(tabela):
    schema = {}
    for coluna, tipo in tabela.dtypes.items():
        if pd.api.types.is_numeric_dtype(tipo):
            schema[coluna] = "numero"
        elif pd.api.types.is_datetime64_any_dtype(tipo):
            schema[coluna] = "data"
        else:
            schema[coluna] = "texto"
    return schema


def _validar_holdout(tabela, dataset, contrato, pacientes, cobertura):
    _exigir(list(tabela.columns) == contrato["colunas"] and _schema_tabela(tabela) == contrato["schema"],
            f"{dataset}: schema do teste divergente.")
    _exigir(tabela.notna().all().all(), f"{dataset}: teste contém valores ausentes.")
    for coluna, padrao in (("paciente", r"P\d{4}"), ("record_id", r"R\d{6}")):
        _exigir(tabela[coluna].str.fullmatch(padrao).all(), f"{dataset}: {coluna} fora do padrão.")
    _exigir(tabela["record_id"].is_unique, f"{dataset}: record_id duplicado.")
    observados = set(tabela["paciente"])
    pacientes_treino = set(pacientes.loc[pacientes["partition"].eq("train"), "paciente"])
    _exigir(not observados & pacientes_treino, f"{dataset}: paciente compartilhado com treino.")
    teste = contrato["test"]
    _exigir((len(tabela), len(observados)) == (teste["registros"], teste["pacientes"])
            == (cobertura["registros"], cobertura["pacientes"]),
            f"{dataset}: contagem de consultas ou pacientes do teste divergente.")
    contagem = f"n_{dataset}"
    elegiveis = pacientes.loc[pacientes["partition"].eq("test") & pacientes[contagem].gt(0)]
    esperado = elegiveis.set_index("paciente")
    _exigir(observados == set(esperado.index), f"{dataset}: cobertura do manifesto divergente.")
    grupos = tabela.groupby("paciente", sort=True)
    _exigir(grupos.size().eq(esperado[contagem]).all()
            and tabela["fonte_dados"].eq(tabela["paciente"].map(esperado["fonte_dados"])).all(),
            f"{dataset}: contagem ou origem de pacientes diverge do manifesto.")
    colunas_numericas = [k for k, v in contrato["schema"].items() if v == "numero"]
    _exigir(np.isfinite(tabela[colunas_numericas].to_numpy(dtype=float)).all(),
            f"{dataset}: valores numéricos não finitos.")
    _exigir(tabela["inr_min"].le(tabela["inr_max"]).all(), f"{dataset}: limites de INR invertidos.")
    if dataset == INCREMENTED:
        historico = tabela["history_count"]
        _exigir(historico.ge(4).all() and historico.mod(1).eq(0).all()
                and tabela["history_latest_date"].lt(tabela["test_data"]).all()
                and tabela["month"].eq(tabela["test_data"].dt.month).all(),
                f"{dataset}: contrato de histórico ou mês divergente.")
    _exigir(_hash_registros(tabela) == teste["sha256"], f"{dataset}: hash canônico do teste divergente.")


def carregar_testes_validados(raiz, config, pacientes, protocolo):
    """Abre as duas planilhas apenas depois do preflight de arquivos e modelos."""
    testes = {}
    for dataset in DATASETS:
        caminho = _caminho_local(raiz, protocolo["datasets"][dataset]["holdout"])
        tabela = pd.read_excel(caminho, sheet_name="dados", dtype=dict.fromkeys(IDS, "string"))
        _validar_holdout(tabela, dataset, config["datasets"][dataset],
                         pacientes, protocolo["escopos"][ESCOPOS_BASE[dataset]])
        testes[dataset] = tabela.sort_values("record_id").reset_index(drop=True)
    return testes


def validar_pareamento(testes, cobertura):
    """Valida a interseção um-para-um e devolve os IDs pareados em ordem estável."""
    clean = testes[CLEAN].set_index("record_id")
    incremented = testes[INCREMENTED].set_index("record_id").sort_index()
    _exigir(clean.index.is_unique and incremented.index.is_unique, "Pareamento contém record_id duplicado.")
    ids = incremented.index
    _exigir(ids.isin(clean.index).all(), "O teste incremented contém record_id ausente em clean.")
    _exigir((len(ids), incremented["paciente"].nunique()) == (cobertura["registros"], cobertura["pacientes"]),
            "Cobertura pareada divergente.")
    clean = clean.loc[ids]
    for coluna in ("paciente", "test_data", "fonte_dados", TARGET, "dose_atual", *FEATURES_CLEAN[1:]):
        if coluna in FEATURES_CLEAN[1:]:
            igual = np.isclose(clean[coluna], incremented[coluna], rtol=1e-12, atol=1e-12)
        else:
            igual = clean[coluna].eq(incremented[coluna]).fillna(False).to_numpy(dtype=bool)
        _exigir(igual.all(), f"Pareamento inconsistente em {coluna}: {list(ids[~igual][:5])}")
    _exigir(incremented["history_count"].ge(4).all()
            and incremented["history_latest_date"].lt(incremented["test_data"]).all(),
            "Histórico inelegível no recorte pareado.")
    return ids


def construir_X(tabela, dataset, features):
    _exigir(tuple(features) == FEATURES[dataset], f"{dataset}: ordem de features divergente.")
    _exigir(tabela.columns.is_unique and set(features).issubset(tabela), f"{dataset}: features ausentes ou duplicadas.")
    matriz = tabela.loc[:, list(features)]
    _exigir(all(pd.api.types.is_numeric_dtype(dtype) for dtype in matriz.dtypes)
            and np.isfinite(matriz.to_numpy(dtype=float)).all(),
            f"{dataset}: features não numéricas ou não finitas.")
    return matriz


def _niveis_dose(protocolo):
    cortes = protocolo["regras_dose"]
    return ("baixa", "alta") if cortes["q1"] == cortes["q2"] else ("baixa", "media", "alta")


def preparar_consultas(testes, ids_pareados, protocolo):
    consultas = {}
    for dataset in DATASETS:
        teste = testes[dataset]
        colunas = ["record_id", "paciente", "test_data", "fonte_dados", TARGET, *FEATURES[dataset]]
        if dataset == INCREMENTED:
            colunas.extend(HISTORICO)
        quadro = teste[colunas].copy()
        quadro.insert(0, "dataset", dataset)
        quadro["elegivel_pareado"] = quadro["record_id"].isin(ids_pareados)
        quadro["faixa_inr"] = np.select(
            [quadro["inr"].lt(quadro["inr_min"]), quadro["inr"].gt(quadro["inr_max"])],
            ["abaixo", "acima"], default="dentro",
        )
        dose = quadro[TARGET]
        cortes = protocolo["regras_dose"]
        quadro["faixa_dose"] = np.select(
            [dose.le(cortes["q1"]), dose.le(cortes["q2"])], ["baixa", "media"], default="alta",
        )
        consultas[dataset] = quadro.sort_values("record_id").reset_index(drop=True)
    return consultas


def _predicoes_de_modelo(tabela, dataset, modelo, predito):
    predito = np.asarray(predito, dtype=np.float64)
    _exigir(predito.shape == (len(tabela),) and np.isfinite(predito).all(),
            f"{modelo}/{dataset}: predições inválidas.")
    residuo = predito - tabela[TARGET].to_numpy(dtype=float)
    _exigir(np.isfinite(residuo).all(), f"{modelo}/{dataset}: resíduos não finitos.")
    return pd.DataFrame({
        "dataset": dataset,
        "record_id": tabela["record_id"].to_numpy(),
        "modelo": modelo,
        "predito": predito,
        "residuo": residuo,
        "erro_abs": np.abs(residuo),
        "dentro_1_25": np.abs(residuo) <= TOLERANCIA,
        "tipo_comparador": "baseline" if modelo == BASELINE else "modelo",
    })


def organizar_predicoes_por_escopo(consultas, predicoes):
    blocos = []
    for dataset in DATASETS:
        quadro = predicoes[dataset].merge(consultas[dataset], on=["dataset", "record_id"], validate="many_to_one")
        blocos.extend([
            quadro.assign(escopo=ESCOPOS_BASE[dataset]),
            quadro.loc[quadro["elegivel_pareado"]].assign(escopo=PAREADO),
        ])
    return pd.concat(blocos, ignore_index=True)


CAMPOS_METRICAS = (
    "mae", "rmse", "r2", "mediana_erro_absoluto", "p90_erro_absoluto", "p95_erro_absoluto",
    "bias", "pct_subestimacao", "pct_superestimacao", "pct_igualdade", "pct_erro_absoluto_le_1_25",
)
CHAVE_MODELO = ("escopo", "dataset", "modelo")
CONTAGENS = ("n_consultas", "n_pacientes")


def calcular_metricas(real, predito, pacientes):
    """Métricas por consulta. Percentuais em 0–100 e R² indefinido como nulo."""
    y = np.asarray(real, dtype=float)
    previsto = np.asarray(predito, dtype=float)
    n = len(y)
    _exigir(y.ndim == 1 and previsto.shape == y.shape and len(pacientes) == n,
            "As métricas exigem entradas alinhadas por consulta.")
    _exigir(np.isfinite(y).all() and np.isfinite(previsto).all(), "Alvo ou predição não finito.")
    contagens = {"n_consultas": n, "n_pacientes": len(set(pacientes))}
    if n == 0:
        return {**contagens, **dict.fromkeys(CAMPOS_METRICAS, np.nan)}

    residuo = previsto - y
    absoluto = np.abs(residuo)
    mediana, p90, p95 = np.quantile(absoluto, [0.50, 0.90, 0.95], method="linear")
    soma_quadrados = np.dot(residuo, residuo)
    r2 = np.nan
    if n >= 2 and np.any(y != y[0]):
        centro = y - y.mean()
        r2 = 1 - soma_quadrados / np.dot(centro, centro)
    return {
        **contagens,
        "mae": absoluto.mean(),
        "rmse": np.sqrt(soma_quadrados / n),
        "r2": r2,
        "mediana_erro_absoluto": mediana,
        "p90_erro_absoluto": p90,
        "p95_erro_absoluto": p95,
        "bias": residuo.mean(),
        "pct_subestimacao": 100 * np.count_nonzero(residuo < 0) / n,
        "pct_superestimacao": 100 * np.count_nonzero(residuo > 0) / n,
        "pct_igualdade": 100 * np.count_nonzero(residuo == 0) / n,
        "pct_erro_absoluto_le_1_25": 100 * np.count_nonzero(absoluto <= TOLERANCIA) / n,
    }


def _metricas_grupo(quadro):
    return calcular_metricas(quadro[TARGET], quadro["predito"], quadro["paciente"])


def calcular_metricas_teste(analise):
    return pd.DataFrame([
        {**dict(zip(CHAVE_MODELO, chave)), **_metricas_grupo(quadro)}
        for chave, quadro in analise.groupby(list(CHAVE_MODELO), sort=True)
    ])


def calcular_metricas_por_paciente(analise):
    chaves = (*CHAVE_MODELO, "paciente")
    linhas = []
    for chave, quadro in analise.groupby(list(chaves), sort=True):
        metricas = _metricas_grupo(quadro)
        pior = quadro.sort_values(["erro_abs", "record_id"], ascending=[False, True]).iloc[0]
        linhas.append({
            **dict(zip(chaves, chave)),
            "n_consultas": metricas["n_consultas"],
            "mae": metricas["mae"],
            "rmse": metricas["rmse"],
            "bias": metricas["bias"],
            "mediana_residuo": quadro["residuo"].median(),
            "mediana_erro_absoluto": metricas["mediana_erro_absoluto"],
            "maior_erro_absoluto": pior["erro_abs"],
            "record_id_maior_erro": pior["record_id"],
        })
    return pd.DataFrame(linhas)


def calcular_metricas_por_estrato(analise, protocolo):
    estratos = {"inr": ("abaixo", "dentro", "acima"), "dose": _niveis_dose(protocolo)}
    linhas = []
    for chave, quadro in analise.groupby(list(CHAVE_MODELO), sort=True):
        for estrato, niveis in estratos.items():
            for nivel in niveis:
                grupo = quadro.loc[quadro[f"faixa_{estrato}"].eq(nivel)]
                linhas.append({**dict(zip(CHAVE_MODELO, chave)), "estrato": estrato, "nivel": nivel,
                               **_metricas_grupo(grupo)})
    return pd.DataFrame(linhas)


def calcular_comparacao_pareada(analise):
    chaves = ["record_id", "paciente", "modelo"]
    campos = [*chaves, "predito", "erro_abs"]
    pareado = analise.loc[analise["escopo"].eq(PAREADO)]
    clean = pareado.loc[pareado["dataset"].eq(CLEAN), campos]
    incremented = pareado.loc[pareado["dataset"].eq(INCREMENTED), campos]
    registros = clean.merge(incremented, on=chaves, suffixes=("_clean", "_incremented"), validate="one_to_one")
    _exigir(len(registros) == len(clean) == len(incremented), "Predições pareadas não cobrem as mesmas consultas.")
    registros = registros.assign(
        escopo=PAREADO, dataset_clean=CLEAN, dataset_incremented=INCREMENTED,
        delta_erro=registros["erro_abs_incremented"] - registros["erro_abs_clean"],
    )
    _exigir(registros.loc[registros["modelo"].eq(BASELINE), "delta_erro"].eq(0).all(),
            "O delta da baseline deve ser zero no pareado.")
    pacientes = registros.groupby(["paciente", "modelo"], as_index=False, sort=True).agg(
        n_consultas=("record_id", "size"),
        mae_clean=("erro_abs_clean", "mean"),
        mae_incremented=("erro_abs_incremented", "mean"),
    )
    pacientes = pacientes.assign(
        escopo=PAREADO, dataset_clean=CLEAN, dataset_incremented=INCREMENTED,
        delta_mae=pacientes["mae_incremented"] - pacientes["mae_clean"],
    )
    return registros, pacientes


def _maes_reamostrados(somas, contagens, sorteios):
    pesos = np.zeros((len(sorteios), len(contagens)), dtype=np.int64)
    np.add.at(pesos, (np.arange(len(sorteios))[:, None], sorteios), 1)
    return (pesos @ somas) / (pesos @ contagens)[:, None]


def _contrastes(datasets):
    for dataset in datasets:
        for modelo in COMPARADORES:
            yield "MAE", (dataset, modelo), None
        for modelo in MODELOS:
            yield "modelo_vs_baseline", (dataset, modelo), (dataset, BASELINE)
        for a, b in combinations(MODELOS, 2):
            yield "algoritmo_vs_algoritmo", (dataset, a), (dataset, b)
    if len(datasets) == 2:
        for modelo in COMPARADORES:
            yield "incremented_vs_clean", (INCREMENTED, modelo), (CLEAN, modelo)


def bootstrap_por_paciente(analise, protocolo):
    """IC percentil do MAE por consulta, reamostrando pacientes como blocos."""
    linhas = []
    n_bootstrap = protocolo["n_bootstrap"]
    seed = protocolo["seed"]
    nivel = protocolo["confidence_level"]
    metodo = protocolo["bootstrap"]["metodo"]
    limites = [(1 - nivel) / 2, (1 + nivel) / 2]
    for escopo, stream in protocolo["bootstrap"]["stream_por_escopo"].items():
        quadro = analise.loc[analise["escopo"].eq(escopo)]
        datasets = protocolo["escopos"][escopo]["datasets"]
        erros = quadro.pivot(index=["paciente", "record_id"], columns=["dataset", "modelo"], values="erro_abs")
        colunas = pd.MultiIndex.from_product([datasets, COMPARADORES], names=["dataset", "modelo"])
        erros = erros.reindex(columns=colunas).sort_index()
        _exigir(len(erros) > 0 and erros.notna().all().all(), f"{escopo}: painel de bootstrap incompleto.")
        grupos = erros.groupby(level="paciente", sort=True)
        contagens = grupos.size().to_numpy(dtype=np.int64)
        somas = grupos.sum().to_numpy(dtype=float)
        n_pacientes = len(contagens)
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed, spawn_key=(stream,))))
        sorteios = rng.integers(0, n_pacientes, size=(n_bootstrap, n_pacientes))
        replicas = _maes_reamostrados(somas, contagens, sorteios)
        estimativas = somas.sum(axis=0) / len(erros)
        posicao = {chave: i for i, chave in enumerate(colunas)}
        for estimando, a, b in _contrastes(datasets):
            amostra = replicas[:, posicao[a]]
            pontual = estimativas[posicao[a]]
            if b is not None:
                amostra = amostra - replicas[:, posicao[b]]
                pontual -= estimativas[posicao[b]]
            inferior, superior = np.quantile(amostra, limites, method="linear")
            dataset_b, modelo_b = b if b is not None else (None, None)
            linhas.append({
                "escopo": escopo, "estimando": estimando,
                "dataset_a": a[0], "modelo_a": a[1], "dataset_b": dataset_b, "modelo_b": modelo_b,
                "estimativa_mg": pontual, "ic_inf_mg": inferior, "ic_sup_mg": superior,
                "n_consultas": len(erros), "n_pacientes": n_pacientes, "seed": seed, "stream": stream,
                "n_bootstrap": n_bootstrap, "confidence_level": nivel, "metodo": metodo,
            })
    return pd.DataFrame(linhas)


def _valores_interpretacao(modelo, nome, features):
    if nome == "elasticnet":
        return modelo.named_steps["model"].coef_, "coeficiente_padronizado", "mg por desvio padrão de treino"
    if nome == "lightgbm":
        _exigir(modelo.booster_.feature_name() == list(features), "LightGBM: nomes internos de features divergentes.")
        return modelo.booster_.feature_importance(importance_type="gain"), "gain_total", "escala interna de gain"
    if nome == "xgboost":
        booster = modelo.get_booster()
        ganhos = booster.get_score(importance_type="gain")
        _exigir(booster.feature_names == list(features) and set(ganhos).issubset(features),
                "XGBoost: mapeamento de feature para gain divergente.")
        valores = np.array([ganhos.get(feature, 0.0) for feature in features])
        if valores.sum() > 0:
            valores /= valores.sum()
        _exigir(np.allclose(valores, modelo.feature_importances_, rtol=1e-6, atol=1e-8),
                "XGBoost: gain normalizado divergente do estimador.")
        return valores, "gain_normalizado", "parcela adimensional"
    return modelo.feature_importances_, "reducao_impureza_normalizada", "parcela adimensional"


def extrair_interpretacao(modelos):
    linhas = []
    for dataset, nome in PACOTES:
        modelo = modelos[dataset, nome]
        features = FEATURES[dataset]
        _exigir(tuple(modelo.feature_names_in_) == features, f"{dataset}/{nome}: features de interpretação divergentes.")
        valores, criterio, unidade = _valores_interpretacao(modelo, nome, features)
        valores = np.asarray(valores, dtype=float)
        _exigir(valores.shape == (len(features),) and np.isfinite(valores).all(),
                f"{dataset}/{nome}: valores de interpretação inválidos.")
        ordem = np.argsort(-np.abs(valores), kind="stable")
        for ranking, i in enumerate(ordem, start=1):
            linhas.append({
                "dataset": dataset, "modelo": nome, "feature": features[i], "posicao_feature": int(i) + 1,
                "ranking_magnitude": ranking, "criterio": criterio, "unidade": unidade,
                "valor": valores[i], "magnitude": abs(valores[i]),
            })
    return pd.DataFrame(linhas)


def _identidade(protocolo, manifesto):
    return {
        "round_id": protocolo["round_id"],
        "split_id": protocolo["split_id"],
        "manifesto_auditoria_sha256": protocolo["manifesto_auditoria_sha256"],
        "protocolo_sha256": _hash_bytes(_json_canonico(protocolo)),
        "timestamp_auditoria": manifesto["timestamp_auditoria"],
    }


def _staging(destino):
    return destino.with_name(f".{destino.name}.staging")


def _remover_pasta_propria(pasta):
    _exigir(pasta.resolve() == pasta.parent.resolve() / pasta.name
            and not pasta.is_symlink() and not pasta.is_junction(),
            f"Pasta de trabalho redirecionada: {pasta}.")
    shutil.rmtree(pasta)


@contextmanager
def _pasta_temporaria(pai, prefixo):
    # A pasta herda as permissões do workspace, incluindo no Windows.
    pasta = pai.resolve() / f"{prefixo}{uuid4().hex}"
    pasta.mkdir()
    try:
        yield pasta
    finally:
        _remover_pasta_propria(pasta)


@contextmanager
def _bloquear_escrita(destino):
    trava = destino.with_name(f".{destino.name}.lock")
    try:
        trava.mkdir()
    except FileExistsError as erro:
        raise ErroAvaliacao(
            f"Execução em andamento ou interrompida ({trava}). "
            "Confirme se há outro kernel ativo antes de qualquer recuperação."
        ) from erro
    try:
        yield
    finally:
        trava.rmdir()


def _gravar_json(caminho, dados):
    temporario = caminho.with_suffix(".tmp")
    conteudo = json.dumps(dados, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    with temporario.open("w", encoding="utf-8", newline="\n") as arquivo:
        arquivo.write(conteudo)
        arquivo.flush()
        os.fsync(arquivo.fileno())
    temporario.replace(caminho)


def _abrir_staging(destino, identidade):
    pasta = _staging(destino)
    _exigir(not pasta.is_symlink() and not pasta.is_junction(), f"Staging redirecionado: {pasta}.")
    assinatura = pasta / "lote.json"
    if pasta.exists():
        _exigir(_ler_json(assinatura) == identidade, f"Identidade do staging inválida: {pasta}.")
    else:
        pasta.mkdir()
        _gravar_json(assinatura, identidade)
    return pasta


def _ler_checkpoint(caminho, identidade, dataset, modelo, tabela):
    checkpoint = _ler_json(caminho)
    _exigir(checkpoint.get("status") == "concluido",
            f"Inferência interrompida ou ambígua em {caminho}. "
            "Preserve o staging e confirme o estado da chamada antes de recomeçar.")
    dados = checkpoint["dados"]
    _exigir(_hash_bytes(_json_canonico(dados)) == checkpoint.get("sha256")
            and dados["identidade"] == identidade and dados["dataset"] == dataset and dados["modelo"] == modelo
            and dados["record_ids"] == tabela["record_id"].tolist(),
            f"Checkpoint incompatível ou corrompido: {caminho}.")
    return _predicoes_de_modelo(tabela, dataset, modelo, dados["predito"])


def gerar_predicoes_oficiais(destino, testes, modelos, protocolo, manifesto, ambiente):
    """Retoma checkpoints verificados ou faz uma chamada vetorizada por pacote."""
    identidade = _identidade(protocolo, manifesto)
    _exigir(set(modelos) == set(PACOTES), "Conjunto incompleto de modelos para inferência.")
    matrizes = {dataset: construir_X(testes[dataset], dataset, FEATURES[dataset]) for dataset in DATASETS}
    with _bloquear_escrita(destino):
        existente = carregar_publicacao_existente(destino, protocolo, manifesto, ambiente)
        if existente is not None:
            return None, existente
        pasta = _abrir_staging(destino, identidade)
        caminhos = {(d, m): pasta / f"{d}__{m}.json" for d, m in PACOTES}
        # Conferir todo o estado salvo antes de iniciar uma nova chamada.
        quadros = {
            (dataset, modelo): _ler_checkpoint(caminho, identidade, dataset, modelo, testes[dataset])
            for (dataset, modelo), caminho in caminhos.items() if caminho.exists()
        }
        for (dataset, modelo), caminho in caminhos.items():
            if (dataset, modelo) in quadros:
                continue
            _gravar_json(caminho, {"status": "iniciado"})
            predito = modelos[dataset, modelo].predict(matrizes[dataset])
            quadro = _predicoes_de_modelo(testes[dataset], dataset, modelo, predito)
            dados = {
                "identidade": identidade, "dataset": dataset, "modelo": modelo,
                "record_ids": quadro["record_id"].tolist(), "predito": quadro["predito"].tolist(),
            }
            _gravar_json(caminho, {
                "status": "concluido", "dados": dados, "sha256": _hash_bytes(_json_canonico(dados)),
            })
            quadros[dataset, modelo] = quadro

    predicoes = {}
    for dataset in DATASETS:
        baseline = _predicoes_de_modelo(testes[dataset], dataset, BASELINE, testes[dataset]["dose_atual"])
        predicoes[dataset] = pd.concat([*(quadros[dataset, modelo] for modelo in MODELOS), baseline],
                                       ignore_index=True)
    return predicoes, None


LINHAGEM = ("round_id", "split_id", "timestamp_utc")
CHAVE_PREDICAO = ("dataset", "record_id", "modelo")
CHAVE_BOOTSTRAP = ("escopo", "estimando", "dataset_a", "modelo_a", "dataset_b", "modelo_b")
COLUNAS_PREVISAO = (*CHAVE_PREDICAO, "predito", "residuo", "erro_abs", "dentro_1_25", "tipo_comparador")
COLUNAS_PAREADO = ("escopo", "dataset_clean", "dataset_incremented", "modelo", "paciente")
COLUNAS_PACIENTE = (
    *CHAVE_MODELO, "paciente", "n_consultas", "mae", "rmse", "bias", "mediana_residuo",
    "mediana_erro_absoluto", "maior_erro_absoluto", "record_id_maior_erro",
)
COLUNAS_BOOTSTRAP = (
    *CHAVE_BOOTSTRAP, "estimativa_mg", "ic_inf_mg", "ic_sup_mg", *CONTAGENS, "seed", "stream",
    "n_bootstrap", "confidence_level", "metodo",
)
COLUNAS_INTERPRETACAO = (
    "dataset", "modelo", "feature", "posicao_feature", "ranking_magnitude", "criterio", "unidade", "valor", "magnitude",
)
SUFIXOS = dict(zip(DATASETS, ("clean", "incremented")))
DATAS_CSV = ("test_data", "history_latest_date")
INTEIROS_CSV = (
    *CONTAGENS, "history_count", "month", "seed", "stream", "n_bootstrap", "posicao_feature", "ranking_magnitude",
)
BOOL_CSV = ("elegivel_pareado", "dentro_1_25")
FLOATS_CSV = set(FEATURES[INCREMENTED]) | set(CAMPOS_METRICAS) | {
    TARGET, "predito", "residuo", "erro_abs", "mediana_residuo", "maior_erro_absoluto",
    "predito_clean", "erro_abs_clean", "predito_incremented", "erro_abs_incremented", "delta_erro",
    "mae_clean", "mae_incremented", "delta_mae", "estimativa_mg", "ic_inf_mg", "ic_sup_mg",
    "confidence_level", "valor", "magnitude",
}


def _esquemas_saida():
    esquemas = {}
    for dataset, sufixo in SUFIXOS.items():
        historico = HISTORICO if dataset == INCREMENTED else ()
        consultas = ("dataset", "record_id", "paciente", "test_data", "fonte_dados", TARGET,
                     *FEATURES[dataset], *historico, "elegivel_pareado", "faixa_inr", "faixa_dose")
        esquemas[f"consultas_teste_{sufixo}.csv"] = (consultas, ("dataset", "record_id"))
        esquemas[f"predicoes_teste_{sufixo}.csv"] = (COLUNAS_PREVISAO, CHAVE_PREDICAO)
    esquemas.update({
        "metricas_teste.csv": ((*CHAVE_MODELO, *CONTAGENS, *CAMPOS_METRICAS), CHAVE_MODELO),
        "metricas_por_paciente.csv": (COLUNAS_PACIENTE, (*CHAVE_MODELO, "paciente")),
        "metricas_por_estrato.csv": ((*CHAVE_MODELO, "estrato", "nivel", *CONTAGENS, *CAMPOS_METRICAS),
                                    (*CHAVE_MODELO, "estrato", "nivel")),
        "comparacao_pareada_registros.csv": (
            (*COLUNAS_PAREADO, "record_id", "predito_clean", "erro_abs_clean", "predito_incremented",
             "erro_abs_incremented", "delta_erro"), ("record_id", "modelo"),
        ),
        "comparacao_pareada_pacientes.csv": (
            (*COLUNAS_PAREADO, "n_consultas", "mae_clean", "mae_incremented", "delta_mae"), ("paciente", "modelo"),
        ),
        "bootstrap_metricas.csv": (COLUNAS_BOOTSTRAP, CHAVE_BOOTSTRAP),
        "interpretacao_modelos.csv": (COLUNAS_INTERPRETACAO, ("dataset", "modelo", "feature")),
    })
    return esquemas


def montar_tabelas(consultas, predicoes, metricas, por_paciente, por_estrato, pares, bootstrap, interpretacao):
    tabelas = {}
    for dataset, sufixo in SUFIXOS.items():
        tabelas[f"consultas_teste_{sufixo}.csv"] = consultas[dataset]
        tabelas[f"predicoes_teste_{sufixo}.csv"] = predicoes[dataset]
    tabelas.update({
        "metricas_teste.csv": metricas,
        "metricas_por_paciente.csv": por_paciente,
        "metricas_por_estrato.csv": por_estrato,
        "comparacao_pareada_registros.csv": pares[0],
        "comparacao_pareada_pacientes.csv": pares[1],
        "bootstrap_metricas.csv": bootstrap,
        "interpretacao_modelos.csv": interpretacao,
    })
    return tabelas


def _tipo_csv(campo):
    if campo in DATAS_CSV:
        return "datetime64[ns]"
    if campo in INTEIROS_CSV:
        return "int64"
    if campo in BOOL_CSV:
        return "bool"
    if campo in FLOATS_CSV:
        return "float64"
    return "string"


def _contrato_csv(colunas, chave):
    campos = (*LINHAGEM, *colunas)
    return {"colunas": list(campos), "chave": list(chave),
            "tipos": {campo: _tipo_csv(campo) for campo in campos}}


def _validar_campos_csv(caminho, tabela, contrato, linhagem):
    _exigir(list(tabela) == contrato["colunas"] and not tabela.duplicated(contrato["chave"]).any(),
            f"{caminho.name}: colunas ou chaves inválidas.")
    _exigir(all(tabela[c].eq(v).fillna(False).all() for c, v in linhagem.items()),
            f"{caminho.name}: linhagem divergente.")
    nulos_permitidos = {"r2"}
    if caminho.name == "metricas_por_estrato.csv":
        grupos_vazios = tabela["n_consultas"].eq(0)
        _exigir(tabela.loc[grupos_vazios, list(CAMPOS_METRICAS)].isna().all().all(),
                "Estrato vazio deve ter métricas nulas.")
        tabela = tabela.loc[~grupos_vazios]
    if caminho.name == "bootstrap_metricas.csv":
        nulos_permitidos.update(("dataset_b", "modelo_b"))
    obrigatorias = [c for c in tabela if c not in nulos_permitidos]
    floats = [c for c in tabela if contrato["tipos"][c] == "float64"]
    _exigir(tabela[obrigatorias].notna().all().all() and not np.isinf(tabela[floats]).any().any(),
            f"{caminho.name}: nulo inesperado ou infinito.")


def _ler_csv_validado(caminho, entrada, contrato, linhagem):
    _exigir(all(entrada.get(k) == v for k, v in contrato.items()),
            f"{caminho.name}: contrato incompatível no manifesto.")
    dtypes = {c: t for c, t in contrato["tipos"].items() if c not in DATAS_CSV}
    try:
        _exigir(caminho.stat().st_size == entrada["tamanho_bytes"] and _hash_arquivo(caminho) == entrada["sha256"],
                f"{caminho.name}: tamanho ou SHA-256 divergente.")
        # O parser C do pandas 3.1.1 já usa precisão de ida e volta por padrão.
        tabela = pd.read_csv(caminho, dtype=dtypes, engine="c", keep_default_na=False, na_values=[""])
        for coluna in tabela.columns.intersection(DATAS_CSV):
            tabela[coluna] = pd.to_datetime(tabela[coluna], format="ISO8601").astype("datetime64[ns]")
    except (OSError, ValueError) as erro:
        raise ErroAvaliacao(f"Publicação inválida em {caminho}: {erro}") from erro
    _exigir(len(tabela) == entrada["linhas"], f"{caminho.name}: contagem de linhas divergente.")
    _validar_campos_csv(caminho, tabela, contrato, linhagem)
    return tabela


def _conferir_chaves(tabela, colunas, esperadas, contexto):
    chaves = tabela[list(colunas)].itertuples(index=False, name=None)
    _exigir({tuple(None if pd.isna(v) else v for v in chave) for chave in chaves} == esperadas,
            f"{contexto}: chaves publicadas incompatíveis com as coortes.")


def _validar_cobertura_publicada(tabelas, protocolo):
    consultas, predicoes = {}, {}
    for dataset, sufixo in SUFIXOS.items():
        consulta = tabelas[f"consultas_teste_{sufixo}.csv"]
        previsao = tabelas[f"predicoes_teste_{sufixo}.csv"]
        cobertura = protocolo["escopos"][ESCOPOS_BASE[dataset]]
        _exigir((len(consulta), consulta["paciente"].nunique()) == (cobertura["registros"], cobertura["pacientes"])
                and consulta["dataset"].eq(dataset).all() and consulta["record_id"].is_unique
                and consulta["paciente"].str.fullmatch(r"P\d{4}").all()
                and consulta["record_id"].str.fullmatch(r"R\d{6}").all(),
                f"{dataset}: cobertura publicada incompatível.")
        _conferir_chaves(previsao, CHAVE_PREDICAO, set(product([dataset], consulta["record_id"], COMPARADORES)), dataset)
        chaves = consulta.set_index("record_id")
        residuo = previsao["predito"] - previsao["record_id"].map(chaves[TARGET])
        baseline = previsao.loc[previsao["modelo"].eq(BASELINE)]
        _exigir(residuo.eq(previsao["residuo"]).all() and residuo.abs().eq(previsao["erro_abs"]).all()
                and residuo.abs().le(TOLERANCIA).eq(previsao["dentro_1_25"]).all()
                and baseline["predito"].eq(baseline["record_id"].map(chaves["dose_atual"])).all()
                and previsao["tipo_comparador"].eq(np.where(previsao["modelo"].eq(BASELINE), "baseline", "modelo")).all(),
                f"{dataset}: resíduos, tolerância ou baseline inconsistentes.")
        consultas[dataset], predicoes[dataset] = consulta, previsao
    ids = validar_pareamento(consultas, protocolo["escopos"][PAREADO])
    rotulos = preparar_consultas(consultas, ids, protocolo)
    for dataset, consulta in consultas.items():
        campos = ["elegivel_pareado", "faixa_inr", "faixa_dose"]
        _exigir(consulta.sort_values("record_id")[campos].reset_index(drop=True).eq(rotulos[dataset][campos]).all().all(),
                f"{dataset}: estratos ou elegibilidade publicados divergentes.")
    return consultas, predicoes


def _validar_agregados(tabelas, consultas, protocolo):
    escopos = protocolo["escopos"]
    metricas = tabelas["metricas_teste.csv"]
    pacientes = tabelas["metricas_por_paciente.csv"]
    estratos = tabelas["metricas_por_estrato.csv"]
    bootstrap = tabelas["bootstrap_metricas.csv"]
    _conferir_chaves(metricas, CHAVE_MODELO,
                     {(e, d, m) for e, s in escopos.items() for d in s["datasets"] for m in COMPARADORES}, "Métricas")
    for escopo, cobertura in escopos.items():
        quadro = metricas.loc[metricas["escopo"].eq(escopo)]
        _exigir(quadro["n_consultas"].eq(cobertura["registros"]).all()
                and quadro["n_pacientes"].eq(cobertura["pacientes"]).all(),
                f"{escopo}: denominadores das métricas divergentes.")
        esperados = set()
        for dataset in cobertura["datasets"]:
            consulta = consultas[dataset]
            if escopo == PAREADO:
                consulta = consulta.loc[consulta["elegivel_pareado"]]
            esperados.update(product([escopo], [dataset], COMPARADORES, consulta["paciente"].unique()))
        _conferir_chaves(pacientes.loc[pacientes["escopo"].eq(escopo)], (*CHAVE_MODELO, "paciente"),
                         esperados, f"{escopo}: métricas por paciente")
    _exigir(set(pacientes["escopo"]) == set(escopos), "Escopos divergentes nas métricas por paciente.")
    niveis = {"inr": ("abaixo", "dentro", "acima"), "dose": _niveis_dose(protocolo)}
    _conferir_chaves(estratos, (*CHAVE_MODELO, "estrato", "nivel"),
                     {(*chave, grupo, nivel) for chave in metricas[list(CHAVE_MODELO)].itertuples(index=False, name=None)
                      for grupo, valores in niveis.items() for nivel in valores}, "Estratos")
    chaves_bootstrap = {
        (escopo, estimando, *a, *(b or (None, None)))
        for escopo, cobertura in escopos.items()
        for estimando, a, b in _contrastes(cobertura["datasets"])
    }
    _conferir_chaves(bootstrap, CHAVE_BOOTSTRAP, chaves_bootstrap, "Bootstrap")
    _exigir(bootstrap["seed"].eq(protocolo["seed"]).all()
            and bootstrap["n_bootstrap"].eq(protocolo["n_bootstrap"]).all()
            and bootstrap["confidence_level"].eq(protocolo["confidence_level"]).all()
            and bootstrap["metodo"].eq(protocolo["bootstrap"]["metodo"]).all()
            and bootstrap["stream"].eq(bootstrap["escopo"].map(protocolo["bootstrap"]["stream_por_escopo"])).all()
            and bootstrap["ic_inf_mg"].le(bootstrap["ic_sup_mg"]).all(), "Parâmetros ou IC de bootstrap inválidos.")


def _validar_conteudo_publicado(tabelas, protocolo):
    consultas, predicoes = _validar_cobertura_publicada(tabelas, protocolo)
    _validar_agregados(tabelas, consultas, protocolo)
    pares = calcular_comparacao_pareada(organizar_predicoes_por_escopo(consultas, predicoes))
    for nome, esperado in zip(("comparacao_pareada_registros.csv", "comparacao_pareada_pacientes.csv"), pares):
        colunas, chave = _esquemas_saida()[nome]
        _conferir_igualdade(tabelas[nome].loc[:, list(colunas)], esperado, chave, nome)
    interpretacao = tabelas["interpretacao_modelos.csv"]
    _conferir_chaves(interpretacao, ("dataset", "modelo", "feature"),
                     {(d, m, f) for d, m in PACOTES for f in FEATURES[d]}, "Interpretação")


def _conferir_igualdade(observado, esperado, chave, nome):
    colunas = list(observado)
    try:
        pd.testing.assert_frame_equal(
            observado.sort_values(list(chave)).reset_index(drop=True),
            esperado[colunas].sort_values(list(chave)).reset_index(drop=True),
            check_dtype=False, check_exact=True,
        )
    except AssertionError as erro:
        raise ErroAvaliacao(f"{nome}: dados relidos divergem do quadro esperado.") from erro


def validar_publicacao(destino, protocolo, manifesto, ambiente):
    """Relê e valida um pacote completo sem acessar estimadores ou planilhas."""
    publicado = _ler_json(destino / "manifest.json")
    identidade = _identidade(protocolo, manifesto)
    _exigir(publicado.get("schema_version") == protocolo["schema_version"] and publicado.get("status") == CONCLUIDA
            and all(publicado.get(k) == v for k, v in identidade.items())
            and publicado.get("ambiente") == ambiente and publicado.get("protocolo") == protocolo
            and publicado.get("artefatos_fonte") == manifesto["arquivos"]
            and publicado.get("rotulos_modelos") == ROTULOS_MODELOS,
            "Manifesto publicado incompatível com rodada, split, protocolo ou ambiente.")
    timestamp = publicado.get("timestamp_utc", "")
    try:
        _exigir(datetime.fromisoformat(timestamp).utcoffset() == timezone.utc.utcoffset(None),
                "Timestamp da publicação deve estar em UTC.")
    except (TypeError, ValueError) as erro:
        raise ErroAvaliacao("Timestamp inválido na publicação.") from erro
    esquemas = _esquemas_saida()
    arquivos = publicado.get("arquivos", {})
    _exigir(set(arquivos) == set(esquemas) and {p.name for p in destino.iterdir()} == {*esquemas, "manifest.json"},
            "Publicação incompleta ou contém arquivos inesperados.")
    linhagem = {chave: publicado[chave] for chave in LINHAGEM}
    tabelas = {
        nome: _ler_csv_validado(destino / nome, arquivos[nome], _contrato_csv(colunas, chave), linhagem)
        for nome, (colunas, chave) in esquemas.items()
    }
    _validar_conteudo_publicado(tabelas, protocolo)
    return Publicacao(publicado, tabelas)


def carregar_publicacao_existente(destino, protocolo, manifesto, ambiente):
    if destino.exists() or destino.is_symlink():
        return validar_publicacao(destino, protocolo, manifesto, ambiente)
    return None


def _gravar_tabelas(destino, tabelas, linhagem):
    esquemas = _esquemas_saida()
    _exigir(set(tabelas) == set(esquemas), "Conjunto de tabelas incompleto para publicação.")
    arquivos = {}
    for nome, (colunas, chave) in esquemas.items():
        tabela = tabelas[nome].assign(**linhagem)
        contrato = _contrato_csv(colunas, chave)
        ordenada = tabela.loc[:, contrato["colunas"]].sort_values(list(chave)).copy()
        for coluna in ordenada.columns.intersection(DATAS_CSV):
            ordenada[coluna] = ordenada[coluna].map(lambda data: data.isoformat())
        caminho = destino / nome
        ordenada.to_csv(caminho, index=False, encoding="utf-8", lineterminator="\n", float_format="%.17g")
        arquivos[nome] = {**contrato, "linhas": len(tabela), "tamanho_bytes": caminho.stat().st_size,
                          "sha256": _hash_arquivo(caminho)}
    return arquivos


def publicar_resultados(destino, tabelas, protocolo, manifesto, ambiente):
    """Promove um diretório validado no mesmo volume, preservando publicações existentes."""
    identidade = _identidade(protocolo, manifesto)
    with _bloquear_escrita(destino):
        existente = carregar_publicacao_existente(destino, protocolo, manifesto, ambiente)
        if existente is not None:
            return existente
        staging = _abrir_staging(destino, identidade)
        with _pasta_temporaria(staging, "saida-") as temporario:
            pacote = temporario / "pacote"
            pacote.mkdir()
            timestamp = datetime.now(timezone.utc).isoformat()
            linhagem = {k: identidade[k] for k in ("round_id", "split_id")} | {"timestamp_utc": timestamp}
            arquivos = _gravar_tabelas(pacote, tabelas, linhagem)
            _gravar_json(pacote / "manifest.json", {
                **identidade, "schema_version": protocolo["schema_version"], "status": CONCLUIDA,
                "timestamp_utc": timestamp, "ambiente": ambiente, "protocolo": protocolo,
                "rotulos_modelos": ROTULOS_MODELOS, "artefatos_fonte": manifesto["arquivos"], "arquivos": arquivos,
            })
            validado = validar_publicacao(pacote, protocolo, manifesto, ambiente)
            for nome, (_, chave) in _esquemas_saida().items():
                _conferir_igualdade(validado.tabelas[nome], tabelas[nome].assign(**linhagem), chave, nome)
            _exigir(not destino.exists() and not destino.is_symlink(), f"Destino surgiu durante a publicação: {destino}.")
            pacote.rename(destino)
        publicado = validar_publicacao(destino, protocolo, manifesto, ambiente)
        _remover_pasta_propria(staging)
        return publicado
