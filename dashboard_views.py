"""Leitura da publicação congelada, recortes e visualizações do dashboard."""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import avaliacao_final_utils as av
from simulacao_caso import carregar_manifesto_fonte


BASES = {av.CLEAN: "Clean", av.INCREMENTED: "Incremented"}
ESCOPOS = {av.ESCOPOS_BASE[av.CLEAN]: "Clean — coorte completa",
           av.ESCOPOS_BASE[av.INCREMENTED]: "Incremented — coorte completa", av.PAREADO: "Pareado"}
METRICAS = {
    "mae": "MAE", "rmse": "RMSE", "r2": "R²", "mediana_erro_absoluto": "Mediana do erro absoluto",
    "p90_erro_absoluto": "P90", "p95_erro_absoluto": "P95", "bias": "Bias",
    "pct_erro_absoluto_le_1_25": "% ≤ 1,25 mg",
}
NIVEIS = {"inr": ("abaixo", "dentro", "acima"), "dose": ("baixa", "media", "alta")}
EXPLORACAO = "Exploração interativa"
SEM_REGISTROS = "Nenhum registro para o recorte selecionado."
CORES = dict(zip(av.COMPARADORES, ("#5e59a7", "#007a74", "#2769a5", "#b94c2c", "#5d6470")))


def validar_publicacao_dashboard(raiz, destino=None):
    """Confere identidade, hashes, schema e cobertura sem executar a avaliação."""
    raiz = Path(raiz).resolve()
    destino = Path(destino) if destino is not None else raiz / av.DESTINO
    manifesto = av._ler_json(destino / "manifest.json")
    av._validar_ids(manifesto, "Publicação")
    protocolo = av.validar_protocolo(raiz)
    auditoria = carregar_manifesto_fonte(raiz)
    identidade = av._identidade(protocolo, auditoria)
    av._exigir(manifesto.get("status") == av.CONCLUIDA
               and manifesto.get("schema_version") == protocolo["schema_version"]
               and all(manifesto.get(k) == v for k, v in identidade.items())
               and manifesto.get("protocolo") == protocolo
               and manifesto.get("ambiente") == protocolo["ambiente_execucao"]
               and manifesto.get("artefatos_fonte") == auditoria["arquivos"]
               and manifesto.get("rotulos_modelos") == av.ROTULOS_MODELOS,
               "Manifesto incompatível com a avaliação congelada.")
    try:
        timestamp = datetime.fromisoformat(manifesto["timestamp_utc"])
        av._exigir(timestamp.utcoffset() == timezone.utc.utcoffset(None), "Timestamp deve estar em UTC.")
        esquemas = av._esquemas_saida()
        arquivos = manifesto["arquivos"]
        av._exigir(arquivos.keys() == esquemas.keys(), "Inventário de CSVs divergente na publicação.")
        linhagem = {chave: manifesto[chave] for chave in av.LINHAGEM}
        tabelas = {
            nome: av._ler_csv_validado(av._caminho_local(destino, nome), arquivos[nome],
                                       av._contrato_csv(colunas, chave), linhagem)
            for nome, (colunas, chave) in esquemas.items()
        }
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as erro:
        raise av.ErroAvaliacao(f"Publicação inválida em {destino}: {erro}") from erro
    consultas, _ = av._validar_cobertura_publicada(tabelas, protocolo)
    av._validar_agregados(tabelas, consultas, protocolo)
    pareadas = consultas[av.INCREMENTED]
    for nome, chave in (("registros", "record_id"), ("pacientes", "paciente")):
        esperadas = {(identificador, modelo) for identificador in pareadas[chave].unique() for modelo in av.COMPARADORES}
        av._conferir_chaves(tabelas[f"comparacao_pareada_{nome}.csv"], (chave, "modelo"), esperadas, nome)
    av._conferir_chaves(tabelas["interpretacao_modelos.csv"], ("dataset", "modelo", "feature"),
                         {(d, m, f) for d, m in av.PACOTES for f in av.FEATURES[d]}, "Interpretação")
    return av.Publicacao(manifesto, tabelas)


@dataclass
class Dashboard:
    raiz: Path
    publicacao: av.Publicacao
    consultas: dict = field(init=False)
    predicoes: dict = field(init=False)
    por_paciente: dict = field(init=False)
    _treino: dict = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self):
        self.consultas, self.predicoes, self.por_paciente = {}, {}, {}
        for dataset, sufixo in av.SUFIXOS.items():
            consultas = self.tabelas[f"consultas_teste_{sufixo}.csv"]
            consultas = consultas.sort_values(["test_data", "record_id"]).set_index("record_id", drop=False)
            predicoes = self.tabelas[f"predicoes_teste_{sufixo}.csv"].loc[:, [
                "record_id", "modelo", "predito", "residuo", "erro_abs", "dentro_1_25", "tipo_comparador",
            ]]
            self.consultas[dataset] = consultas
            self.predicoes[dataset] = predicoes.join(consultas.drop(columns="record_id"), on="record_id",
                                                      validate="many_to_one")
            self.por_paciente[dataset] = consultas.groupby("paciente", sort=True).indices

    @property
    def manifesto(self):
        return self.publicacao.manifesto

    @property
    def tabelas(self):
        return self.publicacao.tabelas


def carregar_publicacao_dashboard(raiz, destino=None):
    raiz = Path(raiz).resolve()
    return Dashboard(raiz, validar_publicacao_dashboard(raiz, destino))


def filtrar_consultas(dashboard, dataset, *, paciente=None, inicio=None, fim=None,
                     pareado=False, faixa_inr=None, faixa_dose=None):
    consultas = dashboard.consultas[dataset]
    if paciente is not None:
        consultas = consultas.iloc[dashboard.por_paciente[dataset].get(paciente, [])]
    mascara = pd.Series(True, index=consultas.index)
    if pareado:
        mascara &= consultas["elegivel_pareado"]
    if inicio is not None:
        mascara &= consultas["test_data"] >= pd.Timestamp(inicio)
    if fim is not None:
        mascara &= consultas["test_data"] < pd.Timestamp(fim) + pd.Timedelta(days=1)
    for campo, valor in (("faixa_inr", faixa_inr), ("faixa_dose", faixa_dose)):
        if valor is not None:
            mascara &= consultas[campo].eq(valor)
    return consultas.loc[mascara]


def predicoes_recorte(dashboard, dataset, consultas, modelos=av.COMPARADORES):
    previsoes = dashboard.predicoes[dataset]
    return previsoes.loc[previsoes["record_id"].isin(consultas["record_id"]) & previsoes["modelo"].isin(modelos)]


def obter_metricas_recorte(predicoes):
    """Métricas exploratórias, calculadas apenas a partir das predições persistidas."""
    return pd.DataFrame([
        {"modelo": modelo, **av.calcular_metricas(g[av.TARGET], g["predito"], g["paciente"])}
        for modelo, g in predicoes.groupby("modelo", sort=False)
    ], columns=["modelo", "n_consultas", "n_pacientes", *av.CAMPOS_METRICAS])


def metricas_oficiais(dashboard, escopo, modelos=av.COMPARADORES):
    dados = dashboard.tabelas["metricas_teste.csv"]
    return dados.loc[dados["escopo"].eq(escopo) & dados["modelo"].isin(modelos)]


def obter_visao_paciente(dashboard, dataset, paciente, inicio=None, fim=None):
    if paciente is None:
        paciente = ""
    consultas = filtrar_consultas(dashboard, dataset, paciente=paciente, inicio=inicio, fim=fim)
    previsoes = predicoes_recorte(dashboard, dataset, consultas)
    if inicio is None and fim is None:
        dados = dashboard.tabelas["metricas_por_paciente.csv"]
        metricas = dados.loc[dados["escopo"].eq(av.ESCOPOS_BASE[dataset]) & dados["paciente"].eq(paciente)]
    else:
        metricas = obter_metricas_recorte(previsoes)
        mediana = previsoes.groupby("modelo")["residuo"].median()
        metricas["mediana_residuo"] = metricas["modelo"].map(mediana)
        maiores = (previsoes.sort_values(["erro_abs", "record_id"], ascending=[False, True])
                   .drop_duplicates("modelo")[["modelo", "erro_abs", "record_id"]]
                   .rename(columns={"erro_abs": "maior_erro_absoluto", "record_id": "record_id_maior_erro"}))
        metricas = metricas.merge(maiores, on="modelo", how="left")
    return consultas, previsoes, metricas


def obter_detalhe_consulta(dashboard, dataset, record_id, *, paciente=None):
    consultas = dashboard.consultas[dataset]
    if record_id not in consultas.index or (paciente is not None and consultas.at[record_id, "paciente"] != paciente):
        return None, dashboard.predicoes[dataset].iloc[:0]
    dados = consultas.loc[record_id]
    previsoes = predicoes_recorte(dashboard, dataset, consultas.loc[[record_id]])
    return dados, previsoes


def obter_ic(dashboard, escopo, estimando):
    dados = dashboard.tabelas["bootstrap_metricas.csv"]
    return dados.loc[dados["escopo"].eq(escopo) & dados["estimando"].eq(estimando)]


def _rotulo_modelo(nome):
    return av.ROTULOS_MODELOS[nome]


def _grupos_modelos(dados):
    for modelo in av.COMPARADORES:
        grupo = dados.loc[dados["modelo"].eq(modelo)]
        if not grupo.empty:
            yield modelo, grupo


def _figura(titulo, x=None, y=None, *, figura=None, altura=420):
    fig = go.Figure() if figura is None else figura
    fig.update_layout(title=titulo, template="plotly_white", height=altura, dragmode="zoom",
                      margin=dict(l=60, r=28, t=66, b=65), hoverlabel=dict(namelength=-1),
                      font=dict(family="system-ui, sans-serif", color="#172b40"),
                      legend=dict(orientation="h", y=-0.22, x=0))
    fig.update_xaxes(automargin=True)
    fig.update_yaxes(automargin=True)
    if x:
        fig.update_xaxes(title_text=x)
    if y:
        fig.update_yaxes(title_text=y)
    return fig


def figura_vazia(titulo, mensagem=SEM_REGISTROS):
    fig = _figura(titulo, altura=270)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    fig.add_annotation(text=mensagem, x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False)
    return fig


def _eixo_metrica(metrica):
    return METRICAS[metrica] if metrica in ("r2", "pct_erro_absoluto_le_1_25") else f"{METRICAS[metrica]} (mg)"


def fig_ranking_metricas(metricas, metrica="mae"):
    titulo = f"Comparadores por {METRICAS[metrica]}"
    dados = metricas.dropna(subset=[metrica]).copy()
    if dados.empty:
        return figura_vazia(titulo, "Métrica indisponível para os comparadores selecionados.")
    incluir_base = dados["dataset"].nunique() > 1
    dados["rotulo"] = rotulos_ajustes(dados, incluir_base)
    ordem = dados.drop_duplicates("rotulo").sort_values(
        metrica, ascending=metrica not in ("r2", "pct_erro_absoluto_le_1_25"), kind="stable"
    )["rotulo"].tolist()
    fig = _figura(titulo, _eixo_metrica(metrica), altura=max(360, 140 + 34 * len(ordem)))
    for modelo, grupo in _grupos_modelos(dados):
        fig.add_bar(x=grupo[metrica], y=grupo["rotulo"], orientation="h", name=_rotulo_modelo(modelo),
                    marker_color=CORES[modelo], customdata=grupo[["n_consultas", "n_pacientes"]],
                    hovertemplate="%{y}<br>%{x:.3f}<br>%{customdata[0]} consultas · %{customdata[1]} pacientes<extra></extra>")
    return fig.update_layout(showlegend=False, barmode="overlay").update_yaxes(
        categoryorder="array", categoryarray=ordem, autorange="reversed", automargin=True
    )


def rotulos_ajustes(dados, incluir_base=False):
    rotulos = dados["modelo"].map(av.ROTULOS_MODELOS)
    if incluir_base:
        rotulos = rotulos.where(dados["modelo"].eq(av.BASELINE), rotulos + " · " + dados["dataset"].map(BASES))
    return rotulos


def _fig_intervalos(dados, rotulos, titulo, eixo, *, zero=False):
    if dados.empty:
        return figura_vazia(titulo, "Intervalos indisponíveis para esta seleção.")
    fig = _figura(titulo, eixo, altura=max(340, 148 + 34 * len(dados)))
    for linha, rotulo in zip(dados.itertuples(), rotulos):
        cor = CORES[linha.modelo_a]
        fig.add_scatter(x=[linha.ic_inf_mg, linha.ic_sup_mg], y=[rotulo, rotulo],
                        mode="lines", line=dict(color=cor, width=3), hoverinfo="skip", showlegend=False)
        fig.add_scatter(x=[linha.estimativa_mg], y=[rotulo], mode="markers", showlegend=False,
                        marker=dict(color=cor, size=10),
                        customdata=[[linha.ic_inf_mg, linha.ic_sup_mg, linha.n_consultas, linha.n_pacientes]],
                        hovertemplate="%{y}<br>%{x:.3f} mg · IC95% [%{customdata[0]:.3f}, %{customdata[1]:.3f}]"
                                      "<br>%{customdata[2]} consultas · %{customdata[3]} pacientes<extra></extra>")
    if zero:
        fig.add_vline(x=0, line_color="#536273", line_dash="dash")
    return fig.update_yaxes(autorange="reversed", automargin=True)


def fig_mae_intervalos(ic):
    dados = ic.sort_values("estimativa_mg").rename(columns={"modelo_a": "modelo", "dataset_a": "dataset"})
    rotulos = rotulos_ajustes(dados, dados["dataset"].nunique() > 1)
    unicos = ~rotulos.duplicated()
    return _fig_intervalos(dados.loc[unicos].rename(columns={"modelo": "modelo_a"}), rotulos[unicos],
                           "MAE e IC95% agrupado por paciente", "MAE (mg)")


def fig_comparacao_pareada(ic):
    return _fig_intervalos(ic, ic["modelo_a"].map(av.ROTULOS_MODELOS),
                           "Δ MAE no pareado e IC95%", "MAE incremented − MAE clean (mg)", zero=True)


def rotulos_contrastes(ic):
    base = ic["dataset_a"].map(BASES) + " · " if ic["dataset_a"].nunique() > 1 else ""
    rotulos_b = ic["modelo_b"].map(av.ROTULOS_MODELOS).replace({av.ROTULOS_MODELOS[av.BASELINE]: "Baseline"})
    return base + ic["modelo_a"].map(av.ROTULOS_MODELOS) + " − " + rotulos_b


def fig_contrastes(ic):
    return _fig_intervalos(ic, rotulos_contrastes(ic), "Contrastes publicados de MAE e IC95%",
                           "Δ MAE (mg)", zero=True)


def fig_mae_pareado(metricas):
    if metricas.empty:
        return figura_vazia("MAE nas consultas pareadas")
    dados = metricas.copy()
    dados["rotulo"] = dados["dataset"].map(BASES)
    fig = _figura("MAE nas consultas pareadas", "Base", "MAE (mg)", altura=330)
    for linha in dados.itertuples():
        fig.add_bar(x=[linha.rotulo], y=[linha.mae], name=linha.rotulo,
                    marker_color="#2769a5" if linha.dataset == av.CLEAN else "#007a74",
                    hovertemplate="%{x}<br>%{y:.3f} mg<extra></extra>")
    return fig.update_layout(showlegend=False)


def leitura_ic(linha):
    if linha["ic_inf_mg"] <= 0 <= linha["ic_sup_mg"]:
        return "Diferença pontual observada, mas o IC95% inclui zero."
    return "IC95% do contraste permanece no mesmo lado de zero."


def fig_distribuicao_pareada(dados, *, pacientes=False):
    titulo = "Δ MAE por paciente" if pacientes else "Δ erro absoluto por consulta"
    if dados.empty:
        return figura_vazia(titulo)
    id_linha = "paciente" if pacientes else "record_id"
    metrica = "delta_mae" if pacientes else "delta_erro"
    colunas = ["mae_clean", "mae_incremented", "n_consultas"] if pacientes else [
        "erro_abs_clean", "erro_abs_incremented", "paciente"]
    fig = _figura(titulo, f"{titulo} (mg)")
    for modelo, grupo in _grupos_modelos(dados):
        cor = CORES[modelo]
        fig.add_box(x=grupo[metrica], name=_rotulo_modelo(modelo), marker_color=cor,
                    boxpoints=False, hovertemplate="%{x:.3f} mg<extra></extra>")
        base = grupo[[id_linha, *colunas]].to_numpy(dtype=object)
        fig.add_scatter(x=grupo[metrica], y=[_rotulo_modelo(modelo)] * len(grupo), mode="markers",
                        marker=dict(color=cor, opacity=0.35, size=7), showlegend=False, customdata=base,
                        hovertemplate="%{customdata[0]}<br>Clean %{customdata[1]:.3f} mg"
                                      "<br>Incremented %{customdata[2]:.3f} mg"
                                      f"<br>{'Consultas' if pacientes else 'Paciente'} %{{customdata[3]}}"
                                      "<br>Δ %{x:.3f} mg<extra></extra>")
    return fig.add_vline(x=0, line_color="#536273", line_dash="dash").update_layout(showlegend=False)


def _hover_consulta(dados):
    contexto = dados.assign(data=dados["test_data"].dt.strftime("%Y-%m-%d %H:%M").str.removesuffix(" 00:00"))
    return contexto[["record_id", "paciente", "data", "inr", "inr_min", "inr_max", "dose_atual",
                     av.TARGET, "predito", "erro_abs", "residuo"]].to_numpy(dtype=object)


HOVER_CONSULTA = (
    "%{customdata[0]} · %{customdata[1]} · %{customdata[2]}<br>"
    "INR %{customdata[3]:.2f} · Alvo [%{customdata[4]:.2f}, %{customdata[5]:.2f}]<br>"
    "Dose atual %{customdata[6]:.2f} mg<br>Real %{customdata[7]:.2f} mg · Predito %{customdata[8]:.2f} mg<br>"
    "Erro absoluto %{customdata[9]:.2f} mg · Resíduo %{customdata[10]:.2f} mg<extra>%{fullData.name}</extra>"
)


def _pontos_consultas(grupo, modelo, x, y):
    return go.Scatter(x=grupo[x], y=grupo[y], mode="markers", name=_rotulo_modelo(modelo),
                      marker=dict(color=CORES[modelo], size=6, opacity=0.62),
                      customdata=_hover_consulta(grupo), hovertemplate=HOVER_CONSULTA)


def fig_real_predito(predicoes):
    titulo = "Dose real × predição"
    grupos = list(_grupos_modelos(predicoes))
    if not grupos:
        return figura_vazia(titulo)
    if len(grupos) > 2:
        raise ValueError("Selecione até dois comparadores para a dispersão.")
    fig = make_subplots(rows=1, cols=len(grupos), subplot_titles=[_rotulo_modelo(m) for m, _ in grupos])
    valores = predicoes[[av.TARGET, "predito"]].to_numpy()
    minimo, maximo = valores.min() - av.TOLERANCIA, valores.max() + av.TOLERANCIA
    x = np.array([minimo, maximo])
    for col, (modelo, grupo) in enumerate(grupos, 1):
        fig.add_scatter(x=[*x, *x[::-1]], y=[*(x - av.TOLERANCIA), *(x[::-1] + av.TOLERANCIA)],
                        mode="none", fill="toself", fillcolor="rgba(0,122,116,0.12)", hoverinfo="skip",
                        showlegend=False, row=1, col=col)
        fig.add_scatter(x=x, y=x, mode="lines", line=dict(color="#536273", dash="dash"),
                        hoverinfo="skip", showlegend=False, row=1, col=col)
        fig.add_trace(_pontos_consultas(grupo, modelo, av.TARGET, "predito"), row=1, col=col)
        fig.update_xaxes(range=[minimo, maximo], constrain="domain", row=1, col=col)
        fig.update_yaxes(range=[minimo, maximo], scaleanchor="x" if col == 1 else f"x{col}",
                         scaleratio=1, constrain="domain", row=1, col=col)
    return _figura(titulo, "Dose real (mg)", "Predição (mg)", figura=fig, altura=520)


def fig_residuos(predicoes):
    if predicoes.empty:
        return figura_vazia("Predição × resíduo")
    fig = _figura("Predição × resíduo", "Predição (mg)", "Resíduo (mg)")
    for modelo, grupo in _grupos_modelos(predicoes):
        fig.add_trace(_pontos_consultas(grupo, modelo, "predito", "residuo"))
    for valor in (0, -av.TOLERANCIA, av.TOLERANCIA):
        fig.add_hline(y=valor, line_color="#536273", line_dash="solid" if valor == 0 else "dot")
    return fig


def fig_histograma_residuos(predicoes):
    if predicoes.empty:
        return figura_vazia("Histograma de resíduos")
    fig = _figura("Histograma de resíduos", "Resíduo (mg)", "Consultas")
    inicio = min(predicoes["residuo"].min(), -av.TOLERANCIA)
    fim = max(predicoes["residuo"].max(), av.TOLERANCIA)
    largura = (fim - inicio) / 33
    # Os limites externos ficam além dos dados porque o Plotly exclui a borda direita.
    intervalos = dict(start=inicio - largura / 2, end=fim + largura / 2, size=largura)
    for modelo, grupo in _grupos_modelos(predicoes):
        fig.add_histogram(x=grupo["residuo"], xbins=intervalos,
                          name=_rotulo_modelo(modelo), marker_color=CORES[modelo], opacity=0.55)
        fig.add_vline(x=grupo["residuo"].mean(), line_color=CORES[modelo], line_dash="dash", line_width=1)
    for valor in (0, -av.TOLERANCIA, av.TOLERANCIA):
        fig.add_vline(x=valor, line_color="#536273", line_dash="solid" if valor == 0 else "dot")
    return fig.update_layout(barmode="overlay")


def fig_cdf_erros(predicoes):
    if predicoes.empty:
        return figura_vazia("CDF do erro absoluto")
    fig = _figura("CDF do erro absoluto", "Erro absoluto (mg)", "% das consultas ≤ limiar")
    maximo = max(predicoes["erro_abs"].max(), av.TOLERANCIA)
    for modelo, grupo in _grupos_modelos(predicoes):
        erros = np.sort(grupo["erro_abs"].to_numpy())
        limiares = np.union1d(erros, [0, av.TOLERANCIA, maximo])
        pct = 100 * np.searchsorted(erros, limiares, side="right") / len(erros)
        fig.add_scatter(x=limiares, y=pct, mode="lines", line_shape="hv", line_color=CORES[modelo],
                        name=_rotulo_modelo(modelo), legendgroup=modelo,
                        hovertemplate="≤ %{x:.3f} mg · %{y:.2f}%<extra>%{fullData.name}</extra>")
        quantis = np.quantile(erros, [0.90, 0.95])
        fig.add_scatter(x=quantis, y=100 * np.searchsorted(erros, quantis, side="right") / len(erros),
                        mode="markers", name=_rotulo_modelo(modelo), legendgroup=modelo, showlegend=False,
                        marker=dict(color=CORES[modelo], size=7), text=["P90", "P95"],
                        hovertemplate="%{text} · %{x:.3f} mg<extra>%{fullData.name}</extra>")
    return fig.add_vline(x=av.TOLERANCIA, line_dash="dash", line_color="#536273",
                         annotation_text="1,25 mg").update_yaxes(range=[0, 104])


def fig_distribuicao_erros(predicoes):
    if predicoes.empty:
        return figura_vazia("Distribuição do erro absoluto")
    fig = _figura("Distribuição do erro absoluto", "Erro absoluto (mg)")
    for modelo, grupo in _grupos_modelos(predicoes):
        fig.add_box(x=grupo["erro_abs"], name=_rotulo_modelo(modelo), marker_color=CORES[modelo],
                    boxpoints="outliers", customdata=grupo[["record_id", "paciente"]],
                    hovertemplate="%{customdata[0]} · %{customdata[1]}<br>%{x:.3f} mg<extra></extra>")
    return fig.add_vline(x=av.TOLERANCIA, line_dash="dash", line_color="#536273").update_layout(showlegend=False)


def obter_estratos(dashboard, dataset, estrato, modelos=av.COMPARADORES):
    dados = dashboard.tabelas["metricas_por_estrato.csv"]
    return dados.loc[dados["escopo"].eq(av.ESCOPOS_BASE[dataset]) & dados["dataset"].eq(dataset)
                     & dados["estrato"].eq(estrato) & dados["modelo"].isin(modelos)]


def fig_estratos(dados, estrato, metrica):
    titulo = f"{METRICAS[metrica]} por faixa de {'INR' if estrato == 'inr' else 'dose'}"
    if dados[metrica].isna().all():
        return figura_vazia(titulo, "Métrica indisponível para a seleção.")
    fig = _figura(titulo, "Faixa", _eixo_metrica(metrica))
    for modelo, grupo in _grupos_modelos(dados):
        rotulos = grupo["nivel"].replace({"media": "média"})
        fig.add_bar(x=rotulos, y=grupo[metrica], name=_rotulo_modelo(modelo), marker_color=CORES[modelo],
                    customdata=grupo[["n_consultas", "n_pacientes"]],
                    hovertemplate="%{x}<br>%{y:.3f}<br>%{customdata[0]} consultas · %{customdata[1]} pacientes"
                                  "<extra>%{fullData.name}</extra>")
    niveis = ["média" if n == "media" else n for n in NIVEIS[estrato]]
    return fig.update_layout(barmode="group").update_xaxes(categoryorder="array", categoryarray=niveis)


def tabela_cronologica(consultas, predicoes):
    campos = ["test_data", "inr", "inr_min", "inr_max", "dose_atual", av.TARGET]
    if consultas.empty:
        return consultas[campos].reset_index()
    valores = predicoes.pivot(index="record_id", columns="modelo", values=["predito", "residuo", "erro_abs"])
    valores = valores.reindex(columns=pd.MultiIndex.from_product([av.COMPARADORES, ["predito", "residuo", "erro_abs"]]).swaplevel())
    valores.columns = [f"{_rotulo_modelo(modelo)} · {medida}" for medida, modelo in valores]
    return consultas[campos].join(valores).reset_index()


def fig_trajetoria_paciente(consultas, predicoes, series=(av.TARGET, *av.COMPARADORES)):
    titulo = "Trajetória da dose e do INR"
    if consultas.empty:
        return figura_vazia(titulo)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08, row_heights=[0.59, 0.41])
    if av.TARGET in series:
        fig.add_scatter(x=consultas["test_data"], y=consultas[av.TARGET], mode="lines+markers",
                        name="Dose real", line=dict(color="#192e43", width=3), customdata=consultas["record_id"],
                        hovertemplate="%{customdata} · %{x|%d/%m/%Y}<br>Dose real %{y:.2f} mg<extra></extra>", row=1, col=1)
    for modelo, grupo in _grupos_modelos(predicoes):
        if modelo not in series:
            continue
        grupo = grupo.sort_values(["test_data", "record_id"])
        fig.add_scatter(x=grupo["test_data"], y=grupo["predito"], mode="lines+markers",
                        name=_rotulo_modelo(modelo), line=dict(color=CORES[modelo], dash="dot" if modelo == av.BASELINE else "solid"),
                        customdata=_hover_consulta(grupo), hovertemplate=HOVER_CONSULTA, row=1, col=1)
    for coluna, rotulo in (("inr_min", "INR mín."), ("inr_max", "INR máx."), ("inr", "INR observado")):
        limite = coluna != "inr"
        fig.add_scatter(x=consultas["test_data"], y=consultas[coluna], mode="lines+markers" if limite else "markers",
                        name=rotulo, fill="tonexty" if coluna == "inr_max" else None, fillcolor="rgba(0,122,116,0.12)",
                        line=dict(color="#007a74" if limite else "#192e43", dash="dot" if limite else "solid"),
                        customdata=consultas["record_id"], hovertemplate="%{customdata} · %{x|%d/%m/%Y}<br>%{y:.2f}<extra>%{fullData.name}</extra>",
                        row=2, col=1)
    fig.update_yaxes(title_text="Dose (mg)", row=1, col=1)
    fig.update_yaxes(title_text="INR", row=2, col=1)
    fig.update_xaxes(title_text="Data da consulta", row=2, col=1)
    return _figura(titulo, figura=fig, altura=600)


def fig_doses_consulta(predicoes, dose_real=None, *, experimental=False):
    titulo = "Predição experimental dos modelos" if experimental else "Doses na consulta selecionada"
    if predicoes.empty:
        return figura_vazia(titulo)
    fig = _figura(titulo, "Dose (mg)", altura=345)
    for modelo, grupo in _grupos_modelos(predicoes):
        fig.add_scatter(x=grupo["predito"], y=[_rotulo_modelo(modelo)], mode="markers",
                        marker=dict(size=12, color=CORES[modelo]), showlegend=False,
                        hovertemplate="%{y}<br>%{x:.3f} mg<extra></extra>")
    if dose_real is not None:
        fig.add_vline(x=dose_real, line_dash="dash", line_color="#192e43", annotation_text="Dose real")
    return fig.update_yaxes(autorange="reversed", automargin=True)


CRITERIOS = {
    "elasticnet": "Coeficientes padronizados",
    "randomforest": "Redução de impureza normalizada",
    "lightgbm": "Gain total",
    "xgboost": "Gain normalizado",
}


def fig_interpretacao_modelo(dados, dataset, modelo, top_n):
    criterio = CRITERIOS[modelo]
    titulo = f"{_rotulo_modelo(modelo)} · {BASES[dataset]}"
    grupo = dados.loc[dados["dataset"].eq(dataset) & dados["modelo"].eq(modelo)]
    grupo = grupo.sort_values("ranking_magnitude").head(top_n)
    if grupo.empty:
        return figura_vazia(titulo)
    unidade = grupo["unidade"].iloc[0]
    cor = np.where(grupo["valor"].lt(0), "#b94c2c", CORES[modelo])
    fig = _figura(titulo, f"{criterio} ({unidade})", altura=max(330, 135 + 26 * len(grupo)))
    fig.add_bar(y=grupo["feature"], x=grupo["valor"], orientation="h", marker_color=cor,
                customdata=grupo[["ranking_magnitude", "posicao_feature"]],
                hovertemplate="%{y}<br>%{x:.4g}<br>Ranking por magnitude %{customdata[0]}"
                              "<br>Posição da feature %{customdata[1]}<extra></extra>")
    return fig.update_yaxes(autorange="reversed", automargin=True)


def discordancia_modelos(predicoes):
    valores = predicoes.loc[predicoes["modelo"].isin(av.MODELOS), ["modelo", "predito"]]
    if len(valores) != len(av.MODELOS) or set(valores["modelo"]) != set(av.MODELOS):
        return {}
    doses = valores["predito"].to_numpy()
    return {"Mínimo (mg)": doses.min(), "Máximo (mg)": doses.max(), "Amplitude (mg)": np.ptp(doses),
            "Desvio padrão populacional (mg)": doses.std(ddof=0)}


def fig_discordancia_modelos(predicoes):
    resumo = discordancia_modelos(predicoes)
    if not resumo:
        return figura_vazia("Discordância entre modelos", "São necessárias as quatro predições da mesma entrada.")
    fig = _figura("Discordância entre modelos", "Predição (mg)", altura=270)
    fig.add_scatter(x=[resumo["Mínimo (mg)"], resumo["Máximo (mg)"]], y=[0, 0], mode="lines",
                    line=dict(color="#9ba6b1", width=5), showlegend=False, hoverinfo="skip")
    for modelo, grupo in _grupos_modelos(predicoes.loc[predicoes["modelo"].isin(av.MODELOS)]):
        fig.add_scatter(x=grupo["predito"], y=[0], mode="markers", name=_rotulo_modelo(modelo),
                        marker=dict(color=CORES[modelo], size=13), hovertemplate="%{x:.3f} mg<extra>%{fullData.name}</extra>")
    return fig.update_yaxes(visible=False)


def _ler_artefato_treino(dashboard, inventario, rel):
    entrada = inventario[rel.as_posix()]
    caminho = av._caminho_local(dashboard.raiz, rel)
    try:
        dados = caminho.read_bytes()
    except OSError as erro:
        raise av.ErroAvaliacao(f"Artefato de treinamento indisponível: {rel}") from erro
    av._exigir(len(dados) == entrada["tamanho_bytes"] and av._hash_bytes(dados) == entrada["sha256"],
               f"SHA-256 ou tamanho divergente: {rel}")
    return dados


def obter_contexto_treino(dashboard, dataset, modelo):
    chave = dataset, modelo
    if chave in dashboard._treino:
        return dashboard._treino[chave]
    if chave not in av.PACOTES:
        raise ValueError("Selecione um modelo treinado e uma base válida.")
    inventario = {e["caminho"]: e for e in dashboard.manifesto["artefatos_fonte"]}
    pasta = av._pasta_modelo(dataset, modelo)
    metadata = json.loads(_ler_artefato_treino(dashboard, inventario, pasta / "metadata.json"))
    params = json.loads(_ler_artefato_treino(dashboard, inventario, pasta / "params.json"))
    trials = pd.read_csv(BytesIO(_ler_artefato_treino(dashboard, inventario, pasta / "trials.csv")))
    folds = pd.read_csv(BytesIO(_ler_artefato_treino(dashboard, inventario, pasta / "cv_metrics.csv")))
    av._exigir({"trial", "state", "objective_penalizado", "mae_cv_medio"}.issubset(trials)
               and {"fold", "mae_ajuste", "mae_validacao"}.issubset(folds), "Schema de treinamento incompatível.")
    nome_png = Path("plots/training") / modelo / dataset / "oficial" / "curva_boosting_cv.png"
    png = _ler_artefato_treino(dashboard, inventario, nome_png) if nome_png.as_posix() in inventario else None
    gap = folds["mae_validacao"] - folds["mae_ajuste"]
    resumo = {
        "Ajuste final": {"MAE treino (mg)": metadata["diagnosticos_treino"]["ajuste_em_todo_treino"]["mae"]},
        "Validação de treino (folds)": {
            "Melhor trial": str(metadata["melhor_trial"]), "MAE CV (mg)": metadata["mae_cv_medio"],
            "Desvio padrão populacional do MAE de CV (mg)": metadata["mae_cv_std"],
            "Objetivo penalizado": metadata["objective_penalizado"],
            "MAE médio de ajuste por fold (mg)": folds["mae_ajuste"].mean(),
            "MAE médio de validação por fold (mg)": folds["mae_validacao"].mean(),
            "Gap médio validação − ajuste (mg)": gap.mean(),
            "Desvio padrão populacional do gap (mg)": gap.std(ddof=0),
        },
    }
    ic = obter_ic(dashboard, av.ESCOPOS_BASE[dataset], "MAE")
    linha = ic.loc[ic["modelo_a"].eq(modelo)].iloc[0]
    resumo["Holdout oficial"] = {"MAE (mg)": linha["estimativa_mg"], "IC95% inf. (mg)": linha["ic_inf_mg"],
                                 "IC95% sup. (mg)": linha["ic_sup_mg"]}
    contexto = dict(resumo=resumo, params=params, melhor_trial=metadata["melhor_trial"], trials=trials,
                    folds=folds, png=png, arquivo_png=nome_png.as_posix())
    dashboard._treino[chave] = contexto
    return contexto


def fig_trials(trials, melhor_trial):
    titulo = "Histórico publicado do Optuna"
    if trials.empty:
        return figura_vazia(titulo)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.09)
    cores = {"COMPLETE": "#2769a5", "PRUNED": "#9d642f", "FAIL": "#a63e48"}
    for estado, linhas in trials.groupby("state", sort=False):
        for pos, metrica in enumerate(("objective_penalizado", "mae_cv_medio"), 1):
            valores = linhas.dropna(subset=[metrica])
            fig.add_scatter(x=valores["trial"], y=valores[metrica], mode="markers", name=estado,
                            marker=dict(color=cores.get(estado, "#5d6470")), showlegend=pos == 1 and not valores.empty,
                            legendgroup=estado, hovertemplate="Trial %{x}<br>%{y:.4f}<extra>%{fullData.name}</extra>", row=pos, col=1)
    fig.add_vline(x=melhor_trial, line_dash="dash", line_color="#007a74", annotation_text="Melhor trial")
    fig.update_yaxes(title_text="Objetivo penalizado", row=1, col=1)
    fig.update_yaxes(title_text="MAE CV (mg)", row=2, col=1)
    fig.update_xaxes(title_text="Trial", row=2, col=1)
    return _figura(titulo, figura=fig, altura=530)


def fig_distribuicao_trials(trials):
    titulo = "MAE de CV dos trials concluídos"
    dados = trials.loc[trials["state"].eq("COMPLETE"), "mae_cv_medio"].dropna()
    if dados.empty:
        return figura_vazia(titulo)
    fig = _figura(titulo, "MAE CV (mg)", "Trials")
    return fig.add_histogram(x=dados, marker_color="#2769a5", nbinsx=24)
